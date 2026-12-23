"""The CuTe backend's division on a GPU: bit for bit the Triton backend's.

Both compile a 32-bit or 16-bit float ``/`` to ``div.full.f32`` (within 2 ulp
over the full range, no slow path), so their quotients are the same bits for
any operands; ``Settings.cute_exact_division`` gives eager's IEEE quotient
instead, and a truncated quotient is exact in either mode.  A floor division
is eager's on both backends.  ``test_cute_division.py`` checks the generated
code.

The last section checks the compound operations of 16-bit floats (a scaled
product, quotient or difference, a power, an interpolation) against eager on
both backends; ``test_sixteen_bit_compound_ops.py`` checks their code.
"""

from __future__ import annotations

import functools
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing.cute_sass import cute_launcher_sass
from helion._testing.floor_division import floor_division_operands
from helion._testing.floor_division import floor_divisions
from helion._testing.floor_division import same_floats
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CONFIG = helion.Config(block_sizes=[128])


def _divide(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] / y[tile]
    return out


def _reciprocal(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.reciprocal(y[tile])
    return out


def _truncated(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], y[tile], rounding_mode="trunc")
    return out


def _floor_divided(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // y[tile]
    return out


@functools.cache
def _kernel(fn: Any, backend: str, exact: bool = False) -> helion.Kernel:
    settings: dict[str, Any] = {"cute_exact_division": True} if exact else {}
    return helion.kernel(
        fn,
        backend=backend,
        config=CONFIG,
        static_shapes=True,
        ignore_warnings=[exc.FastMathUnused],
        **settings,
    )


@functools.cache
def _operands() -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 operands of every kind: random bit patterns (subnormals, huge
    values, infinities and NaNs among them), then every pair of a few
    special values."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def bits() -> torch.Tensor:
        words = torch.randint(
            -(2**31), 2**31 - 1, (1 << 16,), device=DEVICE, generator=generator
        )
        return words.to(torch.int32).view(torch.float32)

    tiny = [1e-45, 1.1754942e-38, 1.17549435e-38, 2e-38]
    huge = [8.5e37, 8.6e37, 3.4028235e38, float("inf"), -float("inf")]
    specials = torch.tensor(
        [0.0, -0.0, 1.0, -3.0, 33.0, *tiny, *huge, float("nan")], device=DEVICE
    )
    left, right = torch.meshgrid(specials, specials, indexing="ij")
    x = torch.cat([bits(), left.reshape(-1)])
    y = torch.cat([bits(), right.reshape(-1)])
    pad = -x.numel() % 128
    return (
        torch.cat([x, x.new_ones(pad)]).contiguous(),
        torch.cat([y, y.new_ones(pad)]).contiguous(),
    )


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    integer = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return (a.view(integer) == b.view(integer)) | (a.isnan() & b.isnan())


@pytest.mark.parametrize(
    ("fn", "dtype"),
    [
        (_divide, torch.float32),
        (_divide, torch.bfloat16),  # divided in fp32 and rounded back
        (_reciprocal, torch.float32),
    ],
    ids=["divide", "divide-bf16", "reciprocal"],
)
def test_quotients_are_the_triton_backends(fn: Any, dtype: torch.dtype) -> None:
    x, y = (operand.to(dtype) for operand in _operands())
    cute = _kernel(fn, "cute")(x, y)
    triton = _kernel(fn, "triton")(x, y)
    assert bool(_same_bits(cute, triton).all())
    if dtype == torch.float32:
        # Not the IEEE quotient: about a quarter of them differ from eager's
        # in the last bits (16-bit quotients round to the same value).
        eager = x / y if fn is _divide else torch.reciprocal(y)
        assert not bool(_same_bits(cute, eager).all())


def test_quotients_are_within_two_ulp() -> None:
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    x = torch.randn(1 << 14, device=DEVICE, generator=generator) * 100.0
    y = torch.randn(1 << 14, device=DEVICE, generator=generator) + 3.0
    got = _kernel(_divide, "cute")(x, y)
    exact = x.double() / y.double()
    ulp = torch.ldexp(torch.ones_like(exact), exact.abs().frexp().exponent - 24)
    assert bool(((got.double() - exact).abs() <= 2 * ulp).all())


def test_exact_division_is_eagers_quotient() -> None:
    x, y = _operands()
    got = _kernel(_divide, "cute", exact=True)(x, y)
    assert bool(_same_bits(got, x / y).all())


def test_a_truncated_quotient_is_exact() -> None:
    """Every multiple of a divisor divides to its factor: the approximate
    quotient of 33 / 33 is just below 1 and would truncate to 0."""
    factor = torch.arange(1, 129, device=DEVICE, dtype=torch.float32)
    q, b = torch.meshgrid(factor, factor, indexing="ij")
    x, y = (q * b).reshape(-1).contiguous(), b.reshape(-1).contiguous()
    for exact in (False, True):
        got = _kernel(_truncated, "cute", exact=exact)(x, y)
        assert torch.equal(got, q.reshape(-1))
    # The approximate quotient the kernel's other divisions use is not.
    plain = _kernel(_divide, "cute")(x, y)
    assert not torch.equal(plain.trunc(), q.reshape(-1))


def _truncated_by_one(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], y[0], rounding_mode="trunc")
    return out


def test_a_float64_quotient_by_an_invariant_divisor_stays_exact() -> None:
    """``fast_math`` multiplies by the reciprocal of a divisor that does not
    change across a lane loop.  A quotient its node truncates keeps its
    division, in float64 too: 49 * (1 / 49) is just below 1 there."""
    y = torch.tensor([49.0], dtype=torch.float64, device=DEVICE)
    x = torch.arange(1, 4097, dtype=torch.float64, device=DEVICE) * 49.0
    lanes = helion.Config(block_sizes=[1024], num_threads=[128])
    kernel = helion.kernel(
        _truncated_by_one,
        backend="cute",
        config=lanes,
        static_shapes=True,
        fast_math=True,
    )
    assert torch.equal(kernel(x, y), torch.div(x, y, rounding_mode="trunc"))


def _truncated_by_a_literal(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], 49.0, rounding_mode="trunc")
    return out


def _divide_by_three(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] / 3
    return out


def test_a_literal_divisor_compiles_in_the_divisions_dtype() -> None:
    """``cute.math.div`` takes two operands of one type and reads a number
    literal as an fp32 or an int32: a truncated float64 quotient by a float
    literal, and under ``fast_math`` an fp32 quotient by an integer one, are
    spelled with both operands in the dtype they divide in."""
    x = torch.arange(1, 4097, dtype=torch.float64, device=DEVICE) * 49.0
    truncated = helion.kernel(
        _truncated_by_a_literal, backend="cute", config=CONFIG, static_shapes=True
    )
    assert torch.equal(truncated(x, x), torch.div(x, 49.0, rounding_mode="trunc"))
    x = torch.rand(4096, device=DEVICE) + 0.5
    by_three = helion.kernel(
        _divide_by_three,
        backend="cute",
        config=CONFIG,
        static_shapes=True,
        fast_math=True,
    )
    torch.testing.assert_close(by_three(x, x), x / 3, rtol=1e-6, atol=0)


def test_a_16_bit_quotient_floors_to_its_factor() -> None:
    """``//`` of two bf16 tensors: the lowering's zero and NaN selects take
    the fp32 quotient next to their 16-bit operands."""
    factor = torch.arange(1, 16, device=DEVICE, dtype=torch.bfloat16)
    q, b = torch.meshgrid(factor, factor, indexing="ij")
    x, y = (q * b).reshape(-1).contiguous(), b.reshape(-1).contiguous()
    got = _kernel(_floor_divided, "cute")(x, y)
    assert torch.equal(got, q.reshape(-1))
    assert torch.equal(got, x // y)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.float16, torch.bfloat16],
    ids=["fp32", "fp64", "fp16", "bf16"],
)
def test_floor_division_is_eagers(dtype: torch.dtype) -> None:
    """``//`` is eager's result bit for bit on both backends: quotients on
    both sides of whole numbers, signed zeros, infinities, NaNs, zero and
    negative divisors, subnormals, and quotients too large for the dtype to
    hold every whole number, where each rounding of eager's kernel shows.

    Flooring the rounded quotient was one too high for two in five of the
    computed multiples here.  Eager's kernel for a host scalar differs from
    its kernel for two tensors (the scalar is read as a float32 and its
    reciprocal multiplied by), so both are checked, the scalar argument also
    with two subnormal float32 values: Triton's libdevice takes those for
    zero, and the reciprocal of the smaller one is an infinity."""
    x, y = (
        operand.to(DEVICE)
        for operand in floor_division_operands(dtype, large_quotients=True)
    )
    # A kernel's scalar argument is a float32.
    arguments = [
        torch.tensor(value, dtype=torch.float32).item() for value in (0.1, 1e-40, 5e-39)
    ]
    in_place = x.clone().floor_divide_(y)
    for argument in arguments:
        expected = (x // y, x // 0.1, x // argument, 0.7 // y, in_place)
        for backend in ("cute", "triton"):
            got = _kernel(floor_divisions, backend)(x, y, argument)
            for form, (row, eager) in enumerate(zip(got, expected, strict=True)):
                differing = int((~same_floats(row, eager)).sum())
                assert differing == 0, (backend, form, argument, differing)
    # The lowering this replaces, on the same operands.
    floored = torch.floor(x / y)
    assert int((~same_floats(floored, in_place)).sum()) > x.numel() // 20


def test_the_default_division_has_no_slow_path() -> None:
    """ptxas expands ``div.rn.f32`` into a fast path, a range check (FCHK)
    and a slow-path call; ``div.full.f32`` is a reciprocal and a multiply."""
    x, y = _operands()
    for exact in (False, True):
        kernel = _kernel(_divide, "cute", exact=exact)
        kernel(x, y)
        compiled = kernel.bind((x, y)).compile_config(CONFIG)
        sass = cute_launcher_sass(compiled)
        assert "MUFU.RCP" in sass
        assert ("FCHK" in sass) is exact


# Compound operations of 16-bit floats.  Eager computes one in fp32, from
# operands it widens first, and rounds once; so does the kernel
# (``test_sixteen_bit_compound_ops.py`` reads its statements).


def _scaled_products(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.addcmul(x[tile], y[tile], z[tile], value=0.5)
        out[1, tile] = torch.addcmul(x[tile], y[tile], z[tile], value=0.3)
        out[2, tile] = torch.addcdiv(x[tile], y[tile], z[tile], value=0.3)
        out[3, tile] = torch.addcdiv(x[tile], y[tile], z[tile])
    return out


def _negated_products(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.addcmul(x[tile], y[tile], z[tile], value=-1.0)
        out[1, tile] = torch.addcmul(x[tile], y[tile], z[tile], value=0.3)
    return out


def _scaled_differences(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.sub(x[tile], y[tile], alpha=0.3)
        out[1, tile] = torch.rsub(x[tile], y[tile], alpha=0.3)
        out[2, tile] = torch.sub(x[tile], y[tile], alpha=scale)
    return out


def _powers(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] ** 3
        out[1, tile] = x[tile] ** 4
        out[2, tile] = x[tile] ** 5
        out[3, tile] = x[tile] ** -3
    return out


def _interpolations(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.lerp(x[tile], y[tile], 0.3)
        out[1, tile] = torch.lerp(x[tile], y[tile], 0.7)
        out[2, tile] = torch.lerp(x[tile], y[tile], 0.99999999)
        out[3, tile] = torch.lerp(x[tile], y[tile], z[tile])
        out[4, tile] = torch.lerp(x[tile], y[tile], scale)
    return out


# The ends of an interpolation, and the weights at and beside one half, where
# eager's formula switches (the two neighbours of 0.5 in fp32).
WEIGHTS = (0.0, 1.0, 0.5, 0.4999999701976776, 0.5000000596046448)


def _interpolation_ends(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.lerp(x[tile], y[tile], 0.0)
        out[1, tile] = torch.lerp(x[tile], y[tile], 1.0)
        out[2, tile] = torch.lerp(x[tile], y[tile], 0.5)
        out[3, tile] = torch.lerp(x[tile], y[tile], 0.4999999701976776)
        out[4, tile] = torch.lerp(x[tile], y[tile], 0.5000000596046448)
        out[5, tile] = torch.lerp(x[tile], y[tile], w[tile])
        out[6, tile] = torch.lerp(x[tile], y[tile], scale)
    return out


def _zero_dim_operands(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.lerp(x[tile], y[tile], w[()])
        out[1, tile] = torch.addcmul(x[tile], y[tile], w[()], value=0.5)
    return out


@functools.cache
def _sixteen_bit_operands(
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x, y, z = (
        (torch.randn(1 << 14, device=DEVICE, generator=generator) * scale).to(dtype)
        for scale in (8.0, 20.0, 20.0)
    )
    # A product that overflows fp16, and one that is subnormal in it.
    x[0], y[0], z[0] = 0.0, 300.0, 300.0
    x[1], y[1], z[1] = 1.0, 1e-3, 1e-3
    return x, y, z


@functools.cache
def _operands_of(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_sixteen_bit_operands`` for a 16-bit dtype; for fp32 and fp64,
    values with every mantissa bit of the dtype in use (the fp64 product of
    two fp32 values is exact, which hides how it is rounded)."""
    if dtype in (torch.float16, torch.bfloat16):
        return _sixteen_bit_operands(dtype)
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x, y, z = (
        torch.randn(1 << 14, device=DEVICE, generator=generator, dtype=torch.float64)
        .mul(scale)
        .to(dtype)
        for scale in (8.0, 20.0, 20.0)
    )
    # Triton's libdevice.mul_rn flushed the fp32 product to zero.
    x[0], y[0], z[0] = 0, 1e-20, 1e-20
    return x, y, z


# Both backends lower these through the same rule; the Triton kernels did
# not compile (``libdevice.mul_rn`` of 16-bit operands) or took the same
# 16-bit steps.
SIXTEEN_BIT = pytest.mark.parametrize(
    ("backend", "dtype"),
    [
        ("cute", torch.float16),
        ("cute", torch.bfloat16),
        ("triton", torch.float16),
        ("triton", torch.bfloat16),
    ],
    ids=["cute-fp16", "cute-bf16", "triton-fp16", "triton-bf16"],
)


@SIXTEEN_BIT
def test_sixteen_bit_scaled_products_and_quotients_are_eagers(
    backend: str, dtype: torch.dtype
) -> None:
    x, y, z = _sixteen_bit_operands(dtype)
    got = _kernel(_scaled_products, backend)(x, y, z)
    eager = torch.stack(
        [
            torch.addcmul(x, y, z, value=0.5),
            torch.addcmul(x, y, z, value=0.3),
            torch.addcdiv(x, y, z, value=0.3),
            torch.addcdiv(x, y, z),
        ]
    )
    assert bool(_same_bits(got, eager).all())
    # 300 * 300 is an inf in fp16; the fp32 product is not.
    assert bool(got[0, 0].isfinite())


@pytest.mark.parametrize(
    ("backend", "dtype"),
    [
        (backend, dtype)
        for backend in ("cute", "triton")
        for dtype in (torch.float32, torch.float64)
    ],
    ids=lambda value: str(value).removeprefix("torch."),
)
def test_a_scaled_product_is_rounded_before_it_is_scaled(
    backend: str, dtype: torch.dtype
) -> None:
    # torch.addcmul(x, y, z, value=-1) is fma(-1, y * z, x) of the rounded
    # product.  The CuTe kernel's product was a plain one, which the device
    # compiler fused into the difference: x - y * z rounded once, another
    # value in a quarter of the elements.
    x, y, z = _operands_of(dtype)
    got = _kernel(_negated_products, backend)(x, y, z)
    eager = torch.stack(
        [torch.addcmul(x, y, z, value=-1.0), torch.addcmul(x, y, z, value=0.3)]
    )
    assert bool(_same_bits(got, eager).all())


@SIXTEEN_BIT
def test_sixteen_bit_scaled_differences_are_eagers(
    backend: str, dtype: torch.dtype
) -> None:
    x, y, _ = _sixteen_bit_operands(dtype)
    got = _kernel(_scaled_differences, backend)(x, y, 0.3)
    # One fma, as eager's: Inductor's lowering is a product and a difference.
    fused = torch.sub(x, y, alpha=0.3)
    assert bool(_same_bits(got[0], fused).all())
    assert bool(_same_bits(got[1], torch.rsub(x, y, alpha=0.3)).all())
    # A host scalar scales in fp32 as well, in the same fma; the kernel
    # rounded it to the dtype and took the product in it (a quarter of the
    # elements).
    assert bool(_same_bits(got[2], fused).all())


@SIXTEEN_BIT
def test_sixteen_bit_powers_are_eagers(backend: str, dtype: torch.dtype) -> None:
    x, _, _ = _sixteen_bit_operands(dtype)
    got = _kernel(_powers, backend)(x)
    # Eager cubes in the dtype (base * base * base), and so does the kernel.
    assert bool(_same_bits(got[0], x**3).all())
    # Its other powers are pow in fp32, rounded once; the kernel multiplies
    # in fp32, which rounds to the same 16-bit value but for a rare element
    # next to a rounding boundary.  Products in the dtype were another value
    # in nearly half of the elements.
    for row, exponent in ((1, 4), (2, 5), (3, -3)):
        eager = x**exponent
        differs = ~_same_bits(got[row], eager)
        assert int(differs.sum()) <= x.numel() // 100, exponent
        steps = got[row].view(torch.int16).int() - eager.view(torch.int16).int()
        assert bool((steps[differs].abs() <= 1).all()), exponent


@SIXTEEN_BIT
def test_sixteen_bit_interpolations_are_eagers(
    backend: str, dtype: torch.dtype
) -> None:
    x, y, z = _sixteen_bit_operands(dtype)
    weights = (z * 0.03125).contiguous()  # on both sides of one half
    for scale in (0.3, 0.7):
        got = _kernel(_interpolations, backend)(x, y, weights, scale)
        eager = torch.stack(
            [
                torch.lerp(x, y, 0.3),
                torch.lerp(x, y, 0.7),
                torch.lerp(x, y, 0.99999999),
                torch.lerp(x, y, weights),
                torch.lerp(x, y, scale),
            ]
        )
        assert bool(_same_bits(got, eager).all()), scale


@SIXTEEN_BIT
def test_a_zero_dim_operand_of_another_dtype_is_rounded_first(
    backend: str, dtype: torch.dtype
) -> None:
    # Eager converts a 0-dim fp32 tensor next to 16-bit ones to their dtype
    # (0.3 is 0.30078125 in bf16) before it computes in fp32.
    x, y, _ = _sixteen_bit_operands(dtype)
    w = torch.tensor(0.3, device=DEVICE)
    got = _kernel(_zero_dim_operands, backend)(x, y, w)
    eager = torch.stack([torch.lerp(x, y, w), torch.addcmul(x, y, w, value=0.5)])
    assert bool(_same_bits(got, eager).all())


@pytest.mark.parametrize(
    ("backend", "dtype"),
    [
        (backend, dtype)
        for backend in ("cute", "triton")
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ],
    ids=lambda value: str(value).removeprefix("torch."),
)
def test_interpolations_at_the_ends_and_beside_one_half_are_eagers(
    backend: str, dtype: torch.dtype
) -> None:
    # A weight of 0 gives ``start`` and a weight of 1 ``end``; at one half
    # the formula changes.  A Python number, a tensor of weights and a
    # scalar kernel argument, for each float dtype.
    x, y, _ = _sixteen_bit_operands(dtype)
    weights = torch.tensor(WEIGHTS, device=DEVICE, dtype=torch.float64)
    weights = weights.repeat(x.numel() // len(WEIGHTS) + 1)[: x.numel()].to(dtype)
    for scale in WEIGHTS:
        got = _kernel(_interpolation_ends, backend)(x, y, weights, scale)
        eager = torch.stack(
            [
                *(torch.lerp(x, y, weight) for weight in WEIGHTS),
                torch.lerp(x, y, weights),
                torch.lerp(x, y, scale),
            ]
        )
        assert bool(_same_bits(got, eager).all()), scale
    assert torch.equal(got[0], x)
    assert torch.equal(got[1], y)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_an_interpolation_ends_at_its_end(backend: str) -> None:
    # Eager's formula for a weight of one half or more is
    # end - (end - start) * (1 - weight), which is ``end`` at a weight of 1
    # (and at 0.99999999, which is 1 in fp32);
    # start + weight * (end - start) is 0 here.
    start = torch.full([128], 1e8, device=DEVICE)
    end = torch.ones(128, device=DEVICE)
    got = _kernel(_interpolations, backend)(start, end, torch.ones_like(start), 1.0)
    assert bool((got[2:] == 1.0).all())


# Weights that are numbers when the kernel is compiled and no numbers when it
# is traced.  Eager reads a scalar weight in fp32 next to fp16, bf16 and fp32
# tensors, and takes ``1 - weight`` and the comparison with one half of that
# fp32 number.  1.7: its complement taken in doubles, -0.7, is another fp32
# number (0.69999999) than ``1 - fp32(1.7)`` (0.70000005).  0.49999999: one
# half in fp32, where eager's formula changes, and below it as a double.
# 0.3: the formula of a small weight, which has no complement.
TUNED_WEIGHTS = (1.7, 0.49999999, 0.3)


def _interpolations_by_a_tunable(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    weight = hl.register_tunable("weight", EnumFragment(TUNED_WEIGHTS))
    for tile in hl.tile(x.size(0)):
        inner = hl.register_tunable("inner_weight", EnumFragment(TUNED_WEIGHTS))
        out[0, tile] = torch.lerp(x[tile], y[tile], weight)
        out[1, tile] = torch.lerp(x[tile], y[tile], inner)
        out[2, tile] = torch.lerp(x[tile], y[tile], weight * 1.0)
    return out


@pytest.mark.parametrize(
    ("backend", "dtype"),
    [
        (backend, dtype)
        for backend in ("cute", "triton")
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ],
    ids=lambda value: str(value).removeprefix("torch."),
)
def test_an_interpolation_by_a_tunable_is_eagers(
    backend: str, dtype: torch.dtype
) -> None:
    # A tunable registered before the loop, one registered in it, and a host
    # value computed from one: constants of the generated code, which a
    # backend must not fold in another precision than the tensor's.
    x, y, _ = _sixteen_bit_operands(dtype)
    forms = ("before the loop", "in the loop", "times 1.0")
    for weight in TUNED_WEIGHTS:
        kernel = helion.kernel(
            _interpolations_by_a_tunable,
            backend=backend,
            config=helion.Config(block_sizes=[128], weight=weight, inner_weight=weight),
            static_shapes=True,
            ignore_warnings=[exc.FastMathUnused],
        )
        got = kernel(x, y)
        eager = torch.lerp(x, y, weight)
        for row, form in zip(got, forms, strict=True):
            differing = int((~_same_bits(row, eager)).sum())
            assert differing == 0, (weight, form, differing)


def _scaled_differences_of_elements(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        out[0, i] = torch.sub(x[i], y[i], alpha=scale)
        out[1, i] = x[i].sub(y[i], alpha=scale)
        out[2, i] = torch.rsub(x[i], y[i], alpha=scale)
        out[3, i] = torch.sub(x[i], 2.5, alpha=scale)
        out[4, i] = torch.sub(x[i], y[i], alpha=scale) + x[i]
        value = x[i] + 0
        value.sub_(y[i], alpha=scale)
        out[5, i] = value
    return out


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    ids=["fp16", "bf16", "fp32", "fp64"],
)
def test_scaled_differences_of_elements_are_eagers(
    backend: str, dtype: torch.dtype
) -> None:
    """``torch.sub`` and ``torch.rsub`` of the 0-dim elements of an
    ``hl.grid`` with a scalar kernel argument for ``alpha``: eager's fma, as
    for tiles, and a 16-bit one rounded before the next operation reads it.
    The kernels did not compile (``test_symbolic_alpha.py``); the in-place
    method did, to an fp32 product and difference for a 16-bit dtype."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x, y = (
        (torch.randn(512, dtype=torch.float64, device=DEVICE, generator=generator) * 8)
        .to(dtype)
        .contiguous()
        for _ in range(2)
    )
    # A kernel's scalar argument is a float32.
    scale = 0.30000001192092896
    # An hl.grid has no block size for CONFIG to set.
    kernel = helion.kernel(
        _scaled_differences_of_elements,
        backend=backend,
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.FastMathUnused],
    )
    got = kernel(x, y, scale)
    difference = torch.sub(x, y, alpha=scale)
    eager = torch.stack(
        [
            difference,
            difference,
            torch.rsub(x, y, alpha=scale),
            torch.sub(x, 2.5, alpha=scale),
            difference + x,
            (x + 0).sub_(y, alpha=scale),
        ]
    )
    assert bool(_same_bits(got, eager).all())
