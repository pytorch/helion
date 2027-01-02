"""Read config constants in the precision of each Triton consumer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("interprets generated source"),
]


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scaled_and_filled(x: torch.Tensor, s: float) -> torch.Tensor:
    e = hl.register_tunable("e", EnumFragment((2.5, 0.1)))
    h = e + 0.2
    out = torch.empty([13, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        q = e + 0.3
        f = hl.register_tunable("f", EnumFragment((-0.15, 2.5)))
        mixed = q + f
        u = x[tile]
        out[0, tile] = u * e
        out[1, tile] = torch.full_like(u, e)
        out[2, tile] = u * h
        out[3, tile] = u * q
        out[4, tile] = torch.full_like(u, q)
        out[5, tile] = torch.where(u > 0, q, u)
        out[6, tile] = u * f
        out[7, tile] = u * (f + 0.2)
        out[8, tile] = u * mixed
        out[9, tile] = s * u
        out[10, tile] = e
        out[11, tile] = 0.1
        out[12, tile] = u * (mixed + mixed)
    return out


def test_a_float_tunable_times_a_float64_tensor_uses_the_double(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(16, dtype=torch.float64) * 0.37 - 3.0
    e, f = 0.1, -0.15
    q = e + 0.3
    args = (x, 0.5)
    bound = _scaled_and_filled._bind_isolated(args)
    config = helion.Config(
        **{**dict(bound.config_spec.default_config()), "e": e, "f": f}
    )
    code = bound.to_code(config)
    assert "tl.full([], e, tl.float64)" in code
    assert "tl.cast(e, tl.float64)" not in code
    assert ": tl.constexpr = " in code
    # A runtime scalar still takes the ordinary device conversion.
    assert "tl.cast(s, tl.float64)" in code
    got = interpret_triton_selection(code, args, tmp_path / "scaled.py", monkeypatch)
    assert isinstance(got, torch.Tensor)
    as_float32 = float(torch.tensor(e, dtype=torch.float32))
    assert as_float32 != e
    assert int((got[0] != x * as_float32).sum()) == x.numel()
    assert torch.equal(got[0], x * e)
    assert torch.equal(got[1], torch.full_like(x, e))
    torch.testing.assert_close(
        got[2:],
        torch.stack(
            [
                x * (e + 0.2),
                x * q,
                torch.full_like(x, q),
                torch.where(x > 0, q, x),
                x * f,
                x * (f + 0.2),
                x * (q + f),
                0.5 * x,
                torch.full_like(x, e),
                torch.full_like(x, 0.1),
                x * ((q + f) + (q + f)),
            ]
        ),
        rtol=0,
        atol=0,
    )


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _two_precisions(x: torch.Tensor) -> torch.Tensor:
    e = hl.register_tunable("e", EnumFragment((1e-40, 2.5)))
    h = e / 2
    out = torch.empty([4, x.size(0)], dtype=torch.float64, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = (u * e).double()
        out[1, tile] = (u * h).double()
        out[2, tile] = u.double() * e
        out[3, tile] = u.double() * h
    return out


def test_subnormal_tunable_does_not_widen_an_fp32_product(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.full((16,), 1e30, dtype=torch.float32)
    bound = _two_precisions._bind_isolated((x,))
    code = bound.to_code(helion.Config(block_sizes=[16], e=1e-40))
    for name in ("e", "h"):
        assert f"tl.full([], {name}, tl.float32)" in code
        assert f"tl.full([], {name}, tl.float64)" in code
    got = interpret_triton_selection(code, (x,), tmp_path / "mixed.py", monkeypatch)
    expected = torch.stack([t * e for t in (x, x.double()) for e in (1e-40, 5e-41)])
    assert not torch.equal(expected[:2], expected[2:])
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_copied_tunable_rounds_before_a_bfloat16_product(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def apply(x):
        e = hl.register_tunable("e", EnumFragment((1e-46, 1.0)))
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            q = e
            out[tile] = x[tile] * q
        return out

    x = torch.full((16,), 2.0**100, dtype=torch.bfloat16)
    bound = apply._bind_isolated((x,))
    code = bound.to_code(helion.Config(block_sizes=[16], e=1e-46))
    got = interpret_triton_selection(code, (x,), tmp_path / "bf16.py", monkeypatch)
    expected = (x.float() * 1e-46).bfloat16()
    assert not torch.equal(expected, (x.double() * 1e-46).bfloat16())
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert "tl.full([], e, tl.float32)" in code


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_negative_zero_stays_constexpr_until_materialization(
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    from triton.runtime.interpreter import interpreter_builder

    @helion.kernel(backend="triton", static_shapes=True)
    def apply(x):
        e = hl.register_tunable("e", EnumFragment((0.1, 1.5)))
        z = hl.register_tunable("z", EnumFragment((0.0, 1.5)))
        h = -z
        out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            f = hl.register_tunable("f", EnumFragment((-0.0, 0.5)))
            u = x[tile]
            out[0, tile] = u * (e + f)
            out[1, tile] = u * ((e + f) + e)
            out[2, tile] = u * f
            out[3, tile] = torch.full_like(u, e * f)
            out[4, tile] = torch.full_like(u, f)
            out[5, tile] = u * h
            out[6, tile] = torch.full_like(u, h)
        return out

    x = torch.arange(16, dtype=dtype) - 8
    bound = apply._bind_isolated((x,))
    code = bound.to_code(helion.Config(block_sizes=[16], e=0.1, f=-0.0, z=0.0))
    # Model Triton versions whose scalar constant builder loses the sign
    # of a zero. Only the final conversion may use an integer bitcast.
    getter = "get_fp64" if dtype == torch.float64 else "get_fp32"
    build = getattr(interpreter_builder, getter)
    monkeypatch.setattr(
        interpreter_builder, getter, lambda x: build(0.0 if x == 0 else x)
    )
    got = interpret_triton_selection(code, (x,), tmp_path / "zero.py", monkeypatch)
    negative_zero = torch.full_like(x, -0.0)
    expected = torch.stack(
        [
            x * 0.1,
            x * 0.2,
            x * -0.0,
            negative_zero,
            negative_zero,
            x * -0.0,
            negative_zero,
        ]
    )
    assert isinstance(got, torch.Tensor)
    bits = torch.int64 if dtype == torch.float64 else torch.int32
    assert torch.equal(got.view(bits), expected.view(bits)), code


def test_tunable_and_runtime_integer_in_double(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def apply(x, m: int):
        e = hl.register_tunable("e", EnumFragment((0.1, 1.5)))
        out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.1, 0.7)))
            g = hl.register_tunable("g", EnumFragment((-1.1, 0.4)))
            u = x[tile]
            out[0, tile] = u * (e + m)
            out[1, tile] = u * (((h + g) + h) + m)
            out[2, tile] = u * ((h + m) * g)
            out[3, tile] = u * (e + x.size(0))
            out[4, tile] = u * (e + (m + 1))
        return out

    x = torch.ones(16, dtype=torch.float64)
    bound = apply._bind_isolated((x, 1))
    code = bound.to_code(helion.Config(block_sizes=[16], e=0.1, h=0.1, g=-1.1))
    for m in (1, 2**25):
        got = interpret_triton_selection(
            code, (x, m), tmp_path / "runtime.py", monkeypatch
        )
        e, h, g = 0.1, 0.1, -1.1
        expected = torch.stack(
            [
                x * (e + m),
                x * (((h + g) + h) + m),
                x * ((h + m) * g),
                x * (e + x.size(0)),
                x * (e + (m + 1)),
            ]
        )
        torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=code)


def test_tunable_with_runtime_division_in_double(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def apply(x, m: int):
        e = hl.register_tunable("e", EnumFragment((0.1, 1.5)))
        out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            h = hl.register_tunable("h", EnumFragment((0.1, 0.7)))
            u = x[tile]
            out[0, tile] = u * (h % m)
            out[1, tile] = u * (e + m // 2)
            out[2, tile] = u * (e + m % 3)
            out[3, tile] = u * (m % h)
            out[4, tile] = u * (h + m // 2)
            out[5, tile] = u * (h + m**2)
            out[6, tile] = u * ((h * 100) % m)
            out[7, tile] = u * (h + (m & 3))
        return out

    x = torch.ones(16, dtype=torch.float64)
    bound = apply._bind_isolated((x, 2))
    code = bound.to_code(helion.Config(block_sizes=[16], e=0.1, h=0.1))
    if helion.Settings().backend == "triton" and compiles_for_nvidia((9, 0)):
        compile_ttgir(code, (x, 2), tmp_path / "compiled.py", capability=(9, 0))
    for m in (2, -5, 7):
        got = interpret_triton_selection(
            code, (x, m), tmp_path / "div.py", monkeypatch, libdevice=True
        )
        e = h = 0.1
        expected = torch.stack(
            [
                x * (h % m),
                x * (e + m // 2),
                x * (e + m % 3),
                x * (m % h),
                x * (h + m // 2),
                x * (h + m**2),
                x * ((h * 100) % m),
                x * (h + (m & 3)),
            ]
        )
        assert isinstance(got, torch.Tensor)
        torch.testing.assert_close(
            got.view(torch.int64), expected.view(torch.int64), rtol=0, atol=0
        )


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _nested(x: torch.Tensor, m: int) -> torch.Tensor:
    e = hl.register_tunable("e", EnumFragment((0.1, 1.5)))
    out = torch.empty([7, x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        f = hl.register_tunable("f", EnumFragment((0.25, 0.5)))
        q = f
        mixed = e + m // 2
        offset = m - row.block_size
        for col in hl.tile(x.size(1), block_size=4):
            out[0, row, col] = x[row, col] * e
            out[1, row, col] = x[row, col] * q
            out[2, row, col] = x[row, col] * mixed
            out[3, row, col] = x[row, col] * (e + offset)
            out[4, row, col] = x[row, col] * (((e + offset) + 1e18) - 1e18)
            out[5, row, col] = x[row, col] * ((q + m * 2**24) - m * 2**24)
            out[6, row, col] = x[row, col] + (((f + m * 2**24) - m * 2**24) > 0.0)
            q = q + 0.5
    return out


def test_only_the_invariant_operand_is_a_constant(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones((2, 8), dtype=torch.float64)
    args = (x, -5)
    bound = _nested._bind_isolated(args)
    code = bound.to_code(helion.Config(block_sizes=[2], e=0.1, f=0.25))
    got = interpret_triton_selection(code, args, tmp_path / "loop.py", monkeypatch)
    assert isinstance(got, torch.Tensor)
    assert torch.equal(got[0], x * 0.1)
    assert torch.equal(got[1, :, :4], x[:, :4] * 0.25)
    assert torch.equal(got[1, :, 4:], x[:, 4:] * 0.75)
    assert torch.equal(got[2], x * (0.1 + (-5 // 2))), code
    # The captured integer still depends on m. The ordered sum keeps
    # the rounding of the large addition before the subtraction.
    factor = 0.1 + (args[1] - 2)
    assert torch.equal(got[3], x * factor), code
    assert torch.equal(got[4], x * ((factor + 1e18) - 1e18)), code
    # The sum must read the current carry. Both values vanish in fp32.
    assert torch.equal(got[5], got[1]), code
    assert torch.equal(got[6], x + 1), code


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _integer_fills(x: torch.Tensor) -> torch.Tensor:
    e = hl.register_tunable("big", EnumFragment((5, 2**62 + 2**38 + 1)))
    h = e + 1
    out = torch.empty([9, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.full_like(u, e)
        out[1, tile] = hl.full([tile], h, dtype=x.dtype)
        out[2, tile] = torch.where(u > 0, u, e)
        out[3, tile] = torch.where(u > 0, h, u)
        out[4, tile] = u.masked_fill(u > 0, e)
        out[5, tile] = u.masked_fill(u > 0, h)
        out[6, tile] = u.masked_fill(u > 0, 2**62 + 2**38 + 1)
        out[7, tile] = torch.full_like(u, 2**62 + 2**38 + 1)
        out[8, tile] = u * (2**62 + 2**38 + 1)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_integer_constants_round_from_the_integer(
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    x = torch.arange(16, dtype=dtype) - 7
    e = 2**62 + 2**38 + 1
    bound = _integer_fills._bind_isolated((x,))
    code = bound.to_code(helion.Config(block_sizes=[16], big=e))
    if dtype is torch.float32:
        for value in ("e", "h", str(e)):
            assert f"tl.cast({value}, tl.float32)" in code
    else:
        assert "tl.float32" not in code
    got = interpret_triton_selection(code, (x,), tmp_path / "ints.py", monkeypatch)
    fill = torch.full_like(x, e)
    if dtype is torch.float32:
        assert fill[0].item() == 2**62 + 2**39
        assert fill[0].item() != torch.full_like(x, float(e))[0].item()
    else:
        assert fill[0].item() == float(e)
    masked = x.masked_fill(x > 0, e)
    expected = torch.stack(
        [
            fill,
            torch.full_like(x, e + 1),
            torch.where(x > 0, x, e),
            torch.where(x > 0, e + 1, x),
            masked,
            x.masked_fill(x > 0, e + 1),
            masked,
            fill,
            x * e,
        ]
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_float64_atomic_values_keep_config_precision(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def deposit(x):
        e = hl.register_tunable("e", EnumFragment((0.1, 2.5)))
        for tile in hl.tile(x.size(1)):
            hl.atomic_add(x, [0, tile], e)
            hl.atomic_add(x, [1, tile], 0.1)
            hl.atomic_add(x, [2, tile], e + 0.2)
        return x

    x = torch.zeros((3, 16), dtype=torch.float64)
    bound = deposit._bind_isolated((x,))
    config = helion.Config(**{**dict(bound.config_spec.default_config()), "e": 0.1})
    code = bound.to_code(config)
    got = interpret_triton_selection(code, (x,), tmp_path / "atomic.py", monkeypatch)
    expected = torch.tensor([0.1, 0.1, 0.1 + 0.2], dtype=x.dtype)
    torch.testing.assert_close(got, expected[:, None].expand_as(x), atol=0, rtol=0)


def test_stack_store_type_is_the_member_dtype(cpu_codegen: None) -> None:
    @helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
    def deposit(x, ptrs, s: float):
        e = hl.register_tunable("e", EnumFragment((0.1, 2.5)))
        for t in hl.tile(x.size(0)):
            members = hl.stacktensor_like(x, ptrs[0])
            members[t] = e
            members[t] = s

    args = (
        torch.empty(16, dtype=torch.float64),
        torch.zeros(1, dtype=torch.uint64),
        0.2,
    )
    bound = deposit._bind_isolated(args)
    code = bound.to_code(helion.Config(block_sizes=[16], e=0.1))
    assert "tl.full([], e, tl.float64)" in code


def test_absolute_value_of_a_tunable_is_read_in_double(
    cpu_codegen: None, tmp_path, monkeypatch
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def apply(x):
        e = hl.register_tunable("e", EnumFragment((-0.1, 2.5)))
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * abs(e)
        return out

    x = torch.ones(16, dtype=torch.float64)
    bound = apply._bind_isolated((x,))
    code = bound.to_code(helion.Config(block_sizes=[16], e=-0.1))
    actual = interpret_triton_selection(
        code, (x,), tmp_path / "abs_float.py", monkeypatch
    )
    torch.testing.assert_close(actual, x * 0.1, atol=0, rtol=0)


@skipIfTileIR("calls libdevice")
def test_a_rounded_tunable_and_runtime_product_uses_double(
    cpu_codegen: None, tmp_path: Path
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def apply(x, m: int):
        out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((0.7, 0.1)))
            u = x[tile]
            out[0, tile] = u * math.floor(e * m)
            out[1, tile] = u * math.ceil(e * m)
            out[2, tile] = u * math.trunc(e * m)
            out[3, tile] = u * (math.floor(e * m) + e)
        return out

    x = torch.ones(16, dtype=torch.float64)
    bound = apply._bind_isolated((x, 10))
    e = 0.7
    code = bound.to_code(helion.Config(block_sizes=[16], e=e))
    for op in ("floor", "ceil", "trunc"):
        assert f"libdevice.{op}(" in code, code
    if compiles_for_nvidia((9, 0)):
        compile_ttgir(code, (x, 10), tmp_path / "rounding.py", capability=(9, 0))


@skipIfTileIR("rounds in libdevice")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.int32])
def test_round_before_integer_arithmetic_and_narrowing(
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def apply(x, m: int, s: float):
        out = torch.empty([11, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1 - 2**-30, 0.7)))
            u = x[t]
            n = math.floor(e * m)
            out[0, t] = u * n
            out[1, t] = u * (n + 1)
            out[2, t] = u * -n
            out[3, t] = u * (n // 2)
            out[4, t] = u * (n % 2)
            out[5, t] = u * math.floor(e * s)
            out[6, t] = torch.addcmul(u, u, u, value=n)
            out[7, t] = torch.full_like(u, math.floor(e * s))
            out[8, t] = u * (n**2)
            out[9, t] = u * (n & 3)
            # m=2 gives just below 1.5 in double, exactly 1.5 in fp32.
            out[10, t] = u * round(e * m - 0.5, ndigits=None)
        return out

    x = torch.ones(16, dtype=dtype)
    e = 1 - 2**-30
    bound = apply._bind_isolated((x, 2, 2.0))
    code = bound.to_code(helion.Config(block_sizes=[16], e=e))
    for m, s in ((2, 2.0), (-3, -3.0), (2, 1 + 2**-29)):
        n = math.floor(e * m)
        expected = torch.stack(
            [
                x * n,
                x * (n + 1),
                x * -n,
                x * (n // 2),
                x * (n % 2),
                x * math.floor(e * s),
                torch.addcmul(x, x, x, value=n),
                torch.full_like(x, math.floor(e * s)),
                x * (n**2),
                x * (n & 3),
                x * round(e * m - 0.5),
            ]
        )
        got = interpret_triton_selection(
            code, (x, m, s), tmp_path / "arithmetic.py", monkeypatch, libdevice=True
        )
        torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=code)
