"""``torch.ldexp`` of a float tensor narrower than float64 by an integer one
under Triton.

libdevice has ``ldexp`` for float32 and float64, and Inductor's Triton text
hands it the operand as it is: Triton's compiler refused a kernel with a
float16 or a bfloat16 ``x``, and the float32 function does not scale a
subnormal operand on a device.  The operand is scaled in float64 and the
result rounded once to its dtype, as eager scales it.

The tests read the generated code and run it in Triton's CPU interpreter
(libdevice's ``ldexp`` computed with numpy's); ``test_misc.py`` holds the GPU
check, where Triton's compiler takes the kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.triton import overrides as triton_overrides
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("reads or interprets generated source"),
]


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scaled(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.ldexp(x[tile], n[tile])
    return out


def _code(x: torch.Tensor, n: torch.Tensor) -> str:
    bound = _scaled._bind_isolated((x, n))
    return bound.to_code(bound.config_spec.default_config())


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    """The same bits: the sign of a zero counts, and a NaN equals a NaN."""
    g, w = got.double(), want.double()
    same = ((g == w) & (torch.signbit(g) == torch.signbit(w))) | (g.isnan() & w.isnan())
    return got.dtype == want.dtype and bool(same.all())


def _operands(
    numbers: list[float], exponents: list[int]
) -> tuple[list[float], list[int]]:
    """Every number with every exponent."""
    return (
        [value for value in numbers for _ in exponents],
        [exponent for _ in numbers for exponent in exponents],
    )


_CALL = "libdevice.ldexp({x}, load_1.to(tl.int32))"
_IN_FLOAT64 = _CALL.format(x="tl.cast(load, tl.float64)")


@pytest.mark.parametrize(
    ("dtype", "text"),
    [
        (torch.float16, f"tl.cast({_IN_FLOAT64}, tl.float16)"),
        (torch.bfloat16, f"tl.cast(tl.cast({_IN_FLOAT64}, tl.float32), tl.bfloat16)"),
        (torch.float32, f"tl.cast({_IN_FLOAT64}, tl.float32)"),
        (torch.float64, _CALL.format(x="load")),
    ],
    ids=["float16", "bfloat16", "float32", "float64"],
)
def test_an_operand_narrower_than_float64_is_scaled_in_float64(
    cpu_codegen: None, dtype: torch.dtype, text: str
) -> None:
    x = torch.tensor([0.5, 1.5, -3.0, 2.25], dtype=dtype)
    n = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    # A float64 operand goes to libdevice's ldexp as it is, as before.
    assert f"    v_0 = {text}\n" in _code(x, n)


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["float16", "bfloat16", "float32"],
)
def test_a_device_without_float64_keeps_inductors_statement(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    # An XPU device may have no float64.  Scaling in float64 would take from
    # it a float32 kernel that it had, so the statement stays Inductor's.
    x = torch.tensor([0.5, 1.5, -3.0, 2.25], dtype=dtype)
    n = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    with patch.object(triton_overrides, "device_supports_fp64", return_value=False):
        code = _code(x, n)
    assert f"    v_0 = {_CALL.format(x='load')}\n" in code
    assert "tl.float64" not in code


def test_a_float32_ldexp_is_eagers_at_the_ends_of_the_dtype(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interpreter's ldexp is numpy's, which scales a subnormal operand:
    the device's float32 function does not, which ``test_misc.py`` holds."""
    # float32's numbers go from 2**-149 (the least subnormal) to below 2**128.
    tiny, least = 2.0**-126, 2.0**-149
    numbers = [1.0, -1.5, 0.3, 3.4028234663852886e38, -3.4028234663852886e38]
    numbers += [tiny, -tiny, least, -least, tiny / 2, -tiny * 0.75, tiny - least]
    numbers += [0.0, -0.0, float("inf"), float("-inf"), float("nan")]
    exponents = [-(2**31), -100000, -282, -277, -275, -149, -3, -1, 0, 1, 3, 127]
    exponents += [275, 277, 282, 100000, 2**31 - 1]
    values, scales = _operands(numbers, exponents)
    x = torch.tensor(values, dtype=torch.float64).to(torch.float32)
    n = torch.tensor(scales, dtype=torch.int32)
    got = interpret_triton_selection(
        _code(x, n), (x, n), tmp_path / "ldexp.py", monkeypatch, libdevice=True
    )
    assert isinstance(got, torch.Tensor)
    assert _same(got, torch.ldexp(x, n))


def test_a_float16_ldexp_is_eagers_at_the_ends_of_the_dtype(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # float16's numbers go from 2**-24 (the least subnormal) to below 2**16.
    tiny, least = 2.0**-14, 2.0**-24
    numbers = [1.0, -1.5, 0.3, 65504.0, -65504.0, tiny, -tiny, 1.0009765625]
    numbers += [least, -least, tiny / 2, -tiny * 0.75, tiny - least]
    numbers += [0.0, -0.0, float("inf"), float("-inf"), float("nan")]
    exponents = [-(2**31), -100000, -45, -40, -38, -24, -3, -1, 0, 1, 3, 15, 38]
    exponents += [40, 45, 100000, 2**31 - 1]
    values, scales = _operands(numbers, exponents)
    x = torch.tensor(values, dtype=torch.float64).to(torch.float16)
    for exponent_dtype in (torch.int32, torch.int64):
        n = torch.tensor(scales, dtype=exponent_dtype)
        got = interpret_triton_selection(
            _code(x, n), (x, n), tmp_path / "ldexp.py", monkeypatch, libdevice=True
        )
        assert isinstance(got, torch.Tensor)
        assert _same(got, torch.ldexp(x, n)), exponent_dtype


def test_a_bfloat16_ldexp_is_eagers_for_normal_numbers(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal operands with normal, zero and infinite results.  Triton's
    CPU interpreter converts no bfloat16 subnormal (it reads one as zero),
    so those run on a device only."""
    numbers = [1.0, -1.5, 0.30078125, 3.3895313892515355e38, -3.3895313892515355e38]
    numbers += [1.0078125, 0.0, -0.0, float("inf"), float("-inf"), float("nan")]
    exponents = [-(2**31), -100000, -300, -3, -1, 0, 1, 3, 100000, 2**31 - 1]
    values, scales = _operands(numbers, exponents)
    x = torch.tensor(values, dtype=torch.float64).to(torch.bfloat16)
    n = torch.tensor(scales, dtype=torch.int32)
    want = torch.ldexp(x, n)
    # None of the results is a subnormal.
    held = want.float().abs()
    assert bool(((held == 0) | (held >= 2.0**-126) | held.isnan()).all())
    got = interpret_triton_selection(
        _code(x, n), (x, n), tmp_path / "ldexp.py", monkeypatch, libdevice=True
    )
    assert isinstance(got, torch.Tensor)
    assert _same(got, want)
