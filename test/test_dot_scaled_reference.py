"""``hl.dot_scaled``'s operand and scale decodes: its reference mode
(``HELION_INTERPRET=1`` / ``RefMode.EAGER``).

E2M1 operands pack two K elements per byte, the low nibble first; e4m3 / bf16
operands may be stored as their ``uint8`` / ``uint16`` bit patterns; ``uint8`` /
``int8`` scales are E8M0 exponent bytes (``2 ** (byte - 127)``, NaN for 255),
floating-point scales (``float8_e8m0fnu``, ``float8_e4m3fn``) are the factor
itself, and E4M3 scales are unsigned (UE4M3: the sign bit is ignored).
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing.dot_scaled import decode_e2m1
from helion._testing.dot_scaled import with_sign_bits
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(ref_mode=helion.RefMode.EAGER, autotune_effort="none")
def _reference(
    a: torch.Tensor,
    sa: torch.Tensor,
    b: torch.Tensor,
    sb: torch.Tensor,
    fmt: hl.constexpr,
) -> torch.Tensor:
    m, _ = a.shape
    n = b.shape[0]
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for row, col in hl.tile([m, n]):
        out[row, col] = hl.dot_scaled(
            a[row, :], sa[row, :], fmt, b[col, :].T, sb[col, :], fmt
        )
    return out


def _nvfp4_reference(*args: torch.Tensor) -> torch.Tensor:
    return _reference(*args, "e2m1")


def _mxfp8_reference(*args: torch.Tensor) -> torch.Tensor:
    return _reference(*args, "e4m3")


@helion.kernel(ref_mode=helion.RefMode.EAGER, autotune_effort="none")
def _bf16_reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, _ = a.shape
    n = b.shape[0]
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for row, col in hl.tile([m, n]):
        out[row, col] = hl.dot_scaled(
            a[row, :], None, "bf16", b[col, :].T, None, "bf16"
        )
    return out


@helion.kernel(ref_mode=helion.RefMode.EAGER, autotune_effort="none")
def _bf16_e2m1_reference(
    a: torch.Tensor, b: torch.Tensor, sb: torch.Tensor
) -> torch.Tensor:
    m, _ = a.shape
    n = b.shape[0]
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for row, col in hl.tile([m, n]):
        out[row, col] = hl.dot_scaled(
            a[row, :], None, "bf16", b[col, :].T, sb[col, :], "e2m1"
        )
    return out


def _close(out: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(
        out.double(), expected, rtol=1e-5, atol=1e-5 * expected.abs().max().item()
    )


@onlyBackends(["triton", "cute"])
def test_e2m1_operands_and_e4m3_scales() -> None:
    torch.manual_seed(0)
    m, n, k = 8, 16, 64
    with cpu_render_target():
        # 0x22 packs two 1.0 values: a unit-scaled all-ones contraction sums K ones.
        ones = torch.full((m, k // 2), 0x22, dtype=torch.uint8)
        unit = torch.ones((m, k // 16), dtype=torch.float8_e4m3fn)
        out = _nvfp4_reference(ones, unit, ones, unit)
        torch.testing.assert_close(out, torch.full_like(out, float(k)))
        a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8)
        w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        sa = (torch.rand(m, k // 16) * 1.75 + 0.25).to(torch.float8_e4m3fn)
        sw = (torch.rand(n, k // 16) * 1.75 + 0.25).to(torch.float8_e4m3fn)
        packed = _nvfp4_reference(a, sa, w, sw)
        fp4 = torch.float4_e2m1fn_x2
        typed = _nvfp4_reference(a.view(fp4), sa, w.view(fp4), sw)
    expected = (decode_e2m1(a, 1).double() * sa.double().repeat_interleave(16, 1)) @ (
        decode_e2m1(w, 1).double() * sw.double().repeat_interleave(16, 1)
    ).T
    _close(packed, expected)
    torch.testing.assert_close(typed, packed, rtol=0, atol=0)


@onlyBackends(["triton", "cute"])
def test_e8m0_scale_bytes_and_values() -> None:
    torch.manual_seed(0)
    m, n, k = 8, 16, 64
    a = (torch.randn(m, k) * 2).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k) * 2).to(torch.float8_e4m3fn)
    sa = torch.randint(120, 130, (m, k // 32), dtype=torch.uint8)
    sb = torch.randint(120, 130, (n, k // 32), dtype=torch.uint8)
    e8m0 = torch.float8_e8m0fnu
    # Every E8M0 byte, 0 .. 255, as an exponent byte and as a float8_e8m0fnu.
    every = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    ones = torch.ones((16, 16 * 32), dtype=torch.float8_e4m3fn)
    unit = torch.full((16, 16), 127, dtype=torch.uint8)
    # Byte 255 is E8M0's NaN in every storage.
    nan_byte = torch.full((1, 1), 255, dtype=torch.uint8)
    one = torch.ones((1, 32), dtype=torch.float8_e4m3fn)
    with cpu_render_target():
        from_bytes = _mxfp8_reference(a, sa, b, sb)
        from_values = _mxfp8_reference(a, sa.view(e8m0), b, sb.view(e8m0))
        every_bytes = _mxfp8_reference(ones, every.view(16, 16), ones, unit)
        every_values = _mxfp8_reference(
            ones, every.view(16, 16).view(e8m0), ones, unit.view(e8m0)
        )
        # int8 storage of the same bytes (128 .. 255 read as negative integers).
        every_int8 = _mxfp8_reference(
            ones, every.view(16, 16).view(torch.int8), ones, unit.view(torch.int8)
        )
        unit_byte = nan_byte.clone().fill_(127)
        nans = [
            _mxfp8_reference(one, nan_byte.view(dtype), one, unit_byte.view(dtype))
            for dtype in (torch.uint8, torch.int8, e8m0)
        ]
    expected = (a.double() * torch.exp2(sa.double() - 127).repeat_interleave(32, 1)) @ (
        b.double() * torch.exp2(sb.double() - 127).repeat_interleave(32, 1)
    ).T
    _close(from_bytes, expected)
    # Byte 0 is 2 ** -127 (not 0): a row whose scales are all 0, with operands
    # large enough to keep the products normal, is 2 ** -127 times the
    # unit-scale row.
    big = (torch.rand(m, k) * 192 + 64).to(torch.float8_e4m3fn)
    zero_row = torch.full_like(sa, 127)
    zero_row[3] = 0
    unit_b = torch.full_like(sb, 127)
    with cpu_render_target():
        from_zero = _mxfp8_reference(big, zero_row, b, unit_b)
    unit_row = big.double()[3] @ b.double().T
    torch.testing.assert_close(
        from_zero[3].double() * 2.0**127, unit_row, rtol=1e-5, atol=1e-3
    )
    torch.testing.assert_close(from_values, from_bytes, rtol=0, atol=0)
    torch.testing.assert_close(
        every_values, every_bytes, rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(every_int8, every_bytes, rtol=0, atol=0, equal_nan=True)
    # The row of byte 255 (row 15, group 15) is NaN; the other rows are not.
    assert every_bytes[15].isnan().all() and not every_bytes[:15].isnan().any()
    assert all(out.isnan().all() for out in nans)


@onlyBackends(["triton", "cute"])
def test_e4m3_scale_sign_bit_is_ignored() -> None:
    # UE4M3: a scale with its sign bit set counts as its magnitude.
    torch.manual_seed(0)
    m, n, k = 8, 16, 64
    a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8)
    w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    sa = (torch.rand(m, k // 16) * 1.75 + 0.25).to(torch.float8_e4m3fn)
    sw = (torch.rand(n, k // 16) * 1.75 + 0.25).to(torch.float8_e4m3fn)
    signed_sa = with_sign_bits(sa)
    signed_sw = with_sign_bits(sw, slice(None, None, 2))
    with cpu_render_target():
        unsigned = _nvfp4_reference(a, sa, w, sw)
        signed = _nvfp4_reference(a, signed_sa, w, signed_sw)
    assert (signed_sa.float() < 0).all() and (signed_sw.float() < 0).any()
    torch.testing.assert_close(signed, unsigned, rtol=0, atol=0)


@onlyBackends(["triton", "cute"])
def test_float_operands_stored_as_bit_patterns() -> None:
    # e4m3 data as uint8 and bf16 data as uint16 decode like the float dtypes.
    torch.manual_seed(0)
    m, n, k = 8, 16, 64
    a = (torch.randn(m, k) * 2).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k) * 2).to(torch.float8_e4m3fn)
    sa = torch.randint(120, 130, (m, k // 32), dtype=torch.uint8)
    sb = torch.randint(120, 130, (n, k // 32), dtype=torch.uint8)
    x = torch.randn(m, k, dtype=torch.bfloat16)
    y = torch.randn(n, k, dtype=torch.bfloat16)
    with cpu_render_target():
        fp8 = _mxfp8_reference(a, sa, b, sb)
        fp8_bits = _mxfp8_reference(a.view(torch.uint8), sa, b.view(torch.uint8), sb)
        bf16 = _bf16_reference(x, y)
        bf16_bits = _bf16_reference(x.view(torch.uint16), y.view(torch.uint16))
    torch.testing.assert_close(fp8_bits, fp8, rtol=0, atol=0)
    torch.testing.assert_close(bf16_bits, bf16, rtol=0, atol=0)
    _close(bf16, x.double() @ y.double().T)


@onlyBackends(["triton", "cute"])
def test_e2m1_decodes_in_float32_under_a_float64_default() -> None:
    # The decode does not follow the default dtype: e2m1 x bf16 stays float32 x float32.
    m, n, k = 8, 16, 64
    w = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
    sw = torch.ones((n, k // 16), dtype=torch.float8_e4m3fn)
    x = torch.ones((m, k), dtype=torch.bfloat16)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with cpu_render_target():
            out = _bf16_e2m1_reference(x, w, sw)
    finally:
        torch.set_default_dtype(default)
    torch.testing.assert_close(out, torch.full((m, n), float(k)))
