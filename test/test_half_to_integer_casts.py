"""A value that was cast between bf16 and fp16, and then to an integer.

ptxas merges ``cvt.rn.f16.bf16`` and a ``cvt.rzi.s32.f16`` behind it into one instruction,
which takes the bits of the bf16 value for those of an fp16 one.  So these casts go through
fp32."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessGluon
import helion.language as hl

_INTEGERS = (torch.int8, torch.int16, torch.int32, torch.int64)
_HALVES = ((torch.bfloat16, torch.float16), (torch.float16, torch.bfloat16))


@helion.kernel(autotune_effort="none")
def _cast_twice(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    half: hl.constexpr(object),
) -> None:
    for tile in hl.tile(x.size(0), block_size=16):
        value = x[tile].to(half)
        a[tile] = value.to(a.dtype)
        b[tile] = value.to(b.dtype)
        c[tile] = value.to(c.dtype)
        d[tile] = value.to(d.dtype)


@helion.kernel(autotune_effort="none")
def _fill_and_cast(
    x: torch.Tensor, out: torch.Tensor, half: hl.constexpr(object)
) -> None:
    for i in hl.grid(x.size(0)):
        out[i] = hl.full([], x[i], dtype=half).to(out.dtype)


@helion.kernel(autotune_effort="none")
def _choose_and_cast(
    x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, half: hl.constexpr(object)
) -> None:
    # A 0-d value takes the dtype of the other arm.
    for i in hl.grid(x.size(0)):
        value = torch.where(mask[i : i + 1], x[i], hl.zeros([1], dtype=half))
        out[i] = value.to(out.dtype).sum(-1).to(out.dtype)


@helion.kernel(autotune_effort="none")
def _choose_between_halves(
    x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(x.size(0), block_size=16):
        out[tile] = torch.where(mask[tile], x[tile] * 1.0, y[tile] + 0.0)


@helion.kernel(autotune_effort="none")
def _cast_a_packed_load(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0), block_size=16):
        lanes = hl.load_bfloat16_x16_to_float16(x, tile.index)
        for i in hl.static_range(16):
            out[tile, i] = lanes[i].to(out.dtype)


def _all_values(dtype: torch.dtype) -> torch.Tensor:
    return torch.arange(-(2**15), 2**15, device=DEVICE).to(torch.int16).view(dtype)


_ONLY_FOR_PTXAS = skipIfTileIR("its casts do not go through fp32")


@onlyBackends(["triton", "cute"])
class TestHalfToIntegerCasts(RefEagerTestDisabled, TestCase):
    def _check(self, got: torch.Tensor, value: torch.Tensor) -> None:
        whole = value.to(torch.float64).trunc()
        limits = torch.iinfo(got.dtype)
        fits = (whole >= limits.min) & (whole < float(limits.max + 1))
        self.assertGreater(int(fits.sum()), 2**14)
        torch.testing.assert_close(got[fits], whole[fits].to(got.dtype), rtol=0, atol=0)

    @_ONLY_FOR_PTXAS
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((8, 6), reason="bf16 conversions")
    def test_every_value_of_either_half(self) -> None:
        for source, half in _HALVES:
            x = _all_values(source)
            out = [torch.zeros(x.shape, dtype=d, device=DEVICE) for d in _INTEGERS]
            _cast_twice(x, *out, half)
            filled = torch.zeros(x.shape, dtype=torch.int32, device=DEVICE)
            _fill_and_cast(x, filled, half)
            chosen = torch.zeros(x.shape, dtype=torch.int32, device=DEVICE)
            _choose_and_cast(x, torch.ones_like(x, dtype=torch.bool), chosen, half)
            paths = [f"to {got.dtype}" for got in out] + ["hl.full", "torch.where"]
            for path, got in zip(paths, (*out, filled, chosen), strict=True):
                with self.subTest(source=source, path=path):
                    self._check(got, x.to(half))

    @onlyBackends(["triton"])
    @_ONLY_FOR_PTXAS
    @skipUnlessGluon()
    def test_every_value_that_gluon_selects(self) -> None:
        kernel = helion.kernel(
            _choose_and_cast.fn, backend="gluon", autotune_effort="none"
        )
        for source, half in _HALVES:
            x = _all_values(source)
            out = torch.zeros(x.shape, dtype=torch.int32, device=DEVICE)
            kernel(x, torch.ones_like(x, dtype=torch.bool), out, half)
            with self.subTest(source=source):
                self._check(out, x.to(half))

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((8, 6), reason="bf16 conversions")
    def test_a_selection_of_both_halves_is_an_fp32_one(self) -> None:
        # fp16 holds no 1e30 and no 1e-30.  Triton's own selection is an fp16 one.
        x = torch.tensor([1e30, 1e-30, 1 / 3, 7.0] * 8, device=DEVICE).bfloat16()
        y = torch.tensor([1 / 3, 7.0, 1e-7, 2e4] * 8, device=DEVICE).half()
        mask = torch.arange(32, device=DEVICE) % 3 > 0
        out = torch.zeros(32, device=DEVICE)
        _choose_between_halves(x, y, mask, out)
        self.assertTrue(torch.equal(out, torch.where(mask, x, y)))

    @_ONLY_FOR_PTXAS
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="packed bf16 conversion")
    def test_every_value_of_a_packed_load(self) -> None:
        x = _all_values(torch.bfloat16)
        out = torch.zeros(x.size(0) // 16, 16, dtype=torch.int32, device=DEVICE)
        _cast_a_packed_load(x, out)
        self._check(out.flatten(), x.to(torch.float16))


if __name__ == "__main__":
    pytest.main([__file__])
