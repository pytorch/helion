"""A 16-bit matmul operand that rounds a float32 load, read as the float32
view it rounds (``mpp_matmul._Operand.narrowed``), on the GPU: each form
(a lane's element reads, the 16x16 atom's vector reads, staged tiles, MPP's
grid run) against float64 from x rounded as ``x.to(dtype)`` rounds it, and
exactly where one product makes each output (``w`` the identity) at
values a rounding other than to nearest even would change."""

from __future__ import annotations

import itertools
import sys
from typing import cast
import unittest

import pytest
import torch

import helion
from helion._compiler.metal.coop_layout import fast_half_inputs
from helion._testing import skipUnlessBackends
from helion._testing.metal import run_with_msl
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import narrowed_codes_mm
from helion._testing.metal_fragment import narrowed_mm
from helion._testing.metal_fragment import narrowed_offset_mm
from helion._testing.metal_fragment import narrowed_reference

DEVICE = "mps"

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires a Metal GPU",
)

#: The forms' configs: a lane's element reads (or the 16x16 atom's vector
#: reads, where the GPU has it), staged tiles loaded a tile ahead, and an
#: MPP grid run over four SIMD groups.
_CONFIGS = {
    "elements": fragment_config([32, 32, 32]),
    "staged": fragment_config(
        [32, 32, 32], metal_fragment_stage=True, range_num_stages=[2]
    ),
    "grid": helion.Config(block_sizes=[64, 32, 64], metal_matmul="mpp", num_warps=4),
}


def _run(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], config: helion.Config
) -> tuple[torch.Tensor, str]:
    out, _, msl = run_with_msl(
        kernel, tuple(a.to(DEVICE) for a in args), config, module_key=repr(config)
    )
    return cast("torch.Tensor", out).cpu(), msl


def _ties(dtype: torch.dtype, m: int, k: int) -> torch.Tensor:
    """x [m, k]: values halfway between two of ``dtype``'s neighbours (and
    a quarter past one), where rounding to nearest even differs from
    truncation and from rounding halves up."""
    bits = 10 if dtype == torch.float16 else 7
    ulp = 2.0**-bits
    picks = torch.tensor([0.5, 1.5, 2.5, 0.25, -0.5, -1.5]) * ulp
    base = torch.tensor([1.0, 2.0, -1.0, 4.0, 0.75])
    grid = (base[:, None] * (1 + picks[None, :])).flatten()
    return grid.repeat(m * k // grid.numel() + 1)[: m * k].reshape(m, k)


@_requires_mps
class TestNarrowedOperandsMPS(unittest.TestCase):
    def test_forms(self) -> None:
        """Each form computes x rounded to the operand's type times the
        weight, to float32's accumulation: a product of two 16-bit values
        is exact in float32, so the bound is float32 rounding of the sum,
        far below what an unrounded x would miss it by."""
        gen = torch.Generator().manual_seed(0)
        for (name, config), dtype in itertools.product(
            _CONFIGS.items(), (torch.float16, torch.bfloat16)
        ):
            with self.subTest(form=name, dtype=dtype):
                x = torch.randn(64, 128, generator=gen)
                codes = torch.randint(-8, 8, (64, 128), generator=gen).to(torch.int8)
                scales = torch.rand(64, generator=gen).to(dtype)
                args = (x, codes, scales)
                out, msl = _run(narrowed_codes_mm, args, config)
                if name == "grid":
                    self.assertIn("const device float* _mst0_x = x + ", msl)
                ref = narrowed_reference(args)
                terms = (
                    (
                        x.to(dtype).double().abs()
                        @ (codes.double().abs() * scales.double()[:, None]).T
                    )
                    .max()
                    .item()
                )
                torch.testing.assert_close(
                    out.double(), ref, rtol=0, atol=2.0**-20 * terms
                )
                unrounded = x.double() @ (codes.to(dtype) * scales[:, None]).double().T
                self.assertGreater(
                    (unrounded - ref).abs().max().item(), 2.0**-16 * terms
                )

    def test_rounds_to_nearest_even(self) -> None:
        """With the identity as the weight each output is one of x's
        elements as the kernel rounds it: equal to ``x.to(dtype)``, ties to
        even, in every form (the grid run's weight the identity's int8
        codes at unit scales)."""
        for (name, config), dtype in itertools.product(
            _CONFIGS.items(), (torch.float16, torch.bfloat16)
        ):
            with self.subTest(form=name, dtype=dtype):
                x = _ties(dtype, 64, 64)
                if name == "grid":
                    codes = torch.eye(64, dtype=torch.int8)
                    args = (x, codes, torch.ones(64).to(dtype))
                    out, _ = _run(narrowed_codes_mm, args, config)
                else:
                    out, _ = _run(narrowed_mm, (x, torch.eye(64).to(dtype)), config)
                self.assertTrue(torch.equal(out, x.to(dtype).float()))

    def test_offset_stays_computed(self) -> None:
        """x's K read at an offset stays a computed operand, rounded by
        its computed form, with the result of x rounded to half."""
        x, w = torch.randn(16, 48), torch.randn(16, 40).half()
        out, msl = _run(narrowed_offset_mm, (x, w), _CONFIGS["elements"])
        self.assertIn("_mpp_fv_0", msl)
        ref = x[:, 8:].half().double() @ w.double().T
        torch.testing.assert_close(out.double(), ref, rtol=0, atol=1e-3)

    @pytest.mark.m5
    def test_atoms(self) -> None:
        """Where the GPU runs the 16x16 atom (an M5), its vector reads take
        x four float32 elements at a time, rounded together."""
        if not fast_half_inputs():
            self.skipTest("the GPU has no 16x16 fragment atom")
        x = _ties(torch.float16, 64, 64)
        w = torch.eye(64).to(torch.float16)
        out, msl = _run(narrowed_mm, (x, w), _CONFIGS["elements"])
        self.assertIn("half4(float4(", msl)
        self.assertTrue(torch.equal(out, x.to(torch.float16).float()))
