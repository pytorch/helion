"""Scalar operands of float16 and bfloat16 ops, run on MPS against eager MPS
bit for bit; ``test_metal_scalar_operands.py`` renders them from fake MPS
tensors without a Metal device.

A Python number beside such an MPS tensor lowers as a literal: Inductor
rounds it on the CPU (``MetalBackend.inductor_lowering_context``).  A float
argument or a 0-dim tensor's load converted to bfloat in a kernel that also
reads it as a float rounds in integer arithmetic
(``lane_fold.round_bf16_scalar_casts``)."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._compiler.inductor_lowering import InductorLowering
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
import helion.language as hl

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]


@helion.kernel(backend="metal", static_shapes=True)
def add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(backend="metal", static_shapes=True)
def add_tenth(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 0.1
    return out


@helion.kernel(backend="metal", static_shapes=True)
def add_true(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + True
    return out


@helion.kernel(backend="metal", static_shapes=True)
def above_tenth(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.where(x[tile] > 0.1, x[tile], 0.0)
    return out


@helion.kernel(backend="metal", autotune_effort="none")
def converted_arguments(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.where(u > s, u, 0.0)
        out[1, tile] = torch.where(u > 0, u, s)
        out[2, tile] = torch.where(u > 0, u, -s)
        out[3, tile] = u * s
    return out


@helion.kernel(backend="metal", autotune_effort="none")
def zero_dim_conversions(s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, y.size(0)], dtype=y.dtype, device=y.device)
    for tile in hl.tile(y.size(0)):
        out[0, tile] = s[()].to(y.dtype) + y[tile]
        out[1, tile] = (y[tile].float() * s[()]).to(y.dtype)
    return out


def _assert_bit_exact(result: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert torch.equal(torch.signbit(result), torch.signbit(expected))


@unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "needs an MPS device",
)
class TestScalarOperands(unittest.TestCase):
    def test_half_plus_int_literal(self) -> None:
        """float16 ``x + 1`` compiles (the literal lowered to an undeclared
        ``zuf0``) and matches eager MPS exactly, with its IR on MPS."""
        x = torch.tensor([-1.0, 0.0, 2.0], dtype=torch.float16, device=DEVICE)
        bound = add_one.bind((x,))
        out = bound.compile_config(helion.Config(block_sizes=[4]))(x)
        self.assertEqual(out.device.type, "mps")
        torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
        self.assertEqual(out.tolist(), [0.0, 1.0, 3.0])
        devices = {
            node.meta["lowering"].buffer.get_device().type
            for graph in bound.host_function.device_ir.graphs
            for node in graph.graph.nodes
            if isinstance(node.meta.get("lowering"), InductorLowering)
        }
        self.assertEqual(devices, {"mps"})

    def test_rounded_literals(self) -> None:
        """Literals the 16-bit dtypes cannot hold (0.1), a bool and a
        comparison, which rounds its literal on every device, match eager MPS
        bit for bit in float16 and bfloat16."""
        torch.manual_seed(0)
        config = helion.Config(block_sizes=[256])
        for dtype in (torch.float16, torch.bfloat16):
            x = (torch.randn(1024, device=DEVICE) * 4).to(dtype)
            for kernel, ref in (
                (add_tenth, x + 0.1),
                (add_true, x + True),
                (above_tenth, torch.where(x > 0.1, x, 0.0)),
            ):
                with self.subTest(dtype=dtype, kernel=kernel.fn.__name__):
                    out = kernel.bind((x,)).compile_config(config)(x)
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_converted_arguments(self) -> None:
        """A float argument converted to the 16-bit dtype by a compare and
        by a select's fill, of it and of its negation (which the host
        computes), in a kernel that also reads it as a float (a product, at
        float32).  Metal converts such an argument to a bfloat 0; the
        conversion rounds in integer arithmetic instead."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16):
            x = (torch.randn(4096, device=DEVICE) * 4).to(dtype)
            for s in (0.1, -0.15):
                with self.subTest(dtype=dtype, s=s):
                    expected = torch.stack(
                        [
                            torch.where(x > s, x, 0.0),
                            torch.where(x > 0, x, s),
                            torch.where(x > 0, x, -s),
                            x * s,
                        ]
                    )
                    _assert_bit_exact(converted_arguments(x, s), expected)

    def test_zero_dim_tensor_conversions(self) -> None:
        """A 0-dim float tensor converted to bfloat in a kernel that also
        reads it as a float: Metal miscompiles the conversion of its load as
        it does a by-value argument's, so the load rounds the same way."""
        torch.manual_seed(0)
        y = (torch.randn(4096, device=DEVICE) * 2).to(torch.bfloat16)
        for s in (20.993, 0.1, -0.15):
            with self.subTest(s=s):
                scalar = torch.tensor(s, device=DEVICE)
                expected = torch.stack(
                    [
                        scalar.to(torch.bfloat16) + y,
                        (y.float() * scalar).to(torch.bfloat16),
                    ]
                )
                _assert_bit_exact(zero_dim_conversions(scalar, y), expected)


if __name__ == "__main__":
    unittest.main()
