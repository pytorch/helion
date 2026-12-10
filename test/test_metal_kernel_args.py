"""How a Metal kernel's host values reach its MSL: a 0-dim tensor binds as
a buffer its loads index, a baked float is a literal MSL compiles, and an
argument named like the phase helpers' namespace is renamed.  Binds CPU
tensors only; ``test_metal.py`` runs a 0-dim tensor's kernel."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import cast
import unittest
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion._compiler.metal.metal_jit import _constexpr_decl
from helion._compiler.metal.metal_jit import _MetalKernel
from helion._compiler.metal.runtime_sizes import LaunchSizes
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal import scale_by_0dim
import helion.language as hl

if TYPE_CHECKING:
    from helion._compiler.metal.export import MetalLaunch

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def double_phase_named(helion_phase: torch.Tensor) -> torch.Tensor:
    """Twice its argument, named like the phase helpers' namespace."""
    out = torch.empty_like(helion_phase)
    for tile in hl.tile(helion_phase.size(0)):
        out[tile] = helion_phase[tile] * 2.0
    return out


def _binding_limit_kernel(inputs: int, *, sized: bool = False) -> _MetalKernel:
    names = [f"x{i}" for i in range(inputs)]
    arguments = ", ".join((*names, "out", "scale", *(("n",) if sized else ())))
    lines = [
        "from helion._compiler.metal.metal_jit import metal_jit",
        "@metal_jit",
        f"def binding_limit({arguments}):",
        "    index = tid[0]",
        "    value = scale * n" if sized else "    value = scale",
        *(f"    value = value + tl.load({name} + index, None)" for name in names),
        "    tl.store(out + index, value, None)",
        "",
    ]
    return cast("_MetalKernel", PyCodeCache.load("\n".join(lines)).binding_limit)


def _sized_launch(inputs: int) -> MetalLaunch:
    """A launch of ``inputs`` inputs and an output that reads at run time, as
    a kernel compiled with dynamic shapes does, its ``n``: ``x0``'s size,
    which MLX binds as ``x0_shape``."""
    size = sympy.Symbol("s0", integer=True, positive=True)
    names = [*(f"x{i}" for i in range(inputs)), "out"]
    args = (*(torch.empty(32) for _ in names), 2.0, 32)
    kernel = _binding_limit_kernel(inputs, sized=True)
    return dataclasses.replace(
        kernel.capture((1,), (32, 1, 1), args, (inputs + 1, inputs + 2)),
        sizes=LaunchSizes(
            sizes={size: ("x0", 0)},
            grid=(sympy.Integer(1),) * 3,
            shapes=dict.fromkeys(names, (size,)),
            computed={"n": size},
            reads={size: ("x0", 0)},
        ),
    )


class TestKernelArgs(unittest.TestCase):
    def test_0dim_tensor_binds_as_a_buffer(self) -> None:
        args = (torch.randn(64), torch.tensor(0.5))
        msl = render_msl(scale_by_0dim, args, helion.Config(block_sizes=[64]))
        self.assertIn("device float* s [[buffer(1)]]", msl)
        self.assertIn("s[0]", msl)

    def test_baked_float_is_a_literal(self) -> None:
        """A baked float compiles whatever its value: MSL spells infinities
        and NaN with macros, not as ``repr`` writes them."""
        for value, literal in (
            (0.5, "0.5"),
            (float("inf"), "INFINITY"),
            (float("-inf"), "-INFINITY"),
            (float("nan"), "NAN"),
        ):
            with self.subTest(value=value):
                self.assertEqual(
                    _constexpr_decl("f", value), f"constexpr float f = {literal};"
                )

    def test_direct_binding_limit_counts_by_value_scalars(self) -> None:
        grid, block = (1,), (32, 1, 1)
        with patch.object(torch.mps, "compile_shader", create=True) as compile_shader:
            args = (*(torch.empty(32) for _ in range(30)), 2.0)
            _binding_limit_kernel(29).launch(grid, block, args, (30,))
            compile_shader.assert_called_once()
            self.assertIn(
                "constant float& scale [[buffer(30)]]", compile_shader.call_args.args[0]
            )

            compile_shader.reset_mock()
            args = (*(torch.empty(32) for _ in range(31)), 2.0)
            kernel = _binding_limit_kernel(30)
            captured = kernel.capture(grid, block, args, (31,))
            self.assertIn("constant float& scale [[buffer(31)]]", captured.source)
            self.assertEqual(captured.arguments[-1].binding, "scalar")
            mlx = captured.to_mlx(init_value=None)
            self.assertEqual((len(mlx.input_names), len(mlx.output_names)), (30, 1))
            self.assertIn("const float scale = 2.0;", mlx.header)
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported, "requires 32 direct buffer slots.*31"
            ):
                kernel.launch(grid, block, args, (31,))
            compile_shader.assert_not_called()

    def test_mlx_binding_limit_counts_buffers_and_shapes(self) -> None:
        args = (*(torch.empty(32) for _ in range(32)), 2.0)
        captured = _binding_limit_kernel(31).capture((1,), (32, 1, 1), args, (32,))
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            r"requires 32 direct buffer slots \(tensors: 32, shapes: 0\).*31",
        ):
            captured.to_mlx(init_value=None)
        mlx = _sized_launch(29).to_mlx(init_value=None)
        self.assertIn("x0_shape[0]", mlx.source)
        self.assertNotIn("x1_shape", mlx.source)
        self.assertEqual(len(mlx.input_names) + len(mlx.output_names), 30)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            r"requires 32 direct buffer slots \(tensors: 31, shapes: 1\)",
        ):
            _sized_launch(30).to_mlx(init_value=None)

    def test_phase_namespace_argument(self) -> None:
        """An argument named like the phase helpers' namespace reaches a
        kernel without hl.barrier() renamed, which renders without the
        phase helpers."""
        msl = render_msl(
            double_phase_named, (torch.randn(64),), helion.Config(block_sizes=[64])
        )
        self.assertNotIn("helion_phase [[buffer(0)]]", msl)
        self.assertNotIn("namespace helion_phase", msl)


if __name__ == "__main__":
    unittest.main()
