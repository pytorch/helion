from __future__ import annotations

import contextlib
import io
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import TestCase
from helion._testing import onlyBackends
import helion.language as hl


@onlyBackends(["triton", "cute"])
class TestPrintOutputCode(TestCase):
    def test_ref_eager_mode_code_print_error(self):
        """Test that RefEagerModeCodePrintError is raised when using @helion.kernel with both settings"""

        with pytest.raises(exc.RefEagerModeCodePrintError):

            @helion.kernel(
                autotune_effort="none",
                print_output_code=True,
                ref_mode=helion.RefMode.EAGER,
            )
            def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                x, y = torch.broadcast_tensors(x, y)
                out = torch.empty(
                    x.shape,
                    dtype=torch.promote_types(x.dtype, y.dtype),
                    device=x.device,
                )
                for tile in hl.tile(out.size()):
                    out[tile] = x[tile] + y[tile]
                return out

            x = torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE)
            y = torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE)
            torch.testing.assert_close(add(x, y), torch.add(x, y))

    def test_ref_eager_mode_has_no_code_to_return(self):
        """Asking a kernel in reference mode for its generated code says why there is none"""

        @helion.kernel(autotune_effort="none", ref_mode=helion.RefMode.EAGER)
        def double(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * 2
            return out

        x = torch.randn([64], device=DEVICE)
        bound = double.bind((x,))
        config = bound.config_spec.default_config()
        # Every way to the generated code goes through ``to_code``.
        for ask in (
            bound.to_code,
            lambda: bound.to_code(config),
            lambda: bound.to_triton_code(config),
            lambda: bound.compile_config(config),
            lambda: bound.set_config(config),
            lambda: bound.autotune((x,)),
        ):
            with pytest.raises(exc.RefEagerModeCodePrintError):
                ask()
        torch.testing.assert_close(double(x), x * 2)

    def test_normal_mode_code_print(self):
        """Test that output code is in stderr when using @helion.kernel with normal mode"""

        f = io.StringIO()
        with contextlib.redirect_stderr(f):

            @helion.kernel(
                autotune_effort="none",
                print_output_code=True,
                ref_mode=helion.RefMode.OFF,
            )
            def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                x, y = torch.broadcast_tensors(x, y)
                out = torch.empty(
                    x.shape,
                    dtype=torch.promote_types(x.dtype, y.dtype),
                    device=x.device,
                )
                for tile in hl.tile(out.size()):
                    out[tile] = x[tile] + y[tile]
                return out

            x = torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE)
            y = torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE)
            torch.testing.assert_close(add(x, y), torch.add(x, y))

        self.assertNotEqual(
            f.getvalue(),
            "",
            "Output code in stderr should not be empty at normal mode.",
        )


if __name__ == "__main__":
    unittest.main()
