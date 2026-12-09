"""Arguments named like Metal's generated names: an MPP marker's prefix
does not pass for a matmul, so the stores beside it keep their guards, and
the kernel's thread-position parameters keep their names.  Renders on CPU
tensors."""

from __future__ import annotations

import re
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def update_named_like_a_marker(
    _helion_mpp_c: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``metal_multi_root.update_then_read_in_tiles`` with its updated
    argument named like an MPP marker: each program updates its element in
    place, then a loop's tiles, which take the threads, read it back."""
    out = torch.empty_like(y)
    for t in hl.tile(_helion_mpp_c.size(0)):
        _helion_mpp_c[t] = _helion_mpp_c[t] * 2.0 + 1.0
        for ty in hl.tile(y.size(1)):
            out[t, ty] = y[t, ty] + _helion_mpp_c[t][:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def add_named_like_positions(tid: torch.Tensor, tgid: torch.Tensor) -> torch.Tensor:
    """An elementwise add whose arguments are named like the kernel's
    thread and threadgroup positions."""
    out = torch.empty_like(tid)
    for t in hl.tile(tid.size(0)):
        out[t] = tid[t] + tgid[t]
    return out


class TestMetalMarkerNames(unittest.TestCase):
    def test_arguments_named_like_positions_reach_the_kernel_renamed(
        self,
    ) -> None:
        """``tid`` and ``tgid`` name the kernel's position parameters
        (``MetalBackend.reserved_device_names``): arguments of those names
        bind under other names, so each parameter is declared once."""
        msl = render_msl(
            add_named_like_positions,
            (torch.randn(256), torch.randn(256)),
            helion.Config(block_sizes=[64]),
        )
        start = msl.index("kernel void")
        signature = msl[start : msl.index("{", start)]
        for name in ("tid", "tgid"):
            self.assertEqual(len(re.findall(rf"\b{name}\b", signature)), 1, signature)
        self.assertIn("uint3 tid [[thread_position_in_threadgroup]]", signature)
        self.assertIn("uint3 tgid [[threadgroup_position_in_grid]]", signature)

    def test_marker_named_argument_keeps_the_one_writer_guard(self) -> None:
        """Only a marker call marks a matmul (``multi_root.is_marker_call``):
        the update of an argument named ``_helion_mpp_c`` still lands once,
        on the threads at position 0, between barriers."""
        args = (torch.randn(8), torch.randn(8, 128))
        code = update_named_like_a_marker.bind(args).to_code(
            helion.Config(block_sizes=[1, 64], num_warps=2)
        )
        (store,) = [
            line.strip()
            for line in code.splitlines()
            if "tl.store(_helion_mpp_c" in line
        ]
        self.assertIn("tid[0] == 0", store)
        self.assertIn("helion_device_barrier()", code)


if __name__ == "__main__":
    unittest.main()
