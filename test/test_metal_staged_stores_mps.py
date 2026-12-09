"""A SIMD group's byte stores a row at a time, staged in threadgroup memory
and written 8 bytes a lane (``metal/staged_stores.py``), on the GPU: rows
of codes for every lane, the threadgroup's last SIMD groups masked off, 8
and 16 rows a group, and an output that starts one byte into its storage
(the flush's byte copies).  Each is bitwise equal to torch."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import MPS_PROVES_BUFFERS_APART
from helion._testing.metal import STAGE_CONFIG
from helion._testing.metal import kernel_body
from helion._testing.metal import run_with_msl
from helion._testing.metal import stage_codes_rows
from helion._testing.metal import stage_codes_rows_2d
from helion._testing.metal import stage_codes_rows_into
from helion._testing.metal import stage_codes_rows_looped
from helion._testing.metal import stage_codes_rows_pair

DEVICE = "mps"

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)


def _stages(msl: str) -> bool:
    """Whether the kernel flushes staged stores: where this Torch can prove
    its MPS buffers apart (``MPS_PROVES_BUFFERS_APART``); else its stores
    stay as they are."""
    return "_helion_stage_flush8(" in kernel_body(msl)


def _codes(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(x * 4.0), -127.0, 127.0).to(torch.int8)


@_requires_mps
class TestStagedStoresMPS(unittest.TestCase):
    def test_codes_rows(self) -> None:
        """26 groups at 8 a threadgroup: the last threadgroup's 6 SIMD groups
        past the groups flush nothing."""
        g = torch.Generator().manual_seed(0)
        for per in (8, 16):
            with self.subTest(per=per):
                x = (torch.randn(5, 26, per, 32, generator=g) * 20).to(DEVICE)
                out, _, msl = run_with_msl(stage_codes_rows, (x,), STAGE_CONFIG)
                self.assertEqual(_stages(msl), MPS_PROVES_BUFFERS_APART)
                torch.testing.assert_close(out, _codes(x), rtol=0, atol=0)

    def test_looped_and_planar_threadgroups(self) -> None:
        """A loop over a row's groups (the rows reused step after step) and a
        threadgroup of 32 x 2 x 4 threads (SIMD group tid[1] + 2 tid[2])."""
        g = torch.Generator().manual_seed(3)
        x = (torch.randn(5, 26, 8, 32, generator=g) * 20).to(DEVICE)
        for fn, config in (
            (stage_codes_rows_looped, STAGE_CONFIG),
            (stage_codes_rows_2d, helion.Config(block_sizes=[2, 4], num_warps=8)),
        ):
            with self.subTest(fn=fn.__name__):
                out, _, msl = run_with_msl(fn, (x,), config)
                self.assertEqual(_stages(msl), MPS_PROVES_BUFFERS_APART)
                torch.testing.assert_close(out, _codes(x), rtol=0, atol=0)

    def test_interleaved_groups(self) -> None:
        """Two buffers' rows stored side by side, each staged in a region of
        its own."""
        g = torch.Generator().manual_seed(2)
        x = (torch.randn(5, 26, 8, 32, generator=g) * 20).to(DEVICE)
        (out, neg), _, msl = run_with_msl(stage_codes_rows_pair, (x,), STAGE_CONFIG)
        # the helper's definition and the two flushes
        flushes = 3 if MPS_PROVES_BUFFERS_APART else 0
        self.assertEqual(msl.count("_helion_stage_flush8("), flushes)
        torch.testing.assert_close(out, _codes(x), rtol=0, atol=0)
        torch.testing.assert_close(
            neg, (-_codes(x).float()).to(torch.int8), rtol=0, atol=0
        )

    def test_codes_rows_one_byte_in(self) -> None:
        """An output one byte into its storage: each chunk's device address is
        off 8 bytes, so the flush copies its bytes one at a time; at 0 the
        chunks are 8-byte stores."""
        g = torch.Generator().manual_seed(1)
        x = (torch.randn(5, 26, 8, 32, generator=g) * 20).to(DEVICE)
        for offset in (0, 1):
            with self.subTest(offset=offset):
                base = torch.full(
                    (x.numel() + offset,), -77, dtype=torch.int8, device=DEVICE
                )
                out = base[offset:].view(x.shape)
                got, _, msl = run_with_msl(
                    stage_codes_rows_into, (x, out), STAGE_CONFIG
                )
                self.assertEqual(_stages(msl), MPS_PROVES_BUFFERS_APART)
                torch.testing.assert_close(got, _codes(x), rtol=0, atol=0)
                if offset:
                    self.assertEqual(int(base[0]), -77)


if __name__ == "__main__":
    unittest.main()
