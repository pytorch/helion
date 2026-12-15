"""``metal_tile_stash`` on the GPU: softmax over rows whose second pass
reads the first pass's loads from registers, at whole and masked tiles, on
fp16, bf16 and fp32 rows holding infinities and large values, against
torch; bfloat bits kept through the stash; and a pass written in place,
which keeps reloading.  A Torch that can't tell which MPS buffers its
allocator owns proves no two apart (``MPS_PROVES_BUFFERS_APART``): there
every pass reloads."""

from __future__ import annotations

import math
import sys
import unittest

import pytest
import torch

import helion
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import MPS_PROVES_BUFFERS_APART
from helion._testing.metal import run_with_msl
from helion._testing.metal import subtract_row_max
import helion.language as hl

DEVICE = "mps"

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def sum_then_copy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's sum, then the row copied, in sibling tile loops."""
    m, n = x.shape
    out = torch.empty_like(x)
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc += x[tile_m, tile_n].to(torch.float32).sum(-1)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n]
        total[tile_m] = acc
    return out, total


_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)


def _rows(rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    """Random rows, the first holding -inf at every other element, the second
    one large value, the third equal values."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(rows, cols, generator=gen) * 4
    x[0, ::2] = float("-inf")
    x[1, cols // 3] = 60.0
    x[2] = 0.5
    return x.to(dtype).to(DEVICE)


@_requires_mps
class TestTileStashMPS(unittest.TestCase):
    def test_softmax_two_pass(self) -> None:
        """Whole 128-element tiles (2176 columns, 17 trips) and a masked last
        tile (2000), on full and partial row blocks (37 rows of 4)."""
        kernel = import_example("softmax").softmax_two_pass
        cases = [
            ((64, 2176), torch.float16, [4, 128]),
            ((37, 2000), torch.float16, [4, 128]),
            ((19, 1024), torch.bfloat16, [1, 128]),
            ((16, 896), torch.float32, [2, 128]),
            ((8, 256), torch.float16, [8, 64]),
        ]
        for shape, dtype, blocks in cases:
            with self.subTest(shape=shape, dtype=dtype, blocks=blocks):
                x = _rows(*shape, dtype)
                config = helion.Config(
                    block_sizes=blocks,
                    num_threads=[0, 32],
                    num_warps=blocks[0],
                    metal_tile_stash=True,
                )
                out, _, msl = run_with_msl(kernel, (x,), config, str(shape))
                self.assertEqual("_stash[" in msl, MPS_PROVES_BUFFERS_APART)
                expected = torch.softmax(x.float(), dim=-1).to(dtype)
                tol = {torch.float32: 1e-5, torch.float16: 2e-3}.get(dtype, 1e-2)
                torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

    def test_bfloat_bits_through_the_stash(self) -> None:
        """A bfloat row summed, then copied from the stash, whose array keeps
        each value as float (``lane_fold.widen_bfloat_lane_arrays``): its
        subnormals, signed zeros, infinities and NaN payloads come out with
        their bits, as the reloading copy's do."""
        specials = torch.tensor(
            [1e-39, -1e-39, 9.2e-41, -9.2e-41, 0.0, -0.0, math.inf, -math.inf]
        ).to(torch.bfloat16)
        payloads = torch.tensor([0x0001, 0x8001, 0x7FC1, 0xFF81], dtype=torch.int32)
        values = torch.cat([specials, payloads.to(torch.int16).view(torch.bfloat16)])
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(37, 300, generator=gen).to(torch.bfloat16)
        x.view(-1)[: values.numel() * 20] = values.repeat(20)
        x[5, 299] = values[8]
        expected = x.view(torch.int16)
        for stash in (False, True):
            config = helion.Config(
                block_sizes=[1, 128, 128],
                num_threads=[0, 32, 32],
                num_warps=1,
                metal_tile_stash=stash,
            )
            with self.subTest(stash=stash):
                (out, _), _, msl = run_with_msl(
                    sum_then_copy, (x.to(DEVICE),), config, f"bits{stash}"
                )
                self.assertEqual("_stash[" in msl, stash and MPS_PROVES_BUFFERS_APART)
                self.assertTrue(torch.equal(out.cpu().view(torch.int16), expected))

    def test_written_in_place_reloads(self) -> None:
        """``y`` is ``x``: each element is read, then written, by its own
        thread, and the shader reloads (no stash), apart it stashes; both
        match torch."""
        config = helion.Config(
            block_sizes=[1, 128, 128],
            num_threads=[0, 32, 32],
            num_warps=1,
            metal_tile_stash=True,
        )
        x = _rows(8, 1024, torch.float16)
        expected = (x.float() - x.float().amax(dim=1, keepdim=True)).half()
        out, _, msl = run_with_msl(subtract_row_max, (x, torch.empty_like(x)), config)
        self.assertEqual("_stash[" in msl, MPS_PROVES_BUFFERS_APART)
        torch.testing.assert_close(out, expected)
        y = x.clone()
        out, _, msl = run_with_msl(subtract_row_max, (y, y), config, "inplace")
        self.assertNotIn("_stash[", msl)
        torch.testing.assert_close(out, expected)
