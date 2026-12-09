"""``metal_blocked_slices`` on the GPU: row sums whose slice walks in
blocked lanes, whole and ragged, and a chunked one-token attention whose
head dim does, against torch (float64 on the CPU for the attention)."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import chunk_attention
from helion._testing.metal import chunk_attention_reference
from helion._testing.metal import merge_chunks
from helion._testing.metal import run_with_msl
from helion._testing.metal import slice_row_sums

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


@_requires_mps
class TestBlockedSlicesMPS(unittest.TestCase):
    def test_row_sums(self) -> None:
        """128 positions on 32 threads, 4 whole lanes each, and 100, whose
        last blocks are masked past the slice, blocked and strided."""
        gen = torch.Generator().manual_seed(0)
        for h in (128, 100):
            x = torch.randn(37, h, generator=gen).to(DEVICE)
            for blocked in (False, True):
                with self.subTest(h=h, blocked=blocked):
                    config = helion.Config(
                        block_sizes=[1], num_warps=1, metal_blocked_slices=blocked
                    )
                    out, _, msl = run_with_msl(
                        slice_row_sums, (x,), config, module_key=f"{h}-{blocked}"
                    )
                    self.assertEqual("(tid[0] * 4)" in msl, blocked)
                    torch.testing.assert_close(out, x.sum(-1))

    def test_chunk_attention(self) -> None:
        """Two heads of four rows over 300 keys in chunks of 64, the last
        chunk and the last slot tile partial: float32 queries over a
        float16 cache, and bfloat16 throughout."""
        gen = torch.Generator().manual_seed(0)
        for q_dtype, kv_dtype in (
            (torch.float32, torch.float16),
            (torch.bfloat16, torch.bfloat16),
        ):
            q = (torch.randn(2, 4, 128, generator=gen) / 4).to(DEVICE, q_dtype)
            k, v = (
                torch.randn(2, 300, 128, generator=gen).to(DEVICE, kv_dtype)
                for _ in range(2)
            )
            ref = chunk_attention_reference(q, k, v)
            for blocked in (False, True):
                with self.subTest(q=q_dtype, blocked=blocked):
                    config = helion.Config(
                        block_sizes=[8, 4],
                        num_threads=[1, 4],
                        num_warps=4,
                        metal_blocked_slices=blocked,
                    )
                    parts, _, msl = run_with_msl(
                        chunk_attention,
                        (q, k, v, 64),
                        config,
                        module_key=f"{q_dtype}-{blocked}",
                    )
                    self.assertEqual("(tid[0] * 4)" in msl, blocked)
                    out = merge_chunks(*parts).cpu().double()
                    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
