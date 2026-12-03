"""``:`` slices over packed 4-bit codes, run on an Apple GPU against torch;
``test_metal_words.py`` renders the same kernels on CPU tensors.  Each
result is one float32 rounding of exact inputs, or exact, so outputs match
torch's on the CPU bit for bit."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal_words import dequant_rows
from helion._testing.metal_words import strided_positions
from helion._testing.metal_words import table_columns
from helion._testing.metal_words import word_scales

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)

DEVICE = "mps"
F32 = torch.float32
F64 = torch.float64


def _run(
    kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config
) -> torch.Tensor:
    out = kernel.bind(args).compile_config(config)(*args)
    torch.mps.synchronize()
    return out.cpu()


def _exact(out: torch.Tensor, ref: torch.Tensor) -> None:
    torch.testing.assert_close(out, ref.to(out.dtype), rtol=0, atol=0)


@_requires_mps
class TestColonArange(unittest.TestCase):
    """``hl.arange(n)`` over the whole extent of a ``:`` dim is that dim's
    index (``free_arange._reduction_dim_index``)."""

    def test_gathers_by_position(self) -> None:
        """Element e's word (e // 8), nibble (e % 8) and group scale (e // 32)
        of a row of 16 words, and each word's group scale (w // 4), at 37
        rows: a tail tile at the default config and at one SIMD group."""
        g = torch.Generator().manual_seed(0)
        words = torch.randint(
            -(2**31), 2**31 - 1, (37, 16), generator=g, dtype=torch.int32
        )
        scales = (torch.rand(37, 4, generator=g) * 4 - 2).to(torch.float16)
        e = torch.arange(128)
        codes = (words[:, e // 8] >> ((e % 8) * 4)) & 15
        rows_ref = codes.to(F64) * scales[:, e // 32].to(F64)
        small = torch.randint(-(2**20), 2**20, (37, 16), generator=g, dtype=torch.int32)
        words_ref = small.to(F32) * scales[:, torch.arange(16) // 4].to(F32)
        for config in (
            helion.Config(block_sizes=[16]),
            helion.Config(block_sizes=[8], num_warps=1),
        ):
            with self.subTest(config=config):
                args = (words.to(DEVICE), scales.to(DEVICE))
                _exact(_run(dequant_rows, args, config), rows_ref)
                args = (small.to(DEVICE), scales.to(DEVICE))
                _exact(_run(word_scales, args, config), words_ref)

    def test_masked_positions_and_offsets(self) -> None:
        """A ':' dim of 100, which walks positions past its extent, gathers
        a table of 100 entries by position; a range with a start and a step."""
        g = torch.Generator().manual_seed(1)
        x = torch.randn(37, 100, generator=g)
        table = torch.randn(100, generator=g)
        config = helion.Config(block_sizes=[16])
        _exact(_run(table_columns, (x.to(DEVICE), table.to(DEVICE)), config), x * table)
        x = torch.randn(37, 128, generator=g).round()
        ref = x.to(F64) + (16 + 2 * torch.arange(128, dtype=F64))
        _exact(_run(strided_positions, (x.to(DEVICE),), config), ref)
