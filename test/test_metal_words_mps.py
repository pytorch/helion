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
from helion._testing.metal import run_with_msl
from helion._testing.metal_words import codes_of
from helion._testing.metal_words import dequant_rows
from helion._testing.metal_words import stacked_k_batched
from helion._testing.metal_words import strided_positions
from helion._testing.metal_words import table_columns
from helion._testing.metal_words import word_scales
from helion._testing.metal_words import words_rhs_batched
from helion._testing.metal_words import words_rhs_k
from helion._testing.metal_words import words_rhs_k_tiled
from helion._testing.metal_words import words_rhs_n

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


def _mpp(**knobs: object) -> helion.Config:
    return helion.Config.from_dict({"metal_matmul": "mpp", **knobs})


def _signs(*shape: int, seed: int) -> torch.Tensor:
    """fp16 values in {-1, 0, 1}: products of them with codes sum exactly in
    float32 (and fit float16) over these shapes."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, shape, generator=g).to(torch.float16)


def _words(*shape: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-(2**31), 2**31 - 1, shape, generator=g, dtype=torch.int32)


def _run_mpp(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], config: helion.Config
) -> torch.Tensor:
    """The kernel's output at ``config``, asserting that MPP ran its op."""
    out, _, msl = run_with_msl(kernel, tuple(a.to(DEVICE) for a in args), config)
    assert "matmul2d<" in msl, msl
    assert isinstance(out, torch.Tensor)
    return out.cpu()


@_requires_mps
class TestStackedOperands(unittest.TestCase):
    """Word tiles' codes stacked into the ``:`` dim of the words as an MPP
    operand's parts (``mpp_matmul._merged_parts``), over the op's whole N
    or K, against float64 products."""

    def test_parts_over_n(self) -> None:
        """p @ codes [K, 128] at 37 rows and a K of 100: tails along M and
        K, whose masks apply to each part; batched over 3 as well."""
        p, words = _signs(37, 100, seed=0), _words(100, 16, seed=1)
        ref = p.to(F64) @ codes_of(words).to(F64)
        for config in (
            _mpp(block_sizes=[16, 16], num_warps=4),
            _mpp(block_sizes=[16, 32], num_warps=2),
        ):
            with self.subTest(config=config):
                _exact(_run_mpp(words_rhs_n, (p, words), config), ref)
        p, words = _signs(3, 37, 100, seed=2), _words(3, 100, 16, seed=3)
        ref = p.to(F64) @ codes_of(words).to(F64)
        config = _mpp(block_sizes=[16, 16], num_warps=4)
        _exact(_run_mpp(words_rhs_batched, (p, words), config), ref)

    def test_batched_parts_over_k(self) -> None:
        """A batched rhs stacked into its K loop's tile, with -w: 3 K tiles,
        tails along M and N."""
        p, w = _signs(2, 37, 96, seed=6), _signs(2, 48, 40, seed=7)
        rhs = torch.stack([w.to(F64), -w.to(F64)], dim=2).reshape(2, 96, 40)
        config = _mpp(block_sizes=[16, 32, 32], num_warps=4)
        _exact(_run_mpp(stacked_k_batched, (p, w), config), p.to(F64) @ rhs)

    def test_parts_over_k(self) -> None:
        """q [37, 128] @ codes^T of 100 keys' words: tails along M and N."""
        q, words = _signs(37, 128, seed=4), _words(100, 16, seed=5)
        ref = q.to(F64) @ codes_of(words).to(F64).T
        for config in (
            _mpp(block_sizes=[16, 32], num_warps=4),
            _mpp(block_sizes=[16, 16], num_warps=2),
        ):
            with self.subTest(config=config):
                _exact(_run_mpp(words_rhs_k, (q, words), config), ref)
        # A wide op (256 rows) over the K-major staged rhs, q [300, 128].
        q = _signs(300, 128, seed=8)
        config = _mpp(block_sizes=[256, 32], num_warps=4)
        with self.subTest(config=config):
            ref = q.to(F64) @ codes_of(words).to(F64).T
            _exact(_run_mpp(words_rhs_k, (q, words), config), ref)


@_requires_mps
class TestKMajor(unittest.TestCase):
    """Stacked rhs operands merged into K, against float64 products: from a
    ``:`` slice, staged K-major and read transposed
    (``TestStackedOperands.test_parts_over_k``); over a K loop's tile, staged
    row-major (``mpp_matmul._stacked_from_slice``)."""

    def test_tiled_k(self) -> None:
        """Codes stacked into a K loop's tile of words, x [37, 8 KW], staged
        row-major: a K tail (KW = 13) and whole K tiles, at two tiles."""
        for kw, config in (
            (16, _mpp(block_sizes=[4, 16, 32], num_warps=4)),
            (13, _mpp(block_sizes=[4, 16, 32], num_warps=4)),
            (16, _mpp(block_sizes=[2, 16, 16], num_warps=2)),
        ):
            x, words = _signs(37, 8 * kw, seed=kw), _words(kw, 40, seed=kw + 1)
            ref = x.to(F64) @ codes_of(words.T).T.to(F64)
            with self.subTest(kw=kw, config=config):
                _exact(_run_mpp(words_rhs_k_tiled, (x, words), config), ref)
