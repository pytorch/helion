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
from helion._testing.metal_words import words_attention
from helion._testing.metal_words import words_attention_whole
from helion._testing.metal_words import words_rhs_batched
from helion._testing.metal_words import words_rhs_k
from helion._testing.metal_words import words_rhs_k_specialized
from helion._testing.metal_words import words_rhs_k_tiled
from helion._testing.metal_words import words_rhs_n
from helion._testing.metal_words import words_two_matmuls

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

    def test_parts_over_a_specialized_dim(self) -> None:
        """words_rhs_k under dynamic shapes, the words' dim fixed by
        hl.specialize: one binding at two key counts."""
        q = _signs(37, 128, seed=9)
        config = _mpp(block_sizes=[16, 32], num_warps=4)
        keys = [_words(n, 16, seed=n) for n in (100, 75)]
        for words in keys:
            with self.subTest(n=words.size(0)):
                ref = q.to(F64) @ codes_of(words).to(F64).T
                _exact(_run_mpp(words_rhs_k_specialized, (q, words), config), ref)
        bound = words_rhs_k_specialized.bind((q.to(DEVICE), keys[0].to(DEVICE)))
        assert words_rhs_k_specialized.bind((q.to(DEVICE), keys[1].to(DEVICE))) is bound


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


def _cache_values(words: torch.Tensor, pairs: torch.Tensor, qat: bool) -> torch.Tensor:
    """The values ``words_attention`` dequantizes from words [S, G, 16] and
    pairs [S, G, 8]: float32 per element, rounded to float16."""
    c = codes_of(words).to(F32)
    a = pairs[..., 0::2].to(F32).repeat_interleave(32, -1)
    b = pairs[..., 1::2].to(F32).repeat_interleave(32, -1)
    return ((c + b) * a if qat else c * a + b).to(torch.float16)


@_requires_mps
class TestLaneSink(unittest.TestCase):
    """A ``:`` dim's lanes run inside the K loop that holds the MPP ops
    (``mpp_matmul._sink_lane_loop``, ``_distribute_lane_loop``,
    ``_Replicas.spread_nest``), against float64 references."""

    def test_two_ops_in_the_k_loop(self) -> None:
        """(q @ K^T) @ V over 100 keys' words at 37 rows: tails along the
        rows and the keys, at three tiles."""
        q = _signs(37, 128, seed=6)
        kw, vw = _words(100, 16, seed=7), _words(100, 16, seed=8)
        s = (q.to(F64) @ codes_of(kw).to(F64).T).to(torch.float16)
        ref = s.to(F64) @ codes_of(vw).to(F64)
        # The last two stage the words in blocks of 4 per thread, their
        # loads issued first and four words a load (``TestLaneSink`` of
        # ``test_metal_words.py``), the words' rows one element off a vector
        # in the last (each run then loads its lanes).
        blocked = _mpp(block_sizes=[16, 64], num_warps=8, num_threads=[16, 16])
        for config, offset in (
            (_mpp(block_sizes=[16, 32], num_warps=4), 0),
            (_mpp(block_sizes=[16, 64], num_warps=4), 0),
            (_mpp(block_sizes=[16, 32], num_warps=2), 0),
            (blocked, 0),
            (blocked, 1),
        ):
            words = [kw, vw]
            if offset:
                for i, w in enumerate(words):
                    # On the device, so that the view reaches the kernel.
                    base = torch.zeros(100, 20, dtype=torch.int32, device=DEVICE)
                    base[:, offset : offset + 16] = w.to(DEVICE)
                    words[i] = base[:, offset : offset + 16]
            with self.subTest(config=config, offset=offset):
                _exact(_run_mpp(words_two_matmuls, (q, *words), config), ref)

    def test_attention(self) -> None:
        """Flash decoding over a 4-bit cache of 300 live keys in 4 ranges
        (tails in every range), q41 and qat, V stacked or gathered at
        hl.arange(d), at both tiles the benchmark runs: the merged output
        and log-sum-exp against float64 attention over the dequantized
        cache."""
        g, r, d, slots, live = 2, 16, 128, 320, 300
        gen = torch.Generator().manual_seed(9)
        q = (torch.randn(g, r, d, generator=gen) * 2).to(torch.float16)
        words = [_words(slots, g, 16, seed=10 + i) for i in range(2)]
        pos = torch.tensor([live - 1])
        scale = d**-0.5
        # The last two at 2 x 8 x 8 threads (8 words a thread in two runs of
        # 4, each run's loads first: ``TestLaneSink`` of
        # ``test_metal_words.py``), the words' rows one element off a vector
        # in the last.
        blocked = _mpp(block_sizes=[16, 64], num_warps=4, num_threads=[16, 8])
        for qat, stack_v, config, offset in (
            (False, False, _mpp(block_sizes=[16, 32], num_warps=2), 0),
            (False, True, _mpp(block_sizes=[16, 64], num_warps=4), 0),
            (True, True, _mpp(block_sizes=[16, 32], num_warps=2), 0),
            (True, False, _mpp(block_sizes=[16, 64], num_warps=4), 0),
            (False, False, blocked, 0),
            (True, False, blocked, 1),
        ):
            a = torch.rand(slots, g, 4, 1, generator=gen) * 0.04 + 0.01
            b = (
                torch.rand(slots, g, 4, 1, generator=gen) * -8
                if qat
                else torch.rand(slots, g, 4, 1, generator=gen) - 0.5
            )
            pairs = [torch.cat([a, b], -1).reshape(slots, g, 8).to(torch.float16)]
            pairs.append(pairs[0].flip(0))
            k, v = (
                _cache_values(w, p, qat).to(F64)
                for w, p in zip(words, pairs, strict=True)
            )
            scores = (
                torch.einsum("grd,sgd->grs", q.to(F64), k[:live]) * scale * 1.44269504
            )
            m = scores.amax(-1, keepdim=True)
            p = torch.exp2(scores - m)
            ref = torch.einsum("grs,sgd->grd", p, v[:live]) / p.sum(-1, keepdim=True)
            ref_lse = (m + torch.log2(p.sum(-1, keepdim=True))).squeeze(-1)
            args = [
                t.to(DEVICE) for t in (q, words[0], pairs[0], words[1], pairs[1], pos)
            ]
            if offset:
                # Rows of 20 words, each cache row's 16 starting ``offset``
                # words in.
                for i in (1, 3):
                    base = torch.zeros(slots, g, 20, dtype=torch.int32, device=DEVICE)
                    base[..., offset : offset + 16] = args[i]
                    args[i] = base[..., offset : offset + 16]
            with self.subTest(qat=qat, stack_v=stack_v, config=config, offset=offset):
                out, _, msl = run_with_msl(
                    words_attention, (*args, scale, 4, qat, stack_v), config
                )
                assert msl.count("matmul2d<") == 2, msl
                assert isinstance(out, tuple)
                o, lse = (t.cpu().to(F64) for t in out)
                w = torch.exp2(lse - lse.amax(0))
                merged = (w[..., None] * o).sum(0) / w.sum(0)[..., None]
                merged_lse = lse.amax(0) + torch.log2(w.sum(0))
                err = ((merged - ref).abs().max() / ref.abs().max()).item()
                self.assertLess(err, 5e-4)
                torch.testing.assert_close(merged_lse, ref_lse, rtol=0, atol=2e-3)


def _random_cache(
    slots: int, g: int, qat: bool, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K and V words [slots, g, 16] and fp16 pairs [slots, g, 8]: scales in
    [0.01, 0.05], biases in [-0.5, 0.5) (q41) or offsets in (-8, 0] (qat)."""
    gen = torch.Generator().manual_seed(seed)
    out: list[torch.Tensor] = []
    for i in range(2):
        a = torch.rand(slots, g, 4, 1, generator=gen) * 0.04 + 0.01
        b = torch.rand(slots, g, 4, 1, generator=gen)
        b = -8 * b if qat else b - 0.5
        pairs = torch.cat([a, b], -1).reshape(slots, g, 8).to(torch.float16)
        out += [_words(slots, g, 16, seed=seed + 1 + i), pairs]
    kc, ks, vc, vs = out
    return kc, ks, vc, vs


def _reference(
    q: torch.Tensor,
    cache: tuple[torch.Tensor, ...],
    live: int,
    scale: float,
    qat: bool,
) -> torch.Tensor:
    """float64 attention of q over the first ``live`` keys' values."""
    kc, ks, vc, vs = cache
    k = _cache_values(kc, ks, qat).to(F64)[:live]
    v = _cache_values(vc, vs, qat).to(F64)[:live]
    scores = torch.einsum("grd,sgd->grs", q.to(F64), k) * scale
    return torch.einsum("grs,sgd->grd", scores.softmax(-1), v)


def _relative(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.to(F64) - ref).abs().max() / ref.abs().max()).item()


@_requires_mps
class TestPipelinedLoads(unittest.TestCase):
    """Staging loads issued a stage early (``mpp_matmul._pipeline_loads``),
    against float64 attention over the dequantized cache."""

    def test_tiles_and_a_tail(self) -> None:
        """One key range of 80 keys: 3 tiles of 32 (the last of 16) or 2 of
        64, so the next tile's loads after the last tile hit the end mask,
        and so do the first tile's at the 16-key tail."""
        g, r, d, slots, live = 2, 16, 128, 96, 80
        scale = d**-0.5
        gen = torch.Generator().manual_seed(20)
        q = (torch.randn(g, r, d, generator=gen) * 2).to(torch.float16)
        pos = torch.tensor([live - 1])
        for qat, config in (
            (False, _mpp(block_sizes=[16, 32], num_warps=2)),
            (True, _mpp(block_sizes=[16, 64], num_warps=4)),
        ):
            cache = _random_cache(slots, g, qat, seed=21)
            ref = _reference(q, cache, live, scale, qat)
            with self.subTest(qat=qat, config=config):
                args = (q, *cache, pos)
                out, _, msl = run_with_msl(
                    words_attention,
                    (*(t.to(DEVICE) for t in args), scale, 1, qat, True),
                    config,
                )
                assert "__p0u" in msl, msl
                assert isinstance(out, tuple)
                self.assertLess(_relative(out[0][0].cpu(), ref), 5e-4)

    def test_whole_tiles(self) -> None:
        """All 256 keys in whole tiles of 32, whose unmasked loads stay in
        their stage, and 300 keys, a tail that masks them."""
        g, r, d = 2, 16, 128
        scale = d**-0.5
        gen = torch.Generator().manual_seed(30)
        q = (torch.randn(g, r, d, generator=gen) * 2).to(torch.float16)
        config = _mpp(block_sizes=[16, 32], num_warps=2)
        for s in (256, 300):
            cache = _random_cache(s, g, False, seed=31)
            ref = _reference(q, cache, s, scale, False)
            with self.subTest(keys=s):
                args = (*(t.to(DEVICE) for t in (q, *cache)), scale)
                out, _, msl = run_with_msl(words_attention_whole, args, config)
                assert ("__p0u" in msl) is (s == 300), msl
                assert isinstance(out, torch.Tensor)
                self.assertLess(_relative(out.cpu(), ref), 5e-4)
