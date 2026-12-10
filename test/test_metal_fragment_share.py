"""A computed rhs shared through threadgroup tiles (``metal_matmul=
"fragment"``, ``metal_fragment_share``, ``fragment_mma.can_share``): the SIMD
groups that split a fragment grid's rows each build some of a K tile's B
fragments, a dequantized weight, into one of two alternating tiles, and all
read them back, so each weight element is built once per threadgroup and the
group keeps x as the MMA's A (an attention's matmuls, their queries and P).
Renders on CPU tensors
(``helion._testing.metal.render_msl``), with no Apple GPU;
``test_metal_fragment_mma.py`` runs the kernels."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import fragment_mma
from helion._compiler.metal.fragment_mma import MMA_FENCE
from helion._compiler.metal.search_surface import METAL_FRAGMENT_PREFETCH
from helion._compiler.metal.search_surface import METAL_FRAGMENT_SHARE
from helion._compiler.metal.search_surface import kernel_facts
from helion._testing import TestCase
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import GROUPED_KINDS
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm_f16
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
from helion._testing.metal_fragment import grouped_scale_args
from helion._testing.metal_fragment import grouped_scale_attention_2d
from helion._testing.metal_fragment import n_packed_args
from helion._testing.metal_fragment import n_packed_mm
from helion._testing.metal_fragment import packed_kv_args
from helion._testing.metal_fragment import packed_kv_attention
from helion._testing.metal_fragment import two_shared_rhs
from helion._testing.metal_fragment import views_epilogue
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def invariant_rhs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A rhs its loop doesn't change, computed from a load before that loop,
    which ``metal_fragment_hoist`` would build before it."""
    m, _ = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        w = y[:, tile_n]
        for tile_m in hl.tile(m):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            out[tile_m, tile_n] = torch.addmm(acc, x[tile_m, :], w * 2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def nested_shared_run(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A K loop's shared run and, under an ``if`` in its body, a second one
    over a ``:`` K, which flips the shared tiles' phase too."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    side = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n] * 2)
            if tile_k.begin == 0:
                side[tile_m, tile_n] = hl.dot(
                    w[tile_m, :], z[:, tile_n] * 4, out_dtype=torch.float32
                )
        out[tile_m, tile_n] = acc
    return out, side


@helion.kernel(backend="metal", static_shapes=True)
def banked_kv_attention(
    q: torch.Tensor,
    kc: torch.Tensor,
    kp: torch.Tensor,
    vc: torch.Tensor,
    vp: torch.Tensor,
    banks: torch.Tensor,
) -> torch.Tensor:
    """``packed_kv_attention`` over keys and values in banks, each key
    tile's bank read in the key loop (``banks[tile]``): a value the loop
    body assigns, which a shared run's loads read."""
    m, d = q.size()
    n = kc.size(1)
    hl.specialize(d)
    out = torch.empty([m, d], dtype=torch.float32, device=q.device)
    for tile_m in hl.tile(m):
        m_i = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        qt = q[tile_m, :]
        for tile_n in hl.tile(n, block_size=32):
            bank = banks[tile_n.begin // 32]
            e = hl.arange(d)
            ck = ((kc[bank, tile_n, e // 8] >> ((e % 8) * 4)) & 15).to(torch.float32)
            kd = (ck * kp[bank, tile_n, (e // 32) * 2].to(torch.float32)).to(
                torch.bfloat16
            )
            cv = ((vc[bank, tile_n, e // 8] >> ((e % 8) * 4)) & 15).to(torch.float32)
            vd = (cv * vp[bank, tile_n, (e // 32) * 2].to(torch.float32)).to(
                torch.bfloat16
            )
            s = hl.dot(qt, kd.T, out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(s, -1))
            p = torch.exp(s - m_ij[:, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = torch.addmm(acc * alpha[:, None], p.to(q.dtype), vd)
            m_i = m_ij
        out[tile_m, :] = acc / l_i[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def two_schedules(
    x: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    z: torch.Tensor,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A K loop holding a view-by-view matmul over its K, which loads its
    views a tile ahead under ``range_num_stages=2``, and two ``:`` K
    products of shared computed rhs stored per K tile, whose loads can go a
    tile early under ``metal_fragment_prefetch``: two schedules, one next-
    tile offset."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    o1 = torch.empty([k // 64, m, n], dtype=torch.float32, device=x.device)
    o2 = torch.empty([k // 64, m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            a = hl.dot(w[tile_m, :], z[:, tile_n] * 2, out_dtype=torch.float32)
            b = hl.dot(w[tile_m, :], u[:, tile_n] * 4, out_dtype=torch.float32)
            o1[tile_k.id, tile_m, tile_n] = a
            o2[tile_k.id, tile_m, tile_n] = b
        out[tile_m, tile_n] = acc
    return out, o1, o2


def _share(block_sizes: list[int], split: int, **knobs: object) -> helion.Config:
    return fragment_config(
        block_sizes,
        metal_fragment_row_split=split,
        metal_fragment_share=True,
        **knobs,
    )


@helion.kernel(backend="metal", static_shapes=True)
def tile_products(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A product per K tile (no accumulator in the op) of x and a computed
    rhs, summed outside it."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + hl.dot(
                x[tile_m, tile_k], y[tile_k, tile_n] * 2, out_dtype=torch.float32
            )
        out[tile_m, tile_n] = acc
    return out


class TestFragmentShare(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(fragment_atom(True))

    def test_render(self) -> None:
        """A 4-bit weight over 64 x 64 x 32 tiles split over 4 SIMD groups:
        x stays the MMA's A; the SIMD groups' 128 threads build the tile in
        row runs, two threads a tile row of 32 K positions, 16 each, from
        their words, scale and bias loaded once, written eight at a time
        (``_share_row_writes``); two tiles of 64 rows padded
        to 40 halves, the run's phase picking one and flipping after its
        reads, one barrier per K tile, and every lane's B elements read four
        at a time off one pointer into the tile at its K and column
        (``_share_base``); over a 64-deep K tile, a thread's run is 32 long
        and built before the first step's MMAs, still behind one barrier;
        and in a persistent launch, whose threadgroups run the K loop once
        per output tile, the same one barrier per run over 3 K tiles (an odd
        count), the phase carrying over the tiles."""
        args = affine_args(4, 32, 100, 256, 512)
        msl = render_msl(affine_mm_f16, args, _share([64, 64, 32], 4))
        self.assertFalse(fragment_transposed(msl))
        self.assertIn("threadgroup half _frag_share[5120];", msl)
        self.assertEqual(msl.count("ushort _frag_phase = 0;"), 1)
        self.assertEqual(msl.count("_frag_phase ^= 1;"), 1)
        self.assertEqual(msl.count("threadgroup_barrier("), 1)
        thread = "(_frag_sg * 32 + _frag_lane)"
        self.assertIn(f"const short _frag_br = {thread} / 2;", msl)
        self.assertIn(f"const short _frag_bk = ({thread} % 2) * 16;", msl)
        self.assertEqual(msl.count("_sv[_fi & 7] = static_cast<half>("), 16)
        # A run's codes' four 16-bit words, scale and bias load once each.
        hoisted = re.findall(r"const auto _frag_pf\d+ = (\w+)\[", msl)
        self.assertEqual(sorted(hoisted), ["biases", "scales", "w", "w", "w", "w"])
        at = "_frag_share[(_frag_phase) * 2560 + _frag_br * 40 + _frag_bk + {}]"
        for first in (0, 8):
            store = f"*reinterpret_cast<threadgroup vec<half, 8>*>(&{at.format(first)})"
            self.assertEqual(msl.count(f"{store} = _sv;"), 1, first)
        self.assertEqual(msl.count(" _frag_sb_acc_copy_0 = "), 1)
        self.assertIn(
            "threadgroup const half* _frag_sb_acc_copy_0 = reinterpret_cast<threadgroup "
            "const half*>(&_frag_share[_frag_phase * 2560 + 40 * _fm + 2 * _fn]);",
            msl,
        )
        # B fragment b's four vectors: rows 16 b and 16 b + 8, K 0 and 16.
        reads = re.findall(
            r"const auto _sv = \*reinterpret_cast<threadgroup const half4\*>"
            r"\(_frag_sb_acc_copy_0 \+ (\d+)\);",
            msl,
        )
        expected = [16 * b * 40 + d for b in range(4) for d in (0, 320, 16, 336)]
        self.assertEqual([int(r) for r in reads], expected)
        self.assertEqual(msl.count("_frag_b[0] = _sv[0];"), 1)
        self.assertEqual(msl.count("_frag_b[63] = _sv[3];"), 1)
        deep = render_msl(affine_mm_f16, args, _share([64, 64, 64], 4))
        self.assertIn("threadgroup half _frag_share[9216];", deep)
        self.assertEqual(deep.count("threadgroup_barrier("), 1)
        self.assertIn(f"const short _frag_bk = ({thread} % 2) * 32;", deep)
        self.assertEqual(deep.count("= _sv;"), 4)
        self.assertLess(deep.rindex("= _sv;"), deep.index("const auto _sv = "))
        odd = render_msl(
            affine_mm_f16,
            affine_args(4, 32, 64, 128, 96),
            _share([64, 64, 32], 4, pid_type="persistent_blocked"),
        )
        self.assertEqual(odd.count("threadgroup_barrier("), 1)
        self.assertEqual(odd.count("_frag_phase ^= 1;"), 1)
        self.assertLess(odd.index("ushort _frag_phase = 0;"), odd.index("for ("))

    def test_fragment_build(self) -> None:
        """A tile whose elements don't split into whole row runs, 128 rows of
        32 K positions over 2 SIMD groups' 64 threads (runs of 64 past a row's
        32, ``_row_runs``), is built by fragment: SIMD group ``b % 2`` builds
        B fragment ``b`` with its lanes, four elements a vector store."""
        args = affine_args(4, 32, 100, 256, 512)
        msl = render_msl(affine_mm_f16, args, _share([64, 128, 32], 2))
        self.assertNotIn("_frag_br", msl)
        self.assertEqual(msl.count("if (_frag_sg == "), 8)
        self.assertEqual(msl.count("_sv[_fi & 3] = static_cast<half>("), 128)
        self.assertEqual(
            msl.count("*reinterpret_cast<threadgroup half4*>(&_frag_share["), 32
        )
        self.assertEqual(msl.count("threadgroup_barrier("), 1)

    def test_pipelined(self) -> None:
        """A K loop loading a tile ahead (``range_num_stages=2``) over a shared
        6-bit weight in 64 x 64 x 64 tiles, past an M tail (``SharePipe``):
        the first tile is built before the loop, behind a barrier; each
        iteration loads the next tile's words, scale and bias under the
        loop's next-tile test into registers declared before it, multiplies
        this tile under the SIMD group's rows test, x's vectors for the next
        tile loading at its start (clamped at the last tile), then builds the
        next tile from the registers into the other tile, behind one barrier,
        and flips the phase."""
        args = affine_args(6, 128, 100, 128, 512)
        config = _share([64, 64, 64], 4, range_num_stages=[2])
        msl = render_msl(affine_mm_f16, args, config)
        start = msl.index("for (int offset_2")
        before, loop = msl[:start], msl[start:]
        self.assertEqual(before.count("threadgroup_barrier("), 1)
        self.assertEqual(loop.count("threadgroup_barrier("), 1)
        self.assertIn("_frag_share[(_frag_phase) * 4608 + _frag_br * 72", before)
        self.assertIn(
            "const int _frag_kn = (offset_2 + 64 < 512) ? offset_2 + 64 : offset_2;",
            loop,
        )
        fetch = loop.index("if (offset_2 + 64 < 512) {")
        rows = loop.index("if (offset_0 + _frag_sg * 16 < 100) {")
        build = loop.rindex("if (offset_2 + 64 < 512) {")
        self.assertLess(fetch, rows)
        self.assertLess(rows, build)
        for reg in ("uint _mbw1_0 = 0;", "uint _mbw1_5 = 0;", "half _frag_pf10 = 0;"):
            self.assertIn(reg, loop[:fetch])
        self.assertIn("_mbw1_0 = (uint(_mbw1_r[_mbw1_w + 0]) << 0)", loop[fetch:rows])
        self.assertIn("_frag_pf10 = scales[", loop[fetch:rows])
        steps = loop[rows:build]
        self.assertLess(
            steps.index("const half4 _early_v0 = _early_v0_next;"),
            steps.index("constexpr short _fs = 0;\n"),
        )
        self.assertIn("_frag_kn + _e_k", steps)
        self.assertEqual(steps.count("_frag_share["), 1)
        tail = loop[build:]
        self.assertEqual(tail.count("(_frag_phase ^ 1) * 4608 + _frag_br * 72"), 4)
        self.assertIn("(_mbw1_0 >> 6) & 63", tail)
        self.assertLess(
            tail.index("threadgroup_barrier("), tail.index("_frag_phase ^= 1;")
        )

    def test_two_shared_runs(self) -> None:
        """Two shared runs in one K loop loading a tile ahead build their
        tiles at their own K tile, not a tile ahead: the phase flips after
        each run's reads, so a second run would read the tile the first
        built ahead (``prefetch_loads``)."""
        x = torch.randn(128, 256, dtype=torch.float16)
        y, z = (torch.randn(256, 64, dtype=torch.float16) for _ in range(2))
        config = _share([64, 64, 32], 4, range_num_stages=[2])
        msl = render_msl(two_shared_rhs, (x, y, z), config)
        self.assertEqual(msl.count("const short _frag_br = "), 2)
        self.assertEqual(msl.count("_frag_phase ^= 1;"), 2)
        self.assertEqual(msl.count("threadgroup_barrier("), 2)
        self.assertNotIn("(_frag_phase ^ 1)", msl)
        # The runs alternate the halves of one pair of tiles.
        self.assertEqual(
            re.findall(r"threadgroup \w+ \w+\[\d+\];", msl),
            ["threadgroup half _frag_share[5120];"],
        )
        # Each run reads its tile through a pointer of its own.
        pointers = re.findall(r"threadgroup const half\* (_frag_sb_\w+) = ", msl)
        self.assertEqual(len(set(pointers)), 2)

    def test_nested_run(self) -> None:
        """A K loop loading a tile ahead whose body holds a second shared run
        under an ``if``: the loop's run builds its tiles at its own K tile, as
        beside a second run in the body itself (``test_two_shared_runs``),
        or the nested run would build over the tile it built ahead."""
        x = torch.randn(128, 96, dtype=torch.float16)
        y = torch.randn(96, 64, dtype=torch.float16)
        w = torch.randn(128, 32, dtype=torch.float16)
        z = torch.randn(32, 64, dtype=torch.float16)
        config = _share([64, 64, 32], 4, range_num_stages=[2])
        msl = render_msl(nested_shared_run, (x, y, w, z), config)
        self.assertEqual(msl.count("_frag_phase ^= 1;"), 2)
        self.assertNotIn("(_frag_phase ^ 1)", msl)
        self.assertEqual(
            re.findall(r"threadgroup \w+ \w+\[\d+\];", msl),
            ["threadgroup half _frag_share[5120];"],
        )

    def test_attention(self) -> None:
        """A flash-decoding partial over 4-bit keys and values with a scale
        and bias per 32 head-dim elements (``grouped_scale_attention_2d``),
        64 query rows split over 4 SIMD groups: both matmuls share their
        dequantized rhs, the scores' beside the queries loaded before the key
        loop and P @ V's beside P, chained from the scores' fragments, so
        each key's elements are built once per threadgroup.  Neither is
        transposed; the runs alternate the halves of one pair of tiles, a
        half the larger run's tile (P @ V's 128 head-dim rows of 32 keys,
        padded to 40, beside the scores' 32 key rows of 128 padded to 136),
        each behind one barrier; the row max and sum stay lines, folded
        across a row's lanes, and nothing else is staged.  The search offers
        sharing to the kernel."""
        args, _ = grouped_scale_args(256, "pairs", False, rows=64)
        args = (*args, 2, GROUPED_KINDS.index("pairs"))
        msl = render_msl(grouped_scale_attention_2d, args, _share([64, 32], 4))
        self.assertFalse(fragment_transposed(msl))
        self.assertEqual(
            re.findall(r"threadgroup \w+ \w+\[\d+\];", msl),
            ["threadgroup bfloat _frag_share[10240];"],
        )
        self.assertEqual(msl.count("const short _frag_br = "), 2)
        self.assertEqual(msl.count("ushort _frag_phase = 0;"), 1)
        self.assertEqual(msl.count("_frag_phase ^= 1;"), 2)
        self.assertEqual(msl.count("threadgroup_barrier("), 2)
        self.assertIn("simd_shuffle_xor(", msl)
        spec = grouped_scale_attention_2d.bind(args).config_spec
        self.assertTrue(kernel_facts(spec).fragment_sharing)
        self.assertIn(METAL_FRAGMENT_SHARE, spec._flat_fields())

    def test_value_columns(self) -> None:
        """Keys and values packed along the head dim (``packed_kv_attention``),
        64 query rows over 4 SIMD groups: the scores' rhs, ``k^T``, packed
        along its K, is built in row runs, a thread's 32 head-dim elements of
        one key written eight at a time; P @ V's, ``v``, packed along its N,
        in column runs (``_share_runs``), a thread's 32 head-dim elements of
        one key at their tile rows, a store each, its SIMD group's threads at
        consecutive keys, so a run reads its four words, scale and zero point
        once where a row run, 32 keys at one head-dim element, reads a word,
        a scale and a zero point per key."""
        args, _ = packed_kv_args(64, 256)
        msl = render_msl(packed_kv_attention, args, _share([64, 32], 4))
        thread = "(_frag_sg * 32 + _frag_lane)"
        for line in (
            f"const short _frag_br = {thread} / 4;",
            f"const short _frag_bk = ({thread} % 4) * 32;",
            f"const short _frag_br = ({thread} / 32) * 32;",
            f"const short _frag_bk = {thread} % 32;",
        ):
            self.assertEqual(msl.count(line), 1, line)
        stores = re.findall(
            r"\*reinterpret_cast<threadgroup ushort\*>\(&_frag_share\[\(_frag_phase\) "
            r"\* 5120 \+ \(_frag_br \+ (\d+)\) \* 40 \+ _frag_bk\]\) = _sv\[(\d)\];",
            msl,
        )
        self.assertEqual([int(r) for r, _ in stores], list(range(32)))
        self.assertEqual([int(j) for _, j in stores], [j % 8 for j in range(32)])
        self.assertEqual(
            len(re.findall(r"threadgroup vec<ushort, 8>\*>\(&_frag_share\[", msl)), 4
        )

    def test_prefetch(self) -> None:
        """``packed_kv_attention`` over 200 keys (a key tail, which clamps the
        keys' word, scale and zero point loads and masks the values'): a
        run's loads the same in every element of its run are loaded once
        (``_hoist_loads``), and under ``metal_fragment_prefetch=2``, the
        loop holding two shared runs, which keeps either from building a
        tile ahead, a tile early into registers (``SharePrefetch``):
        declared before the loop, loaded for the first tile under the test
        that the loop runs, and in the loop for the next tile, after each
        run's build, under the next-tile test.  No build reads the codes or
        their scales from memory."""
        args, _ = packed_kv_args(64, 200)
        msl = render_msl(
            packed_kv_attention, args, _share([64, 32], 4, metal_fragment_prefetch=2)
        )
        start = msl.index("for (int offset_")
        before, loop = msl[:start], msl[start:]
        regs = sorted(set(re.findall(r"\b(_frag_rp\d+_\d+)\b", msl)))
        self.assertEqual(len(regs), 12)
        for reg in regs:
            self.assertEqual(
                len(re.findall(rf"\n\s*(?:int|bfloat) {reg} = 0;", before)), 1
            )
            self.assertEqual(len(re.findall(rf"\n\s*{reg} = \w+\[", before)), 1, reg)
            self.assertEqual(len(re.findall(rf"\n\s*{reg} = \w+\[", loop)), 1, reg)
        self.assertEqual(before.count("const int _frag_rp"), 2)
        fetches = [m.start() for m in re.finditer(r"if \(offset_\d+ \+ \w+ < ", loop)]
        self.assertEqual(len(fetches), 2)
        for t in ("kc", "kp", "vc", "vp"):
            self.assertNotRegex(loop, rf"auto \w+ = (?:_helion_masked\()?{t}\[")
        # One run, the first in the loop body; none without the key, whose
        # runs load once per run at their build.
        one = render_msl(
            packed_kv_attention, args, _share([64, 32], 4, metal_fragment_prefetch=1)
        )
        self.assertEqual(len(set(re.findall(r"\b_frag_rp\d+_\d+\b", one))), 6)
        plain = render_msl(packed_kv_attention, args, _share([64, 32], 4))
        self.assertNotIn("_frag_rp", plain)
        self.assertEqual(len(set(re.findall(r"\b_frag_pf\d+\b", plain))), 12)
        # The search offers the key beside sharing, for a loop of two shared
        # runs, and drops it without sharing; a weight's one shared run in
        # its loop gets none.
        spec = packed_kv_attention.bind(args).config_spec
        self.assertTrue(kernel_facts(spec).fragment_prefetch)
        self.assertIn(METAL_FRAGMENT_PREFETCH, spec._flat_fields())
        config = fragment_config(
            [64, 32], metal_fragment_row_split=4, metal_fragment_prefetch=1
        )
        spec.normalize(config, _fix_invalid=True)
        self.assertNotIn(METAL_FRAGMENT_PREFETCH, config.config)
        weight = affine_mm_f16.bind(affine_args(4, 32, 100, 256, 512)).config_spec
        self.assertFalse(kernel_facts(weight).fragment_prefetch)
        self.assertNotIn(METAL_FRAGMENT_PREFETCH, weight._flat_fields())
        # A repair that drops sharing late (too few rows for the row split)
        # drops the key too, so normalizing twice gives one config.
        late = fragment_config(
            [16, 32],
            metal_fragment_row_split=4,
            metal_fragment_share=True,
            metal_fragment_prefetch=1,
        )
        spec.normalize(late, _fix_invalid=True)
        self.assertNotIn(METAL_FRAGMENT_SHARE, late.config)
        self.assertNotIn(METAL_FRAGMENT_PREFETCH, late.config)

    def test_two_schedules(self) -> None:
        """A K loop whose view-by-view matmul loads its views a tile ahead,
        four elements at a time (``range_num_stages=2``), and one of whose
        two shared runs loads a tile early (``metal_fragment_prefetch=1``,
        ``two_schedules``): both schedules emit their registers, and the
        loop declares the next tile's offset once."""
        args = (
            torch.randn(64, 128, dtype=torch.float16),
            torch.randn(128, 64, dtype=torch.float16),
            torch.randn(64, 32, dtype=torch.float16),
            torch.randn(32, 64, dtype=torch.float16),
            torch.randn(32, 64, dtype=torch.float16),
        )
        config = _share(
            [64, 64, 64], 4, range_num_stages=[2], metal_fragment_prefetch=1
        )
        msl = render_msl(two_schedules, args, config)
        self.assertRegex(msl, r"\b_early_v\d+\b")
        self.assertRegex(msl, r"\b_frag_rp\d+_\d+\b")
        self.assertEqual(msl.count("const int _frag_kn"), 1)

    def test_prefetch_refusals(self) -> None:
        """A shared run whose loads read a value the loop body assigns (each
        key tile's bank, ``banked_kv_attention``) keeps them at its build:
        loaded a tile early they would read this tile's bank.  And a loop
        that may descend gets none (``fragment_mma._descends``): no kernel
        found shares its runs in one (a descending grid's ``:`` K matmuls
        with carried accumulators, and its products per step, lower on
        other paths), so the check is tested on the rendered steps."""
        args = (
            torch.randn(64, 128).to(torch.bfloat16),
            torch.randint(0, 2**31 - 1, (2, 256, 16), dtype=torch.int32),
            torch.rand(2, 256, 8).to(torch.bfloat16),
            torch.randint(0, 2**31 - 1, (2, 256, 16), dtype=torch.int32),
            torch.rand(2, 256, 8).to(torch.bfloat16),
            torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.int32),
        )
        config = _share([64], 4, metal_fragment_prefetch=2)
        msl = render_msl(banked_kv_attention, args, config)
        self.assertIn("_frag_share[", msl)
        self.assertNotIn("_frag_rp", msl)
        # The runs still load each address once, at their builds, at the
        # tile's bank.
        self.assertRegex(msl, r"const auto _frag_pf\d+ = kc\[\(*bank \* ")
        # A loop whose rendered step may be negative (a descending grid's
        # ``(-1)``) gets no prefetch, whose tests assume an ascending one.
        for step, descends in (
            ("(-1)", True),
            ("-2", True),
            ("(n - m)", True),
            ("_BLOCK_SIZE_4", False),
            ("(32)", False),
            ("1", False),
        ):
            with self.subTest(step=step):
                self.assertEqual(fragment_mma._descends(step), descends)

    def test_column_pipelined(self) -> None:
        """A K loop loading a tile ahead (``range_num_stages=2``) whose one
        shared rhs, a 4-bit weight packed along N (``n_packed_mm``), is built
        in column runs (a thread's 16 N positions at one K position, two
        words and a scale): the first tile before the loop, the next one in
        the loop into the other tile, each a store per element, the column
        run's thread names declared once before the loop and once in it."""
        args, _ = n_packed_args(100, 256, 128)
        msl = render_msl(
            n_packed_mm, args, _share([64, 64, 32], 4, range_num_stages=[2])
        )
        start = msl.index("for (int offset_2")
        before, loop = msl[:start], msl[start:]
        thread = "(_frag_sg * 32 + _frag_lane)"
        for part in (before, loop):
            self.assertEqual(
                part.count(f"const short _frag_br = ({thread} / 32) * 16;"), 1
            )
            self.assertEqual(part.count(f"const short _frag_bk = {thread} % 32;"), 1)
        at = r"\*reinterpret_cast<threadgroup half\*>\(&_frag_share\[\({}\) \* 2560 \+ \(_frag_br \+ (\d+)\) \* 40 \+ _frag_bk\]\)"
        self.assertEqual(
            [int(r) for r in re.findall(at.format("_frag_phase"), before)],
            list(range(16)),
        )
        self.assertEqual(
            [int(r) for r in re.findall(at.format(r"_frag_phase \^ 1"), loop)],
            list(range(16)),
        )
        self.assertEqual(loop.count("threadgroup_barrier("), 1)

    def test_invariant_rhs(self) -> None:
        """A shared rhs its loop doesn't change, over a ``:`` K: hoisting on,
        it is built at each run into the tiles all the same, not before the
        loop, and the phase flips after each run."""
        x = torch.randn(128, 32, dtype=torch.float16)
        y = torch.randn(32, 64, dtype=torch.float16)
        for hoist in (False, True):
            with self.subTest(hoist=hoist):
                config = _share([64, 64], 2, metal_fragment_hoist=hoist)
                msl = render_msl(invariant_rhs, (x, y), config)
                self.assertFalse(fragment_transposed(msl))
                self.assertIn("threadgroup const half4*>(_frag_sb_", msl)
                self.assertEqual(msl.count("_frag_phase ^= 1;"), 1)

    def test_whole_k(self) -> None:
        """A ``:`` K of 16, which no 32-deep step holds: the search doesn't
        offer sharing, its repairs drop the key, and a config sharing fails,
        saying why; a K of 32 is offered."""
        args = (
            torch.randn(128, 16, dtype=torch.float16),
            torch.randn(16, 64, dtype=torch.float16),
        )
        spec = invariant_rhs.bind(args).config_spec
        self.assertTrue(kernel_facts(spec).fragment_sharing)
        self.assertNotIn(METAL_FRAGMENT_SHARE, spec._flat_fields())
        config = _share([64, 64], 2)
        spec.normalize(config, _fix_invalid=True)
        self.assertNotIn(METAL_FRAGMENT_SHARE, config.config)
        with self.assertRaisesRegex(exc.BackendUnsupported, "16x16 atom"):
            render_msl(invariant_rhs, args, _share([64, 64], 2))
        wide = (
            torch.randn(128, 32, dtype=torch.float16),
            torch.randn(32, 64, dtype=torch.float16),
        )
        self.assertIn(
            METAL_FRAGMENT_SHARE, invariant_rhs.bind(wide).config_spec._flat_fields()
        )

    def test_tile_products(self) -> None:
        """A product per K tile is checked by its K tile, not its K loop's
        extent: the fact records its K block, and a 16-deep K tile drops
        the key."""
        args = (
            torch.randn(64, 256, dtype=torch.float16),
            torch.randn(256, 64, dtype=torch.float16),
        )
        spec = tile_products.bind(args).config_spec
        tiles = kernel_facts(spec).fragment_share_tiles
        self.assertTrue(tiles)
        self.assertTrue(all(k is not None for _, k in tiles))
        config = _share([64, 64, 16], 4)
        spec.normalize(config, _fix_invalid=True)
        self.assertNotIn(METAL_FRAGMENT_SHARE, config.config)

    def test_bfloat(self) -> None:
        """A bfloat x: the tiles hold bfloat, which a lane's vectors and
        fragments hold as its bits, and the run, over a computed operand,
        takes ``MMA_FENCE``'s workarounds: a fence before each group of MMAs
        (the cooperative copies at constant indices, ``test_metal_fragment_nax``)."""
        x, *weight = affine_args(4, 32, 64, 128, 256)
        args = (x.to(torch.bfloat16), *weight)
        msl = render_msl(affine_mm_f16, args, _share([64, 64, 32], 2))
        self.assertIn("threadgroup bfloat _frag_share[5120];", msl)
        # A lane's vectors hold a bfloat's bits, as its fragments do: a
        # thread array of bfloat is miscompiled (``nax_storage``).
        self.assertIn("vec<ushort, 8> _sv;", msl)
        self.assertIn("_sv[_fi & 7] = as_type<ushort>(", msl)
        self.assertIn(
            "*reinterpret_cast<threadgroup vec<ushort, 8>*>(&_frag_share[", msl
        )
        self.assertIn(
            "_frag_sb_acc_copy_0 = reinterpret_cast<threadgroup const ushort*>("
            "&_frag_share[",
            msl,
        )
        self.assertIn(
            "const auto _sv = *reinterpret_cast<threadgroup const ushort4*>(_frag_sb_",
            msl,
        )
        self.assertEqual(msl.count(MMA_FENCE), 4)
        self.assertNotIn("bfloat4", msl)

    def test_refusals(self) -> None:
        """No row split, no computed rhs beside a device view (two views),
        or the 8x8 atom: a config sharing fails, saying why; the search
        offers the key only to kernels whose every matmul can share, on the
        16x16 atom, its repairs fit the row split to M, the rows a shared
        group splits, and drop the key without a row split, off the
        fragment lowering and beside a K split."""
        args = affine_args(4, 32, 64, 128, 256)
        with self.assertRaisesRegex(exc.BackendUnsupported, "row_split > 1"):
            render_msl(affine_mm_f16, args, _share([64, 64, 32], 1))
        views = (
            torch.randn(32, 64, dtype=torch.float16),
            torch.randn(64, 32, dtype=torch.float16),
            torch.randn(32),
        )
        with self.assertRaisesRegex(exc.BackendUnsupported, "no fragment matmul"):
            render_msl(views_epilogue, views, _share([32, 32, 32], 2))
        with (
            fragment_atom(False),
            self.assertRaisesRegex(exc.BackendUnsupported, "16x16 atom"),
        ):
            render_msl(affine_mm_f16, args, _share([64, 64, 32], 4))
        spec = affine_mm_f16.bind(args).config_spec
        self.assertTrue(kernel_facts(spec).fragment_sharing)
        self.assertIn(METAL_FRAGMENT_SHARE, spec._flat_fields())
        self.assertFalse(
            kernel_facts(views_epilogue.bind(views).config_spec).fragment_sharing
        )
        for config in (
            helion.Config(block_sizes=[64, 64, 32], metal_fragment_share=True),
            _share([64, 64, 32], 1),
            _share([64, 64, 32], 4, num_warps=2),
        ):
            spec.normalize(config, _fix_invalid=True)
            self.assertNotIn(METAL_FRAGMENT_SHARE, config.config)
        # M, cut to its extent 64, holds 4 SIMD groups' 16-row shares;
        # unshared, the rows are N's 32, two 8-row fragments each.
        config = _share([128, 32, 32], 4)
        spec.normalize(config, _fix_invalid=True)
        self.assertEqual(config.config["metal_fragment_row_split"], 4)
        self.assertTrue(config.config[METAL_FRAGMENT_SHARE])
        unshared = fragment_config([128, 32, 32], metal_fragment_row_split=8)
        spec.normalize(unshared, _fix_invalid=True)
        self.assertEqual(unshared.config["metal_fragment_row_split"], 4)
        # M = 16 leaves no split of whole 16-row blocks: unshared, the split
        # fits N's 64 rows.  A 16-deep K tile keeps the 16x16 atom off.
        for blocks, split in (([16, 64, 32], 4), ([64, 64, 16], 4)):
            with self.subTest(blocks=blocks):
                config = _share(blocks, 4)
                spec.normalize(config, _fix_invalid=True)
                self.assertNotIn(METAL_FRAGMENT_SHARE, config.config)
                self.assertEqual(
                    config.config.get("metal_fragment_row_split", 1), split
                )
        with fragment_atom(False):
            eight = affine_mm_f16.bind(affine_args(4, 32, 64, 96, 256)).config_spec
            self.assertNotIn(METAL_FRAGMENT_SHARE, eight._flat_fields())
            # Dropped before the split is fitted, to N's 16 rows unshared.
            config = _share([128, 16, 32], 4)
            eight.normalize(config, _fix_invalid=True)
            self.assertNotIn(METAL_FRAGMENT_SHARE, config.config)
            self.assertEqual(config.config["metal_fragment_row_split"], 2)
