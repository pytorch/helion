"""A computed rhs shared through threadgroup tiles (``metal_matmul=
"fragment"``, ``metal_fragment_share``, ``fragment_mma.can_share``): the SIMD
groups that split a fragment grid's rows each build some of a K tile's B
fragments, a dequantized weight, into one of two alternating tiles, and all
read them back, so each weight element is built once per threadgroup and the
group keeps x as the MMA's A.  Renders on CPU tensors
(``helion._testing.metal.render_msl``), with no Apple GPU;
``test_metal_fragment_mma.py`` runs the kernels."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.fragment_mma import MMA_FENCE
from helion._compiler.metal.search_surface import METAL_FRAGMENT_SHARE
from helion._compiler.metal.search_surface import kernel_facts
from helion._compiler.metal.share_matmul_heuristic import MetalShareMatmulHeuristic
from helion._testing import TestCase
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm_f16
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
from helion._testing.metal_fragment import two_shared_rhs
from helion._testing.metal_fragment import views_epilogue
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, pytest.mark.m5, skipUnlessBackends(["metal"])]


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


#: int4_gemm: a bfloat activation times 4-bit codes two to a byte along K
#: ([K / 2, N]), a K held as two per-thread parts (``MppGroup.k_factor``).
matmul_bf16_int4 = helion.kernel(
    import_example("int4_gemm").matmul_bf16_int4.fn, backend="metal", static_shapes=True
)


@helion.kernel(backend="metal", static_shapes=True)
def int4_side(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """int4_gemm's product beside a store outside its fragment element loops
    (``side``), which keeps the SIMD groups from splitting its rows
    (``fragment_mma.row_split_refusal``)."""
    m, k = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    side = torch.empty([m, n], dtype=torch.float32, device=a.device)
    packed = hl.register_block_size(k // 2)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        side[tile_m, tile_n] = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k // 2, block_size=packed):
            begin = tile_k.begin * 2
            a_tile = a[tile_m, begin : begin + packed * 2]
            codes = b[tile_k, tile_n]
            lo = (codes & 0xF).to(torch.int32)
            lo = torch.where(lo >= 8, lo - 16, lo)
            hi = (codes >> 4).to(torch.int32)
            both = torch.stack([lo.to(a.dtype), hi.to(a.dtype)], dim=1)
            unpacked = both.reshape(tile_k.block_size * 2, tile_n.block_size)
            acc = hl.dot(a_tile, unpacked, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out, side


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

    def test_factored_k(self) -> None:
        """int4_gemm's weight, a K held as two parts, shared in 64 x 64 tiles
        of 32 packed K (64 of the op's K positions) over 4 SIMD groups: the
        tiles hold the op's K positions, 72 to a padded row; two threads a
        tile row each build 32 adjacent ones from their 16 bytes, loaded
        once, each element the code of its byte that its K position's parity
        picks, written eight at a time; and both sides take K in natural
        order (no ``kperm``), the lanes reading B four adjacent K positions
        at a time.  Loading a tile ahead, the next tile's bytes load under
        the loop's next-tile test.  The search offers the key, and repairs a
        config whose packed K tile of 8 gives the 16x16 atom 16 of the op's
        K positions, under its 32-deep step.  A tile that doesn't split into
        whole row runs is built by fragment."""
        a = torch.randn(100, 512, dtype=torch.bfloat16)
        b = torch.randint(-128, 127, (256, 128), dtype=torch.int8)
        msl = render_msl(matmul_bf16_int4, (a, b), _share([32, 64, 64], 4))
        self.assertFalse(fragment_transposed(msl))
        self.assertIn("threadgroup bfloat _frag_share[9216];", msl)
        self.assertEqual(msl.count("threadgroup_barrier("), 1)
        thread = "(_frag_sg * 32 + _frag_lane)"
        self.assertIn(f"const short _frag_br = {thread} / 2;", msl)
        self.assertIn(f"const short _frag_bk = ({thread} % 2) * 32;", msl)
        loads = re.findall(r"const auto _frag_pf\d+ = (\w+)\[", msl)
        self.assertEqual(loads, ["B"] * 16)
        self.assertIn("(((_e_k % 2) == 0) ? _mpp_fv_0 : _mpp_fv_1)", msl)
        at = "_frag_share[(_frag_phase) * 4608 + _frag_br * 72 + _frag_bk + {}]"
        for first in (0, 8, 16, 24):
            self.assertIn(f"&{at.format(first)}) = _sv;", msl)
        self.assertNotIn("2 * _fm + ((_fi >> 2) & 1)", msl)
        self.assertNotIn("4 * (_fn & 3) + 2 * (_fi & 3) + (_fn >> 2)", msl)
        piped = render_msl(
            matmul_bf16_int4, (a, b), _share([32, 64, 64], 4, range_num_stages=[2])
        )
        loop = piped[piped.index("for (int offset_0") :]
        fetch = loop.index("if (offset_0 + 32 < 256) {")
        self.assertIn("_frag_pf", loop[fetch : fetch + 400])
        self.assertIn("(_frag_phase ^ 1) * 4608 + _frag_br * 72", loop)
        spec = matmul_bf16_int4.bind((a, b)).config_spec
        self.assertTrue(kernel_facts(spec).fragment_sharing)
        self.assertIn(METAL_FRAGMENT_SHARE, spec._flat_fields())
        for blocks, kept in (([16, 64, 64], True), ([8, 64, 64], False)):
            with self.subTest(blocks=blocks):
                config = _share(blocks, 4)
                spec.normalize(config, _fix_invalid=True)
                self.assertEqual(METAL_FRAGMENT_SHARE in config.config, kept)
        # A tile whose elements don't split into whole row runs (16 x 32 of
        # the op's K over 8 SIMD groups' 256 threads, runs of 2) is built by
        # fragment (``_share_writes``), each element picking its byte's code
        # by its K position's parity too.
        rows = render_msl(
            matmul_bf16_int4, (a.repeat(2, 1)[:128], b), _share([16, 128, 16], 8)
        )
        self.assertIn("threadgroup bfloat _frag_share[", rows)
        self.assertNotIn("_frag_br", rows)
        self.assertIn("if (_frag_sg == ", rows)
        self.assertIn("(((_e_k % 2) == 0) ? _mpp_fv_0 : _mpp_fv_1)", rows)

    def test_seeds(self) -> None:
        """MLX's shared quantized-matmul tile seeds a matmul over a K held as
        parts whose rhs can share, past 32 rows (``share_matmul_heuristic``):
        int4_gemm at 64 rows takes 64 x 64 and 64 x 32 tiles of 64 K
        positions (a packed K block of 32) over 4 SIMD groups of 16 rows, the
        rhs shared, each built a K tile ahead and at its own K tile, the
        column tiles first, which render with and without the next tile's
        build; at 128 rows the 64-column tile alone, both ways.  No seed at
        32 rows, where the SIMD groups can't split the rows (a store outside
        the element loops), over a K held as one block (a 4-bit affine
        weight), or on the 8x8 atom."""
        a = torch.randn(64, 512, dtype=torch.bfloat16)
        b = torch.randint(-128, 127, (256, 128), dtype=torch.int8)
        seeds = heuristic_seeds(
            MetalShareMatmulHeuristic, matmul_bf16_int4.bind((a, b))
        )
        tiles = [
            (seed.config["block_sizes"], seed.config["range_num_stages"])
            for seed in seeds
        ]
        self.assertEqual(
            tiles,
            [
                ([32, 64, 64], [2]),
                ([32, 64, 64], [0]),
                ([32, 64, 32], [2]),
                ([32, 64, 32], [0]),
            ],
        )
        for seed in seeds:
            self.assertTrue(seed.config[METAL_FRAGMENT_SHARE])
            self.assertEqual(seed.config["metal_fragment_row_split"], 4)
            self.assertEqual(seed.config["metal_matmul"], "fragment")
            # MLX's grid order: the column tiles (N) first.
            self.assertEqual(seed.config["loop_orders"], [[1, 0]])
            msl = render_msl(matmul_bf16_int4, (a, b), seed)
            ahead = seed.config["range_num_stages"] == [2]
            self.assertEqual("(_frag_phase ^ 1) * " in msl, ahead)
        # Past one row block, the 64-column tile alone: the 32-column twin
        # would read the activation twice as often.
        tall = matmul_bf16_int4.bind((a.repeat(2, 1), b))
        tall_seeds = heuristic_seeds(MetalShareMatmulHeuristic, tall)
        self.assertEqual(
            [
                (s.config["block_sizes"], s.config["range_num_stages"])
                for s in tall_seeds
            ],
            [([32, 64, 64], [2]), ([32, 64, 64], [0])],
        )
        for seed in tall_seeds:
            msl = render_msl(matmul_bf16_int4, (a.repeat(2, 1), b), seed)
            ahead = seed.config["range_num_stages"] == [2]
            self.assertEqual("(_frag_phase ^ 1) * " in msl, ahead)
        few = matmul_bf16_int4.bind((a[:32], b))
        self.assertEqual(heuristic_seeds(MetalShareMatmulHeuristic, few), [])
        # A store outside the element loops keeps the rows unsplit, which
        # sharing needs.
        side = int4_side.bind((a, b))
        self.assertIsNotNone(kernel_facts(side.config_spec).fragment_share_rows)
        self.assertIsNone(kernel_facts(side.config_spec).fragment_row_block)
        self.assertEqual(heuristic_seeds(MetalShareMatmulHeuristic, side), [])
        affine = affine_mm_f16.bind(affine_args(4, 32, 64, 128, 256))
        self.assertEqual(heuristic_seeds(MetalShareMatmulHeuristic, affine), [])
        with fragment_atom(False):
            # Another shape: a binding keeps the atom it was bound under.
            eight = matmul_bf16_int4.bind((a, b[:, :96]))
            self.assertEqual(heuristic_seeds(MetalShareMatmulHeuristic, eight), [])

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

    def test_wide_k_prefetch(self) -> None:
        meta = torch.device("meta")
        k = 2**31 + 128
        args = (
            torch.empty(100, k, dtype=torch.float16, device=meta),
            torch.empty(128, k * 6 // 16, dtype=torch.int16, device=meta),
            torch.empty(128, k // 128, dtype=torch.float16, device=meta),
            torch.empty(128, k // 128, dtype=torch.float16, device=meta),
        )
        msl = render_msl(
            affine_mm_f16, args, _share([64, 64, 64], 4, range_num_stages=[2])
        )
        self.assertIn("for (long offset_2", msl)
        self.assertIn("const long _frag_kn = (offset_2 + 64 < ", msl)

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
        # Each run reads its tile through a pointer of its own.
        pointers = re.findall(r"threadgroup const half\* (_frag_sb_\w+) = ", msl)
        self.assertEqual(len(set(pointers)), 2)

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
        self.assertTrue(all(k is not None and factor == 1 for _, k, factor in tiles))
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
