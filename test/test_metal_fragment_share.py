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
from helion._compiler.metal.search_surface import METAL_FRAGMENT_SHARE
from helion._compiler.metal.search_surface import kernel_facts
from helion._testing import TestCase
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm_f16
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import fragment_config
from helion._testing.metal_fragment import fragment_transposed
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
        x stays the MMA's A, each SIMD group building B fragment ``b`` when
        ``b % 4`` is its index, two tiles of 64 rows padded to 40 halves,
        the run's phase picking one and flipping after its reads, one barrier
        per K tile, and every lane's B elements read from the tile at the K
        and column it wrote them at, four at a time (a vector store and
        load); over a 64-deep K tile, whose two steps'
        fragments are built before the first step's MMAs, still behind one
        barrier; and in a persistent launch, whose threadgroups run the K
        loop once per output tile, the same one barrier per run over 3 K
        tiles (an odd count), the phase carrying over the tiles."""
        args = affine_args(4, 32, 100, 256, 512)
        msl = render_msl(affine_mm_f16, args, _share([64, 64, 32], 4))
        self.assertFalse(fragment_transposed(msl))
        self.assertIn("threadgroup half _frag_share[5120];", msl)
        self.assertEqual(msl.count("ushort _frag_phase = 0;"), 1)
        self.assertEqual(msl.count("_frag_phase ^= 1;"), 1)
        for sg in range(4):
            self.assertEqual(msl.count(f"if (_frag_sg == {sg}) {{"), 1, sg)
        self.assertEqual(msl.count("threadgroup_barrier("), 1)
        at = r"_frag_share\[_frag_phase \* 2560 \+ _e_n \* 40 \+ _e_k\]"
        # A lane's elements lie in fours along K: each four is built into a
        # vector, stored, and loaded back, at the first's K and column.
        self.assertEqual(msl.count("_sv[_fi & 3] = static_cast<half>("), 64)
        store = rf"\*reinterpret_cast<threadgroup half4\*>\(&{at}\) = _sv;"
        self.assertEqual(len(re.findall(store, msl)), 16)
        load = (
            rf"const auto _sv = \*reinterpret_cast<threadgroup const half4\*>\(&{at}\);"
        )
        self.assertEqual(len(re.findall(load, msl)), 16)
        self.assertEqual(msl.count("_frag_b[0] = _sv[0];"), 1)
        self.assertEqual(msl.count("_frag_b[63] = _sv[3];"), 1)
        deep = render_msl(affine_mm_f16, args, _share([64, 64, 64], 4))
        self.assertIn("threadgroup half _frag_share[9216];", deep)
        self.assertEqual(deep.count("threadgroup_barrier("), 1)
        self.assertEqual(deep.count("if (_frag_sg == 0) {"), 2)
        first_read = deep.index("const auto _sv = ")
        self.assertLess(deep.rindex("if (_frag_sg == 3) {"), first_read)
        odd = render_msl(
            affine_mm_f16,
            affine_args(4, 32, 64, 128, 96),
            _share([64, 64, 32], 4, pid_type="persistent_blocked"),
        )
        self.assertEqual(odd.count("threadgroup_barrier("), 1)
        self.assertEqual(odd.count("_frag_phase ^= 1;"), 1)
        self.assertLess(odd.index("ushort _frag_phase = 0;"), odd.index("for ("))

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
                self.assertIn("threadgroup const half4*>(&_frag_share[", msl)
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
        fragments hold as its bits."""
        x, *weight = affine_args(4, 32, 64, 128, 256)
        args = (x.to(torch.bfloat16), *weight)
        msl = render_msl(affine_mm_f16, args, _share([64, 64, 32], 2))
        self.assertIn("threadgroup bfloat _frag_share[5120];", msl)
        # A lane's vectors hold a bfloat's bits, as its fragments do: a
        # thread array of bfloat is miscompiled (``nax_storage``).
        self.assertIn("ushort4 _sv;", msl)
        self.assertIn("_sv[_fi & 3] = as_type<ushort>(", msl)
        self.assertIn("*reinterpret_cast<threadgroup ushort4*>(&_frag_share[", msl)
        self.assertIn(
            "const auto _sv = *reinterpret_cast<threadgroup const ushort4*>(&_frag_share[",
            msl,
        )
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
