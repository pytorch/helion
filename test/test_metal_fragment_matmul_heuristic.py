"""The autotuner's seeds for a few-row K-loop matmul on fragments
(``metal/fragment_matmul_heuristic.py``), from CPU binds; the GPU module
``test_metal_fragment_mma.py`` compiles and runs one."""

from __future__ import annotations

import unittest

import pytest
import torch

import helion
from helion._compiler.metal.fragment_matmul_heuristic import (
    MetalFragmentMatmulHeuristic,
)
from helion._compiler.metal.search_surface import kernel_facts
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import affine_args
from helion._testing.metal_fragment import affine_mm
from helion._testing.metal_staged import dequant_args
from helion._testing.metal_staged import dequant_mm
import helion.language as hl

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def two_loops(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two K loops over different K blocks, each storing its own product:
    no one tile serves both."""
    m, k = x.size()
    k2 = z.size(0)
    n = y.size(1)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    out2 = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        a = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            a = torch.addmm(a, x[tile_m, tile_k], y[tile_k, tile_n])
        b = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k2):
            b = torch.addmm(b, x[tile_m, tile_k], z[tile_k, tile_n])
        out[tile_m, tile_n] = a
        out2[tile_m, tile_n] = b
    return out, out2


@helion.kernel(backend="metal", static_shapes=True)
def computed_beside_views(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two products of x in one K loop: one of a computed rhs, which MPP's
    register runs take, one of two device views, which they don't."""
    m, k = x.size()
    n = y.size(1)
    out_y = torch.empty([m, n], dtype=F32, device=x.device)
    out_z = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_y = hl.zeros([tile_m, tile_n], dtype=F32)
        acc_z = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc_y = torch.addmm(acc_y, x[tile_m, tile_k], y[tile_k, tile_n] * 2)
            acc_z = torch.addmm(acc_z, x[tile_m, tile_k], z[tile_k, tile_n])
        out_y[tile_m, tile_n] = acc_y
        out_z[tile_m, tile_n] = acc_z
    return out_y, out_z


def _seeds(
    bound: helion.runtime.kernel.BoundKernel,
    matmul: str = "fragment",
    *,
    native_dtype: bool = False,
) -> list[tuple[list[int], int]]:
    """The heuristic's ``matmul`` seeds' ``(block_sizes, num_warps)``: its
    fragment configs (plain or ``metal_fragment_native_dtype=True``), or their
    MPP twins (``"mpp"``), which follow them."""
    seeds = heuristic_seeds(MetalFragmentMatmulHeuristic, bound)
    kinds = [c.config["metal_matmul"] for c in seeds]
    assert kinds == sorted(kinds, key=("fragment", "mpp").index), kinds
    return [
        (c.config["block_sizes"], c.config["num_warps"])
        for c in seeds
        if c.config["metal_matmul"] == matmul
        and (
            matmul != "fragment"
            or bool(c.config.get("metal_fragment_native_dtype", False)) == native_dtype
        )
    ]


#: At K 1024: 8 K tiles of 128, so 8 SIMD groups split the loop (16 capped
#: at 8).
FEW_ROWS = [([16, 16, 128], 8), ([16, 32, 128], 8)]


class TestFragmentMatmulSeeds(unittest.TestCase):
    def test_few_rows(self) -> None:
        """A dequantized rhs at 8 rows: the largest fragment K tile (128),
        16 or 32 columns, 8 SIMD groups splitting K's 8 tiles; 16 where K
        has 16 tiles or more; planted at bind through the registry, the
        default config unchanged."""
        bound = dequant_mm.bind(dequant_args(8, 4096, 1024))
        spec = bound.config_spec
        self.assertEqual(kernel_facts(spec).fragment_blocks, ((0, 1, 2),))
        self.assertEqual(_seeds(bound), FEW_ROWS)
        self.assertEqual(_seeds(bound, native_dtype=True), FEW_ROWS)
        self.assertIn(MetalFragmentMatmulHeuristic.name, spec.autotuner_heuristics)
        # Among the search surface's fragment seeds, which name no blocks
        # but the row-split seed's (its row block whole fragments per SIMD
        # group).
        planted = [
            (c.config["block_sizes"], c.config["num_warps"])
            for c in spec.compiler_seed_configs
            if c.config.get("metal_matmul") == "fragment"
            and "block_sizes" in c.config
            and "metal_fragment_row_split" not in c.config
            and not c.config.get("metal_fragment_native_dtype")
        ]
        self.assertEqual(planted, FEW_ROWS)
        self.assertEqual(spec.default_config().config["block_sizes"], [16, 16, 16])
        self.assertEqual(
            _seeds(dequant_mm.bind(dequant_args(8, 4096, 2048))),
            [
                ([16, 16, 128], 8),
                ([16, 16, 128], 16),
                ([16, 32, 128], 8),
                ([16, 32, 128], 16),
            ],
        )

    def test_mpp_twins(self) -> None:
        """Up to 8 rows each fragment seed has an MPP twin, the same tile,
        threads and split on MPP's register runs, after every fragment
        seed: at one row the twin builds the dequantized rhs in the op's
        cooperative tensors and splits K's tiles over its 8 SIMD groups.
        At 16 and 32 rows none; nor beside two device views, which take no
        register run; nor over a K held as parts (int4_gemm's two codes to
        a byte, which MPP's register runs refuse)."""
        for m in (1, 4, 8):
            with self.subTest(m=m):
                bound = dequant_mm.bind(dequant_args(m, 4096, 1024))
                self.assertEqual(_seeds(bound, "mpp"), FEW_ROWS)
                twins = [
                    c
                    for c in heuristic_seeds(MetalFragmentMatmulHeuristic, bound)
                    if c.config["metal_matmul"] == "mpp"
                ]
                self.assertTrue(
                    all(c.config["num_threads"] == [1, 1, 32] for c in twins)
                )
        args = dequant_args(1, 4096, 1024)
        bound = dequant_mm.bind(args)
        (twin, *_) = (
            c
            for c in heuristic_seeds(MetalFragmentMatmulHeuristic, bound)
            if c.config["metal_matmul"] == "mpp"
        )
        msl = render_msl(dequant_mm, args, twin)
        self.assertIn("get_right_input_cooperative_tensor", msl)
        self.assertRegex(
            msl,
            r"for \(int (offset_\d+) = _frag_sg \* _BLOCK_SIZE_\d+; \1 < 1024; "
            r"\1 \+= 8 \* _BLOCK_SIZE_\d+\)",
        )
        h = torch.float16
        views = addmm_k_loop.bind(
            (torch.randn(8, 2048, dtype=h), torch.randn(2048, 256, dtype=h))
        )
        self.assertNotEqual(_seeds(views), [])
        self.assertEqual(_seeds(views, "mpp"), [])
        # A twin's register runs split K only where every op takes one.
        mixed = computed_beside_views.bind(
            (
                torch.randn(8, 2048, dtype=h),
                torch.randn(2048, 256, dtype=h),
                torch.randn(2048, 256, dtype=h),
            )
        )
        self.assertNotEqual(_seeds(mixed), [])
        self.assertEqual(_seeds(mixed, "mpp"), [])
        for m in (16, 32):
            with self.subTest(m=m):
                bound = dequant_mm.bind(dequant_args(m, 4096, 1024))
                self.assertEqual(_seeds(bound), FEW_ROWS)
                self.assertEqual(_seeds(bound, "mpp"), [])
        matmul_bf16_int4 = helion.kernel(
            import_example("int4_gemm").matmul_bf16_int4.fn,
            backend="metal",
            static_shapes=True,
        )
        packed = torch.randint(-128, 127, (256, 256), dtype=torch.int8)
        for m in (2, 8):
            with self.subTest(parts=m):
                bound = matmul_bf16_int4.bind(
                    (torch.randn(m, 512, dtype=torch.bfloat16), packed)
                )
                self.assertNotEqual(_seeds(bound), [])
                self.assertEqual(_seeds(bound, "mpp"), [])

    def test_straddling_codes(self) -> None:
        """5-bit codes that straddle 16-bit words, the case the seeds are
        for (a 16-position run per lane holds whole words), at 4, 8 and 32
        rows."""
        for m in (4, 8, 32):
            with self.subTest(m=m):
                self.assertEqual(
                    _seeds(affine_mm.bind(affine_args(5, 128, m, 256, 1024))), FEW_ROWS
                )

    def test_k_extent(self) -> None:
        """A K shorter than the largest K tile takes its own extent, one
        tile, which no SIMD groups split; 4 tiles split over 4 SIMD
        groups, the most that each have a tile."""
        self.assertEqual(
            _seeds(dequant_mm.bind(dequant_args(8, 256, 64))),
            [([16, 16, 64], 1), ([16, 32, 64], 1)],
        )
        self.assertEqual(
            _seeds(dequant_mm.bind(dequant_args(8, 256, 512))),
            [([16, 16, 128], 4), ([16, 32, 128], 4)],
        )

    def test_no_seed(self) -> None:
        """No seed past 32 rows (the staged-matmul seeds and MPP's default
        serve those), nor for matmuls over different K loops."""
        bound = dequant_mm.bind(dequant_args(64, 4096, 1024))
        self.assertEqual(heuristic_seeds(MetalFragmentMatmulHeuristic, bound), [])
        bound = two_loops.bind(
            (torch.randn(8, 256), torch.randn(256, 64), torch.randn(128, 64))
        )
        self.assertEqual(len(set(kernel_facts(bound.config_spec).fragment_blocks)), 2)
        self.assertEqual(heuristic_seeds(MetalFragmentMatmulHeuristic, bound), [])

    def test_fixed_k_grouped_fold_seeds(self) -> None:
        """A few-row grouped-quant kernel with a fixed K block (e.g.
        block_size=128) and additive fold over per-K-tile products receives
        [16, 16] and [16, 32] fragment seeds with 4 and 8 K-split warps."""

        @helion.kernel(backend="metal", static_shapes=True)
        def grouped_f16(
            x: torch.Tensor,
            w: torch.Tensor,
            sc: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            out = torch.empty([m, n], dtype=torch.float16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=128):
                    d = hl.dot(
                        x[tile_m, tile_k], w[tile_n, tile_k].T, out_dtype=torch.float32
                    )
                    acc = (
                        acc
                        + d * sc[tile_k.begin // 128, tile_n].to(torch.float32)[None, :]
                    )
                out[tile_m, tile_n] = acc.to(torch.float16)
            return out

        x = torch.zeros((8, 1024), dtype=torch.float16)
        w = torch.zeros((256, 1024), dtype=torch.float16)
        sc = torch.ones((8, 256), dtype=torch.float16)
        bound = grouped_f16.bind((x, w, sc))
        self.assertEqual(
            _seeds(bound),
            [([16, 16], 4), ([16, 16], 8), ([16, 32], 4), ([16, 32], 8)],
        )


if __name__ == "__main__":
    unittest.main()
