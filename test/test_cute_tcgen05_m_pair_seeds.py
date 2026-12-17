"""The deep (bk=64) seeds of the M-paired block_m=512 tcgen05 tile.

CPU code-generation tests: the seeds depend only on the shape facts and
the B200 SMEM model, which the bind patches pin.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import target_facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only

PAIR_BM = 2 * TCGEN05_TWO_CTA_BLOCK_M


def _make_plain_gemm() -> helion.Kernel:
    """A fresh kernel per bind: ``Kernel.bind`` memoizes by argument key."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _plain_gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        _, n = y.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(x.dtype)
        return out

    return _plain_gemm


def _make_bias_gemm() -> helion.Kernel:
    @helion.kernel(backend="cute", static_shapes=True)
    def _bias_gemm(
        x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = y.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = (acc + bias[tile_m, tile_n]).to(x.dtype)
        return out

    return _bias_gemm


def _make_batched_gemm() -> helion.Kernel:
    @helion.kernel(backend="cute", static_shapes=True)
    def _batched_gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b, m, k = x.size()
        _, _, n = y.size()
        out = torch.empty([b, m, n], dtype=x.dtype, device=x.device)
        for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
            acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.baddbmm(
                    acc, x[tile_b, tile_m, tile_k], y[tile_b, tile_k, tile_n]
                )
            out[tile_b, tile_m, tile_n] = acc.to(x.dtype)
        return out

    return _batched_gemm


def _make_gemm_into() -> helion.Kernel:
    """The product stored into a given output, row- or column-major."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _gemm_into(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
        m, k = x.size()
        _, n = y.size()
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(x.dtype)

    return _gemm_into


def _bind(kernel: helion.Kernel, args: tuple[torch.Tensor, ...]) -> object:
    """Bind on a 148-SM B200 with its 227 KiB opt-in SMEM, on any host."""
    with (
        patch_cute_mma_support(),
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ),
        patch.object(target_facts, "per_cta_smem_capacity_bytes", return_value=232448),
    ):
        return cpu_bind(kernel, args)


def _m_pair_seeds(spec: object) -> list[dict[str, object]]:
    seeds = [dict(seed.config) for seed in spec.autotune_seed_configs()]  # pyrefly: ignore[missing-attribute]
    return [
        seed
        for seed in seeds
        if seed["block_sizes"][0] == PAIR_BM and seed.get("tcgen05_cluster_m") == 2
    ]


@onlyBackends(["cute"])
class TestCuteTcgen05MPairSeeds(TestCase):
    def _assert_deep_m_pair_seeds(
        self, args: tuple[torch.Tensor, ...], *, multi_wave: bool = False
    ) -> None:
        spec = _bind(_make_plain_gemm(), args).config_spec
        tcgen05 = spec._cute_tcgen05_config
        self.assertTrue(repair._m_pair_block_m_is_valid(tcgen05))
        m_pair = _m_pair_seeds(spec)
        deep = [seed for seed in m_pair if seed["block_sizes"][2] == 64]
        shallow = [seed for seed in m_pair if seed["block_sizes"][2] == 128]
        non_fb_shallow = [
            seed for seed in shallow if not seed.get("tcgen05_fallback_cluster")
        ]
        non_fb_deep = [
            seed for seed in deep if not seed.get("tcgen05_fallback_cluster")
        ]
        # The bk=128 pair seeds (2x1 and the 2x2 super-tile) come first and
        # keep their shallow ring; the deep ring follows on both clusters.
        # Multi-wave 512x256 grids (>= 1 slot per 4 SMs) also emit the
        # complete-arena ab=4 c=2 l2=[4] pair and fallback-cluster twins.
        self.assertEqual(len(non_fb_shallow), 2)
        self.assertEqual(len(shallow), 3 if multi_wave else 2)
        self.assertEqual(
            [seed["tcgen05_cluster_n"] for seed in non_fb_deep],
            [2, 1, 2, 1] if multi_wave else [2, 1],
        )
        self.assertEqual(len(deep), 7 if multi_wave else 2)
        all_seeds = [dict(seed.config) for seed in spec.autotune_seed_configs()]
        self.assertLess(
            max(all_seeds.index(seed) for seed in non_fb_shallow),
            min(all_seeds.index(seed) for seed in non_fb_deep),
        )
        for seed in non_fb_deep:
            self.assertEqual(
                seed["block_sizes"], [PAIR_BM, TCGEN05_TWO_CTA_BLOCK_N, 64]
            )
            self.assertEqual(seed["pid_type"], "persistent_interleaved")
            self.assertEqual(seed["tcgen05_cluster_m"], 2)
            expected_shapes = {(3, 4, 1), (4, 2, 4)} if multi_wave else {(3, 4, 1)}
            self.assertIn(
                (
                    seed["tcgen05_ab_stages"],
                    seed["tcgen05_c_stages"],
                    seed["l2_groupings"][0],
                ),
                expected_shapes,
            )
            self.assertEqual(seed["tcgen05_acc_stages"], 2)
            self.assertEqual(seed["indexing"], ["tensor_descriptor"] * 3)
            # Like every tcgen05 seed where the knob is searched (sm_100).
            self.assertIs(seed["cute_pdl"], True)
            self.assertNotIn("tcgen05_strategy", seed)
            self.assertNotIn("tcgen05_persistence_model", seed)
            # The seed is a valid config as written and the search's
            # projection leaves it alone.
            strict = dict(seed)
            spec.normalize(strict, _fix_invalid=False)
            projected = dict(seed)
            spec.normalize(projected, _fix_invalid=True)
            for key in (
                "block_sizes",
                "tcgen05_cluster_m",
                "tcgen05_cluster_n",
                "tcgen05_ab_stages",
                "tcgen05_acc_stages",
                "tcgen05_c_stages",
                "pid_type",
            ):
                self.assertEqual(projected[key], seed[key], key)
            self.assertEqual(projected["tcgen05_strategy"], "role_local_monolithic")
            self.assertEqual(
                projected["tcgen05_persistence_model"], "static_persistent"
            )
        self.assertTrue(
            smem.c_stages_fits(
                tcgen05,
                bm=PAIR_BM,
                bn=TCGEN05_TWO_CTA_BLOCK_N,
                bk=64,
                cluster_m=2,
                ab_stages=3,
                c_stages=4,
                has_source_c=False,
            )
        )
        self.assertFalse(
            smem.c_stages_fits(
                tcgen05,
                bm=PAIR_BM,
                bn=TCGEN05_TWO_CTA_BLOCK_N,
                bk=64,
                cluster_m=2,
                ab_stages=4,
                c_stages=2,
                has_source_c=False,
            )
        )

    def test_a_column_major_output_prices_the_with_source_c_ring(self) -> None:
        """fp16 4096x2048x4096, stored row-major and as its transpose.

        A column-major output keeps CuTe's (128, 64) C subtile (the plain
        narrow rule retiles row-major stores only), 16 KiB per stage where
        a row-major plain store takes (128, 32): ``c_stages_fits`` charges
        it so, the deep M-pair seeds keep two C stages beside three 48 KiB
        AB stages, and a sampled M-paired tile at four AB stages drops its
        four-deep C ring (a 192 KiB AB ring beside a 64 KiB C ring fails in
        libNVVM). The row-major product keeps the four-deep rings.
        """
        m, n, k = 4096, 2048, 4096
        x = torch.empty([m, k], dtype=torch.float16)
        y = torch.empty([n, k], dtype=torch.float16).T
        out = torch.empty([m, n], dtype=torch.float16)
        results = {}
        for label, args in (("row", (x, y, out)), ("col", (y.T, x.T, out.T))):
            spec = _bind(_make_gemm_into(), args).config_spec
            tcgen05 = spec._cute_tcgen05_config
            self.assertEqual(
                tcgen05.pipeline_smem_facts.output_column_major, label == "col"
            )
            deep = [
                seed for seed in _m_pair_seeds(spec) if seed["block_sizes"][2] == 64
            ]
            sample = dict(deep[0])
            sample["tcgen05_ab_stages"] = 4
            sample["tcgen05_c_stages"] = 4
            spec.normalize(sample, _fix_invalid=True)
            results[label] = (
                # the 256x256 pair at five 32 KiB AB stages, four C stages
                smem.c_stages_fits(
                    tcgen05,
                    bm=TCGEN05_TWO_CTA_BLOCK_M,
                    bn=TCGEN05_TWO_CTA_BLOCK_N,
                    bk=64,
                    cluster_m=2,
                    ab_stages=5,
                    c_stages=4,
                    has_source_c=False,
                ),
                [
                    (seed["tcgen05_ab_stages"], seed["tcgen05_c_stages"])
                    for seed in deep
                ],
                (sample["tcgen05_ab_stages"], sample["tcgen05_c_stages"]),
            )
        self.assertEqual(results["row"], (True, [(3, 4), (3, 4)], (4, 4)))
        self.assertEqual(results["col"], (False, [(3, 2), (3, 2)], (4, 2)))

    def test_gradient_gemms_seed_the_deep_pair_ring(self) -> None:
        """Both 2048x4096x2048 gradient GEMMs (K-major B, M-major A).

        Their 512x256 pair grid is one wave of 128 CTAs; the seeded ring is
        the config both cold searches that reached it selected.
        """
        m, k, n = 2048, 4096, 2048
        mat1 = torch.empty([m, k], dtype=torch.float16)
        mat2 = torch.empty([k, n], dtype=torch.float16)
        grad_out = torch.empty([m, n], dtype=torch.float16)
        self._assert_deep_m_pair_seeds((grad_out, mat2.T))
        self._assert_deep_m_pair_seeds((mat1.T, grad_out))

    def test_flattened_batch_gemm_seeds_the_deep_pair_ring(self) -> None:
        """A [B*M, K] x [K, N] GEMM (broadcast_matmul: 8192x1024x768)."""
        x = torch.empty([16 * 512, 768], dtype=torch.float16)
        w = torch.empty([768, 1024], dtype=torch.float16)
        self._assert_deep_m_pair_seeds((x, w))

    def test_square_gemm_keeps_the_shallow_pair_seeds_and_adds_the_deep_ring(
        self,
    ) -> None:
        x = torch.empty([4096, 4096], dtype=torch.bfloat16)
        y = torch.empty([4096, 4096], dtype=torch.bfloat16)
        # 4096^3 has 64 2x2 512x256 slots (>= 37 on 148-SM B200), so it is
        # multi-wave and also receives the ab=4 c=2 l2=[4] pair and fallback
        # twins.
        self._assert_deep_m_pair_seeds((x, y), multi_wave=True)

    def test_a_k_tail_seeds_the_deep_pair_ring(self) -> None:
        """K = 31 x 64 + 32: the TMA producer issues the partial last K tile
        of both A subtiles and of B as whole boxes, zero-filled past K, so
        the pair seeds and their search projection are the whole-K ones."""
        x = torch.empty([2048, 2016], dtype=torch.float16)
        y = torch.empty([2016, 4096], dtype=torch.float16)
        self._assert_deep_m_pair_seeds((x, y))

    def test_no_deep_pair_seeds_where_the_pair_tile_is_invalid(self) -> None:
        """Rows not divisible by 512, an exact-shape epilogue and a
        batched GEMM keep the seed list as it was."""
        cases: list[tuple[helion.Kernel, tuple[torch.Tensor, ...]]] = [
            (
                _make_plain_gemm(),
                (
                    torch.empty([1792, 2048], dtype=torch.float16),
                    torch.empty([2048, 2048], dtype=torch.float16),
                ),
            ),
            (
                _make_batched_gemm(),
                (
                    torch.empty([4, 1024, 512], dtype=torch.float16),
                    torch.empty([4, 512, 1024], dtype=torch.float16),
                ),
            ),
        ]
        for kernel, args in cases:
            spec = _bind(kernel, args).config_spec
            tcgen05 = spec._cute_tcgen05_config
            self.assertEqual(seeds._m_pair_deep_seed_configs(tcgen05), [])
            self.assertFalse(
                any(seed["block_sizes"][2] == 64 for seed in _m_pair_seeds(spec)),
                [tuple(t.shape) for t in args],
            )
        # 2-D residual aux epilogues on whole 512-row grids now receive M-pair
        # deep seeds (including epi_tma and CLC variants).
        aux_spec = _bind(
            _make_bias_gemm(),
            (
                torch.empty([2048, 4096], dtype=torch.float16),
                torch.empty([4096, 2048], dtype=torch.float16),
                torch.empty([2048, 2048], dtype=torch.float16),
            ),
        ).config_spec
        aux_deep = seeds._m_pair_deep_seed_configs(aux_spec._cute_tcgen05_config)
        self.assertTrue(
            any(s.config.get("tcgen05_aux_load_mode") == "epi_tma" for s in aux_deep)
        )
        self.assertTrue(
            any(
                s.config.get("tcgen05_persistence_model") == "clc_persistent"
                for s in aux_deep
            )
        )

    def test_deep_pair_seeds_need_the_b200_smem_budget(self) -> None:
        """Without a recorded AB budget the ring cannot be sized: no seeds."""
        x = torch.empty([2048, 2048], dtype=torch.float16)
        y = torch.empty([2048, 4096], dtype=torch.float16)
        spec = _bind(_make_plain_gemm(), (x, y)).config_spec
        tcgen05 = spec._cute_tcgen05_config
        self.assertEqual(len(seeds._m_pair_deep_seed_configs(tcgen05)), 2)
        with patch.object(tcgen05, "ab_stages_three_search_constraints", None):
            self.assertEqual(seeds._m_pair_deep_seed_configs(tcgen05), [])

    def test_m_pair_refuses_dedicated_c_input_producer_warp(self) -> None:
        """M-paired block_m=512 refuses a dedicated c_input producer warp
        (aux_producer only produces one 256-row tile per work tile)."""
        with cpu_target():
            bound = _make_bias_gemm()._bind_isolated(
                (
                    torch.empty([2048, 4096], dtype=torch.bfloat16),
                    torch.empty([4096, 2048], dtype=torch.bfloat16),
                    torch.empty([2048, 2048], dtype=torch.bfloat16),
                )
            )
            cfg = helion.Config(
                block_sizes=[512, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_strategy="role_local_with_scheduler",
                tcgen05_warp_spec_scheduler_warps=1,
                tcgen05_warp_spec_c_input_warps=1,
            )
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported, "c_input producer warp"
            ):
                bound.to_code(cfg)
            repaired = dict(cfg.config)
            bound.config_spec.normalize(repaired, _fix_invalid=True)
            self.assertEqual(repaired["block_sizes"][0], 256)


if __name__ == "__main__":
    unittest.main()
