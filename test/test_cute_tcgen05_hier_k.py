from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.cute.cute_mma import analyze_cute_mma_node
from helion._testing import TestCase
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl
from helion.runtime.cute.plan_facts import Tcgen05StaticTensorMap

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def _head_merge_mm_of_128_rows(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, h, s, d = o.size()
    n = w.size(0)
    h = hl.specialize(h)
    w3 = w.view(n, h, d)
    out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, 128, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for hh in hl.grid(h):
            for tile_d in hl.tile(d):
                acc = torch.addmm(
                    acc, o[tile_b.begin, hh, tile_s, tile_d], w3[tile_n, hh, tile_d].T
                )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _head_merge_mm_nk(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, h, s, d = o.size()
    n = w.size(0)
    h = hl.specialize(h)
    w3 = w.view(n, h, d)
    out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for hh in hl.grid(h):
            for tile_d in hl.tile(d):
                acc = torch.addmm(
                    acc, o[tile_b.begin, hh, tile_s, tile_d], w3[tile_n, hh, tile_d].T
                )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _sum_over_heads(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for head in hl.grid(x.size(1)):
            for tile_k in hl.tile(x.size(2)):
                acc = torch.addmm(acc, x[tile_m, head, tile_k], w[head, tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


def _bind_sum_over_heads(m: int, n: int, heads: int, k: int) -> BoundKernel:
    x = torch.empty(m, heads, k, dtype=torch.bfloat16)
    w = torch.empty(heads, n, k, dtype=torch.bfloat16).mT
    return _sum_over_heads._bind_isolated(
        (x, w, torch.empty(m, n, dtype=torch.bfloat16))
    )


@helion.kernel(static_shapes=True)
def _relu_of_sum_over_heads(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for head in hl.grid(x.size(1)):
            for tile_k in hl.tile(x.size(2)):
                acc = torch.addmm(acc, x[tile_m, head, tile_k], w[head, tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc + bias[tile_n]).to(out.dtype)


@helion.kernel(static_shapes=True)
def _head_merge_mm_kn(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, h, s, d = o.size()
    n = w.size(1)
    h = hl.specialize(h)
    w3 = w.view(h, d, n)
    out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for hh in hl.grid(h):
            for tile_d in hl.tile(d):
                acc = torch.addmm(
                    acc, o[tile_b.begin, hh, tile_s, tile_d], w3[hh, tile_d, tile_n]
                )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _head_merge_wgrad(o: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    b, h, s, d = o.size()
    n = dy.size(-1)
    b = hl.specialize(b)
    dy3 = dy.view(b, s, n)
    dw = torch.empty([n, h, d], dtype=o.dtype, device=o.device)
    for tile_n, tile_h, tile_d in hl.tile([n, h, d], block_size=[None, 1, None]):
        acc = hl.zeros([tile_n, tile_d], dtype=torch.float32)
        for bi in hl.grid(b):
            for tile_s in hl.tile(s):
                acc = torch.addmm(
                    acc,
                    dy3[bi, tile_s, tile_n].T,
                    o[bi, tile_h.begin, tile_s, tile_d],
                )
        dw[tile_n, tile_h.begin, tile_d] = acc.to(dw.dtype)
    return dw.view(n, h * d)


@helion.kernel(static_shapes=True)
def _head_merge_outer_carry_op(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, h, s, d = o.size()
    n = w.size(0)
    h = hl.specialize(h)
    w3 = w.view(n, h, d)
    out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for hh in hl.grid(h):
            acc = acc * 0.5
            for tile_d in hl.tile(d):
                acc = torch.addmm(
                    acc, o[tile_b.begin, hh, tile_s, tile_d], w3[tile_n, hh, tile_d].T
                )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _head_merge_outer_sibling_loop(
    o: torch.Tensor, w: torch.Tensor, counter: torch.Tensor
) -> torch.Tensor:
    b, h, s, d = o.size()
    n = w.size(0)
    h = hl.specialize(h)
    w3 = w.view(n, h, d)
    out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for hh in hl.grid(h):
            for _ in hl.grid(2):
                hl.atomic_add(counter, [0], 1)
            for tile_d in hl.tile(d):
                acc = torch.addmm(
                    acc, o[tile_b.begin, hh, tile_s, tile_d], w3[tile_n, hh, tile_d].T
                )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _head_merge_wgrad_with_batched_aux(
    o: torch.Tensor, dy: torch.Tensor, prev: torch.Tensor
) -> torch.Tensor:
    b, h, s, d = o.size()
    n = dy.size(-1)
    b = hl.specialize(b)
    dy3 = dy.view(b, s, n)
    dw = torch.empty([n, h, d], dtype=o.dtype, device=o.device)
    for tile_n, tile_h, tile_d in hl.tile([n, h, d], block_size=[None, 1, None]):
        acc = hl.zeros([tile_n, tile_d], dtype=torch.float32)
        for bi in hl.grid(b):
            for tile_s in hl.tile(s):
                acc = torch.addmm(
                    acc,
                    dy3[bi, tile_s, tile_n].T,
                    o[bi, tile_h.begin, tile_s, tile_d],
                )
        dw[tile_n, tile_h.begin, tile_d] = (
            acc + prev[tile_n, tile_h.begin, tile_d].to(torch.float32)
        ).to(dw.dtype)
    return dw.view(n, h * d)


@helion.kernel(static_shapes=True)
def _head_merge_mm_fp8(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, h, s, d = o.size()
    n = w.size(0)
    h = hl.specialize(h)
    w3 = w.view(n, h, d)
    out = torch.empty([b, s, n], dtype=torch.bfloat16, device=o.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for hh in hl.grid(h):
            for tile_d in hl.tile(d):
                acc = hl.dot(
                    o[tile_b.begin, hh, tile_s, tile_d],
                    w3[tile_n, hh, tile_d].T,
                    acc=acc,
                )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    l_sz, m, k = a.size()
    n = b.size(2)
    out = torch.empty([l_sz, m, n], dtype=a.dtype, device=a.device)
    for tile_l, tm, tn in hl.tile([l_sz, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tile_l.begin, tm, tk], b[tile_l.begin, tk, tn])
        out[tile_l.begin, tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_decode(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, s, k = x.size()
    n = w.size(0)
    out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_b.begin, tile_s, tile_k], w[tile_n, tile_k].T)
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_cross_row_reduce(
    x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    b, s, k = x.size()
    n = w.size(0)
    out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_b.begin, tile_s, tile_k], w[tile_n, tile_k].T)
        # Cross-row reduction over tile_s must NOT collapse across batches.
        out[tile_b.begin, tile_s, tile_n] = (acc - acc.sum(dim=0, keepdim=True)).to(
            out.dtype
        )
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_with_batched_aux(
    x: torch.Tensor, w: torch.Tensor, prev: torch.Tensor
) -> torch.Tensor:
    b, s, k = x.size()
    n = w.size(0)
    out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_b.begin, tile_s, tile_k], w[tile_n, tile_k].T)
        out[tile_b.begin, tile_s, tile_n] = (
            acc + prev[tile_b.begin, tile_s, tile_n].to(torch.float32)
        ).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_reordered_dims(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, k, s = x.size()
    n = w.size(0)
    out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            # tile_k sits between tile_b.begin and tile_s: swapping them would
            # reorder the loaded [tile_k, tile_s] tile to [tile_s, tile_k].
            acc = torch.addmm(
                acc, x[tile_b.begin, tile_k, tile_s].T, w[tile_n, tile_k].T
            )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_col_major_out(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, s, k = x.size()
    n = w.size(0)
    out = torch.empty([s, n, b], dtype=x.dtype, device=x.device).permute(0, 2, 1)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_b.begin, tile_s, tile_k], w[tile_n, tile_k].T)
        out[tile_s, tile_b.begin, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_oversized_out(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    b, s, k = x.size()
    n = w.size(0)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_b.begin, tile_s, tile_k], w[tile_n, tile_k].T)
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_reordered_tile1(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, k, s = x.size()
    n = w.size(0)
    out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=1):
            # block_size=1 tile still produces a dim between tile_b.begin and
            # tile_s: must not collapse.
            acc = torch.addmm(
                acc, x[tile_b.begin, tile_k, tile_s].T, w[tile_n, tile_k].T
            )
        out[tile_b.begin, tile_s, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _plain_gemm_trailing_singleton_out(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        out[tile_m, tile_n, 0] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _batched_shared_w_pinned_flatten(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, s, k = x.size()
    n = w.size(0)
    out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_n in hl.tile([b, s, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_b.begin, tile_s, tile_k], w[tile_n, tile_k].T)
        out[tile_b.begin, tile_s, tile_n] = (acc + tile_n.block_size).to(out.dtype)
    return out


class TestCuteTcgen05HierK(TestCase):
    def test_hier_k_head_merge_nk_and_kn_codegen(self) -> None:
        o = torch.empty((2, 8, 512, 64), dtype=torch.bfloat16)
        w_nk = torch.empty((512, 512), dtype=torch.bfloat16)
        w_kn = torch.empty((512, 512), dtype=torch.bfloat16)
        with cpu_target():
            bk_nk = cpu_bind(_head_merge_mm_nk, (o, w_nk))
            bk_kn = cpu_bind(_head_merge_mm_kn, (o, w_kn))
            for label, bk in (("nk", bk_nk), ("kn", bk_kn)):
                st = bk.config_spec.tcgen05
                self.assertTrue(st.search_enabled, label)
                self.assertTrue(st.matmul_operands_tma_provable, label)
                self.assertEqual(st.matmul_compile_time_static_extents, (512, 512, 512))
                seeds = [
                    c
                    for _, c in ConfigGeneration(
                        bk.config_spec
                    ).seed_flat_config_pairs()
                ]
                self.assertGreater(len(seeds), 0, label)
                code = bk.to_triton_code(seeds[0])
                self.assertIn("'lhs_hier_k_view':", code, label)
                self.assertIn("'rhs_hier_k_view':", code, label)
                self.assertIn("'k_total_size': 512", code, label)
                self.assertIn("cute.local_tile(tma_tensor_a,", code, label)
                # The outer K loop is a part of the product: no loop runs it again.
                self.assertNotIn("end_pass", code, label)

    def test_untuned_sums_over_heads_run_on_the_tensor_cores(self) -> None:
        # The default tile has more rows than the output, or the last one ends past it.
        # Without tcgen05 the K loop runs in threads, one element at a time:
        #     tmp0 = (x.iterator + ...).load()
        #     dot_product_0 = tmp0 * tmp1
        for m, n, heads, k in (
            (128, 4096, 16, 96),
            (100, 4096, 16, 96),
            (200, 1024, 8, 64),
            (320, 1024, 8, 64),
            (300, 1000, 8, 48),
        ):
            with self.subTest(m=m, n=n, heads=heads, k=k), gb300_target():
                bound = _bind_sum_over_heads(m, n, heads, k)
                code = bound.to_code(bound.config_spec.default_config())
                self.assertIn("cute.gemm(", code)
                self.assertNotIn("dot_product_0", code)

    def test_partial_tiles_over_heads_run_where_those_of_one_k_do(self) -> None:
        # Persistent tiles of one CTA, of a pair and of two pairs that share rows of A.
        # (A pair of 128 rows takes K in steps of 64.)
        for rows, depth, options in (
            (64, 32, {}),
            (128, 32, {}),
            (128, 64, {"tcgen05_cluster_m": 2, "tcgen05_cta_group": "two"}),
            (256, 32, {"tcgen05_cluster_m": 2}),
            (256, 32, {"tcgen05_cluster_m": 2, "tcgen05_cluster_n": 2}),
        ):
            config = helion.Config(
                block_sizes=[rows, 64, depth],
                pid_type="persistent_interleaved",
                **options,  # pyrefly: ignore[bad-argument-type]
            )
            # (Heads of whole steps, and heads whose last step TMA fills with zeros.)
            for k in (64, 48):
                with self.subTest(rows=rows, k=k, **options), gb300_target():
                    code = _bind_sum_over_heads(200, 1024, 8, k).to_code(config)
                    self.assertIn("cute.gemm(", code)

    def test_a_bias_keeps_partial_tiles_over_heads_in_threads(self) -> None:
        # The epilogue that stores out[tile_m, tile_n] = torch.relu(acc + bias[tile_n])
        # cannot leave out the rows past 200. Planned for tcgen05, this tile raised
        # BackendUnsupported: "requires pure tcgen05 TMA loading".
        x = torch.empty(200, 8, 64, dtype=torch.bfloat16)
        w = torch.empty(8, 1024, 64, dtype=torch.bfloat16).mT
        bias, out = torch.empty(1024), torch.empty(200, 1024, dtype=torch.bfloat16)
        config = helion.Config(
            block_sizes=[64, 64, 32], pid_type="persistent_interleaved"
        )
        with gb300_target():
            bound = _relu_of_sum_over_heads._bind_isolated((x, w, bias, out))
            self.assertNotIn("cute.gemm(", bound.to_code(config))

    def test_sums_over_heads_store_rows_that_tma_cannot(self) -> None:
        # TMA stores rows that start at a multiple of 16 bytes, and threads any others.
        x, w, out = (
            torch.empty(shape, dtype=torch.bfloat16)
            for shape in ((512, 16, 128), (300, 16, 128), (512, 300))
        )
        with gb300_target():
            bound = cpu_bind(_sum_over_heads, (x, w.permute(1, 2, 0), out))
            for config in (
                bound.config_spec.default_config(),
                helion.Config(block_sizes=[64, 32, 64]),
            ):
                code = bound.to_code(config)
                self.assertIn("cute.gemm(", code)
                self.assertIn("'lhs_hier_k_view':", code)

    def test_hier_k_wgrad_mid_batch_output_and_narrow_n_seed(self) -> None:
        o = torch.empty((2, 32, 2048, 128), dtype=torch.bfloat16)
        dy = torch.empty((2, 2048, 4096), dtype=torch.bfloat16)
        with (
            cpu_target(),
            mock.patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            bk = cpu_bind(_head_merge_wgrad, (o, dy))
            st = bk.config_spec.tcgen05
            self.assertTrue(st.search_enabled)
            self.assertTrue(st.matmul_operands_tma_provable)
            self.assertEqual(st.matmul_compile_time_static_extents, (4096, 128, 4096))
            seeds = [
                c for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            self.assertTrue(
                any(
                    s.config.get("block_sizes") == [256, 128, 64]
                    and s.config.get("tcgen05_cluster_m") == 2
                    for s in seeds
                )
            )
            code = bk.to_triton_code(seeds[0])
            self.assertIn("'d_batch_dim': 1", code)
            self.assertIn("'lhs_hier_k_view':", code)
            self.assertIn("'rhs_hier_k_view':", code)

        # Runtime StaticTensorMap guards both hier_min_sizes and mid-batch extent_dims.
        hier_map = Tcgen05StaticTensorMap(
            "A/B", 0, 3, 4, hier_min_sizes=((2, 256), (3, 64), (1, 8), (0, 2))
        )
        hier_map.refuse_unless_described(
            16,
            [(2, False, 262144), (8, False, 32768), (256, False, 128), (64, True, 2)],
            baked=True,
        )
        with self.assertRaises(helion.exc.BackendUnsupported):
            hier_map.refuse_unless_described(
                16,
                [
                    (2, False, 262144),
                    (4, False, 32768),
                    (256, False, 128),
                    (64, True, 2),
                ],
                baked=True,
            )
        d_map = Tcgen05StaticTensorMap(
            "output", 2, 2, 3, extents=(256, 64), extent_dims=(0, 2)
        )
        d_map.refuse_unless_described(
            16,
            [(256, False, 1024), (8, False, 128), (64, True, 2)],
            baked=True,
        )
        with self.assertRaises(helion.exc.BackendUnsupported):
            d_map.refuse_unless_described(
                16,
                [(128, False, 1024), (8, False, 128), (64, True, 2)],
                baked=True,
            )

    def test_a_search_has_steps_of_k_that_end_past_a_head(self) -> None:
        o = torch.empty((8, 16, 1024, 96), dtype=torch.bfloat16)
        w = torch.empty((1536, 1536), dtype=torch.bfloat16)
        with (
            cpu_target(),
            mock.patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            bk = cpu_bind(_head_merge_mm_nk, (o, w))
            seeds = [
                c for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            self.assertTrue(
                any(
                    s.config.get("block_sizes") == [256, 256, 32]
                    and s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("tcgen05_ab_stages", 0) >= 6
                    for s in seeds
                )
            )
            # The default divides a head. TMA fills the end of a wider step with zeros,
            # and the search has the same tiles on those, too.
            default = bk.config_spec.default_config()
            self.assertEqual(default.config["block_sizes"][-1], 32)
            self.assertEqual(bk.config_spec.block_sizes[-1].max_size, 128)
            steps = {
                s.config["block_sizes"][-1]
                for s in seeds
                if s.config.get("block_sizes", [])[:2] == [256, 256]
            }
            self.assertEqual(steps, {32, 64, 128})
            # Ranked a second time, the seeds come from the steps of the default again.
            ranked = list(bk.config_spec.compiler_seed_configs)
            bk._rank_compiler_seeds_again((o, w))
            self.assertEqual(bk.config_spec.compiler_seed_configs, ranked)
            padded = helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
            )
            self.assertIn("tcgen05_warp_idx", bk.to_triton_code(padded))
            # No seed gives way to one with a wider step.
            o16 = torch.empty((1, 8, 32, 32), dtype=torch.float16)
            w16 = torch.empty((256, 256), dtype=torch.float16)
            seeds = cpu_bind(_head_merge_mm_nk, (o16, w16)).config_spec
            with mock.patch(
                "helion._compiler.cute.tcgen05_config.surface.widen_steps_of_heads",
                return_value=False,
            ):
                narrow = cpu_bind(_head_merge_mm_nk, (o16, w16)).config_spec
            self.assertEqual(
                {32},
                {c.config["block_sizes"][-1] for c in narrow.compiler_seed_configs},
            )
            for seed in narrow.compiler_seed_configs:
                self.assertIn(seed, seeds.compiler_seed_configs)
            # A config has no block for the rows that this kernel fixes.
            fixed = cpu_bind(_head_merge_mm_of_128_rows, (o, w)).config_spec
            sizes = [c.config["block_sizes"] for c in fixed.compiler_seed_configs]
            self.assertEqual({len(blocks) for blocks in sizes}, {2})
            self.assertEqual({blocks[1] for blocks in sizes}, {32, 64, 128})

        # FP8 e4m3 has mma_k=32; K_in=48 has steps of 16 at most, < mma_k, and
        # cleanly declines tcgen05 search rather than producing max < min.
        o_fp8 = torch.empty((2, 8, 256, 48), dtype=torch.float8_e4m3fn)
        w_fp8 = torch.empty((256, 384), dtype=torch.float8_e4m3fn)
        with cpu_target():
            bk_fp8 = cpu_bind(_head_merge_mm_fp8, (o_fp8, w_fp8))
            self.assertFalse(bk_fp8.config_spec.tcgen05.search_enabled)
            for bs in bk_fp8.config_spec.block_sizes:
                self.assertLessEqual(bs.min_size, bs.max_size)

    def test_hier_k_wgrad_mid_batch_mixed_simt_store_uses_row_extent_and_batch_stride(
        self,
    ) -> None:
        # H=128 >= bm=128 with distinct D=64 != H and ragged N=1000: static_m_size
        # must read dim 0 (1000), static_n_size dim 2 (64), and the mixed SIMT
        # static output view must offset by static_strides[1] (64), not
        # static_strides[0] (128 * 64 = 8192).
        o = torch.empty((2, 128, 256, 64), dtype=torch.bfloat16)
        dy = torch.empty((2, 256, 1000), dtype=torch.bfloat16)
        with cpu_target():
            bk = cpu_bind(_head_merge_wgrad, (o, dy))
            cfg = helion.Config(
                block_sizes=[128, 64, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
                tcgen05_c_store_mode="direct",
            )
            code = bk.to_triton_code(cfg)
            self.assertIn("cute.make_layout((1000, 64), stride=(8192, 1))", code)
            self.assertIn("Int32(64), cute.make_layout((1000, 64)", code)

    def test_hier_k_wgrad_mid_batch_with_batched_aux_declines_cleanly(self) -> None:
        # A mid-batch rank-3 output whose epilogue reads a batched auxiliary
        # operand declines hier-K at analysis time so the fallback compiles cleanly.
        o = torch.empty((2, 4, 128, 64), dtype=torch.bfloat16)
        dy = torch.empty((2, 128, 256), dtype=torch.bfloat16)
        prev = torch.empty((256, 4, 64), dtype=torch.bfloat16)
        with cpu_target():
            bk = cpu_bind(_head_merge_wgrad_with_batched_aux, (o, dy, prev))
            self.assertFalse(bk.config_spec.tcgen05.search_enabled)
            code = bk.to_triton_code(bk.config_spec.default_config())
            self.assertNotIn("'lhs_hier_k_view':", code)

    def test_batched_narrow_n_96_does_not_emit_non_pow2_seed(self) -> None:
        a = torch.empty((64, 1024, 512), dtype=torch.bfloat16)
        b = torch.empty((64, 512, 96), dtype=torch.bfloat16)
        with (
            cpu_target(),
            mock.patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            bk = cpu_bind(_batched_bmm, (a, b))
            for seed in bk.config_spec.compiler_seed_configs:
                bs = seed.config.get("block_sizes")
                if isinstance(bs, list):
                    for v in bs:
                        self.assertEqual(v & (v - 1), 0, f"non-pow2 block size in {bs}")

    def test_hier_k_ragged_m_batched_pair_seed(self) -> None:
        o = torch.empty((64, 12, 197, 64), dtype=torch.bfloat16)
        w = torch.empty((768, 768), dtype=torch.bfloat16)
        with cpu_target():
            bk = cpu_bind(_head_merge_mm_nk, (o, w))
            st = bk.config_spec.tcgen05
            self.assertTrue(st.output_edge_persistent_admitted)
            seeds = [
                c for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            self.assertTrue(
                any(
                    s.config.get("block_sizes") == [256, 256, 64]
                    and s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("pid_type") == "persistent_interleaved"
                    for s in seeds
                )
            )

    def test_hier_k_outer_loop_carry_op_and_sibling_loop_declined(self) -> None:
        o = torch.empty((2, 8, 256, 64), dtype=torch.bfloat16)
        w = torch.empty((256, 512), dtype=torch.bfloat16)
        counter = torch.zeros((1,), dtype=torch.int32)
        with cpu_target():
            for bk in (
                cpu_bind(_head_merge_outer_carry_op, (o, w)),
                cpu_bind(_head_merge_outer_sibling_loop, (o, w, counter)),
            ):
                with bk._env, bk.host_function:
                    ir = bk.host_function.device_ir
                    cands = [
                        analyze_cute_mma_node(n, device_ir=ir)
                        for g in ir.graphs
                        for n in g.graph.nodes
                        if n.op == "call_function"
                    ]
                    self.assertFalse(
                        any(c is not None and c.operands.has_hier_k for c in cands)
                    )

    def test_unit_m_shared_weight_batch_collapse_hier_k_and_plain(self) -> None:
        # Both hierarchical-K decode (B=64/32, S=1) and ordinary batched
        # shared-weight decode collapse their 3-D [B, 1, N] grid into a 2-D
        # [B, N] grid, unlocking 2-D tcgen05 (and swap_ab for B=32 < 64).
        with cpu_target():
            for b_sz, expect_swap in ((64, False), (32, True)):
                o = torch.empty((b_sz, 32, 1, 128), dtype=torch.bfloat16)
                w = torch.empty((4096, 4096), dtype=torch.bfloat16)
                bk = cpu_bind(_head_merge_mm_nk, (o, w))
                self.assertEqual(len(bk.host_function.device_ir.grid_block_ids[0]), 2)
                self.assertTrue(bk.config_spec.tcgen05.search_enabled)
                self.assertEqual(
                    bk.config_spec.tcgen05.dense_swap_ab_eligible, expect_swap
                )
                seeds = [
                    c
                    for _, c in ConfigGeneration(
                        bk.config_spec
                    ).seed_flat_config_pairs()
                ]
                self.assertGreaterEqual(len(seeds), 1)
                cfg = (
                    next(s for s in seeds if s.config.get("tcgen05_swap_ab") is True)
                    if expect_swap
                    else seeds[0]
                )
                code = bk.to_triton_code(cfg)
                self.assertIn("'lhs_hier_k_view':", code)
                self.assertIn("'rhs_hier_k_view':", code)
                if expect_swap:
                    self.assertIn("mode=[2, 0]", code)

                x = torch.empty((b_sz, 1, 4096), dtype=torch.bfloat16)
                bk_plain = cpu_bind(_batched_shared_w_decode, (x, w))
                self.assertEqual(
                    len(bk_plain.host_function.device_ir.grid_block_ids[0]), 2
                )
                self.assertEqual(
                    bk_plain.config_spec.tcgen05.dense_swap_ab_eligible, expect_swap
                )
                seeds_plain = [
                    c
                    for _, c in ConfigGeneration(
                        bk_plain.config_spec
                    ).seed_flat_config_pairs()
                ]
                self.assertGreaterEqual(len(seeds_plain), 1)
                cfg_p = (
                    next(
                        s
                        for s in seeds_plain
                        if s.config.get("tcgen05_swap_ab") is True
                    )
                    if expect_swap
                    else seeds_plain[0]
                )
                code_plain = bk_plain.to_triton_code(cfg_p)
                if expect_swap:
                    self.assertIn("'rhs_flat_view':", code_plain)
                    self.assertIn("mode=[2, 0]", code_plain)
                else:
                    self.assertIn("'lhs_flat_view':", code_plain)

    def test_unit_m_batch_collapse_col_major_and_oversized_out(self) -> None:
        x = torch.empty((64, 1, 512), dtype=torch.bfloat16)
        w = torch.empty((512, 512), dtype=torch.bfloat16)
        with cpu_target():
            # Column-major singleton-0 destination declines TMA store (never
            # builds a rank-3 MNL TensorMap over the raw rank-3 argument) and
            # compiles cleanly through the generic store lowering.
            bk_col = cpu_bind(_batched_shared_w_col_major_out, (x, w))
            self.assertEqual(len(bk_col.host_function.device_ir.grid_block_ids[0]), 2)
            cfg_col = helion.Config(
                block_sizes=[64, 64, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
            )
            code_col = bk_col.to_triton_code(cfg_col)
            self.assertNotIn("tcgen05_d_tma", code_col)
            self.assertNotIn("rank3_mnl_tensor", code_col)

            # Oversized singleton-0 destination [64, 1, 584] written over N=520
            # (non-multiple of bn=64) clips mixed SIMT predicates to (64, 520).
            w_520 = torch.empty((520, 512), dtype=torch.bfloat16)
            out_big = torch.empty((64, 1, 584), dtype=torch.bfloat16)
            bk_over = cpu_bind(_batched_shared_w_oversized_out, (x, w_520, out_big))
            self.assertEqual(len(bk_over.host_function.device_ir.grid_block_ids[0]), 2)
            cfg_over = helion.Config(
                block_sizes=[64, 64, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
            )
            code_over = bk_over.to_triton_code(cfg_over)
            self.assertIn("make_identity_tensor((64, 520))", code_over)
            self.assertIn("<= 520", code_over)

            # Oversized singleton-0 destination [64, 1, 576] written over N=512
            # (full-tile TMA store) clips d_flat_view and d_extents to (64, 512).
            out_576 = torch.empty((64, 1, 576), dtype=torch.bfloat16)
            bk_tma_over = cpu_bind(_batched_shared_w_oversized_out, (x, w, out_576))
            code_tma_over = bk_tma_over.to_triton_code(cfg_over)
            self.assertIn("'d_extents': [64, 512]", code_tma_over)
            self.assertIn("'shape': [64, 512]", code_tma_over)

            # Trailing singleton-0 destination out[tm, tn, 0] with shape
            # (64, 512, 1), stride (512, 1, 8): squeezed (64, 512) is row-major
            # and both TMA eligibility and the final store check agree.
            x2d = torch.empty((64, 512), dtype=torch.bfloat16)
            out_trail = torch.empty_strided(
                (64, 512, 1), (512, 1, 8), dtype=torch.bfloat16
            )
            bk_trail = cpu_bind(_plain_gemm_trailing_singleton_out, (x2d, w, out_trail))
            code_trail = bk_trail.to_triton_code(cfg_over)
            self.assertIn("'d_flat_view':", code_trail)
            self.assertIn("'stride_dims': [0, 1]", code_trail)

            # Reading tile_n.block_size must never expose an unpinned flatten
            # loop after collapse (flatten_loops stays absent or pinned=True).
            bk_pin = cpu_bind(_batched_shared_w_pinned_flatten, (x, w))
            self.assertEqual(len(bk_pin.host_function.device_ir.grid_block_ids[0]), 2)
            self.assertTrue(all(f.pinned for f in bk_pin.config_spec.flatten_loops))
            with self.assertRaises(helion.exc.InvalidConfig):
                bk_pin.config_spec.normalize({"flatten_loops": [True]})

    def test_unit_m_batch_collapse_rejects_unsound_cases(self) -> None:
        # Non-shared RHS, cross-row reductions over tile_s, batched auxiliary
        # loads, and intervening dim-producing subscripts (including
        # block_size=1 tiles) must keep their original 3-D grid.
        x = torch.empty((64, 1, 512), dtype=torch.bfloat16)
        x_bks = torch.empty((64, 512, 1), dtype=torch.bfloat16)
        w_shared = torch.empty((512, 512), dtype=torch.bfloat16)
        w_batched = torch.empty((64, 512, 512), dtype=torch.bfloat16)
        prev = torch.empty((64, 1, 512), dtype=torch.bfloat16)
        with cpu_target():
            for fn, args in (
                (_batched_bmm, (x, w_batched)),
                (_batched_shared_w_cross_row_reduce, (x, w_shared)),
                (_batched_shared_w_with_batched_aux, (x, w_shared, prev)),
                (_batched_shared_w_reordered_dims, (x_bks, w_shared)),
                (_batched_shared_w_reordered_tile1, (x_bks, w_shared)),
            ):
                bk = cpu_bind(fn, args)
                self.assertEqual(len(bk.host_function.device_ir.grid_block_ids[0]), 3)
                bk.to_triton_code(bk.config_spec.default_config())

            # Scalar use of tile_s.block_size as hl.full fill value must NOT
            # collapse (promoting unit M to B would change 1 to block_m).
            @helion.kernel(static_shapes=True)
            def _batched_shared_w_scalar_m_fill(
                xt: torch.Tensor, wt: torch.Tensor
            ) -> torch.Tensor:
                b, s, k = xt.size()
                n = wt.size(0)
                out = torch.empty([b, s, n], dtype=xt.dtype, device=xt.device)
                for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
                    acc = hl.full([ts, tn], ts.block_size, dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, xt[tb.begin, ts, tk], wt[tn, tk].T)
                    out[tb.begin, ts, tn] = acc.to(out.dtype)
                return out

            bk_fill = cpu_bind(_batched_shared_w_scalar_m_fill, (x, w_shared))
            self.assertEqual(len(bk_fill.host_function.device_ir.grid_block_ids[0]), 3)
            bk_fill.to_triton_code(bk_fill.config_spec.default_config())

            # Scalar use of tile_s.block_size as hl.store value must NOT
            # collapse either (would change stored 1 to configured block_m).
            @helion.kernel(static_shapes=True)
            def _batched_shared_w_scalar_m_store(
                xt: torch.Tensor, wt: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                b, s, k = xt.size()
                n = wt.size(0)
                out = torch.empty([b, s, n], dtype=xt.dtype, device=xt.device)
                aux = torch.empty([b, s, n], dtype=torch.int32, device=xt.device)
                for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
                    acc = hl.zeros([ts, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, xt[tb.begin, ts, tk], wt[tn, tk].T)
                    out[tb.begin, ts, tn] = acc.to(out.dtype)
                    hl.store(aux, [tb.begin, ts, tn], ts.block_size)
                return out, aux

            bk_store = cpu_bind(_batched_shared_w_scalar_m_store, (x, w_shared))
            self.assertEqual(len(bk_store.host_function.device_ir.grid_block_ids[0]), 3)
            bk_store.to_triton_code(bk_store.config_spec.default_config())

    def test_hier_k_declined_schedules_preserve_outer_loop_and_collapse_fallbacks(
        self,
    ) -> None:
        # 1. Ragged batched hierarchical-K configs that plan_tcgen05_pipeline
        #    declines (persistent 1-CTA, bn=16, cute_flat_edge_tma=False) must
        #    NEVER bypass the outer head loop and leave it dropped.
        o = torch.empty((64, 12, 197, 64), dtype=torch.bfloat16)
        w = torch.empty((768, 768), dtype=torch.bfloat16)
        with cpu_target():
            bk = cpu_bind(_head_merge_mm_nk, (o, w))
            for cfg in (
                helion.Config(
                    block_sizes=[128, 128, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=1,
                    tcgen05_ab_stages=2,
                ),
                helion.Config(
                    block_sizes=[128, 16, 64],
                    pid_type="flat",
                    tcgen05_cluster_m=1,
                ),
            ):
                code = bk.to_triton_code(cfg)
                self.assertNotIn("'lhs_hier_k_view':", code)
                self.assertIn("cutlass.Int32(12)", code)

            @helion.kernel(static_shapes=True, cute_flat_edge_tma=False)
            def _hm_no_edge_tma(o_in: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
                b, h, s, d = o_in.size()
                n = wt.size(0)
                w3 = wt.view(n, h, d)
                out = torch.empty([b, s, n], dtype=o_in.dtype, device=o_in.device)
                for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
                    acc = hl.zeros([ts, tn], dtype=torch.float32)
                    for hh in hl.grid(h):
                        for td in hl.tile(d):
                            acc = torch.addmm(
                                acc, o_in[tb.begin, hh, ts, td], w3[tn, hh, td].T
                            )
                    out[tb.begin, ts, tn] = acc.to(out.dtype)
                return out

            bk_no_edge = cpu_bind(_hm_no_edge_tma, (o, w))
            code_no_edge = bk_no_edge.to_triton_code(
                helion.Config(
                    block_sizes=[128, 128, 64],
                    pid_type="flat",
                    tcgen05_cluster_m=1,
                )
            )
            self.assertNotIn("'lhs_hier_k_view':", code_no_edge)
            self.assertIn("cutlass.Int32(12)", code_no_edge)

            # 2. Collapsed [B, 1, N] updates task_families[0] to 2 axes and
            #    compiles cleanly when cute_flat_edge_tma=False or non-tcgen05.
            @helion.kernel(static_shapes=True, cute_flat_edge_tma=False)
            def _collapse_no_edge_tma(
                xt: torch.Tensor, wt: torch.Tensor
            ) -> torch.Tensor:
                b, s, k = xt.size()
                n = wt.size(0)
                out = torch.empty([b, s, n], dtype=xt.dtype, device=xt.device)
                for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
                    acc = hl.zeros([ts, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, xt[tb.begin, ts, tk], wt[tn, tk].T)
                    out[tb.begin, ts, tn] = acc.to(out.dtype)
                return out

            x48 = torch.empty((48, 1, 512), dtype=torch.bfloat16)
            w512 = torch.empty((512, 512), dtype=torch.bfloat16)
            bk_c = cpu_bind(_collapse_no_edge_tma, (x48, w512))
            self.assertEqual(len(bk_c.host_function.device_ir.grid_block_ids[0]), 2)
            self.assertEqual(len(bk_c.host_function.device_ir.task_families[0].axes), 2)
            code_c = bk_c.to_triton_code(
                helion.Config(
                    block_sizes=[64, 64, 64],
                    pid_type="flat",
                    tcgen05_cluster_m=1,
                )
            )
            self.assertNotIn("cute.nvgpu.tcgen05", code_c)
            # The persistent program of one CTA takes the only tile of the
            # collapsed (48, 1, 512), which ends past row 48.
            bk_m_edge = cpu_bind(_batched_shared_w_decode, (x48, w512))
            code_m_edge = bk_m_edge.to_triton_code(
                helion.Config(
                    block_sizes=[64, 64, 64],
                    pid_type="persistent_blocked",
                    tcgen05_cluster_m=1,
                )
            )
            self.assertIn("cute.gemm(", code_m_edge)
            with mock.patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "warp"}):
                bk_warp = cpu_bind(_batched_shared_w_decode, (x48, w512))
                code_w = bk_warp.to_triton_code(bk_warp.config_spec.default_config())
                self.assertNotIn("cute.nvgpu.tcgen05", code_w)

    def test_hier_k_pipeline_smem_facts_and_padded_bk_d80(self) -> None:
        o = torch.empty((16, 32, 128, 80), dtype=torch.bfloat16)
        w = torch.empty((2560, 2560), dtype=torch.bfloat16)
        dy = torch.empty((2048, 2560), dtype=torch.bfloat16)

        with (
            cpu_target(),
            mock.patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            # Forward D=80 (exact_bk=16 < 32, 16-byte TMA aligned): unlocks
            # pipeline_smem_facts and padded bk=64 / bk=128 2-CTA pair128 seeds.
            bk_fwd = cpu_bind(_head_merge_mm_nk, (o, w))
            self.assertIsNotNone(bk_fwd.config_spec.tcgen05.pipeline_smem_facts)
            fwd_seeds = bk_fwd.config_spec.compiler_seed_configs
            seed_bk64 = next(
                (
                    s
                    for s in fwd_seeds
                    if s.config.get("block_sizes") == [128, 256, 64]
                    and s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("tcgen05_ab_stages", 0) >= 8
                ),
                None,
            )
            seed_bk128 = next(
                (
                    s
                    for s in fwd_seeds
                    if s.config.get("block_sizes") == [128, 256, 128]
                    and s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("tcgen05_ab_stages", 0) >= 4
                ),
                None,
            )
            self.assertIsNotNone(seed_bk64)
            self.assertIsNotNone(seed_bk128)
            assert seed_bk64 is not None and seed_bk128 is not None
            code64 = bk_fwd.to_triton_code(seed_bk64)
            code128 = bk_fwd.to_triton_code(seed_bk128)
            self.assertIn("cutlass.Int32(4096)", code64)
            self.assertIn("% cutlass.Int32(2)", code64)
            self.assertIn("cutlass.Int32(4096)", code128)
            self.assertIn("tma_gA[None, 0,", code128)

            # Backward wgrad (rank-4 o with hier_k): pipeline_smem_facts checks
            # logical_fake.ndim and unlocks persistent 2-CTA pair128 seeds.
            bk_wg = cpu_bind(_head_merge_wgrad, (o, dy))
            self.assertIsNotNone(bk_wg.config_spec.tcgen05.pipeline_smem_facts)
            wg_seeds = bk_wg.config_spec.compiler_seed_configs
            self.assertTrue(
                any(
                    s.config.get("block_sizes") == [128, 128, 64]
                    and s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("tcgen05_ab_stages", 0) >= 10
                    for s in wg_seeds
                )
            )

    def test_hier_k_padded_refuses_m_paired_and_n_paired_tiles(self) -> None:
        @helion.kernel(static_shapes=True)
        def _unbatched_hier_k(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, h, d = x.size()
            n = w.size(0)
            h = hl.specialize(h)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for hh in hl.grid(h):
                    for td in hl.tile(d):
                        acc = torch.addmm(acc, x[tm, hh, td], w[tn, hh, td].T)
                out[tm, tn] = acc.to(out.dtype)
            return out

        x = torch.empty((1024, 32, 80), dtype=torch.bfloat16)
        w = torch.empty((1024, 32, 80), dtype=torch.bfloat16)
        with (
            cpu_target(),
            mock.patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            bk = cpu_bind(_unbatched_hier_k, (x, w))
            for block_sizes, msg in (
                ([512, 256, 64], "M-paired.*no padded hierarchical-K operand"),
                ([256, 512, 64], "N-paired.*no padded hierarchical-K operand"),
            ):
                cfg = helion.Config(
                    block_sizes=block_sizes,
                    pid_type="persistent_blocked",
                    tcgen05_cluster_m=2,
                    tcgen05_acc_stages=2,
                    tcgen05_ab_stages=2,
                )
                with self.assertRaisesRegex(helion.exc.BackendUnsupported, msg):
                    bk.to_triton_code(cfg)

    def test_batched_flat_deep_seed_for_ragged_tall_narrow_n(self) -> None:
        @helion.kernel(static_shapes=True)
        def _gqa_pv_fold(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            bh, sq, skv = p.size()
            b, _, hkv, d = v.size()
            m = (bh // (b * hkv)) * sq
            p4 = p.view(b, hkv, m, skv)
            out = torch.empty([b, hkv, m, d], dtype=p.dtype, device=p.device)
            for tb, tg, tm, tn in hl.tile(
                [b, hkv, m, d], block_size=[1, 1, None, None]
            ):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(skv):
                    acc = torch.addmm(
                        acc,
                        p4[tb.begin, tg.begin, tm, tk],
                        v[tb.begin, tk, tg.begin, tn],
                    )
                out[tb.begin, tg.begin, tm, tn] = acc.to(out.dtype)
            return out.view(bh, sq, d)

        p = torch.empty((64, 1000, 1000), dtype=torch.bfloat16)
        v = torch.empty((1, 1000, 8, 64), dtype=torch.bfloat16)
        with (
            cpu_target(),
            mock.patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            bk = cpu_bind(_gqa_pv_fold, (p, v))
            self.assertTrue(
                any(
                    s.config.get("block_sizes") == [128, 64, 64]
                    and s.config.get("pid_type") == "flat"
                    and s.config.get("tcgen05_ab_stages") == 8
                    for s in bk.config_spec.compiler_seed_configs
                )
            )

    def test_singleton_zero_symbolic_destination_and_bool_recast_codegen(self) -> None:
        """Symbolic singleton-0 wider destinations decline D TMA and clamp SIMT
        bounds on the addressed matrix axes, and non-transposed bool singleton-0
        destinations keep ``cute.select`` on the Uint8 recast."""

        @helion.kernel(
            static_shapes=False,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def _singleton_dyn_wide(
            a: torch.Tensor, b_nk: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            m, k = a.size()
            n = b_nk.size(0)
            m = hl.specialize(m)
            n = hl.specialize(n)
            k = hl.specialize(k)
            a2 = a.reshape(m, k)
            b2 = b_nk.reshape(n, k)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, a2[tm, tk], b2[tn, tk].T)
                out[tm, 0, tn] = acc.to(out.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _singleton_bool_direct(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.size()
            _, n = b.size()
            out = torch.empty([m, 1, n], dtype=torch.bool, device=a.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
                out[tm, 0, tn] = acc.to(out.dtype)
            return out

        with cpu_target():
            a_dyn = torch.empty((256, 64), dtype=torch.bfloat16)
            b_dyn = torch.empty((300, 64), dtype=torch.bfloat16)
            out_wide = torch.empty((256, 1, 512), dtype=torch.bfloat16)
            bk_dyn = cpu_bind(_singleton_dyn_wide, (a_dyn, b_dyn, out_wide))
            cfg_dyn = helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
            )
            code_dyn = bk_dyn.to_triton_code(cfg_dyn)
            self.assertIn("cute.nvgpu.tcgen05", code_dyn)
            self.assertNotIn("tcgen05_d_tma", code_dyn)
            self.assertIn("cutlass.select_(", code_dyn)

            a_bool = torch.empty((128, 64), dtype=torch.bfloat16)
            b_bool = torch.empty((64, 128), dtype=torch.bfloat16)
            bk_bool = cpu_bind(_singleton_bool_direct, (a_bool, b_bool))
            cfg_bool = helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_c_store_mode="direct",
            )
            code_bool = bk_bool.to_triton_code(cfg_bool)
            self.assertIn("cute.nvgpu.tcgen05", code_bool)
            self.assertIn("cute.recast_ptr", code_bool)
            self.assertIn("cute.select(out.layout, mode=[0, 2])", code_bool)
