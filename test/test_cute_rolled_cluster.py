"""Tests for the ``cute_cluster_n`` split of rolled (LoopedReductionStrategy)
row reductions.

For a rolled row reduction (rmsnorm/layernorm family: one grid tile over
rows, the full reduction dim rolled in a loop), ``cute_cluster_n > 1``
splits each row's roll range across the CTAs of a thread-block cluster;
one DSM exchange combines the partials (every CTA receives the full
result) and the consume sweep stores only the CTA's slice.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
import helion.language as hl

cutlass = pytest.importorskip("cutlass")
cute = pytest.importorskip("cutlass.cute")


@helion.kernel(backend="cute")
def rms_norm_rolled_kernel(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirrors ``examples/rms_norm.py::rms_norm_fwd``."""
    m, n = x.size()
    out = torch.empty_like(x)
    inv_rms = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :].to(torch.float32)
        mean_x_squared = torch.mean(x_tile * x_tile, dim=-1)
        inv_rms_tile = torch.rsqrt(mean_x_squared + 1e-6)
        out[tile_m, :] = (
            x_tile * inv_rms_tile[:, None] * weight[:].to(torch.float32)
        ).to(out.dtype)
        inv_rms[tile_m] = inv_rms_tile
    return out, inv_rms


@helion.kernel(backend="cute")
def row_amax_rolled_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.amax(x[tile_m, :].to(torch.float32), dim=-1)
    return out


@helion.kernel(backend="cute")
def int_rowsum_rolled_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.sum(x[tile_m, :].to(torch.int64), dim=-1)
    return out


# The same row sum with a 64-bit index type, which inputs past Int32 select.
int_rowsum_rolled_index64_kernel = helion.kernel(
    int_rowsum_rolled_kernel.fn, backend="cute", index_dtype=torch.int64
)


@helion.kernel(backend="cute")
def int_row_extremes_rolled_kernel(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.size()
    high = torch.empty([m], dtype=torch.int64, device=x.device)
    low = torch.empty([m], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(m):
        high[tile_m] = torch.amax(x[tile_m, :], dim=-1)
        low[tile_m] = torch.amin(x[tile_m, :], dim=-1)
    return high, low


@helion.kernel(backend="cute")
def flag_product_and_largest_rolled_kernel(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.size()
    flag = torch.empty([m], dtype=torch.bool, device=x.device)
    product = torch.empty([m], dtype=torch.float32, device=x.device)
    largest = torch.empty([m], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        flag[tile_m] = torch.any(x[tile_m, :] > 2, dim=-1)
        product[tile_m] = torch.prod(x[tile_m, :], dim=-1)
        largest[tile_m] = torch.amax(y[tile_m, :], dim=-1)
    return flag, product, largest


@helion.kernel(backend="cute")
def double_rowsum_rolled_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float64, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.sum(x[tile_m, :].to(torch.float64), dim=-1)
    return out


@helion.kernel(backend="cute")
def rowsum_atomic_total_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    total = torch.zeros([1], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        s = torch.sum(x[tile_m, :].to(torch.float32), dim=-1)
        hl.atomic_add(total, [0], s.sum())
    return total


def _rms_ref(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1) + 1e-6)
    return (xf * inv_rms[:, None] * weight.float()).to(x.dtype), inv_rms


@onlyBackends(["cute"])
class TestCuteRolledCluster(TestCase):
    def test_rolled_cluster_fires_bf16_cl4(self) -> None:
        """bf16 rmsnorm with ``cute_cluster_n=4``: the roll range is sliced
        by the cluster rank, the finalize is one DSM cluster exchange, and
        the launch carries the cluster shape."""
        x = torch.randn(32, 8192, device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn(8192, device=DEVICE, dtype=torch.bfloat16)
        code, (out, inv_rms) = code_and_output(
            rms_norm_rolled_kernel,
            (x, weight),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[2048],
            cute_vector_widths=[8, 1],
            cute_cluster_n=4,
        )
        ref_out, ref_inv_rms = _rms_ref(x, weight)
        torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inv_rms, ref_inv_rms, rtol=1e-3, atol=1e-3)
        self.assertIn("_cute_grouped_reduce_cluster(", code)
        self.assertNotIn("_cute_grouped_reduce_shared_two_stage(", code)
        # Rank-sliced roll range (slice = 8192 / 4) on both sweeps.
        self.assertEqual(code.count("cute.arch.block_idx()[1]) * 2048"), 4)
        self.assertIn("_helion_cute_cluster_shape = (1, 4, 1)", code)

    def test_rolled_cluster_fuses_consume_sweep(self) -> None:
        """The cross-sweep register cache fires under the cluster split: the
        rank-offset roll bounds (``range(W(rank*S), W(rank*S + S), R)``)
        still yield a static trip count (S / R), so the consume sweep reads
        the register fragment instead of re-reading its slice from L2/gmem.
        Measured +9% on cross-entropy 8192x262144 fp16 at cluster_n=16 on
        B200 (850 W)."""
        x = torch.randn(32, 8192, device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn(8192, device=DEVICE, dtype=torch.bfloat16)
        code, (out, inv_rms) = code_and_output(
            rms_norm_rolled_kernel,
            (x, weight),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[2048],
            cute_vector_widths=[8, 1],
            cute_cluster_n=4,
            cute_reduction_reloads=["register"],
        )
        ref_out, ref_inv_rms = _rms_ref(x, weight)
        torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inv_rms, ref_inv_rms, rtol=1e-3, atol=1e-3)
        self.assertIn("_fuse_cache_0", code)
        self.assertIn("_cute_grouped_reduce_cluster(", code)

    def test_rolled_cluster_correct_fp32_cl2_multitrip(self) -> None:
        """fp32 (vec mode) with two roll trips per slice."""
        x = torch.randn(16, 8192, device=DEVICE, dtype=torch.float32)
        weight = torch.randn(8192, device=DEVICE, dtype=torch.float32)
        code, (out, inv_rms) = code_and_output(
            rms_norm_rolled_kernel,
            (x, weight),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[2048],
            cute_vector_widths=[4, 1],
            cute_cluster_n=2,
        )
        ref_out, ref_inv_rms = _rms_ref(x, weight)
        torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(inv_rms, ref_inv_rms, rtol=1e-4, atol=1e-4)
        self.assertIn("_cute_grouped_reduce_cluster(", code)
        self.assertIn("_helion_cute_cluster_shape = (1, 2, 1)", code)

    def test_rolled_cluster_max_reduction(self) -> None:
        x = torch.randn(32, 8192, device=DEVICE, dtype=torch.bfloat16)
        code, out = code_and_output(
            row_amax_rolled_kernel,
            (x,),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[2048],
            cute_vector_widths=[8, 1],
            cute_cluster_n=2,
        )
        torch.testing.assert_close(out, x.float().amax(dim=-1))
        self.assertIn("_cute_grouped_reduce_cluster(", code)

    def test_rolled_cluster_masks_indivisible_static_extents(self) -> None:
        """Padded CTA slices retain the original extent mask, including a
        partial vector packet and a completely empty final CTA."""
        for columns in (6144, 6147):
            with self.subTest(columns=columns):
                x = torch.randn(32, columns, device=DEVICE, dtype=torch.bfloat16)
                weight = torch.randn(columns, device=DEVICE, dtype=torch.bfloat16)
                code, (out, inv_rms) = code_and_output(
                    rms_norm_rolled_kernel,
                    (x, weight),
                    block_sizes=[1],
                    num_threads=[1, 128],
                    reduction_loops=[2048],
                    cute_vector_widths=[8, 1],
                    cute_cluster_n=4,
                )
                ref_out, ref_inv_rms = _rms_ref(x, weight)
                torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(inv_rms, ref_inv_rms, rtol=1e-3, atol=1e-3)
                self.assertIn("_cute_grouped_reduce_cluster(", code)
                self.assertIn("_helion_cute_cluster_shape = (1, 4, 1)", code)

    def test_rolled_cluster_skipped_multirow_cta(self) -> None:
        """Multiple rows per CTA (a sibling thread axis) would make the
        whole-CTA cluster reduce fold unrelated rows — the knob must stay
        inert."""
        x = torch.randn(32, 4096, device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
        code, (out, inv_rms) = code_and_output(
            rms_norm_rolled_kernel,
            (x, weight),
            block_sizes=[4],
            num_threads=[4, 64],
            reduction_loops=[1024],
            cute_vector_widths=[8, 1],
            cute_cluster_n=2,
        )
        ref_out, ref_inv_rms = _rms_ref(x, weight)
        torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inv_rms, ref_inv_rms, rtol=1e-3, atol=1e-3)
        self.assertNotIn("_cute_grouped_reduce_cluster(", code)
        self.assertNotIn("_helion_cute_cluster_shape", code)

    @skipIfRefEager("checks the generated code")
    def test_rolled_cluster_exchanges_int64_acc(self) -> None:
        """The cluster exchange carries an int64 accumulator in its own
        type, eight bytes a partial: the split sum is exact, with values
        that need more than 32 bits."""
        x = torch.randint(
            -(2**31), 2**31 - 1, (16, 4096), device=DEVICE, dtype=torch.int32
        )
        cfg = {
            "block_sizes": [1],
            "num_threads": [1, 128],
            "reduction_loops": [1024],
            "cute_vector_widths": [1, 1],
        }
        expected = x.to(torch.int64).sum(dim=-1)
        for cluster_n in (1, 2, 4):
            code, out = code_and_output(
                int_rowsum_rolled_kernel, (x,), **cfg, cute_cluster_n=cluster_n
            )
            self.assertTrue(torch.equal(out, expected), cluster_n)
            self.assertEqual(
                "_cute_grouped_reduce_cluster(" in code, cluster_n > 1, cluster_n
            )

    @skipIfRefEager("checks the generated code")
    def test_rolled_cluster_exchange_takes_int64_lane(self) -> None:
        """Under a 64-bit index type the exchange is handed a 64-bit lane,
        which it narrows for the peer rank of its remote stores and for the
        slots each lane folds (16 slots, more than every thread folds): the
        split sum is exact."""
        x = torch.randint(
            -(2**31), 2**31 - 1, (16, 4096), device=DEVICE, dtype=torch.int32
        )
        code, out = code_and_output(
            int_rowsum_rolled_index64_kernel,
            (x,),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[1024],
            cute_vector_widths=[1, 1],
            cute_cluster_n=4,
        )
        self.assertTrue(torch.equal(out, x.to(torch.int64).sum(dim=-1)))
        self.assertIn("looped_reduce_lane = cutlass.Int64(", code)
        self.assertIn("= _cute_grouped_reduce_cluster(", code)

    @skipIfRefEager("checks the generated code")
    def test_rolled_cluster_exchanges_int64_extremes(self) -> None:
        """An int64 maximum and minimum take the exchange as the sum does:
        the split extremes are exact, with values that need more than 32
        bits."""
        x = torch.randint(-(2**62), 2**62, (16, 4096), device=DEVICE, dtype=torch.int64)
        code, (high, low) = code_and_output(
            int_row_extremes_rolled_kernel,
            (x,),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[1024],
            cute_vector_widths=[1, 1],
            cute_cluster_n=4,
        )
        self.assertTrue(torch.equal(high, x.amax(dim=-1)))
        self.assertTrue(torch.equal(low, x.amin(dim=-1)))
        self.assertIn("'max', cutlass.Int64(", code)
        self.assertIn("'min', cutlass.Int64(", code)
        self.assertEqual(code.count("= _cute_grouped_reduce_cluster("), 2)

    def test_rolled_cluster_flag_product_and_int32(self) -> None:
        """Every operation of a reduction crosses the cluster, and an int32
        partial, a flag's among them, in four bytes of its own type."""
        x = torch.ones(6, 8192, device=DEVICE)
        # A number above 2 in the first and in the last place, and in two; the
        # last rows have none.
        x[0, 0] = x[1, -1] = 4.0
        x[2, 100] = x[2, 5000] = 4.0
        x[3, 1:14] = 0.5
        x[4, 8000] = -1.0
        y = torch.randint(
            -(2**31), 2**31 - 1, x.shape, device=DEVICE, dtype=torch.int32
        )
        for cluster in (2, 8):
            code, (flag, product, largest) = code_and_output(
                flag_product_and_largest_rolled_kernel,
                (x, y),
                block_sizes=[1],
                num_threads=[1, 128],
                reduction_loops=[1024],
                cute_vector_widths=[1, 1],
                cute_cluster_n=cluster,
            )
            self.assertTrue(torch.equal(flag, (x > 2).any(dim=-1)))
            self.assertTrue(torch.equal(product, x.prod(dim=-1)))
            self.assertTrue(torch.equal(largest, y.amax(dim=-1)))
            self.assertEqual(code.count("= _cute_grouped_reduce_cluster("), 3)
            self.assertIn("'any', cutlass.Int32(0)", code)

    @skipIfRefEager("checks the generated code")
    def test_rolled_cluster_rejects_fp64_acc(self) -> None:
        """The cluster exchange has a remote store for fp32, int32 and int64
        partials only; any other accumulator must hard-fail."""
        x = torch.randn(16, 4096, device=DEVICE, dtype=torch.float32)
        cfg = {
            "block_sizes": [1],
            "num_threads": [1, 128],
            "reduction_loops": [1024],
            "cute_vector_widths": [1, 1],
        }
        # Same config runs without the cluster.
        code, out = code_and_output(
            double_rowsum_rolled_kernel, (x,), **cfg, cute_cluster_n=1
        )
        torch.testing.assert_close(out, x.to(torch.float64).sum(dim=-1))
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "fp32, int32 or int64 reduction accumulator"
        ):
            code_and_output(double_rowsum_rolled_kernel, (x,), **cfg, cute_cluster_n=2)

    def test_rolled_cluster_skipped_with_atomics(self) -> None:
        """Statements outside the roll loop run once per cluster CTA, so a
        kernel using atomics (read-modify-write would replay cluster_n
        times) must keep the knob inert."""
        x = torch.randn(16, 4096, device=DEVICE, dtype=torch.bfloat16)
        code, out = code_and_output(
            rowsum_atomic_total_kernel,
            (x,),
            block_sizes=[1],
            num_threads=[1, 128],
            reduction_loops=[1024],
            cute_vector_widths=[1, 1],
            cute_cluster_n=2,
        )
        torch.testing.assert_close(out[0], x.float().sum(), rtol=1e-2, atol=1.0)
        self.assertNotIn("_cute_grouped_reduce_cluster(", code)
        self.assertNotIn("_helion_cute_cluster_shape", code)


if __name__ == "__main__":
    import unittest

    unittest.main()
