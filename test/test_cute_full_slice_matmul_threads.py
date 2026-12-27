"""Thread plans for the CuTe scalar fallback of a full-slice matmul.

``out[tile, :] = x[tile, :] @ w[:, :]`` reduces K across the threads of K's
reduction strategy.  A flattened row tile leaves the contraction its full
thread extent (as an N-D tile does) and takes a lane loop itself, so at the
default block size (32 rows) a K of 48 or more stays on threads instead of
splitting into synthetic lanes.  A K past the 1024-thread cap folds over the
whole K through the synthetic-lane fold, with the contraction at any position
of the operand (``w[:, :]`` or ``wt[:, :].T``).  A matmul that contracts the
flattened tile's own rows cannot use that tile's lane loop and is refused
rather than keeping one lane's products.

The kernels pin ``dot_precision="ieee"``: under Helion's default (``"tf32"``, the
same as Triton's ``tl.dot``) an fp32 dot now takes the tf32 tensor-core path on
the CuTe backend too, and this module tests the exact SIMT fallback's thread
plans.
"""

from __future__ import annotations

import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _full_slice_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), w.size(1)], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] @ w[:, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _full_slice_matmul_transposed(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), wt.size(0)], device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] @ wt[:, :].T
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _row_contraction(
    x: torch.Tensor, g: torch.Tensor, parts: torch.Tensor
) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        parts[tile_m.id, :, :] = x[tile_m, :].T @ g[tile_m, :]
    return parts


@onlyBackends(["cute"])
class TestCuteFullSliceMatmulThreads(TestCase):
    def test_default_config_keeps_k_on_threads(self) -> None:
        for m, k, n in ((64, 48, 32), (64, 64, 32), (37, 40, 24), (128, 128, 64)):
            torch.manual_seed(0)
            x = torch.randn(m, k, device=DEVICE)
            w = torch.randn(k, n, device=DEVICE)
            for config in ({}, {"block_sizes": [32]}, {"block_sizes": [64]}):
                with self.subTest(shape=(m, k, n), config=config):
                    code, out = code_and_output(_full_slice_matmul, (x, w), **config)
                    torch.testing.assert_close(out, x @ w, rtol=1e-4, atol=1e-4)
                    self.assertNotIn("synthetic_lane_1", code)
                    self.assertNotIn("mm_fold", code)

    def test_k_past_the_thread_cap_folds_either_operand_layout(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(64, 2048, device=DEVICE)
        w = torch.randn(2048, 16, device=DEVICE)
        for fn, rhs in (
            (_full_slice_matmul, w),
            (_full_slice_matmul_transposed, w.T.contiguous()),
        ):
            with self.subTest(fn=fn.name):
                code, out = code_and_output(fn, (x, rhs), block_sizes=[32])
                torch.testing.assert_close(out, x @ w, rtol=1e-3, atol=1e-3)
                self.assertIn("_cute_fold_dot", code)
                # The fold covers the whole K per output element, so K runs
                # on one thread and the 32 rows and 16 columns keep theirs.
                self.assertIn("block=(16, 32, 1)", code)

    def test_contraction_over_lane_looped_tile_rows_is_refused(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(64, 48, device=DEVICE)
        g = torch.randn(64, 32, device=DEVICE)
        expected = torch.stack([x[:32].T @ g[:32], x[32:].T @ g[32:]])
        _code, parts = code_and_output(
            _row_contraction,
            (x, g, torch.zeros(2, 48, 32, device=DEVICE)),
            block_sizes=[32],
        )
        torch.testing.assert_close(parts, expected, rtol=1e-4, atol=1e-4)
        with self.assertRaisesRegex(exc.BackendUnsupported, "split across a lane loop"):
            code_and_output(
                _row_contraction,
                (x, g, torch.zeros(2, 48, 32, device=DEVICE)),
                block_sizes=[32],
                num_threads=[16, 0, 0],
            )


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_full_slice_matmul_tiling=True,
)
def _short_k_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        tmp0 = a[tile_m, :]
        tmp1 = b[:, tile_n]
        out[tile_m, tile_n] = torch.mm(tmp0, tmp1)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_full_slice_matmul_tiling=True,
)
def _short_k_biased_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        tmp0 = hl.dot(a[tile_m, :], b[:, tile_n], out_dtype=torch.float32)
        out[tile_m, tile_n] = (tmp0 - 256).to(out.dtype)
    return out


@onlyBackends(["cute"])
class TestCuteFullSliceRank1Updates(TestCase):
    """A 16-bit full slice of K at most 8 runs as unrolled rank-1 updates
    (``full_slice_matmul.RANK1_MAX_K``); dyadic operands keep the fp32 sums
    exact, so the result matches torch to the bit."""

    def _operands(
        self, k: int, dtype: torch.dtype, *, b_k_major: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        generator = torch.Generator(device=DEVICE).manual_seed(k)
        # 200 rows: a partial last row tile at every row block
        a = torch.randint(-7, 8, (200, k), generator=generator, device=DEVICE)
        b = torch.randint(-7, 8, (k, 384), generator=generator, device=DEVICE)
        a, b = (a / 8).to(dtype), (b / 8).to(dtype)
        return a, b.T.contiguous().T if b_k_major else b

    def test_short_contractions_match_torch(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            for k in (1, 8):
                for b_k_major in (False, True):
                    a, b = self._operands(k, dtype, b_k_major=b_k_major)
                    code, out = code_and_output(_short_k_matmul, (a, b))
                    self.assertIn("cute.math.fma(", code)
                    torch.testing.assert_close(
                        out, (a.float() @ b.float()).to(dtype), atol=0, rtol=0
                    )

    def test_fp32_result_is_rounded_after_the_bias(self) -> None:
        a = torch.zeros((200, 8), dtype=torch.bfloat16, device=DEVICE)
        a[:, 0], a[:, 7] = 256, 0.5
        b = torch.ones((8, 384), dtype=a.dtype, device=DEVICE)
        code, out = code_and_output(_short_k_biased_dot, (a, b))
        self.assertIn("cute.math.fma(", code)
        torch.testing.assert_close(out, torch.full_like(out, 0.5), atol=0, rtol=0)

    def test_rank1_updates_store_vectors_along_n(self) -> None:
        a, b = self._operands(2, torch.bfloat16, b_k_major=False)
        code, out = code_and_output(
            _short_k_matmul,
            (a, b),
            block_sizes=[16, 256],
            num_threads=[16, 32],
            loop_orders=[[1, 0]],
            cute_vector_widths=[1, 8],
        )
        self.assertIn("_cute_store_u16_vec(", code)
        torch.testing.assert_close(
            out, (a.float() @ b.float()).to(torch.bfloat16), atol=0, rtol=0
        )
