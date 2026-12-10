"""Tests for the capacity-dispatched grouped GEMM example.

Covers the padded-capacity formulation (``examples/grouped_gemm_capacity.py``):
forward / dx / dW against fp32 references, the documented edge cases (empty
experts, ``E == 1``, counts not multiples of 8, ``cap == max_count``), and
the host-side guards (an over-capacity group must raise rather than silently
drop rows).
"""

from __future__ import annotations

import itertools
import unittest
from unittest import mock

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import import_example
from helion._testing import onlyBackends

gg = import_example("grouped_gemm_capacity")


@onlyBackends(["triton"])
class TestGroupedGemmCapacity(TestCase):
    def setUp(self) -> None:
        super().setUp()
        # Implicit-config compiles keep the tests fast; perf is not what is
        # exercised here.
        for kernel in (gg.gg_capacity_fwd, gg.gg_capacity_dw):
            self._test_stack.enter_context(
                mock.patch.object(kernel.settings, "autotune_effort", "none")
            )
        torch.manual_seed(0)
        self.K, self.N = 64, 64

    def _make(self, counts: list[int], trans_b: bool = True):
        cap = max((max(counts, default=0) + 31) // 32 * 32, 32)
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        total_M = offsets[-1]
        dtype = torch.bfloat16
        group_offsets = torch.tensor(offsets, device=DEVICE, dtype=torch.int32)
        A = torch.randn(total_M, self.K, device=DEVICE, dtype=dtype)
        shape = (
            (len(counts), self.N, self.K) if trans_b else (len(counts), self.K, self.N)
        )
        W = torch.randn(*shape, device=DEVICE, dtype=dtype) * 0.05
        dOut = torch.randn(total_M, self.N, device=DEVICE, dtype=dtype)
        return A, W, group_offsets, cap, offsets, dOut

    def _reference_fwd(self, A, W, offsets, trans_b):
        outs = []
        for g, (s, e) in enumerate(itertools.pairwise(offsets)):
            w_g = W[g].transpose(-2, -1) if trans_b else W[g]
            outs.append(A[s:e].float() @ w_g.float())
        return torch.cat(outs, 0)

    def _reference_dw(self, A, W, offsets, dOut):
        dws = []
        for s, e in itertools.pairwise(offsets):
            dws.append(dOut[s:e].float().transpose(0, 1) @ A[s:e].float())
        return torch.stack(dws, 0)

    def test_fwd_skewed_counts(self) -> None:
        # An empty expert, two full-capacity experts, odd (non-multiple-of-8)
        # counts, and counts of 1.
        A, W, go, cap, offsets, _ = self._make([32, 0, 20, 17, 32, 9, 27, 1])
        out = gg.grouped_gemm_capacity(A, W, go, cap)
        expected = self._reference_fwd(A, W, offsets, True)
        torch.testing.assert_close(out, expected.to(A.dtype), rtol=2e-2, atol=2e-2)

    def test_fwd_trans_b_false_layout(self) -> None:
        A, W, go, cap, offsets, _ = self._make([20, 0, 31, 32], trans_b=False)
        out = gg.grouped_gemm_capacity(A, W, go, cap, trans_b=False)
        expected = self._reference_fwd(A, W, offsets, False)
        torch.testing.assert_close(out, expected.to(A.dtype), rtol=2e-2, atol=2e-2)

    def test_single_expert(self) -> None:
        A, W, go, cap, offsets, _ = self._make([13])
        out = gg.grouped_gemm_capacity(A, W, go, cap)
        expected = self._reference_fwd(A, W, offsets, True)
        torch.testing.assert_close(out, expected.to(A.dtype), rtol=2e-2, atol=2e-2)

    def test_all_experts_empty(self) -> None:
        A, W, go, cap, offsets, _ = self._make([0, 0, 0])
        out = gg.grouped_gemm_capacity(A, W, go, cap)
        self.assertEqual(out.numel(), 0)

    def test_dx_and_dw_match_autograd_reference(self) -> None:
        A, W, go, cap, offsets, dOut = self._make([32, 0, 20, 17, 9])
        A_grad = A.clone().requires_grad_(True)
        W_grad = W.clone().requires_grad_(True)
        gg.grouped_gemm_capacity(A_grad, W_grad, go, cap).backward(dOut)

        ref_A = A.detach().clone().requires_grad_(True)
        ref_W = W.detach().clone().requires_grad_(True)
        ref_dA, ref_dW = torch.autograd.grad(
            self._reference_fwd(ref_A, ref_W, offsets, True),
            (ref_A, ref_W),
            dOut.float(),
        )
        torch.testing.assert_close(
            A_grad.grad, ref_dA.to(A.dtype), rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            W_grad.grad, ref_dW.to(W.dtype), rtol=2e-2, atol=2e-2
        )
        # The autograd dW must also match an explicit per-expert G^T A.
        dw_ref = self._reference_dw(A, W, offsets, dOut)
        torch.testing.assert_close(
            W_grad.grad, dw_ref.to(W.dtype), rtol=2e-2, atol=2e-2
        )

    def test_dx_and_dw_trans_b_false_layout(self) -> None:
        # [E, K, N] weights: dA = dOut @ W^T and dW must come back with the
        # [E, K, N] layout (not the transposed one).  Non-square K/N so a
        # transposed gradient cannot pass the value check by symmetry.
        self.K, self.N = 96, 64
        A, W, go, cap, offsets, dOut = self._make([32, 0, 20, 17, 9], trans_b=False)
        A_grad = A.clone().requires_grad_(True)
        W_grad = W.clone().requires_grad_(True)
        dA, dW = torch.autograd.grad(
            gg.grouped_gemm_capacity(A_grad, W_grad, go, cap, trans_b=False),
            (A_grad, W_grad),
            dOut,
        )
        self.assertEqual(dW.shape, W.shape)

        ref_A = A.detach().clone().requires_grad_(True)
        ref_W = W.detach().clone().requires_grad_(True)
        ref_dA, ref_dW = torch.autograd.grad(
            self._reference_fwd(ref_A, ref_W, offsets, False),
            (ref_A, ref_W),
            dOut.float(),
        )
        torch.testing.assert_close(dA, ref_dA.to(A.dtype), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dW, ref_dW.to(W.dtype), rtol=2e-2, atol=2e-2)

    def test_over_capacity_raises(self) -> None:
        # cap one row below the biggest group: the formulation would silently
        # drop that row, so the guard must raise instead.
        A, W, go, cap, _, _ = self._make([32, 5, 0])
        with self.assertRaisesRegex(ValueError, "silently drop"):
            gg.grouped_gemm_capacity(A, W, go, cap - 1)

    def test_nonmonotonic_offsets_raises(self) -> None:
        A, W, go, cap, _, _ = self._make([10, 4])
        bad = torch.tensor([0, 12, 8], device=DEVICE, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            gg.grouped_gemm_capacity(A[:12], W, bad, cap)

    def test_offsets_endpoint_mismatch_raises(self) -> None:
        # Offsets claiming more rows than A actually holds would make the
        # kernel read out of bounds; the guard must reject the mismatch.
        A, W, go, cap, _, _ = self._make([10, 4])
        with self.assertRaisesRegex(ValueError, "must equal the packed row"):
            gg.grouped_gemm_capacity(A[:12], W, go, cap)

    def test_no_dividing_block_size_raises(self) -> None:
        # cap=48 is divisible by none of the candidate block sizes the
        # wrapper pins (128, 64, 32); without a dividing block the flat
        # group id is not constant within a tile, so the wrapper must
        # refuse rather than launch a wrong-grouped kernel.
        A, W, go, _, _, _ = self._make([32, 3, 0, 21])
        with self.assertRaisesRegex(ValueError, "no candidate block size"):
            gg.grouped_gemm_capacity(A, W, go, 48)

    def test_check_capacity_false_skips_sync_guard(self) -> None:
        A, W, go, cap, offsets, _ = self._make([32, 3, 0, 21])
        guarded = gg.grouped_gemm_capacity(A, W, go, cap)
        unguarded = gg.grouped_gemm_capacity(A, W, go, cap, check_capacity=False)
        torch.testing.assert_close(unguarded, guarded)
        expected = self._reference_fwd(A, W, offsets, True)
        torch.testing.assert_close(
            unguarded, expected.to(A.dtype), rtol=2e-2, atol=2e-2
        )

    def test_pinned_config_matches(self) -> None:
        # A fixed config must reproduce the default implicit-config result.
        # Note the `block_sizes` below reach only the autotunable axes:
        # the invariant axis (the M block of fwd / the weight-row block of
        # dW) is a kernel-level ``block_size`` argument, so no config -
        # pinned, searched, or pretuned - can violate the divisibility the
        # ``tile.begin // cap`` group id relies on.
        A, W, go, cap, offsets, _ = self._make([32, 0, 19, 6])
        out = gg.grouped_gemm_capacity(
            A,
            W,
            go,
            cap,
            config=helion.Config(block_sizes=[32, 32], num_warps=4, num_stages=1),
        )
        expected = self._reference_fwd(A, W, offsets, True)
        torch.testing.assert_close(out, expected.to(A.dtype), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
