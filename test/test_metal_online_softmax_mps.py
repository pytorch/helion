"""The folded max and exp-sum (``online_softmax``) run on MPS against the two
loops it replaces and against torch, special values included; and a tile
loop's online softmax kept per thread (``defer_online_softmax``) against the
same loop's per-trip collectives.  ``test_metal_online_softmax.py`` checks
the rewrites on CPU."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import run_with_msl
import helion.language as hl

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires a Metal GPU",
)

ROLLED = helion.Config(block_sizes=[1], num_warps=8, reduction_loops=[256])


@helion.kernel(backend="metal", static_shapes=True)
def logsumexp(x: torch.Tensor) -> torch.Tensor:
    n, v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :].to(torch.float32)
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


def _special_rows(v: int) -> torch.Tensor:
    """Rows whose max is -inf, +inf or NaN, whose max grows at every element,
    starts at -inf on a thread and grows later, or spans huge magnitudes."""
    inf = float("inf")
    rows = torch.randn(10, v)
    rows[0] = -inf
    rows[1, 7] = inf
    rows[2, v // 2] = float("nan")
    rows[3, ::3] = -inf
    rows[4] = torch.linspace(-60.0, 60.0, v)
    rows[5, : v // 2] = -inf
    rows[6] = 3.0
    rows[7, ::2] = 1e30
    rows[7, 1::2] = -1e30
    rows[8] = torch.linspace(60.0, -60.0, v)
    rows[9, -1] = 80.0
    return rows


def _run(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    config: helion.Config,
    fold: bool,
    key: str,
    loops: int = 1,
) -> torch.Tensor:
    """``kernel`` at ``config`` on MPS, with the fold (``reduction_fusion``;
    ``loops`` reduction loops left) or without it (one more)."""
    config = helion.Config(**{**config.config, "reduction_fusion": fold})
    out, _, msl = run_with_msl(kernel, args, config, module_key=key)
    assert msl.count("for (int roffset_1 ") == loops + (not fold)
    assert isinstance(out, torch.Tensor)
    return out.cpu()


@helion.kernel(backend="metal", static_shapes=True)
def logsumexp_plus_draw(x: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """logsumexp plus a uniform draw counted from the row's max, between the
    max and the exp-sum."""
    n, v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        draw = hl.rand([], seed=seed[()], offsets=m.to(torch.int64))
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s) + draw).squeeze(-1)
    return out


@_requires_mps
class TestOnlineSoftmaxMPS(unittest.TestCase):
    def test_logsumexp_special_values(self) -> None:
        # 5000: a masked tail in the last chunk; 1536: two of the first
        # loop's trips per trip of the folded one, not four.
        for v in (4096, 5000, 1536):
            x = _special_rows(v)
            args = (x.to("mps"),)
            folded = _run(logsumexp, args, ROLLED, True, f"lse_fold_{v}")
            two = _run(logsumexp, args, ROLLED, False, f"lse_two_{v}")
            # The special values the two loops give, and their numbers.
            torch.testing.assert_close(
                folded, two, rtol=2e-6, atol=2e-6, equal_nan=True
            )
            finite = torch.isfinite(two)
            ref = torch.logsumexp(x.double(), dim=1).float()
            torch.testing.assert_close(
                folded[finite], ref[finite], rtol=2e-6, atol=2e-6
            )

    def test_a_draw_between_the_loops_folds(self) -> None:
        # The draw counts from the final max, folded or not.
        x = torch.randn(16, 4096, device=DEVICE) * 8
        args = (x, torch.tensor(7, device=DEVICE))
        folded = _run(logsumexp_plus_draw, args, ROLLED, True, "draw_fold")
        two = _run(logsumexp_plus_draw, args, ROLLED, False, "draw_two")
        torch.testing.assert_close(folded, two, rtol=2e-6, atol=2e-6)

    def test_logsumexp_bf16_rows_and_grids(self) -> None:
        x = torch.randn(64, 4096).to(torch.bfloat16)
        ref = torch.logsumexp(x.double(), dim=1).float()
        for i, config in enumerate(
            (
                helion.Config(block_sizes=[2], num_warps=8, reduction_loops=[128]),
                helion.Config(
                    block_sizes=[1],
                    num_warps=4,
                    reduction_loops=[128],
                    pid_type="persistent_blocked",
                ),
            )
        ):
            folded = _run(logsumexp, (x.to("mps"),), config, True, f"lse_bf16_{i}")
            torch.testing.assert_close(folded, ref, rtol=2e-6, atol=2e-6)

    def test_cross_entropy_and_softmax(self) -> None:
        n, v = 64, 8192
        logits = torch.randn(n, v) * 4
        target = torch.randint(v, (n,))
        kernel = import_example("cross_entropy").cross_entropy
        loss = _run(
            kernel, (logits.to("mps"), target.to("mps")), ROLLED, True, "ce_fold"
        )
        ref = torch.nn.functional.cross_entropy(logits.double(), target).float()
        torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-5)
        softmax = import_example("softmax").softmax
        out = _run(softmax, (logits.to("mps"),), ROLLED, True, "softmax_fold", 2)
        torch.testing.assert_close(
            out, torch.softmax(logits.double(), dim=1).float(), rtol=1e-5, atol=1e-6
        )

    def test_tile_softmax_kept_per_thread(self) -> None:
        """softmax_two_pass, whose tile loop's online max and sum each thread
        keeps until the loop ends, against the same config with the loop's
        per-trip collectives and against torch. A row of -inf gives NaNs,
        a finite suffix restores probabilities. Cover special rows,
        whole and masked tiles, fp16, fp32 and bf16, on a SIMD group per row
        (with and without the tile stash), four SIMD groups and persistent
        rows."""
        kernel = import_example("softmax").softmax_two_pass
        configs = [
            helion.Config(
                block_sizes=[4, 128],
                num_threads=[0, 32],
                num_warps=4,
                metal_tile_stash=True,
            ),
            helion.Config(block_sizes=[4, 128], num_threads=[0, 32], num_warps=4),
            helion.Config(block_sizes=[1, 512], num_threads=[0, 128], num_warps=4),
            helion.Config(
                block_sizes=[8, 512],
                num_threads=[0, 32],
                num_warps=4,
                num_sm_multiplier=4,
                pid_type="persistent_interleaved",
            ),
        ]
        tolerance = {torch.float16: 2e-3, torch.float32: 1e-5, torch.bfloat16: 1e-2}
        for v, dtype in (
            (2176, torch.float16),
            (2000, torch.float32),
            (2048, torch.bfloat16),
        ):
            # Also a row whose first 64 elements are -inf: a first tile of
            # -inf on some threads, not on the group.
            x = _special_rows(v)
            x[9, :64] = float("-inf")
            x = torch.cat((x, torch.full((1, v), -torch.inf)))
            x[-1, 0] = float("nan")
            x[-1, -1] = 1.0
            x = x.to(dtype)
            ref = torch.softmax(x.double(), dim=1)
            for i, config in enumerate(configs):
                with self.subTest(v=v, dtype=dtype, config=i):
                    key = f"tile_{v}_{i}"
                    deferred, _, msl = run_with_msl(kernel, (x.to("mps"),), config, key)
                    with patch(
                        "helion._compiler.metal.metal_jit.defer_online_softmax",
                        lambda stmts, *args: stmts,
                    ):
                        per_trip, _, plain = run_with_msl(
                            kernel, (x.to("mps"),), config, key + "_trips"
                        )
                    # One group maximum and one group sum after the loop.
                    self.assertNotEqual(msl, plain)
                    self.assertIn("mi_thread", msl)
                    tol = tolerance[dtype]
                    deferred, per_trip = deferred.cpu(), per_trip.cpu()
                    torch.testing.assert_close(
                        deferred, per_trip, rtol=tol, atol=tol, equal_nan=True
                    )
                    self.assertTrue(torch.isnan(deferred[-1]).all())
                    finite = torch.isfinite(ref).all(dim=1)
                    torch.testing.assert_close(
                        deferred[finite].double(),
                        ref[finite],
                        rtol=tol,
                        atol=tol,
                        check_dtype=False,
                    )
