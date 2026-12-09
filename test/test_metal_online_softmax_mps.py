"""The folded max and exp-sum (``online_softmax``) run on MPS against the two
loops it replaces and against torch, special values included.
``test_metal_online_softmax.py`` checks the rewrite on CPU."""

from __future__ import annotations

import sys
import unittest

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
