"""MPS results of slice epilogues the threads own after a full-row sum."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.metal import rotate_half_rows

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS"),
]


def _reference(x: torch.Tensor) -> torch.Tensor:
    vals = x.float()
    inv = torch.rsqrt((vals * vals).mean(-1, keepdim=True) + 1e-6)
    half = x.size(-1) // 2
    lo, hi = vals[:, :half] * inv, vals[:, half:] * inv
    return torch.cat([lo - hi, lo + hi], -1).to(x.dtype)


# At 1-4 SIMD groups the slice stores' elected writer needs out proven apart
# from x, which a Torch without the MPS allocator's ownership check cannot do.
_OWNERSHIP = pytest.mark.skipif(
    getattr(torch._C, "_mps_host_alias_storage", None) is None,
    reason="needs MPS allocator ownership proof",
)


@pytest.mark.parametrize(
    "warps", [*(pytest.param(w, marks=_OWNERSHIP) for w in (1, 2, 4)), 8]
)
def test_threads_narrower_than_the_row_match_torch(warps: int) -> None:
    # 256-wide rows: at 1-4 SIMD groups each thread folds several lanes
    # into the sum and owns a share of the 128 slice positions.
    torch.manual_seed(0)
    x = torch.randn(300, 256, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    config = helion.Config(block_sizes=[1], num_warps=warps, reduction_loops=[None])
    kernel = helion.kernel(
        rotate_half_rows.fn, backend="metal", static_shapes=True, config=config
    )
    kernel(x, out)
    torch.testing.assert_close(out, _reference(x), atol=2e-2, rtol=1.6e-2)
