"""Runtime numerics of a matmul whose host code sizes its output with an
integer helper (sm_100 GPU).

The CPU side, which pins the TMA store proof, is
``test_cute_output_freshness``.
"""

from __future__ import annotations

import pytest
import torch

from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import mm_padded_to_whole_tiles
from helion._testing.cute_dense_tcgen05 import padded_mm_pair_config

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


def test_padded_output_matches_torch() -> None:
    """The TMA store writes the N = 1000 columns of a destination padded to
    1024 columns with ``helion.cdiv``."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1024, 512, generator=generator).to(torch.bfloat16).to(DEVICE)
    w = (torch.randn(512, 1000, generator=generator) / 512**0.5).to(torch.bfloat16)
    w = w.to(DEVICE)
    bound = mm_padded_to_whole_tiles.bind((x, w))
    bound.set_config(padded_mm_pair_config(bound))
    out = bound(x, w)
    assert out.shape == (1024, 1024)
    torch.testing.assert_close(
        out[:, :1000],
        (x.float() @ w.float()).to(torch.bfloat16),
        atol=0.0625,
        rtol=1.6e-2,
    )
