"""MPS coverage for the reductions helion.inductor keeps in one block on Metal
(HelionChoices.should_use_persistent_reduction())."""

from __future__ import annotations

import pytest
import torch
from torch._inductor.utils import run_and_get_code

from helion._compat import requires_torch_version
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

# Registers the MPS device's scheduling.
import helion.inductor  # noqa: E402, F401


def test_reread_row_of_1024_is_one_block() -> None:
    # A softmax backward whose bias is read with a stride along the rdim, as
    # T5's attention backward reads its position bias: the kernel reads the
    # rdim again after the sum, and 1024 elements fit one threadgroup, so the
    # rdim is one block rather than a loop that stores what the second pass
    # reads.
    def fn(x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        y = torch.softmax(x, -1)
        h = g + b
        return y * (h - (h * y).sum(-1, keepdim=True))

    x = torch.randn(512, 1024, device=DEVICE)
    g = torch.randn(512, 1024, device=DEVICE)
    b = torch.randn(1024, 512, device=DEVICE).t()
    options = {
        "cuda_backend": "helion",
        "helion.backend": "metal",
        "helion.autotune_effort": "none",
        "fx_graph_cache": False,
    }
    actual, sources = run_and_get_code(torch.compile(fn, options=options), x, g, b)
    torch.testing.assert_close(actual, fn(x, g, b), rtol=1e-4, atol=1e-5)
    source = "\n".join(sources)
    assert '@helion.kernel(backend="metal"' in source
    assert "for tile_r in hl.tile(" not in source
