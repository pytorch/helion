"""``Backend.min_dot_search_size`` on a backend whose search starts at
``min_dot_size``, every backend but Metal: a matmul binds as before, a dim
under the floor included.  No block records a default's floor
(``BlockSizeSpec.default_floor``), so every fragment keeps its fields."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import helion
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_BIND_ONLY: dict[str, Any] = {
    "static_shapes": True,
    "ref_mode": helion.RefMode.OFF,
    "debug_dtype_asserts": False,
}


def _matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@pytest.mark.parametrize("backend", ["pallas", "triton"])
def test_dim_under_the_floor_binds_as_before(backend: str) -> None:
    """6 columns, under the floor; Pallas clamps its floor to the dim, 6,
    which is no power of two.  The search's floor is the floor itself."""
    kernel = helion.kernel(_matmul, backend=backend, **_BIND_ONLY)
    bound = kernel.bind((torch.randn(150, 200), torch.randn(200, 6)))
    spec = bound.config_spec
    assert bound.env.backend.min_dot_search_size((16, 16, 16)) == (16, 16, 16)
    for item in spec.block_sizes:
        assert item.default_floor == 1
        assert "default_floor" not in vars(item._fragment(spec))
