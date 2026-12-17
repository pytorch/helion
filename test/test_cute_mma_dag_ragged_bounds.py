"""A tile loop whose bound varies with a root axis' tiles takes whole tiles on that axis (register-MMA DAG).

``hl.tile((tile_m.id + 1) * block_m, ...)`` at M = 192: a 128-row block leaves a partial second row tile whose
bound (256) runs past the loop extent the bound analysis records (192) and the loads are checked against, and the
trip range counted only whole tiles (the partial tile ran the first tile's trips: 128 of 192 columns summed on an
RTX 5080).  Such a block is declined; a dividing one is admitted.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_sm120 import sm120_render_target
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("config normalization needs the compiled path"),
]

pytest.importorskip("cutlass")


def causal_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row tile ``i`` sums the first ``(i + 1) * block_m`` columns of ``a``."""
    m, k = a.size()
    _, n = b.size()
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(64, 64)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile((tile_m.id + 1) * block_m, block_size=block_k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _normalize(block_m: int) -> dict[str, object]:
    a = torch.empty(192, 192, dtype=torch.bfloat16)
    b = torch.empty(192, 64, dtype=torch.bfloat16)
    kernel = helion.kernel(
        causal_rows, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with sm120_render_target():
        bound = kernel._bind_isolated((a, b))
        assert bound.config_spec.cute_mma_dag is not None
        with bound.env:
            return dict(
                bound.config_spec.normalized_config(
                    helion.Config(
                        block_sizes=[block_m, 64, 64],
                        cute_mma_dag="warp",
                        cute_mma_dag_warps=4,
                        cute_mma_dag_stages=1,
                    )
                )
            )


def test_a_varying_bound_axis_takes_whole_tiles() -> None:
    assert _normalize(64)["block_sizes"][0] == 64
    with pytest.raises(exc.InvalidConfig, match="a loop bound varies with its tiles"):
        _normalize(128)
