"""An online-softmax loop on tensor memory, in program order and with the
scores' dot issued one iteration ahead."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.paged_attention_batch import limited_attention
from helion._testing.paged_attention_batch import limited_attention_reference


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    ("blocks", "stages", "lookahead"),
    [
        ([128, 64], 2, "off"),
        ([128, 64], 2, "on"),
        # Five key tiles over three ring slots: the slot of the first
        # scores' tiles is refilled twice.
        ([64, 64], 3, "on"),
        # Eight key tiles of 32 keys.
        ([128, 32], 2, "on"),
    ],
)
def test_limited_attention(blocks: list[int], stages: int, lookahead: str) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 MMA-DAG currently admits only major architecture 10")
    torch.manual_seed(0)
    shape = (3, 256, 64)
    q, k, v = (
        torch.randn(shape, dtype=torch.bfloat16, device=DEVICE) for _ in range(3)
    )
    # Every key, a limit inside a tile, and one key.
    limit = torch.tensor([256, 100, 1], dtype=torch.int64, device=DEVICE)
    args = (q, k, v, limit)
    bound = helion.kernel(limited_attention, backend="cute", static_shapes=True).bind(
        args
    )
    with bound.env:
        config = bound.config_spec.normalized_config(
            helion.Config(
                block_sizes=blocks,
                cute_mma_dag="tcgen05",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=stages,
                cute_mma_dag_lookahead=lookahead,
            )
        )
    assert config.config["cute_mma_dag"] == "tcgen05"
    assert config.config["cute_mma_dag_lookahead"] == lookahead
    assert ("md_pre0" in bound.to_code(config)) == (lookahead == "on")
    result = bound.compile_config(config)(*args)
    expected = limited_attention_reference(*args)
    torch.testing.assert_close(result.float(), expected, atol=2e-2, rtol=2e-2)
