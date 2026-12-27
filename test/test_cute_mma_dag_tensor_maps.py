"""A K loop over more tensors than the launcher passes tensor maps for."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._compiler.cute.cute_mma_dag_tcgen05 import TMA_MAX_MAPS
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("renders generated code"),
]

pytest.importorskip("cutlass")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def nine_products(
    x: list[torch.Tensor], w: list[torch.Tensor], out: torch.Tensor
) -> None:
    m, n = out.shape
    for row, col in hl.tile([m, n]):
        a = hl.zeros([row, col], dtype=torch.float32)
        b = hl.zeros([row, col], dtype=torch.float32)
        c = hl.zeros([row, col], dtype=torch.float32)
        for tile_k in hl.tile(x[0].size(1)):
            a = torch.addmm(a, x[0][row, tile_k], w[0][tile_k, col])
            b = torch.addmm(b, x[1][row, tile_k], w[1][tile_k, col])
            c = torch.addmm(c, x[2][row, tile_k], w[2][tile_k, col])
            a = torch.addmm(a, x[3][row, tile_k], w[3][tile_k, col])
            b = torch.addmm(b, x[4][row, tile_k], w[4][tile_k, col])
            c = torch.addmm(c, x[5][row, tile_k], w[5][tile_k, col])
            a = torch.addmm(a, x[6][row, tile_k], w[6][tile_k, col])
            b = torch.addmm(b, x[7][row, tile_k], w[7][tile_k, col])
            c = torch.addmm(c, x[8][row, tile_k], w[8][tile_k, col])
        out[row, col] = a + b + c


def test_the_tensors_past_the_last_map_load_in_packets() -> None:
    # The gradient of a recurrent weight sums x_t.T @ y_t over its steps:
    # eighteen tensors for nine steps. Without the bound the wrapper refused
    # the launch: "invalid mma_dag tensor-map count".
    x = [torch.empty(512, 64, dtype=torch.bfloat16) for _ in range(9)]
    w = [torch.empty(64, 512, dtype=torch.bfloat16) for _ in range(9)]
    with gb300_target(), forbid_cuda_work():
        bound = nine_products._bind_isolated((x, w, torch.empty(512, 512)))
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is None
        code = bound.to_code(bound.config_spec.default_config())
    assert re.findall(r"'tma_count': (\d+)", code) == [str(TMA_MAX_MAPS)]
    assert code.count("cp_async_16(") >= 2
