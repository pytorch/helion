"""The register-MMA DAG over tensors that are not stored by rows. A per-lane
register pair over a tile whose columns are not contiguous loads its second
element at the next column's address. An output whose layout the host code picks
is left to a lowering that reads its strides at run time."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_host_layouts import product_of_products
from helion._testing.cute_mma_dag_views import SUM_OF_VIEWS_CONFIG
from helion._testing.cute_mma_dag_views import pair_load_offsets
from helion._testing.cute_mma_dag_views import sum_of_views_mm

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("renders generated code"),
]

pytest.importorskip("cutlass")


def test_a_pair_of_view_columns_loads_its_second_column() -> None:
    # B = xt + yt over [96, 64] views of [64, 96] tensors (strides (1, 96)):
    # a register pair holds two columns of B, 192 bytes apart.
    m, n, k = 64, 256, 96
    x, y = (
        torch.empty(m, k, dtype=torch.bfloat16),
        torch.empty(m, k, dtype=torch.bfloat16),
    )
    w = torch.empty(n, k, dtype=torch.bfloat16)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = sum_of_views_mm.bind((x.t(), y.t(), w, out.t()))
        with bound.env:
            config = bound.config_spec.normalized_config(
                helion.Config(**SUM_OF_VIEWS_CONFIG)
            )
        code = bound.to_code(config)
    assert "_helion_mma_dag" in code
    # Each lane's pairs, as offsets from the base address of its row:
    #     md_lo_2 = _helion_mma_dag.ldg_bf16_as_f32(md_lb + 16, nc=True)
    #     md_hi_2 = _helion_mma_dag.ldg_bf16_as_f32(md_lb + 208, nc=True)
    # (``md_lb + 18`` would be the next K row's element of the first column)
    pairs = pair_load_offsets(code)
    assert pairs
    assert all(hi - lo == 2 * k for lo, hi in pairs), pairs


def test_an_output_that_host_code_lays_out_keeps_its_runtime_strides() -> None:
    # The kernel allocates its output by rows or by columns. The DAG would have
    # stored both at the addresses of the columns,
    #     md_base_3 = out.iterator.toint() + md_a1 * 2 + md_a2 * 2048
    m, n, k = 1024, 512, 512
    x = torch.empty(m, k, dtype=torch.bfloat16)
    w = torch.empty(n, k, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        # (One kernel serves both: only the type of a bool is part of its key.)
        bound = product_of_products.bind((x, w, w, False))
        code = bound.to_code(bound.config_spec.default_config())
    assert "_helion_mma_dag" not in code
    for dim in (0, 1):
        assert f"cutlass.Int32(out.layout.stride[{dim}])" in code
