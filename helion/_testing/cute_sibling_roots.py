"""Two sibling root loops whose launch one of them widens.

``row_sums_beside_a_wider_tile`` is shared by the CuTe launch-sharing codegen
test (``test/test_cute_multigrid_reduction_threads.py``) and its GPU twin
(``test/test_cute_tile_dim_reduction_threads.py``): the first root reduces
over a 128-thread column tile, the second tiles 512 rows on the same thread
axis, so the column tile's reduction runs widened to the launch the roots
share.  ``two_transposed_gemm_roots`` holds two GEMM roots whose tiles the
CuTe launch tests (``test/test_cute_matmul_independent_roots.py`` and
``test/test_cute_launch_thread_coverage.py``) size apart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from ..runtime.kernel import BoundKernel


def row_sums_beside_a_wider_tile(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two sibling root loops on one thread axis: the first reduces over a
    128-thread column tile, the second tiles 512 rows."""
    m, n = x.size()
    partial = torch.empty([m], dtype=torch.float32, device=x.device)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        partial[tile_m] = x[tile_m, tile_n].sum(dim=1)
    for tile_m in hl.tile(m):
        out[tile_m] = y[tile_m, :].sum(-1)
    return partial, out


def two_transposed_gemm_roots(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``w0 @ x.T`` and ``w1 @ x.T`` as two sibling GEMM roots, each tiled
    over the rows of its own weight and the rows of ``x``."""
    y0 = torch.empty([w0.size(0), x.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([w1.size(0), x.size(0)], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([w0.size(0), x.size(0)]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            # [BN, BK] @ [BK, BM] -> [BN, BM]
            acc = torch.addmm(acc, w0[tile_n, tile_k], x[tile_m, tile_k].T)
        y0[tile_n, tile_m] = acc.to(x.dtype)
    for tile_n, tile_m in hl.tile([w1.size(0), x.size(0)]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, w1[tile_n, tile_k], x[tile_m, tile_k].T)
        y1[tile_n, tile_m] = acc.to(x.dtype)
    return y0, y1


def sibling_config(bound: BoundKernel, pid_type: str) -> helion.Config:
    """The column tile on 128 threads of axis 1 beside a 512-row tile there."""
    config = dict(bound.config_spec.default_config().config)
    config.update(block_sizes=[1, 128, 512], reduction_loops=[128], pid_type=pid_type)
    return helion.Config.from_dict(config)
