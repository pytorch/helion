"""Two sibling root loops whose launch one of them widens.

``row_sums_beside_a_wider_tile`` is shared by the CuTe launch-sharing codegen
test (``test/test_cute_multigrid_reduction_threads.py``) and its GPU twin
(``test/test_cute_tile_dim_reduction_threads.py``): the first root reduces
over a 128-thread column tile, the second tiles 512 rows on the same thread
axis, so the column tile's reduction runs widened to the launch the roots
share.  ``two_transposed_gemm_roots`` holds two GEMM roots whose tiles the
CuTe launch tests (``test/test_cute_matmul_independent_roots.py`` and
``test/test_cute_launch_thread_coverage.py``) size apart.
``row_maxima_beside_a_matmul`` reduces rows beside a collective matmul, for
the same codegen test and ``test/test_cute_matmul_independent_roots.py``.
``BATCHED_PRODUCTS`` are batched products in a launch that the tcgen05
pipeline did not plan, for ``test/test_cute_launch_thread_coverage.py`` and
``test/test_cute_matmul_independent_roots.py``.
``sum_of_zeros_ahead_of_a_range`` sums in shared memory, and the next phase adds
threads to its launch, for ``test/test_cute_launch_thread_coverage.py`` and
``test/test_cute_tile_dim_reduction_threads.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def row_maxima_beside_a_matmul(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=torch.float32)
    maxima = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
    for m, n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[m, k], b[k, n], acc)
        out[m, n] = acc
    for row in hl.tile(x.size(0)):
        maxima[row] = torch.amax(x[row, :], -1)
    return out, maxima


# The search can ask for the collective matmul in this kernel.
ROW_MAXIMA_CONFIG = helion.Config(
    block_sizes=[1, 1, 16, 2], reduction_loops=[None], cute_collective_mma=True
)


def sum_of_zeros_ahead_of_a_range(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor, r: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        out[i] = hl.zeros([i, 512]).sum(-1) + x[i]
    hl.barrier()
    for i in hl.tile(y.size(0)):
        columns = hl.arange(8)
        y[i, columns] = y[i, columns] + 1
        r[i] = (y[i, :] * 2).sum(-1)


# Codegen has one group of 128 threads when it writes the first sum.
ONE_GROUP_CONFIG = helion.Config(
    block_sizes=[1, 1], num_threads=[1, 1, 16, 8], reduction_loops=[16, 16]
)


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


def _batched_product(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, x: torch.Tensor, batches: int
) -> None:
    """``a @ b``, whose thread counts a config narrows."""
    for tile_b, tile_m, tile_n in hl.tile(out.shape):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(2)):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc


def _batched_product_beside_a_loop(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, x: torch.Tensor, batches: int
) -> None:
    """``a @ b`` and, in the same launch, a loop that doubles ``x``."""
    for tile_b, tile_m, tile_n in hl.tile(out.shape):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(2)):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc
    for tile_i in hl.tile(x.size(0)):
        x[tile_i] = x[tile_i] * 2


def _batched_product_of_a_tile(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, x: torch.Tensor, batches: int
) -> None:
    """``a @ b`` over a batch tile that an argument sizes."""
    for tile_b, tile_m, tile_n in hl.tile(out.shape, block_size=[batches, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(2)):
            acc = torch.addmm(
                acc, a[tile_b.begin, tile_m, tile_k], b[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc


# Each kernel, the settings of its config (none for the default one) and the
# launch block of its ordinary lowering, for a [4, 512, 256] and b [4, 256, 512].
BATCHED_PRODUCTS: dict[str, tuple[Callable[..., None], dict[str, object], object]] = {
    "narrow rows": (
        _batched_product,
        {"block_sizes": [1, 128, 32, 32], "num_threads": [0, 4, 32, 1]},
        (4, 32, 1),
    ),
    "beside a loop": (_batched_product_beside_a_loop, {}, (16, 16, 1)),
    "sized by an argument": (_batched_product_of_a_tile, {}, (16, 16, 1)),
}


def sibling_config(bound: BoundKernel, pid_type: str) -> helion.Config:
    """The column tile on 128 threads of axis 1 beside a 512-row tile there."""
    config = dict(bound.config_spec.default_config().config)
    config.update(block_sizes=[1, 128, 512], reduction_loops=[128], pid_type=pid_type)
    return helion.Config.from_dict(config)
