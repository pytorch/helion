"""Host ``torch.zeros`` outputs the kernel overwrites completely become ``torch.empty``."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.zero_fill_kernels import ZERO_FILL_KERNEL_PREFIX
from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import stage_sources
from helion.autotuner import PowerOfTwoFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends("cute")]


@pytest.fixture(scope="module", autouse=True)
def _cpu_only() -> Iterator[None]:
    with cpu_render_target(
        fake_device_sm_count=148, reduction_smem_budget_bytes=232448
    ):
        yield


def _host_code(
    fn: Callable[..., object],
    *args: object,
    backend: str = "cute",
    overrides: dict[str, object] | None = None,
    static_shapes: bool = True,
) -> str:
    kernel = helion.kernel(
        fn,
        backend=backend,
        static_shapes=static_shapes,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    bound = cpu_bind(kernel, args)
    config = bound.config_spec.default_config()
    if overrides:
        config = helion.Config(**{**config.config, **overrides})
    code = bound.to_code(config)
    # Drop the ``# src[...]`` provenance comments, which quote the original
    # ``torch.zeros`` source line.
    return "\n".join(
        line for line in code.splitlines() if not line.lstrip().startswith("#")
    )


def _row_sums(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _two_outputs_one_conditional(
    x: torch.Tensor, flag: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full = torch.zeros([x.size(0), x.size(1)], dtype=torch.float32, device=x.device)
    partial = torch.zeros([x.size(0), x.size(1)], dtype=torch.float32, device=x.device)
    scratch = x.new_zeros([x.size(0), x.size(1)], dtype=torch.float32)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        value = x[tile_m, tile_n].to(torch.float32)
        full[tile_m, tile_n] = value * 2
        scratch[tile_m, tile_n] = value
        if flag != 0.0:
            partial[tile_m, tile_n] = value
    return full, partial, scratch


def _accumulating_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] += x[tile, :].to(torch.float32).sum(-1)
    return out


def _host_read_before_launch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    other = torch.empty_like(out)
    alias = out.view(-1)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
        other[tile] = x[tile, :].to(torch.float32).amax(-1)
    return alias, other


def _metadata_read_before_launch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    other = torch.empty_like(out)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
        other[tile] = x[tile, :].to(torch.float32).amax(-1)
    return out, other


def _partial_dimension(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0) + 1], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _prefix_rows_with_host_fill(x: torch.Tensor) -> torch.Tensor:
    # grpo_loss backward: the loop covers all but the last row, which the
    # host zeroes after the kernel.
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0) - 1):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    out[-1, :] = 0
    return out


def _last_row_fill_with_ellipsis(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[-1, ...] = 0
    return out


def _last_columns_fill_with_ellipsis(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(1) + 3], dtype=torch.int32, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j].to(torch.int32)
    out[..., -3:] = 7
    return out


def _middle_dim_fill_with_a_short_index(x: torch.Tensor) -> torch.Tensor:
    b, length, v = x.shape
    out = torch.empty([b, length + 1, v], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([b, length]):
        for k in hl.tile(v):
            out[i, j, k] = x[i, j, k] * 2
    out[:, -1] = 1.5
    return out


def _prefix_rows_without_host_fill(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0) - 1):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def _prefix_rows_read_before_fill(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0) - 1):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    total = out.sum()
    out[-1, :] = 0
    return out, total


def _inner_loop_full_range(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def _inner_loop_partial_range(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(1, x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def _inner_loop_conditional(x: torch.Tensor, flag: float) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m in hl.tile(x.size(0)):
        if flag != 0.0:
            for tile_n in hl.tile(x.size(1)):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def _masked_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        value = x[tile, :].to(torch.float32).sum(-1)
        hl.store(out, [tile], value, extra_mask=value > 0)
    return out


def _split_k_workspace(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """examples/split_k_barrier: ``tmp``'s last dim is indexed by the K tile's id."""
    m, k = a.shape
    _, n = b.shape
    split_k = hl.register_tunable("split_k", PowerOfTwoFragment(16, 512, 64))
    block_k = helion.next_power_of_2(helion.cdiv(k, split_k))
    tmp = torch.zeros((m, n, split_k), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n, tile_k_outer in hl.tile(
        [m, n, k], block_size=[None, None, block_k]
    ):
        acc = hl.zeros([tile_m, tile_n], device=a.device, dtype=a.dtype)
        for tile_k_inner in hl.tile(tile_k_outer.begin, tile_k_outer.end):
            acc = torch.addmm(acc, a[tile_m, tile_k_inner], b[tile_k_inner, tile_n])
        tmp[tile_m, tile_n, tile_k_outer.id] = acc
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.sum(tmp[tile_m, tile_n, :], dim=-1)
    return out


def _store_then_load_in_one_root(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    other = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
        other[tile] = out[tile] * 2.0
    return out, other


def _split_k_workspace_read_first(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    split_k = hl.register_tunable("split_k", PowerOfTwoFragment(16, 512, 64))
    block_k = helion.next_power_of_2(helion.cdiv(k, split_k))
    tmp = torch.zeros((m, n, split_k), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.sum(tmp[tile_m, tile_n, :], dim=-1)
    hl.barrier()
    for tile_m, tile_n, tile_k_outer in hl.tile(
        [m, n, k], block_size=[None, None, block_k]
    ):
        acc = hl.zeros([tile_m, tile_n], device=a.device, dtype=a.dtype)
        for tile_k_inner in hl.tile(tile_k_outer.begin, tile_k_outer.end):
            acc = torch.addmm(acc, a[tile_m, tile_k_inner], b[tile_k_inner, tile_n])
        tmp[tile_m, tile_n, tile_k_outer.id] = acc
    return out


def _scalar_tile_end_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x, dtype=torch.int32)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m.end, tile_n.end] = 1
    return out


def _scalar_tile_begin_store(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x, dtype=torch.int32)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m.begin, tile_n.begin] = 1
    return out


def _root_begin_one(x: torch.Tensor) -> torch.Tensor:
    # The root tile indexes [1, n); the trailing host fill matches the
    # remainder pattern, so without the begin check the fill would be dropped
    # and out[0] left uninitialized.
    out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(1, x.size(0)):
        out[tile] = x[tile] * 2
    out[-1] = 0.0
    return out


def _split_k_workspace_begin(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Tile ids of a root whose K range starts at 128 begin at 128 // block_k.
    m, k = a.shape
    _, n = b.shape
    split_k = hl.register_tunable("split_k", PowerOfTwoFragment(16, 512, 64))
    block_k = helion.next_power_of_2(helion.cdiv(k, split_k))
    tmp = torch.zeros((m, n, split_k), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n, tile_k_outer in hl.tile(
        [0, 0, 128], [m, n, k], block_size=[None, None, block_k]
    ):
        acc = hl.zeros([tile_m, tile_n], device=a.device, dtype=a.dtype)
        for tile_k_inner in hl.tile(tile_k_outer.begin, tile_k_outer.end):
            acc = torch.addmm(acc, a[tile_m, tile_k_inner], b[tile_k_inner, tile_n])
        tmp[tile_m, tile_n, tile_k_outer.id] = acc
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.sum(tmp[tile_m, tile_n, :], dim=-1)
    return out


def _shared_block_two_extents(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # One registered block size drives two root loops of different extents;
    # the block then has no static size.
    block = hl.register_block_size(x.size(0))
    rows = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    cols = torch.zeros([x.size(1)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0), block_size=block):
        rows[tile] = x[tile, :].to(torch.float32).sum(-1)
    for tile in hl.tile(x.size(1), block_size=block):
        cols[tile] = x[:, tile].to(torch.float32).sum(0)
    return rows, cols


def _chained_ranges(x_offsets: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # jagged_dense_add's shape: the first ``max_nnz`` columns of each row in
    # one loop, the rest in the next.  Together they write every column.
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        max_nnz = (ends - starts).amax()
        for tile1 in hl.tile(0, max_nnz):
            out[tile0, tile1] = y[tile0, tile1] * 2
        for tile1 in hl.tile(max_nnz, y.size(1)):
            out[tile0, tile1] = y[tile0, tile1]
    return out


def _chained_ranges_three_links(
    x_offsets: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        nnz = ends - starts
        lo = nnz.amin()
        hi = nnz.amax()
        for tile1 in hl.tile(0, lo):
            out[tile0, tile1] = y[tile0, tile1] * 3
        for tile1 in hl.tile(lo, hi):
            out[tile0, tile1] = y[tile0, tile1] * 2
        for tile1 in hl.tile(hi, y.size(1)):
            out[tile0, tile1] = y[tile0, tile1]
    return out


def _chain_missing_tail(x_offsets: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Only the first ``max_nnz`` columns: the rest stays zero.
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        max_nnz = (ends - starts).amax()
        for tile1 in hl.tile(0, max_nnz):
            out[tile0, tile1] = y[tile0, tile1] * 2
    return out


def _chain_broken_link(x_offsets: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # The second loop starts at a different scalar than the first one ends.
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        nnz = ends - starts
        for tile1 in hl.tile(0, nnz.amin()):
            out[tile0, tile1] = y[tile0, tile1] * 2
        for tile1 in hl.tile(nnz.amax(), y.size(1)):
            out[tile0, tile1] = y[tile0, tile1]
    return out


def _chain_starting_at_one(x_offsets: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        max_nnz = (ends - starts).amax()
        for tile1 in hl.tile(1, max_nnz):
            out[tile0, tile1] = y[tile0, tile1] * 2
        for tile1 in hl.tile(max_nnz, y.size(1)):
            out[tile0, tile1] = y[tile0, tile1]
    return out


def _chain_in_two_dimensions(x_offsets: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # The two stores differ in both dimensions: their union misses the
    # [0, lo) x [hi, N) and [lo, R) x [0, hi) corners.
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        nnz = ends - starts
        lo = nnz.amin()
        hi = nnz.amax()
        for tile1 in hl.tile(0, lo):
            for tile2 in hl.tile(0, hi):
                out[tile0, tile1, tile2] = y[tile0, tile1, tile2] * 2
        for tile1 in hl.tile(lo, y.size(1)):
            for tile2 in hl.tile(hi, y.size(2)):
                out[tile0, tile1, tile2] = y[tile0, tile1, tile2]
    return out


def _chain_in_one_of_two_inner_dimensions(
    x_offsets: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # Same loops, but the inner dimension is written in full by both stores.
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        lo = (ends - starts).amin()
        for tile1 in hl.tile(0, lo):
            for tile2 in hl.tile(y.size(2)):
                out[tile0, tile1, tile2] = y[tile0, tile1, tile2] * 2
        for tile1 in hl.tile(lo, y.size(1)):
            for tile2 in hl.tile(y.size(2)):
                out[tile0, tile1, tile2] = y[tile0, tile1, tile2]
    return out


def _store_under_partial_loop_not_indexing_it(
    x_offsets: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The inner loop writes whole rows, but only runs while [max_nnz, N) is
    # non-empty: a row with max_nnz == N is never written.
    out = torch.zeros_like(y)
    for tile0 in hl.tile(y.size(0)):
        starts = x_offsets[tile0]
        ends = x_offsets[tile0.index + 1]
        max_nnz = (ends - starts).amax()
        for _tile1 in hl.tile(max_nnz, y.size(1)):
            for tile2 in hl.tile(y.size(1)):
                out[tile0, tile2] = y[tile0, tile2] * 2
    return out


def _store_under_an_unindexed_grid_axis(x: torch.Tensor, repeats: int) -> torch.Tensor:
    # The stores cover ``out`` whenever they run, and with ``repeats == 0``
    # the launcher starts no CTA.
    out = torch.zeros_like(x)
    for tile, _repeat in hl.tile([x.size(0), repeats]):
        out[tile] = x[tile] * 2
    return out


def _store_under_an_unindexed_inner_loop(x: torch.Tensor, repeats: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        for _repeat in hl.tile(repeats):
            out[tile] = x[tile] * 2
    return out


def _store_under_a_root_grid_stepping_forward(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for _index in hl.grid(0, 4, 2):
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * 2
    return out


def _store_under_a_root_grid_of_an_argument_step(
    x: torch.Tensor, step: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for _index in hl.grid(0, 4, step):
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * 2
    return out


def _prefix_rows_under_an_unindexed_grid_axis(
    x: torch.Tensor, repeats: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile_m, tile_n, _repeat in hl.tile([x.size(0) - 1, x.size(1), repeats]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    out[-1, :] = 0
    return out


def _phases_under_an_unindexed_grid_axis(x: torch.Tensor, repeats: int) -> torch.Tensor:
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for tile, _repeat in hl.tile([x.size(0), repeats]):
        tmp[tile] = x[tile] * 2
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile]
    return out


def _prefix_rows_loaded_before_the_host_fill(x: torch.Tensor) -> torch.Tensor:
    # The second phase loads the last row, which the host writes only after
    # the kernel.
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0) - 1):
        tmp[tile] = x[tile] * 2
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile]
    tmp[-1] = 0
    return out


def _prefix_rows_loaded_through_a_join(
    x: torch.Tensor, flag: int
) -> tuple[torch.Tensor, ...]:
    # The kernel loads the last row through ``alias``, which is ``out`` on
    # one branch: the fake tensor of the join has a storage of its own, and
    # only its origins say what it may be.
    out = torch.ones_like(x)
    if flag:
        alias = out
    else:
        alias = x
    seen = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0) - 1):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
            seen[tile_m, tile_n] = x[tile_m, tile_n] + alias[x.size(0) - 1, tile_n]
    out[-1, :] = 0
    return out, seen


def _prefix_rows_of_an_overlapping_view(x: torch.Tensor) -> torch.Tensor:
    # With strides (1, 64) the stored ``out[0, 1]`` and the remainder's
    # ``out[64, 0]`` are one address.
    buffer = torch.ones([x.size(0) + 64], dtype=x.dtype, device=x.device)
    out = buffer.as_strided((x.size(0), x.size(1)), (1, 64))
    for tile_m in hl.tile(x.size(0) - 1):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    out[-1, :] = 0
    return out


def _prefix_rows_ahead_of_an_infinite_fill(x: torch.Tensor) -> torch.Tensor:
    # ``1e309`` is infinity, a constant that reads ``inf`` in generated code.
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + 1
    out[-1, :] = 1e309
    return out


def _host_chained_ranges(x: torch.Tensor, split: int) -> torch.Tensor:
    # Host integer bounds chain the same way.
    out = torch.zeros_like(x)
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(0, split):
            out[tile0, tile1] = x[tile0, tile1] * 2
        for tile1 in hl.tile(split, x.size(1)):
            out[tile0, tile1] = x[tile0, tile1]
    return out


def _zeros_into_out(x: torch.Tensor) -> torch.Tensor:
    buffer = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device, out=buffer)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return buffer


def _row_sums_by_mode(x: torch.Tensor, mode: str) -> torch.Tensor:
    # kl_div: the output's fill sits in a branch on a ``str`` argument, which
    # keys the bound kernel by value; only the selected branch exists.
    if mode == "max":
        out = torch.zeros([x.size(0)], dtype=x.dtype, device=x.device)
    else:
        out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        if mode == "max":
            out[tile] = x[tile, :].amax(-1)
        else:
            out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _row_sums_dynamic_fill(x: torch.Tensor, flag: float) -> torch.Tensor:
    # ``flag`` is a runtime value: neither branch is selected at compile time
    # and the two bindings keep both fills.
    if flag != 0.0:
        out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    else:
        out = torch.ones([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _row_sums_by_device(x: torch.Tensor) -> torch.Tensor:
    # ``x.device.type`` is a literal at compile time but the tensor key carries
    # no device: a later call on another device would take the other branch,
    # so neither fill may go.
    if x.device.type == "cuda":
        out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    else:
        out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device) + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _row_sums_by_dtype(x: torch.Tensor) -> torch.Tensor:
    # The dtype and the static shape are part of the tensor key.
    rows = x.size(0)
    if x.dtype == torch.float16 and rows == 64:
        out = torch.zeros([rows], dtype=torch.float32, device=x.device)
    else:
        out = torch.zeros([rows], dtype=torch.float32, device=x.device) + 1
    for tile in hl.tile(rows):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _row_sums_by_is_cuda(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    else:
        out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device) + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def test_device_comparison_keeps_both_fills() -> None:
    x = torch.empty((64, 32), dtype=torch.bfloat16)
    for fn in (_row_sums_by_device, _row_sums_by_is_cuda):
        code = _host_code(fn, x)
        assert code.count("torch.zeros([x.size(0)]") == 2, code
        assert "torch.empty(" not in code


def test_keyed_dtype_and_shape_comparison_folds() -> None:
    code = _host_code(_row_sums_by_dtype, torch.empty((64, 32), dtype=torch.float16))
    assert "out = torch.empty([rows]" in code
    assert code.count("torch.zeros([rows]") == 1


def test_fill_under_a_constexpr_string_branch_is_dropped() -> None:
    x = torch.empty((64, 32), dtype=torch.bfloat16)
    code = _host_code(_row_sums_by_mode, x, "sum")
    assert "out = torch.empty([x.size(0)], dtype=torch.float32" in code
    # The untaken branch keeps its own fill; the ``if`` itself stays.
    assert "out = torch.zeros([x.size(0)], dtype=x.dtype" in code
    assert "if mode == 'max':" in code
    code = _host_code(_row_sums_by_mode, x, "max")
    assert "out = torch.empty([x.size(0)], dtype=x.dtype" in code
    assert "out = torch.zeros([x.size(0)], dtype=torch.float32" in code


def test_dynamic_branch_keeps_both_fills() -> None:
    code = _host_code(
        _row_sums_dynamic_fill, torch.empty((64, 32), dtype=torch.bfloat16), 1.0
    )
    assert "out = torch.zeros([x.size(0)]" in code
    assert "torch.empty(" not in code


def test_full_root_store_drops_the_fill() -> None:
    code = _host_code(_row_sums, torch.empty((64, 32), dtype=torch.bfloat16))
    assert "out = torch.empty([x.size(0)]" in code or "out = torch.empty([64]" in code
    assert "torch.zeros(" not in code


def test_conditional_store_and_new_zeros_pair() -> None:
    code = _host_code(
        _two_outputs_one_conditional, torch.empty((64, 32), dtype=torch.bfloat16), 1.0
    )
    assert "full = torch.empty(" in code
    assert "partial = torch.zeros(" in code
    assert "scratch = x.new_empty(" in code


@pytest.mark.parametrize(
    "fn",
    [
        _accumulating_store,
        _host_read_before_launch,
        _partial_dimension,
        _masked_store,
    ],
)
def test_unproven_fills_are_kept(fn: Callable[..., object]) -> None:
    code = _host_code(fn, torch.empty((64, 32), dtype=torch.bfloat16))
    assert "out = torch.zeros(" in code
    assert "out = torch.empty(" not in code


def test_full_range_inner_loop_drops_the_fill() -> None:
    code = _host_code(
        _inner_loop_full_range, torch.empty((64, 32), dtype=torch.bfloat16)
    )
    assert "out = torch.empty_like(x)" in code


def test_prefix_coverage_completed_by_a_host_fill() -> None:
    code = _host_code(
        _prefix_rows_with_host_fill, torch.empty((65, 32), dtype=torch.bfloat16)
    )
    assert "out = torch.empty_like(x)" in code
    # The remainder fill itself moves into the kernel (host_remainder_fills):
    # the host statement is gone and the kernel writes the last row.
    assert "out[-1, :] = 0" not in code
    assert (
        "_cute_remainder_fill(out, dim=0, remainder=1, value=0, is_float=True)" in code
    )


@pytest.mark.parametrize(
    "fn,shape,fill,call",
    [
        (
            _last_row_fill_with_ellipsis,
            (64, 128),
            "out[-1, :] = 0",
            "_cute_remainder_fill(out, dim=0, remainder=1, value=0, is_float=True)",
        ),
        (
            _last_columns_fill_with_ellipsis,
            (64, 128),
            "out[:, -3:] = 7",
            "_cute_remainder_fill(out, dim=1, remainder=3, value=7, is_float=False)",
        ),
        (
            _middle_dim_fill_with_a_short_index,
            (2, 16, 64),
            "out[:, -1, :] = 1.5",
            "_cute_remainder_fill(out, dim=1, remainder=1, value=1.5, is_float=True)",
        ),
    ],
)
def test_remainder_fill_written_with_ellipsis_or_a_short_index(
    fn: Callable[..., object], shape: tuple[int, ...], fill: str, call: str
) -> None:
    """The host passes read a subscript written as a tuple with ``...``
    written out and an entry for every dim (``fill`` is that form), so a
    fill written as a tuple with an ``...``, or without its trailing dims,
    is the kernel's as the full spelling is.  (A lone key on a tensor with
    more dims, ``out[-1] = 0``, stays as written and is PyTorch's.)"""
    code = _host_code(fn, torch.empty(shape))
    assert call in code
    assert fill not in code


@pytest.mark.parametrize(
    "fn",
    [
        _prefix_rows_without_host_fill,
        _prefix_rows_read_before_fill,
        _inner_loop_partial_range,
    ],
)
def test_incomplete_prefix_or_partial_loop_keeps_the_fill(
    fn: Callable[..., object],
) -> None:
    code = _host_code(fn, torch.empty((65, 32), dtype=torch.bfloat16))
    assert "out = torch.zeros_like(x)" in code


def test_conditional_inner_loop_keeps_the_fill() -> None:
    code = _host_code(
        _inner_loop_conditional, torch.empty((64, 32), dtype=torch.bfloat16), 1.0
    )
    assert "out = torch.zeros_like(x)" in code


def test_metadata_reads_do_not_keep_the_fill() -> None:
    code = _host_code(
        _metadata_read_before_launch, torch.empty((64, 32), dtype=torch.bfloat16)
    )
    assert "out = torch.empty(" in code
    assert "other = torch.empty_like(out)" in code


def test_triton_host_code_is_unchanged() -> None:
    code = _host_code(
        _row_sums, torch.empty((64, 32), dtype=torch.bfloat16), backend="triton"
    )
    assert "out = torch.zeros(" in code


def test_tile_id_workspace_behind_a_barrier_drops_the_fill() -> None:
    # k = 1024 with the default split_k = 64: block_k = 16, 64 K tiles cover
    # every slot of the workspace before the barrier-ordered reads.
    a = torch.empty((128, 1024), dtype=torch.float32)
    b = torch.empty((1024, 256), dtype=torch.float32)
    code = _host_code(_split_k_workspace, a, b)
    assert "tmp = torch.empty((" in code
    assert "tmp = torch.zeros(" not in code


def test_tile_id_workspace_with_unwritten_slots_keeps_the_fill() -> None:
    # k = 100: block_k = next_power_of_2(cdiv(100, 64)) = 2 gives 50 K tiles,
    # so slots [50, 64) stay zero and the second phase sums them.
    a = torch.empty((128, 100), dtype=torch.float32)
    b = torch.empty((100, 256), dtype=torch.float32)
    code = _host_code(_split_k_workspace, a, b)
    assert "tmp = torch.zeros((" in code


def test_tile_id_workspace_read_before_the_stores_keeps_the_fill() -> None:
    a = torch.empty((128, 1024), dtype=torch.float32)
    b = torch.empty((1024, 256), dtype=torch.float32)
    code = _host_code(_split_k_workspace_read_first, a, b)
    assert "tmp = torch.zeros((" in code


def test_load_in_the_storing_phase_keeps_the_fill() -> None:
    # Only a grid-wide barrier orders every store before a load; a load in the
    # same phase (here the same root) keeps the fill.
    code = _host_code(
        _store_then_load_in_one_root, torch.empty((64, 32), dtype=torch.bfloat16)
    )
    assert "out = torch.zeros(" in code


def test_tile_id_workspace_triton_host_code_is_unchanged() -> None:
    a = torch.empty((128, 1024), dtype=torch.float32)
    b = torch.empty((1024, 256), dtype=torch.float32)
    code = _host_code(_split_k_workspace, a, b, backend="triton")
    assert "tmp = torch.zeros((" in code


def test_tile_id_workspace_in_ordered_phase_launches_drops_the_fill() -> None:
    # ``pid_type="flat"`` launches the two barrier phases as separate stages
    # (materialized fission); each stage sees one root, so the wrapper's shared
    # allocation is proven against the whole kernel.
    a = torch.empty((128, 1024), dtype=torch.float32)
    b = torch.empty((1024, 256), dtype=torch.float32)
    code = _host_code(_split_k_workspace, a, b, overrides={"pid_type": "flat"})
    assert "_helion_cute_region_0_module" in code
    assert "tmp = torch.empty((" in code
    assert "tmp = torch.zeros(" not in code


@pytest.mark.parametrize(
    ("k", "allocation"),
    [(1024, "tmp = torch.empty(("), (100, "tmp = torch.zeros((")],
)
def test_ordered_phase_launches_fill_the_shared_workspace_once(
    k: int, allocation: str
) -> None:
    # ``cute_pdl`` launches a kernel's surviving zero fills as fill kernels
    # (host_zero_fill_launches).  Each ordered-phase stage is generated from
    # the whole host prelude and judges ``tmp``'s fill against its own root:
    # the summing stage only loads ``tmp``, so the fill survives there, and a
    # fill kernel launched by that stage would zero the partial products the
    # stage before it stored.  The workspace and its fill are the wrapper's:
    # ``empty`` when the K tiles cover every slot (k = 1024), the memset when
    # they do not (k = 100), and no stage fills it again.
    a = torch.empty((128, k), dtype=torch.float32)
    b = torch.empty((k, 256), dtype=torch.float32)
    code = _host_code(
        _split_k_workspace, a, b, overrides={"pid_type": "flat", "cute_pdl": True}
    )
    stages = stage_sources(code)
    assert len(stages) == 2
    # The wrapper's source holds the stage modules as literals.
    assert ZERO_FILL_KERNEL_PREFIX not in code
    assert code.count("tmp = torch.") == 1
    assert allocation in code
    for index, stage in enumerate(stages):
        definitions = {
            node.name: node
            for node in ast.parse(stage).body
            if isinstance(node, ast.FunctionDef)
        }
        host = definitions[f"_split_k_workspace__region_{index}"]
        launches = [
            ast.unparse(statement)
            for statement in host.body
            if "_launcher(" in ast.unparse(statement)
        ]
        kernel = f"_helion__split_k_workspace__region_{index}"
        assert len(launches) == 1 and launches[0].startswith(f"_launcher({kernel},")
        # Without a fill kernel ahead of it the stage's kernel waits for its
        # predecessor before anything else: no late wait below operand loads.
        assert f"{kernel}._helion_cute_use_pdl = True" in stage
        assert (
            ast.unparse(definitions[kernel].body[0])
            == "cute.arch.griddepcontrol_wait()"
        )


@pytest.mark.parametrize("fn", [_scalar_tile_end_store, _scalar_tile_begin_store])
def test_scalar_tile_begin_end_stores_keep_the_fill(fn: Callable[..., object]) -> None:
    # ``tile.end`` / ``tile.begin`` resolve to the tile's block id through
    # get_block_id but write one element each (test_misc's test_config_flatten_issue).
    code = _host_code(fn, torch.empty((64, 64), dtype=torch.float32))
    assert "out = torch.zeros_like(x, dtype=torch.int32)" in code
    assert "empty_like" not in code


def test_root_tile_with_a_nonzero_begin_keeps_the_fill() -> None:
    code = _host_code(_root_begin_one, torch.empty((64,), dtype=torch.float32))
    assert "out = torch.zeros([x.size(0)]" in code or "out = torch.zeros([64]" in code
    assert "out = torch.empty(" not in code


def test_tile_id_workspace_with_a_nonzero_begin_keeps_the_fill() -> None:
    a = torch.empty((128, 1024), dtype=torch.float32)
    b = torch.empty((1024, 256), dtype=torch.float32)
    code = _host_code(_split_k_workspace_begin, a, b)
    assert "tmp = torch.zeros((" in code


def test_block_without_a_static_size_keeps_the_fill() -> None:
    code = _host_code(
        _shared_block_two_extents, torch.empty((64, 32), dtype=torch.bfloat16)
    )
    assert "rows = torch.zeros(" in code
    assert "cols = torch.zeros(" in code
    assert "torch.empty([" not in code.replace("torch.empty([x.size(0)]", "")


def _tile_ids_under_a_begin_extent(x: torch.Tensor) -> torch.Tensor:
    # The inner loop's extent ``tile_m.begin + 32`` takes a value per row tile
    # (32, then 64), so only the second row tile writes column 1.
    out = torch.zeros((64, 2), dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(64):
        for tile_n in hl.tile(tile_m.begin + 32, block_size=32):
            out[tile_m, tile_n.id] = 1.0
    return out


def _tile_ids_under_an_end_extent(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((64, 2), dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(64):
        for tile_n in hl.tile(tile_m.end, block_size=32):
            out[tile_m, tile_n.id] = 1.0
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fn", [_tile_ids_under_a_begin_extent, _tile_ids_under_an_end_extent]
)
def test_tile_ids_over_a_per_tile_extent_keep_the_fill(
    fn: Callable[..., object],
) -> None:
    # ``tile_m.begin`` and ``tile_m.end`` name ``tile_m``'s block but are not
    # its block size: they do not take the configured size.
    code = _host_code(
        fn, torch.empty((64,), dtype=torch.float32), overrides={"block_sizes": [32]}
    )
    assert "out = torch.zeros((64, 2)" in code


def _tile_ids_of_a_derived_block(x: torch.Tensor) -> torch.Tensor:
    # ``block_size=block * 2`` over a registered block size: the config fixes
    # the tile count, here 128 // 64 = 2 tiles, one per slot of ``counts``.
    block = hl.register_block_size(1, 64)
    counts = torch.zeros([2], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0), block_size=block * 2):
        counts[tile.id] = 1.0
    return counts


@pytest.mark.cpu_only
def test_tile_ids_of_a_derived_block_size_drop_the_fill() -> None:
    # The block size ``block * 2`` resolves through the configured ``block``.
    code = _host_code(
        _tile_ids_of_a_derived_block,
        torch.empty((128,), dtype=torch.float32),
        overrides={"block_sizes": [32]},
    )
    assert "counts = torch.empty([2]" in code
    assert "counts = torch.zeros(" not in code


def test_zeros_with_an_out_keyword_keeps_the_fill() -> None:
    code = _host_code(_zeros_into_out, torch.empty((64, 32), dtype=torch.bfloat16))
    assert "out = torch.zeros([x.size(0)]" in code or "out = torch.zeros([64]" in code
    assert "out=buffer" in code
    assert "out = torch.empty(" not in code


def _jagged_args() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty(17, dtype=torch.int64), torch.empty((16, 32))


@pytest.mark.parametrize("fn", [_chained_ranges, _chained_ranges_three_links])
def test_device_loops_chaining_across_a_dimension_drop_the_fill(
    fn: Callable[..., object],
) -> None:
    code = _host_code(fn, *_jagged_args())
    assert "out = torch.empty_like(y)" in code
    assert "torch.zeros_like(" not in code


def test_chained_ranges_drop_the_fill_under_dynamic_shapes() -> None:
    kernel = helion.kernel(
        _chained_ranges,
        backend="cute",
        static_shapes=False,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    bound = cpu_bind(kernel, _jagged_args())
    code = bound.to_code(bound.config_spec.default_config())
    assert "out = torch.empty_like(y)" in code


def test_host_integer_ranges_chaining_across_a_dimension_drop_the_fill() -> None:
    code = _host_code(_host_chained_ranges, torch.empty((16, 32)), 5)
    assert "out = torch.empty_like(x)" in code


@pytest.mark.parametrize(
    "fn",
    [
        _chain_missing_tail,
        _chain_broken_link,
        _chain_starting_at_one,
        _store_under_partial_loop_not_indexing_it,
    ],
)
def test_incomplete_chains_keep_the_fill(fn: Callable[..., object]) -> None:
    code = _host_code(fn, *_jagged_args())
    assert "out = torch.zeros_like(y)" in code


def test_stores_chaining_in_two_dimensions_keep_the_fill() -> None:
    offsets, _y = _jagged_args()
    y = torch.empty((16, 32, 8))
    code = _host_code(_chain_in_two_dimensions, offsets, y)
    assert "out = torch.zeros_like(y)" in code
    code = _host_code(_chain_in_one_of_two_inner_dimensions, offsets, y)
    assert "out = torch.empty_like(y)" in code


@pytest.mark.parametrize(
    "fn",
    [_store_under_an_unindexed_grid_axis, _store_under_an_unindexed_inner_loop],
)
def test_store_under_a_loop_of_an_argument_extent_keeps_the_fill(
    fn: Callable[..., object],
) -> None:
    # ``repeats`` is an ``int`` argument.  At 0 the grid has no CTA (or the
    # inner loop no tile) and nothing is stored: the zeros are the result.
    code = _host_code(fn, torch.empty(64), 3)
    assert "out = torch.zeros_like(x)" in code


@pytest.mark.parametrize(
    ("fn", "arguments"),
    [
        (_store_under_a_root_grid_stepping_forward, ()),
        (_store_under_a_root_grid_of_an_argument_step, (2,)),
    ],
)
def test_store_under_a_stepped_root_grid_it_does_not_index(
    fn: Callable[..., object], arguments: tuple[int, ...]
) -> None:
    # A root counts as running a tile only when it starts at 0 with a step
    # of 1 (``_block_runs_a_tile``): a literal step of 2 over ``[0, 4)`` is
    # not counted, and an ``int`` argument may be negative.
    code = _host_code(fn, torch.empty(64), *arguments)
    assert "out = torch.zeros_like(x)" in code


def test_prefix_rows_under_a_grid_that_may_be_empty_keep_both_fills() -> None:
    # Neither proof holds for a store that may not run: the zeros stay, and
    # the host keeps the fill of the last row (host_remainder_fills).
    code = _host_code(
        _prefix_rows_under_an_unindexed_grid_axis, torch.empty((65, 32)), 3
    )
    assert "out = torch.zeros_like(x)" in code
    assert "out[-1, :] = 0" in code
    assert "_cute_remainder_fill(" not in code


def test_ordered_phase_launches_keep_the_fill_of_a_phase_that_may_not_run() -> None:
    # No stage of a ``cute_pdl`` bundle fills the shared workspace, so the
    # wrapper's proof decides alone.  With ``repeats == 0`` the storing phase
    # launches no CTA and the loading phase reads the zeros.
    code = _host_code(
        _phases_under_an_unindexed_grid_axis,
        torch.empty(64),
        3,
        overrides={"pid_type": "flat", "cute_pdl": True},
    )
    assert len(stage_sources(code)) == 2
    assert ZERO_FILL_KERNEL_PREFIX not in code
    assert code.count("tmp = torch.") == 1
    assert "tmp = torch.zeros_like(x)" in code


def test_prefix_rows_loaded_by_a_later_phase_keep_the_fill() -> None:
    # The barrier orders the stores of the first rows before the loads, but
    # the host fills the last row after the kernel: the second phase reads
    # the factory's zeros there.
    code = _host_code(_prefix_rows_loaded_before_the_host_fill, torch.empty(65))
    assert "tmp = torch.zeros_like(x)" in code
    assert "tmp[-1] = 0" in code


@pytest.mark.parametrize(
    ("rows", "static_shapes"),
    [(1, True), (65, False)],
    ids=["no row to store", "a dynamic row count"],
)
def test_host_keeps_the_remainder_fill_of_a_launch_that_may_be_empty(
    rows: int, static_shapes: bool
) -> None:
    # A grid without a tile launches no CTA, and a fill moved into the kernel
    # would not run: for an ``x`` of one row the host's fill is the only
    # write of ``out``, and a dynamic row count is a symbol also where it is
    # 1.  The zeros still go: the stores and the host's fill cover ``out``.
    code = _host_code(
        _prefix_rows_with_host_fill,
        torch.empty((rows, 32)),
        static_shapes=static_shapes,
    )
    assert "out = torch.empty_like(x)" in code
    assert "out[-1, :] = 0" in code
    assert "_cute_remainder_fill(" not in code


@pytest.mark.parametrize(
    ("fn", "arguments"),
    [
        (_prefix_rows_loaded_through_a_join, (torch.empty((65, 32)), 1)),
        (_prefix_rows_of_an_overlapping_view, (torch.empty((65, 2)),)),
    ],
)
def test_host_keeps_the_remainder_fill_of_rows_reached_otherwise(
    fn: Callable[..., object], arguments: tuple[object, ...]
) -> None:
    # A fill moved into the kernel runs beside what the kernel does: a load
    # of the last row through a name that one branch binds to ``out``, and a
    # store to an address the remainder shares in a view the wrapper lays
    # out over itself.
    code = _host_code(fn, *arguments)
    assert "out[-1, :] = 0" in code
    assert "_cute_remainder_fill(" not in code


def test_host_keeps_an_infinite_remainder_fill() -> None:
    # The device call spells the fill value as its literal, and infinity has
    # none: ``value=inf`` names nothing in the generated module.
    code = _host_code(_prefix_rows_ahead_of_an_infinite_fill, torch.empty((64, 32)))
    assert "out[-1, :] = 1e309" in code
    assert "_cute_remainder_fill(" not in code


def test_chained_ranges_triton_host_code_is_unchanged() -> None:
    code = _host_code(_chained_ranges, *_jagged_args(), backend="triton")
    assert "out = torch.zeros_like(y)" in code


def _store_not_indexing_a_grid_axis(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(1)], dtype=torch.float32, device=x.device)
    for tile0, tile1 in hl.tile([x.size(0), x.size(1)]):
        out[tile1] = x[tile0, tile1].to(torch.float32).sum(0)
    return out


@pytest.mark.parametrize(
    ("rows", "static_shapes", "factory"),
    [
        (4, True, "torch.empty("),
        # No row, no program: nothing stores, and the zeros are the result.
        (0, True, "torch.zeros("),
        # A binding with dynamic shapes serves an input without rows too.
        (4, False, "torch.zeros("),
    ],
)
def test_a_store_not_indexing_a_grid_axis_needs_the_axis_to_have_a_tile(
    rows: int, static_shapes: bool, factory: str
) -> None:
    kernel = helion.kernel(
        _store_not_indexing_a_grid_axis,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    bound = cpu_bind(kernel, (torch.empty((rows, 64), dtype=torch.bfloat16),))
    code = bound.to_code(bound.config_spec.default_config())
    host = [line for line in code.splitlines() if line.lstrip().startswith("out = ")]
    assert len(host) == 1
    assert factory in host[0]


def _inner_store_under_a_grid_without_programs(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(1)], dtype=x.dtype, device=x.device)
    for _g in hl.grid(0, 1, -1):
        for tile in hl.tile(x.size(1)):
            out[tile] = x[0, tile]
    return out


def _inner_store_under_a_begin_at_its_end(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(1)], dtype=x.dtype, device=x.device)
    for _tile in hl.tile(1, x.size(0)):
        for tile in hl.tile(x.size(1)):
            out[tile] = x[0, tile]
    return out


@pytest.mark.parametrize(
    "fn",
    [_inner_store_under_a_grid_without_programs, _inner_store_under_a_begin_at_its_end],
)
def test_a_store_under_a_root_that_may_run_no_program_keeps_the_fill(
    fn: Callable[..., object],
) -> None:
    # A step of -1 from 0 to 1, a begin of 1 for one row: neither root
    # launches a program, and the zeros are the result.
    code = _host_code(fn, torch.empty((1, 64), dtype=torch.bfloat16))
    assert "out = torch.zeros(" in code
