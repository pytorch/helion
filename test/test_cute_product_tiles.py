"""The tiles that a product has before it is tuned: fp32 operands of any size, 16-bit
ones with a short K, with fewer columns than a multiplication takes, or with rows that
are not whole cache lines."""

from __future__ import annotations

import ast
import contextlib
import functools
import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import default_cute_mma_support
from helion._testing import patch_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@contextlib.contextmanager
def _gb300() -> Iterator[None]:
    """A GB300 without a GPU, whose tensor cores multiply fp32 operands too."""
    with (
        gb300_target(),
        patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)),
        patch_target_facts(num_sm=152),
        forbid_cuda_work(),
    ):
        yield


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _product(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_over_heads(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for head in hl.grid(x.size(1)):
            for tile_k in hl.tile(x.size(2)):
                acc = torch.addmm(acc, x[tile_m, head, tile_k], w[head, tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_product(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            inside = (tile_n.index < w.size(0))[:, None]
            columns = hl.load(w, [tile_n, tile_k], extra_mask=inside)
            acc = torch.addmm(acc, x[tile_m, tile_k], columns.T)
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _product_in_sixteens(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    depth = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=depth):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(
    backend="cute", static_shapes=True, dot_precision="tf32", autotune_effort="none"
)
def _product_of_sixteen_columns(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = y.size()
    width = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, width]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    dot_precision="tf32",
    autotune_effort="none",
    autotune_force_persistent=True,
)
def _persistent_product(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    autotune_force_persistent=True,
)
def _persistent_product_with_a_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n]).to(out.dtype)


_persistent_product_without_copies = helion.kernel(
    _persistent_product.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    autotune_force_persistent=True,
    cute_stage_unaligned_operands=False,
)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    autotune_force_persistent=True,
)
def _persistent_product_in_sixty_fours(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = y.size()
    depth = hl.register_block_size(64, 64)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=depth):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_of_columns(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, width: int
) -> None:
    m, k = x.size()
    _, n = y.size()
    columns = hl.register_block_size(width, width)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, columns]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_of_four_columns(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = y.size()
    width = hl.register_block_size(4, 4)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, width]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_from_the_second_column(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([0, 1], [m, n + 1]):
        if tile_n.begin + 8 <= n:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_product(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    b, m, n = out.shape
    k = x.size(2)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, x[tile_b, tile_m, tile_k], y[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_product(
    x: torch.Tensor, y: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> None:
    """``y`` by columns, and a scale for each of them."""
    k = x.size(1)
    for tile_m, tile_n in hl.tile(out.shape):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = (acc * scales[tile_n]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batch_with_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    """A bias for each column of each matrix."""
    k = x.size(2)
    for tile_b, tile_m, tile_n in hl.tile(out.shape, block_size=[1, None, None]):
        b = tile_b.begin
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[b, tile_m, tile_k], y[b, tile_k, tile_n])
        out[b, tile_m, tile_n] = (acc + bias[b, tile_n]).to(out.dtype)


def _bound(
    dtype: torch.dtype,
    m: int,
    n: int,
    k: int,
    kernel: object = _product,
    by_columns: bool | None = None,
    out_dtype: torch.dtype | None = None,
) -> BoundKernel:
    # (Where rows of more than 8 columns are no whole number of 16 bytes, the columns of y
    # are stored one after another, like a Linear's weight.)
    if by_columns is None:
        by_columns = n > 8 and n * dtype.itemsize % 16 != 0
    y = (
        torch.empty(n, k, dtype=dtype).T
        if by_columns
        else torch.empty(k, n, dtype=dtype)
    )
    with _gb300():
        return kernel._bind_isolated(  # pyrefly: ignore[missing-attribute]
            (
                torch.empty(m, k, dtype=dtype),
                y,
                torch.empty(m, n, dtype=out_dtype or dtype),
            )
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _merged_heads(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The heads of a position side by side, times ``w.T``."""
    batch, heads, m, width = x.size()
    n = w.size(0)
    heads = hl.specialize(heads)
    columns = w.view(n, heads, width)
    out = torch.empty([batch, m, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for head in hl.grid(heads):
            for tile_k in hl.tile(width):
                left = x[tile_b.begin, head, tile_m, tile_k]
                acc = torch.addmm(acc, left, columns[tile_n, head, tile_k].T)
        out[tile_b.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_a_k_tile_lies_within_a_head() -> None:
    """The tensor cores take 32 of the 96 elements of a head at a time. With the K tile of
    128 that a long K has elsewhere the product is no longer theirs, and takes 133 us
    instead of 3.4."""
    x = torch.empty(2, 4, 256, 96, dtype=torch.bfloat16)
    with _gb300():
        args = x, torch.empty(256, 384, dtype=torch.bfloat16)
        bound = _merged_heads._bind_isolated(args)
        config = bound._unsearched_default_config().config
        assert config["block_sizes"] == [64, 16, 32]
        assert config["pid_type"] == "persistent_interleaved"
        assert "'lhs_hier_k_view':" in bound.to_code()


# M x N x K, then the tile (CTAs, rows, columns, steps of K, pairs that share their
# loads) and its ring of operands. One case for each way that a kind of operands and the
# sizes limit a CTA: whole pairs, pairs that take one tile each,
# one CTA for a small grid, pairs that clip the last tiles, loads that two pairs share,
# stores that take longer than the loop, columns that fill a part of one tile, and rows
# that every CTA loads.
@pytest.mark.parametrize(
    ("dtype", "sizes", "tile", "ring"),
    [
        (torch.float32, (4096, 4096, 4096), (2, 256, 256, 32, 1), 6),
        (torch.float32, (1024, 1024, 1024), (2, 256, 64, 32, 1), 9),
        (torch.float32, (512, 512, 512), (1, 64, 32, 32, 1), 12),
        (torch.float32, (1000, 1000, 1000), (2, 256, 64, 32, 2), 9),
        (torch.float32, (65536, 10, 256), (1, 128, 32, 32, 1), 9),
        (torch.float32, (4096, 4096, 16), (2, 256, 128, 16, 1), 12),
        (torch.float32, (3000, 300, 24), (2, 256, 64, 16, 1), 2),
        (torch.bfloat16, (4096, 4096, 16), (1, 128, 128, 16, 1), 12),
        (torch.bfloat16, (3000, 5000, 32), (1, 128, 256, 32, 1), 8),
        (torch.bfloat16, (4096, 4096, 48), (2, 256, 128, 16, 1), 12),
        (torch.bfloat16, (16384, 4, 1024), (1, 64, 8, 128, 1), 11),
        (torch.bfloat16, (16384, 8, 1024), (1, 64, 8, 128, 1), 11),
        (torch.bfloat16, (32, 8192, 1000), (1, 64, 128, 128, 1), 4),
        (torch.bfloat16, (200, 200, 100), (1, 64, 16, 64, 1), 2),
        (torch.bfloat16, (1000, 1000, 1000), (2, 128, 128, 64, 2), 12),
        (torch.bfloat16, (30000, 200, 504), (2, 256, 256, 64, 1), 6),
    ],
    ids=str,
)
def test_an_untuned_product_has_the_fastest_measured_tile(
    dtype: torch.dtype,
    sizes: tuple[int, int, int],
    tile: tuple[int, int, int, int, int],
    ring: int,
) -> None:
    bound = _bound(dtype, *sizes)
    config = bound.config_spec.default_config()
    values = config.config
    assert (
        values["tcgen05_cluster_m"],
        *values["block_sizes"],
        values["tcgen05_cluster_n"],
    ) == tile
    assert values["pid_type"].startswith("persistent")
    assert values["tcgen05_ab_stages"] == ring
    with _gb300():
        source = bound.to_code(config)
    assert "cute.gemm(tiled_mma" in source
    # No launch is refused for its number of tiles.
    assert "_helion_tcgen05_persistent_total_tiles" not in source


# The tile (rows, columns, steps of K) and the CTAs that take a part of K each.  (21
# cases: for both types of operands the two sides of each limit, which are two steps of K
# for every CTA, clusters that all run at once, a pair that is as fast alone, 4 rows that
# all tiles load, a tile that is half empty, and rows or columns that are better computed in
# the transposed product.)
@pytest.mark.parametrize(
    ("dtype", "sizes", "tile", "splits"),
    [
        (torch.float32, (64, 64, 256), (64, 32, 32), 1),
        (torch.float32, (64, 64, 512), (64, 32, 32), 8),
        (torch.float32, (64, 64, 4096), (64, 32, 32), 16),
        (torch.float32, (512, 512, 4096), (128, 64, 32), 4),
        (torch.float32, (1024, 1024, 1024), (256, 64, 32), 1),
        (torch.float32, (1024, 1024, 4096), (128, 128, 32), 2),
        (torch.float32, (2048, 8, 4096), (64, 32, 32), 4),
        (torch.float32, (4, 1000, 4096), (64, 64, 32), 4),
        (torch.float32, (5, 1000, 4096), (64, 32, 32), 4),
        (torch.float32, (32, 8192, 4096), (64, 64, 64), 1),
        (torch.bfloat16, (64, 64, 64), (64, 16, 64), 1),
        (torch.bfloat16, (64, 64, 256), (64, 8, 64), 2),
        (torch.bfloat16, (64, 64, 4096), (64, 16, 64), 16),
        (torch.bfloat16, (512, 512, 4096), (128, 64, 64), 4),
        (torch.bfloat16, (1024, 1024, 4096), (128, 128, 64), 1),
        (torch.bfloat16, (2048, 8, 4096), (64, 8, 64), 4),
        (torch.bfloat16, (8192, 8, 4096), (64, 8, 128), 1),
        (torch.bfloat16, (8192, 32, 4096), (64, 32, 128), 1),
        (torch.bfloat16, (8192, 48, 4096), (128, 64, 64), 2),
        (torch.bfloat16, (100, 60, 4160), (64, 16, 64), 8),
        (torch.bfloat16, (32, 4096, 4096), (16, 64, 128), 1),
    ],
    ids=str,
)
def test_clusters_share_the_k_of_few_tiles(
    dtype: torch.dtype,
    sizes: tuple[int, int, int],
    tile: tuple[int, int, int],
    splits: int,
) -> None:
    bound = _bound(dtype, *sizes)
    config = bound.config_spec.default_config()
    values = config.config
    assert tuple(values["block_sizes"]) == tile
    assert values.get("tcgen05_split_k", 1) == splits
    assert (values.get("tcgen05_split_k_cluster") is True) == (splits > 1)
    with _gb300():
        source = bound.to_code(config)
    assert f"_helion_cute_cluster_shape = (1, {splits}, 1)" in source or splits == 1


#: An uneven number of tiles with a partial one, copied rows of 5 columns, a part of a tile
#: in both directions, and 5 rows that all tiles load.
_FEW_TILES = [(60, 60, 4100), (33, 5, 700), (130, 304, 2000), (5, 1000, 1024)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
def test_the_products_checked_on_a_device_split_k(dtype: torch.dtype) -> None:
    for sizes in _FEW_TILES:
        bound = _bound(dtype, *sizes, by_columns=False, out_dtype=torch.float32)
        config = bound.config_spec.default_config()
        assert config.config["tcgen05_split_k_cluster"] is True, sizes


def test_clusters_leave_a_faster_tile_of_another_rule() -> None:
    # One row of x by a weight, computed transposed: ``out.T = w @ x.T``. For a single
    # column that TMA stores, ``cute_product_tile`` has no tile with all of K.
    x = torch.empty(1, 4096, dtype=torch.bfloat16)
    for rows, tile, splits in ((8192, [64, 8, 128], 1), (1024, [64, 8, 64], 4)):
        w = torch.empty(rows, 4096, dtype=torch.bfloat16)
        out = torch.empty(1, rows, dtype=torch.bfloat16)
        with _gb300():
            bound = plain_mm_into._bind_isolated((w, x.T, out.T))
            values = bound.config_spec.default_config().config
        assert values["block_sizes"] == tile, rows
        assert values.get("tcgen05_split_k", 1) == splits, rows


@pytest.mark.parametrize(
    ("dtype", "sizes", "pairs", "rows"),
    [
        # An A of 32 MB, which the cache holds, one of 64 MB that takes longer to multiply
        # than to load again, and then three that do not.
        (torch.float32, (4096, 16384, 2048), 1, 1),
        (torch.float32, (4096, 4096, 4096), 1, 1),
        (torch.float32, (16384, 4096, 2048), 1, 4),
        (torch.float32, (16384, 16384, 1024), 1, 16),
        (torch.float32, (26624, 1024, 2048), 1, 2),
        (torch.bfloat16, (6000, 6000, 1000), 2, 1),
        (torch.bfloat16, (50000, 1000, 512), 2, 2),
    ],
    ids=str,
)
def test_a_large_product_launches_the_clusters_that_run_together(
    dtype: torch.dtype, sizes: tuple[int, int, int], pairs: int, rows: int
) -> None:
    """More clusters than that leave some for a second round, each with its own part of the
    tiles.  And where the cache does not hold A, or the clusters do not reach its last rows
    at once, they compute a few rows of tiles at a time (``_rows_together``)."""
    bound = _bound(dtype, *sizes)
    config = bound.config_spec.default_config()
    values = config.config
    assert (values["tcgen05_cluster_m"], values["tcgen05_cluster_n"]) == (2, pairs)
    assert values["l2_groupings"] == [rows]
    with _gb300():
        (launch,) = (
            line for line in bound.to_code(config).splitlines() if "_launcher(" in line
        )
    assert ("_MAX_ACTIVE_CLUSTERS" in launch) == (pairs == 2)


@pytest.mark.parametrize(
    ("dtype", "sizes", "tile", "ring"),
    [
        (torch.float32, (500000, 42, 256), [128, 64, 32], 7),
        (torch.float32, (8192, 30, 4096), [64, 32, 32], 12),
        (torch.bfloat16, (4096, 1001, 16), [128, 128, 16], 12),
        (torch.bfloat16, (10000, 99, 1000), [128, 128, 64], 5),
    ],
    ids=str,
)
def test_a_ring_leaves_room_for_rows_that_threads_store(
    dtype: torch.dtype, sizes: tuple[int, int, int], tile: list[int], ring: int
) -> None:
    # Rows that are no whole number of 16 bytes: threads store them from a copy of the
    # tile, which shared memory holds beside the ring.
    bound = _bound(dtype, *sizes)
    config = bound.config_spec.default_config()
    assert config.config["block_sizes"] == tile
    assert config.config["tcgen05_ab_stages"] == ring
    assert config.config["pid_type"].startswith("persistent")
    with _gb300():
        assert "tcgen05_staged_tile" in bound.to_code(config)


def test_threads_that_store_a_partial_tile_leave_the_tensor_memory_free() -> None:
    # The only tile is a part of one: its rows are 16 bytes apart, and 8 bytes long. TMA
    # would store a whole tile, and free the memory with it.
    out = torch.empty(64, 8, dtype=torch.bfloat16)[:, :4]
    x, y = (torch.empty(size, dtype=out.dtype) for size in ((64, 333), (333, 4)))
    with _gb300():
        bound = _product._bind_isolated((x, y, out))
        spec = bound.config_spec
        values = {
            **spec.autotune_reference_config().config,
            "block_sizes": [128, 32, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_prologue_precopy": True,
        }
        config = spec.normalized_config(values)
        tree = ast.parse(bound.to_code(config))
    (store,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "tcgen05_full_tile"
    )
    frees = "tcgen05_tmem_allocator.free("
    assert frees in ast.unparse(tree)
    assert frees not in ast.unparse(store)


def test_whole_cache_lines_and_narrow_outputs_keep_the_tuned_tiles() -> None:
    # 16-bit operands: the tiles of ``cute_product_tile`` are more seeds for the search.
    for sizes, tile in (
        ((1024, 1024, 1024), [128, 128, 64]),
        ((8192, 16, 4096), [64, 16, 128]),
    ):
        spec = _bound(torch.bfloat16, *sizes).config_spec
        assert spec.default_config().config["block_sizes"] == tile, sizes
        tiles = [seed.config["block_sizes"] for seed in spec.compiler_seed_configs]
        assert len({tuple(tile) for tile in tiles}) > 1, sizes


# Operands in whole cache lines, y by columns.  Without a tile of its own (256 x 256, or
# 128 x 128) such a product launched a CTA for each 64 x 64 of its output.
@pytest.mark.parametrize(
    ("sizes", "tile", "ring"),
    [
        # Rows that fill no tile: pairs that clip the last ones, and take 128 steps of K at
        # a time where the tile is the smallest.
        ((1000, 1000, 1024), (2, 128, 128, 64, 1), 12),
        ((500, 1000, 2048), (2, 128, 64, 128, 1), 8),
        ((960, 1984, 1280), (2, 256, 128, 64, 1), 8),
        # Too few columns for a pair on a quarter of the SMs, and one CTA where a pair would
        # take as long.
        ((704, 384, 512), (1, 64, 32, 64, 1), 8),
        ((320, 1664, 64), (1, 64, 64, 64, 1), 2),
    ],
    ids=str,
)
def test_a_product_without_a_tile_of_its_own_runs_persistent_tiles(
    sizes: tuple[int, int, int], tile: tuple[int, int, int, int, int], ring: int
) -> None:
    bound = _bound(torch.bfloat16, *sizes, by_columns=True)
    config = bound.config_spec.default_config()
    values = config.config
    assert (
        values["tcgen05_cluster_m"],
        *values["block_sizes"],
        values["tcgen05_cluster_n"],
    ) == tile
    assert values["pid_type"].startswith("persistent")
    assert values["tcgen05_ab_stages"] == ring
    with _gb300():
        assert "cute.gemm(tiled_mma" in bound.to_code(config)


def test_another_persistent_default_stays_for_large_products_and_for_its_tile() -> None:
    """The defaults of ``cute_tcgen05_default`` come with options that were timed with
    their tiles: one of them is replaced where another tile is faster."""
    for sizes, tile, ring in (
        # Its tile of 128 x 128 for one CTA takes 1.8x as long.
        ((2432, 1024, 512), (2, 128, 256, 64), 8),
        # Its tile is the fastest one, with a ring of 7 that this rule would give 6.
        ((1000, 3136, 512), (2, 256, 256, 64), 7),
        # A tile of 256 x 256 would be the first one here.
        ((11776, 512, 128), (2, 256, 128, 64), 8),
    ):
        spec = _bound(torch.bfloat16, *sizes, by_columns=True).config_spec
        values = spec.default_config().config
        assert (values["tcgen05_cluster_m"], *values["block_sizes"]) == tile, sizes
        assert values["tcgen05_ab_stages"] == ring, sizes
        assert values["pid_type"].startswith("persistent"), sizes


def test_a_scaled_product_starts_from_a_tile_for_the_tensor_cores() -> None:
    """At sizes that no tile divides its default was the base one, 128 x 16 x 16."""
    m, n, k = 1000, 1000, 1024
    x, y = (torch.empty(rows, k, dtype=torch.bfloat16) for rows in (m, n))
    with _gb300():
        bound = _scaled_product._bind_isolated(
            (x, y, torch.empty(n), torch.empty(m, n, dtype=torch.bfloat16))
        )
        config = bound.config_spec.default_config()
        assert config.config["block_sizes"] == [128, 64, 64]
        assert config.config["tcgen05_ab_stages"] == 8
        assert "cute.gemm(tiled_mma" in bound.to_code(config)


def test_a_few_rows_are_columns_of_the_transposed_product() -> None:
    """Tiles of 64 columns of B by 8, 16 or 32 rows of A: as few rows as leave no more
    tiles than SMs, or all rows where the columns alone fill them.  (No tile of the
    transposed product has a part of a step of K.)"""
    for m, n, k, tile in (
        (1, 4096, 4096, [8, 64, 128]),
        (32, 1024, 4096, [8, 64, 128]),
        (32, 4096, 4096, [16, 64, 128]),
        (63, 4096, 4096, [32, 64, 128]),
        (16, 32000, 4096, [16, 64, 128]),
        (2, 2048, 4288, [8, 64, 64]),
    ):
        x, y = (torch.empty(rows, k, dtype=torch.bfloat16) for rows in (m, n))
        with _gb300():
            bound = _scaled_product._bind_isolated(
                (x, y, torch.empty(n), torch.empty(m, n, dtype=torch.bfloat16))
            )
            config = bound.config_spec.default_config()
            assert config.config["block_sizes"] == tile, (m, n)
            assert config.config["tcgen05_swap_ab"] is True, (m, n)
            assert "cute.gemm(tiled_mma" in bound.to_code(config)


def test_pairs_of_ctas_bring_the_schedules_that_a_few_rows_lack() -> None:
    """A few rows are columns of the transposed product, which has no persistent tile of one
    CTA as 8440 is no multiple of 64.  The pairs clip its tiles, and it could not be bound
    while they had no schedule either."""
    for m, k, tile, ctas in ((8, 48, [8, 64, 32], 1), (40, 16, [64, 256, 16], 2)):
        bound = _bound(torch.bfloat16, m, 8440, k, by_columns=True)
        with _gb300():
            config = bound.config_spec.default_config()
            assert config.config["block_sizes"] == tile, m
            assert config.config["tcgen05_cluster_m"] == ctas, m
            assert "cute.gemm(tiled_mma" in bound.to_code(config)


@pytest.mark.parametrize("by_columns", [False, True])
def test_a_config_keeps_the_tiles_of_a_small_matrix(by_columns: bool) -> None:
    """The default has the tensor cores for these 32 rows, in a tile that rows of zeros
    fill, and so has a search.  A tile of 8 x 4 is one for the universal MMA: as one of 64 x
    8 it had 32 bytes in each row of a K-major B, which CuTe cannot load."""
    bound = _bound(torch.bfloat16, 32, 64, 64, by_columns=by_columns)
    tensor_cores, warp = "make_trivial_tiled_mma(", "cute.nvgpu.warp.MmaF16BF16Op("
    tiles = [
        (tensor_cores, bound.config_spec.default_config()),
        ("cute.nvgpu.MmaUniversalOp(", helion.Config(block_sizes=[8, 4, 16])),
        (warp, helion.Config(block_sizes=[16, 8, 16])),
        # (With B by columns, one of 64 x 8 x 16 has such rows itself.)
        (warp if by_columns else tensor_cores, helion.Config(block_sizes=[64, 8, 16])),
        (tensor_cores, helion.Config(block_sizes=[64, 8, 32])),
    ]
    with _gb300():
        for operation, config in tiles:
            assert operation in bound.to_code(config), config
        # (A setting that asks for the tensor cores gives such a tile plain loops.)
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}):
            code = bound.to_code(helion.Config(block_sizes=[64, 8, 16]))
    assert (tensor_cores in code) == (not by_columns)


def test_a_product_that_starts_inside_a_tile_keeps_its_lowering() -> None:
    """Few rows moved to the tensor cores, whose pipeline reads the tile of B with the index
    of the loop over the length of a tile: from the second column on it would read the first
    one."""
    bound = _bound(
        torch.bfloat16, 32, 64, 64, _product_from_the_second_column, by_columns=False
    )
    configs = [helion.Config(block_sizes=[64, 8, depth]) for depth in (16, 32)]
    with _gb300():
        for config in (bound.config_spec.default_config(), *configs):
            assert "make_trivial_tiled_mma(" not in bound.to_code(config), config


def test_the_only_row_of_a_wider_matrix_is_copied() -> None:
    """TMA has a stride for this row too, 502 bytes here, which is no multiple of 16."""
    x = torch.empty(4, 251, dtype=torch.bfloat16)[:1, :250]
    y = torch.empty(250, 256, dtype=torch.bfloat16)
    with _gb300():
        bound = _product._bind_isolated((x, y, torch.empty(1, 256)))
        state = bound.config_spec._cute_tcgen05_config
        assert [tuple(copy.sizes) for copy in state.precopies] == [(1, 250)]
        code = bound.to_code(bound.config_spec.default_config())
    assert "make_trivial_tiled_mma(" in code


def test_no_tile_is_deeper_than_k() -> None:
    # 3000 x 300: K = 24 is a step of 16 and a part of one. A CTA is launched for each
    # tile where K does not fill the smallest step.
    for k, tile, pid_type in (
        (24, [256, 64, 16], "persistent"),
        (8, [64, 128, 16], "flat"),
    ):
        bound = _bound(torch.float32, 3000, 300, k)
        config = bound.config_spec.default_config()
        assert config.config["block_sizes"] == tile, k
        assert config.config["pid_type"].startswith(pid_type), k
        with _gb300():
            assert "cutlass.TFloat32" in bound.to_code(config)


def test_a_registered_range_keeps_the_tiles_outside_it_out() -> None:
    spec = _bound(torch.float32, 1024, 1024, 1024, _product_in_sixteens).config_spec
    configs = [spec.default_config(), *spec.compiler_seed_configs]
    # (The registered block comes first: K, M, N.)
    assert {config.config["block_sizes"][0] for config in configs} == {16}


def test_a_search_of_a_small_product_stays_in_a_registered_range() -> None:
    # (32 rows moved to the tensor cores, whose tiles have 32 columns of fp32 and more, and
    # 8 of 16 bits.)
    for dtype, kernel, width in (
        (torch.float32, _product_of_sixteen_columns, 16),
        (torch.bfloat16, _product_of_four_columns, 4),
    ):
        spec = _bound(dtype, 32, 64, 64, kernel).config_spec
        columns = spec.block_sizes[0]
        low = max(columns.min_size, columns.autotuner_min)
        assert (columns.max_size, low) == (width, width)
        with _gb300():
            generator = ConfigGeneration(spec)
            configs = [generator.random_config() for _ in range(20)]
        assert {config.config["block_sizes"][0] for config in configs} == {width}


def test_a_swapped_sample_stays_in_a_registered_range() -> None:
    # (The tiles of ``B.T @ A.T`` have 64 columns and more, and a K of 64 and more.)
    for kernel, size, swapped in (
        (_product_of_columns, 8, False),
        (_product_of_columns, 64, True),
        (_product_in_sixteens, 16, False),
    ):
        with _gb300():
            tensors = [
                torch.empty(shape, dtype=torch.bfloat16)
                for shape in ((32, 2048), (2048, 4096), (32, 4096))
            ]
            sizes = [size] if kernel is _product_of_columns else []
            spec = kernel._bind_isolated((*tensors, *sizes)).config_spec
            generator = ConfigGeneration(spec)
            sample = {
                **spec.autotune_reference_config().config,
                "tcgen05_swap_ab": True,
            }
            flat = generator.flatten(helion.Config.from_dict(sample))
            config = generator.unflatten(flat).config
        # (The registered block comes first.)
        assert config["block_sizes"][0] == size
        assert config["tcgen05_swap_ab"] is swapped


def test_a_product_that_has_to_stay_persistent_gets_no_launch_for_each_tile() -> None:
    # (``test_no_tile_is_deeper_than_k`` has such a launch as the default for K = 8.)
    for k in (8, 24):
        spec = _bound(torch.float32, 3000, 300, k, _persistent_product).config_spec
        with _gb300():
            configs = [spec.default_config(), *spec.compiler_seed_configs]
        for config in configs:
            assert config.config.get("pid_type") in spec.allowed_pid_types, k

    # A tile beside a bias had one where K ends within it.
    tensors = [torch.empty(s, dtype=torch.bfloat16) for s in ((25088, 40), (40, 240))]
    bias, out = (torch.empty(s, dtype=torch.bfloat16) for s in ((240,), (25088, 240)))
    with _gb300():
        spec = _persistent_product_with_a_bias._bind_isolated(
            (*tensors, bias, out)
        ).config_spec
        for config in (spec.default_config(), *spec.compiler_seed_configs):
            assert config.config.get("pid_type") in spec.allowed_pid_types

        # TMA cannot load the rows of x, and a persistent CTA loads whole tiles without it.
        x = torch.empty(256, 257, dtype=torch.bfloat16)[:, :256]
        y, out = (torch.empty(256, 256, dtype=torch.bfloat16) for _ in range(2))
        spec = _persistent_product_without_copies._bind_isolated(
            (x, y, out)
        ).config_spec
        generator = ConfigGeneration(spec)
        for _ in range(20):
            config = generator.random_config()
            assert config.config["pid_type"] in spec.allowed_pid_types


def test_a_k_tile_that_k_does_not_fill_keeps_its_pair_and_its_launch_for_each_tile() -> (
    None
):
    """A persistent CTA takes no K tile that is deeper than K, and the kernel has no other
    here. (Its search has pairs, which fill the tile with zeros.)"""
    bound = _bound(torch.bfloat16, 8192, 128, 40, _persistent_product_in_sixty_fours)
    spec = bound.config_spec
    with _gb300():
        config = spec.default_config()
        assert config.config["block_sizes"][0] == 64
        code = bound.to_code(config)
        assert "make_trivial_tiled_mma(" in code
        # (What the refusal of a launch counts.)
        assert "_helion_tcgen05_persistent_total_tiles" not in code
        generator = ConfigGeneration(spec)
        samples = [generator.random_config().config for _ in range(60)]
    assert any(sample.get("tcgen05_cluster_m") == 2 for sample in samples)


@pytest.mark.parametrize(
    "sizes", [(16, 7, 64, 768), (8, 1528, 64, 128), (16, 300, 64, 768)]
)
def test_a_batch_with_a_bias_starts_from_a_tile_for_the_tensor_cores(
    sizes: tuple[int, int, int, int],
) -> None:
    """One CTA that computes several partial tiles of a batch stores nothing but the
    product. 16 matrices of 300 x 64 with K = 768 and a bias took 1764 us on its tiles."""
    b, m, n, k = sizes
    args = (
        torch.empty(b, m, k, dtype=torch.bfloat16),
        torch.empty(b, k, n, dtype=torch.bfloat16),
        torch.empty(b, n, dtype=torch.float32),
        torch.empty(b, m, n, dtype=torch.bfloat16),
    )
    with _gb300():
        bound = _batch_with_bias._bind_isolated(args)
        config = bound.config_spec.default_config()
        assert config.config["pid_type"] == "flat"
        assert "cute.gemm(" in bound.to_code(config)


def test_two_pairs_of_a_batch_share_whole_tiles_alone() -> None:
    """A sampled cluster of two pairs side by side for 16 products of 1000 x 1000 x 1000
    has a last tile of 232 columns: one pair each."""
    x, y, out = (torch.empty(16, 1000, 1000, dtype=torch.bfloat16) for _ in range(3))
    with _gb300():
        spec = _batched_product._bind_isolated((x, y, out)).config_spec
        generator = ConfigGeneration(spec)
        sample = {
            **spec.autotune_reference_config().config,
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 2,
        }
        flat = generator.flatten(helion.Config.from_dict(sample))
        config = generator.unflatten(flat).config
    assert config["block_sizes"] == [256, 256, 64]
    assert (config["tcgen05_cluster_m"], config["tcgen05_cluster_n"]) == (2, 1)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "sizes",
    [
        (500, 1000, 512),
        (320, 384, 128),
        (300, 1000, 64),
        (1, 1024, 512),
        (27, 640, 256),
    ],
)
def test_untuned_products_in_whole_cache_lines_match_eager(
    sizes: tuple[int, int, int],
) -> None:
    m, n, k = sizes
    generator = torch.Generator().manual_seed(0)
    x, y = (
        torch.randint(-3, 4, (rows, k), generator=generator).to(DEVICE, torch.bfloat16)
        for rows in (m, n)
    )
    out = torch.full((m, n), -99.0, device=DEVICE)
    _product(x, y.T, out)
    want = x.float() @ y.float().T
    torch.testing.assert_close(out, want, rtol=0, atol=0)
    scales = torch.randint(1, 5, (n,), generator=generator).to(DEVICE, torch.float32)
    _scaled_product(x, y, scales, out)
    torch.testing.assert_close(out, want * scales, rtol=0, atol=0)
    out = torch.full((2, m, n), -99.0, device=DEVICE)
    xs, ys = torch.stack((x, x.flip(0))), torch.stack((y.T, 2 * y.T)).contiguous()
    biases = torch.stack((scales, scales + 1))
    _batch_with_bias(xs, ys, biases, out)
    want = xs.float() @ ys.float() + biases[:, None]
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
# (M x N x K, each of which has a tile, a load or a store of its own for one of the dtypes:
# copied columns, whole and partial steps of K, pairs that clip the last tiles beside a
# partial step, rows that threads store, and fewer rows than a tile has, also in a pair.
# The CTAs of a cluster share the K of ``_FEW_TILES``.)
@pytest.mark.parametrize(
    "sizes",
    [
        (300, 4, 130),
        (264, 300, 16),
        (520, 520, 40),
        (700, 1100, 1000),
        (300, 333, 1000),
        (300, 42, 256),
        (1, 64, 16),
        (8, 72, 64),
        (33, 48, 100),
        (48, 1000, 256),
        (40, 8440, 16),
        *_FEW_TILES,
    ],
)
def test_untuned_products_match_eager(
    dtype: torch.dtype, sizes: tuple[int, int, int]
) -> None:
    m, n, k = sizes
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-3, 4, (m, k), generator=generator).to(DEVICE, dtype)
    y = torch.randint(-3, 4, (k, n), generator=generator).to(DEVICE, dtype)
    if n in (333, 42, 8440):
        # (stored column by column)
        y = y.T.contiguous().T
    out = torch.full((m, n), -99.0, device=DEVICE)
    _product(x, y, out)
    torch.testing.assert_close(out, x.float() @ y.float(), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _heads_of_k(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for m, n in hl.tile([x.size(0), w.size(2)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for head in hl.grid(x.size(1)):
            for k in hl.tile(x.size(2)):
                acc = torch.addmm(acc, x[m, head, k], w[head, k, n])
        out[m, n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _past_the_end_of_w(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    rows = w.size(0)
    for m, n in hl.tile(out.size()):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            part = hl.load(w, [n, k], extra_mask=(n.index < rows)[:, None])
            acc = torch.addmm(acc, x[m, 0, k], part.T)
        out[m, n] = acc.to(out.dtype)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("columns", [300, 1001])
def test_threads_store_the_rows_that_tma_cannot(columns: int) -> None:
    # (TMA stores rows that start at a multiple of 16 bytes)
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-3, 4, (512, 8, 64), generator=generator).float()
    w = torch.randint(-3, 4, (columns, 8, 64), generator=generator).float()
    want = x.flatten(1) @ w.flatten(1).T
    first = x[:, :1].flatten(1) @ torch.cat((w[:-3, 0], torch.zeros(3, 64))).T
    bf16 = functools.partial(torch.Tensor.to, device=DEVICE, dtype=torch.bfloat16)
    for kernel, args, expected in (
        (_heads_of_k, (bf16(x), bf16(w).permute(1, 2, 0)), want),
        (_past_the_end_of_w, (bf16(x[:, :1]), bf16(w[:-3, 0])), first),
    ):
        out = bf16(torch.full((512, columns), -99.0))
        bound = kernel.bind((*args, out))
        config = helion.Config(block_sizes=[64, 64, 64])
        assert "cute.gemm(" in bound.to_code(config)
        bound.compile_config(config)(*args, out)
        torch.testing.assert_close(out, bf16(expected), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("rows", [64, 128, 256])
@pytest.mark.parametrize("sizes", [(200, 1000, 8, 48), (100, 512, 6, 64)])
def test_partial_tiles_of_a_sum_over_heads_match_eager(
    sizes: tuple[int, int, int, int], rows: int
) -> None:
    m, n, heads, k = sizes
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-3, 4, (m, heads * k), generator=generator)
    w = torch.randint(-3, 4, (n, heads * k), generator=generator)
    want = (x.float() @ w.float().T).to(DEVICE)
    by_heads = x.to(DEVICE, torch.bfloat16).view(m, heads, k)
    weights = w.to(DEVICE, torch.bfloat16).view(n, heads, k).permute(1, 2, 0)
    out = torch.full((m, n), -99.0, device=DEVICE)
    _sum_over_heads(by_heads, weights, out)
    torch.testing.assert_close(out, want, rtol=0, atol=0)
    config = helion.Config(
        block_sizes=[rows, 64, 32],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2 if rows == 256 else 1,
    )
    out.fill_(-99.0)
    _sum_over_heads.bind((by_heads, weights, out)).compile_config(config)(
        by_heads, weights, out
    )
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_partial_tiles_of_a_padded_operand_match_eager() -> None:
    generator = torch.Generator().manual_seed(0)
    x, w = (
        torch.randint(-3, 4, (rows, 200), generator=generator).to(
            DEVICE, torch.bfloat16
        )
        for rows in (300, 249)
    )
    # (columns 249 to 255 are padding)
    want = torch.nn.functional.pad(x.float() @ w.float().T, (0, 7))
    out = torch.full((300, 256), -99.0, device=DEVICE)
    _padded_product(x, w, out)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_the_only_row_of_a_wider_matrix_matches_eager() -> None:
    generator = torch.Generator().manual_seed(0)
    x, y = (
        torch.randint(-3, 4, size, generator=generator).to(DEVICE, torch.bfloat16)
        for size in ((4, 251), (250, 256))
    )
    out = torch.full((1, 256), -99.0, device=DEVICE)
    _product(x[:1, :250], y, out)
    want = x[:1, :250].float() @ y.float()
    torch.testing.assert_close(out, want, rtol=0, atol=0)
