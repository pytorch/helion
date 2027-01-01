from __future__ import annotations

from functools import partial
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch

from ....._utils import cdiv
from ....._utils import next_power_of_2
from ....._utils import prev_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
from ...cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY
from ...pipeline_smem import TCGEN05_CTA_GROUP_CONFIG_KEY
from ...strategies import TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY
from ...strategies import TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
from ...target_facts import resident_clusters
from ...tcgen05_config import facts
from ...tcgen05_config import seeds as tile_seeds
from ...tcgen05_config import smem
from ...tcgen05_config import surface
from ...tcgen05_constants import RAGGED_BATCHED_MIN_BLOCK_N
from ...tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_C_STORE_MODE_DIRECT
from ...tcgen05_constants import TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES
from ...tcgen05_constants import TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_THREAD_OWNED_MAX_ELEMS
from ...tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ...tcgen05_constants import TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_SWAP_AB_CONFIG_KEY
from ...tcgen05_constants import tcgen05_cluster_split_k_one_cta
from .cute_tcgen05_default import _batch_slowest
from .cute_tcgen05_default import _rendered_values

if TYPE_CHECKING:
    from collections.abc import Callable

    from .....autotuner.config_spec import ConfigSpec
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ...tcgen05_config import CuteTcgen05Config


class _Tile(NamedTuple):
    """The part of a product that one CTA computes, or a pair of them (``ctas``).
    ``sharing`` pairs side by side load the rows of A together (``tcgen05_cluster_n``), or
    the ``splits`` CTAs of a cluster take a part of K each and add up what they have
    (``tcgen05_split_k_cluster``)."""

    ctas: int
    rows: int
    columns: int
    depth: int
    sharing: int = 1
    splits: int = 1


def _tiles_of(
    shapes: tuple[tuple[int, int, tuple[int, ...], tuple[int, ...]], ...],
    depths: tuple[int, ...],
) -> tuple[_Tile, ...]:
    return tuple(
        _Tile(ctas, rows, columns, depth, sharing)
        for ctas, rows, widths, sharings in shapes
        for sharing in sharings
        for columns in widths
        for depth in depths
    )


# Of tiles that take as long, the first is chosen. fp32 operands: the pairs, 32 deep.
# (A pair has no tile of 32 columns.)
_FP32_TILES = _tiles_of(
    (
        (2, 256, (64, 128, 256), (1, 2)),
        (1, 128, (32, 64, 128, 256), (1,)),
        (1, 64, (32, 64, 128, 256), (1,)),
    ),
    (32, 64, 16),
)
# 16-bit operands with fewer than 64 steps of K: one CTA, the largest tile. It takes 16
# steps at a time, or all 32 at once.
_SHORT_TILES = _tiles_of(
    (
        (1, 128, (256, 128, 64, 32), (1,)),
        (1, 64, (256, 128, 64, 32), (1,)),
        (2, 256, (256, 128, 64), (1,)),
    ),
    (16,),
)
# At least that many.
_LONG_K = 64
_LONG_TILES = (
    *_tiles_of(
        ((2, 256, (256, 128, 64), (1, 2)), (2, 128, (256, 128), (1, 2))),
        (_LONG_K, 2 * _LONG_K),
    ),
    # (The CTAs of the smallest pair compute 64 steps of K in a tenth of a microsecond.
    # Twice as many at a time take 7.14 us instead of 8.17 for M x N x K = 1000 x 504 x
    # 4096, and 6.80 instead of 7.89 for 300 x 1024 x 4096.)
    *_tiles_of(((2, 128, (64,), (1, 2)),), (2 * _LONG_K, _LONG_K)),
    *_tiles_of(
        (
            (1, 128, (256, 128, 64, 32, 16), (1,)),
            (1, 64, (256, 128, 64, 32, 16), (1,)),
        ),
        (_LONG_K, 2 * _LONG_K),
    ),
)
# With fewer rows than the smallest of these tiles has, every CTA loads the same lines of
# A. That takes the longer the more CTAs do, where TMA splits the rows or there are no more
# than 8 of them, and ``tile_nanoseconds`` counts it for 1 to 4 rows alone. The width that
# leaves at most 64 CTAs is the best one or within 10% of it, for 1 to 63 rows, 1000 to 8192
# columns and a K of 1000 to 4096.
_LEAST_ROWS = 64
_HOT_ROWS = 8
_CTAS_ON_HOT_ROWS = 64
# The CTAs of so many tiles and more wait for each other where they all load 1 to 4 rows.
# In fp32 M x N x K = 1 x 1000 x 4096 takes 8.73 us with 4 CTAs for each of 32 tiles, and
# 6.67 with as many for each of 16 that are twice as wide; 16 x 1000 x 4096 takes 4.65 and
# 5.64.
_HOTTEST_ROWS = 4
_TILES_THAT_WAIT = 32
# Fewer rows than that are as fast or faster as the columns of the transposed product, in
# tiles of 64 columns of B by 8, 16 or 32 rows of A (us, against the best tile of 64 rows,
# with K = 4096 and N = 4096: 7.78 and 13.5 for 1 row, 7.53 and 8.26 for 16, 7.79 and 8.41
# for 32, 8.62 and 8.46 for 63).
_MOST_SWAPPED_ROWS = 32
# Rows or columns from which on a persistent default of another rule stays.
_LARGE = 4096
# The tiles of which a cluster of CTAs computes each, where there are few of them: most SMs
# have no work otherwise. In us, for M x N x K = 64 x 64 x 4096: 3.08 with a part of K for
# each of 16 CTAs and 10.3 without in fp32 (cuBLAS: 6.15), 3.07 and 6.33 in bf16 (4.62).
_SPLIT_TILES = {
    4: _tiles_of(((1, 64, (32, 64), (1,)), (1, 128, (64, 128), (1,))), (32,)),
    2: _tiles_of(((1, 64, (8, 16, 32, 64), (1,)), (1, 128, (64, 128), (1,))), (64,)),
}
# What it takes to add up the parts, in the nanoseconds of ``tile_nanoseconds``: so much in
# any case, and for each element that a CTA gets from the others. For 952 products of 1 to
# 4096 rows, 4 to 4096 columns and a K of 300 to 32768 the first choice takes 1.006 (fp32)
# and 1.015 (16 bits) times as long as the best tile that was measured.
_ADD_UP = {4: 300.0, 2: 0.0}
_ADD_UP_AN_ELEMENT = 0.2
# The part of the model's time that a tile of ``B.T @ A.T`` takes (``_swapped_seeds``).
_SWAPPED = 0.85
# 16-bit operands with no more columns than the 8 that a multiplication takes. Best first
# at 4096 x 1024 x 4, 65536 x 256 x 4, 16384 x 1024 x 6 and 4096 x 4096 x 2 (M x K x N);
# each of the first two is within 4% of the best tile there, or 9% at the last.
_FEW_COLUMNS = 8
_NARROW_TILES = (
    _Tile(1, 64, _FEW_COLUMNS, 128),
    _Tile(1, 64, _FEW_COLUMNS, 64),
    _Tile(1, 128, _FEW_COLUMNS, 64),
    _Tile(1, 64, _FEW_COLUMNS, 32),
)

# What the time of a tile consists of on a GB300, in nanoseconds, and what all SMs load
# together. The constants are those that choose best among up to 60 measured tiles at
# each of 48 fp32 products, from 100 x 100 x 100 to 500000 x 256 x 42, and of 41 16-bit
# ones: the first choice takes 1.03 times as long as the best tile on average, and the
# best of four 1.01 times.
_LOAD_A_BYTE = 0.008
_MULTIPLY_A_COLUMN = {4: 0.028, 2: 0.010}
_SHALLOW_TILE = 1.15
_BYTES_STORED_PER_NANOSECOND = {4: 44.0, 2: 60.0}
_BYTES_LOADED_PER_NANOSECOND = 18900.0
# TMA reads whole cache lines of 128 bytes. Rows that start within a line touch one more
# of them, and those that start within one of its sectors cost more again: 512 x 512 x
# 512 takes 2.82 us in fp32 with the rows of A 2048 bytes apart, 3.08 us with 2080 and
# 3.59 us with 2064.
_LINE = 128
_SECTOR = 32
_SPLIT_SECTORS = 1.6
# Where the rows of the output are not whole in sectors, the ends of a tile's rows share
# them with the next tiles, which costs as much as this many bytes more.
_SHARED_SECTORS = 128
_START_A_TILE = {4: 1000.0, 2: 200.0}
_START_A_CLUSTER = 200.0
# A pair takes this much longer than one CTA for operands of 16 bits, before its first
# tile: where both would take as long, one CTA takes 2.10 us instead of 2.39 for 320 x
# 1664 x 64, and 2.41 instead of 2.74 for 448 x 1344 x 256.
_START_A_PAIR = {4: 0.0, 2: 50.0}
# Threads store the rows of an output that TMA cannot, as those of 1001 columns: so much
# time for a row, and so much for each of its bytes, in one CTA and in one of a pair. (Of
# the tiles measured at each of 28 such products, the first choice takes 1.03 times as
# long as the best one, and the best of four is the best one.)
_THREADS_STORE_A_ROW = {1: (14.0, 0.06), 2: (25.0, 0.08)}
# A CTA that is launched for its tile alone spends less time than this in a short loop
# over K, and more in what comes before and after: two of them share an SM then.
_SHORT_LOOP = 2000.0
# The bytes of an A that stays in the L2 cache from one column of tiles to the next, the
# rows from which on it takes longer to load a larger one again than to multiply it, and
# the most rows of tiles that are computed together then (``_rows_together``).
_CACHED_A = 40_000_000
_ROWS_LOADED_AGAIN = 8192
_MOST_ROWS_TOGETHER = 32
# What a launch takes longer for an fp32 tile of 128 rows than for one of 64: 81.8 us
# instead of 56.6 for 18 of 128 x 64 for each of 256 matrices with a K of 64 (as 17 of 64
# x 128 and 34 of 64 x 64 have it), and 175 instead of 160 with a K of 4096.
_LAUNCH_128_ROWS = 800.0


def _split_rows(distance: int | None, length: float) -> float:
    """How much longer TMA takes for rows of ``length`` bytes that lie ``distance`` bytes
    apart than for whole lines."""
    if distance is None or distance % _LINE == 0:
        return 1.0
    if distance % _SECTOR:
        return _SPLIT_SECTORS
    return 1.0 + 0.5 * _LINE / length


class _Product(NamedTuple):
    """``m`` x ``k`` by ``k`` x ``n``, and the bytes from one row of A, and of B, to the
    next in the direction in which its elements are contiguous."""

    m: int
    n: int
    k: int
    itemsize: int
    row_bytes: tuple[int | None, int | None]
    b_by_columns: bool = False
    stored_by_threads: bool = False
    # Whether the epilogue reads a value for each row or each column besides the tile.
    reads_vectors: bool = False
    # So many such products, one for each matrix of a batch.
    batch: int = 1

    @property
    def whole_lines(self) -> bool:
        """Whether TMA loads whole cache lines of both operands."""
        return all(row is None or row % _LINE == 0 for row in self.row_bytes)

    def requested(self, tile: _Tile) -> float:
        """The rows of A and the columns of B that each CTA of a tile asks the L2 cache
        for, counted as rows and columns of whole cache lines."""
        depth = tile.depth * self.itemsize
        # Each CTA of a pair loads one half of the rows of A and of the columns of B.
        columns = tile.columns / tile.ctas
        across = depth if self.b_by_columns else columns * self.itemsize
        return tile.rows / tile.ctas / tile.sharing * _split_rows(
            self.row_bytes[0], depth
        ) + columns * _split_rows(self.row_bytes[1], across)

    def tiles(self, tile: _Tile) -> int:
        return self.batch * cdiv(self.m, tile.rows) * cdiv(self.n, tile.columns)

    def whole(self, tile: _Tile) -> bool:
        return self.m % tile.rows == self.n % tile.columns == self.k % tile.depth == 0

    def lowers(self, tile: _Tile) -> bool:
        """Whether a matrix of a batch has a program for tiles of this size
        (``cute_mma._ragged_batched_tcgen05_config``)."""
        if self.batch == 1 or self.whole(tile):
            return True
        if tile.sharing == 2 and (
            self.n % (2 * tile.columns) or (self.m % tile.rows and self.k % tile.depth)
        ):
            return False
        # (An fp32 tile of 128 x 128 for which a CTA is launched takes up to 3 times as long
        # as two of 64 x 128: 164 us and 53.5 for 256 matrices of M x N x K = 1080 x 100 x
        # 64.)
        return tile.columns >= RAGGED_BATCHED_MIN_BLOCK_N and (
            self.itemsize == 2
            or tile.rows * tile.columns <= _LEAST_ROWS * TCGEN05_ONE_CTA_MAX_BLOCK_M
            or self.persists(tile)
        )

    def persists(self, tile: _Tile) -> bool:
        """Whether one CTA computes several tiles of this size, one after another.  In a
        batch it does so with tiles that end past the rows or past K for 16-bit operands
        (``cute_mma._ragged_batched_one_cta_persistent_config``): 32 matrices of M x N x K
        = 1000 x 1024 x 96 take 18.0 us then instead of 27.3.  A product with a bias or a
        factor for each row or column has no such program."""
        if self.batch == 1 or tile.ctas == 2 or self.whole(tile):
            return True
        return (
            self.itemsize == 2
            and not self.reads_vectors
            and tile.rows == TCGEN05_ONE_CTA_MAX_BLOCK_M
            and tile.columns >= 64
            and self.n % tile.columns == 0
            and self.k > tile.depth
        )

    def loop_nanoseconds(self, tile: _Tile) -> float:
        """What the loop over K takes for one tile, which waits for its loads or for its
        multiplications."""
        # What another pair asks for arrives here as well.
        received = (tile.rows + tile.columns) / tile.ctas
        load = max(received, self.requested(tile)) * self.itemsize * _LOAD_A_BYTE
        if tile.depth * self.itemsize < _LINE:
            load *= _SHALLOW_TILE
        multiply = tile.columns * _MULTIPLY_A_COLUMN[self.itemsize]
        steps = cdiv(cdiv(self.k, tile.depth), tile.splits) * tile.depth
        return steps * max(load, multiply)


def tile_nanoseconds(
    product: _Product, tile: _Tile, at_once: Callable[[int], int]
) -> float:
    """What a product takes in tiles of this size, but for what every size costs. A CTA
    stores one tile while it computes the next.  ``at_once(ctas)`` clusters of so many CTAs
    run together."""
    m, n, k, itemsize, *_ = product
    tiles = product.tiles(tile)
    together = max(1, at_once(tile.ctas * tile.sharing * tile.splits)) * tile.sharing
    loop = product.loop_nanoseconds(tile)
    if m <= _HOTTEST_ROWS and k >= _LONG_K and tiles >= _TILES_THAT_WAIT:
        # (As long as one tile alone with 32 CTAs, twice as long with 96.)
        loop *= (1 + tiles * tile.ctas * tile.splits / _TILES_THAT_WAIT) / 2
    compute = loop + _START_A_TILE[itemsize]
    if itemsize == 4 and tile.rows > _LEAST_ROWS and not product.persists(tile):
        compute += _LAUNCH_128_ROWS
    rows = min(tile.rows, m) / tile.ctas
    row = min(tile.columns, n) * itemsize
    last = 0.0
    if product.stored_by_threads:
        each_row, each_byte = _THREADS_STORE_A_ROW[tile.ctas]
        store = rows * (each_row + row * each_byte)
        # (which is long enough to count where no other tile is computed meanwhile)
        last = min(compute, store)
    else:
        if tile.columns < n and n * itemsize % _SECTOR:
            row += _SHARED_SECTORS
        store = rows * row / _BYTES_STORED_PER_NANOSECOND[itemsize]
    if tile.splits > 1:
        received = tile.rows * tile.columns * (tile.splits - 1) / tile.splits
        last += _ADD_UP[itemsize] + received * _ADD_UP_AN_ELEMENT
    loaded = tiles * tile.ctas * product.requested(tile) * k * itemsize
    return max(
        cdiv(tiles, together)
        * (max(compute, store) + _START_A_CLUSTER * (tile.sharing > 1))
        + _START_A_PAIR[itemsize] * (tile.ctas > 1)
        + last,
        loaded / _BYTES_LOADED_PER_NANOSECOND,
    )


def _clusters_at_once(state: CuteTcgen05Config) -> Callable[[int], int]:
    """How many clusters of so many CTAs run together: on the 152 SMs of a GB300, 76 pairs
    and 36 clusters of two pairs."""
    return partial(
        resident_clusters,
        state.config_spec.target_device_capability,
        state.device_sm_count,
    )


def _rows_together(
    sizes: tuple[int, int, int], itemsize: int, tile: _Tile, at_once: int
) -> int:
    """How many rows of tiles are computed for all columns before the next ones.

    One column of tiles after another is best where the rows of A stay in the L2 cache:
    4096 x 16384 x 2048 (M x N x K) in fp32 takes 274 us so, and 290 with four rows at a
    time.  An A that is too large for the cache, or whose last rows none of the first
    ``at_once`` CTAs or clusters reaches, is loaded again for the next columns.  With a few
    rows at a time it is loaded once, and B once for each of these groups, so a group has
    the more rows the more columns B has: 279 us instead of 357 for 16384 x 4096 x 2048 in
    fp32, 563 instead of 625 for 16384 x 16384 x 1024, 122 instead of 166 for 26624 x 1024
    x 2048, and in bf16 86 instead of 106 for 65571 x 2048 x 512."""
    m, n, k = sizes
    down = cdiv(m, tile.rows)
    if n <= tile.columns * tile.sharing or (
        down <= at_once and (m < _ROWS_LOADED_AGAIN or m * k * itemsize <= _CACHED_A)
    ):
        return 1
    rows = max(2, next_power_of_2(cdiv(n, 4 * tile.rows)))
    return min(rows, _MOST_ROWS_TOGETHER) if rows < down else 1


def _largest(state: CuteTcgen05Config, axis: int) -> int | None:
    """The size at which the search stops along ``axis`` (M, N or K), where that is less
    than the product has: 64 columns for some batches
    (``search_plan.tcgen05_one_row_tile_batched_narrow_n``), 32 steps of K where the
    kernel loops over heads of 96 elements (``cute_mma.hier_k_max_bk``)."""
    axes = facts._matmul_axis_specs(state)
    extents = state.matmul_compile_time_static_extents
    assert axes is not None and extents is not None
    index, _fixed = axes[axis]
    if index is None:
        return None
    largest = state.config_spec.block_sizes[index].max_size
    return largest if largest < prev_power_of_2(cast("int", extents[axis])) else None


def _registered(state: CuteTcgen05Config, tile: _Tile) -> bool:
    """Whether the ranges of the kernel's ``hl.register_block_size`` calls hold the tile, and
    the search has one that is as wide (``_largest``)."""
    axes = facts._matmul_axis_specs(state)
    assert axes is not None
    widest = _largest(state, 1)
    if widest is not None and widest < tile.columns:
        return False
    for size, (index, _fixed) in zip(tile[1:4], axes, strict=True):
        if index is not None:
            bounds = state.config_spec.block_sizes[index].registered_bounds
            if bounds is not None and not bounds[0] <= size <= bounds[1]:
                return False
    return True


class CuteProductTileHeuristic(AutotunerHeuristic):
    """The tiles of a product on the tensor cores that is stored as it is, by what their
    loads, their multiplications and their stores take.

    - fp32 operands (``dot_precision="tf32"``). What a CTA loads limits them, and not
      what it multiplies: an operand has twice the bytes of a 16-bit one. A pair of CTAs
      loads one half of its tile's rows of A and of its columns of B in each of them, so
      its tiles come first; how wide they are is a matter of how many the SMs run at once.
    - 16-bit operands of fewer than 64 steps of K, whose CTAs wait for their stores:
      tiles that a persistent CTA takes one after another, or a pair of CTAs.
    - 16-bit operands of up to 8 columns, in tiles of 8.
    - Outputs whose rows TMA cannot store, as those of 1001 columns: threads take longer
      to store them than to multiply, and the longer the more rows a CTA has.
    - Other 16-bit operands: beside the tiles of ``cute_tcgen05_default``, those that
      make up for rows that TMA has to split. Two pairs side by side share the rows of A
      then. And those of products that had no tile of their own, but a CTA for each 64 x
      64 of the output: 1000 x 1000 x 4096 takes 8.88 us instead of 17.94.
    - Outputs of few tiles: the CTAs of a cluster take a part of K each and add up what
      they have (``_SPLIT_TILES``), where that takes less time than a tile for each CTA.
    - A product with a bias or with a scale for each row or column, at sizes that no tile
      of ``cute_tcgen05_default`` divides: one CTA for each tile."""

    name = "cute_product_tile"
    backend = "cute"
    priority = 123
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    SEEDS = 4

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        state = env.config_spec._cute_tcgen05_config
        product = cls._product(state)
        if product is None or not super().should_promote(env):
            return False
        default = env.config_spec.seeds.compiler_default_config
        nanoseconds = partial(
            tile_nanoseconds, product, at_once=_clusters_at_once(state)
        )
        fastest, _ = cls._tile_seeds(env, product)[0]
        if (
            default is not None
            and default.config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA
        ):
            # One row by a matrix whose rows are contiguous: 1.37 us, and 2.05 with the tile
            # of this rule, for N x K = 256 x 128, 7.56 and 8.21 for 4096 x 4096, and 5.84
            # and 5.17 for 1024 x 4096.  A step of K takes them a nanosecond.
            return fastest.splits > 1 and nanoseconds(fastest) < product.k
        if fastest.splits > 1:
            # (Another rule may have a tile with all of K that is faster by the model.)
            tile = None if default is None else cls._tile_of(state, default.config)
            return tile is None or nanoseconds(fastest) < nanoseconds(tile)
        # (Whole tiles of 256 x 256 have the pair that is launched directly.)
        unset = default is None and not tile_seeds.full_tile_direct_entry_seed_eligible(
            state
        )
        if product.reads_vectors:
            # The base default is a tile of 128 x 16 x 16. For few rows another rule has a
            # CTA for each 64 x 64 of the output, which splits K (9.76 us instead of 4.61
            # for M x N x K = 48 x 2048 x 2048).
            return unset or product.m < _LEAST_ROWS
        if (
            product.itemsize == 4
            or product.n <= _FEW_COLUMNS
            or product.k < _LONG_K
            or product.batch > 1
            or unset
        ):
            return True
        if default is None:
            return False
        flat = default.config.get("pid_type") == "flat"
        if product.stored_by_threads:
            # (Tall outputs have a persistent tile that is as fast.)
            return flat
        if product.n < _LEAST_ROWS:
            return product.b_by_columns and not product.whole_lines
        if flat:
            return True
        if default.config.get("tcgen05_tile_n"):
            # A tile whose columns are as wide as the output needs them to fill its tiles
            # (112, 160, 192 or 224), which this rule does not have: 0.86x with it (9
            # products).
            return False
        if product.m < _LEAST_ROWS or not product.whole_lines:
            return True
        # With whole cache lines the default of another rule has other options besides its
        # tile, which were timed with it: it stays where the tile covers the same part of
        # the output, and for large products (26 of them with 4096 rows or columns and
        # more: 1.00x on average with this tile, 0.88x to 1.60x; 66 smaller ones: 1.10x,
        # 0.92x to 1.84x).
        tile = cls._tile_of(state, default.config)
        return max(product.m, product.n) < _LARGE and (
            tile is None or tile._replace(depth=fastest.depth) != fastest
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @staticmethod
    def _product(state: CuteTcgen05Config) -> _Product | None:
        """The product that a kernel consists of, if it stores it as it is or a function of
        it and of vectors, once and nothing else."""
        extents = state.matmul_compile_time_static_extents
        dtype = state.matmul_input_dtype
        if (
            not state.search_enabled
            or state.epilogue_operands == "other"
            or not state.split_k_plain_body
            or state.prologue_active
            or state.kernel_has_atomics
            # (Groups of rows, each with a matrix of its own, have a worklist.)
            or state.matmul_rhs_is_grouped
            or state.device_sm_count <= 0
            or dtype is None
            or dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or extents is None
            or not all(isinstance(value, int) and value > 0 for value in extents)
        ):
            return None
        m, n, k = cast("tuple[int, int, int]", extents)
        if not (state.matmul_operands_tma_provable or state.matmul_output_staging):
            # Threads store each element of a tile on its own.
            return None
        a_rows, b_rows = state.operand_row_bytes
        if not state.matmul_inputs_tma_provable:
            if not state.precopies:
                return None
            # TMA loads a copy of the rows that are no whole number of 16 bytes. Threads
            # load every element of an fp32 operand on its own, and those of a 16-bit one
            # in packets where they can. That takes twice as long as a copy for a long K
            # (10.5 us and 4.6 for M x K x N = 256 x 512 x 500), and as long for a short one
            # (5.0 us and 5.6 for 4096 x 60 x 60), but for a B of a few columns: 18.1 us and
            # 3.5 for 65536 x 32 x 4.
            copied = sum(math.prod(copy.sizes) for copy in state.precopies)
            if (
                dtype is not torch.float32
                and k < _LONG_K
                and not (n <= _FEW_COLUMNS and copied <= n * k)
            ):
                return None
            # (The copies lie in whole lines, and so does what needs none.)
            a_rows = b_rows = None
        return _Product(
            m,
            n,
            k,
            dtype.itemsize,
            (a_rows, b_rows),
            b_by_columns=state.matmul_rhs_k_major_tma_b,
            stored_by_threads=not state.matmul_operands_tma_provable,
            reads_vectors=state.epilogue_operands == "vectors",
            batch=state.matmul_leading_work_multiplier,
        )

    @staticmethod
    def _tiles(state: CuteTcgen05Config, product: _Product) -> list[_Tile]:
        """The tiles to try, the fastest first."""
        k = product.k
        if product.itemsize == 4:
            tiles = _FP32_TILES
        elif product.n <= _FEW_COLUMNS:
            # (``cute_tcgen05_default`` has the tiles where TMA loads fewer as they are.)
            loaded = product.n == _FEW_COLUMNS and k >= _NARROW_TILES[-1].depth
            tiles = _NARROW_TILES if state.precopies or loaded else ()
        elif k >= _LONG_K:
            tiles = _LONG_TILES
        elif product.n >= min(tile.columns for tile in _SHORT_TILES):
            tiles = tuple(t._replace(depth=32) if k == 32 else t for t in _SHORT_TILES)
        else:
            tiles = ()
        deepest = _largest(state, 2)
        if deepest is not None:
            tiles = tuple(
                dict.fromkeys(t._replace(depth=min(t.depth, deepest)) for t in tiles)
            )
        # (A persistent CTA takes no tile that is deeper than K.)
        least = min((tile.depth for tile in tiles), default=0)
        tiles = tuple(tile for tile in tiles if tile.depth <= max(k, least))
        if product.reads_vectors:
            # The only pair for such an epilogue at sizes that no tile divides has 256 x 256
            # x 128: 24.21 us for 427 x 1472 x 2112 with a scale for each column.
            tiles = tuple(tile for tile in tiles if tile.ctas == 1)
        tiles = tuple(tile for tile in tiles if product.lowers(tile))
        few = product.m < _LEAST_ROWS
        at_once = _clusters_at_once(state)
        nanoseconds = partial(tile_nanoseconds, product, at_once=at_once)
        split = CuteProductTileHeuristic._split_tiles(state, product, at_once)
        if product.itemsize == 2 and product.n <= _FEW_COLUMNS:
            # (The others are in order as they are.)
            ahead = (
                tile
                for tile in split
                if not tiles or nanoseconds(tile) < nanoseconds(tiles[0])
            )
            return [*sorted(ahead, key=nanoseconds), *tiles]
        tiles = sorted(
            (*tiles, *split),
            key=lambda tile: (
                nanoseconds(tile),
                # (Of two depths, the CTAs wait less often for the rows that they all load
                # with the larger one: 4.10 us and 4.35 for M x N x K = 48 x 2048 x 2048.
                # And 64 rows hold as many of them as 128.)
                (-tile.depth, tile.rows) if few else (0, 0),
            ),
        )
        if (
            k >= _LONG_K
            and (product.m <= _HOT_ROWS or (few and not product.whole_lines))
            and tiles[0].splits == 1
        ):
            for tile in tiles:
                ctas = product.tiles(tile) if tile.ctas == 1 else 0
                if tile.rows == _LEAST_ROWS and ctas <= _CTAS_ON_HOT_ROWS < 2 * ctas:
                    return [tile, *(other for other in tiles if other != tile)]
        return tiles

    @staticmethod
    def _split_tiles(
        state: CuteTcgen05Config, product: _Product, at_once: Callable[[int], int]
    ) -> tuple[_Tile, ...]:
        """The tiles of which the CTAs of a cluster compute a part of K each, where all
        clusters run together."""
        if product.reads_vectors:
            # The epilogue that adds up the parts reads nothing else.
            return ()
        choices = surface.split_k_search_choices(state)
        deepest = _largest(state, 2)
        return tuple(
            tile._replace(splits=splits)
            for tile in _SPLIT_TILES[product.itemsize]
            if (deepest is None or tile.depth <= deepest)
            # (A tile of 128 rows computes no more of a product with 64 rows than one of 64.
            # And with half of its columns past N it is as fast as one CTA for 64 rows at
            # best: 14.4 us and 13.7 for M x N x K = 8192 x 32 x 4096 in bf16, 14.5 and 15.4
            # for 48 columns.)
            and (
                tile.rows == _LEAST_ROWS
                or (product.m > _LEAST_ROWS and 2 * product.n > tile.columns)
            )
            for splits in TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_CHOICES
            if splits in choices
            and product.tiles(tile) <= at_once(splits)
            # (The ring of a CTA has two stages at least.)
            and cdiv(product.k, tile.depth) >= 2 * splits
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """The fastest tiles that the kernel's registered ranges hold and its options
        leave as they are, each with the deepest ring of operands that its shared memory
        holds, or that of one half of it where two CTAs share an SM."""
        product = cls._product(env.config_spec._cute_tcgen05_config)
        if product is None or len(device_ir.root_ids) != 1:
            return []
        if product.batch > 1:
            spec = env.config_spec
            default = spec.seeds.compiler_default_config
            # (as the kernel runs it: the search space has some batches on pairs alone)
            values = _rendered_values(spec, dict(default.config) if default else {})
            if values.get("tcgen05_cluster_m") == 2:
                # Another rule has a pair for the batch: 0.99x with these tiles instead
                # (13 batches of matrices of 64 to 2048 rows and columns).
                return []
        return [config for _, config in cls._tile_seeds(env, product)]

    @staticmethod
    def _tile_of(state: CuteTcgen05Config, config: dict[str, object]) -> _Tile | None:
        """The tile that a config gives the product."""
        view = facts._matmul_config_view(state, config)
        if view is None:
            return None
        blocks, *axes = view
        rows, columns, depth = (cast("int", blocks[axis]) for axis in axes)
        ctas, sharing = (
            cast("int", config.get(key, 1))
            for key in ("tcgen05_cluster_m", "tcgen05_cluster_n")
        )
        splits = (
            cast("int", config[TCGEN05_SPLIT_K_CONFIG_KEY])
            if tcgen05_cluster_split_k_one_cta(config)
            else 1
        )
        return _Tile(ctas, rows, columns, depth, sharing, splits)

    @classmethod
    def _tile_seeds(
        cls, env: CompileEnvironment, product: _Product
    ) -> list[tuple[_Tile, Config]]:
        """``get_seed_configs``, each with its tile."""
        spec = env.config_spec
        state = spec._cute_tcgen05_config
        fp32 = product.itemsize == 4
        at_once = _clusters_at_once(state)
        swapped = cls._swapped_seeds(spec, product)
        # (as ``B.T @ A.T`` has them)
        turned = product._replace(
            m=product.n, n=product.m, row_bytes=product.row_bytes[::-1]
        )
        ahead = min(
            (
                _SWAPPED
                * tile_nanoseconds(
                    turned, tile._replace(rows=tile.columns, columns=tile.rows), at_once
                )
                for tile, _ in swapped
            ),
            default=0.0,
        )
        seeds: list[tuple[_Tile, Config]] = []
        launched: list[tuple[_Tile, Config]] = []
        for tile in cls._tiles(state, product):
            if swapped and (
                tile.splits == 1 or tile_nanoseconds(product, tile, at_once) > ahead
            ):
                seeds += swapped
                swapped = []
            persists = product.persists(tile)
            if not persists and "flat" not in state.allowed_pid_types:
                # (``autotune_force_persistent``)
                continue
            values = cls._values(state, tile, persists=persists)
            if values is None:
                continue
            if persists and product.batch > 1:
                values = _batch_slowest(state, values)
            kept = _rendered_values(spec, dict(values))
            if kept["pid_type"] == "flat":
                # The ring of a CTA that computes one tile holds no more than its K.
                # (In a batch two CTAs share an SM for a longer loop as well: 133 us with
                # 4 stages for 256 matrices of M x N x K = 1153 x 64 x 512, 175 with 12.)
                crowded = product.tiles(tile) > state.device_sm_count and (
                    not fp32
                    or product.batch > 1
                    or product.loop_nanoseconds(tile) < _SHORT_LOOP
                )
                values = (
                    cls._values(
                        state,
                        tile,
                        persists=persists,
                        k=product.k,
                        ctas_per_sm=1 + crowded,
                    )
                    or values
                )
                kept = _rendered_values(spec, dict(values))
            if (
                cls._tile_of(state, kept) == tile
                # (Such a tile may have a launch of its own beside what the epilogue reads.)
                and (kept["pid_type"] != "flat" or "flat" in state.allowed_pid_types)
            ):
                # (``pid_type`` implies the persistence model.  A kernel that is no
                # candidate of the tensor cores refuses a config that names it.)
                for key in ("pid_type", "tcgen05_ab_stages"):
                    values[key] = kept[key]
                # A launch for each tile costs a 16-bit product half its time again.
                late = kept["pid_type"] == "flat" and not fp32
                (launched if late else seeds).append((tile, Config(**values)))
                if len(seeds) >= cls.SEEDS:
                    break
        return [*seeds, *swapped, *launched][: cls.SEEDS]

    @staticmethod
    def _swapped_seeds(
        spec: ConfigSpec, product: _Product
    ) -> list[tuple[_Tile, Config]]:
        """The tile of a product with few rows that computes ``B.T @ A.T``: a tile of the
        tensor cores has at least 64 rows, and takes 8 columns at a time.  It has as few
        rows of A as leave no more tiles than SMs, or all of them where there are more
        tiles in any case: each tile loads its columns of B again."""
        state = spec._cute_tcgen05_config
        m, n, k = product.m, product.n, product.k
        if m >= _LEAST_ROWS or not surface.dense_swap_ab_search_enabled(state):
            return []
        rows = _FEW_COLUMNS
        while rows < min(m, _MOST_SWAPPED_ROWS) and (
            cdiv(m, rows) * cdiv(n, _LEAST_ROWS) > state.device_sm_count
        ):
            rows *= 2
        depth = _LONG_K if k % (2 * _LONG_K) else 2 * _LONG_K
        tile = _Tile(1, rows, _LEAST_ROWS, depth)
        seed = tile_seeds.dense_swap_ab_seed(state, bm=rows, bn=_LEAST_ROWS, bk=depth)
        if seed is None or not _registered(state, tile):
            return []
        kept = _rendered_values(spec, dict(seed.config))
        if kept.get(TCGEN05_SWAP_AB_CONFIG_KEY) is not True:
            return []
        # (A ring that is no longer than K.)
        ring = {"tcgen05_ab_stages": kept["tcgen05_ab_stages"]}
        return [(tile, Config.from_dict({**seed.config, **ring}))]

    @staticmethod
    def _values(
        state: CuteTcgen05Config,
        tile: _Tile,
        *,
        persists: bool,
        k: int | None = None,
        ctas_per_sm: int = 1,
    ) -> dict[str, Any] | None:
        small_pair = tile.ctas == 2 and tile.rows == TCGEN05_ONE_CTA_MAX_BLOCK_M
        fp32 = state.matmul_input_dtype is torch.float32
        sizes = cast("tuple[int, int, int]", state.matmul_compile_time_static_extents)
        blocks = facts._matmul_seed_block_sizes(
            state, bm=tile.rows, bn=tile.columns, bk=tile.depth
        )
        stages = smem.max_ab_stages_that_fit(
            state,
            bm=tile.rows,
            bn=tile.columns,
            bk=tile.depth,
            cluster_m=tile.ctas,
            cluster_n=tile.sharing,
            split_k_cluster_splits=tile.splits,
            ctas_per_sm=ctas_per_sm,
        )
        # (TMA stores no output that it cannot address, and no part of a packet.)
        threads_store = not (
            state.matmul_operands_tma_provable and state.outputs_end_in_packets
        )
        if tile.splits > 1:
            # The ring of a CTA holds no more than its part of K.
            stages = min(stages, cdiv(sizes[2], tile.depth) // tile.splits)
            if (
                threads_store
                and tile.rows * tile.columns
                > TCGEN05_ONE_CTA_CLUSTER_SPLIT_K_THREAD_OWNED_MAX_ELEMS
            ):
                return None
        elif not state.matmul_operands_tma_provable:
            # Threads store the rows of the output, from a copy of the tile (or of a part
            # of it in a pair with 256 rows) that shared memory holds beside the ring.
            # Without the copy they store element by element, which takes 25.1 us instead
            # of 9.4 us for the 1001 columns of 1000 x 1000 x 1001 in tiles of 128 x 128.
            if small_pair:
                return None
            if tile.ctas == 1 and tile.columns % 32 == 0:
                room = smem.odd_row_bulk_ab_stage_limit(
                    state, bm=tile.rows, bn=tile.columns, bk=tile.depth
                )
                stages = min(stages, room)
        if blocks is None or stages < 2 or not _registered(state, tile):
            return None
        loads = state.config_spec.indexing.length
        together = 1
        if persists and len(state.config_spec.l2_groupings) == 1:
            at_once = _clusters_at_once(state)(tile.ctas * tile.sharing)
            together = _rows_together(sizes, 4 if fp32 else 2, tile, at_once)
        return {
            "block_sizes": blocks,
            **({"l2_groupings": [together]} if together > 1 else {}),
            # A launch of more clusters than run together leaves some for a second and a
            # third round, each with its own part of the tiles: 60.4 us instead of 45.7 for
            # M x N x K = 50000 x 1000 x 512 in bf16.  (Batches launch no more in any case.)
            **(
                {
                    TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY: (
                        TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
                    )
                }
                if persists
                and tile.sharing > 1
                and not state.matmul_has_leading_passthrough
                else {}
            ),
            **({"indexing": ["tensor_descriptor"] * loads} if loads else {}),
            "pid_type": "persistent_interleaved" if persists else "flat",
            "tcgen05_cluster_m": tile.ctas,
            "tcgen05_cluster_n": tile.sharing,
            "tcgen05_ab_stages": (
                stages if k is None else min(stages, max(2, cdiv(k, tile.depth)))
            ),
            # (256 rows are those of a pair in any case)
            **({TCGEN05_CTA_GROUP_CONFIG_KEY: "two"} if small_pair else {}),
            **(
                {
                    TCGEN05_SPLIT_K_CONFIG_KEY: tile.splits,
                    TCGEN05_SPLIT_K_CLUSTER_CONFIG_KEY: True,
                }
                if tile.splits > 1
                else {}
            ),
            # (Threads store the elements of rows that TMA cannot, a part of the tile in
            # each CTA of the cluster.)
            **(
                {TCGEN05_C_STORE_MODE_CONFIG_KEY: TCGEN05_C_STORE_MODE_DIRECT}
                if tile.splits > 1 and threads_store
                else {}
            ),
            # (Without the copies, threads would load the operands.)
            **(
                {}
                if state.matmul_inputs_tma_provable
                else {TCGEN05_PROLOGUE_PRECOPY_CONFIG_KEY: True}
            ),
        }
