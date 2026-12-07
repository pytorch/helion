"""Tile geometry for a four-warp merge of guarded FP32 split partials."""

from __future__ import annotations

from .gathered_launch import GATHERED_SEED_THREADS


def split_shards(rows: int, columns: int) -> int:
    # A lane owns four adjacent FP32 columns. A warp holds one, two, or
    # four shards for all rows; only the final four warp sums need shared memory.
    if rows not in (1, 2, 4) or columns not in (16, 32, 64, 128):
        return 0
    lanes = rows * columns // 4
    return GATHERED_SEED_THREADS // lanes if lanes in (8, 16, 32) else 0


def supports_tile(
    rows: int, columns: int, capacity: int, tile_rows: int, tile_columns: int
) -> bool:
    shards = split_shards(tile_rows, tile_columns)
    return bool(
        shards
        and shards <= capacity
        and rows % tile_rows == 0
        and columns % tile_columns == 0
    )


def merge_scratch_bytes(rows: int, columns: int, capacity: int) -> int:
    # Warp-padded weights and a denominator per row, then four warp partials.
    pitch = (capacity + 31) // 32 * 32
    return 4 * (rows * (pitch + 1) + 4 * rows * columns)
