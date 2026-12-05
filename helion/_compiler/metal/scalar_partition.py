"""Candidate geometry for Metal's scalar tiles, before the shared planner."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ...runtime.config import Config
from ._constants import MAX_THREAD_AXES
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.config import PidTypeLiteral


def full_thread_tile_config(
    spec: ConfigSpec,
    tiles: Mapping[int, int],
    concurrent: Sequence[Sequence[int]],
    *,
    loop_orders: list[list[int]] | None = None,
    pid_type: PidTypeLiteral | None = None,
) -> Config | None:
    """Lay out each tile with one element per thread, using existing knobs.

    Each group in ``concurrent`` gives the block IDs live together in one
    stage, in physical-axis order if there are multiple stages. Axes in a
    stage multiply; sibling stages must have the same non-unit thread frame
    to reuse it. The caller still proves independence, ownership, reduction
    reservations and carry/tail legality. This function checks geometry and
    orders fields as the live spec expects.
    """
    if (
        tiles.keys() != set(spec.block_sizes.valid_block_ids())
        or tiles.keys() != set(spec.num_threads.valid_block_ids())
        or tiles.keys() != {axis for stage in concurrent for axis in stage}
        or not concurrent
        or any(not stage or len(set(stage)) != len(stage) for stage in concurrent)
    ):
        return None
    for block in spec.block_sizes:
        tile = tiles[block.block_id]
        bounds = block._fragment(spec)
        if not bounds.low <= tile <= bounds.high or tile & (tile - 1):
            return None
    frames = [
        tuple(tiles[axis] for axis in stage if tiles[axis] > 1) for stage in concurrent
    ]
    frame = frames[0]
    if len(frame) > MAX_THREAD_AXES or any(other != frame for other in frames[1:]):
        return None
    width = math.prod(frame)
    if not SIMD_WIDTH <= width <= MAX_THREADS_PER_THREADGROUP:
        return None
    return Config(
        block_sizes=[tiles[b.block_id] for b in spec.block_sizes],
        num_threads=[tiles[b.block_id] for b in spec.num_threads],
        num_warps=width // SIMD_WIDTH,
        loop_orders=loop_orders,
        pid_type=pid_type,
    )
