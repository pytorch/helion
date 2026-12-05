"""Discovery and search carriers for the split-sharded merge."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from ..compile_options import CUTE_COMPILER_PIPELINE_KEY
from ..gathered_launch import GATHERED_SEED_THREADS
from ..gathered_launch import gathered_launch_compatible
from ..split_merge_layout import supports_tile
from .config_keys import GRID_INIT_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ....autotuner.config_spec import ConfigSpec
    from ....runtime.config import Config
    from ...compile_environment import CompileEnvironment
    from ...device_ir import DeviceIR


def split_merge_axes(
    env: CompileEnvironment, ir: DeviceIR
) -> tuple[int, int, int, int, int, int] | None:
    from ..analysis.split_weighted_merge import prove_split_weighted_merge
    from ..gathered_softmax import aligned_packets

    if (
        ir.host_function is None
        or len(ir.grid_block_ids) != 2
        or len(ir.grid_block_ids[-1]) != 2
    ):
        return None
    row, col = ir.grid_block_ids[-1]
    if ir.noncanonical_task_origin_block_ids.intersection((row, col)):
        return None
    with ir.host_function:
        proof = prove_split_weighted_merge(
            ir.graphs[ir.root_ids[-1]].graph, ir.graphs, env, row, col, parallel=True
        )
        if proof is None or not aligned_packets(
            env,
            cast("torch.Tensor", proof.values.meta["val"]),
            16,
            dtype=torch.float32,
            require_bound_pointer=False,
        ):
            return None
    rows, cols = cast("torch.Tensor", proof.output.meta["val"]).shape
    return row, col, proof.split_axis, rows, cols, proof.capacity


def split_merge_admitted(spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    axes = spec.cute_parallel_split_merge_axes
    sizes = config.get("block_sizes")
    if not (
        axes
        and isinstance(sizes, (tuple, list))
        and config.get("cute_fragment_half_mma")
        and gathered_launch_compatible(config)
    ):
        return False
    row, col, split, rows, cols, capacity = axes
    blocks = list(sizes)
    fixed = spec.cute_tile_fixed_block_sizes
    row_tile = spec.block_sizes.config_get(blocks, row, fixed.get(row))
    col_tile = spec.block_sizes.config_get(blocks, col, fixed.get(col))
    split_tile = spec.block_sizes.config_get(blocks, split, fixed.get(split))
    return (
        type(row_tile) is int
        and type(col_tile) is int
        and split_tile == 1
        and supports_tile(rows, cols, capacity, row_tile, col_tile)
    )


def split_merge_carriers(
    env: CompileEnvironment,
    ir: DeviceIR,
    choices: Sequence[Config],
    axes: tuple[int, int, int, int, int, int],
) -> list[Config]:
    from ....runtime.config import Config

    row, col, split, rows, cols, capacity = axes
    spec = env.config_spec
    value_axis = ir.grid_block_ids[0][1]
    tile_rows = 2 if rows % 2 == 0 else 1
    # A warp holds two shards of two 32-column rows. One-row tiles retain
    # more split parallelism when no second complete output row is available.
    tile_cols = 32
    if not supports_tile(rows, cols, capacity, tile_rows, tile_cols):
        return []
    widths = {row: tile_rows, col: tile_cols, split: 1}
    # The streaming producer uses the physical CTA independently of these
    # logical lanes. Keep its flat four-warp block when narrowing the merge.
    lanes = [
        GATHERED_SEED_THREADS if item.block_id == value_axis else 1
        for item in spec.num_threads
    ]
    # Keep the deepest available staged pipeline for each producer schedule;
    # the full values of unrelated producer knobs remain part of its identity.
    deepest: dict[Config, Config] = {}
    for parent in choices:
        without_depth = Config.from_dict(
            {k: v for k, v in parent.config.items() if k != "cute_gathered_page_stages"}
        )
        previous = deepest.get(without_depth)
        if previous is None or cast(
            "int", parent.get("cute_gathered_page_stages", 2)
        ) > cast("int", previous.get("cute_gathered_page_stages", 2)):
            deepest[without_depth] = parent
    result = []
    for parent in deepest.values():
        sizes = parent.block_sizes
        value_width = spec.block_sizes.config_get(sizes, value_axis, 1)
        if (
            value_width % GATHERED_SEED_THREADS
            or spec.block_sizes.config_get(sizes, row, 1) != 1
            or spec.block_sizes.config_get(sizes, col, 1) != GATHERED_SEED_THREADS
        ):
            continue
        # With an in-kernel grid reset, visit adjacent value panels of the
        # same split first and adjacent output columns of the same rows first.
        # The software-counter carrier retains its original traversal.
        traversal: dict[str, object] = {}
        if parent.get(GRID_INIT_KEY):
            traversal = {
                "loop_orders": [
                    list(reversed(range(len(item.block_ids))))
                    if item.block_ids in ir.grid_block_ids
                    else list(range(len(item.block_ids)))
                    for item in spec.loop_orders
                ],
                CUTE_COMPILER_PIPELINE_KEY: "opt2",
            }
        result.append(
            Config.from_dict(
                parent.config
                | traversal
                | {
                    "cute_parallel_split_merge": True,
                    "block_sizes": [
                        widths.get(item.block_id, size)
                        for item, size in zip(spec.block_sizes, sizes, strict=True)
                    ],
                    "num_threads": lanes,
                }
            )
        )
    return result
