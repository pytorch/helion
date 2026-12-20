"""Search starts of the batched whole-K MXFP8 contraction (``block_scaled_dot``).

The consumer reads E4M3 rows and E8M0 scale atoms directly, so a start is a
tile, a ring depth and a way to share the workers across the batch; there
is no preparation or sign policy to choose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from torch.fx import Node

from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ...block_scaled_config import ACCUMULATOR_STAGES
from ...block_scaled_config import BALANCED_MAX_BATCHES
from ...block_scaled_config import BALANCED_WORKERS
from ...block_scaled_config import EPILOGUE_TEAMS_KEY
from ...block_scaled_config import IDLE_EXIT_KEY
from ...block_scaled_config import POOLED_MAX_BATCHES
from ...block_scaled_config import POOLED_SCHEDULE
from ...block_scaled_config import RETAIN_RHS_KEY
from ...block_scaled_config import ROUTE_WARP_KEY
from ...block_scaled_config import ROW_SCALE_PER_TILE
from ...block_scaled_config import ROW_SCALE_REUSE_KEY
from ...block_scaled_config import ROWS_FIRST_KEY
from ...block_scaled_config import WIDE_TILE_N
from ...block_scaled_config import batched_block_scaled_grid
from ...block_scaled_config import launch_within_reservation
from ...block_scaled_config import mxfp8_direct_stage_bytes
from ...block_scaled_config import mxfp8_second_accumulator_fits
from ...block_scaled_config import nvfp4_pipeline_fits
from ...block_scaled_config import paired_direct_geometry
from ...block_scaled_config import possible_row_placement
from ...block_scaled_config import shared_batch_workers
from ...block_scaled_dot import batched_dot_shape
from ..config_keys import CUTE_COMPILER_PIPELINE_KEY

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _fits(cluster: int, bn: int, bk: int, stages: int, itemsize: int) -> bool:
    return nvfp4_pipeline_fits(
        mxfp8_direct_stage_bytes(bn, bk, cluster), stages, bn, 64, itemsize
    )


def batched_dot_seeds(
    env: CompileEnvironment, device_ir: DeviceIR, base: dict[str, object]
) -> list[Config]:
    """Starts whose tiles divide this binding's extents and whose ring fits
    shared memory, best first as measured in the order a call runs a dense
    projection and the placed one it feeds; the first is the default without
    a search."""
    shape = batched_dot_shape(env, device_ir)
    if shape is None:
        return []
    batches, m, n, k = shape
    # The K block of an operand mask (``block_scaled_k_prefix``): K tiles
    # divide it.
    k_block = env.config_spec.tcgen05.batched_mxfp8_k_block
    available = env.config_spec.num_sm or 1
    reserved = env.settings.persistent_reserved_sms
    start = base | {
        "cute_scaled_mma": True,
        "cute_collective_mma": False,
        "cute_scaled_prepare": "fused",
        "cute_scaled_cluster_m": 1,
        "cute_scaled_tile_n": 128,
        "cute_scaled_tile_k": 128,
        "cute_scaled_stages": 4,
        "cute_scaled_persistent": True,
    }
    window = env.config_spec.tcgen05.gate_window
    column = env.config_spec.matmul_facts[0].n_block_id
    blocks = env.config_spec.block_sizes
    # A column tile the kernel fixes is no entry of ``block_sizes``: the plan
    # holds it to whole windows (``_GATE_WINDOWS``), and no start changes it.
    if window and column is not None and column in blocks.valid_block_ids():
        # The source stores whole windows: its column tile holds them whole.
        sizes = list(cast("list[int]", start["block_sizes"]))
        index = blocks.block_id_to_index(column)
        if sizes[index] % (2 * window):
            sizes[index] = 2 * window
            start["block_sizes"] = sizes
    tiles = ((m + 127) // 128) * (n // 128)
    shared = shared_batch_workers(available, batches, tiles, reserved=reserved)
    stored = [
        node.args[2]
        for node in device_ir.graphs[device_ir.root_ids[0]].graph.nodes
        if node.target is language_store
    ]
    # The epilogue stages one chunk of the result: 16-bit values, or FP32
    # (also assumed for a gate, whatever it rounds to). A gate quantized
    # again in windows stores from its registers and stages nothing.
    itemsize = (
        0
        if window
        else 2
        if stored
        and all(
            isinstance(value, Node) and value.meta["val"].dtype.itemsize == 2
            for value in stored
        )
        else 4
    )
    share = (
        {"cute_scaled_persistent": "shared"}
        if shared is not None and shared != available
        else None
    )
    # One pool of workers for the live tiles of every product: no product
    # waits for a share it was given, whatever the rows of a call. Not for a
    # K prefix or rows behind a device offset: both are read once a CTA, for
    # the batch of its grid row, so the planner declines the pool for them
    # and their search has no pool (``block_scaled_choices``).
    pool = (
        {"cute_scaled_persistent": POOLED_SCHEDULE}
        if batches <= POOLED_MAX_BATCHES
        and not k_block
        and not env.config_spec.tcgen05.batched_mxfp8_flat_store
        else None
    )
    # The deepest ring a long K reduction fills, and the widest column tile.
    deep = next(
        (
            stages
            for stages in (6, 5)
            if k // 128 >= stages and _fits(1, 128, 128, stages, itemsize)
        ),
        None,
    )
    wide = next(
        (
            stages
            for stages in (4, 3)
            if n % 256 == 0 and _fits(1, 256, 128, stages, itemsize)
        ),
        None,
    )
    placement = possible_row_placement(env.config_spec)
    # A fixed column tile has the same extent as a free one but its
    # search space omits the extra width.
    grid_n = batched_block_scaled_grid(env.config_spec)
    has_192 = grid_n > 0 and grid_n % WIDE_TILE_N == 0 and n % WIDE_TILE_N == 0
    # With more tiles than two waves of workers, a worker's next tile fills
    # the second accumulator while the first one drains (measured on 4608
    # tiles for 148 workers: a placement 180 against 246 us, a quantized gate
    # 331 against 388; on 128 tiles no gain). Counted on the widest tile.
    widest = next((width for width in (256, 192) if n % width == 0), 128)
    crowded = batches * ((m + 127) // 128) * (
        n // widest
    ) > 2 * available and mxfp8_second_accumulator_fits(128, 128)
    # More than 32 waves of 256 x 256 tiles for the workers taken two a
    # tile: over that many waves a pair of CTAs that shares each weight tile
    # no longer loses to a half-used pair or a short last wave. A K prefix
    # reduces over the rows of the slab: its K extent counts as they do.
    slab = k if k_block else m
    deep_slab = (
        slab % 256 == 0
        and n % 256 == 0
        and batches * (slab // 256) * (n // 256) > 32 * (available // 2)
    )
    seeds: list[dict[str, object]] = []
    if placement:
        # A placed row looks up its route in every column tile: narrow tiles
        # with one lookup per warp, a deep ring and, for balanced work, one
        # wave of workers shared across the batch.
        routed = start | {ROUTE_WARP_KEY: True}
        ring = routed | ({"cute_scaled_stages": deep} if deep else {})
        walked: list[dict[str, object]] = []
        if crowded and pool is not None:
            # The pool keeps every worker busy to the last wave of a crowded
            # placement as it does for the gate that feeds it (behind that
            # gate, four products of 512 live rows: 70.1 us on the pool
            # against 71.6 for the fixed share). A deep slab also takes
            # 256-column tiles, whose two accumulators share the scales'
            # columns, on two CTAs a tile where the placement pairs
            # (4 x 6,144 live rows behind the gated pair, the complete call
            # against the native megakernel: 0.987 and 0.980 paired with six
            # stages, 0.959 and 0.949 one CTA a tile; 159.6 us against 169.0
            # for 128 columns). A slab that is not deep keeps 128 columns
            # (21.8 against 26.0 us at 4 x 512 live rows).
            overlap = {ACCUMULATOR_STAGES: 2} | pool
            wide_starts = len(seeds)
            if deep_slab and mxfp8_second_accumulator_fits(256, 128):
                if (
                    env.config_spec.cute_scaled_owned_row_extents is not None
                    and available >= 2
                ):
                    seeds += [
                        routed
                        | {
                            "cute_scaled_cluster_m": 2,
                            "cute_scaled_tile_n": 256,
                            "cute_scaled_stages": stages,
                        }
                        | overlap
                        for stages in (6, 5, 4, 3)
                        if k // 128 >= stages
                        and paired_direct_geometry(m, n, k, 256, 128, stages)
                        and _fits(2, 256, 128, stages, itemsize)
                    ][:1]
                if wide is not None:
                    seeds.append(
                        routed
                        | {"cute_scaled_tile_n": 256, "cute_scaled_stages": wide}
                        | overlap
                    )
            walked = seeds[wide_starts:][:1]
            seeds.append(ring | overlap)
        if crowded:
            seeds.append(ring | (share or {}) | {ACCUMULATOR_STAGES: 2})
        # A placement stores each row where its route says. Rows that lie in
        # runs by destination (a router that lists a batch's rows source by
        # source) all go to one destination while the workers finish a row
        # tile's columns before the next row tile, and a destination behind
        # a link then takes its rows in bursts with nothing between them. The
        # first start of a deep slab also runs on a grid per batch whose
        # workers count a column tile's row tiles first, so that every wave
        # stores to every destination (the pool keeps its order). Measured
        # on 4 x 24,576 rows by 3,072 columns placed at two devices, two CTAs
        # a tile: 214 against 177 us.
        seeds += [
            seed | {"cute_scaled_persistent": True, ROWS_FIRST_KEY: True}
            for seed in walked
        ]
        if share is not None:
            seeds.append(ring | share)
        seeds += [ring, routed, start]
        # A route and its inverse owner are independent of the accumulator.
        # Try the same leading placement with those loads ahead of its wait.
        seeds.append(seeds[0] | {ROW_SCALE_REUSE_KEY: ROW_SCALE_PER_TILE})
        if deep is not None and batches * tiles <= available:
            # A worker with one tile cannot overlap the epilogue with
            # another tile. Try overlapping the launch instead and drain
            # both column chunks at once. Five stages leave space for both
            # teams. For 112 tiles on GB300, this took 7.90 us against
            # 8.69 us with the previous five-stage W2 preset.
            seeds.append(
                routed
                | {
                    "cute_scaled_stages": 5,
                    "cute_pdl": True,
                    CUTE_COMPILER_PIPELINE_KEY: "opt2",
                    EPILOGUE_TEAMS_KEY: 2,
                    RETAIN_RHS_KEY: True,
                    ROW_SCALE_REUSE_KEY: ROW_SCALE_PER_TILE,
                }
            )
    else:
        if window:
            # The lane that owns a row gates and encodes every chunk of it:
            # the work of a whole row gate, inside the tile. A crowded batch
            # hides it behind the next tile's MMA (second accumulator, a
            # team per chunk of the narrow tile); a batch of one wave has
            # nothing to hide it behind and takes a team per chunk of the
            # widest tile, so that the chunks of its one tile run at once.
            chunk = 2 * window
            drained = start | {
                "cute_scaled_tile_n": 128,
                "cute_scaled_stages": deep or 4,
                ACCUMULATOR_STAGES: 2,
                EPILOGUE_TEAMS_KEY: min(2, 128 // chunk),
            }
            width = WIDE_TILE_N if has_192 else 256 if n % 256 == 0 else 128
            wave = (
                start
                | {
                    "cute_scaled_tile_n": width,
                    "cute_scaled_stages": next(
                        stages
                        for stages in (5, 4, 3, 2)
                        if stages == 2
                        or (k // 128 >= stages and _fits(1, width, 128, stages, 0))
                    ),
                    EPILOGUE_TEAMS_KEY: min(4, width // chunk),
                    IDLE_EXIT_KEY: True,
                }
                | (share or {})
            )
            # Two CTAs share each weight tile of 256 columns, with a team
            # per chunk and the deepest ring the pair's shared memory holds.
            paired = next(
                (
                    start
                    | {
                        "cute_scaled_cluster_m": 2,
                        "cute_scaled_tile_n": 256,
                        "cute_scaled_stages": stages,
                        EPILOGUE_TEAMS_KEY: min(4, 256 // chunk),
                    }
                    for stages in (6, 5, 4, 3, 2)
                    if available >= 2
                    and (stages == 2 or k // 128 >= stages)
                    and paired_direct_geometry(m, n, k, 256, 128, stages)
                    and _fits(2, 256, 128, stages, 0)
                ),
                None,
            )
            second = mxfp8_second_accumulator_fits(128, 128)
            # The pair under two accumulators of 256 columns, which share the
            # scales' columns: the gate of a tile hides behind the next one
            # and two teams drain what four did (the gated W13 alone, every
            # variant byte-exact: 248.9 us against 290.4 for the pair with
            # four teams at 4 x 6,144 live rows, 35.3 against 40.8 for 128
            # columns at 4 x 512; one, three and four teams 324.0 / 273.2 /
            # 295.5; one CTA a tile 275.3).
            overlapped = (
                paired
                | {
                    ACCUMULATOR_STAGES: 2,
                    EPILOGUE_TEAMS_KEY: min(2, 256 // chunk),
                }
                if paired is not None and mxfp8_second_accumulator_fits(256, 128)
                else None
            )
            if crowded and pool is not None:
                # Many tiles a worker: the pool keeps every worker busy to
                # the last wave (four products of 512 x 6144 x 3584 on 152
                # workers, with the placement behind it, weights cold: 65.1
                # us drained and pooled, 67.3 paired and pooled, 68.0 one
                # team per chunk of 192 columns and pooled, 71.0 the best
                # fixed share, 78.8 with the gate as a kernel of its own;
                # 24 times the rows: 472 paired and pooled, 478 paired).
                seeds += [
                    *([overlapped | pool] if overlapped is not None else []),
                    *([drained | pool] if second else []),
                    *([paired | pool] if paired is not None else []),
                    wave | pool,
                ]
            if second:
                seeds += [drained, wave] if crowded else [wave, drained]
            else:
                seeds.append(wave)
            if crowded and overlapped is not None:
                seeds.append(overlapped)
            if paired is not None:
                seeds.append(paired)
        if not window and not crowded and has_192 and _fits(1, 192, 128, 4, itemsize):
            # One wave of 192-column tiles whose idle workers leave at once
            # (measured with the placement it feeds, weights cold: 33.5
            # against 35.1 us on 128 live tiles, 32.5 against 33.5 on 96).
            seeds.append(
                start
                | {
                    "cute_scaled_tile_n": 192,
                    "cute_scaled_stages": 4 if k // 128 >= 4 else 2,
                    IDLE_EXIT_KEY: True,
                }
                | (share or {})
            )
        # Every column tile of a dense result reads the batch's rows again:
        # the wider tile first, then the deeper ring.
        classic = len(seeds)
        if wide is not None:
            seeds.append(
                start | {"cute_scaled_tile_n": 256, "cute_scaled_stages": wide}
            )
        if deep is not None:
            seeds.append(start | {"cute_scaled_stages": deep})
        seeds.append(start)
        if share is not None:
            # Balanced work can share one wave; concentrated work wants a
            # full wave per product.
            seeds += [seeds[classic] | share, start | share]
    # A longer K reduction can also take wider K steps.
    if k % 256 == 0 and k_block % 256 == 0 and _fits(1, 128, 256, 3, itemsize):
        seeds.append(start | {"cute_scaled_tile_k": 256, "cute_scaled_stages": 3})
    if (len(stored) == 1 or window) and not placement:
        # A worker with a successor tile can overlap its MMA with the drain
        # of the previous accumulator.
        if tiles > available and mxfp8_second_accumulator_fits(128, 128):
            seeds.append(start | {ACCUMULATOR_STAGES: 2})
        # Two CTAs share each weight tile of a dense result. This start was
        # measured on the K-contiguous operand alone: a right operand read
        # along its leading axis and a K prefix also plan two CTAs a tile,
        # and start from the pair of a deep slab below.
        if (
            available >= 2
            and not env.config_spec.tcgen05.batched_mxfp8_leading_rhs
            and not k_block
            and paired_direct_geometry(m, n, k, 128, 256, 4)
            and _fits(2, 128, 256, 4, itemsize)
        ):
            seeds.append(
                start
                | {
                    "cute_scaled_cluster_m": 2,
                    "cute_scaled_tile_k": 256,
                    "cute_scaled_stages": 4,
                }
            )
    if (
        not placement
        and not window
        and len(stored) == 1
        and deep_slab
        and available >= 2
        and mxfp8_second_accumulator_fits(256, 128)
    ):
        # A dense result of a deep slab: two CTAs share each weight tile of
        # 256 columns, whose two accumulators share the scales' columns,
        # under the deepest ring the pair's shared memory holds; also for a
        # right operand read along its leading axis and for a K prefix.
        # Measured on 4 x 24,576 rows for 152 workers, us, an even routing /
        # two batches with all the rows, 256-column tiles on a grid per
        # batch (one accumulator, or one CTA a tile) against the pair under
        # both: 6,144 columns over 3,072, 362.9 / 333.0 against 281.4 /
        # 292.2; the leading operand to 3,072 columns, 197.8 / 178.8 against
        # 147.1 / 145.2; K prefixes of 24,576, 174.9 / 169.6 against 152.8 /
        # 154.6 and 346.4 / 337.3 against 288.3 / 304.6. Six ring stages
        # against four, inside a complete call: the first two 263.7 against
        # 265.1 and 139.4 against 142.7.
        seeds += [
            start
            | {
                "cute_scaled_cluster_m": 2,
                "cute_scaled_tile_n": 256,
                "cute_scaled_stages": stages,
                ACCUMULATOR_STAGES: 2,
            }
            for stages in (6, 5, 4, 3)
            if k // 128 >= stages
            and paired_direct_geometry(m, n, k, 256, 128, stages)
            and _fits(2, 256, 128, stages, itemsize)
        ][:1]
    if not window and batches <= BALANCED_MAX_BATCHES:
        # One row of workers that the device divides between the batches by
        # the work their bounds leave them: equal batches split the workers
        # as a fixed share does, and a batch without rows takes none (the
        # pool does the same for the forms it reads; the contractions with
        # a K prefix or a device row offset have this row alone). Narrow
        # tiles and the deep ring; a launch with more tiles than workers
        # also drains through the second accumulator, under a worker's next
        # tile. Measured on four batches for 152 workers, us. Against a grid
        # per batch at 2,048 rows, 3,584 by 3,072 weights: the dense product
        # 19.3 against 22.7, its leading-operand gradient 20.9 against 24.3,
        # the K-prefix gradients of both weights 29.2 and 55.6 against 34.5
        # and 60.0 (the leading-operand gradient over 6,144 the other way,
        # 49.7 against 43.7). One accumulator against two on this row, for a
        # placement, the leading operand and its placement: 26.0 / 24.6,
        # 21.2 / 19.3 and 54.3 / 40.2 at 2,048 rows, 10.2 / 10.1, 8.4 / 8.1
        # and 15.1 / 13.5 at 256; a worker with one tile gains nothing.
        balanced = (
            (start | {ROUTE_WARP_KEY: True} if placement else start)
            | {"cute_scaled_persistent": BALANCED_WORKERS}
            | ({"cute_scaled_stages": deep} if deep else {})
        )
        if (
            (placement or len(stored) == 1)
            and batches * tiles > available
            and mxfp8_second_accumulator_fits(128, 128)
        ):
            balanced[ACCUMULATOR_STAGES] = 2
        seeds.append(balanced)
    if (
        not placement
        and m <= 128
        and not k_block
        and has_192
        and batches * (n // 192) <= available
        and k // 128 >= 5
        and (window or itemsize == 2)
    ):
        # One wave across all products. A concentrated call can keep
        # its working set in L2. Otherwise stream the weights to make
        # room for the next contraction. Five stages fit with a 32-column
        # store or a quantized gate that stores from registers.
        seeds.append(
            start
            | {
                "cute_scaled_tile_n": 192,
                "cute_scaled_stages": 5,
                "cute_scaled_epilogue_n": 2 * window if window else 32,
                "cute_pdl": True,
                CUTE_COMPILER_PIPELINE_KEY: "opt2",
                RETAIN_RHS_KEY: 2,
            }
            | ({EPILOGUE_TEAMS_KEY: 3, IDLE_EXIT_KEY: True} if window else {})
        )
    if reserved:
        # A reservation holds for the whole launch: a start whose batches can
        # neither divide the SMs that are left nor share them would be
        # declined (``_plan_block_scaled``).
        def within(seed: dict[str, object]) -> bool:
            cluster = cast("int", seed["cute_scaled_cluster_m"])
            bn = cast("int", seed["cute_scaled_tile_n"])
            rows = 128 * cluster
            return launch_within_reservation(
                seed["cute_scaled_persistent"],
                batches,
                ((m + rows - 1) // rows) * ((n + bn - 1) // bn),
                cluster,
                available,
                reserved,
            )

        kept = [seed for seed in seeds if within(seed)]
        if not kept and pool is not None:
            # No start has a share of what is left for every batch. One pool
            # needs none: the plain start walks it, for the forms the pool
            # reads, so that such a binding keeps a native start, its
            # default without a search. The generic lowering has none for
            # this contraction.
            kept = [seed for seed in (start | pool,) if within(seed)]
        seeds = kept
        if not seeds:
            return []
    # Every row tile of a batch reads the same weight panel.
    if m > 128:
        seeds.append(seeds[0] | {RETAIN_RHS_KEY: True})
    unique: list[dict[str, object]] = []
    for seed in seeds:
        if seed not in unique:
            unique.append(seed)
    return [Config.from_dict(seed) for seed in unique]
