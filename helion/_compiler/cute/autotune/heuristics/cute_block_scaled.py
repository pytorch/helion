from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...block_scaled_config import ACCUMULATOR_STAGES
from ...block_scaled_config import EPILOGUE_TEAMS
from ...block_scaled_config import EPILOGUE_TEAMS_KEY
from ...block_scaled_config import GATED_LANE_PAIRS_KEY
from ...block_scaled_config import IDLE_EXIT_KEY
from ...block_scaled_config import L2_GROUP_M_KEY
from ...block_scaled_config import POOLED_MAX_BATCHES
from ...block_scaled_config import POOLED_SCHEDULE
from ...block_scaled_config import RETAIN_RHS_KEY
from ...block_scaled_config import ROUTE_WARP_KEY
from ...block_scaled_config import ROW_SCALE_PER_TILE
from ...block_scaled_config import ROW_SCALE_REUSE_KEY
from ...block_scaled_config import TMA_OUTPUT_KEY
from ...block_scaled_config import batched_block_scaled_grid
from ...block_scaled_config import batched_projection_shape
from ...block_scaled_config import block_scaled_choices
from ...block_scaled_config import epilogue_teams_fit
from ...block_scaled_config import launch_within_reservation
from ...block_scaled_config import nvfp4_accumulator_schedule_fits
from ...block_scaled_config import nvfp4_max_stages
from ...block_scaled_config import paired_direct_geometry
from ...block_scaled_config import paired_direct_tiles
from ...block_scaled_config import possible_row_placement
from ...block_scaled_config import shared_batch_workers
from ...block_scaled_config import tma_output_stage_count
from ...block_scaled_dot import direct_2d_shape_and_dtype
from .cute_batched_dot import batched_dot_seeds

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _seed_geometry_int(
    values: Mapping[str, object], key: str, default: int | None = None
) -> int:
    """Read the integer geometry constructed by this compiler seed family."""
    value = values[key] if default is None else values.get(key, default)
    assert type(value) is int
    return value


def _launch_stays_in_budget(
    config: Mapping[str, object],
    shape: tuple[int, int, int, int],
    available: int,
    reserved: int,
) -> bool:
    """Whether a batched start's launch fits ``available`` SMs under a
    reservation: its products pool the budget, or every one of them has a
    whole cluster of it (a wave per product divides it as "shared" does)."""
    batches, m_extent, n_extent, _ = shape
    cluster = _seed_geometry_int(config, "cute_scaled_cluster_m")
    bn = _seed_geometry_int(config, "cute_scaled_tile_n")
    rows = 128 * cluster
    tiles = ((m_extent + rows - 1) // rows) * ((n_extent + bn - 1) // bn)
    return launch_within_reservation(
        config.get("cute_scaled_persistent"),
        batches,
        tiles,
        cluster,
        available,
        reserved,
    )


def _dense_batched_gate_output(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    # batched_projection_shape only returns extents under the same exact
    # input-metadata key and enforced dispatch guards used for these strides.
    shape = batched_projection_shape(env, device_ir)
    if shape is None or len(device_ir.root_ids) != 1:
        return False
    batches, m, n, _ = shape
    stores = device_ir.graphs[device_ir.root_ids[0]].graph.find_nodes(
        op="call_function", target=language_store
    )
    if len(stores) != 1 or not isinstance(dest := stores[0].args[0], Node):
        return False
    out = dest.meta.get("val")
    width = n // 2
    return (
        isinstance(out, torch.Tensor)
        and out.dtype == torch.bfloat16
        and tuple(map(env.keyed_hint, out.shape)) == (batches, m, width)
        and tuple(map(env.keyed_hint, out.stride())) == (m * width, width, 1)
    )


class CuteBlockScaledMmaHeuristic(AutotunerHeuristic):
    """Seed packed pipeline geometry independently of the scalar source tiles."""

    name = "cute_block_scaled_mma"
    backend = "cute"
    priority = 18
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata", "config_num_sm"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        return (
            cls.CACHE_SPECIALIZATION_FACTS
            if env.config_spec.cute_scaled_mma_available
            else frozenset()
        )

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        spec = env.config_spec
        return (
            spec.cute_scaled_mma_available
            and spec.target_device_capability is not None
            and spec.target_device_capability[0] == 10
            and len(device_ir.root_ids) == 1
        )

    @classmethod
    def should_promote(cls, env: CompileEnvironment) -> bool:
        """Without a search, whole-K ``hl.dot_scaled`` contractions run their
        first native start: no generic lowering has an axis for the K groups
        of their scale gather. Every other form keeps the generic default."""
        return (
            env.config_spec.tcgen05.batched_mxfp8_available
            or env.config_spec.tcgen05.direct_2d_dot_format is not None
        )

    @staticmethod
    def gated_accumulator_seed(
        env: CompileEnvironment, device_ir: DeviceIR, configs: list[Config]
    ) -> Config | None:
        """Try lane-pair gate stores on the narrow two-CTA accumulator carrier.

        Its second accumulator can overlap MMA with the gate drain. Partner
        lanes avoid reloading a row multiplier on that drain. Spend one search
        start on this combination, without crossing all otherwise legal tiles.
        """
        if not env.config_spec.tcgen05.gated_lane_pairs_available:
            return None
        for seed in configs:
            tile = seed.config
            if (
                tile.get(ACCUMULATOR_STAGES) == 2
                and tile.get("cute_scaled_cluster_m") == 2
                and tile.get("cute_scaled_tile_n") == 128
                and tile.get("cute_scaled_persistent") == "shared"
                and nvfp4_accumulator_schedule_fits(tile)
            ):
                if not _dense_batched_gate_output(env, device_ir):
                    return None
                return Config.from_dict(
                    tile | {GATED_LANE_PAIRS_KEY: True, ROW_SCALE_REUSE_KEY: True}
                )
        return None

    @staticmethod
    def single_wave_seeds(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        start: Mapping[str, object],
        shape: tuple[int, int, int, int],
        shared: bool,
    ) -> list[Config]:
        """Starts that spend an SM's idle warps on a tile's epilogue.

        A batch is tiled for every row of every product, but a product's row
        prefix decides how many tiles are live. With few rows per product a
        launch is one wave of column tiles, each the whole life of its
        worker: K steps and then an epilogue that four warps of the SM drain
        while the rest idle. With many rows a worker's tiles follow one
        another and the epilogue is a like share of each. So:

        - the narrowest complete width that gives every first-row tile its
          own worker (a second tile on a worker doubles a one-wave launch),
          else the widest;
        - the deepest K tile on a ring of at most five stages (deeper rings
          measured no faster);
        - one pool of workers for the products' live tiles where a share of
          the workers per product would differ from a wave per product (a
          share idles while its product has few rows: half the device when
          half the products are empty), and the workers past the prefix
          exit;
        - a row's multiplier loaded once per tile, ahead of the accumulator
          (a global load that follows a warp's stores waits for them);
        - a gate's epilogue in chunks of 32 columns, with lane pairs on three
          teams; a placement's in chunks of 64, one checked route per row,
          with its weights kept in the L2 between launches.

        The second start keeps one epilogue team (a placement: weights that
        are not retained), the third a wave per product, and the last pairs
        the CTAs of complete 256-column panels, which the tiles of long
        prefixes measured fastest, each CTA draining its rows on as many
        teams as its chunks' registers allow: four for a gate's 32 columns,
        two for a placement's 64. The pair runs on two accumulators that
        share the scales' columns: its workers' tiles follow one another,
        and the next tile's products then run under a drain instead of
        behind it. A placement keeps the wider chunk: 32
        columns on four teams measured faster with both destinations on the
        kernel's device and slower, on one team or four, with one in another
        device's memory, where a placement's second destination usually is.
        No other extent selects a seed: the search times these against the
        others.
        """
        spec = env.config_spec
        batches, m_extent, n_extent, k_extent = shape
        available = spec.num_sm or 1
        placement = possible_row_placement(spec)
        choices = block_scaled_choices(
            batched=batched_block_scaled_grid(spec), placement=placement
        )
        complete = sorted(
            bn
            for bn in choices["cute_scaled_tile_n"]
            if isinstance(bn, int) and n_extent % bn == 0
        )
        depths = [bk for bk in (256, 128) if k_extent % bk == 0]
        if not complete or not depths:
            return []
        # The pool where the batch may take it; else a share per product.
        divided = (
            POOLED_SCHEDULE
            if POOLED_SCHEDULE in choices["cute_scaled_persistent"]
            and batches <= POOLED_MAX_BATCHES
            else "shared"
        )
        one_each = [bn for bn in complete if batches * (n_extent // bn) <= available]
        bn, bk = (one_each[0] if one_each else complete[-1]), depths[0]
        gate = (
            not placement
            and spec.tcgen05.gated_lane_pairs_available
            and _dense_batched_gate_output(env, device_ir)
        )
        chunk, tile_teams = 32, 1
        if placement:
            # One routing lookup per row and one multiplier per tile. One
            # team: two chunks of 64 columns measured ahead of four of 32.
            chunk = 64
            staged = {ROUTE_WARP_KEY: True, ROW_SCALE_REUSE_KEY: ROW_SCALE_PER_TILE}
            epilogue = staged | {RETAIN_RHS_KEY: True}
        elif gate:
            staged = {
                GATED_LANE_PAIRS_KEY: True,
                ROW_SCALE_REUSE_KEY: ROW_SCALE_PER_TILE,
            }
            tile_teams = min(3, bn // 32)
            epilogue = staged | {EPILOGUE_TEAMS_KEY: tile_teams}
        else:
            staged = epilogue = {}
        stages = min(5, nvfp4_max_stages(bn, bk, 1, chunk, 2, tile_teams))
        if stages < 2:
            return []
        tile = dict(start) | {
            "cute_scaled_cluster_m": 1,
            "cute_scaled_tile_n": bn,
            "cute_scaled_tile_k": bk,
            "cute_scaled_stages": stages,
            "cute_scaled_prepare": "fused",
            "cute_scaled_persistent": divided if shared else True,
            "cute_scaled_epilogue_n": chunk,
            IDLE_EXIT_KEY: True,
        }
        seeds = [Config.from_dict(tile | epilogue)]
        if epilogue != staged:
            seeds.append(Config.from_dict(tile | staged))
        if shared:
            seeds.append(
                Config.from_dict(tile | epilogue | {"cute_scaled_persistent": True})
            )
        # Two CTAs on complete 256-wide panels, each draining its own rows on
        # the most teams that leave its threads the registers of a chunk
        # beside the full scale team: four for a gate's 32 columns, two for a
        # placement's 64.
        pair_chunk = chunk if placement else 32
        pair_teams = max(
            teams
            for teams in EPILOGUE_TEAMS
            if epilogue_teams_fit(256, pair_chunk, 256, teams)
        )
        depth = min(5, nvfp4_max_stages(256, 256, 2, pair_chunk, 2, pair_teams))
        if (
            (placement or gate)
            and available >= 2
            and depth >= 2
            and paired_direct_geometry(m_extent, n_extent, k_extent, 256, 256, depth)
            and (
                not shared
                or shared_batch_workers(
                    available,
                    batches,
                    (m_extent // 256) * (n_extent // 256),
                    reserved=env.settings.persistent_reserved_sms,
                    cluster=2,
                )
                is not None
            )
        ):
            pair = (
                tile
                | epilogue
                | {
                    "cute_scaled_cluster_m": 2,
                    "cute_scaled_tile_n": 256,
                    "cute_scaled_tile_k": 256,
                    "cute_scaled_stages": depth,
                    "cute_scaled_epilogue_n": pair_chunk,
                    EPILOGUE_TEAMS_KEY: pair_teams,
                }
            )
            twice = pair | {ACCUMULATOR_STAGES: 2}
            seeds.append(
                Config.from_dict(
                    twice if nvfp4_accumulator_schedule_fits(twice) else pair
                )
            )
        return seeds

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @staticmethod
    def _direct_2d_seeds(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        base: Mapping[str, object],
        fmt: str,
        *,
        is_dot: bool,
        dual_b: bool,
    ) -> list[Config]:
        """Paired 2-CTA and 1-CTA direct seeds for 2-D block-scaled kernels
        (single-B or dual-B, ``hl.dot_scaled`` or explicit dual-B loop)."""
        info = direct_2d_shape_and_dtype(env, device_ir, allow_static=True)
        if info is None:
            return []
        m, n, k, out_dtype, allow_tma_out = info
        if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return []
        itemsize = out_dtype.itemsize
        can_pair_256 = not dual_b and paired_direct_tiles(m, n, k, 256, 256)
        can_pair_128 = paired_direct_tiles(m, n, k, 128, 256)
        can_k256 = k % 256 == 0
        can_n256 = not dual_b and n % 256 == 0
        candidates: list[tuple[int, int, int, bool, int, int, bool]] = []
        if dual_b:
            if can_pair_128:
                if fmt == "mxfp4":
                    candidates.extend(
                        (
                            (2, 128, 256, True, 16, 16, True),
                            (2, 128, 256, True, 16, 8, True),
                            (2, 128, 256, True, 16, 1, True),
                        )
                    )
                candidates.extend(
                    (
                        (2, 128, 256, True, 32, 16, True),
                        (2, 128, 256, True, 32, 8, True),
                        (2, 128, 256, True, 32, 4, True),
                        (2, 128, 256, True, 32, 1, True),
                        (2, 128, 256, True, 16, 16, True),
                        (2, 128, 256, True, 64, 16, True),
                        (2, 128, 256, True, 64, 8, True),
                        (2, 128, 256, False, 64, 16, True),
                        (2, 128, 256, True, 32, 16, False),
                        (2, 128, 256, True, 32, 8, False),
                        (2, 128, 256, True, 32, 1, False),
                        (2, 128, 256, False, 64, 8, False),
                    )
                )
                if fmt == "mxfp8":
                    candidates.extend(
                        (
                            (2, 128, 128, True, 32, 1, True),
                            (2, 128, 128, True, 32, 8, True),
                        )
                    )
            if can_k256:
                candidates.extend(
                    (
                        (1, 128, 256, True, 32, 1, False),
                        (1, 128, 256, False, 32, 1, False),
                        (1, 64, 256, True, 32, 1, False),
                        (1, 64, 256, False, 32, 1, False),
                    )
                )
            candidates.extend(
                (
                    (1, 128, 128, True, 32, 1, False),
                    (1, 128, 128, False, 32, 1, False),
                    (1, 64, 128, True, 32, 1, False),
                    (1, 64, 128, False, 32, 1, False),
                )
            )
        else:
            if can_pair_256:
                candidates.extend(
                    (
                        (2, 256, 256, True, 32, 1, False),
                        (2, 256, 256, True, 32, 8, False),
                        (2, 256, 256, False, 64, 8, False),
                        (2, 256, 256, True, 32, 4, True),
                        (2, 256, 256, True, 32, 8, True),
                        (2, 256, 256, False, 64, 1, True),
                    )
                )
                if fmt == "mxfp4":
                    candidates.extend(
                        (
                            (2, 256, 256, True, 16, 1, True),
                            (2, 256, 256, True, 16, 8, True),
                        )
                    )
                if fmt == "mxfp8":
                    candidates.extend(
                        (
                            (2, 256, 128, True, 32, 1, True),
                            (2, 256, 128, True, 32, 8, True),
                        )
                    )
            if can_pair_128:
                candidates.extend(
                    (
                        (2, 128, 256, True, 32, 1, False),
                        (2, 128, 256, False, 32, 1, False),
                    )
                )
            if can_k256 and can_n256:
                candidates.extend(
                    (
                        (1, 256, 256, True, 32, 1, False),
                        (1, 256, 256, False, 32, 1, False),
                    )
                )
            if can_k256:
                candidates.extend(
                    (
                        (1, 128, 256, True, 32, 1, False),
                        (1, 128, 256, False, 32, 1, False),
                    )
                )
            candidates.extend(
                (
                    (1, 128, 128, True, 32, 1, False),
                    (1, 128, 128, False, 64, 1, False),
                    (1, 128, 128, False, 32, 1, False),
                )
            )
        seeds: list[Config] = []
        seen: set[tuple[object, ...]] = set()
        overhead = 4096 if is_dot else 8192
        for cluster_m, bn, bk, tma_out, epi_n, l2_g, pdl in candidates:
            if tma_out and not allow_tma_out:
                continue
            if n % 128 != 0 or n % bn != 0 or k % bk != 0:
                continue
            if cluster_m == 2 and not paired_direct_tiles(m, n, k, bn, bk):
                continue
            stages = nvfp4_max_stages(
                bn,
                bk,
                cluster_m,
                epi_n,
                itemsize,
                1,
                operand_format=fmt,
                output_stages=tma_output_stage_count(
                    bn,
                    epi_n,
                    direct_unfolded=is_dot,
                    operand_format=fmt,
                    dual_b=dual_b,
                )
                if tma_out
                else 1,
                smem_overhead=overhead,
                dual_b=dual_b,
            )
            if stages < 2:
                continue
            key = (cluster_m, bn, bk, stages, tma_out, epi_n, l2_g, pdl)
            if key in seen:
                continue
            seen.add(key)
            cfg: dict[str, object] = dict(base) | {
                "cute_scaled_mma": True,
                "cute_collective_mma": False,
                "cute_scaled_cluster_m": cluster_m,
                "cute_scaled_tile_n": bn,
                "cute_scaled_tile_k": bk,
                "cute_scaled_stages": stages,
                "cute_scaled_persistent": True,
                "cute_scaled_prepare": "fused",
                "cute_scaled_epilogue_n": epi_n,
                ACCUMULATOR_STAGES: 2,
                TMA_OUTPUT_KEY: tma_out,
                L2_GROUP_M_KEY: l2_g,
                "cute_pdl": pdl,
            }
            seeds.append(Config.from_dict(cfg))
        return seeds

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        if not cls.is_eligible(env, device_ir):
            return []
        base = env.config_spec._base_default_config().config
        if (partition_key := env.config_spec.cute_mxfp8_partition_key) is not None:
            base[partition_key] = 1
        if env.config_spec.tcgen05.batched_mxfp8_available:
            # The batched whole-K contraction has starts of its own.
            return batched_dot_seeds(env, device_ir, base)
        if env.config_spec.tcgen05.direct_2d_dual_b:
            fmt = env.config_spec.tcgen05.direct_2d_dot_format or "nvfp4"
            return cls._direct_2d_seeds(
                env,
                device_ir,
                base,
                fmt,
                is_dot=env.config_spec.tcgen05.direct_2d_dot_format is not None,
                dual_b=True,
            )
        if (fmt := env.config_spec.tcgen05.direct_2d_dot_format) is not None:
            return cls._direct_2d_seeds(
                env, device_ir, base, fmt, is_dot=True, dual_b=False
            )
        variants = (
            (
                (1, 128, 128, 2, True),
                (1, 256, 128, 3, True),
                (2, 256, 128, 3, True),
                (2, 256, 256, 2, True),
                (1, 128, 256, 2, True),
                (1, 128, 128, 3, False),
                (1, 64, 128, 2, True),
                (1, 64, 256, 2, True),
                (2, 64, 256, 2, True),
            )
            if env.config_spec.cute_mxfp8_mma_available
            else (
                # 2-CTA pair, bn=128, bk=256, 5 stages: the cold-autotune
                # winners of nvfp4 W4A4 at 512^3 (persistent) and 1024^3.
                (2, 128, 256, 5, True),
                (2, 128, 256, 5, False),
                # bn=64 single CTAs: twice the CTAs of the 2-CTA bn=128 pair
                # for the same K steps; wins at 1024x2048x1024 and 512^3
                # where the pair leaves most SMs idle.
                (1, 64, 256, 5, False),
                (1, 64, 256, 5, True),
                (2, 256, 256, 5, True),
                (1, 128, 64, 3, True),
                (2, 256, 256, 4, True),
                (2, 256, 128, 4, True),
                (1, 256, 128, 3, True),
                (2, 128, 128, 4, True),
                (1, 128, 128, 4, False),
                (2, 256, 256, 4, False),
            )
        )
        seeds = [
            Config.from_dict(
                base
                | {
                    "cute_scaled_mma": True,
                    "cute_collective_mma": False,
                    "cute_scaled_cluster_m": cluster,
                    "cute_scaled_tile_n": n,
                    "cute_scaled_tile_k": k,
                    "cute_scaled_stages": stages,
                    "cute_scaled_persistent": persistent,
                }
            )
            for cluster, n, k, stages, persistent in variants
        ]
        if not env.config_spec.cute_mxfp8_mma_available:
            # The bn=64 seeds again with 16-row preparation tiles (twice the
            # transpose blocks; the 1024x2048x1024 winner), and again with the
            # preparation fused into the consumer (no workspace kernel).
            narrow = [seed for seed in seeds if seed.config["cute_scaled_tile_n"] == 64]
            seeds.extend(
                Config.from_dict(seed.config | {"cute_scaled_prepare_rows": 16})
                for seed in narrow
            )
            seeds.extend(
                Config.from_dict(seed.config | {"cute_scaled_prepare": "fused"})
                for seed in narrow
            )
            # ... and fused with 32-column epilogue chunks (the 512x1024x512
            # and 1024x2048x1024 winners).
            seeds.extend(
                Config.from_dict(
                    seed.config
                    | {"cute_scaled_prepare": "fused", "cute_scaled_epilogue_n": 32}
                )
                for seed in narrow
            )
            if (
                env.config_spec.tcgen05.direct_2d_scaled_offered
                and not batched_block_scaled_grid(env.config_spec)
            ):
                info = direct_2d_shape_and_dtype(env, device_ir, allow_static=True)
                if info is not None and paired_direct_tiles(
                    info[0], info[1], info[2], 256, 256
                ):
                    allow_tma = info[4]
                    itemsize = info[3].itemsize
                    paired_2d = []
                    for tma_out, epi_n, l2_g, pdl in (
                        (True, 32, 1, False),
                        (False, 64, 1, False),
                        (True, 32, 8, False),
                        (False, 64, 8, False),
                        (True, 32, 4, True),
                        (True, 32, 8, True),
                    ):
                        if tma_out and not allow_tma:
                            continue
                        st = nvfp4_max_stages(
                            256,
                            256,
                            2,
                            epi_n,
                            itemsize,
                            1,
                            operand_format="nvfp4",
                            output_stages=2 if tma_out else 1,
                        )
                        if st < 2:
                            continue
                        paired_2d.append(
                            Config.from_dict(
                                base
                                | {
                                    "cute_scaled_mma": True,
                                    "cute_collective_mma": False,
                                    "cute_scaled_cluster_m": 2,
                                    "cute_scaled_tile_n": 256,
                                    "cute_scaled_tile_k": 256,
                                    "cute_scaled_stages": st,
                                    "cute_scaled_persistent": True,
                                    "cute_scaled_prepare": "fused",
                                    "cute_scaled_epilogue_n": epi_n,
                                    ACCUMULATOR_STAGES: 2,
                                    TMA_OUTPUT_KEY: tma_out,
                                    L2_GROUP_M_KEY: l2_g,
                                    "cute_pdl": pdl,
                                }
                            )
                        )
                    seeds = paired_2d + seeds
        if env.config_spec.cute_mxfp8_fused_scales_available:
            fused_variants = (
                (2, 32, 256, 4, 64, True),
                (1, 32, 256, 4, 64, True),
                (2, 16, 256, 4, 64, True),
                (1, 16, 256, 4, 64, True),
                (1, 32, 256, 4, 128, True),
                (2, 32, 256, 5, 64, True),
                (2, 224, 128, 6, 128, False),
                (2, 128, 256, 4, 128, False),
                (1, 128, 128, 8, 64, False),
            )
            seeds = [
                Config.from_dict(seed.config | {"cute_scaled_fused_scales": True})
                for seed in seeds
            ] + seeds
            seeds = [
                Config.from_dict(
                    base
                    | {
                        "cute_scaled_mma": True,
                        "cute_collective_mma": False,
                        "cute_scaled_fused_scales": True,
                        "cute_scaled_cluster_m": cluster,
                        "cute_scaled_tile_n": n,
                        "cute_scaled_tile_k": k,
                        "cute_scaled_stages": stages,
                        "cute_scaled_tile_m": m,
                        "cute_scaled_swap_ab": swap,
                        "cute_scaled_persistent": True,
                    }
                )
                for cluster, n, k, stages, m, swap in fused_variants
            ] + seeds
            compact_seeds = [
                Config.from_dict(seed.config | {"cute_scaled_compact_m": True})
                for seed in seeds
                if seed.config.get("cute_scaled_fused_scales") is True
                and _seed_geometry_int(seed.config, "cute_scaled_tile_m", 128) < 128
            ]
            compact_variants = (
                (1, 16, 256, 2, 32),
                (2, 16, 256, 4, 32),
                (1, 16, 128, 8, 32),
                (2, 16, 128, 12, 64),
                (1, 32, 128, 8, 64),
                (2, 32, 128, 12, 64),
            )
            compact_seeds += [
                Config.from_dict(
                    base
                    | {
                        "cute_scaled_mma": True,
                        "cute_collective_mma": False,
                        "cute_scaled_fused_scales": True,
                        "cute_scaled_compact_m": True,
                        "cute_scaled_cluster_m": cluster,
                        "cute_scaled_tile_n": n,
                        "cute_scaled_tile_k": k,
                        "cute_scaled_stages": stages,
                        "cute_scaled_tile_m": m,
                        "cute_scaled_swap_ab": True,
                        "cute_scaled_persistent": True,
                    }
                )
                for cluster, n, k, stages, m in compact_variants
            ]
            seeds = compact_seeds + seeds
            # Add joint geometries without changing the existing seed prefix.
            # N=8 is a one-CTA instruction choice, admitted only for this
            # proved packed MXFP8 contraction. Both K-window widths remain
            # independent choices; no workload dimensions select a geometry.
            joint_variants = (
                (1, 8, 128, 2, 64, True),
                (1, 8, 128, 8, 64, True),
                (1, 8, 128, 12, 64, True),
                (1, 8, 128, 2, 128, False),
                (1, 8, 128, 8, 128, False),
                (1, 8, 128, 12, 128, False),
                (1, 8, 256, 4, 64, True),
                (1, 8, 256, 8, 64, True),
                (1, 16, 128, 12, 128, False),
                (2, 16, 128, 12, 128, False),
            )
            for cluster, n, k, stages, m, compact in joint_variants:
                seed = Config.from_dict(
                    base
                    | {
                        "cute_scaled_mma": True,
                        "cute_collective_mma": False,
                        "cute_scaled_fused_scales": True,
                        "cute_scaled_compact_m": compact,
                        "cute_scaled_cluster_m": cluster,
                        "cute_scaled_tile_n": n,
                        "cute_scaled_tile_k": k,
                        "cute_scaled_stages": stages,
                        "cute_scaled_tile_m": m,
                        "cute_scaled_swap_ab": True,
                        "cute_scaled_persistent": True,
                    }
                )
                if seed not in seeds:
                    seeds.append(seed)
        if env.config_spec.cute_mxfp8_fused_scales_available:
            # Keep the restored high-stage profiles and admit the short-K
            # two-stage N8 pipeline independently of workload dimensions.
            seeds += [
                Config.from_dict(
                    base
                    | {
                        "cute_scaled_mma": True,
                        "cute_collective_mma": False,
                        "cute_scaled_fused_scales": True,
                        "cute_scaled_compact_m": True,
                        "cute_scaled_cluster_m": 1,
                        "cute_scaled_tile_n": 8,
                        "cute_scaled_tile_k": 256,
                        "cute_scaled_stages": 2,
                        "cute_scaled_tile_m": 64,
                        "cute_scaled_swap_ab": True,
                        "cute_scaled_persistent": persistent,
                    }
                )
                for persistent in (False, True)
            ]
        if env.config_spec.cute_mxfp8_sf_tma_available:
            from ...block_scaled_config import mxfp8_shared_memory_bytes

            shape = env.config_spec.cute_mxfp8_problem_shape
            assert shape is not None
            m, n, _k = shape
            sf_seeds = []
            candidates = [
                seed.config
                for seed in seeds
                if seed.config.get("cute_scaled_fused_scales") is True
            ]
            candidates += [
                base
                | {
                    "cute_scaled_mma": True,
                    "cute_collective_mma": False,
                    "cute_scaled_fused_scales": True,
                    "cute_scaled_compact_m": True,
                    "cute_scaled_cluster_m": 1,
                    "cute_scaled_tile_n": 32,
                    "cute_scaled_tile_k": 256,
                    "cute_scaled_stages": 2,
                    "cute_scaled_tile_m": 64,
                    "cute_scaled_swap_ab": True,
                    "cute_scaled_persistent": persistent,
                }
                for persistent in (False, True)
            ]
            for candidate in candidates:
                runtime_m = n if candidate.get("cute_scaled_swap_ab") else m
                smem = mxfp8_shared_memory_bytes(
                    runtime_m,
                    _seed_geometry_int(candidate, "cute_scaled_tile_m", 128),
                    _seed_geometry_int(candidate, "cute_scaled_tile_n"),
                    _seed_geometry_int(candidate, "cute_scaled_tile_k"),
                    _seed_geometry_int(candidate, "cute_scaled_stages"),
                    _seed_geometry_int(candidate, "cute_scaled_cluster_m"),
                    env.config_spec.cute_mxfp8_output_element_size,
                    compact_m=bool(candidate.get("cute_scaled_compact_m", False)),
                    sf_tma=True,
                )
                if smem <= 232448:
                    sf_seeds.append(
                        Config.from_dict(candidate | {"cute_scaled_sf_tma": True})
                    )
            seeds += sf_seeds
            inplace_candidates = candidates + [
                base
                | {
                    "cute_scaled_mma": True,
                    "cute_collective_mma": False,
                    "cute_scaled_fused_scales": True,
                    "cute_scaled_compact_m": False,
                    "cute_scaled_cluster_m": 2,
                    "cute_scaled_tile_n": 16,
                    "cute_scaled_tile_k": 128,
                    "cute_scaled_stages": 12,
                    "cute_scaled_tile_m": 128,
                    "cute_scaled_swap_ab": True,
                    "cute_scaled_persistent": persistent,
                }
                for persistent in (False, True)
            ]
            for candidate in inplace_candidates:
                runtime_m = n if candidate.get("cute_scaled_swap_ab") else m
                smem = mxfp8_shared_memory_bytes(
                    runtime_m,
                    _seed_geometry_int(candidate, "cute_scaled_tile_m", 128),
                    _seed_geometry_int(candidate, "cute_scaled_tile_n"),
                    _seed_geometry_int(candidate, "cute_scaled_tile_k"),
                    _seed_geometry_int(candidate, "cute_scaled_stages"),
                    _seed_geometry_int(candidate, "cute_scaled_cluster_m"),
                    env.config_spec.cute_mxfp8_output_element_size,
                    compact_m=bool(candidate.get("cute_scaled_compact_m", False)),
                    sf_tma=True,
                    sf_inplace=True,
                )
                if smem <= 232448:
                    seed = Config.from_dict(
                        candidate
                        | {"cute_scaled_sf_tma": True, "cute_scaled_sf_inplace": True}
                    )
                    if seed not in seeds:
                        seeds.append(seed)
            # Preserve the legal seed prefix and expose the six-stage compact
            # SF pipeline for both scheduler choices. The resource filter
            # below decides legality independently of workload dimensions.
            for persistent in (False, True):
                seed = Config.from_dict(
                    base
                    | {
                        "cute_scaled_mma": True,
                        "cute_collective_mma": False,
                        "cute_scaled_fused_scales": True,
                        "cute_scaled_sf_tma": True,
                        "cute_scaled_sf_inplace": True,
                        "cute_scaled_tile_m": 64,
                        "cute_scaled_tile_n": 32,
                        "cute_scaled_tile_k": 256,
                        "cute_scaled_stages": 6,
                        "cute_scaled_cluster_m": 1,
                        "cute_scaled_swap_ab": True,
                        "cute_scaled_compact_m": True,
                        "cute_scaled_persistent": persistent,
                    }
                )
                if seed not in seeds:
                    seeds.append(seed)
        if env.config_spec.cute_mxfp8_mma_available:
            from ...block_scaled_config import mxfp8_shared_memory_bytes

            shape = env.config_spec.cute_mxfp8_problem_shape
            assert shape is not None
            m, n, _k = shape
            # Drop only impossible hints, preserving the order and values of
            # every legal old seed and all independently selectable configs.
            seeds = [
                seed
                for seed in seeds
                if mxfp8_shared_memory_bytes(
                    n if seed.config.get("cute_scaled_swap_ab") else m,
                    _seed_geometry_int(seed.config, "cute_scaled_tile_m", 128),
                    _seed_geometry_int(seed.config, "cute_scaled_tile_n"),
                    _seed_geometry_int(seed.config, "cute_scaled_tile_k"),
                    _seed_geometry_int(seed.config, "cute_scaled_stages"),
                    _seed_geometry_int(seed.config, "cute_scaled_cluster_m"),
                    env.config_spec.cute_mxfp8_output_element_size,
                    compact_m=bool(seed.config.get("cute_scaled_compact_m", False)),
                    sf_tma=bool(seed.config.get("cute_scaled_sf_tma", False)),
                    sf_inplace=bool(seed.config.get("cute_scaled_sf_inplace", False)),
                )
                <= 232448
            ]
        if env.config_spec.cute_mxfp8_tma_output_available:
            from ...block_scaled_config import MXFP8_EPILOGUE_MODES
            from ...block_scaled_config import mxfp8_epilogue_supported
            from ...block_scaled_config import mxfp8_shared_memory_bytes

            shape = env.config_spec.cute_mxfp8_problem_shape
            assert shape is not None
            m, n, _k = shape
            candidates = [seed.config for seed in seeds]
            sf_modes = [(False, False)]
            if env.config_spec.cute_mxfp8_sf_tma_available:
                sf_modes += [(True, False), (True, True)]
            candidates += [
                base
                | {
                    "cute_scaled_mma": True,
                    "cute_collective_mma": False,
                    "cute_scaled_fused_scales": True,
                    "cute_scaled_compact_m": False,
                    "cute_scaled_cluster_m": 2,
                    "cute_scaled_tile_n": 224,
                    "cute_scaled_tile_k": 128,
                    "cute_scaled_stages": 6,
                    "cute_scaled_tile_m": 128,
                    "cute_scaled_swap_ab": False,
                    "cute_scaled_persistent": persistent,
                    "cute_scaled_sf_tma": sf_tma,
                    "cute_scaled_sf_inplace": sf_inplace,
                }
                for persistent in (True, False)
                for sf_tma, sf_inplace in sf_modes
            ]
            # Add joint pipeline/store choices after every existing legal seed.
            # Admission follows output metadata, packet and resource proofs;
            # problem dimensions select no geometry or algorithm.
            for candidate in candidates:
                for mode in tuple(MXFP8_EPILOGUE_MODES)[1:]:
                    if not mxfp8_epilogue_supported(
                        mode,
                        _seed_geometry_int(candidate, "cute_scaled_tile_n"),
                        _seed_geometry_int(candidate, "cute_scaled_tile_k"),
                        _seed_geometry_int(candidate, "cute_scaled_tile_m", 128),
                        swap_ab=bool(candidate.get("cute_scaled_swap_ab", False)),
                        fused_scales=bool(
                            candidate.get("cute_scaled_fused_scales", False)
                        ),
                        tma_output_available=True,
                    ):
                        continue
                    smem = mxfp8_shared_memory_bytes(
                        m,
                        _seed_geometry_int(candidate, "cute_scaled_tile_m", 128),
                        _seed_geometry_int(candidate, "cute_scaled_tile_n"),
                        _seed_geometry_int(candidate, "cute_scaled_tile_k"),
                        _seed_geometry_int(candidate, "cute_scaled_stages"),
                        _seed_geometry_int(candidate, "cute_scaled_cluster_m"),
                        env.config_spec.cute_mxfp8_output_element_size,
                        compact_m=False,
                        sf_tma=bool(candidate.get("cute_scaled_sf_tma", False)),
                        sf_inplace=bool(candidate.get("cute_scaled_sf_inplace", False)),
                        epilogue_mode=mode,
                    )
                    if smem <= 232448:
                        seed = Config.from_dict(
                            candidate | {"cute_scaled_epilogue_mode": mode}
                        )
                        if seed not in seeds:
                            seeds.append(seed)
        if batched_block_scaled_grid(env.config_spec):
            # Seed both ways to schedule a batch: concentrated work can favor
            # a full wave per product, balanced work can share the same wave.
            shape = batched_projection_shape(env, device_ir)
            if shape is None:
                return []
            batches, m_extent, n_extent, k_extent = shape
            available = env.config_spec.num_sm or 1
            # Both default starts use BM128/BN128, one CTA per cluster.
            tiles = ((m_extent + 127) // 128) * (n_extent // 128)
            shared = shared_batch_workers(
                available, batches, tiles, reserved=env.settings.persistent_reserved_sms
            )
            distinct = shared is not None and shared != available
            k = 128 if k_extent % 128 == 0 else 64
            batch_seeds = [
                Config.from_dict(
                    base
                    | {
                        "cute_scaled_mma": True,
                        "cute_collective_mma": False,
                        "cute_scaled_prepare": "fused",
                        "cute_scaled_cluster_m": 1,
                        "cute_scaled_tile_n": 128,
                        "cute_scaled_tile_k": k,
                        "cute_scaled_stages": 2,
                        "cute_scaled_persistent": policy,
                    }
                )
                for policy in ((True, "shared") if distinct else (True,))
            ]
            default_starts = batch_seeds.copy()
            # Preserve every older fused persistent seed whose complete
            # tile fits this batch, including BK256 and its epilogue choices.
            for seed in seeds:
                config = seed.config
                if (
                    config.get("cute_scaled_cluster_m") == 1
                    and config.get("cute_scaled_prepare") == "fused"
                    and config.get("cute_scaled_persistent") is True
                    and n_extent % _seed_geometry_int(config, "cute_scaled_tile_n") == 0
                    and k_extent % _seed_geometry_int(config, "cute_scaled_tile_k") == 0
                    and seed not in batch_seeds
                ):
                    batch_seeds.append(seed)
            # Keep the existing starts first. A direct BK64/BK128 scale
            # tile needs fewer than 256 transform threads for BN128.
            batch_seeds.extend(
                Config.from_dict(seed.config | {"cute_scaled_prepare": "fused_active"})
                for seed in default_starts
            )
            # A longer K reduction can fill a five-stage pipeline. Share its
            # workers across the batch, and keep the full team at BK256:
            # at this width "fused_active" compiles to the same instructions.
            for depth, epilogue in ((128, 64), (128, 32), (256, 64)):
                if (
                    shared is not None
                    and k_extent % depth == 0
                    and k_extent // depth >= 5
                ):
                    batch_seeds.append(
                        Config.from_dict(
                            default_starts[-1].config
                            | {
                                "cute_scaled_tile_k": depth,
                                "cute_scaled_prepare": (
                                    "fused_active" if depth == 128 else "fused"
                                ),
                                "cute_scaled_stages": 5,
                                "cute_scaled_epilogue_n": epilogue,
                            }
                        )
                    )
            # Paired-CTA seeds only apply to a dense result. An indirect
            # multi-destination epilogue retains its own single-CTA proof.
            if (
                available >= 2
                and k_extent >= 6 * 256
                and paired_direct_geometry(m_extent, n_extent, k_extent, 128, 256, 6)
                and sum(
                    node.target is language_store
                    for node in device_ir.graphs[device_ir.root_ids[0]].graph.nodes
                )
                == 1
            ):
                paired = batch_seeds[0].config | {
                    "cute_scaled_cluster_m": 2,
                    "cute_scaled_tile_k": 256,
                    "cute_scaled_stages": 6,
                }
                batch_seeds.append(Config.from_dict(paired))
                clusters = (m_extent // 256) * (n_extent // 128)
                paired_share = shared_batch_workers(
                    available,
                    batches,
                    clusters,
                    reserved=env.settings.persistent_reserved_sms,
                    cluster=2,
                )
                if paired_share is not None and paired_share != available:
                    batch_seeds.append(
                        Config.from_dict(paired | {"cute_scaled_persistent": "shared"})
                    )
            if possible_row_placement(env.config_spec):
                # Add just one source-equivalent comparison; the normal search
                # coordinate remains available at the other legal geometries.
                incumbent = batch_seeds[-1].config
                # Smaller panels repeat a row's routing lookup across more panels.
                # Seed both implementations at that width for long shared pipelines.
                if (
                    incumbent.get("cute_scaled_stages") == 5
                    and incumbent.get("cute_scaled_persistent") == "shared"
                ):
                    incumbent = incumbent | {"cute_scaled_epilogue_n": 32}
                    if Config.from_dict(incumbent) not in batch_seeds:
                        batch_seeds.append(Config.from_dict(incumbent))
                batch_seeds.append(Config.from_dict(incumbent | {ROUTE_WARP_KEY: True}))
                # The placing epilogue is the long part of a routed tile.
                # Where a worker has a successor tile, start once from the
                # second accumulator, which contracts it under that drain
                # (one CTA per tile).
                doubled = incumbent | {
                    ROUTE_WARP_KEY: True,
                    "cute_scaled_cluster_m": 1,
                }
                bn = _seed_geometry_int(doubled, "cute_scaled_tile_n")
                tile_count = (m_extent + 127) // 128 * (n_extent // bn)
                budget = available
                if doubled.get("cute_scaled_persistent") == "shared":
                    budget = (
                        shared_batch_workers(
                            available,
                            batches,
                            tile_count,
                            reserved=env.settings.persistent_reserved_sms,
                        )
                        or available
                    )
                if tile_count > budget and nvfp4_accumulator_schedule_fits(doubled):
                    batch_seeds.append(
                        Config.from_dict(doubled | {ACCUMULATOR_STAGES: 2})
                    )
            elif len(env.config_spec.store_indices) == 1:
                # Add one matched start only when a worker can have a successor
                # tile. The normal coordinate remains available on other tiles.
                for candidate in reversed(batch_seeds):
                    tile = candidate.config
                    cluster = _seed_geometry_int(tile, "cute_scaled_cluster_m")
                    bn = _seed_geometry_int(tile, "cute_scaled_tile_n")
                    m_tile = 128 * cluster
                    tile_count = (m_extent + m_tile - 1) // m_tile * (n_extent // bn)
                    budget = available
                    if tile.get("cute_scaled_persistent") == "shared":
                        budget = (
                            shared_batch_workers(
                                available,
                                batches,
                                tile_count,
                                reserved=env.settings.persistent_reserved_sms,
                                cluster=cluster,
                            )
                            or available
                        )
                    if (
                        tile_count > budget // cluster
                        and nvfp4_accumulator_schedule_fits(tile)
                    ):
                        batch_seeds.append(
                            Config.from_dict(tile | {ACCUMULATOR_STAGES: 2})
                        )
                        break
            # A wide cooperative tile reuses each 128-row A half across two
            # B scale pages. Keep earlier starts and only seed a long K loop
            # with repeated full panels; the regular coordinates admit others.
            if (
                available >= 2
                and n_extent >= 512
                and k_extent >= 5 * 256
                and len(env.config_spec.store_indices) == 1
                and not possible_row_placement(env.config_spec)
                and paired_direct_geometry(m_extent, n_extent, k_extent, 256, 256, 5)
            ):
                budget = shared_batch_workers(
                    available,
                    batches,
                    (m_extent // 256) * (n_extent // 256),
                    reserved=env.settings.persistent_reserved_sms,
                    cluster=2,
                )
                wide = default_starts[0].config | {
                    "cute_scaled_cluster_m": 2,
                    "cute_scaled_tile_n": 256,
                    "cute_scaled_tile_k": 256,
                    "cute_scaled_stages": 5,
                    "cute_scaled_persistent": (
                        "shared" if budget is not None and budget != available else True
                    ),
                }
                # The cooperative tile; all earlier starts and the default stay.
                batch_seeds.append(Config.from_dict(wide))
                # A paired-column GLU has adjacent gate/up lanes using the
                # same multiplier. Compare their paired store with the same
                # tile, only when every product can host a cluster.
                if (
                    budget is not None
                    and env.config_spec.tcgen05.gated_lane_pairs_available
                ):
                    batch_seeds.append(
                        Config.from_dict(
                            batch_seeds[-1].config
                            | {GATED_LANE_PAIRS_KEY: True, ROW_SCALE_REUSE_KEY: True}
                        )
                    )
            if (
                env.config_spec.cute_scaled_owned_rows
                and paired_direct_geometry(m_extent, n_extent, k_extent, 256, 256, 5)
                and available >= 2
                and n_extent >= 512
                and k_extent >= 5 * 256
            ):
                workers = shared_batch_workers(
                    available,
                    batches,
                    (m_extent // 256) * (n_extent // 256),
                    reserved=env.settings.persistent_reserved_sms,
                    cluster=2,
                )
                # Preserve the old starts. Both halves retain the finite
                # inverse-owner check and the original two BF16 destinations.
                batch_seeds.append(
                    Config.from_dict(
                        default_starts[0].config
                        | {
                            "cute_scaled_cluster_m": 2,
                            "cute_scaled_tile_n": 256,
                            "cute_scaled_tile_k": 256,
                            "cute_scaled_stages": 5,
                            "cute_scaled_persistent": "shared"
                            if workers is not None and workers != available
                            else True,
                            ROUTE_WARP_KEY: True,
                        }
                    )
                )
                # Several peer output columns share one row multiplier. Leave
                # the original checked route as the matched comparison.
                if workers is not None:
                    batch_seeds.append(
                        Config.from_dict(
                            batch_seeds[-1].config | {ROW_SCALE_REUSE_KEY: True}
                        )
                    )
            # After every earlier start: the single-wave tiles. Where SMs are
            # reserved and the budget has no share for every product, they
            # are asked for the schedule that divides a batch, the pool where
            # the batch may take it: the one that stays inside the budget.
            # They exist on K tiles of 128 or 256 elements: a kernel whose K
            # holds neither keeps no start under such a reservation, and its
            # search samples the pool.
            batch_seeds.extend(
                seed
                for seed in cls.single_wave_seeds(
                    env,
                    device_ir,
                    default_starts[0].config,
                    shape,
                    distinct or shared is None,
                )
                if seed not in batch_seeds
            )
            reserved = env.settings.persistent_reserved_sms
            if reserved:
                # A reservation holds for the whole launch: a start whose
                # products can neither divide the budget nor pool it would
                # be declined (``_plan_block_scaled``).
                batch_seeds = [
                    seed
                    for seed in batch_seeds
                    if _launch_stays_in_budget(seed.config, shape, available, reserved)
                ]
            return batch_seeds
        return seeds
