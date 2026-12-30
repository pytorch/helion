"""Seeds for a row that a kernel scans in packets (``cute/packet_scans.py``)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import cast

from ....._utils import prev_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...packet_scans import plan_packet_scan
from ...thread_budget import MAX_THREADS_PER_BLOCK
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CutePacketScanHeuristic(AutotunerHeuristic):
    """Two layouts of a scanned row (``LAYOUTS``): as many threads as one round has work
    for, up to a limit, that take two packets in a round, or one.

    ``torch.cumsum`` of fp32 rows on a GB300 (us, a graph of 8 launches), as the packets
    of a round x the threads of a row (x the rows of a block), of all layouts of 32 to
    1024 threads, 1 to 4 packets and 1 to 8 rows; the lanes are the best of the other
    layout, and ``torch.compile`` is the faster of its default and of ``max_autotune``
    with ``coordinate_descent_tuning``:

        rows x columns   packets   best                     lanes   torch.compile
        4096 x 4096      20.6      2 x 256                   24.3            21.4
                         20.9      1 x 512
        512 x 65536      42.7      2 x 1024, 2 x 256          168            45.5
                         42.8      1 x 512
        65536 x 512      39.1      1 x 64 (x 8)              40.4            40.3
                         39.7      2 x 32 (x 2 to 8)
        128 x 262144     54.0      2 x 1024                   691            47.2
                         69.2      1 x 1024
    """

    name = "cute_packet_scan"
    backend = "cute"
    priority = 118
    # The base default has a warp take 32 elements of a row in a round, or one thread walk
    # a row whose scan reads a computed value: 11 ms for ``cumsum(x) / x.sum()`` over the
    # rows of 4096 x 4096, and 21 us with this seed.
    promote_seed_to_default = True

    #: (Packets of a round, threads at most.)
    LAYOUTS = ((2, MAX_THREADS_PER_BLOCK), (1, 512))
    # A block of several rows has at most these threads and these rows, and there are as
    # many blocks for each SM.
    SHARED_BLOCK_THREADS = 512
    ROWS = 8
    BLOCKS_PER_SM = 4

    CACHE_SPECIALIZATION_FACTS: ClassVar[
        frozenset[CompilerHeuristicSpecializationFact]
    ] = frozenset({"config_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_configs(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return None if seeds is None else seeds[0]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        spec = env.config_spec
        if not spec.cute_packet_scan_block_ids:
            return None
        (row,) = spec.cute_packet_scan_block_ids
        # The one root loop's; the others have a block of fixed size.
        tuned = spec.block_sizes.valid_block_ids()
        axes = [axis for axis in device_ir.grid_block_ids[0] if axis in tuned]
        sizes = [spec.block_sizes.block_id_lookup(axis) for axis in axes]
        fewest = {
            axis: size._fragment(spec).low
            for axis, size in zip(axes, sizes, strict=True)
        }
        # Every row of a block has its own threads.
        smallest = math.prod(
            (*fewest.values(), *spec.cute_tile_fixed_block_sizes.values())
        )
        limit = MAX_THREADS_PER_BLOCK // smallest
        grid = math.prod(size.size_hint for size in sizes)
        rows = min(cls.ROWS, grid // (cls.BLOCKS_PER_SM * max(spec.num_sm, 1)))
        vectors = spec.cute_vector_widths.block_id_lookup(row)._fragment(spec)
        widest = max(cast("tuple[int, ...]", vectors.choices))
        # A vector that is no packet is cut into several.
        whole = plan_packet_scan(spec, row, limit, widest, 1)
        if whole is None:
            return None
        seeds: list[Config] = []
        for packets, most in cls.LAYOUTS:
            plan = plan_packet_scan(spec, row, min(most, limit), whole.width, packets)
            if plan is None:
                continue
            block = dict(fewest)
            if axes:
                last = axes[-1]
                others = smallest // fewest[last] * plan.threads
                shared = min(rows, cls.SHARED_BLOCK_THREADS // others)
                block[last] = max(block[last], prev_power_of_2(max(1, shared)))
            seeds.append(
                Config.from_dict(
                    {
                        "block_sizes": _seq_config_list(spec.block_sizes, block),
                        "num_threads": _seq_config_list(
                            spec.num_threads, {**block, row: plan.threads}
                        ),
                        "cute_vector_widths": _seq_config_list(
                            spec.cute_vector_widths, {row: plan.width}
                        ),
                        "cute_lane_unroll": plan.packets,
                        "cute_scan_warp_totals": True,
                    }
                )
            )
        return dedupe_configs(seeds) or None
