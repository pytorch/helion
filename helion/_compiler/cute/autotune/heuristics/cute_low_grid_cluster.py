from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from ....._utils import prev_power_of_2
from .....autotuner.config_fragment import EnumFragment
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from .cute import _cluster_takes_the_rows_beside
from .cute import _cute_static_block_extent
from .cute import _device_num_sm
from .cute import _is_canonical_sole_row_reduction
from .cute import _memory_accesses
from .cute_row_packets import _row_is_no_run_of_packets

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from .....autotuner.config_spec import ReductionLoopSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteLowGridClusterHeuristic(AutotunerHeuristic):
    """Split the rows of a grid smaller than the machine across a cluster.

    A row reduction launches a CTA per row.  With fewer rows than SMs each
    CTA has an SM to itself and the others idle, so the kernel runs at the
    rate of the SMs its rows occupy.  Measured on B200:

    - one row of 8192 gathered bf16 logits (a masked NLL sum, timed under a
      per-call L2 flush) took 10.5 us on its one CTA and 6.6, 5.4, 4.6 and
      4.0 us with the row split over a thread-block cluster of 2, 4, 8 and
      16 CTAs (``cute_cluster_n``), each CTA rolling its slice in two
      chunks: 1.02 of the full search's config at 16.  This seed's config,
      16 CTAs with the slice in one chunk, read 4.2 us in the same process
      (1.07).  Cache hints left the one-CTA time at 10.4 us and dependent
      launch raised it to 13.6 us; the full search's config without its
      hints read 1.01 of itself and with one CTA 6.9;
    - the looped sum of 16 rows of 131072 fp32 read 4.1, 3.8, 3.1 and 3.0 us
      at 16, 32, 64 and 128 CTAs of the same 16384 threads in total.

    The cluster families seed that split for the rows their layouts fit:
    rows of 16384 elements or more (``CuteRolledClusterLadderHeuristic``,
    ``CuteMaskedRolledClusterHeuristic``) and rows read as register packets
    (``CuteRolledClusterPacketHeuristic``).  This seeds it where they leave
    a low grid without any cluster seed, as the reduction-tile narrow chunk
    on each CTA's slice:

    - the widest cluster that keeps the grid within the SMs (rows times
      cluster at most the SM count) and divides the row;
    - one row per CTA, and a chunk of one element per thread: the CTA's
      slice, or the most threads a reduction takes when the slice is
      longer.  The slice is a whole number of chunks of two warps or more
      (the cluster exchange combines across warps).

    It is the compiler's pick for such a row
    (``ConfigSpec.autotuner_lead_seeds``), appended after every other seed
    (``postprocess_seed_configs``).  On the masked NLL sum ``HeuristicSearch``
    returned a config at 2.6 of the full search's at 10 timed configs
    without this seed and at 1.1 with it (two searches, each read in two
    processes: 2.58 and 2.61 against 1.09 to 1.11), and at 1.01 and 1.10
    against 0.98 and 0.99 at 100, where the search reaches a cluster from
    the other seeds.

    Only where the compiler can prove the split is one the backend takes,
    and only for the structure that was measured (``_plan``):

    - a canonical row reduction with static extents, of rows longer than the
      threads of one CTA.  A shorter row is one trip of one CTA at an
      element per thread; its split was not measured.
    - the row tile the only axis of the kernel's one loop, so that the grid
      is the rows.  A second tile axis with a fixed block size is no block
      size of the config: its blocks multiply the grid the cluster is sized
      by, and with a block of several elements the backend keeps the reduce
      on its CTA.
    - the reduction along the stride-1 dim of every tensor it slices, at
      unit step.  A column sum's grid is its tiles, which
      ``CuteColumnPerSmHeuristic`` sizes to the SMs.
    - every reduction over the row a sum, max or min that accumulates in
      fp32, as on the measured rows.  A count of the valid elements beside
      the sum accumulates in int64 and a flag in int32: the cluster exchange
      carries those too (``reduction_emitter.CLUSTER_EXCHANGE_DTYPES``), but
      this seed was not measured on such rows, which keep their seeds.
    - no argmin or argmax and no atomic.
    - no race between the cluster's CTAs on memory the kernel writes, by
      the rule code generation applies to the seed
      (``lane_cluster_split.rolled_cluster_split_races``).  Every CTA runs
      the statements outside the rolled loop, so a row that loads what it
      stores there (``out[tile] = out[tile] + total``) races; the backend
      compiles such a config with one CTA per row, at the seed's chunk of
      threads in place of the narrow chunk's.

    Whether it fires depends on the SM count, so a kernel that passes the
    gates other than the SM count and the race rule keys its binding on the
    count (``register_facts``), one with too many rows for this device's
    SMs included: the kernel binds again on a device with more SMs, where
    it gets the seed.  That test is made before the seeds exist, so it keys
    more kernels than the count decides for: a row whose split races (the
    race rule is asked of the config a count picks) and a row that another
    family's cluster seeds keep this seed from at any count (a row of 65536
    elements has the cluster ladder's).
    """

    name = "cute_low_grid_cluster"
    backend = "cute"
    # The cluster is the SM count over the rows.
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    # The reductions this seed was measured on.  (The cluster exchange,
    # ``_cute_grouped_reduce_cluster``, combines products and flags too.)
    MEASURED_REDUCTIONS = ("sum", "max", "min")
    # Two warps: a reduce within one warp never leaves its CTA, and the
    # backend keeps such a config on one CTA.  With rows longer than a CTA's
    # 1024 threads and the knob's clusters of at most 16 a slice has 65
    # elements or more, so this binds only for a wider knob or a smaller
    # thread limit.
    MIN_THREADS = 64

    @classmethod
    def _measured_every_reduction(
        cls, env: CompileEnvironment, device_ir: DeviceIR, block_id: int
    ) -> bool:
        """Whether the kernel reduces over ``block_id`` and each of those
        reductions is a sum, max or min that accumulates in float32, as on the
        measured rows (the exchange also carries int32 and int64, which were
        not measured)."""
        # Lowering imports the runtime that registers these heuristics.
        from ....device_ir import ReductionLoopGraphInfo
        from ....inductor_lowering import ReductionLowering
        from ....reduction_strategy import reduction_acc_dtype

        found = False
        for info in device_ir.graphs:
            if isinstance(info, ReductionLoopGraphInfo):
                # The rolled form of the grid body's statements.
                continue
            for node in info.graph.nodes:
                lowering = node.meta.get("lowering")
                if (
                    not isinstance(lowering, ReductionLowering)
                    or env.canonical_block_id(lowering.block_index) != block_id
                ):
                    continue
                source = node.args[0] if node.args else None
                value = (
                    source.meta.get("val")
                    if isinstance(source, torch.fx.Node)
                    else None
                )
                result = node.meta.get("val")
                if (
                    lowering.reduction_type not in cls.MEASURED_REDUCTIONS
                    or not isinstance(value, torch.Tensor)
                    or not isinstance(result, torch.Tensor)
                    or reduction_acc_dtype(lowering.reduction_type, value, result)
                    != torch.float32
                ):
                    return False
                found = True
        return found

    @staticmethod
    def _reduces_along_rows(
        env: CompileEnvironment, device_ir: DeviceIR, block_id: int
    ) -> bool:
        """Whether every load and store is one of a tensor through plain
        indices, and each that slices the extent ``block_id`` reduces takes
        that slice on its tensor's stride-1 dim at unit step
        (``_row_is_no_run_of_packets``, which also declines a slice with a
        traced bound: ``y[:n]`` under dynamic shapes has no extent to
        compare).  A gather beside the slices addresses no dim with a slice
        and does not count."""
        return all(
            access is not None for access in _memory_accesses(device_ir)
        ) and not _row_is_no_run_of_packets(env, device_ir, block_id)

    @staticmethod
    def _seed(cluster: int, chunk: int) -> Config:
        """One row per CTA, rolled in chunks of ``chunk`` threads, across a
        cluster of ``cluster`` CTAs."""
        return Config.from_dict(
            {
                "block_sizes": [1],
                "reduction_loops": [chunk],
                "cute_cluster_n": cluster,
            }
        )

    @classmethod
    def _gated_split(
        cls, env: CompileEnvironment, device_ir: DeviceIR, *, on_device: bool
    ) -> tuple[int, int] | None:
        """``(cluster, chunk)`` of a kernel that passes every gate but the
        race rule: a canonical row reduction with static extents whose rows
        are longer than a CTA's threads, read along their stride-1 dim and
        reduced in fp32, whose row tile, which takes one row per CTA, is the
        only axis of the kernel's one loop, and whose rows a cluster splits
        into whole chunks within the SMs of the kernel's device (``_split``).
        With ``on_device`` false the SM count is no gate, and the split is
        the knob's widest that divides the row so."""
        spec = env.config_spec
        capability = spec.target_device_capability
        if (
            not _is_canonical_sole_row_reduction(env, device_ir)
            or device_ir.has_atomic_ops()
            or spec.cute_indexed_reduction_block_ids
            or capability is None
            or capability < (9, 0)
            or spec.max_reduction_threads is None
        ):
            return None
        reduction = cast("ReductionLoopSpec", spec.reduction_loops[0])
        if not _cluster_takes_the_rows_beside(env, device_ir, reduction.block_id):
            return None
        row_block_id = spec.block_sizes[0].block_id
        # The grid is the rows: the row tile is the only axis of the
        # kernel's one loop, counting an axis with a fixed block size (which
        # has no entry in ``block_sizes``).  Loops on one registered block
        # size are one path, so the roots are counted too.
        if len(device_ir.root_ids) != 1 or spec.cute_tile_loop_paths != (
            ((row_block_id,),),
        ):
            return None
        rows = _cute_static_block_extent(env, row_block_id)
        extent = env.specialize_expr(env.block_sizes[reduction.block_id].numel)
        row_domain = spec.block_sizes[0]._fragment(spec)
        if (
            rows is None
            or rows <= 0
            or not isinstance(extent, (int, sympy.Integer))
            # A row one CTA holds at an element per thread runs in one trip:
            # no CTA waits on its SM for the next chunk.
            or int(extent) <= spec.max_reduction_threads
            or not row_domain.low <= 1 <= row_domain.high
            # A dim kept persistent rolls for no chunk, and the race rule is
            # asked of a config that rolls the row.
            or reduction.pinned
        ):
            return None
        num_sm = None
        if on_device:
            num_sm = _device_num_sm(env)
            if num_sm is None:
                return None
        split = cls._split(spec, rows, int(extent), num_sm)
        # The walks of the kernel's graphs come last: most row reductions
        # have more rows than any cluster keeps within a device's SMs.
        if (
            split is None
            or not cls._reduces_along_rows(env, device_ir, reduction.block_id)
            or not cls._measured_every_reduction(env, device_ir, reduction.block_id)
        ):
            return None
        return split

    @classmethod
    def _split(
        cls, spec: ConfigSpec, rows: int, extent: int, num_sm: int | None
    ) -> tuple[int, int] | None:
        """``(cluster, chunk)``: the widest cluster of the knob's that keeps
        ``rows`` times the cluster within ``num_sm`` SMs (within any count,
        for ``None``) and divides the row of ``extent`` elements into slices
        of whole chunks, a chunk being an element per thread of two warps or
        more."""
        assert spec.max_reduction_threads is not None
        reduction = cast("ReductionLoopSpec", spec.reduction_loops[0])
        cluster_domain = spec._flat_fields().get("cute_cluster_n")
        if not isinstance(cluster_domain, EnumFragment):
            return None
        chunks = reduction._flat_fragment(spec)
        clusters = sorted(
            (
                choice
                for choice in cluster_domain.search_values() or ()
                if isinstance(choice, int)
            ),
            reverse=True,
        )
        for cluster in clusters:
            if (
                cluster < 2
                or (num_sm is not None and rows * cluster > num_sm)
                or extent % cluster
            ):
                continue
            slice_len = extent // cluster
            chunk = prev_power_of_2(slice_len, spec.max_reduction_threads)
            if (
                chunk >= cls.MIN_THREADS
                and slice_len % chunk == 0
                and chunks.low <= chunk <= chunks.high
            ):
                return cluster, chunk
        return None

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int] | None:
        """``(cluster, chunk)`` for a row reduction the cluster exchange
        combines, of rows longer than a CTA's threads that a cluster of two
        or more CTAs keeps within the SMs and the backend splits across it."""
        # Its ``helion.language`` imports lead back to these heuristics.
        from ...lane_cluster_split import rolled_cluster_split_races

        spec = env.config_spec
        plan = cls._gated_split(env, device_ir, on_device=True)
        if plan is None or rolled_cluster_split_races(
            device_ir,
            spec.normalized_config(cls._seed(*plan)),
            spec.reduction_loops[0].block_id,
        ):
            return None
        return plan

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, for every kernel that passes the gates other than
        the SM count and the race rule (``_gated_split`` within any count),
        whatever the other families seed; none with the heuristics
        disabled, which seed nothing."""
        if (
            env.settings.disable_autotuner_heuristics
            or cls._gated_split(env, device_ir, on_device=False) is None
        ):
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        plan = cls._plan(env, device_ir)
        return None if plan is None else cls._seed(*plan)


def low_grid_cluster_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> list[Config]:
    """``CuteLowGridClusterHeuristic``'s seed for a kernel none of ``seeds``,
    the seeds of every other heuristic, splits across a cluster."""
    if any(seed.config.get("cute_cluster_n", 1) != 1 for seed in seeds):
        return []
    seed = CuteLowGridClusterHeuristic.get_seed_config(env, device_ir)
    return [] if seed is None else [seed]
