# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Structured inter-phase GPU synchronization plan for merged tcgen05 roots.

When ``tcgen05_merge_roots=True`` merges an all-GEMM ``hl.barrier()`` chain
with proved ``(producer, consumer, dep_part)`` edges
(``materialized_mma._analyze_region_phase_deps``), ``_generate_ordered_phases``
attaches one :class:`MergedPhaseSyncPlan` per stage before stage codegen:

- Each stage registers the shared workspace pointer parameter
  (``MERGED_SYNC_PARAM``) once and emits its own TMA ready-flag prelude,
  consumer TMA-warp acquire polls (right ahead of ``dep_part``), and producer
  release / consumer self-resetting epilogue bookkeeping directly from typed
  compiler facts.
- ``merged_roots`` then merges the stages normally, deduplicates the shared
  sync wrapper plan, and emits the resolved module-level tile-count constants
  (``_TCGEN05_SYNC_TARGET_<p>`` and ``_TCGEN05_SYNC_RESET_<p>``) without any
  ``ast.unparse`` role scraping or post-hoc AST mutation.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .... import exc
from ..tcgen05_constants import TCGEN05_EPILOG_SYNC_BARRIER_ID

if TYPE_CHECKING:
    from collections.abc import Sequence

MERGED_SYNC_PLAN_KIND = "helion_tcgen05_merged_sync"
MERGED_SYNC_PARAM = "_tcgen05_merged_sync"
MERGED_SYNC_PTR_VAR = "_tcgen05_sync_ptr"


def validate_phase_deps(
    num_stages: int,
    phase_deps: Sequence[tuple[int, int, int]],
    *,
    part_counts: Sequence[int] | None = None,
) -> None:
    """Validate proved ``(producer, consumer, dep_part)`` edges.

    ``dep_part`` must be ``>= 0`` and strictly less than ``part_counts[consumer]``
    when per-stage K-part counts are known.
    """
    for producer, consumer, dep_part in phase_deps:
        max_parts = (
            part_counts[consumer]
            if part_counts is not None and 0 <= consumer < len(part_counts)
            else None
        )
        if not (
            0 <= producer < consumer < num_stages
            and dep_part >= 0
            and (max_parts is None or dep_part < max_parts)
        ):
            raise exc.InvalidConfig(
                "tcgen05_merge_roots: invalid inter-phase dependency edge"
            )


def sync_target_const(producer: int) -> str:
    """Module-level integer constant for producer ``producer``'s tile count."""
    return f"_TCGEN05_SYNC_TARGET_{producer}"


def sync_reset_const(producer: int) -> str:
    """Module-level integer constant for producer ``producer``'s consumer count."""
    return f"_TCGEN05_SYNC_RESET_{producer}"


def _ready_var(producer: int) -> str:
    return f"_tcgen05_dep_ready_p{producer}"


@dataclass(frozen=True)
class MergedPhaseSyncPlan:
    """Per-stage structured inter-phase sync plan for a merged tcgen05 launch."""

    stage_index: int
    num_stages: int
    # All producer stage indices across the merged launch (initialized in every
    # stage's TMA role prelude so ``merged_roots._merge_blocks`` shares them).
    all_producers: tuple[int, ...]
    # ``(producer, dep_part)`` edges awaited by this stage's TMA warp.
    waits: tuple[tuple[int, int], ...]
    # Whether this stage publishes completion counters from its epilogue.
    is_producer: bool
    # Producer stages whose completion/reset counter pair this consumer resets
    # once all dependent consumer tiles finish.
    reset_producers: tuple[int, ...]
    sync_param: str = MERGED_SYNC_PARAM
    sync_ptr_var: str = MERGED_SYNC_PTR_VAR

    def waits_for_part(self, dep_part: int) -> tuple[int, ...]:
        """Producer stages this stage must poll before K-part ``dep_part``."""
        return tuple(p for p, part in self.waits if part == dep_part)


def build_stage_sync_plans(
    num_stages: int,
    phase_deps: Sequence[tuple[int, int, int]],
    *,
    part_counts: Sequence[int] | None = None,
) -> tuple[MergedPhaseSyncPlan, ...]:
    """Build one :class:`MergedPhaseSyncPlan` per stage from proved
    ``(producer, consumer, dep_part)`` edges."""
    if not phase_deps:
        return ()
    validate_phase_deps(num_stages, phase_deps, part_counts=part_counts)
    all_producers = tuple(sorted({p for p, _c, _dp in phase_deps}))
    producer_set = set(all_producers)
    waits_by_stage: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    resets_by_stage: dict[int, list[int]] = collections.defaultdict(list)
    for producer, consumer, dep_part in phase_deps:
        waits_by_stage[consumer].append((producer, dep_part))
        if producer not in resets_by_stage[consumer]:
            resets_by_stage[consumer].append(producer)
    return tuple(
        MergedPhaseSyncPlan(
            stage_index=stage,
            num_stages=num_stages,
            all_producers=all_producers,
            waits=tuple(waits_by_stage.get(stage, ())),
            is_producer=stage in producer_set,
            reset_producers=tuple(resets_by_stage.get(stage, ())),
        )
        for stage in range(num_stages)
    )


def emit_sync_ptr_line(plan: MergedPhaseSyncPlan) -> str:
    """Shared kernel-setup pointer cast from the int64 sync workspace arg."""
    return (
        f"{plan.sync_ptr_var} = cute.make_ptr("
        f"cutlass.Int32, cutlass.Int64({plan.sync_param}), "
        "cute.AddressSpace.gmem, assumed_align=16)"
    )


def emit_tma_ready_init_lines(plan: MergedPhaseSyncPlan) -> list[str]:
    """TMA-role prelude lines initializing per-producer cached ready flags."""
    return [f"{_ready_var(p)} = cutlass.Boolean(False)" for p in plan.all_producers]


def emit_tma_wait_lines(plan: MergedPhaseSyncPlan, dep_part: int = 0) -> list[str]:
    """Cached GPU-scope acquire poll lines for every producer awaited before
    ``dep_part``."""
    producers = plan.waits_for_part(dep_part)
    if not producers:
        return []
    lines: list[str] = []
    for producer in producers:
        ready = _ready_var(producer)
        target = sync_target_const(producer)
        cnt_var = f"_tcgen05_dep_cnt_p{producer}"
        lines.extend(
            [
                f"if not {ready}:",
                (
                    f"    {cnt_var} = cute.arch.load("
                    f"{plan.sync_ptr_var} + cutlass.Int32({producer}), "
                    "cutlass.Int32, sem='acquire', scope='gpu')"
                ),
                f"    while {cnt_var} < cutlass.Int32({target}):",
                (
                    f"        {cnt_var} = cute.arch.load("
                    f"{plan.sync_ptr_var} + cutlass.Int32({producer}), "
                    "cutlass.Int32, sem='acquire', scope='gpu')"
                ),
                "    cute.arch.fence_proxy('async.global')",
                f"    {ready} = cutlass.Boolean(True)",
            ]
        )
    return lines


def emit_epi_sync_lines(
    plan: MergedPhaseSyncPlan,
    *,
    epi_warp_count: int,
    has_tma_store: bool,
    has_simt_store: bool,
    grouped_epilogue: bool,
    has_store_warp: bool,
    has_aux_producer_warp: bool,
    has_cp_async_aux: bool,
    has_store_fanout: bool,
) -> list[str]:
    """Validate epilogue structure from typed compiler facts and emit producer
    completion release + consumer self-resetting counter bookkeeping."""
    if not plan.is_producer and not plan.reset_producers:
        return []
    if epi_warp_count != 4:
        raise exc.InvalidConfig(
            "tcgen05_merge_roots: inter-phase sync requires a single 4-warp "
            f"epilogue group (got {epi_warp_count * 32} threads)"
        )
    if (
        grouped_epilogue
        or has_store_warp
        or has_aux_producer_warp
        or has_cp_async_aux
        or has_store_fanout
    ):
        raise exc.InvalidConfig(
            "tcgen05_merge_roots: inter-phase sync does not support multi-group, "
            "store-warp, C-input-warp, fanout, or cp.async-aux epilogues"
        )
    if plan.is_producer and not (has_tma_store or has_simt_store):
        raise exc.InvalidConfig(
            "tcgen05_merge_roots: producer stage uses an unsupported store "
            "epilogue for inter-phase sync"
        )
    warp0_test = "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(0)"
    lines: list[str] = []
    if plan.is_producer:
        if has_simt_store:
            # Synchronize all 4 epilogue warps before warp 0 publishes completion
            # (covers both pure SIMT and hybrid full-TMA + fringe-SIMT stores).
            lines.append(
                f"cute.arch.barrier(barrier_id={TCGEN05_EPILOG_SYNC_BARRIER_ID}, "
                "number_of_threads=128)"
            )
        lines.append(f"if {warp0_test}:")
        if has_tma_store:
            lines.extend(
                [
                    "    cute.arch.cp_async_bulk_wait_group(0, read=False)",
                    "    cute.arch.fence_proxy('async.global')",
                ]
            )
        lines.extend(
            [
                "    cute.arch.fence_acq_rel_gpu()",
                "    with cute.arch.elect_one():",
                (
                    f"        cute.arch.atomic_add("
                    f"{plan.sync_ptr_var} + cutlass.Int32({plan.stage_index}), "
                    "cutlass.Int32(1), sem='release', scope='gpu')"
                ),
            ]
        )
    if plan.reset_producers:
        lines.extend([f"if {warp0_test}:", "    with cute.arch.elect_one():"])
        for producer in plan.reset_producers:
            old_var = f"_tcgen05_cons_old_p{producer}"
            reset_slot = plan.num_stages + producer
            reset_const = sync_reset_const(producer)
            lines.extend(
                [
                    (
                        f"        {old_var} = cute.arch.atomic_add("
                        f"{plan.sync_ptr_var} + cutlass.Int32({reset_slot}), "
                        "cutlass.Int32(1), sem='acq_rel', scope='gpu')"
                    ),
                    f"        if {old_var} == cutlass.Int32({reset_const} - 1):",
                    (
                        "            cute.arch.atomic_and("
                        f"{plan.sync_ptr_var} + cutlass.Int32({producer}), "
                        "cutlass.Int32(0), sem='relaxed', scope='gpu')"
                    ),
                    (
                        "            cute.arch.atomic_and("
                        f"{plan.sync_ptr_var} + cutlass.Int32({reset_slot}), "
                        "cutlass.Int32(0), sem='relaxed', scope='gpu')"
                    ),
                ]
            )
    return lines


def resolved_sync_constants(
    phase_deps: Sequence[tuple[int, int, int]],
    counts: Sequence[int],
    cluster_m: int,
) -> list[tuple[str, int]]:
    """Compute resolved ``(name, value)`` module constants for the merged
    kernel from the per-stage tile ``counts`` and ``cluster_m``."""
    consumers_of: dict[int, set[int]] = collections.defaultdict(set)
    for producer, consumer, _part in phase_deps:
        consumers_of[producer].add(consumer)
    constants: list[tuple[str, int]] = []
    for producer in sorted(consumers_of):
        prod_tiles = counts[producer] * cluster_m
        cons_tiles = sum(counts[c] * cluster_m for c in consumers_of[producer])
        if prod_tiles <= 0 or cons_tiles <= 0:
            raise exc.InvalidConfig(
                f"tcgen05_merge_roots: producer root {producer} has zero sync tiles"
            )
        constants.extend(
            (
                (sync_target_const(producer), prod_tiles),
                (sync_reset_const(producer), cons_tiles),
            )
        )
    return constants
