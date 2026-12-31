"""Additive coverage for a complete typed two-output native epilogue."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING
from typing import cast

import torch

from .....autotuner.compiler_coverage import MAX_COMPILER_COVERAGE_CONFIGS
from .....autotuner.compiler_coverage import CompilerCoverageGroup
from .....autotuner.compiler_coverage import CoverageDependency
from .....autotuner.compiler_coverage import CoverageWitness
from .....exc import InvalidConfig
from .....runtime.config import Config
from .....runtime.config import same_config_values
from ...epilogue_fanout import FANOUT_CONFIG_KEY
from ...epilogue_fanout import FANOUT_MODES
from ...epilogue_fanout import prove_paired_fanout
from ...epilogue_fanout import schedule_supported
from ...strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
from ...strategies import TCGEN05_STRATEGY_CONFIG_KEY
from ...strategies import TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY
from ...strategies import Tcgen05PersistenceModel
from ...strategies import Tcgen05Strategy
from ...tcgen05_config import facts
from ...tcgen05_config import repair
from ...tcgen05_config import smem
from ...tcgen05_config import surface
from ...tcgen05_constants import TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_AUX_LOAD_PLACEMENTS
from ...tcgen05_constants import TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_BEFORE_STORE
from ...tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP
from ...tcgen05_constants import TCGEN05_C_ACQUIRE_PLACEMENTS
from ...tcgen05_constants import TCGEN05_CLC_MAX_GRID_CLUSTERS
from ...tcgen05_constants import TCGEN05_CLUSTER_N2_SEED_L2_GROUPING
from ...tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_EPI_WARP_GROUP_CHOICES
from ...tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from ...tcgen05_constants import TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_N
from ...tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ...tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ...tcgen05_constants import TCGEN05_TWO_CTA_PAIR_BLOCK_NS
from ...tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ...epilogue_fanout import PairedFanoutPlan
    from ...tcgen05_config import CuteTcgen05Config


def _add_carriers(sources: list[Config], witnesses: Sequence[CoverageWitness]) -> None:
    """Append the carriers of ``witnesses`` that ``sources`` lacks, each once."""
    for carrier in (witness.carrier for witness in witnesses):
        if not any(same_config_values(carrier.config, each.config) for each in sources):
            sources.append(carrier)


def coverage_seed_carriers(spec: ConfigSpec) -> list[Config]:
    """The compiler seeds as coverage carriers: a promoted default may run a
    coverage group's mode (a transcendental epilogue's two epilogue warp
    groups, ``CuteTcgen05DefaultTileHeuristic``), and a carrier holds every
    group it does not declare at its legacy mode, or the population step
    refuses its witnesses; the epilogue warp groups' own coverage enumerates
    the groups on these carriers."""
    return [
        Config.from_dict(
            {
                key: value
                for key, value in deepcopy(seed.config).items()
                if key != TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
            }
        )
        for seed in spec.compiler_seed_configs
    ]


def register_epilogue_fanout_coverage(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    from .....language import matmul_ops
    from ...cute_mma import _trace_mma_to_stores

    spec = env.config_spec
    state = spec._cute_tcgen05_config
    host = device_ir.host_function
    if host is None or not state.search_enabled:
        return
    targets = (
        torch.ops.aten.addmm.default,
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.baddbmm.default,
        matmul_ops.dot,
    )
    plans = []
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target not in targets:
                continue
            with host:
                # Every store of the epilogue, the adopted stores of epilogue
                # inputs included: the pair is the whole store set.
                stores = _trace_mma_to_stores(node, device_ir.graphs)
                if stores is None:
                    continue
                plan = prove_paired_fanout(env, host, device_ir.graphs, stores, {node})
            if plan is not None:
                plans.append(plan)
    state.epilogue_fanout_plans = tuple(plans)
    if not plans:
        return

    # Reuse ordinary compiler carriers, ranked by native tile work then their
    # existing block vector (including contraction depth).
    # No old seed is inserted, removed, mutated or interleaved. The two C-ring
    # depths are the existing memory/register tradeoff for this recipe.
    carriers: list[Config] = []
    ordinary: list[Config] = []
    for candidate in coverage_seed_carriers(spec):
        try:
            spec.normalize(candidate)
        except InvalidConfig:
            # Existing seed lists can contain carriers for an earlier axis
            # namespace. Their ordinary search handling is unchanged; they
            # cannot prove a new additive witness for this complete schema.
            continue
        if not schedule_supported(candidate.config):
            continue
        # One-CTA seeds only. The CTA pair's fanout recipe enters the search
        # through the aux fragment hoist group, which builds a carrier per
        # admitted pair geometry (``_synthesized_pair_fanout_carriers``) and
        # reads this group's witnesses for its one-CTA slot; a machine-filling
        # 256x256 pair seed that the pair admission accepts (a 64-deep K tile
        # beside the shared C ring) would otherwise displace this group's
        # one-CTA geometry -- and the hoist group's -- with the pair's twin.
        if candidate.config.get("tcgen05_cluster_m", 1) != 1:
            continue
        ordinary.append(candidate)
        for stages in (4, 2):
            trial = Config.from_dict(
                deepcopy(candidate.config)
                | {
                    "tcgen05_c_stages": stages,
                    FANOUT_CONFIG_KEY: "shared",
                }
            )
            if not repair.epilogue_fanout_config_supported(state, trial.config):
                continue
            off_trial = Config.from_dict(
                deepcopy(candidate.config)
                | {
                    "tcgen05_c_stages": stages,
                    FANOUT_CONFIG_KEY: "off",
                }
            )
            try:
                spec.normalize(trial)
                spec.normalize(off_trial)
            except InvalidConfig:
                continue
            trial.config.pop(FANOUT_CONFIG_KEY)
            if trial not in carriers:
                carriers.append(trial)

    def rank(config: Config) -> tuple[int, tuple[int, ...], int]:
        blocks = config.block_sizes
        axes = plans[0].block_ids
        m = blocks[spec.block_sizes.block_id_to_index(axes[0])]
        n = blocks[spec.block_sizes.block_id_to_index(axes[1])]
        stages = config.config["tcgen05_c_stages"]
        assert type(stages) is int
        return m * n, tuple(blocks), stages

    carriers.sort(key=rank, reverse=True)
    if not carriers:
        # The ordinary seed builders cover single-output GEMMs (the pipeline
        # and full-tile facts need one store) and the machine-filling 256x256
        # CTA pairs, which carry the fanout through the hoist group's pair
        # carriers rather than here; a two-output kernel with more 128x128
        # tiles than SMs therefore has no one-CTA carrier although its fanout
        # is proved. Build one from the geometry.
        carriers = _synthesized_fanout_carriers(spec, state, plans)
    if not carriers:
        return

    # Keep one complete ordinary carrier, not merely one block vector: otherwise
    # distinct AB/ACC schedules with C4 could occupy both slots and displace C2.
    # At most four additions include any missing controls. The generic facility
    # enforces the same budget, vetoes and effectiveness check for every recipe.
    def without_c_stages(carrier: Config) -> dict[str, object]:
        return {
            key: value
            for key, value in carrier.config.items()
            if key != "tcgen05_c_stages"
        }

    chosen = [
        carrier
        for carrier in carriers
        if without_c_stages(carrier) == without_c_stages(carriers[0])
    ]
    assert len(chosen) <= 2
    # A second output-tile geometry where the four-witness budget has a free
    # slot (the largest tile's deep C ring overflowed SMEM): the finest
    # one-wave tile of the small-grid seeds, whose control is the seed itself.
    # The twins are never displaced: the C ring pipelines the epilogue
    # sub-tile stores inside one tile (both outputs' with the fanout), so the
    # deep ring has work to overlap at one tile per CTA too.
    if len(FANOUT_MODES) * (len(chosen) + 1) <= MAX_COMPILER_COVERAGE_CONFIGS:
        one_wave = _one_wave_fanout_carrier(state, carriers, chosen, ordinary)
        if one_wave is not None:
            chosen.append(one_wave)
    state.epilogue_fanout_search_enabled = True
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.epilogue_fanout",
            version=1,
            key=FANOUT_CONFIG_KEY,
            domain=FANOUT_MODES,
            legacy="off",
            witnesses=tuple(
                CoverageWitness(carrier, mode)
                for carrier in chosen
                for mode in FANOUT_MODES
            ),
        )
    )
    _register_materialized_aux_coverage(env)
    _register_pair_fanout_clc_coverage(env)


def _register_pair_fanout_clc_coverage(env: CompileEnvironment) -> None:
    """Register a 2-CTA CLC shared-fanout pair witness on ``c_acquire_placement``.

    ``cute.epilogue_fanout`` witnesses one-CTA carriers so the pair's deeper
    rings never displace them; ``register_aux_fragment_hoist_coverage`` and
    ``register_epi_warp_groups_coverage`` only run for exact-shape 2-D aux or
    few-tile epilogue-bound grids. Large multi-output GEMMs without 2-D aux
    (e.g. ``(pre, act)`` or ``(raw, pre, act)``) need a 2-CTA CLC pair carrier
    with ``tcgen05_epilogue_fanout='shared'`` so the shared C ring unlocks the
    deepest fitting ``256x256x64`` AB pipeline on ``2x2`` CLC without fallback-
    cluster body duplication.
    """
    fanout_acquire_modes = (
        TCGEN05_C_ACQUIRE_PLACEMENT_PRE_LOOP,
        TCGEN05_C_ACQUIRE_PLACEMENT_BEFORE_STORE,
    )

    spec = env.config_spec
    state = spec._cute_tcgen05_config
    if (
        state.materialized_matmul_block_ids
        or not state.epilogue_fanout_plans
        or not state.epilogue_fanout_search_enabled
        or state.matmul_has_leading_passthrough
        or not surface._plain_clc_persistence_search_enabled(state)
        or not surface._clc_persistence_search_enabled(state)
        or state.cluster_m2_search_constraints is None
        or state.cluster_m2_search_constraints.one_wave_only
        or "persistent_interleaved" not in state.allowed_pid_types
    ):
        return
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
    ):
        return
    m, n, k = extents
    assert m is not None and n is not None and k is not None
    bm_fragment, bn_fragment, bk_fragment = fragments
    bm, bn, bk = TCGEN05_TWO_CTA_BLOCK_M, TCGEN05_TWO_CTA_BLOCK_N, 64
    if (
        m % bm
        or n % bn
        or k % bk
        or not (
            bm_fragment.low <= bm <= bm_fragment.high
            and bn_fragment.low <= bn <= bn_fragment.high
            and bk_fragment.low <= bk <= bk_fragment.high
        )
    ):
        return
    blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if blocks is None:
        return
    ceiling = min(
        k // bk,
        smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=2),
    )
    ab_stages = next(
        (
            depth
            for depth in range(ceiling, 0, -1)
            if smem.default_layout_smem_fits(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=2,
                ab_stages=depth,
                c_stages=2,
                stage_rows=False,
                shared_fanout=True,
            )
        ),
        None,
    )
    if ab_stages is None:
        return
    values: dict[str, object] = {
        "block_sizes": blocks,
        "pid_type": "persistent_interleaved",
        "l2_groupings": [TCGEN05_TWO_CTA_SEED_L2_GROUPING],
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_layout_strategy": "default",
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_tvm_ffi_launch": False,
        TCGEN05_STRATEGY_CONFIG_KEY: (Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value),
        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
            Tcgen05PersistenceModel.CLC_PERSISTENT.value
        ),
        TCGEN05_WARP_SPEC_SCHEDULER_WARPS_KEY: 1,
        FANOUT_CONFIG_KEY: "shared",
    }
    if surface.fallback_cluster_search_enabled(state):
        values["tcgen05_fallback_cluster"] = False
    if surface._pdl_searched(state):
        values["cute_pdl"] = True
    if spec.supports_config_key("indexing"):
        values["indexing"] = ["tensor_descriptor"] * spec.indexing.length
    cn2_probe = dict(values)
    cn2_probe["tcgen05_cluster_n"] = 2
    cn2_probe["l2_groupings"] = [TCGEN05_CLUSTER_N2_SEED_L2_GROUPING]
    if repair._cluster_n2_n_tile_refusal(state, cn2_probe) is None:
        values = cn2_probe
    launched = repair._standalone_clc_launched_clusters(state, values)
    if launched is not None and launched > TCGEN05_CLC_MAX_GRID_CLUSTERS:
        return
    carrier: Config | None = None
    try:
        for mode in fanout_acquire_modes:
            trial = Config.from_dict(
                deepcopy(values) | {TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY: mode}
            )
            if not repair.epilogue_fanout_config_supported(state, trial.config):
                return
            spec.normalize(trial)
            if (
                trial.config.get(FANOUT_CONFIG_KEY) != "shared"
                or trial.config.get(
                    TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY,
                    fanout_acquire_modes[0],
                )
                != mode
            ):
                return
            if mode == fanout_acquire_modes[0]:
                carrier = trial
    except InvalidConfig:
        return
    assert carrier is not None
    carrier.config.pop(TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY, None)
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.epilogue_fanout_pair_clc",
            version=1,
            key=TCGEN05_C_ACQUIRE_PLACEMENT_CONFIG_KEY,
            domain=TCGEN05_C_ACQUIRE_PLACEMENTS,
            legacy=fanout_acquire_modes[0],
            witnesses=tuple(
                CoverageWitness(carrier, mode) for mode in fanout_acquire_modes
            ),
            dependencies=(
                CoverageDependency("cute.epilogue_fanout", FANOUT_CONFIG_KEY, "shared"),
            ),
        )
    )


def _register_materialized_aux_coverage(env: CompileEnvironment) -> None:
    """Append one complete paired carrier with both auxiliary placements.

    The old seed prefix, default and fanout controls remain intact. Tile and
    pipeline choices depend on each proved region's output role; the strict
    normalizer checks all extents, complete memory budgets and dependencies.
    """
    spec = env.config_spec
    state = spec._cute_tcgen05_config
    axes = state.materialized_matmul_block_ids
    plans = state.epilogue_fanout_plans
    if (
        len(axes) < 2
        or not plans
        or not all(plan.pre_wait_aux_safe for plan in plans)
        or not any(
            chain.auxiliary_tensor_loads for plan in plans for chain in plan.chains
        )
        or not spec.compiler_seed_configs
    ):
        return
    carrier = coverage_seed_carriers(spec)[0]
    blocks = carrier.block_sizes.copy()
    ab_stages = []
    c_stages = []
    for triple in axes:
        paired = any(plan.block_ids == triple[:2] for plan in plans)
        tile = (256, 128, 64) if paired else (128, 256, 128)
        for block_id, value in zip(triple, tile, strict=True):
            blocks[spec.block_sizes.block_id_to_index(block_id)] = value
        ab_stages.append(8 if paired else 4)
        c_stages.append(2 if paired else 4)
    carrier.config.update(
        block_sizes=blocks,
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_cta_group="two",
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
        tcgen05_epilogue_fanout="shared",
        tcgen05_region_ab_stages=ab_stages,
        tcgen05_region_c_stages=c_stages,
        tcgen05_materialized_pdl=True,
        tcgen05_c_acquire_placement="before_store",
    )
    try:
        spec.normalize(carrier)
    except InvalidConfig:
        return
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.materialized_fanout_aux_placement",
            version=1,
            key=TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY,
            domain=TCGEN05_AUX_LOAD_PLACEMENTS,
            legacy=TCGEN05_AUX_LOAD_PLACEMENTS[0],
            witnesses=tuple(
                CoverageWitness(carrier, mode) for mode in TCGEN05_AUX_LOAD_PLACEMENTS
            ),
            dependencies=(
                CoverageDependency("cute.epilogue_fanout", FANOUT_CONFIG_KEY, "shared"),
            ),
        )
    )


def _fits_one_wave(state: CuteTcgen05Config, config: Config) -> bool:
    """Whether the carrier's output grid has at most one tile per SM.

    Static extents only (a dynamic grid is not known to fit); a leading
    passthrough (batch) axis multiplies the tile count as the small-grid
    seeds count it, and a CTA cluster occupies one SM per CTA.
    """
    extents = state.matmul_compile_time_static_extents
    indices = facts._matmul_block_indices(state)
    if (
        extents is None
        or indices is None
        or state.device_sm_count <= 0
        or any(value is None or value <= 0 for value in extents)
    ):
        return False
    m, n, _k = extents
    assert m is not None and n is not None
    bm = config.block_sizes[indices[0]]
    bn = config.block_sizes[indices[1]]
    tiles = state.matmul_leading_work_multiplier * -(-m // bm) * -(-n // bn)
    cluster_m = config.config.get("tcgen05_cluster_m", 1)
    cluster_n = config.config.get("tcgen05_cluster_n", 1)
    assert type(cluster_m) is int and type(cluster_n) is int
    return tiles * cluster_m * cluster_n <= state.device_sm_count


def _one_wave_fanout_carrier(
    state: CuteTcgen05Config,
    carriers: Sequence[Config],
    chosen: Sequence[Config],
    ordinary: Sequence[Config],
) -> Config | None:
    """The finest one-wave tile among the seed-derived carriers.

    The twins witness the fanout at the largest native tile. A problem with
    fewer 128x128 tiles than SMs is also seeded with small one-CTA tiles
    (``_small_grid_seed_configs``), which spread the operand re-reads over
    more SMs but pay the per-CTA prologue again once their grid needs a
    second wave. The fanout saves per-tile epilogue work, so its second
    geometry is the finest tile whose grid still fits one wave -- the squarer
    tile on a tie, reading fewer operand rows per tile. The carrier is the
    seed's own C-ring depth where that twin exists (its ``off`` control is
    then already in the population), else the shallow twin. None where no
    other carrier's grid fits one wave.
    """
    indices = facts._matmul_block_indices(state)
    if indices is None:
        return None
    m_index, n_index, k_index = indices
    taken = _carrier_geometry(chosen[0], k_index)
    candidates = [
        carrier
        for carrier in carriers
        if _carrier_geometry(carrier, k_index) != taken
        and _fits_one_wave(state, carrier)
    ]
    if not candidates:
        return None

    def rank(config: Config) -> tuple[int, int, tuple[int, ...]]:
        bm = config.block_sizes[m_index]
        bn = config.block_sizes[n_index]
        return bm * bn, bm + bn, tuple(config.block_sizes)

    best = min(candidates, key=rank)
    geometry = _carrier_geometry(best, k_index)
    twins = [
        carrier
        for carrier in candidates
        if _carrier_geometry(carrier, k_index) == geometry
    ]
    for carrier in twins:
        if carrier in ordinary:
            return carrier
    return min(twins, key=lambda carrier: carrier.config["tcgen05_c_stages"])


def _synthesized_fanout_carriers(
    spec: ConfigSpec, state: CuteTcgen05Config, plans: Sequence[PairedFanoutPlan]
) -> list[Config]:
    """One-CTA full-tile carriers for a proved fanout no compiler seed carries.

    Geometry only: the 128x128 one-CTA tile (whole tiles of the fanout's
    output), the narrowest 16-bit-friendly K tile the search admits (64, then
    128), persistent interleaved role-local warps, and the deepest AB ring
    the whole static arena -- including the shared C ring (and every output's
    C ring for the off witness) -- fits next to the deep C ring; the shallow-C
    twin keeps that depth so the pair differs in ``tcgen05_c_stages`` alone,
    as the seed-derived carriers do. Each carrier passes the same schedule, fanout-admission and strict-normalization
    checks as a seed-derived one.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
    ):
        return []
    m, n, k = extents
    assert m is not None and n is not None and k is not None
    bm_fragment, bn_fragment, bk_fragment = fragments
    bm, bn = 128, 128
    if (
        m % bm
        or n % bn
        or not bm_fragment.low <= bm <= bm_fragment.high
        or not bn_fragment.low <= bn <= bn_fragment.high
    ):
        return []
    bk = next(
        (
            value
            for value in (64, 128)
            if k % value == 0 and bk_fragment.low <= value <= bk_fragment.high
        ),
        None,
    )
    if bk is None:
        return []
    blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
    if blocks is None:
        return []
    ceiling = min(
        k // bk, smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=1)
    )
    ab_stages = next(
        (
            depth
            for depth in range(ceiling, 0, -1)
            if smem.default_layout_smem_fits(
                state,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=1,
                ab_stages=depth,
                c_stages=4,
                stage_rows=False,
            )
        ),
        None,
    )
    if ab_stages is None:
        return []
    candidate = Config(
        block_sizes=blocks,
        pid_type="persistent_interleaved",
        tcgen05_cta_group="auto",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=ab_stages,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=4,
        tcgen05_num_epi_warps=4,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    try:
        spec.normalize(candidate)
    except InvalidConfig:
        return []
    if not schedule_supported(candidate.config):
        return []
    carriers: list[Config] = []
    for stages in (4, 2):
        trial = Config.from_dict(
            deepcopy(candidate.config)
            | {"tcgen05_c_stages": stages, FANOUT_CONFIG_KEY: "shared"}
        )
        if not repair.epilogue_fanout_config_supported(state, trial.config):
            continue
        off_trial = Config.from_dict(
            deepcopy(candidate.config)
            | {"tcgen05_c_stages": stages, FANOUT_CONFIG_KEY: "off"}
        )
        try:
            spec.normalize(trial)
            spec.normalize(off_trial)
        except InvalidConfig:
            continue
        trial.config.pop(FANOUT_CONFIG_KEY)
        if trial not in carriers:
            carriers.append(trial)
    return carriers


def _synthesized_pair_fanout_carriers(
    spec: ConfigSpec, state: CuteTcgen05Config
) -> list[Config]:
    """CTA-pair full-tile carriers for a proved fanout, from the geometry.

    The fanout admits the ``tcgen05_cluster_m=2`` pair at every 16-bit pair
    N tile whose budgets hold (``tcgen05_config.repair._pair_fanout_refusal``).
    Where the pair is on the search surface, build one carrier per pair
    geometry that walks whole tiles of the output, the widest N tile first
    (the fanout group's own rank: native tile work), and per K tile the
    search admits (128, then 64), each with the deepest AB ring the whole
    static arena -- with the shared C ring -- fits; the pair halves the B
    operand's L2 feed per CTA, so its ring holds more K steps than the
    one-CTA 128x128 carrier's in the same SMEM. Each carrier passes the same
    schedule, fanout-admission and strict-normalization checks as the
    seed-derived ones. Empty where the pair is not searched or no pair tile
    divides the output.
    """
    extents = state.matmul_compile_time_static_extents
    fragments = facts._matmul_block_fragments(state)
    if (
        state.cluster_m2_search_constraints is None
        or extents is None
        or fragments is None
        or any(value is None or value <= 0 for value in extents)
    ):
        return []
    m, n, k = extents
    assert m is not None and n is not None and k is not None
    bm_fragment, bn_fragment, bk_fragment = fragments
    bm = TCGEN05_TWO_CTA_BLOCK_M
    if m % bm or not bm_fragment.low <= bm <= bm_fragment.high:
        return []
    carriers: list[Config] = []
    for bn, bk in (
        (bn, bk)
        for bn in sorted(TCGEN05_TWO_CTA_PAIR_BLOCK_NS, reverse=True)
        if n % bn == 0 and bn_fragment.low <= bn <= bn_fragment.high
        for bk in (128, 64)
    ):
        if k % bk or not bk_fragment.low <= bk <= bk_fragment.high:
            continue
        blocks = facts._matmul_seed_block_sizes(state, bm=bm, bn=bn, bk=bk)
        if blocks is None:
            continue
        ceiling = min(
            k // bk,
            smem.max_ab_stages_that_fit(state, bm=bm, bn=bn, bk=bk, cluster_m=2),
        )
        ab_stages = next(
            (
                depth
                for depth in range(ceiling, 0, -1)
                if smem.default_layout_smem_fits(
                    state,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=2,
                    ab_stages=depth,
                    c_stages=2,
                    stage_rows=False,
                    shared_fanout=True,
                )
            ),
            None,
        )
        if ab_stages is None:
            continue
        candidate = Config(
            block_sizes=blocks,
            pid_type="persistent_interleaved",
            tcgen05_cta_group="auto",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=ab_stages,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_epilogue_fanout="shared",
        )
        if not schedule_supported(candidate.config):
            continue
        if not repair.epilogue_fanout_config_supported(state, candidate.config):
            continue
        try:
            spec.normalize(candidate)
        except InvalidConfig:
            continue
        candidate.config.pop(FANOUT_CONFIG_KEY)
        if candidate not in carriers:
            carriers.append(candidate)
    return carriers


def _carrier_geometry(config: Config, k_index: int | None) -> tuple[object, ...]:
    """The output tile a carrier walks: its M/N blocks and CTA cluster."""
    blocks = tuple(
        value for index, value in enumerate(config.block_sizes) if index != k_index
    )
    return (
        blocks,
        config.config.get("tcgen05_cluster_m", 1),
        config.config.get("tcgen05_cluster_n", 1),
    )


def register_aux_fragment_hoist_coverage(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    """Additive coverage for the pre-wait whole-fragment auxiliary hoist.

    ``tcgen05_aux_fragment_hoist`` acts on kernels with an exact-shape
    auxiliary operand. Its carriers take the ``pre_acc_wait`` placement the
    hoist requires: where every store loads an auxiliary operand, the
    ordinary compiler seeds that the fanout schedule predicate accepts (the
    hoist shares that store protocol); where an aux-free store needs the
    shared fanout to admit the placement, the fanout group's own carriers
    with the fanout on, declared as the dependency. Witnesses pair each
    carrier with the hoist off and on, so the search measures the hoist
    against the same rings.
    """
    spec = env.config_spec
    state = spec._cute_tcgen05_config
    if (
        device_ir.host_function is None
        or not state.search_enabled
        or not state.exact_shape_aux_kernel_detected
    ):
        return
    needs_fanout = not state.aux_loads_on_every_store
    sources: list[Config] = []
    if needs_fanout:
        groups = [
            g for g in spec.compiler_coverage_groups if g.key == FANOUT_CONFIG_KEY
        ]
        if not groups:
            return
        # The CTA-pair carriers first: the fanout group itself keeps the
        # one-CTA carriers (its witness budget holds its own geometries), so
        # the pair's full recipe -- fanout, pre-wait placement, hoist --
        # enters the search through this group where a pair tile divides the
        # output.
        sources.extend(_synthesized_pair_fanout_carriers(spec, state))
        _add_carriers(sources, groups[0].witnesses)
    else:
        for candidate in coverage_seed_carriers(spec):
            try:
                spec.normalize(candidate)
            except InvalidConfig:
                continue
            if schedule_supported(candidate.config) and candidate not in sources:
                sources.append(candidate)
    admitted: list[Config] = []
    for source in sources:
        values: dict[str, object] = {
            TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY: TCGEN05_AUX_LOAD_PLACEMENTS[1],
            TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY: True,
        }
        if needs_fanout:
            values[FANOUT_CONFIG_KEY] = "shared"
        trial = Config.from_dict(deepcopy(source.config) | values)
        if not repair.aux_fragment_hoist_admissible(state, trial.config):
            continue
        try:
            spec.normalize(trial)
        except InvalidConfig:
            continue
        trial.config.pop(TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY)
        if trial not in admitted:
            admitted.append(trial)
    # Two carriers (the group's witness budget): one per output tile geometry
    # (M/N blocks and cluster; the K tile and ring depth are not a geometry)
    # first, in source order, so a CTA-pair carrier and the one-CTA carrier
    # both witness the hoist; the pair contributes its widest admitted
    # geometry only, the other slot stays with the fanout group's carriers;
    # a lone geometry keeps its C-ring twins as before.
    carriers: list[Config] = []
    seen_geometries: set[tuple[object, ...]] = set()
    pair_taken = False
    indices = facts._matmul_block_indices(state)
    k_index = indices[2] if indices is not None else None
    for trial in admitted:
        geometry = _carrier_geometry(trial, k_index)
        if geometry in seen_geometries:
            continue
        is_pair = trial.config.get("tcgen05_cluster_m", 1) == 2
        if is_pair and pair_taken:
            continue
        seen_geometries.add(geometry)
        pair_taken = pair_taken or is_pair
        carriers.append(trial)
        if len(carriers) == 2:
            break
    for trial in admitted:
        if len(carriers) == 2:
            break
        if trial not in carriers:
            carriers.append(trial)
    if not carriers:
        return
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.aux_fragment_hoist",
            version=1,
            key=TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY,
            domain=(False, True),
            legacy=False,
            witnesses=tuple(
                CoverageWitness(carrier, mode)
                for carrier in carriers
                for mode in (False, True)
            ),
            dependencies=(
                (
                    CoverageDependency(
                        "cute.epilogue_fanout", FANOUT_CONFIG_KEY, "shared"
                    ),
                )
                if needs_fanout
                else ()
            ),
        )
    )


def register_epi_warp_groups_coverage(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    """Additive coverage for the epilogue warp groups of a heavy epilogue.

    ``tcgen05_epi_warp_groups`` splits the role-local TMA-store epilogue's
    subtile walk over two groups of four warps so one group's math hides the
    other's TMEM-load, barrier and store latencies; it pays off where a
    heavy epilogue (two outputs, an exact-shape auxiliary read, a
    transcendental step) is exposed at few tiles per CTA. Carriers: the
    widest CTA-pair fanout geometry at the (128, 32) subtile
    (``tcgen05_epi_subtile_n``: on the 256-wide pair tile the plan's (128,
    64) subtile leaves no register room for either group's auxiliary ring)
    with the deepest auxiliary prefetch ring both one and two groups admit,
    and the fanout group's one-CTA carrier; each paired with one and two
    groups so the search measures the split against the same rings. The
    per-group whole-fragment hoist is one hoist flip away from the two-group
    witness (the hoist's budget is the per-group share).
    """
    spec = env.config_spec
    state = spec._cute_tcgen05_config
    if device_ir.host_function is None or not surface.epilogue_group_search_enabled(
        state
    ):
        return
    rowvec_facts = state.rowvec_aux_facts
    needs_fanout = rowvec_facts is not None and rowvec_facts.output_count >= 2
    indices = facts._matmul_block_indices(state)
    if indices is None:
        return
    n_index = indices[1]
    sources: list[Config] = []
    if needs_fanout:
        groups = [
            g for g in spec.compiler_coverage_groups if g.key == FANOUT_CONFIG_KEY
        ]
        if not groups:
            return
        sources.extend(_synthesized_pair_fanout_carriers(spec, state))
        _add_carriers(sources, groups[0].witnesses)
    else:
        for candidate in coverage_seed_carriers(spec):
            try:
                spec.normalize(candidate)
            except InvalidConfig:
                continue
            if schedule_supported(candidate.config) and candidate not in sources:
                sources.append(candidate)
    witnessed_groups = (1, 2)
    admitted: list[Config] = []
    for source in sources:
        recipe: dict[str, object] = {}
        if needs_fanout:
            recipe[FANOUT_CONFIG_KEY] = "shared"
        if state.exact_shape_aux_kernel_detected:
            recipe[TCGEN05_AUX_LOAD_PLACEMENT_CONFIG_KEY] = TCGEN05_AUX_LOAD_PLACEMENTS[
                1
            ]
            recipe[TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY] = False
        if (
            source.config.get("tcgen05_cluster_m", 1) == 2
            and source.block_sizes[n_index] == TCGEN05_PLAIN_NARROW_SUBTILE_BLOCK_N
        ):
            recipe[TCGEN05_EPI_SUBTILE_N_CONFIG_KEY] = 32
        trial = Config.from_dict(deepcopy(source.config) | recipe)
        if state.exact_shape_aux_kernel_detected:
            # The deepest ring every witnessed group count admits, so the
            # group flip changes nothing else on the carrier.
            limits = []
            for count in witnessed_groups:
                probe = dict(trial.config)
                probe[TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY] = count
                limits.append(smem.aux_prefetch_depth_limit(state, probe))
            if any(limit is None for limit in limits):
                continue
            trial.config[TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY] = min(
                cast("list[int]", limits)
            )
        carrier: Config | None = None
        try:
            for count in witnessed_groups:
                requested = Config.from_dict(
                    deepcopy(trial.config) | {TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY: count}
                )
                spec.normalize(requested)
                if requested.config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY) != count:
                    raise InvalidConfig("epilogue warp groups not effective")
                if count == witnessed_groups[0]:
                    carrier = requested
        except InvalidConfig:
            continue
        assert carrier is not None
        carrier.config.pop(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, None)
        if carrier not in admitted:
            admitted.append(carrier)
    # Two carriers: the first CTA-pair geometry (the widest tile, in source
    # order) at the K tile whose AB ring holds the most steps (the 64-wide K
    # tile's five stages over the 128-wide one's two: the measured witness),
    # and the first one-CTA geometry.
    carriers: list[Config] = []
    pairs = [t for t in admitted if t.config.get("tcgen05_cluster_m", 1) == 2]
    if pairs:
        geometry = _carrier_geometry(pairs[0], indices[2])
        carriers.append(
            max(
                (t for t in pairs if _carrier_geometry(t, indices[2]) == geometry),
                key=lambda t: cast("int", t.config["tcgen05_ab_stages"]),
            )
        )
    for trial in admitted:
        if trial.config.get("tcgen05_cluster_m", 1) == 1:
            carriers.append(trial)
            break
    if not carriers:
        return
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.epi_warp_groups",
            version=1,
            key=TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY,
            domain=TCGEN05_EPI_WARP_GROUP_CHOICES,
            legacy=TCGEN05_EPI_WARP_GROUP_CHOICES[0],
            witnesses=tuple(
                CoverageWitness(carrier, count)
                for carrier in carriers
                for count in witnessed_groups
            ),
            dependencies=(
                (
                    CoverageDependency(
                        "cute.epilogue_fanout", FANOUT_CONFIG_KEY, "shared"
                    ),
                )
                if needs_fanout
                else ()
            ),
        )
    )
