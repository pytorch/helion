"""Config knobs of the CuTe companion pipeline (``companion_pipeline.py``).

``cross_loop_pipeline="companion"`` selects the pipeline where the compiler
offers it; these knobs then say how the roots share one launch.  They are
inert, and absent from a normalized config, under any other pipeline.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING
from typing import cast

from ..._utils import next_power_of_2
from ...autotuner.config_fragment import ConfigSpecFragment
from ...autotuner.config_fragment import EnumFragment
from ...autotuner.config_fragment import IntegerFragment
from ...autotuner.config_fragment import PowerOfTwoFragment
from ...exc import InvalidConfig
from .grouped_panel_raster import GROUPED_PANEL_ALTERNATE_KEY
from .grouped_panel_raster import GROUPED_PANEL_RATIO_KEY
from .strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from .strategies import TCGEN05_LEGAL_L2_SWIZZLE_SIZES
from .tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from .tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from .tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from .tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY
from .tcgen05_constants import TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from ...autotuner.config_spec import BlockSizeSpec
    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.kernel import BoundKernel
    from .companion_pipeline import CompanionState

PIPELINE_KEY = "cross_loop_pipeline"
PIPELINE = "companion"
# Whether a kernel launches as a programmatic dependent.
LAUNCH_PDL_KEY = "cute_pdl"
# The cache policies of a kernel's loads.
LOAD_POLICIES_KEY = "load_eviction_policies"
# What one load instruction carries, in bytes: a companion warp's packet of
# a device address.
PACKET_BYTES = 16
# Companion warps of every consumer CTA: the warps that run the producers.
# More warps move rows sooner and leave every thread fewer registers.  Two is
# where a search starts: beside a GEMM that bounds the launch two measured 2 to
# 3% of the call ahead of four (24,576 rows of four groups, rows over a link),
# and level with four on a call of 2,048 rows.
WARPS_KEY = "cute_companion_warps"
WARPS_DEFAULT = 2
WARPS_MAX = 8
# Rows one ticket claims: every producer's task of each.  A chunk is the unit
# of readiness: small chunks let a consumer tile start as soon as its rows are
# written, large ones spend fewer atomics.
CHUNK_KEY = "cute_companion_chunk"
CHUNK_DEFAULT = 4
CHUNK_MAX = 256
# Rows of a ticket a companion warp keeps in flight: the loads of that many
# consecutive rows are issued ahead of the first of their stores, where a
# producer's task is one block of loads-first lanes
# (``companion_task_loads.keep_rows_in_flight``; any other task runs its rows
# one after another).  A row alone costs its warp the round trips of its
# loads; more rows share them and take that many times a row's packets in
# registers.  It divides the chunk and the tasks.
ROWS_KEY = "cute_companion_rows"
ROWS_DEFAULT = 1
ROWS_MAX = 8
ROWS_CHOICES = (1, 2, 4)
# ``[producer config, ..., consumer config]``: each root's config as a kernel
# of its own, the producers in the order of their loops.  A producer launches
# one warp per task; the consumer is a grouped tcgen05 worklist whose row
# operand a producer writes.
CONFIGS_KEY = "cute_companion_configs"
COMPANION_CONFIG_KEYS = frozenset((WARPS_KEY, CHUNK_KEY, ROWS_KEY, CONFIGS_KEY))
# The most ``cute_companion_configs`` a search starts from and moves between
# where the consumer's seeds name no tile: each is a joined kernel to compile.
# A worklist's tiles all start (``seed_root_configs``).
SEEDS_MAX = 12


def companion_state_of(config_spec: ConfigSpec) -> CompanionState | None:
    return cast("CompanionState | None", config_spec.cute_companion_pipeline)


def companion_offered(config_spec: ConfigSpec) -> bool:
    state = companion_state_of(config_spec)
    return state is not None and state.roots is not None


def _worklist_panel_overrides(
    config: Mapping[str, object], overrides: Mapping[str, object]
) -> dict[str, object]:
    # The alternate width and M/N ratio are valid only together on an M,N
    # worklist. Let the actual worklist validate the panel as a whole.
    if config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY) != TCGEN05_GROUPED_MODE_WORKLIST_NM:
        return {}
    keys = (
        TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY,
        GROUPED_PANEL_ALTERNATE_KEY,
        GROUPED_PANEL_RATIO_KEY,
    )
    return {key: overrides[key] for key in keys if key in overrides}


def _root_configs(
    state: CompanionState,
    value: object,
    *,
    fix_invalid: bool,
    overrides: Mapping[str, object] | None = None,
) -> list:
    """``value`` as the roots' normalized configs."""
    assert state.roots is not None
    producers = state.roots.producers
    if value is None:
        value = default_root_configs(state)
    if not (
        isinstance(value, (list, tuple))
        and len(value) == len(producers) + 1
        and all(isinstance(item, dict) for item in value)
    ):
        if not fix_invalid:
            names = ", ".join(
                [*["producer config"] * len(producers), "consumer config"]
            )
            raise InvalidConfig(f"{CONFIGS_KEY} must be [{names}], got {value!r}")
        value = default_root_configs(state)
    result = []
    for index, (root, item) in enumerate(
        zip((*producers, state.roots.consumer), value, strict=True)
    ):
        requested = dict(item)
        if overrides:
            held = _root_overrides(root, overrides, task=index < len(producers))
            if index == len(producers):
                held.update(_worklist_panel_overrides(item, overrides))
            if held:
                requested.update(copy.deepcopy(held))
                root.config_spec.prepare_override_normalization(requested, held)
        # A producer task runs inside the consumer's launch: it has no grid
        # dependency of its own to wait for.
        # And a task is the row of its ticket: no order of a flat grid's
        # tiles (``cute_mixed_tile_order``) may remap the task it is told,
        # or the warp would write one row and count another as complete.
        if index < len(producers):
            requested["cute_pdl"] = False
            # Absent means off.
            requested.pop("cute_mixed_tile_order", None)
        if fix_invalid:
            normalized = dict(requested)
            root.config_spec.normalize(normalized, _fix_invalid=True)
            # A block-scaled companion uses a single ticket protocol for the
            # whole grid. Only a standalone batch can launch as a dependent.
            if normalized.get("cute_scaled_mma") and normalized.get(LAUNCH_PDL_KEY):
                normalized[LAUNCH_PDL_KEY] = False
        else:
            normalized = dict(root.config_spec.normalized_config(requested).config)
        result.append(normalized)
    if result[-1].get(LAUNCH_PDL_KEY) is True:
        # The producer's own PDL is off, but its packets follow the
        # consumer's wait. A noncoherent load can move before that wait.
        for producer in result[:-1]:
            policies = producer.get(LOAD_POLICIES_KEY)
            if policies == "nc_l2_first":
                producer[LOAD_POLICIES_KEY] = ""
            elif isinstance(policies, list):
                producer[LOAD_POLICIES_KEY] = [
                    "" if hint == "nc_l2_first" else hint for hint in policies
                ]
    return result


def _producer_form(
    root: BoundKernel[Any], config: Mapping[str, object]
) -> dict[str, object]:
    """``config`` in the form a companion warp runs: one warp per task (32
    threads) and one tile along every other axis, so a task is a row.

    That tile is the block that holds a row, wider than the row unless its
    length is a block size, and its coordinate is the task's index divided by
    the tasks: zero, which only the launch says.  Where the root proves its
    bounds from the launch (``cute_proven_bounds``) the form does: the
    division runs unsigned, and the lanes past the row cost a warp nothing
    (``simplify_proven_bounds.py``; 4 of a thread's 16 packets in a 4,096
    block over a row of 3,072, each walked element by element otherwise).

    Its lanes are a warp's.  A kernel of its own spreads a row over as many
    threads as its config names, a packet a thread, and names no layout for
    them; a warp has 32, so a thread walks several packets of the row.

    * Where the root reads or writes through a device address
      (``pointer_packets.py``) the packets of a config with vector lanes are
      what one load carries, ``PACKET_BYTES`` of the address's elements
      (``_address_packets``).  A seed's narrower ones were sized for the
      threads of a kernel of its own and cost a warp a round trip each; a
      wider one is two loads under a test of their overlap, which no pass of
      ``companion_task_loads.py`` reads.  The lanes take the packets of the
      address (``cute_pointer_packets``: the knob a search sets on the
      configs it decodes, so no seed names it, and without it those lanes
      move one element at a time whatever their width), and the form names
      no cache policy for its loads: those packets take none.
    * The packets of a block (``cute_vector_widths`` above one) are strided
      by the threads (``cute_lane_layouts``): a warp's threads read adjacent
      packets, where blocked lanes put a thread's whole span between them
      (``CuteLaneLayoutSpec``).
    """
    spec = root.config_spec
    form = {
        **config,
        "block_sizes": [_row_block(item) for item in spec.block_sizes],
        "num_threads": [32],
        "cute_pdl": False,
    }
    for candidate in (_address_packets, _warp_lanes, _proven_bounds):
        changed = candidate(root, form)
        if changed is not None and _normalized_seeds(root, [changed]):
            form = changed
    return form


def _row_block(item: BlockSizeSpec) -> int:
    """The block of ``item``'s axis that holds a whole row.

    A block's largest size is the power of two that holds the axis, of the
    axis divided by the ranks where the process is one rank of several
    (``BlockSizeSpec``: torch.distributed's world size).  A companion task is
    a whole row in every process: the form of a process of two ranks would
    otherwise split a row of 768 words into two tasks, which the pipeline
    refuses, where a process of one names the block of 1,024.  A range the
    kernel registered stays the kernel's.
    """
    if item.registered_bounds is not None:
        return item.dim_max_size
    return max(item.dim_max_size, next_power_of_2(item.size_hint))


def _address_packets(
    root: BoundKernel[Any], form: Mapping[str, object]
) -> dict[str, object] | None:
    """``form`` with the packets of a device address in place of its vector
    lanes, or None for a root without such an access or a form without
    vector lanes."""
    # The key tables import this module's keys.
    from .autotune.config_keys import CUTE_LOAD_HINT_FORM_KEYS

    itemsize = root.config_spec.cute_pointer_packet_itemsize
    widths = form.get("cute_vector_widths")
    if (
        not 0 < 2 * itemsize <= PACKET_BYTES
        or not isinstance(widths, list)
        or _packet_width(form) == 1
    ):
        return None
    # The packets take no cache policy: the form names none, nor the load
    # forms a search opens for a seed's.
    policy = {LOAD_POLICIES_KEY, *CUTE_LOAD_HINT_FORM_KEYS}
    return {
        **{key: value for key, value in form.items() if key not in policy},
        "cute_vector_widths": [
            PACKET_BYTES // itemsize if type(width) is int and width > 1 else width
            for width in widths
        ],
        "cute_pointer_packets": True,
    }


def _warp_lanes(
    root: BoundKernel[Any], form: Mapping[str, object]
) -> dict[str, object] | None:
    """``form`` with the packets of every block strided, or None where it has
    no packets or names their layouts."""
    spec = root.config_spec
    widths = form.get("cute_vector_widths")
    if (
        "cute_lane_layouts" in form
        or not isinstance(widths, list)
        or len(widths) != len(spec.cute_vector_widths)
    ):
        return None
    packets = {
        item.block_id
        for item, width in zip(spec.cute_vector_widths, widths, strict=True)
        if type(width) is int and width > 1
    }
    layouts = [
        "strided" if item.block_id in packets else item._fill_missing()
        for item in spec.cute_lane_layouts
    ]
    return {**form, "cute_lane_layouts": layouts} if "strided" in layouts else None


def _proven_bounds(
    root: BoundKernel[Any], form: Mapping[str, object]
) -> dict[str, object] | None:
    return {**form, "cute_proven_bounds": True}


def _packet_width(config: Mapping[str, object]) -> int:
    """The widest packets of ``config``'s lanes, in elements."""
    widths = config.get("cute_vector_widths")
    if not isinstance(widths, list):
        return 1
    return max((width for width in widths if type(width) is int), default=1)


def _packets_a_thread_holds(root: BoundKernel[Any], form: Mapping[str, object]) -> int:
    """The packets of a row one of a warp's 32 threads walks in ``form``."""
    spec = root.config_spec
    sizes = form["block_sizes"]
    widths = form.get("cute_vector_widths")
    assert isinstance(sizes, list) and isinstance(widths, list)
    extent = {
        item.block_id: size for item, size in zip(spec.block_sizes, sizes, strict=True)
    }
    return max(
        (
            -(-extent[item.block_id] // (width * 32))
            for item, width in zip(spec.cute_vector_widths, widths, strict=True)
            if type(width) is int and width > 1 and item.block_id in extent
        ),
        default=1,
    )


def _producer_forms(
    root: BoundKernel[Any], config: Mapping[str, object]
) -> list[dict[str, object]]:
    """``config`` in the forms a companion warp runs, best first.

    A kernel of its own spreads a row over as many threads as its config
    names, a load a thread.  A warp has 32, so a thread walks several lanes of
    a row, and with one load in flight a row costs it a round trip per lane:
    slower than the consumer reads rows that come over a link.  A producer
    that reads the packets of a device address (``cute_pointer_packets``)
    therefore comes first with a thread's loads issued ahead of its stores
    (``cute_lane_unroll`` at the packets a thread holds, which
    ``companion_task_loads.py`` serves for those packets), then as the seed
    has it.  For any other producer the knob is the kernel's own, and so are
    its seeds.
    """
    # The key tables import this module's keys.
    from ...autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES

    form = _producer_form(root, config)
    if not form.get("cute_pointer_packets"):
        return [form]
    held = _packets_a_thread_holds(root, form)
    unroll = min(
        (choice for choice in _CUTE_LANE_UNROLL_CHOICES if choice >= held),
        default=max(_CUTE_LANE_UNROLL_CHOICES),
    )
    return [{**form, "cute_lane_unroll": unroll}, form] if unroll > 1 else [form]


def default_root_configs(state: CompanionState) -> list[dict[str, object]]:
    """The roots' configs of a config that names none: the first seed, or
    without seeds each root's default (a producer's in the companion form;
    the consumer's may not be a worklist, which the lowering then says)."""
    seeds = seed_root_configs(state)
    if seeds:
        return copy.deepcopy(seeds[0])
    assert state.roots is not None
    result = []
    for producer in state.roots.producers:
        form = _producer_form(producer, producer.config_spec.default_config().config)
        producer.config_spec.normalize(form, _fix_invalid=True)
        result.append(form)
    consumer = state.roots.consumer
    return [*result, dict(consumer.config_spec.default_config().config)]


def _root_overrides(
    root: BoundKernel[Any], overrides: Mapping[str, object], *, task: bool = False
) -> dict[str, object]:
    """The settings' ``autotune_config_overrides`` that a config of ``root``
    takes.  The overrides are the owner's: the pipeline's own knobs and a list
    over both loops' blocks name nothing a root has, and stay the owner's."""
    # The launch shape belongs to the pipeline. A producer runs one warp
    # per task and the consumer's MMA schedule assigns its own threads.
    skipped = COMPANION_CONFIG_KEYS | {
        PIPELINE_KEY,
        "num_threads",
        GROUPED_PANEL_ALTERNATE_KEY,
        GROUPED_PANEL_RATIO_KEY,
    }
    if task:
        # The search selects a producer *after* _producer_forms has given
        # each warp a whole row and chosen how to move its packets.
        skipped |= {
            "block_sizes",
            "cute_lane_layouts",
            "cute_lane_unroll",
            "cute_proven_bounds",
            "cute_vector_widths",
            "cute_pointer_packets",
            "cute_mixed_tile_order",
            LAUNCH_PDL_KEY,
        }
        if root.config_spec.cute_pointer_packet_itemsize:
            from .autotune.config_keys import CUTE_LOAD_HINT_FORM_KEYS

            skipped |= {LOAD_POLICIES_KEY, *CUTE_LOAD_HINT_FORM_KEYS}
    if not (overrides.keys() - skipped):
        return {}
    spec = root.config_spec
    default = dict(spec.default_config().config)
    taken = {}
    for key, value in overrides.items():
        if key in skipped:
            continue
        config = {**copy.deepcopy(default), key: copy.deepcopy(value)}
        spec.prepare_override_normalization(config, {key: value})
        if _normalized_seeds(root, [config]):
            taken[key] = value
    return taken


def _searched(root: BoundKernel[Any]) -> list[dict[str, object]]:
    """The seeds of ``root`` as a search of ``root`` alone tries them, in
    their order: the roots' configs are configs the owner's search tries.

    * A search holds a config by the fields of its config spec.  What a seed
      names beside them is in no config the search decodes: a grouped
      worklist's seeds name ``num_warps`` and ``num_stages``, which its
      search does not open, and some a grid multiplier.
    * It sets the knobs it opens on every config it decodes
      (``prepare_flat_config``: the load forms that carry a cache policy, the
      packets of a device address or of inline assembly).
    * It applies the settings' ``autotune_config_overrides`` to every config:
      those of them the root takes (``_root_overrides``).

    So a config that is a root's seed to the root's own search is the root's
    config in a list here, key for key, whatever inert key the seed names.
    """
    spec = root.config_spec
    fields = {key for key, _count, _sequence in spec.flat_key_layout()}
    overrides = _root_overrides(root, root.settings.autotune_config_overrides)
    result = []
    for seed in spec.compiler_seed_configs:
        config = {key: value for key, value in seed.config.items() if key in fields}
        spec.search_surface.prepare_flat_config(spec, config)
        if overrides:
            config.update(copy.deepcopy(overrides))
            spec.prepare_override_normalization(config, overrides)
        result.append(config)
    return result


def _normalized_seeds(root: BoundKernel[Any], seeds: list[dict[str, object]]) -> list:
    """``seeds`` the root's config spec accepts, normalized, without repeats."""
    result: list[dict[str, object]] = []
    for seed in seeds:
        try:
            config = dict(root.config_spec.normalized_config(seed).config)
        except InvalidConfig:
            continue
        if config not in result:
            result.append(config)
    return result


def _row_ordered(
    root: BoundKernel[Any], config: Mapping[str, object]
) -> dict[str, object]:
    """``config``, a grouped worklist's in the M,N orientation, walking a row
    tile's columns first where the worklist takes a panel.

    As a kernel of its own the worklist walks a group's tiles row tile fast:
    its first wave of clusters takes every row tile of the first group, and in
    a launch whose rows arrive in order that wave waits for all of the
    group's rows (measured on 24,576 rows of four groups: 70 us of a 1,200 us
    call, against 25 to 30 in a panel).  In a panel of column tiles
    (``tcgen05_l2_swizzle_size``) a row tile's columns go first; at the
    widest panel a wave asks for the fewest row tiles.  Search overrides
    take precedence over the seed's panel width and adaptive settings.
    A width override of 1 keeps the primary order unpaneled. An adaptive
    schedule can still select its alternate panel width.
    """
    key = TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
    fixed = _worklist_panel_overrides(config, root.settings.autotune_config_overrides)
    requested = {**config, **fixed}
    if key in fixed or requested.get(key, 1) != 1:
        return requested
    panel = {**requested, key: max(TCGEN05_LEGAL_L2_SWIZZLE_SIZES)}
    return (_normalized_seeds(root, [panel]) or [requested])[0]


def _narrower_panels(
    root: BoundKernel[Any], seeds: list[list[dict[str, object]]]
) -> list[list[dict[str, object]]]:
    """Let the search trade waiting for rows against reuse of the weights.

    The widest panel asks for the fewest rows up front. With enough mover
    warps the rows arrive fast enough that a narrower panel can pay off.
    Keep the existing starts and offer the next width as a neighbor.
    Include it even where a narrow worklist fits in a single panel so
    autotune_multi sees the same choices for different column counts.
    """
    key = TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
    if key in (root.settings.autotune_config_overrides or {}):
        return []
    narrow, wide = sorted(TCGEN05_LEGAL_L2_SWIZZLE_SIZES)[-2:]
    choices = []
    for *producers, consumer in seeds:
        if (
            consumer.get("tcgen05_grouped_worklist_orientation") == "mn"
            and consumer.get(key) == wide
        ):
            panel = {**consumer, key: narrow}
            if _normalized_seeds(root, [panel]) == [panel]:
                choices.append([*producers, panel])
    return choices


def _tile(config: Mapping[str, object], index: int) -> tuple[object, ...]:
    """What the seeds of one tile of a worklist share (its copies under other
    clusters and rings); a consumer that names no tile is a tile of its own.

    The groups of epilogue warps a worklist's program runs on
    (``tcgen05_epi_warp_groups``) are part of its tile: where a program
    outlasts its tile's matmul the groups set the kernel's pace, the
    worklist's own search starts from each tile on one group and on two, and
    the lists are the joined search's only way from one to the other.
    """
    tile = (
        config.get(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY),
        config.get(TCGEN05_GROUPED_WORKLIST_MMA_N_CONFIG_KEY),
    )
    if tile == (None, None):
        return (index,)
    return (*tile, config.get(TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY, 1))


def seed_root_configs(
    state: CompanionState, *, limit: int | None = None
) -> list[list[dict[str, object]]]:
    """``[producer config, ..., consumer config]`` lists worth starting from,
    normalized by the roots' config specs.

    Each root's seeds as a search of the root alone tries them
    (``_searched``): a producer's in the forms a companion warp runs
    (``_producer_forms``), and of the consumer's the grouped-worklist seeds
    of the M,N orientation, walking the rows in order (``_row_ordered``).  A
    worklist that sweeps the columns first (N,M) needs every row for its
    first sweep, so it waits for the whole producer: legal, pointless, and
    not seeded.  A native block-scaled consumer counts a row tile's
    columns first except under ``cute_scaled_rows_first``.  Keep its tile
    and walk but clear its standalone launch dependency before comparing
    seeds.  The joined grid uses its own ticket protocol.

    The order: every tile of the consumer (the first seed that names it, in
    the order of the consumer's seeds) with each producer's first form; the
    other forms of each producer with the first tile; then the tiles' other
    seeds (other clusters, other rings).  Without a ``limit`` the lists a
    search starts from: every tile and one other form.  A worklist's tiles
    differ by more than a search finds from one of them (the lists are the
    search's only way from tile to tile), so a cut ahead of the last tile
    would hide what a kernel of the consumer alone elects: they all start,
    a few row tiles by column tiles, each on the warp groups its seeds name
    (``_tile``).  A consumer whose seeds name no tile starts from at most
    ``SEEDS_MAX`` lists.
    """
    roots = state.roots
    if roots is None:
        return []
    if state.seeds is None:
        producers = [
            _normalized_seeds(
                producer,
                [
                    form
                    for seed in _searched(producer)
                    for form in _producer_forms(producer, seed)
                ],
            )
            for producer in roots.producers
        ]
        consumers = _normalized_seeds(
            roots.consumer,
            [
                seed | {LAUNCH_PDL_KEY: False}
                if seed.get("cute_scaled_mma") is True
                else _row_ordered(roots.consumer, seed)
                for seed in _searched(roots.consumer)
                if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
                or seed.get("cute_scaled_mma") is True
            ],
        )
        state.seeds = []
        if consumers and all(producers):
            best = [forms[0] for forms in producers]
            tiles: dict[tuple[object, ...], int] = {}
            for index, consumer in enumerate(consumers):
                tiles.setdefault(_tile(consumer, index), index)
            first = sorted(tiles.values())
            forms = [
                [*best[:index], form, *best[index + 1 :], consumers[0]]
                for index, forms in enumerate(producers)
                for form in forms[1:]
            ]
            state.seeds = [
                *([*best, consumers[index]] for index in first),
                *forms,
                *(
                    [*best, consumer]
                    for index, consumer in enumerate(consumers)
                    if index not in first
                ),
            ]
            shown = len(first) + bool(forms)
            if all(len(tile) == 1 for tile in tiles):
                shown = min(SEEDS_MAX, shown)
            state.seeds_shown = shown
            state.panel_choices = _narrower_panels(roots.consumer, state.seeds[:shown])
    return state.seeds[: state.seeds_shown if limit is None else limit]


def override_companion_roots(
    config_spec: ConfigSpec,
    config: dict[str, object],
    overrides: Mapping[str, object],
) -> None:
    """Apply the search's fixed values to the roots, including user seeds.

    Transfer the overrides before ``enter_companion_config`` restores the
    owner's defaults. Direct calls with explicit configs bypass this hook.
    """
    if config.get(PIPELINE_KEY) != PIPELINE or not (
        overrides.keys() - COMPANION_CONFIG_KEYS - {PIPELINE_KEY}
    ):
        return
    state = companion_state_of(config_spec)
    if state is None or state.roots is None:
        return
    roots = config.get(CONFIGS_KEY)
    fixed = _root_configs(state, roots, fix_invalid=False, overrides=overrides)
    if CONFIGS_KEY in overrides and fixed != _root_configs(
        state, roots, fix_invalid=False
    ):
        raise InvalidConfig(f"Fixed {CONFIGS_KEY} conflicts with the search overrides")
    config[CONFIGS_KEY] = fixed


def enter_companion_config(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Before the generic normalization of a config that selects the pipeline.

    The kernel's own knobs (block sizes, threads, ...) configure the barrier
    form of its loops; the pipeline takes each root's config from
    ``cute_companion_configs`` instead.  Leave them at their defaults: a
    config need not name them, and configs that differ only there are one
    config.  One knob says what the launch is and not how a loop runs:
    ``normalize_companion_config`` sets it from the roots.
    """
    # The key tables import this module's keys.
    from ...autotuner.config_spec import valid_keys

    state = companion_state_of(config_spec)
    if config.get(PIPELINE_KEY) != PIPELINE or state is None or state.roots is None:
        return
    if state.owner_defaults is None:
        state.owner_defaults = dict(config_spec._base_default_config().config)
    # Knobs the defaults leave out (off) go: the keys this kernel accepts,
    # so that a key it does not is still reported.
    for key in [*config]:
        if (
            key not in state.owner_defaults
            and key != PIPELINE_KEY
            and key not in COMPANION_CONFIG_KEYS
            and (
                key in config_spec.user_defined_tunables
                or (key in valid_keys() and config_spec.supports_config_key(key))
            )
        ):
            del config[key]
    for key, value in state.owner_defaults.items():
        if key != PIPELINE_KEY:
            config[key] = copy.deepcopy(value)


def normalize_companion_config(
    config: dict[str, object], *, state: CompanionState | None, fix_invalid: bool
) -> None:
    """Validate the knobs of a config that selects the pipeline; drop them from
    one that does not."""
    if config.get(PIPELINE_KEY) != PIPELINE:
        for key in COMPANION_CONFIG_KEYS:
            config.pop(key, None)
        return
    if state is None or state.roots is None:
        # ``ConfigSpec.normalize`` rejects the pipeline this kernel does not
        # offer; leave the knobs for that message.
        return
    for key, default, low, high in (
        (WARPS_KEY, min(WARPS_DEFAULT, state.warps_max), 1, state.warps_max),
        (CHUNK_KEY, CHUNK_DEFAULT, 1, CHUNK_MAX),
    ):
        value = config.setdefault(key, default)
        if type(value) is not int or not low <= value <= high:
            if not fix_invalid:
                raise InvalidConfig(
                    f"{key} must be an integer in [{low}, {high}], got {value!r}"
                )
            config[key] = default
    rows = config.setdefault(ROWS_KEY, ROWS_DEFAULT)
    chunk, tasks = cast("int", config[CHUNK_KEY]), state.facts.tasks
    if type(rows) is not int or not 1 <= rows <= ROWS_MAX:
        if not fix_invalid:
            raise InvalidConfig(
                f"{ROWS_KEY} must be an integer in [1, {ROWS_MAX}], got {rows!r}"
            )
        config[ROWS_KEY] = ROWS_DEFAULT
    elif chunk % rows or tasks % rows:
        if not fix_invalid:
            raise InvalidConfig(
                f"{ROWS_KEY}={rows} must divide {CHUNK_KEY}={chunk} and the "
                f"{tasks} tasks: a companion warp runs a ticket's rows that "
                "many at a time"
            )
        # The most rows within the asked for that both hold whole groups of.
        config[ROWS_KEY] = max(
            count
            for count in range(1, rows)
            if chunk % count == 0 and tasks % count == 0
        )
    roots = _root_configs(state, config.get(CONFIGS_KEY), fix_invalid=fix_invalid)
    config[CONFIGS_KEY] = roots
    # The one launch is the consumer's: a programmatic dependent where the
    # consumer's config says so.  The kernel's own ``cute_pdl`` reads the
    # same, so that what asks a config whether its launch is a dependent
    # (a search told the launch structure checks its winner by this key) is
    # answered without knowing the pipeline.
    if LAUNCH_PDL_KEY in config:
        config[LAUNCH_PDL_KEY] = roots[-1].get(LAUNCH_PDL_KEY) is True


def finalize_companion_config(config: dict[str, object]) -> None:
    """After the generic pipeline choice is settled: the knobs stay only
    with the pipeline."""
    if config.get(PIPELINE_KEY) != PIPELINE:
        for key in COMPANION_CONFIG_KEYS:
            config.pop(key, None)


def companion_search_fields(state: CompanionState) -> dict[str, ConfigSpecFragment]:
    """The knobs the search moves: none without a seed and none under an
    alias guard nobody asked for (``CompanionState.unsearched``), where the
    search does not take the pipeline either."""
    if state.unsearched:
        return {}
    seeds = seed_root_configs(state)
    if not seeds:
        return {}
    return {
        WARPS_KEY: IntegerFragment(
            1, state.warps_max, min(WARPS_DEFAULT, state.warps_max)
        ),
        CHUNK_KEY: PowerOfTwoFragment(1, CHUNK_MAX, CHUNK_DEFAULT),
        ROWS_KEY: EnumFragment(ROWS_CHOICES),
        CONFIGS_KEY: EnumFragment(
            tuple(copy.deepcopy(seed) for seed in (*seeds, *state.panel_choices))
        ),
    }
