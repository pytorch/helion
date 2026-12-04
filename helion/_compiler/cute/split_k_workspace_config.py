from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from ...autotuner.config_fragment import ConfigSpecFragment
from ...autotuner.config_fragment import EnumFragment
from ...autotuner.config_fragment import IntegerFragment
from ...exc import InvalidConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...autotuner.config_spec import ConfigSpec
    from .split_k_workspace import WorkspaceGeometry

WORKSPACE_KEY = "cute_split_k_workspace"
STAGES_KEY = "cute_split_k_stages"
# A plain GEMM store (``out[tile_m, tile_n] = acc``) has no partition axis of
# its own: this knob is the partition count of its workspace schedule.
PARTITIONS_KEY = "cute_split_k_partitions"
# Three partitions fill the CTA pairs' waves where the powers of two do not:
# 24, 96 or 192 tiles of 256x256 run 72, 288 or 576 units on GB300's 76 SM
# pairs, 95% of their waves (two or four partitions of 96 tiles: 84%). bf16
# 2048 x 768 x 20008 (24 tiles), of cuBLAS: 1.085 in three partitions, 0.88
# in six.
PARTITION_CHOICES: tuple[int, ...] = (1, 2, 3, 4, 8, 16, 32)
# The producer reduces its partition straight into the (zero-filled) output
# with packed atomic adds instead of storing fp32 partials for a reducer
# launch: one kernel per call, the ``hl.atomic_add`` numerics of the source
# (every partition rounded into the output's dtype) where the reducer form
# rounds the fp32 sum once.
ATOMIC_EPILOGUE_KEY = "cute_split_k_atomic_epilogue"
# The element type of a plain GEMM store's partials: "accumulator" stores
# fp32 partials, "output" rounds each partition's fp32 sum to the 16-bit
# output dtype (half the bytes the producer stores and the reducer loads; the
# reducer still adds them in fp32). "output" is offered only under
# ``Settings.split_k_reduction="output"`` (torch's reduced-precision split-K
# flags, through helion.inductor): ``split_k_workspace.partials_admissible``.
PARTIALS_KEY = "cute_split_k_partials"
PARTIALS_ACCUMULATOR = "accumulator"
PARTIALS_OUTPUT = "output"
PARTIALS_CHOICES: tuple[str, ...] = (PARTIALS_ACCUMULATOR, PARTIALS_OUTPUT)
# The producer's physical N tile where it is not the block size: an aligned
# width of the 16-bit CTA pair (``dense_aligned_n.ALIGNED_N_CHOICES``) run
# behind the power-of-two carrier ``block_sizes`` names, as
# ``tcgen05_tile_n`` runs the plain kernel's (block_n = 256 carries 192).
# The widths let a few-tile GEMM's partitions fill the CTA pairs' waves:
# bf16 2304 x 768 x 25344 has 27 tiles of 256x256 (two partitions: 54
# units, 71% of GB300's 76 SM pairs; three: 81, two waves) and 36 of
# 256x192 (two partitions: 72 units, 95%). 0 (the default, absent from a
# config) keeps the block size.
TILE_N_KEY = "cute_split_k_tile_n"
# The producer's CTA pairs per cluster along N: 2 pairs an N tile pair of
# one partition and M tile in a 2x2 cluster, whose two pairs share each A
# stage by TMA multicast (``tcgen05_cluster_n=2`` on the plain kernel).
# Absent, the schedule pairs them where they pair evenly and the producer
# runs one wave on 256-row pairs of a plain store
# (``split_k_workspace.workspace_schedule``); 1 or 2 asks for the 2x1 or
# the 2x2 cluster. Not searched: the final selection's per-call-flushed
# timer reads the 2x2 cluster ~1% long, where back-to-back calls run it
# faster, the more under the power cap (the halved A traffic is the
# sustained clock). bf16 2304 x 768 x 25344 on 256x192 tiles in two
# partitions, GB300, us 2x1 / 2x2: per-call flushed (trace kernel spans)
# 56.83 / 57.50; one CUDA graph over rotating inputs, burst 55.54 / 54.66,
# sustained 65.71 / 63.33 (cuBLASLt's best 55.30 / 63.95); 4608 x 768 x 12672
# on 72 tiles of 256x192, sustained SM MHz 1405 / 1446.
CLUSTER_N_KEY = "cute_split_k_cluster_n"
CLUSTER_N_CHOICES: tuple[int, ...] = (1, 2)
WORKSPACE_CONFIG_KEYS = frozenset(
    (
        WORKSPACE_KEY,
        STAGES_KEY,
        PARTITIONS_KEY,
        ATOMIC_EPILOGUE_KEY,
        PARTIALS_KEY,
        TILE_N_KEY,
        CLUSTER_N_KEY,
    )
)


def normalize_workspace_config(
    config: dict[str, object],
    *,
    available: bool,
    fix_invalid: bool,
    partition_choices: tuple[int, ...] = (),
    atomic_epilogue_available: bool = False,
    partials_available: bool = False,
    tile_n_choices: tuple[int, ...] = (),
) -> None:
    _normalize_schedule_knobs(
        config,
        available=available,
        fix_invalid=fix_invalid,
        partition_choices=partition_choices,
        atomic_epilogue_available=atomic_epilogue_available,
        partials_available=partials_available,
        producer_knobs_requested=config.get(TILE_N_KEY, 0) != 0
        or CLUSTER_N_KEY in config,
    )
    if available:
        _normalize_tile_n(
            config, fix_invalid=fix_invalid, tile_n_choices=tile_n_choices
        )
        _normalize_cluster_n(config, fix_invalid=fix_invalid)


def _normalize_schedule_knobs(
    config: dict[str, object],
    *,
    available: bool,
    fix_invalid: bool,
    partition_choices: tuple[int, ...],
    atomic_epilogue_available: bool,
    partials_available: bool,
    producer_knobs_requested: bool,
) -> None:
    if not available:
        if (
            config.get(WORKSPACE_KEY, False) is not False
            or config.get(STAGES_KEY, 2) != 2
            or config.get(PARTITIONS_KEY, 1) != 1
            or config.get(ATOMIC_EPILOGUE_KEY, False) is not False
            or config.get(PARTIALS_KEY, PARTIALS_ACCUMULATOR) != PARTIALS_ACCUMULATOR
            or producer_knobs_requested
        ) and not fix_invalid:
            raise InvalidConfig(
                "native split-K workspace requires a proved split-K reduction "
                "(an fp32/fp16/bf16 atomic add or a plain GEMM store)"
            )
        for key in WORKSPACE_CONFIG_KEYS:
            config.pop(key, None)
        return
    enabled = config.setdefault(WORKSPACE_KEY, False)
    stages = config.setdefault(STAGES_KEY, 2)
    if type(enabled) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{WORKSPACE_KEY} must be a boolean")
        config[WORKSPACE_KEY] = False
    if type(stages) is not int or not 1 <= stages <= 16:
        if not fix_invalid:
            raise InvalidConfig(f"{STAGES_KEY} must be an integer in [1, 16]")
        config[STAGES_KEY] = 2
    if not atomic_epilogue_available:
        if config.get(ATOMIC_EPILOGUE_KEY, False) is not False and not fix_invalid:
            raise InvalidConfig(
                f"{ATOMIC_EPILOGUE_KEY} requires a proved atomic split-K reduction "
                "into a float32, float16 or bfloat16 output kept in its dtype"
            )
        config.pop(ATOMIC_EPILOGUE_KEY, None)
    else:
        atomic = config.setdefault(ATOMIC_EPILOGUE_KEY, False)
        if type(atomic) is not bool:
            if not fix_invalid:
                raise InvalidConfig(f"{ATOMIC_EPILOGUE_KEY} must be a boolean")
            config[ATOMIC_EPILOGUE_KEY] = False
        elif atomic and not config[WORKSPACE_KEY]:
            # The epilogue belongs to the workspace schedule's producer; the
            # knob is inert on the plain atomic lowering.
            if not fix_invalid:
                raise InvalidConfig(f"{ATOMIC_EPILOGUE_KEY} requires {WORKSPACE_KEY}")
            config[ATOMIC_EPILOGUE_KEY] = False
    partials = config.get(PARTIALS_KEY, PARTIALS_ACCUMULATOR)
    if partials not in PARTIALS_CHOICES or (
        partials == PARTIALS_OUTPUT and not partials_available
    ):
        if not fix_invalid:
            raise InvalidConfig(
                f"{PARTIALS_KEY} must be one of {PARTIALS_CHOICES}; "
                f"{PARTIALS_OUTPUT!r} needs split_k_reduction='output', a 16-bit "
                "output and a plain GEMM store"
            )
        partials = PARTIALS_ACCUMULATOR
    if partials == PARTIALS_OUTPUT and not config[WORKSPACE_KEY]:
        # The partials belong to the workspace schedule; the knob is inert on
        # the plain kernel.
        if not fix_invalid:
            raise InvalidConfig(f"{PARTIALS_KEY} requires {WORKSPACE_KEY}")
        partials = PARTIALS_ACCUMULATOR
    if partials == PARTIALS_ACCUMULATOR:
        # The default: absent, so a config without the knob keeps the fp32
        # partials it always had.
        config.pop(PARTIALS_KEY, None)
    else:
        config[PARTIALS_KEY] = partials
    if not partition_choices:
        # The atomic split-K pattern partitions through its own tunable.
        if config.get(PARTITIONS_KEY, 1) != 1 and not fix_invalid:
            raise InvalidConfig(
                f"{PARTITIONS_KEY} applies to a plain GEMM store reduction only"
            )
        config.pop(PARTITIONS_KEY, None)
        return
    partitions = config.setdefault(PARTITIONS_KEY, 1)
    if type(partitions) is not int or partitions not in partition_choices:
        if not fix_invalid:
            raise InvalidConfig(
                f"{PARTITIONS_KEY} must be one of {partition_choices}, got {partitions!r}"
            )
        config[PARTITIONS_KEY] = 1
    if config.get(WORKSPACE_KEY) and config[PARTITIONS_KEY] == 1:
        # One partition is the plain kernel: keep the workspace schedule for
        # real splits only so the search does not sample a redundant twin.
        if not fix_invalid:
            raise InvalidConfig(f"{WORKSPACE_KEY} requires {PARTITIONS_KEY} > 1")
        config[WORKSPACE_KEY] = False
        # The 16-bit partials belong to the schedule: a workspace seed's
        # mutant to one partition, {workspace: True, partitions: 1, partials:
        # "output"}, would otherwise come out as {workspace: False, partials:
        # "output"}, which strict normalization (``to_code``) rejects with
        # "cute_split_k_partials requires cute_split_k_workspace" instead of
        # compiling the plain kernel.
        config.pop(PARTIALS_KEY, None)


def _normalize_tile_n(
    config: dict[str, object], *, fix_invalid: bool, tile_n_choices: tuple[int, ...]
) -> None:
    """``cute_split_k_tile_n``: 0 (dropped, the block size) or one of the
    proof's aligned widths (``split_k_workspace.workspace_tile_n_choices``)
    on the workspace schedule's reducer form. The atomic epilogue walks the
    power-of-two tiles' staged subtiles (``atomic_epilogue_geometry``) and
    keeps them. Whether the width suits the tile (its carrier ``block_n``,
    a 256-row pair) is the producer's geometry: code generation rejects a
    config as written, the search's repair drops the width
    (``repair_workspace_geometry``)."""
    width = config.get(TILE_N_KEY, 0)
    if type(width) is int and width == 0:
        config.pop(TILE_N_KEY, None)
        return
    if type(width) is not int or width not in tile_n_choices:
        if not fix_invalid:
            raise InvalidConfig(
                f"{TILE_N_KEY} must be 0 or one of {tile_n_choices}, got {width!r}"
            )
        config.pop(TILE_N_KEY, None)
        return
    if not config.get(WORKSPACE_KEY) or config.get(ATOMIC_EPILOGUE_KEY):
        if not fix_invalid:
            raise InvalidConfig(
                f"{TILE_N_KEY} requires {WORKSPACE_KEY} without {ATOMIC_EPILOGUE_KEY}"
            )
        config.pop(TILE_N_KEY, None)


def _normalize_cluster_n(config: dict[str, object], *, fix_invalid: bool) -> None:
    """``cute_split_k_cluster_n``: absent (the schedule's choice), or 1 or 2
    on the workspace schedule's reducer form (the atomic epilogue keeps the
    2x1 pair, whose subtiles it walks). Whether the producer's N tiles pair
    evenly is its geometry, as for ``cute_split_k_tile_n``."""
    if CLUSTER_N_KEY not in config:
        return
    value = config[CLUSTER_N_KEY]
    if type(value) is not int or value not in CLUSTER_N_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{CLUSTER_N_KEY} must be one of {CLUSTER_N_CHOICES}, got {value!r}"
            )
        config.pop(CLUSTER_N_KEY)
        return
    if not config.get(WORKSPACE_KEY) or config.get(ATOMIC_EPILOGUE_KEY):
        if not fix_invalid:
            raise InvalidConfig(
                f"{CLUSTER_N_KEY} requires {WORKSPACE_KEY} without {ATOMIC_EPILOGUE_KEY}"
            )
        config.pop(CLUSTER_N_KEY)


def repair_workspace_geometry(
    config: dict[str, object],
    max_stages: Callable[[dict[str, object]], int | None],
) -> None:
    """Keep a search sample that turns the workspace schedule on to what its
    partition producer runs. ``max_stages`` reads the deepest AB ring the
    producer fits for the sample's tile, ``None`` for a tile it does not take
    (``split_k_workspace.workspace_tile_max_stages``: 128/256 rows,
    64/128/256 columns or an aligned width behind its carrier on 256 rows,
    64/128/256-deep K steps dividing the GEMM and its partitions, a 2x2
    producer cluster over N tiles that pair evenly).

    The search mutates the schedule's knobs and the tile independently, and
    its tile projections rewrite the tile afterwards (a sampled
    ``tcgen05_cluster_m=2`` takes the CTA pair's 256x256 tile), so a workspace
    sample can name a tile the producer does not take or a ring deeper than
    the tile fits. Such a config failed to compile ("native split-K workspace
    requires full aligned partitions and a feasible paired pipeline"): 64 of
    the 142 configs a full-effort search of a bf16 384 x 768 x 16384 matmul
    sampled, among them [64, 128, 64] and [128, 128, 16] tiles and [128, 128,
    64] with a 16-deep ring (12 fit), and every workspace seed of that matmul
    mutated to ``tcgen05_cluster_m=2`` (no 256-row tile divides 384 rows).
    ``tcgen05_config.repair.fix_search_config`` runs the repair on the tile its
    projections leave, for the plain-store and the atomic proofs alike: the
    sample keeps its ring, cut to the deepest that tile fits, or runs the
    plain kernel of the tile (a valid candidate) where the producer does not
    take it; a 2x2 cluster or an aligned width the tile does not take is
    dropped first. Strict validation leaves a config as written: code
    generation rejects it."""
    if config.get(WORKSPACE_KEY) is not True:
        return
    maximum = max_stages(config)
    if maximum is None and config.get(CLUSTER_N_KEY) == 2:
        # A 2x2 cluster over N tiles that do not pair evenly falls back to
        # the schedule's choice.
        config.pop(CLUSTER_N_KEY)
        maximum = max_stages(config)
    if maximum is None and config.get(TILE_N_KEY, 0) != 0:
        # A width the producer does not run on the sample's tile (another
        # carrier than its ``block_n``, a 128-row pair) falls back to the
        # block size.
        config.pop(TILE_N_KEY)
        maximum = max_stages(config)
    if maximum is None:
        config[WORKSPACE_KEY] = False
        config.pop(CLUSTER_N_KEY, None)
        config[STAGES_KEY] = 2
        if PARTITIONS_KEY in config:
            config[PARTITIONS_KEY] = 1
        if config.get(ATOMIC_EPILOGUE_KEY):
            config[ATOMIC_EPILOGUE_KEY] = False
        config.pop(PARTIALS_KEY, None)
        return
    stages = config.get(STAGES_KEY, 2)
    if type(stages) is int and stages > maximum:
        config[STAGES_KEY] = maximum


def workspace_tile_n_choices_of(config_spec: ConfigSpec) -> tuple[int, ...]:
    """The ``cute_split_k_tile_n`` widths of a proved plain GEMM store's
    producer (``split_k_workspace.workspace_tile_n_choices``, kept on its
    ``WorkspaceGeometry``); empty without a proof or for the atomic
    pattern."""
    geometry = cast(
        "WorkspaceGeometry | None", config_spec.cute_split_k_workspace_geometry
    )
    return () if geometry is None else geometry.tile_n_choices


def workspace_search_fields(config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
    """The search fields of the split-K workspace schedule (two-CTA partition
    producer + reducer launch) of a proved plain GEMM store or atomic
    reduction, none without the proof (``cute_split_k_workspace_available``).
    Every search surface that offers the schedule takes its fields from here,
    so a seed's workspace knobs survive the search's seed transfer (flatten
    and canonicalize drop a knob the surface has no field for). The schedule
    compiles only on its own tile geometries, so random samples keep it off
    (``search_choices=(False,)``) and the search reaches it through the
    workspace heuristic's seeds and their mutations;
    ``cute_split_k_partitions`` appears when the kernel has no partition
    tunable of its own (``plain_store_partition_choices``);
    ``cute_split_k_atomic_epilogue`` (the producer reduces into the output
    itself, no reducer launch) when the proof is an atomic reduction into an
    output kept in a dtype with a packed atomic add; ``cute_split_k_partials``
    (16-bit partials) when a plain store's 16-bit output may take them
    (``split_k_workspace.partials_admissible``); ``cute_split_k_tile_n``
    when a plain store's producer may run an aligned width
    (``split_k_workspace.workspace_tile_n_choices``). The producer's cluster
    (``cute_split_k_cluster_n``) is the schedule's choice, not searched."""
    if not config_spec.cute_split_k_workspace_available:
        return {}
    fields: dict[str, ConfigSpecFragment] = {
        WORKSPACE_KEY: EnumFragment((False, True), search_choices=(False,)),
        STAGES_KEY: IntegerFragment(1, 16, 2),
    }
    if config_spec.cute_split_k_partition_choices:
        fields[PARTITIONS_KEY] = EnumFragment(
            config_spec.cute_split_k_partition_choices
        )
    if config_spec.cute_split_k_atomic_epilogue_available:
        fields[ATOMIC_EPILOGUE_KEY] = EnumFragment((False, True))
    if config_spec.cute_split_k_partials_available:
        fields[PARTIALS_KEY] = EnumFragment(PARTIALS_CHOICES)
    if widths := workspace_tile_n_choices_of(config_spec):
        fields[TILE_N_KEY] = EnumFragment((0, *widths))
    return fields
