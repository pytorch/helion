"""Config knobs of the ragged-K grouped GEMM lowering (``ragged_k_gemm.py``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

from ...autotuner.config_fragment import BooleanFragment
from ...autotuner.config_fragment import ConfigSpecFragment
from ...autotuner.config_fragment import EnumFragment
from ...autotuner.config_fragment import IntegerFragment
from ...exc import InvalidConfig
from .tensormap_fetch_window import fetch_window_elements

if TYPE_CHECKING:
    from ...autotuner.config_spec import ConfigSpec

# The proved per-group row contraction runs as one persistent tcgen05 grouped
# GEMM that reads both operands in place (M/N-major TensorMaps over each
# group's row range) instead of the SIMT or one-CTA-per-tile lowerings.
RAGGED_K_KEY = "cute_ragged_k_gemm"
# Operand pipeline depth of that GEMM (A/B stages per CTA).
STAGES_KEY = "cute_ragged_k_stages"
STAGES_DEFAULT = 5
STAGES_MAX = 8
# The depth seeded where the row matrices hold at most one K tile of rows a
# group: the reduction of an average group's tile is then one or two stage
# loads, which a ring this deep holds beside the next tile's first.
STAGES_SHORT = 3
# The epilogue of that GEMM: a CTA stores its half of an output tile in
# boxes of this many output rows by 128 columns, staged in a ring of this
# many boxes.  Fewer, larger boxes cost fewer passes per tile; a deeper ring
# keeps more stores in flight.  Both take shared memory from the operand
# pipeline.
STORE_ROWS_KEY = "cute_ragged_k_store_rows"
STORE_ROWS_CHOICES = (32, 64)
STORE_STAGES_KEY = "cute_ragged_k_store_stages"
STORE_STAGES_CHOICES = (2, 4)
RAGGED_K_CONFIG_KEYS = frozenset(
    (RAGGED_K_KEY, STAGES_KEY, STORE_ROWS_KEY, STORE_STAGES_KEY)
)
_EPILOGUE_CHOICES = (
    (STORE_ROWS_KEY, STORE_ROWS_CHOICES),
    (STORE_STAGES_KEY, STORE_STAGES_CHOICES),
)

# Persistent SM100 tcgen05 ragged-K lowering (with optional K-gathered A^T):
# launches ``_ragged_k_sm100_runtime.Sm100RaggedKGemm`` directly with wrapped
# 4-D ragged TMA descriptors, independent of ``Config.block_sizes``.
RAGGED_K_SM100_MODE_KEY = "cute_ragged_k_sm100_mode"
RAGGED_K_SM100_MODE_CHOICES = ("off", "tma", "cpasync", "tma_gather4")
RAGGED_K_SM100_TILE_KEY = "cute_ragged_k_sm100_tile"
RAGGED_K_SM100_TILE_CHOICES = ("256x256", "256x512", "128x256", "128x128")
RAGGED_K_SM100_TILE_SHAPES: dict[str, tuple[int, int]] = {
    "256x256": (256, 256),
    "256x512": (256, 512),
    "128x256": (128, 256),
    "128x128": (128, 128),
}
RAGGED_K_SM100_SCHEDULER_KEY = "cute_ragged_k_sm100_scheduler"
RAGGED_K_SM100_SCHEDULER_CHOICES = ("clc", "static")
RAGGED_K_SM100_SWIZZLE_KEY = "cute_ragged_k_sm100_swizzle"
RAGGED_K_SM100_SWIZZLE_CHOICES = (1, 2, 4, 8)
RAGGED_K_SM100_RASTER_M_KEY = "cute_ragged_k_sm100_raster_m"
RAGGED_K_SM100_CONFIG_KEYS = frozenset(
    (
        RAGGED_K_SM100_MODE_KEY,
        RAGGED_K_SM100_TILE_KEY,
        RAGGED_K_SM100_SCHEDULER_KEY,
        RAGGED_K_SM100_SWIZZLE_KEY,
        RAGGED_K_SM100_RASTER_M_KEY,
    )
)


@dataclass(frozen=True)
class RaggedKSm100Facts:
    """What the config surface and heuristic need of a proved SM100 persistent
    ragged-K grouped GEMM (dense or K-gathered A^T)."""

    gathered: bool
    modes: tuple[str, ...]
    m: int
    n: int
    dtype_name: str
    default_mode: str = "off"


def ragged_k_sm100_facts_of(config_spec: ConfigSpec) -> RaggedKSm100Facts | None:
    """The SM100 persistent ragged-K facts recorded on ``config_spec``."""
    return cast("RaggedKSm100Facts | None", config_spec.cute_ragged_k_sm100_facts)


def sm100_operand_fetch_window_refusal(
    *,
    expression: str,
    rows: int,
    pitch: int,
    features: int,
    itemsize: int,
    wrapped: bool,
) -> str | None:
    """Single source of truth for the SM100 128 KiB TensorMap fetch-window rule.

    Wrapped 4-D ragged-K operands always receive the hardware's large-allocation
    class and must hold at least ``fetch_window_elements(itemsize)`` elements
    behind their first element.  Plain 2-D operands (gathered ``lhs`` under
    ``tma_gather4``) must not span the window while ending before it."""
    window = fetch_window_elements(itemsize)
    ends = (rows - 1) * pitch + features
    if wrapped:
        if ends < window:
            return (
                f"the wrapped ragged-K operand {expression} holds {ends} "
                f"elements behind its first, below the device's {window}-element "
                "(128 KiB) large-allocation TensorMap fetch window"
            )
    elif rows * pitch >= window > ends:
        return (
            f"the matrix {expression} of {rows} rows that lie {pitch} elements "
            f"apart spans the device's fetch window of {window} elements and "
            f"ends {ends} elements behind its first"
        )
    return None


@dataclass(frozen=True)
class RaggedKFacts:
    """What the config surface needs of a proved row contraction: where its
    ``(m, n, k)`` blocks sit in ``Config.block_sizes`` and, per tile the
    lowering has for this kernel, the deepest operand pipeline that fits
    beside the default epilogue (``stage_limits``) and beside every other
    ``(store rows, store stages)`` epilogue (``epilogue_limits``);
    ``short_tiles`` are the tiles whose K tile holds the rows of an average
    group (the row matrices hold at most that many rows a group)."""

    block_indices: tuple[int, int, int]
    stage_limits: tuple[tuple[tuple[int, int, int], int], ...]
    epilogue_limits: tuple[tuple[tuple[int, int, int], tuple[int, int], int], ...] = ()
    short_tiles: tuple[tuple[int, int, int], ...] = ()

    def stage_limit(
        self,
        block_sizes: object,
        epilogue: tuple[object, object] = (
            STORE_ROWS_CHOICES[0],
            STORE_STAGES_CHOICES[0],
        ),
    ) -> int | None:
        """The deepest pipeline of the tile ``block_sizes`` selects beside
        the ``(store rows, store stages)`` epilogue; ``None`` when the
        lowering has no such tile or the epilogue leaves it no stage."""
        if not isinstance(block_sizes, list) or len(block_sizes) <= max(
            self.block_indices
        ):
            return None
        tile = tuple(block_sizes[index] for index in self.block_indices)
        if epilogue == (STORE_ROWS_CHOICES[0], STORE_STAGES_CHOICES[0]):
            return dict(self.stage_limits).get(tile)
        for candidate, shape, limit in self.epilogue_limits:
            if candidate == tile and shape == epilogue:
                return limit
        return None


def ragged_k_facts_of(config_spec: ConfigSpec) -> RaggedKFacts | None:
    """The facts the heuristic recorded on ``config_spec``, which the
    backend-neutral spec keeps untyped."""
    return cast("RaggedKFacts | None", config_spec.cute_ragged_k_gemm_facts)


def normalize_ragged_k_config(
    config: dict[str, object],
    *,
    facts: RaggedKFacts | None,
    fix_invalid: bool,
    refusal: str | None = None,
) -> None:
    """``refusal``: the reason the lowering refuses a contraction it proved
    (``ragged_k_gemm.RaggedKRefusal``), which a config that asks for the
    lowering is told instead of the general requirement."""
    if facts is None:
        if (
            config.get(RAGGED_K_KEY, False) is not False
            or config.get(STAGES_KEY, STAGES_DEFAULT) != STAGES_DEFAULT
            or any(
                config.get(key, choices[0]) != choices[0]
                for key, choices in _EPILOGUE_CHOICES
            )
        ) and not fix_invalid:
            if refusal is not None:
                raise InvalidConfig(
                    f"{RAGGED_K_KEY} is refused for this per-group row "
                    f"contraction: {refusal}"
                )
            raise InvalidConfig(
                f"{RAGGED_K_KEY} requires a proved per-group row contraction "
                "(out[g] = lhs[rows_g].T @ rhs[rows_g] over offsets-delimited "
                "rows) whose output divides into the lowering's (m, n) tiles"
            )
        for key in RAGGED_K_CONFIG_KEYS:
            config.pop(key, None)
        return
    enabled = config.setdefault(RAGGED_K_KEY, False)
    stages = config.setdefault(STAGES_KEY, STAGES_DEFAULT)
    if type(enabled) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{RAGGED_K_KEY} must be a boolean")
        config[RAGGED_K_KEY] = False
    if type(stages) is not int or not 1 <= stages <= STAGES_MAX:
        if not fix_invalid:
            raise InvalidConfig(f"{STAGES_KEY} must be an integer in [1, {STAGES_MAX}]")
        config[STAGES_KEY] = STAGES_DEFAULT
    for key, choices in _EPILOGUE_CHOICES:
        value = config.setdefault(key, choices[0])
        if type(value) is not int or value not in choices:
            if not fix_invalid:
                raise InvalidConfig(f"{key} must be one of {choices}")
            config[key] = choices[0]


def finalize_ragged_k_config(
    config: dict[str, object], *, facts: RaggedKFacts | None, fix_invalid: bool
) -> None:
    """With the block sizes normalized: the lowering exists on its own tiles
    only, each with a bounded pipeline depth beside its epilogue.  A sampled
    config off those tiles keeps the ordinary lowering; an explicit one is an
    error."""
    if facts is None or config.get(RAGGED_K_KEY, False) is not True:
        return
    epilogue = (
        config.get(STORE_ROWS_KEY, STORE_ROWS_CHOICES[0]),
        config.get(STORE_STAGES_KEY, STORE_STAGES_CHOICES[0]),
    )
    limit = facts.stage_limit(config.get("block_sizes"), epilogue)
    stages = config.get(STAGES_KEY, STAGES_DEFAULT)
    assert type(stages) is int
    if limit is None:
        if not fix_invalid:
            if facts.stage_limit(config.get("block_sizes")) is not None:
                raise InvalidConfig(
                    f"{STORE_ROWS_KEY}={epilogue[0]} with {STORE_STAGES_KEY}="
                    f"{epilogue[1]} leaves no shared memory for an operand stage"
                )
            tiles = ", ".join(str(tile) for tile, _limit in facts.stage_limits)
            raise InvalidConfig(
                f"{RAGGED_K_KEY} requires one of its (m, n, k) tiles: {tiles}"
            )
        config[RAGGED_K_KEY] = False
    elif stages > limit:
        if not fix_invalid:
            raise InvalidConfig(
                f"{STAGES_KEY}={stages} does not fit shared memory on this tile "
                f"(at most {limit})"
            )
        config[STAGES_KEY] = limit


def ragged_k_search_fields() -> dict[str, ConfigSpecFragment]:
    """The search fields of the ragged-K grouped GEMM.  The lowering compiles
    on its own tiles only (``finalize_ragged_k_config`` folds any other
    sample onto the ordinary lowering), so the search reaches it through the
    heuristic's seeds, its declared coverage and their mutations."""
    return {
        RAGGED_K_KEY: BooleanFragment(),
        STAGES_KEY: IntegerFragment(1, STAGES_MAX, STAGES_DEFAULT),
        STORE_ROWS_KEY: EnumFragment(STORE_ROWS_CHOICES),
        STORE_STAGES_KEY: EnumFragment(STORE_STAGES_CHOICES),
    }


def normalize_ragged_k_sm100_config(
    config: dict[str, object],
    *,
    facts: RaggedKSm100Facts | None,
    fix_invalid: bool,
    refusal: str | None = None,
) -> None:
    """Validate and default the SM100 persistent ragged-K knobs."""
    if facts is None:
        if (
            config.get(RAGGED_K_SM100_MODE_KEY, "off") != "off"
            or config.get(RAGGED_K_SM100_TILE_KEY, RAGGED_K_SM100_TILE_CHOICES[0])
            != RAGGED_K_SM100_TILE_CHOICES[0]
            or config.get(
                RAGGED_K_SM100_SCHEDULER_KEY, RAGGED_K_SM100_SCHEDULER_CHOICES[0]
            )
            != RAGGED_K_SM100_SCHEDULER_CHOICES[0]
            or config.get(RAGGED_K_SM100_SWIZZLE_KEY, RAGGED_K_SM100_SWIZZLE_CHOICES[0])
            != RAGGED_K_SM100_SWIZZLE_CHOICES[0]
            or config.get(RAGGED_K_SM100_RASTER_M_KEY, True) is not True
        ) and not fix_invalid:
            if refusal is not None:
                raise InvalidConfig(
                    f"{RAGGED_K_SM100_MODE_KEY} is refused for this per-group "
                    f"row contraction: {refusal}"
                )
            raise InvalidConfig(
                f"{RAGGED_K_SM100_MODE_KEY} requires a proved SM100 per-group "
                "row contraction (dense or K-gathered A^T) with 16-byte aligned "
                "bf16/fp16 operands"
            )
        for key in RAGGED_K_SM100_CONFIG_KEYS:
            config.pop(key, None)
        return
    mode = config.setdefault(RAGGED_K_SM100_MODE_KEY, facts.default_mode)
    if type(mode) is not str or mode not in facts.modes:
        if not fix_invalid:
            raise InvalidConfig(
                f"{RAGGED_K_SM100_MODE_KEY} must be one of {facts.modes}"
            )
        config[RAGGED_K_SM100_MODE_KEY] = facts.default_mode
    tile = config.setdefault(RAGGED_K_SM100_TILE_KEY, RAGGED_K_SM100_TILE_CHOICES[0])
    if type(tile) is not str or tile not in RAGGED_K_SM100_TILE_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{RAGGED_K_SM100_TILE_KEY} must be one of "
                f"{RAGGED_K_SM100_TILE_CHOICES}"
            )
        config[RAGGED_K_SM100_TILE_KEY] = RAGGED_K_SM100_TILE_CHOICES[0]
    scheduler = config.setdefault(
        RAGGED_K_SM100_SCHEDULER_KEY, RAGGED_K_SM100_SCHEDULER_CHOICES[0]
    )
    if type(scheduler) is not str or scheduler not in RAGGED_K_SM100_SCHEDULER_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{RAGGED_K_SM100_SCHEDULER_KEY} must be one of "
                f"{RAGGED_K_SM100_SCHEDULER_CHOICES}"
            )
        config[RAGGED_K_SM100_SCHEDULER_KEY] = RAGGED_K_SM100_SCHEDULER_CHOICES[0]
    swizzle = config.setdefault(
        RAGGED_K_SM100_SWIZZLE_KEY, RAGGED_K_SM100_SWIZZLE_CHOICES[0]
    )
    if type(swizzle) is not int or swizzle not in RAGGED_K_SM100_SWIZZLE_CHOICES:
        if not fix_invalid:
            raise InvalidConfig(
                f"{RAGGED_K_SM100_SWIZZLE_KEY} must be one of "
                f"{RAGGED_K_SM100_SWIZZLE_CHOICES}"
            )
        config[RAGGED_K_SM100_SWIZZLE_KEY] = RAGGED_K_SM100_SWIZZLE_CHOICES[0]
    raster_m = config.setdefault(RAGGED_K_SM100_RASTER_M_KEY, True)
    if type(raster_m) is not bool:
        if not fix_invalid:
            raise InvalidConfig(f"{RAGGED_K_SM100_RASTER_M_KEY} must be a boolean")
        config[RAGGED_K_SM100_RASTER_M_KEY] = True
    # Canonicalize inert scheduler knobs when static persistence is selected so
    # autotune search does not compile duplicate static kernels.
    if fix_invalid and config.get(RAGGED_K_SM100_SCHEDULER_KEY) == "static":
        config[RAGGED_K_SM100_SWIZZLE_KEY] = RAGGED_K_SM100_SWIZZLE_CHOICES[0]
        config[RAGGED_K_SM100_RASTER_M_KEY] = True
    # The SM100 persistent lowering replaces the whole root; it cannot run
    # alongside the legacy template-rewrite lowering.
    if (
        config.get(RAGGED_K_SM100_MODE_KEY, "off") != "off"
        and config.get(RAGGED_K_KEY, False) is True
    ):
        if not fix_invalid:
            raise InvalidConfig(
                f"{RAGGED_K_SM100_MODE_KEY} cannot be combined with {RAGGED_K_KEY}=True"
            )
        config[RAGGED_K_KEY] = False


def ragged_k_sm100_search_fields(
    facts: RaggedKSm100Facts,
    *,
    lock_active: bool = False,
) -> dict[str, ConfigSpecFragment]:
    """Search fields of the SM100 persistent ragged-K grouped GEMM.

    When ``lock_active=True`` (SM100-only binds where the legacy template
    ragged-K lowering does not apply), ``search_choices`` excludes ``"off"`` so
    random autotune sampling and mutations stay on SM100 persistent modes
    instead of falling into slow scalar collective configs, while explicit
    ``Config``s with ``"off"`` remain valid in ``choices``."""
    active_modes = tuple(mode for mode in facts.modes if mode != "off")
    return {
        RAGGED_K_SM100_MODE_KEY: EnumFragment(
            facts.modes,
            search_choices=(active_modes if lock_active and active_modes else None),
        ),
        RAGGED_K_SM100_TILE_KEY: EnumFragment(RAGGED_K_SM100_TILE_CHOICES),
        RAGGED_K_SM100_SCHEDULER_KEY: EnumFragment(RAGGED_K_SM100_SCHEDULER_CHOICES),
        RAGGED_K_SM100_SWIZZLE_KEY: EnumFragment(RAGGED_K_SM100_SWIZZLE_CHOICES),
        RAGGED_K_SM100_RASTER_M_KEY: BooleanFragment(),
    }
