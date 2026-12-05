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

if TYPE_CHECKING:
    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.config import Config

# The proved per-group row contraction runs as one persistent tcgen05 grouped
# GEMM that reads both operands in place (M/N-major TensorMaps over each
# group's row range) instead of the SIMT or one-CTA-per-tile lowerings.
# PRECONDITION where an operand is a flat buffer whose rows a position can
# cut (``ragged_k_gemm.window_can_cut_a_row``): every row of a group lies
# whole in the buffer.  The kernel reads a row that the buffer's first or
# last element cuts as zeros, where the source reads the elements of it that
# the buffer holds.  The autotuner is not offered the lowering there
# (``RaggedKFacts.offered``) and applies no tuning data that selects it
# (``ragged_k_config_is_offered``): only a config in which the caller names
# this key takes it.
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


@dataclass(frozen=True)
class RaggedKFacts:
    """What the config surface needs of a proved row contraction: where its
    ``(m, n, k)`` blocks sit in ``Config.block_sizes`` and, per tile the
    lowering has for this kernel, the deepest operand pipeline that fits
    beside the default epilogue (``stage_limits``) and beside every other
    ``(store rows, store stages)`` epilogue (``epilogue_limits``);
    ``short_tiles`` are the tiles whose K tile holds the rows of an average
    group (the row matrices hold at most that many rows a group).
    ``offered``: whether the autotuner gets the lowering's seeds, its
    coverage group and its search fields; not where an operand is a flat
    buffer whose rows a position can cut, on which only a config that names
    the lowering takes it (``RAGGED_K_KEY``'s precondition)."""

    block_indices: tuple[int, int, int]
    stage_limits: tuple[tuple[tuple[int, int, int], int], ...]
    epilogue_limits: tuple[tuple[tuple[int, int, int], tuple[int, int], int], ...] = ()
    short_tiles: tuple[tuple[int, int, int], ...] = ()
    offered: bool = True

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


def ragged_k_config_is_offered(config_spec: ConfigSpec, config: Config) -> bool:
    """Whether a tuner may apply ``config`` to this binding, as far as this
    lowering goes: not a config that takes the lowering where the binding is
    not offered it (``RaggedKFacts.offered``).  There the lowering holds
    under a precondition on the caller's data, so only a config that the
    caller names takes it: a search generates none, and tuning data
    collected on another shape of the kernel is not applied."""
    facts = ragged_k_facts_of(config_spec)
    return not (
        facts is not None
        and not facts.offered
        and config.get(RAGGED_K_KEY, False) is True
    )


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
