"""The backend extension points of the autotuner: a backend's search surface.

A backend contributes config keys, flat fields, normalization phases and
compiler seeds to the backend-neutral ``ConfigSpec`` through one stateless
object returned by ``Backend.config_spec_extension()``.  Every method of
:class:`BackendSearchSurface` is the no-op default (Triton and Pallas add
nothing beyond their ``tunable_fragments``); the CuTe implementation lives in
``helion/_compiler/cute/autotune/search_surface.py``, and Metal's, whose
keys and fields apply to some kernels only, in
``helion/_compiler/metal/search_surface.py``.

The surface also hands every ``ConfigGeneration`` one
:class:`ConfigGenerationExtension` (``config_generation_extension``, stored
as ``generation.extension``): the per-generation hooks ``ConfigGeneration``
calls while narrowing its choices, repairing flat configs and seeding the
initial population, and the population-shaping hooks ``PatternSearch`` and
``PopulationBasedSearch`` read; the base class is the no-op default and the
CuTe implementation lives in
``helion/_compiler/cute/autotune/config_generation_ext.py``.

``ConfigSpec`` calls the hooks at fixed positions of its own pipeline, the
positions the inlined CuTe branches held before the extraction.  The flat-field
order and the ``normalize`` phase order are part of the autotune cache identity
and must not move.  Normalization runs the phases in this order::

    normalize_entry              before any generic step
    normalize_family_gates       after the generic cross_loop_pipeline gate
    normalize_knobs              after the unsupported-key check
    normalize_before_sequences   after ``provided_keys`` is captured
    normalize_after_sequences    after the block-id sequences are normalized
    reduction_loop_chunk_cap     inside the generic reduction-loop cap
    normalize_reduction_threads  after the generic reduction-loop cap
    normalize_after_defaults     after the generic defaults and the AMD MFMA step
    normalize_recurrence_families after the cross_loop_pipeline fragment
    normalize_pre_pid_type       before the Pallas / pid_type validation
    normalize_strategy           after the xcd_remap validation
    normalize_finalize           before the unknown-key check
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    import torch

    from ..runtime.config import Config
    from .block_id_sequence import BlockIdSequence
    from .config_fragment import ConfigSpecFragment
    from .config_generation import ConfigGeneration
    from .config_generation import FlatConfig
    from .config_spec import BlockSizeSpec
    from .config_spec import ConfigSpec
    from .config_spec import ReductionLoopSpec
    from .heuristic_policy import HeuristicPolicy


class BackendSearchSurface:
    """A backend's contribution to the autotuner search surface (no-op default).

    ``config_keys`` are the backend-specific config keys the backend accepts
    (searched or normalized); ``debug_keys`` are accepted by ``normalize`` but
    never searched, fingerprinted or seeded; ``implicit_default_keys`` are the
    keys ``normalize`` drops again when a config did not provide them.
    """

    config_keys: frozenset[str] = frozenset()
    debug_keys: frozenset[str] = frozenset()
    implicit_default_keys: frozenset[str] = frozenset()
    # Scalar compiler and schedule choices worth crossing with discovered layouts
    # before full-effort final selection. Empty for backends without this phase.
    compiler_refinement_keys: tuple[str, ...] = ()

    def supports_key(self, key: str) -> bool:
        """Whether this surface accepts a backend-specific config key."""
        return key in self.config_keys or key in self.debug_keys

    def heuristic_search_policy(
        self, config_spec: ConfigSpec
    ) -> HeuristicPolicy | None:
        """What ``HeuristicSearch`` should try first on ``config_spec``'s
        kernel (which single changes of the best seed, which knobs to walk
        early or leave alone, which structures to branch to, which knobs
        together lay a loop out on threads, for its geometry steps and its
        loop layouts), or ``None`` for the default policy, which knows
        nothing about the knobs."""
        return None

    def explain_unavailable_key(self, key: str, config_spec: ConfigSpec) -> str | None:
        """Why the config key ``key`` is unavailable to ``config_spec``'s
        search (a human-readable reason for the search-space log), or ``None``
        when this surface has nothing to say about it."""
        return None

    def eviction_policy_search_choices(
        self, config_spec: ConfigSpec, choices: Sequence[str]
    ) -> tuple[str, ...] | None:
        """The subset of the valid load eviction policies ``choices`` worth
        searching on ``config_spec``'s target (explicit configs may still use
        any of them), or ``None`` to search them all."""
        return None

    def default_target_device_capability(self) -> tuple[int, int] | None:
        """The capability a spec built without one validates against."""
        return None

    def default_target_device_capability_for(
        self, device: torch.device
    ) -> tuple[int, int] | None:
        """Resolve an explicit device, preserving existing no-argument hooks."""
        return self.default_target_device_capability()

    def fields(
        self, config_spec: ConfigSpec, *, flash_pipeline_family: str | None = None
    ) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment] | None:
        """The complete ordered flat-field table, or None for the generic table."""
        return None

    def multi_shape_search(
        self, specs: Sequence[ConfigSpec]
    ) -> contextlib.AbstractContextManager[None]:
        """Scope any joint search choices to the current multi-shape tuning."""
        return contextlib.nullcontext()

    def multi_shape_optional_fields(self, config_spec: ConfigSpec) -> frozenset[str]:
        """Fields used to propose configs in which another binding of the kernel may
        differ. It consumes the named configs that it can, and refuses the others."""
        return frozenset()

    def normalize_entry(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def other_reference_config(self, config_spec: ConfigSpec) -> Config | None:
        """The reference config of a kernel whose defaults do not make a valid one."""
        return None

    def is_normal(self, config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
        """Whether ``normalize_entry`` normalized all of ``config``."""
        return False

    def normalize_family_gates(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_knobs(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_before_sequences(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_after_sequences(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def reduction_loop_chunk_cap(
        self, config_spec: ConfigSpec, max_chunk: int, block_threshold: int
    ) -> int:
        """The chunk a too-large rolled reduction loop is capped to."""
        return min(max_chunk, block_threshold)

    def keeps_wide_persistent_reduction(
        self, config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
    ) -> bool:
        """Whether ``config`` keeps the reduction over ``block_id`` persistent
        although its extent passes the backend's reduction thread cap: its
        threads hold several of its elements each.  Normalization then leaves
        a persistent ``reduction_loops`` entry unrolled and the strategy
        dispatch does not force a loop (``TileStrategyDispatch``), except
        where it normalizes with ``_wide_persistent_rows`` False, as
        ``BoundKernel.render_rolled_fallback`` does for a config whose
        persistent form the backend refuses: that rolls the reduction as
        without this hook.  The default rolls every such reduction."""
        return False

    def normalize_reduction_threads(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        *,
        fix_invalid: bool,
        register_tiles: bool,
        override_persistence: bool,
        wide_persistent_rows: bool,
        rows_inside_lanes: bool,
    ) -> None:
        """Fit the reductions of ``config`` to the backend's thread budget;
        ``override_persistence`` keeps the None of one the override marks
        persistent (``ReductionLoopSpec.override_persistent``), and
        ``wide_persistent_rows`` that of one the backend holds in registers
        on fewer threads than its elements
        (``keeps_wide_persistent_reduction``). With the latter False on a
        rolled retry, the backend can also account for fixed tile threads
        that the initial budget did not count. With ``rows_inside_lanes``
        False, it rolls every persistent reduction that it can."""
        return

    def normalize_after_defaults(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_recurrence_families(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_pre_pid_type(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_strategy(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        return

    def normalize_finalize(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        *,
        fix_invalid: bool,
        provided_keys: set[str],
    ) -> None:
        return

    def seed_configs(self, config_spec: ConfigSpec) -> list[Config]:
        """The ordered compiler seeds of the spec's enabled families."""
        return []

    def repair_search_proposal(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        overrides: Mapping[str, object],
    ) -> tuple[str, ...]:
        """Hold ``config``, the options of a proposal that reaches a search
        from outside its flat search space, to what a search of this kernel
        under ``overrides`` proposes on its own
        (``ConfigSpec.search_proposal``).

        A backend that keeps an option out of its searches while it still
        validates the option in a config returns it here, in place, to the
        value every candidate of the search has, and names the options it
        changed. ``overrides`` say which search that is; applying them is
        not the hook's part, since the search layers them over the proposal
        afterwards (``ConfigGeneration.layer_overrides``). The default
        changes nothing: whatever normalization accepts may be proposed."""
        return ()

    def extra_fields(self, config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
        """Flat fields appended to the generic table (when ``fields`` returns
        None), before the user's tunables: the backend's knobs that apply to
        this kernel (``ConfigSpec.backend_facts``).  Default: none."""
        return {}

    def prepare_config_generation_overrides(
        self, config_spec: ConfigSpec, overrides: Mapping[str, object] | None
    ) -> tuple[dict[str, object] | None, str | None]:
        """Complete fixed overrides; returns them with the family they pin."""
        return (dict(overrides) if overrides else None, None)

    def flatten_missing_field_default(
        self, config_spec: ConfigSpec, key: str, config: dict[str, object]
    ) -> tuple[bool, object]:
        """``(True, value)`` when a field absent from ``config`` flattens to ``value``."""
        return False, None

    def prepare_override_normalization(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        overrides: Mapping[str, object],
    ) -> None:
        return

    def overrides_without_search(
        self,
        config_spec: ConfigSpec,
        config: Mapping[str, object],
        overrides: Mapping[str, object],
    ) -> dict[str, object] | None:
        """The options to compile in place of ``config``, which no search
        under ``overrides`` produced, or ``None`` to compile it as it is.

        ``autotune_config_overrides`` act on a search: every candidate is
        built with them. A config the kernel selects without one (an
        autotune cache hit, AOT tuning data, the default of a kernel that
        does not autotune) is compiled as it is, whatever the overrides
        name; the default keeps that. A backend returns a changed copy for
        the entries that must hold for such a config too, and leaves
        ``config`` itself alone: caches share the configs they return.

        The contract (``ConfigSpec.unsearched_config`` asks):

        * ``config_spec`` is the spec of the binding that compiles the
          config, and the answer may depend on it. The AOT standalone
          export of a kernel without static shapes and without a
          structural policy cannot follow that: its file holds the code of
          one binding for every call, and a call whose binding gets
          another answer than the binding the file holds is rejected
          (``AOTAutotuneCache._check_ordinary_dynamic_answer``). Under a
          structural policy such a kernel's calls share a variant by
          group, and a call whose answer generates other code than its
          group's is rejected as a binding collision
          (``AOTAutotuneCache._compile_policy_dynamic``). The export of a
          kernel with static shapes holds a variant per call and follows
          the answer. Without a structural policy, the file of a kernel
          that holds overrides keys every call by the tensor-descriptor
          predicates too, whichever calls the answer leaves with
          descriptor indexing (``AOTAutotuneCache._maybe_run_compile``).
        * The hook returns ``None`` for its own result and for a config a
          search under ``overrides`` produced. A config may come by more
          than once before it is compiled, and what a kernel compiles must
          not depend on how often the hook was asked. Options equal to
          ``config``'s are read as ``None``.
        * It reads ``overrides`` through ``overrides_held_without_search``
          alone, and is not asked where that holds nothing.

        A backend that replaces ``Backend.autotune`` and holds an override
        passes what it selects through ``BoundKernel._unsearched_config``
        itself. One exception, which ``Backend.autotune`` makes as well: for
        the carrier of ``Kernel.autotune_multi``
        (``_MultiShapeAutotuneArgs``) it returns its selection as made,
        since that call asks the hook for each of its bindings, the anchor
        among them."""
        return None

    def overrides_held_without_search(
        self, overrides: Mapping[str, object]
    ) -> dict[str, object]:
        """What ``overrides_without_search`` reads of ``overrides``: nothing
        by default.

        What a kernel generates from a config no search produced depends on
        its overrides through this alone, so it belongs to the identity of
        such an artifact: an AOT standalone export keeps what it generated
        under one answer apart from what it generates under another
        (``ConfigSpec.unsearched_overrides_identity``). A backend
        returns the entries the hook may apply, and may name entries that
        act alike once: two override sets with equal answers must generate
        the same code from every config. The answer is an identity, so the
        hook is given the overrides themselves; an empty answer is the one
        case the caller enforces, by not asking the hook
        (``ConfigSpec.unsearched_config``).

        An export holds a variant for every shape the kernel was called
        with, so the answer is read off the overrides alone, without the
        spec of one binding: an entry that can apply to some binding is
        named for all of them, the bindings it cannot apply to included. An
        answer that changed with the bound shape would set the shapes of
        one kernel apart: each would replace the file of the others, or
        under a structural policy be refused it.
        """
        return {}

    def trim_reference_config(self, config_spec: ConfigSpec, config: Config) -> None:
        """Drop the optional coordinates the public default config leaves implicit."""
        return

    def trim_default_config(self, config_spec: ConfigSpec, config: Config) -> None:
        """Drop the inert knobs of a normalized promoted default."""
        return

    def overlay_promoted_default(
        self,
        config_spec: ConfigSpec,
        base: dict[str, object],
        promoted: Mapping[str, object],
    ) -> None:
        """Drop the keys of the base default (``base``) that a promoted
        default's own knobs (``promoted``, layered over it next) re-derive."""
        return

    def prepare_decoded_overrides(
        self, generation: ConfigGeneration, config: Config, flat_values: FlatConfig
    ) -> None:
        """Recover a sampled coordinate whose physical meaning changes under a pin."""
        return

    def prepare_flat_config(
        self, config_spec: ConfigSpec, config: dict[str, object]
    ) -> None:
        """Repair an unflattened config before its strict normalization."""
        return

    def fingerprint_extra(self, config_spec: ConfigSpec) -> object | None:
        """Extra identity folded into the persistent autotune cache key."""
        return None

    def l2_evict_last_store_policy_supported(self, config_spec: ConfigSpec) -> bool:
        """Whether the fixed L2 evict-last store policy descriptor is valid."""
        return False

    def new_spec_state(self, config_spec: ConfigSpec) -> object | None:
        """Per-spec state built in ``ConfigSpec.__init__`` (CuTe: its tcgen05
        GEMM facade, read through ``ConfigSpec.tcgen05``)."""
        return None

    def pins_thread_knobs(self, config_spec: ConfigSpec, block_id: int) -> bool:
        """Whether the search pins the per-block thread knobs of ``block_id``
        (``num_threads``, the lane layout and the vector width) to their inert
        values; CuTe does so for the tensor-core blocks of a tcgen05 search
        whose proved pointwise region owns the other blocks."""
        return False

    def min_search_threads(self, config_spec: ConfigSpec, block_id: int) -> int:
        """Smallest positive ``num_threads`` value the search explores for
        ``block_id`` (a power of two; ``1`` searches every power of two up to
        the axis ceiling)."""
        return 1

    def eviction_policies(self) -> tuple[str, ...]:
        """The ``load_eviction_policies`` values this backend's loads accept
        (``""`` is the unhinted load every backend has)."""
        return ("",)

    def reduction_loop_limits(
        self,
        config_spec: ConfigSpec,
        block_id: int,
        threshold: int | None,
        max_chunk: int | None,
    ) -> tuple[int | None, int | None]:
        """The persistent thread threshold and rolled chunk limit of the
        reduction loop over ``block_id``, given the spec-wide defaults."""
        return threshold, max_chunk

    def explicit_reduction_chunk(
        self, config_spec: ConfigSpec, loop: ReductionLoopSpec, value: object
    ) -> object:
        """The ``reduction_loops`` entry ``value`` encodes to for ``loop``
        before flattening (``None`` is the persistent reduction); the default
        keeps the value as given."""
        return value

    def block_size_default(
        self, config_spec: ConfigSpec, block: BlockSizeSpec, default: int
    ) -> int:
        """The default (non-autotuned) size of ``block``.  ``default`` is what
        ``generic_block_size_default`` gives for the spec's block count and
        the product of its padded reduction-loop extents; the base surface
        keeps it."""
        return default

    def family_fragments(
        self, config_spec: ConfigSpec, family: str
    ) -> Mapping[str, ConfigSpecFragment]:
        """The searched fragments of the structural family ``family`` (the
        flash pipeline families; empty for a backend without any)."""
        return {}

    def config_generation_extension(
        self, generation: ConfigGeneration
    ) -> ConfigGenerationExtension:
        """The backend's hooks into ``generation`` (one object per generation,
        stored as ``ConfigGeneration.extension``)."""
        return ConfigGenerationExtension(generation)


class ConfigGenerationExtension:
    """A backend's contribution to one :class:`ConfigGeneration` (no-op default).

    ``ConfigGeneration`` calls the hooks at fixed positions of its own
    pipeline: ``narrow_search_choices`` before the flat field table is
    collected, ``repair_flat_config`` on every flat config it produces
    (defaults, random draws, mutations, ``flatten``),
    ``conditional_neighbor_updates`` when constructing search neighbors,
    ``shrink_for_threads`` when ``shrink_config`` bounds a random or mutated
    config without ``num_warps``, ``initial_population_flats`` first
    thing in ``random_population_flat`` and ``admits_random_initial_flat``
    on each random draw that pads the generic population of an iterative
    search.
    The structural-coverage hooks size and seed the population-based searches
    (``PatternSearch``, ``PopulationBasedSearch``); the defaults describe a
    surface without a structural design.  The CuTe implementation (SIMT
    launch-thread repairs, the flash structural coverage design) lives in
    ``helion/_compiler/cute/autotune/config_generation_ext.py``.
    """

    def __init__(self, generation: ConfigGeneration) -> None:
        self.generation = generation

    def narrow_search_choices(self) -> None:
        """Narrow the generation's field view before its flat table is built."""
        return

    def repair_flat_config(self, flat_config: FlatConfig) -> None:
        """Repair backend-coupled coordinates of a flat config in place."""
        return

    def conditional_neighbor_updates(
        self, base: FlatConfig, requested: FlatConfig
    ) -> Mapping[int, object]:
        """Deterministic prerequisite flat values for a requested search transition.

        This hook only affects neighbors, not explicit config normalization or
        identity. ConfigGeneration applies the updates atomically when all
        prerequisites are searchable and no frozen coordinate would change.
        """
        return {}

    def shrink_for_threads(
        self, flat_config: FlatConfig, max_elements_per_thread: int
    ) -> None:
        """Shrink a random or mutated config without ``num_warps`` in place
        so that each thread walks at most ``max_elements_per_thread``
        elements: its block sizes, and any thread count it sets that the
        launch could not take; the default leaves the config as drawn."""
        return

    def initial_population_flats(
        self,
        n: int,
        *,
        user_seed_configs: Sequence[Config],
        log_func: Callable[[str], None] | None,
    ) -> list[FlatConfig] | None:
        """A structurally designed initial population of ``n`` flat configs,
        or ``None`` for the generic seeds-then-random population."""
        return None

    def admits_random_initial_flat(self, flat_config: FlatConfig) -> bool:
        """Whether a random draw belongs in the generic initial population
        (``ConfigGeneration.random_population_flat``); the default admits
        every draw. A backend declines the draws of a surface on which they
        cannot compete with its seeds, and the population is then smaller
        than requested rather than padded with them. Seeds stand in for
        draws only where they start the search: a backend that decides by
        its seeds admits every draw of a search whose user filters its
        candidates (``ConfigGeneration.search_filters_configs``, set under
        ``autotune_config_filter``), where the filter says which seeds
        start it only when they are benchmarked. Asked for the starting
        points of an iterative search only: the candidates of a
        ``RandomSearch`` (``ConfigGeneration.random_population``) are its
        whole search and keep every draw."""
        return True

    def population_floor(self, n: int) -> int:
        """The smallest population that measures every structural leaf."""
        return n

    def deterministic_population_configs(self) -> list[Config]:
        """The normalized rows of the structural coverage design."""
        return []

    def structural_population_budget(self, population_size: int) -> int:
        """The deterministic-row budget of a population of ``population_size``."""
        return 0

    def structural_qualification_prefix_count(self) -> int:
        """Leading design rows reserved for structural qualification."""
        return 0

    def exact_effective_search_space_configs(
        self, max_raw_configs: int
    ) -> list[Config] | None:
        """Every distinct normalized config when the raw space is at most
        ``max_raw_configs`` points, else ``None``."""
        return None


# The surface of every backend without an extension of its own; stateless, so
# ``Backend.config_spec_extension`` hands out this one object.
EMPTY_SEARCH_SURFACE = BackendSearchSurface()
