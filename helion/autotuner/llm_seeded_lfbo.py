"""Run a two-stage hybrid autotuner that seeds a local search with an LLM pass.

High-level flow:
1. Run ``LLMGuidedSearch`` for ``llm_max_rounds`` rounds and keep its best
   config. The hybrid defaults to 1 LLM round.
2. Run a second-stage non-LLM search, ``LFBOTreeSearch`` by default.
3. If the second stage supports best-available seeding, force
   ``FROM_BEST_AVAILABLE`` and inject the LLM best config so stage 2 can refine
   it instead of starting cold.
4. Report per-stage timing and config-count metrics, plus aggregated hybrid
   totals.

Setting ``llm_max_rounds=0`` skips the LLM stage and runs only the second
stage.
"""

from __future__ import annotations

import math
import os
import time
from typing import TYPE_CHECKING
from typing import cast

from .. import exc
from .._dist_utils import all_gather_object
from ..runtime.config import _config_key
from .base_search import BaseSearch
from .base_search import PopulationBasedSearch
from .benchmark_provider import LocalBenchmarkProvider
from .benchmark_provider import _FaultedKernels
from .benchmark_provider import _materialize_multi_shape_config
from .benchmark_provider import _MultiShapeAutotuneArgs
from .effort_profile import QUICK_LLM_SEARCH_DEFAULTS
from .llm.transport import DEFAULT_REQUEST_TIMEOUT_S
from .llm_search import LLMGuidedSearch
from .llm_search import guided_search_kwargs_from_config
from .pattern_search import InitialPopulationStrategy

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.settings import Settings
    from .base_search import _AutotunableKernel
    from .effort_profile import AutotuneEffortProfile


_DISALLOWED_SECOND_STAGE_ALGORITHMS = {
    "LLMGuidedSearch",
    "LLMSeededSearch",
    "LLMSeededLFBOTreeSearch",
}
_AGGREGATED_METRIC_FIELDS = (
    "num_configs_tested",
    "num_compile_failures",
    "num_worker_failures",
    "num_isolated_rebenchmark_timeouts",
    "num_worker_job_exceptions",
    "num_isolated_rebenchmark_exceptions",
    "num_accuracy_failures",
    "num_successful_candidate_measurements",
    "num_unique_sources",
    "num_source_deduplications",
    "num_generations",
)


def _resolve_second_stage_algorithm(name: str) -> type[BaseSearch]:
    """Resolve and validate the non-LLM search used in stage 2."""
    from . import search_algorithms

    search_cls = search_algorithms.get(name)
    if search_cls is None:
        raise ValueError(
            f"Unknown hybrid second-stage algorithm: {name}. "
            f"Valid options are: {', '.join(search_algorithms.keys())}"
        )
    if name in _DISALLOWED_SECOND_STAGE_ALGORITHMS:
        raise ValueError(
            f"Invalid hybrid second-stage algorithm: {name}. "
            "The second stage must be a non-LLM search algorithm."
        )
    return search_cls


def _supports_best_available_handoff(search_cls: type[BaseSearch]) -> bool:
    """Return whether the second stage supports FROM_BEST_AVAILABLE seeding."""
    from .differential_evolution import DifferentialEvolutionSearch
    from .pattern_search import PatternSearch

    return issubclass(search_cls, (PatternSearch, DifferentialEvolutionSearch))


class LLMSeededSearch(BaseSearch):
    """
    Generic hybrid autotuner that seeds a second-stage search with LLM proposals.

    The algorithm runs in two stages:
    1. Run ``LLMGuidedSearch`` for ``llm_max_rounds`` rounds and capture its best
       config in memory.
    2. Run the configured second-stage search algorithm. If the algorithm
       supports best-available seeding, it is switched to
       ``FROM_BEST_AVAILABLE`` so it can start from the LLM seed config.

    Setting ``llm_max_rounds=0`` disables the seed stage and runs only the
    second-stage search.
    """

    default_second_stage_algorithm = "LFBOTreeSearch"
    allow_second_stage_env_override = True
    hybrid_stage_breakdown: dict[str, object] | None

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        *,
        second_stage_algorithm: str | None = None,
        second_stage_kwargs: dict[str, object] | None = None,
        best_available_pad_random: bool = False,
        llm_provider: str | None = None,
        llm_model: str = QUICK_LLM_SEARCH_DEFAULTS.model,
        llm_configs_per_round: int = QUICK_LLM_SEARCH_DEFAULTS.configs_per_round,
        llm_max_rounds: int = QUICK_LLM_SEARCH_DEFAULTS.max_rounds,
        llm_initial_random_configs: int = QUICK_LLM_SEARCH_DEFAULTS.initial_random_configs,
        llm_compile_timeout_s: int | None = QUICK_LLM_SEARCH_DEFAULTS.compile_timeout_s,
        llm_api_base: str | None = None,
        llm_api_key: str | None = None,
        llm_request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        llm_effort_level: str | None = None,
        llm_fast_mode: bool = False,
    ) -> None:
        super().__init__(kernel, args)
        if llm_max_rounds < 0:
            raise ValueError("LLMSeededSearch llm_max_rounds must be >= 0")
        self.second_stage_algorithm = (
            second_stage_algorithm or type(self).default_second_stage_algorithm
        )
        self._second_stage_search_cls = _resolve_second_stage_algorithm(
            self.second_stage_algorithm
        )
        self._second_stage_supports_best_available_handoff = (
            _supports_best_available_handoff(self._second_stage_search_cls)
        )
        self.second_stage_kwargs = dict(second_stage_kwargs or {})
        self.best_available_pad_random = best_available_pad_random

        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.llm_configs_per_round = llm_configs_per_round
        self.llm_max_rounds = llm_max_rounds
        self.llm_initial_random_configs = llm_initial_random_configs
        self.llm_compile_timeout_s = llm_compile_timeout_s
        self.llm_api_base = llm_api_base
        self.llm_api_key = llm_api_key
        self.llm_request_timeout_s = llm_request_timeout_s
        self.llm_effort_level = llm_effort_level
        self.llm_fast_mode = llm_fast_mode

        self.hybrid_stage_breakdown = None

    def _algorithm_cache_policy(self) -> dict[str, object] | None:
        # A sound policy must include the effective policy of both possible
        # child searches. Constructing those children here performs real search
        # setup (RandomSearch even samples its population) and can fail before
        # autotuning starts. Fail closed until child policies have a pure,
        # constructor-free representation.
        return None

    @classmethod
    def _get_default_second_stage_algorithm(cls) -> str:
        """Read the default stage-2 algorithm, optionally from env."""
        if (
            cls.allow_second_stage_env_override
            and (value := os.environ.get("HELION_HYBRID_SECOND_STAGE_ALGORITHM"))
            is not None
        ):
            return value
        return cls.default_second_stage_algorithm

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        """Combine shared LLM defaults with the chosen second-stage profile."""
        second_stage_algorithm = cls._get_default_second_stage_algorithm()
        second_stage_cls = _resolve_second_stage_algorithm(second_stage_algorithm)

        # The hybrid uses a quick LLM seed stage by default, even under full effort.
        guided_kwargs = guided_search_kwargs_from_config(
            QUICK_LLM_SEARCH_DEFAULTS, settings
        )
        llm_kwargs: dict[str, object] = {
            f"llm_{k}": v for k, v in guided_kwargs.items()
        }

        kwargs = {
            **super().get_kwargs_from_profile(profile, settings),
            "second_stage_algorithm": second_stage_algorithm,
            "second_stage_kwargs": second_stage_cls.get_kwargs_from_profile(
                profile, settings
            ),
            **llm_kwargs,
            "best_available_pad_random": False,
        }

        if (value := os.environ.get("HELION_HYBRID_LLM_MAX_ROUNDS")) is not None:
            kwargs["llm_max_rounds"] = int(value)
        return kwargs

    def _make_llm_search(self) -> LLMGuidedSearch:
        """Construct the stage-1 guided search from llm_* settings."""
        return LLMGuidedSearch(
            self.kernel,
            self.args,
            finishing_rounds=0,
            provider=self.llm_provider,
            model=self.llm_model,
            configs_per_round=self.llm_configs_per_round,
            max_rounds=self.llm_max_rounds,
            initial_random_configs=self.llm_initial_random_configs,
            compile_timeout_s=self.llm_compile_timeout_s,
            api_base=self.llm_api_base,
            api_key=self.llm_api_key,
            request_timeout_s=self.llm_request_timeout_s,
            effort_level=self.llm_effort_level,
            fast_mode=self.llm_fast_mode,
        )

    def _second_stage_search_kwargs(self, *, seeded: bool) -> dict[str, object]:
        """Build the stage-2 kwargs, forcing best-available seeding when supported."""
        kwargs = dict(self.second_stage_kwargs)
        if not seeded:
            return kwargs

        if not self._second_stage_supports_best_available_handoff:
            self.log(
                f"Second-stage algorithm {self.second_stage_algorithm} "
                "does not support FROM_BEST_AVAILABLE initialization; "
                "the LLM seed may not influence the next stage."
            )
            return kwargs

        kwargs["initial_population_strategy"] = (
            InitialPopulationStrategy.FROM_BEST_AVAILABLE
        )
        kwargs["best_available_pad_random"] = self.best_available_pad_random
        return kwargs

    def _make_second_stage_search(self, *, seeded: bool) -> BaseSearch:
        """Construct stage 2 and enable best-available seeding when supported."""
        factory = cast("Callable[..., BaseSearch]", self._second_stage_search_cls)
        return factory(
            self.kernel,
            self.args,
            **self._second_stage_search_kwargs(seeded=seeded),
        )

    def _inject_seed_into_second_stage(
        self,
        second_stage_search: BaseSearch,
        llm_seed_config: Config,
        llm_search: LLMGuidedSearch | None = None,
    ) -> None:
        """Pass the best LLM config into searches that expose the seed hook.

        For LFBO stage 2, also seed the surrogate's training set so LFBO
        learns from the LLM's exploration, not just the single best config.
        """
        if not self._second_stage_supports_best_available_handoff:
            return
        seeded_search = cast("PopulationBasedSearch", second_stage_search)
        seeded_search.set_best_available_seed_configs([llm_seed_config])

        from .surrogate_pattern_search import LFBOPatternSearch

        if llm_search is not None and isinstance(seeded_search, LFBOPatternSearch):
            results = llm_search._all_benchmark_results
            if self._faulted is not None and self._faulted.configs:
                results = [
                    result
                    for result in results
                    if not self._faulted.matches(
                        result.config, result.fn, self.config_spec.backend
                    )
                ]
            seeded_search.seed_training_data(results)
            self.log(
                f"Seeded LFBO surrogate with {len(results)} (config, perf) pairs "
                "from the LLM stage."
            )

    def _second_stage_left_seed_untimed(
        self, second_stage_search: BaseSearch, llm_seed_config: Config | None
    ) -> bool:
        """Whether stage 2 was handed ``llm_seed_config`` and did not time
        it: a config can be legal with options the stage has no coordinate
        for, and its transfer onto the stage's flat fields then raises or
        yields another config
        (``PopulationBasedSearch.untimed_best_available_seeds``)."""
        if (
            llm_seed_config is None
            or not self._second_stage_supports_best_available_handoff
        ):
            return False
        seeded_search = cast("PopulationBasedSearch", second_stage_search)
        return any(
            config is llm_seed_config
            for config in seeded_search.untimed_best_available_seeds
        )

    def _select_between_stages(
        self,
        llm_search: LLMGuidedSearch | None,
        llm_seed_config: Config,
        second_stage_search: BaseSearch,
        best_config: Config | None,
    ) -> tuple[bool, float, str]:
        """For a seed stage 2 did not time: whether the hybrid returns the
        LLM stage's config, the reading of the config it returns, and what
        decided, for the log.

        Where stage 2 found no config that is the LLM stage's, with that
        stage's reading. Otherwise the two stages' configs are timed here,
        in one batch on this search's own benchmark provider. The stages'
        own readings do not compare: stage 2 may have moved to the CUDA
        activity trace or to batched graph replays
        (``PopulationBasedSearch.reads_kernel_durations``), whose readings
        leave out the launch latency of the LLM stage's event readings. The
        faster config of the batch is returned with its
        reading there, and a config the batch does not read loses to one it
        reads. Where it reads neither, each config keeps the reading of its
        own stage and stage 2's stays, unless the batch rejected that one:
        for what it computes or generates, or with an error (see below).
        Then the LLM stage's config is returned where the batch did not
        reject it as well. Where it did, each config passed its own stage
        and neither its latest check, and the search has found no config
        (``NoConfigFound``).

        Under a process group every rank selects the same config: the
        readings are the same on every rank, and a config is rejected where
        any rank's batch rejected it. A config that comes back on its
        stage's reading keeps what that stage measured for it over several
        shapes (``_stage_measurement``)."""
        llm_perf = self._finite_perf(llm_search)
        llm_stage_reading = math.inf if llm_perf is None else llm_perf
        if best_config is None:
            return True, llm_stage_reading, "the stage having found none"
        llm_measured = self._stage_measurement(llm_seed_config)
        stage_measured = self._stage_measurement(best_config)
        llm_result, stage_result = self.benchmark_batch(
            [llm_seed_config, best_config],
            desc="Comparing the two stages' configs",
            raise_if_no_viable_config=False,
        )
        if llm_result.perf < stage_result.perf:
            return True, llm_result.perf, "on a timing of the two"
        if math.isfinite(stage_result.perf):
            return False, stage_result.perf, "on a timing of the two"
        # Neither was read. A config the batch never tried or that did not
        # finish there ("skipped", "timeout") keeps what its stage found. A
        # config the batch rejected does not, and "error" is a rejection
        # with the two statuses that say so: a failed accuracy check comes
        # back as "error" from a provider that does not settle configs by
        # their generated source (``LocalBenchmarkProvider`` under a backend
        # that does not deduplicate sources), and a config that raised when
        # it ran here is no more to be returned than one that computed
        # something else. A provider that joins several shapes
        # (``MultiShapeBenchmarkProvider``) says "error" for a config that
        # any shape did not read, and "timeout" where a shape timed out,
        # whatever another shape found: its per-shape statuses tell, and a
        # config that one shape rejected is rejected.
        rejected = ("accuracy_error", "source_rejected", "error")
        # The ranks of a process group have to select alike. They are here
        # together: the provider gives every rank one reading of a config
        # (``sync_object``) and none where a rank failed. Their statuses
        # differ, though: a config whose code one rank could not generate
        # is an "error" there and a "peer_compilation_fail" on the others.
        # So a config counts as rejected where any rank's batch rejected it
        # (one rank's "timeout" is a "peer_compilation_fail" on the others
        # as well, and no rejection on any).
        views = all_gather_object(
            tuple(
                result.status in rejected
                or any(status in rejected for status in result.per_shape_statuses)
                for result in (llm_result, stage_result)
            ),
            process_group_name=self.kernel.env.process_group_name,
        )
        llm_rejected = any(view[0] for view in views)
        stage_rejected = any(view[1] for view in views)
        if not stage_rejected:
            self._keep_stage_measurement(stage_measured)
            return (
                False,
                second_stage_search.best_perf_so_far,
                "a timing of the two having read neither",
            )
        if not llm_rejected:
            self._keep_stage_measurement(llm_measured)
            return (
                True,
                llm_stage_reading,
                "a timing of the two having read neither and rejected the stage's",
            )
        self.log(
            f"{self.second_stage_algorithm} did not time the LLM stage's best "
            "config as it was given, and a timing of the two stages' configs "
            f"rejected both (the LLM stage's: {llm_result.status}, the "
            f"stage's own best: {stage_result.status})"
        )
        raise exc.NoConfigFound

    def _stage_measurement(
        self, config: Config
    ) -> dict[object, tuple[tuple[float, ...], float, tuple[str, ...]]]:
        """What a stage measured for ``config`` over several shapes, under
        its key in the measurements the stages and this search share. Empty
        for a search of one shape.

        ``MultiShapeBenchmarkProvider`` writes each config it runs into
        those measurements, one it does not read as well, over what a stage
        left there, and the search's caller reads the entry of the config
        that comes back (``has_valid_measurement``). A config the hybrid
        returns on its stage's reading therefore gets its stage's entry
        back (``_keep_stage_measurement``)."""
        if not isinstance(self.args, _MultiShapeAutotuneArgs):
            return {}
        key = _config_key(
            _materialize_multi_shape_config(self.kernel.config_spec, config, self.args)
        )
        measured = self.args.measurements.get(key)
        return {} if measured is None else {key: measured}

    def _keep_stage_measurement(
        self,
        measured: dict[object, tuple[tuple[float, ...], float, tuple[str, ...]]],
    ) -> None:
        """Put a stage's measurement of a config back
        (``_stage_measurement``)."""
        if isinstance(self.args, _MultiShapeAutotuneArgs):
            self.args.measurements.update(measured)

    @staticmethod
    def _finite_perf(search: BaseSearch | None) -> float | None:
        """Return a search's best perf when finite, else None for reporting."""
        if search is None or not math.isfinite(search.best_perf_so_far):
            return None
        return search.best_perf_so_far

    def _run_llm_seed_stage(
        self,
    ) -> tuple[LLMGuidedSearch | None, Config | None, float]:
        """Run the optional stage-1 LLM search and return its best config."""
        if self.llm_max_rounds <= 0:
            return None, None, 0.0

        self.log(
            "Hybrid stage 1/2: "
            f"LLMGuidedSearch for {self.llm_max_rounds} round(s) "
            f"with {self.llm_configs_per_round} configs/round"
        )
        llm_search = self._make_llm_search()
        self._share_stage_state(llm_search)
        # Its config seeds stage 2, which times it again and simplifies what
        # it selects itself. (A config stage 2 does not time comes back from
        # the hybrid as this stage measured it.)
        llm_search._simplifies_selected_config = False
        llm_start = time.perf_counter()
        try:
            llm_seed_config = llm_search.autotune(skip_cache=True)
        except exc.NoConfigFound:
            if not isinstance(self.args, _MultiShapeAutotuneArgs):
                raise
            llm_seed_config = None
        if isinstance(self.args, _MultiShapeAutotuneArgs) and not math.isfinite(
            llm_search.best_perf_so_far
        ):
            llm_seed_config = None
        llm_wall_time = time.perf_counter() - llm_start
        return llm_search, llm_seed_config, llm_wall_time

    def _share_stage_state(self, stage: BaseSearch) -> None:
        # Either stage can supply the winner saved by the outer AOT cache.
        # Apply its export checks and retain the inputs to the user's filter.
        stage._requires_unversioned_aot_export = self._requires_unversioned_aot_export
        stage._aot_filter_inputs = self._aot_filter_inputs
        # The hybrid's own provider may compare the stages' winners.
        # Keep it and the stage providers on the same fault record.
        if self._faulted is None:
            self._faulted = _FaultedKernels()
        provider = getattr(self, "benchmark_provider", None)
        if isinstance(provider, LocalBenchmarkProvider):
            provider._faulted = self._faulted
        stage._faulted = self._faulted.next_stage()

    def _run_second_stage(
        self,
        llm_seed_config: Config | None,
        llm_search: LLMGuidedSearch | None = None,
    ) -> tuple[BaseSearch, Config | None, float]:
        """Run stage 2, optionally seeded from the stage-1 best config."""
        seeded = llm_seed_config is not None
        self.log(
            "Hybrid stage 2/2: "
            + (
                f"running {self.second_stage_algorithm} from best available seed"
                if seeded
                else f"running {self.second_stage_algorithm} without LLM seed"
            )
        )
        second_stage_search = self._make_second_stage_search(seeded=seeded)
        self._share_stage_state(second_stage_search)
        if llm_seed_config is not None:
            self._inject_seed_into_second_stage(
                second_stage_search, llm_seed_config, llm_search
            )
        second_stage_start = time.perf_counter()
        try:
            best_config = second_stage_search.autotune(skip_cache=self._skip_cache)
        except exc.NoConfigFound:
            # A stage that found no config and did not time the seed says
            # nothing about the seed, which the hybrid then returns
            # (``_autotune``).
            if not isinstance(
                self.args, _MultiShapeAutotuneArgs
            ) and not self._second_stage_left_seed_untimed(
                second_stage_search, llm_seed_config
            ):
                raise
            best_config = None
        if isinstance(self.args, _MultiShapeAutotuneArgs) and not math.isfinite(
            second_stage_search.best_perf_so_far
        ):
            best_config = None
        second_stage_wall_time = time.perf_counter() - second_stage_start
        return second_stage_search, best_config, second_stage_wall_time

    def _finalize_stage_metrics(
        self,
        llm_search: LLMGuidedSearch | None,
        llm_seed_config: Config | None,
        llm_wall_time: float,
        second_stage_search: BaseSearch,
        second_stage_wall_time: float,
        *,
        seed_untimed: bool = False,
    ) -> None:
        """Merge per-stage timing and autotune metrics into the hybrid summary.

        ``seed_untimed``: stage 2 did not time the LLM stage's config
        (``_second_stage_left_seed_untimed``); the caller then selects
        between the stages and sets the reading of the config it returns
        (``_select_between_stages``)."""

        llm_metrics = llm_search._autotune_metrics if llm_search else None
        second_stage_metrics = second_stage_search._autotune_metrics
        second_stage_tested = second_stage_metrics.num_configs_tested
        llm_perf = (
            self._finite_perf(llm_search) if llm_seed_config is not None else None
        )
        second_stage_perf = self._finite_perf(second_stage_search)
        performance_unit = self.performance_unit
        second_stage_traced = (
            isinstance(second_stage_search, PopulationBasedSearch)
            and second_stage_search.traces_candidates
        )
        second_stage_replayed = (
            isinstance(second_stage_search, PopulationBasedSearch)
            and second_stage_search.replays_candidates
        )

        self.hybrid_stage_breakdown = {
            # (False as well for a seed stage 2 did not time as it was
            # given, option for option)
            "used_llm_seed": llm_seed_config is not None and not seed_untimed,
            "objective_unit": performance_unit,
            "llm_seed_objective": llm_perf,
            "llm_seed_perf_ms": llm_perf if performance_unit == "ms" else None,
            "llm_seed_time_s": llm_wall_time,
            "llm_seed_configs_tested": (
                llm_metrics.num_configs_tested if llm_metrics else 0
            ),
            "llm_seed_config": (
                dict(llm_seed_config) if llm_seed_config is not None else None
            ),
            "second_stage_algorithm": self.second_stage_algorithm,
            "second_stage_objective": second_stage_perf,
            "second_stage_perf_ms": (
                second_stage_perf if performance_unit == "ms" else None
            ),
            "second_stage_time_s": second_stage_wall_time,
            "second_stage_configs_tested": second_stage_tested,
            # the second stage's objective is a kernel duration from the CUDA
            # activity trace, or from batched graph replays; the LLM stage's
            # is always a CUDA-event reading
            "second_stage_traced": second_stage_traced,
            "second_stage_replayed": second_stage_replayed,
        }

        # Aggregate metrics from both stages
        for field in _AGGREGATED_METRIC_FIELDS:
            setattr(
                self._autotune_metrics,
                field,
                (getattr(llm_metrics, field) if llm_metrics else 0)
                + getattr(second_stage_metrics, field),
            )

        # A second stage that moved to the trace timer or to batched graph
        # replays (``PopulationBasedSearch.reads_kernel_durations``) timed
        # the seed again and reads every config without what an event pair
        # adds to a launch, which the LLM stage's CUDA-event readings carry:
        # the best of the two stages is then the second stage's, not the
        # lower number. (Where stage 2 did not time the seed, the caller
        # sets the reading of the config it returns.)
        stages = (
            (second_stage_search,)
            if llm_seed_config is None or second_stage_traced or second_stage_replayed
            else (llm_search, second_stage_search)
        )
        candidate_best = [
            stage.best_perf_so_far
            for stage in stages
            if stage is not None and math.isfinite(stage.best_perf_so_far)
        ]
        self.best_perf_so_far = min(candidate_best) if candidate_best else math.inf

    @property
    def _ranks_by_trace(self) -> bool:
        breakdown = self.hybrid_stage_breakdown
        return breakdown is not None and breakdown["second_stage_traced"] is True

    @property
    def ranks_by_graph_replays(self) -> bool:
        # (its second stage's timer, which read the seed stage's config again
        # when stage 2 timed it, ``_finalize_stage_metrics``; where stage 2
        # left it untimed, the hybrid compares the two stages' configs on
        # its own provider's events, ``_select_between_stages``)
        breakdown = self.hybrid_stage_breakdown
        return breakdown is not None and breakdown["second_stage_replayed"] is True

    def _refresh_seed_readings(self, llm_search: LLMGuidedSearch) -> None:
        """Retire stage-two aliases and remove their times from the summary."""
        faults = self._faulted
        if faults is None or not faults.configs:
            return
        # Discover aliases even for earlier configs no longer in the
        # population. The prompt rows only hold the latest measurement
        # per config, so compute the objective from the actual histories.
        retired = False
        for result in llm_search._all_benchmark_results:
            if faults.matches(result.config, result.fn, self.config_spec.backend):
                retired = True
        for member in llm_search._rebenchmark_candidates(()):
            if llm_search._retire_if_faulted(member):
                retired = True
        if retired:
            llm_search._recompute_best_perf(())

    def _autotune(self) -> Config:
        """Run the optional LLM seed stage, then the configured second stage."""
        self.log(
            f"Starting {type(self).__name__} with "
            f"second_stage_algorithm={self.second_stage_algorithm}, "
            f"llm_max_rounds={self.llm_max_rounds}, "
            f"llm_configs_per_round={self.llm_configs_per_round}, "
            f"best_available_pad_random={self.best_available_pad_random}"
        )

        # Stage 1: run the LLM seed search when enabled and keep its best config.
        llm_search, llm_seed_config, llm_wall_time = self._run_llm_seed_stage()
        # Stage 2: run the configured follow-up search, seeded when stage 1 found a config.
        second_stage_search, best_config, second_stage_wall_time = (
            self._run_second_stage(llm_seed_config, llm_search)
        )

        # A failure in stage 2 can also retire the seed through a
        # different config that compiled to the same source or callable.
        if (
            self._faulted is not None
            and self._faulted.configs
            and llm_seed_config is not None
        ):
            if llm_search is not None:
                self._refresh_seed_readings(llm_search)
            if llm_seed_config in self._faulted.configs:
                llm_seed_config = None
                if best_config is None:
                    raise exc.NoConfigFound
        # A seed stage 2 did not time was timed by the LLM stage alone: the
        # hybrid then selects between the stages itself.
        seed_untimed = self._second_stage_left_seed_untimed(
            second_stage_search, llm_seed_config
        )
        self._finalize_stage_metrics(
            llm_search,
            llm_seed_config,
            llm_wall_time,
            second_stage_search,
            second_stage_wall_time,
            seed_untimed=seed_untimed,
        )
        if seed_untimed:
            assert llm_seed_config is not None
            selects_llm_config, self.best_perf_so_far, decided = (
                self._select_between_stages(
                    llm_search, llm_seed_config, second_stage_search, best_config
                )
            )
            self.log(
                f"{self.second_stage_algorithm} did not time the LLM stage's "
                "best config as it was given; selecting "
                + ("that config" if selects_llm_config else "the stage's own best")
                + f", {decided}"
            )
            if selects_llm_config:
                return llm_seed_config
        if best_config is not None:
            # Stage 2 also says which config its kernel was measured under
            # (it can return a simpler config of it), so this search's
            # "selected" trace event joins the stage's trial rows.
            self._selected_config_measured_as = (
                second_stage_search._selected_config_measured_as
            )
            return best_config
        if llm_seed_config is not None:
            return llm_seed_config
        raise exc.NoConfigFound


class LLMSeededLFBOTreeSearch(LLMSeededSearch):
    """Convenience wrapper for the common LLM-seeded LFBO tree search pipeline.

    LFBO-specific stage-2 settings should be passed through ``second_stage_kwargs``.
    """

    allow_second_stage_env_override = False

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        """Drop the explicit stage-2 algorithm knob from the LFBO convenience API."""
        kwargs = super().get_kwargs_from_profile(profile, settings)
        kwargs.pop("second_stage_algorithm", None)
        return kwargs

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        *,
        second_stage_kwargs: dict[str, object] | None = None,
        best_available_pad_random: bool = False,
        llm_provider: str | None = None,
        llm_model: str = QUICK_LLM_SEARCH_DEFAULTS.model,
        llm_configs_per_round: int = QUICK_LLM_SEARCH_DEFAULTS.configs_per_round,
        llm_max_rounds: int = QUICK_LLM_SEARCH_DEFAULTS.max_rounds,
        llm_initial_random_configs: int = QUICK_LLM_SEARCH_DEFAULTS.initial_random_configs,
        llm_compile_timeout_s: int | None = QUICK_LLM_SEARCH_DEFAULTS.compile_timeout_s,
        llm_api_base: str | None = None,
        llm_api_key: str | None = None,
        llm_request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        llm_effort_level: str | None = None,
        llm_fast_mode: bool = False,
    ) -> None:
        super().__init__(
            kernel,
            args,
            second_stage_algorithm="LFBOTreeSearch",
            second_stage_kwargs=second_stage_kwargs,
            best_available_pad_random=best_available_pad_random,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_configs_per_round=llm_configs_per_round,
            llm_max_rounds=llm_max_rounds,
            llm_initial_random_configs=llm_initial_random_configs,
            llm_compile_timeout_s=llm_compile_timeout_s,
            llm_api_base=llm_api_base,
            llm_api_key=llm_api_key,
            llm_request_timeout_s=llm_request_timeout_s,
            llm_effort_level=llm_effort_level,
            llm_fast_mode=llm_fast_mode,
        )
