from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .._process_state import random_here as random
from .base_search import PopulationBasedSearch
from .base_search import PopulationMember
from .base_search import performance
from .base_search import population_statistics
from .effort_profile import DIFFERENTIAL_EVOLUTION_DEFAULTS
from .pattern_search import InitialPopulationStrategy
from .pattern_search import random_fallback_population_target
from .pattern_search import trace_tie_tolerance
from helion._dist_utils import sync_seed

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..autotuner.effort_profile import AutotuneEffortProfile
    from ..runtime.config import Config
    from ..runtime.settings import Settings
    from .base_search import _AutotunableKernel
    from .config_generation import FlatConfig


class DifferentialEvolutionSearch(PopulationBasedSearch):
    """
    A search strategy that uses differential evolution to find the best config.
    """

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        population_size: int = DIFFERENTIAL_EVOLUTION_DEFAULTS.population_size,
        max_generations: int = DIFFERENTIAL_EVOLUTION_DEFAULTS.max_generations,
        crossover_rate: float = 0.8,
        immediate_update: bool | None = None,
        min_improvement_delta: float | None = None,
        patience: int | None = None,
        initial_population_strategy: InitialPopulationStrategy | None = None,
        best_available_pad_random: bool = DIFFERENTIAL_EVOLUTION_DEFAULTS.best_available_pad_random,
        finishing_rounds: int = 0,
        compile_timeout_lower_bound: float = DIFFERENTIAL_EVOLUTION_DEFAULTS.compile_timeout_lower_bound,
        compile_timeout_quantile: float = DIFFERENTIAL_EVOLUTION_DEFAULTS.compile_timeout_quantile,
    ) -> None:
        """
        Create a DifferentialEvolutionSearch autotuner.

        Args:
            kernel: The kernel to be autotuned.
            args: The arguments to be passed to the kernel.
            population_size: The size of the population.
            max_generations: The maximum number of generations to run.
            crossover_rate: The crossover rate for mutation.
            immediate_update: Whether to update population immediately after each evaluation.
            min_improvement_delta: Relative improvement threshold for early stopping.
                If None (default), early stopping is disabled. A search that
                times its candidates from the CUDA activity trace stops on
                the larger of this and what its readings repeat to
                (``_stop_tolerance``), so 0 no longer disables it there.
            patience: Number of generations without improvement before stopping.
                If None (default), early stopping is disabled.
            initial_population_strategy: Strategy for generating the initial population.
                FROM_RANDOM generates a random population.
                FROM_BEST_AVAILABLE uses cached configs from prior runs, and fills the
                remainder with random configs when best_available_pad_random is True.
                Can be overridden by HELION_AUTOTUNER_INITIAL_POPULATION env var (handled in default_autotuner_fn).
                If None is passed, defaults to FROM_RANDOM.
            best_available_pad_random: When True and using FROM_BEST_AVAILABLE, pad the
                cached configs with random configs to reach 2x population size.
                When False, use only the default and cached configs; random configs
                are added only as a fallback when every one of them fails to compile
                or run (see PopulationBasedSearch.benchmark_initial_population).
            finishing_rounds: Number of finishing rounds to run after the main search.
            compile_timeout_lower_bound: Lower bound for adaptive compile timeout in seconds.
            compile_timeout_quantile: Quantile of compile times to use for adaptive timeout.
        """
        super().__init__(kernel, args, finishing_rounds=finishing_rounds)
        if immediate_update is None:
            # Batched updates pay off only with a precompile pool; a backend
            # that merely renders candidates in forked workers (CuTe) still
            # compiles and times them one at a time.
            immediate_update = not (
                kernel.settings.autotune_precompile
                and kernel.config_spec.backend.supports_precompile()
            )
        if initial_population_strategy is None:
            initial_population_strategy = InitialPopulationStrategy.FROM_RANDOM
        self.initial_population_strategy = initial_population_strategy
        self.starts_from_earlier_winners: bool = (
            initial_population_strategy == InitialPopulationStrategy.FROM_RANDOM
        )
        self.best_available_pad_random = best_available_pad_random
        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.immediate_update = immediate_update
        self.min_improvement_delta = min_improvement_delta
        self.patience = patience
        self.compile_timeout_lower_bound = compile_timeout_lower_bound
        self.compile_timeout_quantile = compile_timeout_quantile

        # Early stopping state
        self.best_perf_history: list[float] = []
        self.generations_without_improvement = 0

    def _algorithm_cache_policy(self) -> dict[str, object]:
        return {
            "de_version": 1,
            "population_size": self.population_size,
            "max_generations": self.max_generations,
            "crossover_rate": self.crossover_rate,
            "immediate_update": self.immediate_update,
            "min_improvement_delta": self.min_improvement_delta,
            "patience": self.patience,
            "initial_population_strategy": self.initial_population_strategy,
            "best_available_pad_random": self.best_available_pad_random,
            "finishing_rounds": self.finishing_rounds,
            "compile_timeout_lower_bound": self.compile_timeout_lower_bound,
            "compile_timeout_quantile": self.compile_timeout_quantile,
        }

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        from ..runtime.settings import _get_initial_population_strategy

        assert profile.differential_evolution is not None
        strategy = _get_initial_population_strategy(
            profile.differential_evolution.initial_population_strategy,
            settings.autotune_initial_population_strategy,
        )
        return {
            "population_size": profile.differential_evolution.population_size,
            "max_generations": profile.differential_evolution.max_generations,
            "initial_population_strategy": strategy,
            "best_available_pad_random": profile.differential_evolution.best_available_pad_random,
            **super().get_kwargs_from_profile(profile, settings),
        }

    def _population_can_mutate(self) -> bool:
        """Whether the population has the four members a mutation draws.

        A population can end up smaller than that: a budget that cut the
        initial population short, a tiny search space, initial configs that
        a search which moved to the trace timer could not read there
        (``_read_on_settled_timer``). Such a search ends on what it has
        instead of failing in ``random.sample``.
        """
        if len(self.population) >= 4:
            return True
        self.log(
            f"The population has {len(self.population)} configs, fewer than "
            "the four a mutation draws: ending the search with them"
        )
        return False

    def mutate(self, x_index: int) -> FlatConfig:
        with sync_seed(process_group_name=self.kernel.env.process_group_name):
            a, b, c, *_ = [
                self.population[p]
                for p in random.sample(range(len(self.population)), 4)
                if p != x_index
            ]
            return self.config_gen.differential_mutation(
                self.population[x_index].flat_values,
                a.flat_values,
                b.flat_values,
                c.flat_values,
                self.crossover_rate,
            )

    def _generate_initial_population_flat(self) -> list[FlatConfig]:
        """
        Generate the initial population of flat configurations based on the strategy.

        Returns:
            A list of flat configurations for the initial population.
        """
        if (
            self.initial_population_strategy
            == InitialPopulationStrategy.FROM_BEST_AVAILABLE
        ):
            pop = self._generate_best_available_population_flat()
            if self.best_available_pad_random:
                target = self.population_size * 2
                n_random = max(0, target - len(pop))
                pop.extend(self.config_gen.random_initial_flats(n_random))
                return pop[:target]
            return pop

        return self.config_gen.random_population_flat(
            self.population_size * 2,
            user_seed_configs=self._autotune_seed_configs(),
            log_func=self.log,
        )

    def initial_two_generations(self) -> None:
        # The initial population is 2x larger so we can throw out the slowest half and give the tuning process a head start
        initial_population_name = self.initial_population_strategy.name
        with self._initial_population_batch():
            initial_members = self.benchmark_flat_batch(
                self._generate_initial_population_flat(),
                random_fallback_target=random_fallback_population_target(
                    self.initial_population_strategy,
                    self.best_available_pad_random,
                    self.config_spec,
                    self.population_size * 2,
                ),
            )
        oversized_population = sorted(initial_members, key=performance)
        self.log(
            f"Initial population (initial_population={initial_population_name}):",
            lambda: population_statistics(oversized_population),
        )
        self.population = oversized_population[: self.population_size]

    def _benchmark_mutation_batch(
        self, indices: Sequence[int]
    ) -> list[PopulationMember]:
        if not indices:
            return []
        flat_configs = [self.mutate(i) for i in indices]
        return self.benchmark_flat_batch(flat_configs)

    def iter_candidates(self) -> Iterator[tuple[int, PopulationMember]]:
        if self.immediate_update:
            for i in range(len(self.population)):
                candidates = self._benchmark_mutation_batch([i])
                if not candidates:
                    continue
                yield i, candidates[0]
        else:
            indices = list(range(len(self.population)))
            candidates = self._benchmark_mutation_batch(indices)
            yield from zip(indices, candidates, strict=True)

    def evolve_population(self) -> int:
        replaced = 0
        for i, candidate in self.iter_candidates():
            if self.compare(candidate, self.population[i]) < 0:
                self.population[i] = candidate
                replaced += 1
        return replaced

    def check_early_stopping(self) -> bool:
        """
        Check if early stopping criteria are met and update state.

        This method updates best_perf_history and generations_without_improvement,
        and returns whether the optimization should stop.

        Returns:
            True if optimization should stop early, False otherwise.
        """
        # Update history
        current_best = self.best.perf
        self.best_perf_history.append(current_best)

        if self.patience is None or len(self.best_perf_history) <= self.patience:
            return False

        # Check improvement over last patience generations
        past_best = self.best_perf_history[-self.patience - 1]

        if not (
            math.isfinite(current_best)
            and math.isfinite(past_best)
            and past_best != 0.0
        ):
            return False

        relative_improvement = abs(current_best / past_best - 1.0)

        tolerance = self._stop_tolerance(past_best)
        if tolerance is not None and relative_improvement < tolerance:
            # No significant improvement
            self.generations_without_improvement += 1
            if self.generations_without_improvement >= self.patience:
                self.log(
                    f"Early stopping at generation {self._autotune_metrics.num_generations}: "
                    f"no improvement >{tolerance:.1%} for {self.patience} generations"
                )
                return True
            return False

        # Significant improvement - reset counter
        self.generations_without_improvement = 0
        return False

    def _stop_tolerance(self, perf: float) -> float | None:
        """The relative move of the best reading from ``perf``, over the
        last ``patience`` generations, below which the early stop counts no
        improvement.

        ``min_improvement_delta`` (``None``: no early stop was asked for),
        except in a search that reads its candidates from the CUDA activity
        trace or from batched graph replays (``reads_kernel_durations``):
        there at least what its readings repeat to at ``perf``
        (``pattern_search.trace_tie_tolerance``), so a delta of 0 no longer
        switches the stop off in such a search. Such a
        timer resolves steps far smaller than it repeats to: a child can
        read a little below the best with no difference between the two,
        which the fixed delta counts as an improvement, so the stop is put
        off for as long as such readings keep coming. (The CUDA events it
        replaces read a short kernel in steps of about 2 us, where most
        such children read the same value.)

        The tolerance's measured part, the spread of the population's
        re-readings, needs members that were read twice. A comparison of
        ``evolve_population`` re-times a parent and child that both read
        within the re-timing threshold of the best (``compare``), so this
        search has them where that threshold is above 1; the surrogate
        hybrid's generations re-time no member, so its tolerance is the
        larger of the delta, the floor and the clock's ticks.

        Which child replaces its parent is unchanged, a lower reading does
        on either timer: a member replaced on a tie stays among the lowest
        readings of the history that the final verification draws its
        finalists from (``final_rebenchmark_best``).
        """
        if self.min_improvement_delta is None or not self.reads_kernel_durations:
            return self.min_improvement_delta
        return max(self.min_improvement_delta, trace_tie_tolerance(self, perf))

    def _autotune(self) -> Config:
        early_stopping_enabled = (
            self.min_improvement_delta is not None and self.patience is not None
        )
        initial_population_name = self.initial_population_strategy.name

        self.log(
            lambda: (
                f"Starting DifferentialEvolutionSearch with population={self.population_size}, "
                f"generations={self.max_generations}, crossover_rate={self.crossover_rate}, "
                f"initial_population={initial_population_name}, "
                f"early_stopping=(delta={self.min_improvement_delta}, patience={self.patience})"
            )
        )

        self.initial_two_generations()

        # Compute adaptive compile timeout based on initial population compile times
        self.set_adaptive_compile_timeout(
            self.population,
            min_seconds=self.compile_timeout_lower_bound,
            quantile=self.compile_timeout_quantile,
        )

        # Initialize early stopping tracking
        if early_stopping_enabled:
            self.best_perf_history = [self.best.perf]
            self.generations_without_improvement = 0

        for i in self._budgeted_range(2, self.max_generations):
            if not self._population_can_mutate():
                break
            self.set_generation(i)
            self.log(f"Generation {i} starting")
            replaced = self.evolve_population()
            self.log(f"Generation {i} complete: replaced={replaced}", self.statistics)

            # Check for convergence (only if early stopping enabled)
            if early_stopping_enabled and self.check_early_stopping():
                break

        self.rebenchmark_population()
        return self._finalize()
