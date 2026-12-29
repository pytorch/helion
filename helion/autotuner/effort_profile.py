from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Literal

AutotuneEffort = Literal["none", "quick", "full"]
InitialPopulation = Literal["from_random", "from_best_available"]

DEFAULT_LLM_MODEL = "gpt-5-2"
DEFAULT_LLM_CONFIGS_PER_ROUND = 15
DEFAULT_LLM_MAX_ROUNDS = 4
DEFAULT_LLM_INITIAL_RANDOM_CONFIGS = 10
DEFAULT_LLM_COMPILE_TIMEOUT_S: int | None = 15


@dataclass(frozen=True)
class PatternSearchConfig:
    initial_population: int
    copies: int
    max_generations: int
    initial_population_strategy: InitialPopulation = "from_random"
    best_available_pad_random: bool = True
    compile_timeout_lower_bound: float = 30.0
    compile_timeout_quantile: float = 0.9


@dataclass(frozen=True)
class FlashStructuralSearchConfig:
    qualification_rounds: int
    pipeline_candidates_per_leaf_per_round: int
    conditional_candidates_per_pipeline_lane: int
    qualification_failure_retries: int
    family_probe_generations: int
    family_probe_candidates_per_path: int
    retained_candidates_per_leaf: int
    # None continues every successful live parent family. Finite caps rank
    # families after the measured probe, then apply the slowdown filter and cap.
    retained_families: int | None
    retained_family_slowdown_limit: float
    exhaust_unrestricted_path: bool
    starting_paths: int = 14
    terminal_coordinate_rounds: int = 2
    terminal_coordinate_beam_width: int = 4


@dataclass(frozen=True)
class DifferentialEvolutionConfig:
    population_size: int
    max_generations: int
    initial_population_strategy: InitialPopulation = "from_random"
    best_available_pad_random: bool = True
    compile_timeout_lower_bound: float = 30.0
    compile_timeout_quantile: float = 0.9


@dataclass(frozen=True)
class RandomSearchConfig:
    count: int


@dataclass(frozen=True)
class HeuristicSearchConfig:
    """Budget and step sizes of ``HeuristicSearch``."""

    # Timed configs the search may spend.
    max_trials: int
    # Of those, this many on seeds at the start (the user's seed configs are
    # all timed, whatever this says, and a quarter of the seeds where that
    # is more, up to half the budget); the other seeds wait for what the
    # stages leave of the budget.
    seed_trials: int
    # Passes of the walk over every knob in a search with a fixed budget.
    passes: int = 3
    # Timed configs of one branch to another structure, renewed for as long
    # as the last lot made the branch faster by ``branch_progress``.
    branch_trials: int = 12
    branch_progress: float = 0.1
    # Most timed configs of the geometry stage (the steps of a loop's size,
    # threads and lane width together), over the whole search: what it can
    # take from the stages after it. It never gets more than an eighth of
    # the budget, which is fewer for a budget below the profile's.
    geometry_trials: int = 12
    # Configs timed at a time once the stages have nothing left to try (the
    # seeds not timed yet, then random configs), and how near the incumbent
    # one has to read to start a branch.
    restart_batch: int = 8
    restart_ratio: float = 1.5
    # A search that runs until it converges (``autotune_max_generations``
    # asks for one, and caps its generations) checks its progress every
    # generation of ``convergence_window`` timed configs (of its seeds
    # first, then of its stages) and goes on while the last one made the
    # incumbent faster by ``convergence_progress``.
    convergence_window: int = 40
    convergence_progress: float = 0.02
    # A candidate replaces the incumbent when it reads faster by this
    # fraction beside it.
    tolerance: float = 0.01
    # Candidates whose first reading is within this fraction of the
    # incumbent's are read again beside it (event-timed searches only), at
    # most ``contest_width`` of one visit.
    contest_slack_events: float = 0.06
    contest_width: int = 3
    # The fastest configs read again at the end, this often.
    confirm_top: int = 3
    confirm_rounds: int = 2


@dataclass(frozen=True)
class LLMSearchConfig:
    model: str = DEFAULT_LLM_MODEL
    configs_per_round: int = DEFAULT_LLM_CONFIGS_PER_ROUND
    max_rounds: int = DEFAULT_LLM_MAX_ROUNDS
    initial_random_configs: int = DEFAULT_LLM_INITIAL_RANDOM_CONFIGS
    compile_timeout_s: int | None = DEFAULT_LLM_COMPILE_TIMEOUT_S


# Default values for each algorithm (single source of truth)
PATTERN_SEARCH_DEFAULTS = PatternSearchConfig(
    initial_population=100,
    copies=5,
    max_generations=20,
)

FLASH_STRUCTURAL_SEARCH_DEFAULTS = FlashStructuralSearchConfig(
    qualification_rounds=2,
    pipeline_candidates_per_leaf_per_round=4,
    conditional_candidates_per_pipeline_lane=1,
    qualification_failure_retries=1,
    family_probe_generations=1,
    family_probe_candidates_per_path=20,
    retained_candidates_per_leaf=2,
    retained_families=4,
    retained_family_slowdown_limit=2.0,
    exhaust_unrestricted_path=True,
    starting_paths=14,
)

DIFFERENTIAL_EVOLUTION_DEFAULTS = DifferentialEvolutionConfig(
    population_size=40,
    max_generations=40,
)

RANDOM_SEARCH_DEFAULTS = RandomSearchConfig(
    count=1000,
)

HEURISTIC_SEARCH_DEFAULTS = HeuristicSearchConfig(
    max_trials=100,
    seed_trials=8,
)

# Ten timed configs: most of them on seeds, the rest on the best single moves.
QUICK_HEURISTIC_SEARCH_DEFAULTS = HeuristicSearchConfig(
    max_trials=10,
    seed_trials=6,
    geometry_trials=0,
)

# Full guided-search defaults used by direct LLMGuidedSearch construction.
LLM_SEARCH_DEFAULTS = LLMSearchConfig()

# Quick LLM preset used by the quick effort profile and the hybrid seed stage.
QUICK_LLM_SEARCH_DEFAULTS = LLMSearchConfig(
    max_rounds=1,
)


@dataclass(frozen=True)
class FinalSelectionConfig:
    """Harness-grade shootout that picks the config a search returns.

    The search's own candidate timings are short windows taken on a GPU that
    idles through most of the search (compiles), so they sit at boost clocks
    and a single reading can be bimodal. The final selection first drives the
    GPU to its sustained clock state (``thermal_warmup_ms`` of back-to-back
    launches), screens the retained shortlist with one
    ``screen_warmup_ms``+``screen_rep_ms`` window each when it is longer than
    ``top_k + 1`` (``screen_rep_ms`` 0 never screens), then times the best
    ``top_k`` survivors plus the best pinned seed and the search's incumbent
    for ``rounds`` rounds of ``warmup_ms``+``rep_ms`` steady windows,
    alternating the order every round so clock drift hits every finalist
    alike, and ranks by the median across rounds. A finalist needs a reading
    in every round to compete; one that fails or misses a round is not timed
    again.
    On an NVIDIA CUDA device, where every regime the selection may time in
    flushes L2 before every timed call and CUDA events or the activity
    trace time the windows, the finalists share one set of the kernel
    arguments, and every window first displaces the lines that earlier ones
    pinned with an evict-last hint: a kernel's time depends on where its
    operands sit, by more than finalists differ
    (``PopulationBasedSearch._final_selection_shares_arguments``,
    ``_final_selection_measurer``). Otherwise (a warm regime, a wall-clock
    worker, a backend's own steady timer, a ROCm build, a custom baseline
    that left alone an argument the kernel writes, or, in this process, a
    kernel that takes the caller's tensor objects alone) each finalist reads
    private copies of the arguments when device memory allows, so an
    L2-resident input of one candidate cannot speed up its rivals.

    The shortlist is the search's best configs plus every pinned seed,
    whatever the search read for it; a backend whose heuristics plant many
    seeds leaves the compiler seeds read beyond a factor of the search's
    best out of it (``Backend.final_selection_seed_spread``; CuTe: 1.25x).

    Under ``HELION_AUTOTUNE_BUDGET_SECONDS`` the search phase keeps
    :meth:`estimated_seconds` back for the phase (at most a quarter of the
    budget, shared with the allowance for the search's generation in
    flight, though the smallest plan stays reserved past that generation
    whenever a quarter of the budget covers it, and without a precompile pool
    nothing is kept back where it does not) and the phase is sized to
    whatever is left when it starts
    (:meth:`fit_to_seconds`): the screen goes first, then the second
    regime's column, then the family quota, then rounds (down to two), then
    survivors (down to two), then the thermal warmup; the phase is skipped
    when even that plan does not fit.

    When the kernel's config spec names family knobs
    (``ConfigSpec.final_selection_family_keys``: knobs whose value picks a
    distinct kernel body, such as the CuTe flash pipeline family), the
    shortlist and the survivors of the screen keep the best config of up to
    ``family_finalists`` families the ranking would otherwise drop, each
    within ``family_spread`` of the best reading, so the steady windows,
    which measure the sustained (power-capped) clock, see every body that
    is in contention and not only the one the search's short windows
    preferred.
    """

    # Survivors of the screen: the harness-best config of every validated
    # B200 flash search sat within the search's top five by its own readings,
    # so eight keeps a margin at one steady window per round each.
    top_k: int = 8
    # Even, so the alternating order cancels linear clock drift: with four
    # rounds (forward, reverse, forward, reverse) the two middle samples of
    # every finalist sit at the same summed window position, so the median is
    # drift-free; three rounds leave a position-dependent bias of up to the
    # drift over half a round (a 0.1%/window drift mis-ranked a 0.6%-slower
    # finalist in simulation). Each extra pair of rounds costs about
    # ``2 * finalists * (warmup + rep + overhead)`` seconds.
    rounds: int = 4
    # The steady window. Every window follows an idle gap (the worker round
    # trip), and the B200 power limiter takes about 400 ms of back-to-back
    # launches to settle again: per-launch traces of a dense flash kernel on
    # an already warm GPU read 1.37 ms (boost) for the first 100 ms, 1.48 ms
    # for the next 300 ms and 1.52 ms from then on. A 100 ms warmup left the
    # 500 ms window straddling the 1.48 / 1.52 regimes, so the median flipped
    # between them by 2-3% (readings of one finalist spanned 1.54-1.58 ms
    # across rounds) while the finalists differed by 0.3%; 500 ms of warmup
    # starts the window in the settled regime (twelve windows read within
    # 0.35% of each other).
    warmup_ms: int = 500
    rep_ms: int = 500
    # Back-to-back launches drive the B200 power limiter from boost (~1965
    # MHz) to the sustained ~1230 MHz within a few seconds; five seconds is
    # the deployment harness's own warmup.
    thermal_warmup_ms: int = 5000
    # The screen ranks the shortlist for the rounds, so it takes the same
    # steady window. The search's verification window (50 + 200 ms) sat in
    # the boost and settling regimes: it read finalists up to 16% below
    # their round medians and ranked them with no correlation to the rounds
    # (Spearman -0.6 to +0.3 at the large shapes of a 33-search campaign,
    # where the search's own first readings still correlated 0.6-0.95).
    screen_warmup_ms: int = 500
    screen_rep_ms: int = 500
    # Finalists whose median sits within this fraction of the best median
    # are a tie the ranking regime cannot resolve (settled 500+500 ms windows
    # of one config read within 0.35% of each other). When that regime is a
    # warm one (``replay``: one flush, then a burst of back-to-back calls;
    # ``off``: never flushed) the tied group is timed again for
    # ``tiebreak_rounds`` rounds of the same windows in the per-call flushed
    # regime and the cold medians break the tie, the ranking regime's pick
    # staying put unless a rival is faster cold by more than the tolerance
    # (a recurrent-step search had ten finalists tied at 3.055 us in replay
    # that spanned 3.90-5.41 us cold on one numerics-neutral knob, the L2
    # eviction hint of the state load; the pick among them was arbitrary).
    # An explicit HELION_AUTOTUNE_TARGET_REGIME times every finalist in the
    # named regime for ``tiebreak_rounds`` rounds instead and selects by that
    # column outright (see ``final_selection_second_regime``), except that in
    # rotating-bank searches (`autotune_benchmark_input_banks > 1`) run with
    # `l2_flush_mode == "off"` and no second L2 regime (`TARGET_REGIME=0`),
    # ``tie_tolerance`` and ``tiebreak_rounds`` also govern an alternating
    # rested burst tie-break over finalists tied at sustained clocks whose
    # settled search readings diverge by more than ``tie_tolerance``. Two
    # rounds keep the alternating order (the differences the column resolves
    # are tens of percent for L2 cold starts and several percent for boost vs
    # power-capped clocks); 0 disables the second column (including rested
    # burst tie-breaking). The estimate counts the column for every finalist,
    # its upper bound; the search sizes the phase without it where neither a
    # second L2 regime nor rested burst tie-breaking applies
    # (``PopulationBasedSearch._final_selection_sizing_policy``).
    tie_tolerance: float = 0.01
    tiebreak_rounds: int = 2
    # Family quota. The search ranks its candidates in short windows at
    # boost clocks; the steady windows run at the sustained clock the power
    # limiter sets, which depends on the body's energy per call. A
    # power-efficient body (half the K/V traffic of its rival) that the
    # search regime ranked 1-6% behind won the sustained windows by 3% on a
    # power-capped B200, yet never reached them: the shortlist is cut by the
    # search's readings and the survivors by one screen window. With the
    # spec's family knobs set (``ConfigSpec.final_selection_family_keys``),
    # the best shortlisted config of up to ``family_finalists`` families not
    # represented among the ranked survivors joins them (at the shortlist
    # cut and at the screen cut), provided it read within ``family_spread``
    # of the best; ``family_finalists`` 0 disables the quota. The estimate
    # counts the extra finalists (its upper bound); the search sizes the
    # phase without them where the spec names no family knob.
    family_finalists: int = 2
    family_spread: float = 1.25

    # Worker round trip, wrapper load and the timer's estimate pass (measured
    # ~0.15 s per window for CuTe flash kernels on B200).
    WINDOW_OVERHEAD_S = 0.2
    # Minimum plan: two finalists and two rounds keep the alternating order.
    MIN_FINALISTS = 2
    MIN_ROUNDS = 2

    def screens(self, shortlist: int) -> bool:
        """Whether a shortlist of ``shortlist`` configs is screened first.

        A screen costs one window per shortlisted config and saves one round
        of windows per dropped finalist, so it only pays off when the
        shortlist is longer than the ``top_k + 1`` finalists the rounds keep
        at the least.
        """
        return self.screen_rep_ms > 0 and shortlist > self.top_k + 1

    def finalists(self, shortlist: int, defending: int = 0, *, twins: int = 0) -> int:
        """Most finalists the rounds can time: the ``top_k`` best ranked plus
        the best pinned seed plus the search's incumbent plus ``twins``
        releasing twins (a followed kernel's, 0 or 1,
        ``PopulationBasedSearch._releasing_twins``) plus the
        ``family_finalists`` family representatives plus ``defending``
        finalists that run the rounds whatever their rank.

        The seed, the incumbent and a twin survive even when they rank
        outside the ``top_k`` (the incumbent does when a later phase re-timed
        it above the shortlist's search numbers), as do the family
        representatives and the ``defending`` finalists, so a shortlist of
        ``top_k + 2 + twins + family_finalists + defending`` can reach the
        rounds whole; the estimate counts that upper bound. ``defending``
        counts a promoted default the backend has defend its title
        (``Backend.default_defends_final_selection``).
        """
        return min(
            shortlist, self.top_k + 2 + twins + self.family_finalists + defending
        )

    def estimated_seconds(
        self,
        shortlist: int,
        defending: int = 0,
        *,
        twins: int = 0,
        tiebreak_window_s: float | None = None,
    ) -> float:
        """Wall-clock estimate for a shortlist of ``shortlist`` configs, of
        which ``defending`` run the rounds whatever their rank and ``twins``
        are protected releasing twins (:meth:`finalists`).

        ``tiebreak_window_s`` overrides the per-window duration (including
        overhead and any idle rest) of the ``tiebreak_rounds`` column when that
        column uses shorter rested burst windows instead of full steady windows.
        The reserve the search phase keeps for the phase under a budget.
        """
        window_s = (self.warmup_ms + self.rep_ms) / 1000.0 + self.WINDOW_OVERHEAD_S
        screen_s = 0.0
        if self.screens(shortlist):
            screen_window_s = (self.screen_warmup_ms + self.screen_rep_ms) / 1000.0
            screen_s = shortlist * (screen_window_s + self.WINDOW_OVERHEAD_S)
        finalists = self.finalists(shortlist, defending, twins=twins)
        rounds_s = finalists * self.rounds * window_s
        # the second column, when the regimes or burst tie-break call for one,
        # for every finalist
        tb_window_s = window_s if tiebreak_window_s is None else tiebreak_window_s
        tiebreak_s = finalists * self.tiebreak_rounds * tb_window_s
        # 1.25x covers the timer sizing its repetitions from an estimate pass
        # (a window runs up to a quarter longer than requested); the 5 s
        # covers one worker spawn with wrapper and argument loads.
        return (
            1.25 * (self.thermal_warmup_ms / 1000.0 + screen_s + rounds_s + tiebreak_s)
            + 5.0
        )

    def fit_to_seconds(
        self,
        seconds: float,
        shortlist: int,
        defending: int = 0,
        *,
        twins: int = 0,
        tiebreak_window_s: float | None = None,
    ) -> FinalSelectionConfig | None:
        """The most complete plan whose estimate fits in ``seconds``.

        Sheds cost in the order: the screen, the second column,
        the family quota, rounds (two at a time, keeping the count even,
        down to two), survivors (down to two), then the thermal warmup.
        Returns None when even the minimum plan does not fit.
        """
        for policy in self.budget_ladder():
            if (
                policy.estimated_seconds(
                    shortlist,
                    defending,
                    twins=twins,
                    tiebreak_window_s=tiebreak_window_s,
                )
                <= seconds
            ):
                return policy
        return None

    def budget_ladder(self) -> list[FinalSelectionConfig]:
        """Plans from this policy down to the minimum, cheapest last."""
        ladder: list[FinalSelectionConfig] = [self]
        policy = replace(self, screen_rep_ms=0)
        ladder.append(policy)
        if policy.tiebreak_rounds > 0:
            policy = replace(policy, tiebreak_rounds=0)
            ladder.append(policy)
        if policy.family_finalists > 0:
            policy = replace(policy, family_finalists=0)
            ladder.append(policy)
        while policy.rounds - 2 >= self.MIN_ROUNDS:
            policy = replace(policy, rounds=policy.rounds - 2)
            ladder.append(policy)
        while policy.top_k > self.MIN_FINALISTS:
            policy = replace(policy, top_k=policy.top_k - 1)
            ladder.append(policy)
        if policy.thermal_warmup_ms > 0:
            ladder.append(replace(policy, thermal_warmup_ms=0))
        return ladder


FINAL_SELECTION_DEFAULTS = FinalSelectionConfig()


@dataclass(frozen=True)
class AutotuneEffortProfile:
    pattern_search: PatternSearchConfig | None
    lfbo_pattern_search: PatternSearchConfig | None
    differential_evolution: DifferentialEvolutionConfig | None
    random_search: RandomSearchConfig | None
    llm_search: LLMSearchConfig | None = None
    finishing_rounds: int = 0
    rebenchmark_threshold: float = 1.5
    flash_structural_search: FlashStructuralSearchConfig | None = None
    # None keeps the single-pass final verification; lower efforts stay cheap.
    final_selection: FinalSelectionConfig | None = None
    # (last: the fields before it are also given by position)
    heuristic_search: HeuristicSearchConfig | None = None


_PROFILES: dict[AutotuneEffort, AutotuneEffortProfile] = {
    "none": AutotuneEffortProfile(
        pattern_search=None,
        lfbo_pattern_search=None,
        differential_evolution=None,
        random_search=None,
    ),
    "quick": AutotuneEffortProfile(
        # CuTe flash surfaces raise this population to one parent row per
        # structural leaf (``ConfigGenerationExtension.population_floor``), so a
        # surface wider than this budget still measures every pipeline
        # family without charging other kernels for it.
        pattern_search=PatternSearchConfig(
            initial_population=30,
            copies=2,
            max_generations=5,
            initial_population_strategy="from_best_available",
            best_available_pad_random=False,
        ),
        lfbo_pattern_search=PatternSearchConfig(
            initial_population=30,
            copies=2,
            max_generations=5,
            initial_population_strategy="from_best_available",
            best_available_pad_random=False,
        ),
        differential_evolution=DifferentialEvolutionConfig(
            population_size=20,
            max_generations=8,
            initial_population_strategy="from_best_available",
            best_available_pad_random=False,
        ),
        random_search=RandomSearchConfig(
            count=100,
        ),
        llm_search=QUICK_LLM_SEARCH_DEFAULTS,
        heuristic_search=QUICK_HEURISTIC_SEARCH_DEFAULTS,
        finishing_rounds=0,
        rebenchmark_threshold=0.9,  # <1.0 effectively disables rebenchmarking
    ),
    "full": AutotuneEffortProfile(
        pattern_search=PATTERN_SEARCH_DEFAULTS,
        lfbo_pattern_search=PATTERN_SEARCH_DEFAULTS,
        differential_evolution=DIFFERENTIAL_EVOLUTION_DEFAULTS,
        random_search=RANDOM_SEARCH_DEFAULTS,
        llm_search=LLM_SEARCH_DEFAULTS,
        heuristic_search=HEURISTIC_SEARCH_DEFAULTS,
        flash_structural_search=FLASH_STRUCTURAL_SEARCH_DEFAULTS,
        final_selection=FINAL_SELECTION_DEFAULTS,
    ),
}


def get_effort_profile(effort: AutotuneEffort) -> AutotuneEffortProfile:
    return _PROFILES[effort]
