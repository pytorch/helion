"""A staged search that times a fixed number of configs, or runs until it
converges.

The surrogate-driven searches start from a large random population and learn
where the fast configs are. This search starts from what the compiler already
knows (its seed configs) and spends its trials in the order that paid off on
kernels measured before:

1. **Seeds.** The user's seed configs, then the config the kernel runs with
   untuned where the backend promoted a seed to it, then the seeds the
   compiler ranks first (``ConfigSpec.autotuner_lead_seeds``), in its order,
   then the other compiler seeds, most different first from those and from
   each other, so that the first few span the structures the compiler
   proposes.
2. **Moves.** Single changes of the best seed that a backend's
   :class:`HeuristicPolicy` lists, most promising first (set a switch, or
   several switches together; move an ordered knob one value and on while
   that helps; fill a per-site list). A move can be limited to kernels whose
   incumbent reads below a duration, and can be one that stays unless it
   costs time. They come in three lists, tried in this order: the moves a
   policy lists for a search whose readings hold the launch gap behind the
   kernel before the candidate (``HeuristicPolicy.sequence_moves``), in such
   a search alone (``_reads_launch_gaps``); its lead moves
   (``HeuristicPolicy.lead_moves``), the few that gained most; and its other
   moves (``HeuristicPolicy.moves``).
3. **Geometry.** Steps of the loops the policy says a config lays out on
   threads (:class:`LoopAxis`), which no change of one knob makes: a loop's
   size and its thread count together, a lane loop together with the width it
   is read at and, in a search that starts from no seed, a thread count away
   from automatic (``_run_geometry``).
4. **Walk.** Coordinate descent over the other knobs, the ones the policy names
   first; knobs it says to leave as the seed has them are not walked. Then
   the geometry steps again, from the config the walk tuned.
5. **Branches.** A structure switch changed alone is usually a loss, because
   the loop geometry that suits the other structure is another. Each one is
   changed in turn and the geometry around the result searched before the
   branch's best config is compared with the incumbent.
6. **Leftover.** What is left of the budget goes to the seeds that were not
   timed, then to random configs, with a branch from any that reads near the
   incumbent. The random configs end once half or more of the configs that
   a batch of them counted timed out (not in the search of a kernel of a
   process group): each of those cost a deadline, far more than a timed
   config, and the next batch would be drawn the same way.

A search can start from no seed: the kernel has none, neither the compiler's
nor the user's, or none of them compiled and ran (a backend can decline
every seed of a kernel when it generates the code). It starts from the
default config, or from what the recovery of its first batch found (the
config the kernel runs with untuned, or a random one), and nothing chose
that config's loop geometry or structure. A seed that ran did, the user's
as much as the compiler's: a search that starts from one goes through the
stages above and no others. What an earlier search of the kernel returned is
no seed here: that search may have been a short one. (Where it is faster than
the configs above, the search starts from it.) Before those stages, a
search that starts from no seed takes these steps, in this order
(``_autotune``):

- The lead moves, and the sequence moves where they are due. The steps
  after them can take a small budget whole, and with ten configs such a
  search would reach no move at all.
- The loop layouts (``_run_layouts``). For each loop that a config sizes:
  that loop whole in a block and read in lanes (at the widest width, on the
  threads that leave each thread that many elements), with every other loop
  at its smallest size; and, for three such loops or more, every sized
  loop but the first one the policy lists whole. That layout takes the
  policy's first sized loop for the outermost one: it is every loop inside
  the outermost whole where the policy lists a kernel's loops from the
  outside in. The CuTe backend lists them by block id, which is the
  nesting order of nested ``hl.tile`` loops and the registration order
  where a kernel registers its block sizes itself
  (``hl.register_block_size``): for such a kernel the layout can hold the
  outermost loop whole, which costs one trial and gives no wrong result. A
  thread count or a width that the user pinned stays, and the layout is
  made around it. A layout that the backend declines, or that does not
  run, is asked for again in a plain form: as many elements as the loop
  has threads for, one per thread. The layouts contest the incumbent
  together. The walk reaches none of them inside a small budget: it
  changes one knob by one value at a time, and the layout a full search
  finds for nested loops (the innermost whole, on many threads that read
  several elements at a time) is many steps of several knobs from the
  untuned one.
- A walk of the geometry knobs, the geometry steps, a walk of the loop
  structure and the branches.

The moves stage then tries every list again from the incumbent these steps
left; a move whose config was timed before costs nothing.

Where no config of the first batch compiles and runs, the search recovers
before it gives up (``_recover``): it times the config the kernel runs with
untuned, then random configs a batch at a time, until one runs or the
budget ends, and no more than 100 of them where the budget is larger
(``_RECOVERY_TRIALS``): the cap of a search that runs until it converges is
not what a kernel on which nothing compiles should cost. Seeds that still
wait for a slot of their allowance (the first batch left one where its
configs cost nothing) take it after the first random batch, ahead of the
others. Until a config has run, every batch is timed as the first one is,
and the first reading settles the timer of the candidates
(``_first_batch``). The compile error of the first batch that had one is
raised when no config runs, or ``NoConfigFound`` where the benchmark prelude
took a reading (that config may run alone: ``prelude_failure_cascade``). In
the search of a kernel of a process group the recovery ends after its first
random batch, and where a batch had a compile error by then and nothing ran,
the search ends with it there, ahead of the seeds that wait.

A step that changes a loop's size or thread count can leave the width of its
lane loop one that no longer divides it, which a backend ignores: the step
would be judged with a scalar loop. Every step takes the widest width that
still divides instead (``_fitted``). The lane loop is read off the config,
and a backend can run a loop on fewer threads than its config asks for: the
fit leaves the widths the policy says the backend reads there
(``LoopAxis.thread_limit``, ``LoopAxis.folded``).

Every step is decided by reading candidate and incumbent again, together: a
config's candidate reading and its re-timings are not on one scale (the
re-timing's longer, interleaved windows read a kernel of a few hundred
microseconds some 10-20% slower), and two candidate windows of one config can
differ by more than the steps a search takes.

The budget counts the configs that were compiled and timed (or failed in the
attempt). A config whose generated code was already timed is that code's
candidate again: it costs nothing and is not counted. So is a config the
user's filter dropped, and one the backend declined when it generated the
code (``BenchmarkProvider.batch_declined_configs``): the compiler never saw
it. No more of those are free than the budget has trials, each attempt being
one, so that a kernel whose every config is declined still ends: the ones
after them are counted as failed trials. So is every declined config where
the provider does not name them (a multi-shape search, a kernel of a process
group).

One kind of config is compiled and timed and not counted: a config of the
batch that settles the timer of the candidates which the settled timer
cannot read (``_first_batch``). It has no reading in this search, which does
not keep it; where a step comes back to its config, that is timed, and
counted, like any candidate. These are configs of one batch of a search.

``max_trials`` is the budget. With ``max_generations`` the search runs until
it converges instead: a generation is a window of ``convergence_window`` timed
configs, of the seeds first and of the stages after them, and the search goes
on for as long as a generation makes the incumbent faster by
``convergence_progress`` (the incumbent before and after it, read together),
at most ``max_generations`` of them and at least one (``max_generations=0``
is one generation of ``convergence_window`` timed configs). The first
generation of seeds has nothing to be compared with, so two are always timed
where the cap allows: every seed of a kernel that has no more than that.

``autotune_budget_seconds`` bounds every mode. The stages ask it before each
batch of candidates (``_out_of_budget``) and take none once it is spent; a
step whose batch was timed is still decided, by a reading of its candidates
beside the incumbent. The confirmation asks it before each of its rounds
and, once it is spent, returns the incumbent without reading it again
(``_confirm``). The time budget does not hold back the first seeds: they
are handed to the provider whatever the budget says, until it attempted
one of them (``_run_seeds``), and past the budget the provider attempts a
few configs of a batch for as long as the search has no reading. So a
search whose time budget is spent before its first batch returns the first
of its seeds that runs, as one whose time runs out in that batch does;
where none of those runs it times the untuned config and one batch of
random configs (``_recover``), each batch with the provider's attempts of
its own. A multi-shape search has those attempts once for all its batches,
and its provider times every one of them: it returns the fastest of the
first seeds that ran. Each of these searches also times the newest earlier
winner of the kernel, whatever the budget says, and returns that where it
is faster (``_settle_timer``).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import operator
import statistics
from typing import TYPE_CHECKING
from typing import NamedTuple

from .. import exc
from .._dist_utils import all_gather_object
from ..runtime.config import _config_value_key
from ..runtime.config_cache import ConfigCache
from ..runtime.config_cache import ConfigSet
from ..runtime.config_cache import _stored_config
from .base_search import PopulationBasedSearch
from .base_search import PopulationMember
from .config_fragment import BaseIntegerFragment
from .config_fragment import ListOf
from .config_fragment import NumThreadsFragment
from .config_fragment import PermutationFragment
from .config_fragment import _same_search_value
from .effort_profile import HEURISTIC_SEARCH_DEFAULTS
from .effort_profile import PATTERN_SEARCH_DEFAULTS
from .heuristic_policy import UNSET
from .heuristic_policy import HeuristicMove
from .heuristic_policy import HeuristicPolicy

if TYPE_CHECKING:
    from collections.abc import Hashable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.settings import Settings
    from .base_search import _AutotunableKernel
    from .config_fragment import ConfigSpecFragment
    from .config_generation import FlatConfig
    from .effort_profile import AutotuneEffortProfile

# Most values of one coordinate a visit can propose.
_MAX_VALUES_PER_COORDINATE = 96
# What a visit of an unordered knob times: every other value of a switch or
# a small enum, the uniform fills of a per-site list and as many single-site
# changes again, spread over its sites.
_UNORDERED_VALUES_PER_VISIT = 8
_LIST_VALUES_PER_VISIT = 16
# The random configs of the last stage end once one in this many, or more,
# of the configs that a batch of them counted timed out (``_run_leftover``).
_TIMEOUT_PART = 2
# The results that cost a compile or a timing: what the budget counts, but
# for the errors of configs the backend declined (``HeuristicSearch._counted``).
_COUNTED_STATUSES = frozenset(
    {"ok", "error", "timeout", "peer_compilation_fail", "accuracy_error"}
)
# The steps of the geometry stage, as the factors of two a loop's size and
# its thread count move by, the ones that won most often first: the tile
# (both) up and down, the lane loop up by the size and by the threads, and
# down by either. The last two change one knob, which is the walk's step
# wherever the walk makes it: the stage takes them for a size held at its
# loop's extent (half of that is further down the knob) and for a knob the
# policy leaves.
_AXIS_STEPS = ((1, 1), (-1, -1), (1, 0), (0, -1), (-1, 0), (0, 1))
# The geometry stage times at most one config in this many of the budget
# (and at most ``geometry_trials``).
_GEOMETRY_BUDGET_PART = 8
# The trials of the recovery of a first batch of which nothing ran, where the
# budget has room for more (``HeuristicSearch._recover``). A kernel whose
# compiler accepts one config in 36 finds one among that many 94 times in
# 100. One on which nothing compiles gets its error after them: not after
# the cap of a search that runs until it converges (800 configs at 20
# generations), where a window of failures is no progress, nor after a
# large ``max_trials``.
_RECOVERY_TRIALS = 100


@dataclasses.dataclass
class _Recovery:
    """What the recovery of a first batch has left
    (``HeuristicSearch._recover``): the configs of its own it may count, the
    configs the backend declines that are free in it and the random batches
    it may draw; whether it drew one, and whether it stopped for the seeds
    that still wait, to go on after them."""

    trials: int
    free: int
    batches: int
    drawn: bool = False
    waits: bool = False


class _Axis(NamedTuple):
    """A :class:`LoopAxis` of the policy as flat coordinates."""

    threads: int
    size: int | None
    width: int | None
    extent: int
    merged: int | None
    merged_width: int | None
    thread_limit: int
    thread_factors: tuple[int, ...]
    folded: tuple[int, int, tuple[int, ...]] | None
    # The most threads the knob searches: what automatic threads stop at.
    most_threads: int


def _is_ordered(spec: ConfigSpecFragment) -> bool:
    return isinstance(spec, (BaseIntegerFragment, NumThreadsFragment))


def _copy_flat(flat: FlatConfig) -> FlatConfig:
    return [list(item) if isinstance(item, list) else item for item in flat]


def _position(values: Sequence[object], value: object) -> int | None:
    """Where ``value`` is in ``values``, by compiled identity (1 is not True,
    0.0 is not -0.0: they can generate different code)."""
    for position, other in enumerate(values):
        if _same_search_value(other, value):
            return position
    return None


def _scaled(value: int, step: int) -> int:
    """``value`` times ``2**step``."""
    return value << step if step >= 0 else value >> -step


def _spread(values: list[object], count: int) -> list[object]:
    """``count`` of ``values``, evenly spaced over them."""
    if len(values) <= count:
        return values
    if count <= 0:
        return []
    stride = len(values) / count
    return [values[int(i * stride)] for i in range(count)]


def coordinate_values(
    spec: ConfigSpecFragment,
    current: object,
    limit: int = _MAX_VALUES_PER_COORDINATE,
) -> list[object]:
    """At most ``limit`` other values of one flat coordinate. For a per-site
    list: each uniform fill, then single-site changes spread over the sites."""
    values: list[object]
    if isinstance(spec, ListOf):
        assert isinstance(current, list)
        inner = spec.inner.search_values(limit=64)
        if inner is None:
            return []
        fills: list[object] = [[value] * spec.length for value in inner]
        values = [fill for fill in fills if not _same_search_value(fill, current)]
        values = values[:limit]
        if spec.length > 1:
            flips: list[object] = [
                [*current[:site], value, *current[site + 1 :]]
                for site in range(spec.length)
                for value in inner
                if not _same_search_value(value, current[site])
            ]
            values.extend(_spread(flips, limit - len(values)))
    elif isinstance(spec, PermutationFragment):
        if spec.length <= 4:
            values = [list(p) for p in itertools.permutations(range(spec.length))]
        else:
            values = list(spec.pattern_neighbors(current))
    else:
        found = spec.search_values(limit=_MAX_VALUES_PER_COORDINATE)
        values = (
            list(found) if found is not None else list(spec.pattern_neighbors(current))
        )
    unique: list[object] = []
    for value in values:
        if not _same_search_value(value, current) and _position(unique, value) is None:
            unique.append(value)
    if isinstance(spec, ListOf):
        return unique
    return _spread(unique, limit)


def most_different_first(
    flats: Sequence[FlatConfig], lead: int = 1
) -> Iterator[FlatConfig]:
    """``flats`` with its first ``lead`` configs in place (the first one
    stays first whatever ``lead`` is) and the others in the order in which
    each one differs most, in its number of coordinates, from the nearest
    one before it. Each config is found when it is asked for, in one pass
    over those not taken yet (the first after the lead in one pass per
    leading config): a search that times ten of a kernel's thousands of
    seeds does not order the others."""
    if not flats:
        return
    # Each coordinate's values as small integers, by compiled identity: the
    # distance of two configs is a count of unequal integers.
    codes: list[dict[Hashable, int]] = [{} for _ in flats[0]]
    keys = [
        tuple(
            code.setdefault(_config_value_key(value), len(code))
            for code, value in zip(codes, flat, strict=True)
        )
        for flat in flats
    ]
    lead = max(1, min(lead, len(flats)))
    yield from flats[:lead]
    rest = list(range(lead, len(flats)))
    # Each remaining config's distance to the nearest one taken, once those
    # taken since the last pick are counted in.
    nearest = [len(keys[0])] * len(rest)
    taken = keys[:lead]
    while rest:
        for picked in taken:
            nearest = [
                min(known, sum(map(operator.ne, keys[index], picked)))
                for known, index in zip(nearest, rest, strict=True)
            ]
        chosen = nearest.index(max(nearest))
        index = rest.pop(chosen)
        nearest.pop(chosen)
        taken = [keys[index]]
        yield flats[index]


class HeuristicSearch(PopulationBasedSearch):
    """Seeds, policy moves, geometry steps, a walk, branches and what is left
    on the other seeds and random configs, within a budget of timed configs or
    until the stages stop paying (module docstring)."""

    # The search takes ``finishing_rounds`` and runs none: a kernel that asks
    # for some does not get it as its backend's default search
    # (``default_autotuner_fn``).
    runs_finishing_rounds = False
    starts_from_earlier_winners = True

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        *,
        max_trials: int = HEURISTIC_SEARCH_DEFAULTS.max_trials,
        max_generations: int | None = None,
        seed_trials: int = HEURISTIC_SEARCH_DEFAULTS.seed_trials,
        passes: int = HEURISTIC_SEARCH_DEFAULTS.passes,
        branch_trials: int = HEURISTIC_SEARCH_DEFAULTS.branch_trials,
        branch_progress: float = HEURISTIC_SEARCH_DEFAULTS.branch_progress,
        geometry_trials: int = HEURISTIC_SEARCH_DEFAULTS.geometry_trials,
        restart_batch: int = HEURISTIC_SEARCH_DEFAULTS.restart_batch,
        restart_ratio: float = HEURISTIC_SEARCH_DEFAULTS.restart_ratio,
        convergence_window: int = HEURISTIC_SEARCH_DEFAULTS.convergence_window,
        convergence_progress: float = HEURISTIC_SEARCH_DEFAULTS.convergence_progress,
        tolerance: float = HEURISTIC_SEARCH_DEFAULTS.tolerance,
        contest_slack_events: float = HEURISTIC_SEARCH_DEFAULTS.contest_slack_events,
        contest_width: int = HEURISTIC_SEARCH_DEFAULTS.contest_width,
        confirm_top: int = HEURISTIC_SEARCH_DEFAULTS.confirm_top,
        confirm_rounds: int = HEURISTIC_SEARCH_DEFAULTS.confirm_rounds,
        finishing_rounds: int = 0,
    ) -> None:
        """
        Args:
            kernel: The kernel to be autotuned.
            args: The arguments to be passed to the kernel.
            max_trials: Timed configs the search may spend.
            max_generations: Run until the search converges instead, at
                most this many generations (windows of
                ``convergence_window`` timed configs), at least one. What
                the setting ``autotune_max_generations`` gives.
            seed_trials: Of those, this many on seeds at the start (the
                user's seed configs are all timed, whatever this says, and a
                quarter of the seeds where that is more, up to half the
                budget). A search that runs until it converges times its
                seeds in windows instead (``convergence_window``).
            passes: Passes of the walk over every knob (a pass that changes
                nothing ends it earlier).
            branch_trials: Timed configs of one branch, and as many again for
                as long as the last lot made the branch's best config faster
                by ``branch_progress``.
            branch_progress: See ``branch_trials``.
            geometry_trials: Most timed configs of the geometry stage, over
                the whole search, where an eighth of the budget is not
                fewer: what it can take from the stages after it.
            restart_batch: Configs timed at a time once the stages have
                nothing left to try: the seeds not timed yet, then random
                configs, until the budget ends or, outside a process
                group, half or more of the configs that a batch of them
                counted time out (``_run_leftover``). 0 disables the
                random configs. Also the random
                configs drawn at a time where nothing of the first batch
                ran (one where this is 0; ``_recover``).
            restart_ratio: Such a config starts a branch when it reads
                within this factor of the incumbent.
            convergence_window: A search that runs until it converges
                checks its progress every this many timed configs: of its
                seeds first, then of its stages.
            convergence_progress: It goes on (with more seeds, then with
                its stages) while the last window made the incumbent faster
                by this fraction (the two incumbents read together); a
                window of seeds that did not ends the seeds, one of the
                stages the search.
            tolerance: A candidate replaces the incumbent when it reads
                faster by this fraction beside it.
            contest_slack_events: A candidate is read again beside the
                incumbent when its candidate reading is within this fraction
                of the incumbent's, in a search that times its candidates
                with CUDA events (one read from the CUDA activity trace
                repeats its readings to about 1% and uses no slack).
            contest_width: Most candidates of one visit read again.
            confirm_top: The fastest configs read again at the end; the
                fastest of them is returned.
            confirm_rounds: How often they are read.
            finishing_rounds: Unused: the search's own steps already try each
                knob's other values. Where the search is a backend's
                default, a kernel that asks for finishing rounds keeps
                LFBOTreeSearch, which runs them (``runs_finishing_rounds``).
        """
        super().__init__(kernel, args, finishing_rounds=finishing_rounds)
        self.max_trials = max_trials
        self.max_generations = max_generations
        self.seed_trials = seed_trials
        self.passes = passes
        self.branch_trials = branch_trials
        self.branch_progress = branch_progress
        self.geometry_trials = geometry_trials
        self.restart_batch = restart_batch
        self.restart_ratio = restart_ratio
        self.convergence_window = convergence_window
        self.convergence_progress = convergence_progress
        self.tolerance = tolerance
        self.contest_slack_events = contest_slack_events
        self.contest_width = contest_width
        self.confirm_top = confirm_top
        self.confirm_rounds = confirm_rounds
        policy = self.config_spec.search_surface.heuristic_search_policy(
            self.config_spec
        )
        self.policy: HeuristicPolicy = (
            policy if policy is not None else HeuristicPolicy()
        )
        self._budget = 0
        self._timed = 0
        # The member of each config asked for so far: the one that holds its
        # kernel, so a config that repeats code already timed names the
        # member that code was timed under.
        self._known: ConfigCache[PopulationMember] = ConfigCache()
        # What each config the search asked for itself was timed as: the
        # config its batch left its member with, which the user's filter can
        # make another.
        self._timed_as: ConfigCache[FlatConfig] = ConfigCache()
        # The members, by their id, whose config the backend declined when
        # it generated the code and that are not counted (``_counted``), how
        # many of them at most, and how many configs it declined in all.
        self._uncounted: dict[int, PopulationMember] = {}
        self._declined_limit = 0
        self._declined_seen = 0
        self._incumbent: PopulationMember | None = None
        # (incumbent, candidate) pairs in which the candidate does not take
        # the place again: read together, it was not faster by the tolerance
        # (``_lost``), or it was slower by it, which is what holds a kept
        # move back (``_slower``, ``_contest``); and, in both, the config an
        # incumbent replaced. The member that took each replaced incumbent's
        # place.
        self._lost: set[tuple[int, int]] = set()
        self._slower: set[tuple[int, int]] = set()
        self._replaced_by: dict[int, PopulationMember] = {}
        # The config the steps go on from, for an incumbent that a kept move
        # left with another config of its kernel (``_apply_move``).
        self._goes_on_from: dict[int, FlatConfig] = {}
        # Whether a batch was timed, and whether a config of one ran: until
        # then every batch is timed as an initial population, and the first
        # reading settles the timer of the candidates (``_first_batch``).
        # What the recovery of the first batch has left once it has begun
        # (``_recover``), and the first compile error that a batch kept
        # while nothing had run.
        self._begun = False
        self._timer_settled = False
        # The configs that were there at that choice, for a search that has
        # earlier winners: its first incumbent is one of these (``_run_seeds``).
        self._read_together: list[PopulationMember] = []
        self._recovery: _Recovery | None = None
        self._first_error: Exception | None = None
        self._compiler_seeds: list[FlatConfig] = []
        # Whether a seed, the compiler's or the user's, compiled and ran
        # when the search timed its seeds (``_run_seeds``). Where none did,
        # nothing chose the loop geometry the search starts from: it lays
        # the loops out first (``_autotune``), and its geometry steps
        # replace automatic threads (``_axis_step``). The seeds that wait
        # for the leftover do not change it: the search did not start from
        # them.
        self._seed_ran = False
        # Of the batch that ``_time`` timed last: the configs it counted
        # and those of them that timed out, as the batch left them, and the
        # configs that the provider attempted (it generated their code, at
        # the least: every config of the batch but those the user's filter
        # dropped and those the time budget left out). And
        # whether half or more of the configs that a batch of random
        # configs counted timed out, which ends them for the search
        # (``_run_leftover``).
        self._batch_counted = 0
        self._batch_timeouts = 0
        self._batch_attempted = 0
        self._restarts_ended = False
        # The policy's loop axes, what the geometry stage may still time,
        # how many of its steps the search took and how many loop layouts
        # it timed (``_run_layouts``).
        self._axes: list[_Axis] = []
        self._geometry_left = 0
        self._geometry_taken = 0
        self._layouts_timed = 0
        # The seeds not timed yet, in the order the search takes them.
        self._untimed_seeds: Iterator[FlatConfig] = iter(())
        # Why the search ended, for the log and the tests.
        self.stopped_because = ""

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        # (``autotune_max_generations`` arrives as ``max_generations``, as
        # for the searches whose generations it caps)
        # A profile can lack the section: the field is the profile's last,
        # with a default, and a profile made without it shrinks the other
        # searches. It gives none of the section's fields then: where the
        # search is a backend's default the backend's answer stands in for
        # them (``default_autotuner_fn``), and the constructor's defaults
        # for what neither gives.
        section = profile.heuristic_search
        return {
            **({} if section is None else dataclasses.asdict(section)),
            **super().get_kwargs_from_profile(profile, settings),
        }

    def _algorithm_cache_policy(self) -> dict[str, object]:
        return {
            # 2: configs the backend declined are not counted.
            # 3: the policy's lead moves go ahead of its other moves, and of
            # the loop geometry in a search that starts from no seed; that
            # is a search of which no seed ran (it was the search of a
            # kernel without compiler seeds), and it times loop layouts
            # ahead of its geometry walk; a first batch of which nothing
            # ran recovers with random batches for as long as the budget
            # has room (``_RECOVERY_TRIALS`` at most), where it drew one;
            # and the random configs of the last stage end once half or
            # more of the configs that a batch of them counted timed out.
            # 4: under a time budget, the first seeds are timed where the
            # budget is spent before them (the search took no seed there,
            # and returned the untuned config or a random one), and the
            # confirmation reads no round once the budget is spent.
            "heuristic_version": 4,
            "max_trials": self.max_trials,
            "max_generations": self.max_generations,
            "seed_trials": self.seed_trials,
            "passes": self.passes,
            "branch_trials": self.branch_trials,
            "branch_progress": self.branch_progress,
            "geometry_trials": self.geometry_trials,
            "restart_batch": self.restart_batch,
            "restart_ratio": self.restart_ratio,
            "convergence_window": self.convergence_window,
            "convergence_progress": self.convergence_progress,
            "tolerance": self.tolerance,
            "contest_slack_events": self.contest_slack_events,
            "contest_width": self.contest_width,
            "confirm_top": self.confirm_top,
            "confirm_rounds": self.confirm_rounds,
            "policy": self.policy.describe(),
        }

    def _final_selection_enabled(self) -> bool:
        # The search confirms its own finalists (``_confirm``).
        return False

    # -- readings ------------------------------------------------------------

    def _first(self, member: PopulationMember) -> float:
        """A member's candidate reading, which is never compared with a
        re-timing (module docstring)."""
        own = member.perfs[member.timer_readings_from :] or member.perfs
        return own[0] if own and math.isfinite(own[0]) else math.inf

    def _reread(self, members: list[PopulationMember], desc: str) -> list[float]:
        """Re-time ``members`` together: each one's new reading (inf if it
        got none)."""
        before = [len(member.perfs) for member in members]
        self._rebenchmark_kernels(members, desc=desc, allow_single=True)
        return [
            member.perfs[-1]
            if len(member.perfs) > count and math.isfinite(member.perfs[-1])
            else math.inf
            for member, count in zip(members, before, strict=True)
        ]

    def _out_of_budget(self) -> bool:
        # The time budget is asked as in the other searches' loops
        # (``_autotune_budget_exceeded_across_ranks``). For a kernel with the
        # CuTe flash search surface the ranks of a process group gather
        # their answers: every rank takes the same steps, so every rank
        # asks at the same points. The ranks of another kernel's process
        # group each read their own clock (the confirmation has them agree:
        # ``_out_of_time_on_a_rank``).
        return (
            self._timed >= self._budget or self._autotune_budget_exceeded_across_ranks()
        )

    def _out_of_time_on_a_rank(self) -> bool:
        """Whether the time budget is spent on any rank: the stages'
        question about it (the one in ``_out_of_budget``), with the answers
        of a process group's ranks gathered for every kernel, not only for
        one with the CuTe flash search surface. The confirmation asks it
        (``_confirm``): its rounds are re-timings that the ranks of a group
        make together (``rebenchmark`` takes rank 0's readings on every
        rank), so a rank that left by its own clock would leave the others
        waiting for it. Outside a process group it is the stages' answer."""
        return any(
            all_gather_object(
                self._autotune_budget_exceeded_across_ranks(),
                process_group_name=self.kernel.env.process_group_name,
            )
        )

    def _note_declined(
        self, members: Sequence[PopulationMember], free: int | None = None
    ) -> None:
        """Of ``members``, the batch just timed, those whose config the
        backend declined when it generated the code are not counted
        (``_counted``), ``_declined_limit`` of them over the search (and
        ``free`` of them so far, where the caller allows fewer: the first
        batch's recovery). Each attempt is one of them, whichever config it
        was asked as: a user's filter can give many candidates the one
        config the backend declines, and its code is generated for each that
        the batch attempted."""
        declined = ConfigSet(self.benchmark_provider.batch_declined_configs)
        if not declined:
            return
        limit = self._declined_limit
        if free is not None:
            limit = min(limit, free)
        for member in members:
            if member.status == "error" and member.config in declined:
                self._declined_seen += 1
                if len(self._uncounted) < limit:
                    self._uncounted[id(member)] = member

    def _counted(self, member: PopulationMember) -> bool:
        """Whether ``member`` cost a compile or a timing, which is what the
        budget counts. A config the backend declined cost neither."""
        return member.status in _COUNTED_STATUSES and id(member) not in self._uncounted

    def _time(
        self, flats: Sequence[FlatConfig], desc: str, *, free: int | None = None
    ) -> list[PopulationMember | None]:
        """Time the configs the budget allows: a member per flat config,
        None for an invalid one, one that was not attempted or one the
        budget left out. A config asked for before gives the member it was
        timed as, and one that generates code already timed the member that
        holds that code, both at no cost. (The member it is known by once
        the batch was timed: a config of the batch can repair a member that
        failed, which the member that holds the kernel then stands for,
        ``_fold_repaired``, or which leaves the search with that config
        where the settled timer cannot read the kernel, ``_first_batch``:
        no member then.) The budget cuts the batch before
        it is timed: a config it left out is not attempted in the place of
        one the backend declined at no cost, unless the caller asks again
        (the seeds do). Until a config has run, each batch is timed as an
        initial population (``_first_batch``): the seeds' first batch, the
        batches of its recovery (``_recover``, which gives ``free``) and
        the seeds that take their slots between those."""
        results: list[PopulationMember | None] = [None] * len(flats)
        self._batch_counted = self._batch_timeouts = self._batch_attempted = 0
        fresh: list[tuple[int, PopulationMember, Config]] = []
        in_batch: ConfigCache[PopulationMember] = ConfigCache()
        repeats: list[tuple[int, PopulationMember]] = []
        hits: list[tuple[int, Config]] = []
        for position, flat in enumerate(flats):
            member = self.make_unbenchmarked(_copy_flat(flat))
            if member is None:
                continue
            known = self._known.get(member.config)
            if known is not None:
                results[position] = known
                hits.append((position, member.config))
                continue
            earlier = in_batch.get(member.config)
            if earlier is not None:
                repeats.append((position, earlier))
                continue
            in_batch[member.config] = member
            # (a copy of the config asked for: the user's filter may rewrite
            # the one it is given)
            fresh.append((position, member, _stored_config(member.config.config)))
        budget_left = max(self._budget - self._timed, 0)
        fresh = fresh[:budget_left]
        if not fresh:
            return results
        members = [member for _, member, _ in fresh]
        # The config each member is asked for and where its result goes.
        asked = {id(member): (position, config) for position, member, config in fresh}
        if not self._timer_settled:
            self._begun = True
            kept = self._first_batch(members, desc, free)
        else:
            kept = self.benchmark_population(
                members, desc=desc, raise_if_no_viable_config=False
            )
            self._note_declined(kept)
        resolved: dict[int, PopulationMember] = {}
        for member in kept:
            if not member.perfs:
                member.perfs.append(math.inf)
            self._batch_attempted += member.status not in ("filtered", "skipped")
            if self._counted(member):
                self._timed += 1
                self._batch_counted += 1
                self._batch_timeouts += member.status == "timeout"
            # A config that repeats code already timed is that code's
            # candidate: the member that holds the kernel stands for it.
            position, config = asked[id(member)]
            holder = self._keep(member, config, kept)
            resolved[id(member)] = results[position] = holder
        for position, member in repeats:
            if id(member) in resolved:
                results[position] = resolved[id(member)]
        self._fold_repaired(kept)
        # (a member this call found known can be one the batch repaired)
        for position, config in hits:
            results[position] = self._known.get(config)
        return results

    def _keep(
        self, member: PopulationMember, asked: Config, batch: Sequence[PopulationMember]
    ) -> PopulationMember:
        """Keep ``member`` of ``batch`` as what the config ``asked`` was timed as, and
        return the member that holds its kernel."""
        holder = self._kernel_holder(member, batch)
        # The config asked for names the member from here on, and the
        # search remembers what it was timed as. The config the batch
        # left the member with, which the user's filter can make another
        # than the one asked for, names it too where the search does not
        # know that config yet. That is an inference (the filter never
        # saw that config as a request): what the search timed in a
        # config's own name stands, and only that moves the config a
        # kept move goes on from (``_timed_flat``).
        self._known[asked] = holder
        self._timed_as[asked] = member.flat_values
        if member.config not in self._known:
            self._known[member.config] = holder
        if all(holder is not other for other in self.population):
            self.population.append(holder)
        return holder

    def _fold_repaired(self, batch: Sequence[PopulationMember]) -> None:
        """A member that failed in an earlier batch can take the reading of
        a config of ``batch`` that generates the same code and ran
        (``_apply_effective_source_repairs``). In a search that drops
        source aliases it is an alias of that config's kernel from then on,
        and the member that holds the kernel stands for it, as it does for
        an alias that a batch times (``_time``): it takes the configs the
        repaired member was known by, and that member leaves the
        population, where the kernel has one entry. The holder is then what
        ``_time`` returns for a config of the batch that was known as the
        repaired member, and it is what ``_contest`` reads a repaired
        member as, which a stage can still hold among the candidates it
        timed."""
        if not self._collapses_source_aliases():
            return
        for member in [*self.population]:
            if not self._is_source_alias(member):
                continue
            holder = self._kernel_holder(member, batch)
            if holder is member:
                # (an alias that stands in for a kernel no config holds)
                continue
            self.population = [m for m in self.population if m is not member]
            for config in [c for c, known in self._known.items() if known is member]:
                self._known[config] = holder

    def _first_batch(
        self, members: list[PopulationMember], desc: str, free: int | None
    ) -> list[PopulationMember]:
        """Time a batch of a search in which no config has run yet, as an
        initial population is timed: the first readings choose the timer of
        the candidates (``benchmark_initial_population`` does the same for
        the other searches). Of the configs that the backend declines in a
        batch of the recovery, no more than ``free`` are not counted
        (``_note_declined``). A batch of which nothing compiled keeps its
        compile error, and the search the first of them (``_first_error``),
        which it ends with where nothing runs (module docstring). Members that
        were never attempted, or that the settled timer cannot read, are not
        returned: the search does not keep them, and does not count them
        (module docstring).

        The timer is settled over everything tried so far, not this batch
        alone: a config of this batch that runs can give a member of an
        earlier one, which failed with the same generated code, its reading
        (``_apply_effective_source_repairs``), and that member moves to the
        settled timer with the kernel, or leaves the search with it where
        that timer cannot read it (``_forget``)."""
        asked = self._as_asked(members) if self._earlier_winners else []
        self._benchmark_initial_batch(
            members, desc=desc, raise_if_no_viable_config=False, visited=None
        )
        self._note_declined(members, free)
        # (taken from every batch: the provider keeps one at a time)
        error = self.benchmark_provider.take_no_viable_config_error()
        self._first_error = self._first_error or error
        if any(member.perfs and math.isfinite(member.perf) for member in members):
            self._settle_timer(
                members,
                [config for member, config in asked if member.status != "skipped"],
            )
        return members

    def _settle_timer(
        self, members: list[PopulationMember], asked: Sequence[Config]
    ) -> None:
        """Choose the timer of the candidates behind ``members``, the first batch of
        which a config ran (it was asked for ``asked``), or none where no config of
        the search runs.

        What earlier searches of the kernel returned is timed here as well
        (``_time_earlier_winners``), as trials on top of ``max_trials``: the search
        starts from it where it is faster."""
        self._timer_settled = True
        earlier = [*self.population]
        tried = [*earlier, *members]
        newest, others = self._time_earlier_winners(tried, None, [*self._known, *asked])
        # (Chosen behind the newest, if a config ran by then.  An older one can be the
        # first that does.)
        self._settle_candidate_timer(tried, None)
        winners = [*newest, *others]
        if self._earlier_winners:
            behind = {id(winner) for winner, _asked in others}
            ahead = [member for member in tried if id(member) not in behind]
            ran = any(math.isfinite(self._first(member)) for member in ahead)
            self._read_together = ahead if ran else tried
        readable = {id(member) for member in tried}
        members[:] = [member for member in members if id(member) in readable]
        self._forget([m for m in earlier if id(m) not in readable])
        for winner, config in winners:
            if id(winner) in readable:
                self._keep(winner, config, members)
        if winners:
            self._fold_repaired([winner for winner, _asked in winners])

    def _forget(self, members: Sequence[PopulationMember]) -> None:
        """Take ``members``, which the settled timer cannot read, out of the
        population and of the configs the search knows: a config of theirs
        that is asked for again is timed like any candidate."""
        if not members:
            return
        gone = {id(member) for member in members}
        self.population = [m for m in self.population if id(m) not in gone]
        for config in [c for c, holder in self._known.items() if id(holder) in gone]:
            del self._known[config]
            self._timed_as.pop(config, None)

    def _recover(self, *, waiting: bool = False) -> None:
        """Look for a config that runs where no config of the first batch
        did, or where the search has no first batch (no seed is a valid
        config): time the config the kernel runs with untuned, then random
        configs, a batch of ``restart_batch`` at a time (one config where
        that is 0), until a config runs. So the search returns nothing
        slower than no tuning at all where the untuned config runs, and a
        kernel whose compiler accepts one config in dozens gets more than
        one batch to find one.

        Seeds that still wait for a slot of their allowance come before
        its further batches (``waiting``: ``_run_seeds`` has more seeds to
        take, and the first batch left them a slot where its configs cost
        nothing). The recovery then stops after the untuned config and one
        random batch. The seeds take the slots that are left of the
        allowance, which the recovery's configs count against as the seeds
        do, and where none of them ran either, ``_run_seeds`` calls again
        and the recovery goes on with its random batches.

        The recovery stays within the budget: its configs are counted like
        any others, and no more of them are asked for than the budget has
        room for. Its own trials are the room the budget has when it starts,
        which is the budget less what the first batch counted, or
        ``_RECOVERY_TRIALS`` where the room is larger (a search that runs
        until it converges has its whole cap as the budget here, which is
        not what a kernel on which nothing compiles should cost): it counts
        no more configs of its own than those, and no more of the configs
        the backend declines are free in it. The seeds that take their slots
        between its batches are none of its own. It asks for no config that
        was tried, and ends when a draw gives it none that was not (a kernel
        with fewer valid configs than the budget has trials). It draws at
        most as many batches as it has trials, a batch with a config the
        backend declined at no cost not being one of them (those are bounded
        as said, and by ``_declined_limit``): batches of configs that cost
        nothing, which the user's filter dropped or whose code was tried
        before, do not go on for ever. Past ``autotune_budget_seconds`` it
        draws one batch and no further one, since the provider still
        attempts a few configs of every batch for as long as nothing was
        measured.

        In the search of a kernel of a process group the recovery is the
        untuned config and one random batch, and ends there, with or
        without seeds that wait: the ranks have to take the same steps, and
        whether a further batch is drawn depends on the time budget, which
        each rank reads off its own clock. Where nothing ran by then and a
        batch kept a compile error, that search ends with it here, ahead of
        the seeds that wait, for which ``_run_seeds`` asks the time budget.

        Where no config runs, the search ends with the first compile error
        that a batch kept (``_first_batch``; ``_run_seeds`` raises it, but
        for a prelude's: module docstring): that of the seeds' first batch,
        where it had one, and not that of the last random draw."""
        begun = self._recovery
        if begun is None:
            trials = min(self._budget - self._timed, _RECOVERY_TRIALS)
            left = self._recovery = _Recovery(trials, trials, max(trials, 1))
        else:
            left = begun

        def room() -> int:
            return min(self._budget - self._timed, left.trials)

        def attempt(flats: Sequence[FlatConfig], desc: str) -> bool:
            """Time the configs of ``flats`` that were not tried, as many
            as the recovery has room for; False where there is none to
            time."""
            space = room()
            untried: list[FlatConfig] = []
            for flat in flats:
                member = self.make_unbenchmarked(_copy_flat(flat))
                if (
                    member is not None
                    and len(untried) < space
                    and member.config not in self._known
                ):
                    untried.append(flat)
            if not untried:
                return False
            # (a config the user's filter dropped cost nothing, nor did one
            # the backend declined, for as many of them as are still free)
            timed, uncounted = self._timed, len(self._uncounted)
            self._time(untried, desc, free=uncounted + left.free)
            left.trials -= self._timed - timed
            left.free -= len(self._uncounted) - uncounted
            return True

        def random_flats() -> list[FlatConfig]:
            # Unique valid draws, within a bounded number of attempts (the
            # helper lists the configs it was given first).
            wanted = min(max(self.restart_batch, 1), room())
            known = [self.config_gen.flatten(config) for config in self._known]
            return self._pad_initial_population_with_unique_random(
                known, len(known) + wanted, keep_every_draw=True
            )

        if begun is None:
            attempt([self._untuned_flat()], "Untuned config")
        group = self.kernel.env.process_group_name is not None
        while not self._timer_settled and room() > 0 and left.batches > 0:
            if left.drawn and (
                waiting or group or self._autotune_budget_exceeded_across_ranks()
            ):
                break
            left.drawn = True
            uncounted = len(self._uncounted)
            if not attempt(random_flats(), "Random fallback population"):
                # No draw that was not tried: nothing is left to ask for.
                break
            if len(self._uncounted) == uncounted:
                left.batches -= 1
        left.waits = waiting and not group
        if group and not self._timer_settled and self._first_error is not None:
            raise self._first_error

    def _contest(
        self, candidates: Sequence[PopulationMember | None], *, keep: bool = False
    ) -> bool:
        """Read the candidates that read near the incumbent again beside it;
        the fastest takes its place if it is faster by the tolerance, or,
        with ``keep`` (``HeuristicMove.keep``), unless it is slower by it.

        What a reading beside this incumbent showed is remembered for the
        rule it settles. A candidate that was not faster is not read again,
        but for a kept move; one that was slower is not read again at all;
        and one that took the place at a tie takes it again, without a
        reading, as a kept move only."""
        holder = self._incumbent
        assert holder is not None
        # (a candidate that a later batch repaired is its kernel's member:
        # ``_fold_repaired``)
        candidates = [
            None if member is None else self._kernel_holder(member)
            for member in candidates
        ]
        lost = self._slower if keep else self._lost
        # A candidate that took this incumbent's place before takes it again
        # (a search that runs until it converges starts its stages over).
        successor = self._replaced_by.get(id(holder))
        if (
            successor is not None
            and (id(holder), id(successor)) not in lost
            and any(successor is member for member in candidates)
        ):
            self._incumbent = successor
            return True
        slack = 0.0 if self.traces_candidates else self.contest_slack_events
        margin = -self.tolerance if keep else self.tolerance
        bar = self._first(holder) * (1 + slack - margin)
        near: list[PopulationMember] = []
        for member in candidates:
            if (
                member is not None
                and member is not holder
                and all(member is not other for other in near)
                and (id(holder), id(member)) not in lost
                and not self._gave_way_to(member, holder)
                and self._first(member) < bar
            ):
                near.append(member)
        if not near:
            return False
        near = sorted(near, key=self._first)[: self.contest_width]
        held, *readings = self._reread([holder, *near], "Contest")
        if not math.isfinite(held) and self._standing(holder):
            # The incumbent's re-timing gave no reading, which is no failure
            # of it (``_standing``): nothing was compared, and the
            # candidates may contest again.
            return False
        fastest = min(range(len(near)), key=lambda position: readings[position])
        if readings[fastest] < held * (1 - margin):
            winner = near[fastest]
            self._incumbent = winner
            self._replaced_by[id(holder)] = winner
            # By the other rule it won as well if it was faster, whatever an
            # earlier reading of the pair said, and lost at a tie, where
            # only a kept move wins.
            if readings[fastest] < held * (1 - self.tolerance):
                self._lost.discard((id(holder), id(winner)))
            else:
                self._lost.add((id(holder), id(winner)))
            # The config it replaced does not challenge it again: two configs
            # that read within the noise of each other would trade places
            # for as long as the search runs.
            self._lost.add((id(winner), id(holder)))
            self._slower.add((id(winner), id(holder)))
            return True
        # Read beside this incumbent once: a later round that proposes them
        # again reads nothing, but for a kept move whose config was not
        # slower. (A candidate without a reading was not compared, unless it
        # failed.)
        for member, reading in zip(near, readings, strict=True):
            if math.isfinite(reading) or not self._standing(member):
                self._lost.add((id(holder), id(member)))
                if not reading < held * (1 + self.tolerance):
                    self._slower.add((id(holder), id(member)))
        return False

    def _gave_way_to(self, member: PopulationMember, holder: PopulationMember) -> bool:
        """Whether ``holder`` took ``member``'s place as the incumbent, or
        the place of a config that did, and so on. Such a config does not
        challenge ``holder``: three configs within the noise of each other
        can each win a reading beside the next, and the incumbents that
        replaced each other would form a circle, which a step that is
        followed while it helps walks for ever at no cost."""
        # (The chain ends: an incumbent's successor is recorded only after
        # this check found that its own chain does not lead back.)
        while id(member) in self._replaced_by:
            member = self._replaced_by[id(member)]
            if member is holder:
                return True
        return False

    def _gained_since(self, start: PopulationMember) -> bool:
        """Whether the incumbent, read beside the incumbent ``start`` of some
        steps ago, is faster by ``convergence_progress``. The faster of the
        two is the incumbent afterwards."""
        current = self._incumbent
        assert current is not None
        if current is start:
            return False
        for _attempt in range(2):
            rounds = [
                self._reread([start, current], "Progress")
                for _ in range(max(self.confirm_rounds, 1))
            ]
            before = statistics.median(reading[0] for reading in rounds)
            after = statistics.median(reading[1] for reading in rounds)
            if not self._standing(current):
                # The incumbent failed when it was read again.
                if self._standing(start):
                    self._incumbent = start
                return False
            if not self._standing(start):
                # What it replaced no longer runs: nothing to hold it to.
                return True
            if math.isfinite(before) and math.isfinite(after):
                if after > before:
                    self._incumbent = start
                    return False
                return before / after - 1 >= self.convergence_progress
            # A re-timing gave no reading and nothing failed: read again.
        # Twice without readings to compare: the incumbent stays, and the
        # search does not go on without a way to tell its progress.
        return False

    # -- seeds ---------------------------------------------------------------

    def _seed_flats(self) -> tuple[Iterator[FlatConfig], int, int]:
        """The configs the search starts from, in the order it times them,
        how many they are and how many of them the user asked for (those
        lead, in the user's order: they are explicit requests)."""
        user = [
            flat
            for flat, _config in self.config_gen.user_seed_flat_config_pairs(
                self._autotune_seed_configs()
            )
        ]
        compiler = [
            flat for flat in self._compiler_seeds if _position(user, flat) is None
        ]
        if not user and not compiler:
            return iter([self.config_gen.default_flat()]), 1, 0
        # The config the kernel runs with untuned first where the backend
        # promoted a seed to it: that is the compiler's own pick.
        promoted = self.config_gen.transfer_seed(self.config_spec.default_config())
        head = 0
        if promoted is not None:
            position = _position(compiler, promoted[0])
            if position is not None:
                compiler.insert(0, compiler.pop(position))
                # A seed that is the reference config, with nothing promoted
                # to it, is no pick of the compiler's: it goes first only
                # where no lead seed does.
                head = int(self.config_spec.compiler_default_config is not None)
        # Then the seeds the compiler ranks first, in its order: the rest
        # spread out from all of them.
        for config in self.config_spec.autotuner_lead_seeds:
            lead = self.config_gen.transfer_seed(config)
            position = None if lead is None else _position(compiler, lead[0])
            if position is not None and position >= head:
                compiler.insert(head, compiler.pop(position))
                head += 1
        return (
            itertools.chain(user, most_different_first(compiler, head)),
            len(user) + len(compiler),
            len(user),
        )

    def _untuned_flat(self) -> FlatConfig:
        """The config the kernel runs with when it is not tuned."""
        untuned = self.config_gen.transfer_seed(self.config_spec.default_config())
        return untuned[0] if untuned is not None else self.config_gen.default_flat()

    def _run_seeds(self) -> None:
        """Time the seeds the allowance covers; the fastest by a reading
        beside the others is the incumbent. A search that runs until it
        converges has no allowance: it takes its seeds a window at a time,
        for as long as a window's seeds made the incumbent faster (the rule
        its stages follow afterwards), so a kernel with thousands of seeds
        does not spend the search on them.

        Whether a seed ran is kept for the stages (``_seed_ran``): one, the
        user's or the compiler's, that the search asked for here, in any
        window, and that came back with a candidate reading. A seed that
        repeats code already timed is that code's member, and ran where the
        code did. The configs of the first batch's recovery are no seeds,
        and neither is the default config that a kernel without any seed
        starts from, nor an earlier winner of the kernel, which is timed behind
        the first batch (``_settle_timer``): the search that returned it may have
        been a short one, and chose no geometry.

        Where nothing of the first batch ran, its recovery times the
        untuned config and, while seeds still wait for a slot of the
        allowance, one random batch (``_recover``). Those seeds take their
        slots next: the recovery draws its further random batches, which
        can take the whole budget, only where none of them ran either.
        Where no config runs at all, the search ends with the first compile
        error that a batch kept (``_first_batch``), and with
        ``NoConfigFound`` where none did or the prelude took a reading.

        ``autotune_budget_seconds`` ends the seeds once the provider
        attempted one of them, or a config ran, and not before. A search
        whose time budget is spent ahead of its first batch still hands
        that to the provider, and the batches after it for as long as the
        user's filter dropped every config of theirs: the provider attempts
        a few configs of a batch for as long as the search has no reading
        (``LocalBenchmarkProvider.benchmark``), as it does for a batch that
        the time runs out in. A seed it attempted ends the seeds whatever
        came of it: it ran, it failed, the backend declined it (which costs
        no trial, and the time to generate its code). So such a search
        returns the first of its seeds that runs among those attempts, the
        user's ahead of the compiler's, as a search that starts from an
        initial population returns the first config of that; and a kernel
        whose ``autotune_config_filter`` admits a seed and neither the
        untuned config nor a random one does not end in ``NoConfigFound``
        after a recovery whose every config the filter drops. Where none of
        the seeds that were attempted runs, the search goes to that
        recovery, whose two batches have the provider's attempts of their
        own. The seeds that wait behind a batch take what the allowance has
        left, as always: the recovery's configs count against it, and a
        recovery of up to four trials leaves them no slot where the
        allowance is that small (``seed_trials`` of four or fewer, for a
        kernel with few seeds). (A multi-shape search has the provider's
        attempts once for all its batches, and its provider times every
        one of them, ``MultiShapeBenchmarkProvider``: the fastest of the
        first seeds that ran is the incumbent.) In all these cases the newest
        earlier winner of the kernel is timed as well (``_settle_timer``), and
        is the incumbent where it is faster."""
        seeds, count, requested = self._seed_flats()
        converge = self.max_generations is not None
        if converge:
            allowance = max(self.convergence_window, requested)
        else:
            # A kernel with very many seeds gets a quarter of them, up to
            # half the budget: eight of 243 can all be the wrong structure.
            many = min(self._budget // 2, -(-count // 4))
            allowance = max(self.seed_trials, requested, many)
        taken = 0
        # The seeds that the provider attempted: the time budget ends the
        # seeds once it attempted one, or a config ran (the docstring).
        attempted = 0
        checkpoint: PopulationMember | None = None
        while True:
            window: list[PopulationMember | None] = []
            # A seed whose code was already timed is free: the next one
            # takes its place.
            while taken < count and not (
                self._out_of_budget() and (attempted or self._timer_settled)
            ):
                # No more of them than can be timed: a seed taken here and
                # cut by the budget would never be attempted.
                room = min(allowance, self._budget) - self._timed
                if room <= 0:
                    break
                batch = list(itertools.islice(seeds, room))
                taken += len(batch)
                first = not self._begun
                members = self._time(batch, "Initial population" if first else "Seeds")
                attempted += self._batch_attempted
                window.extend(members)
                # (without any seed, the config asked for is the default)
                if (requested or self._compiler_seeds) and any(
                    member is not None and math.isfinite(self._first(member))
                    for member in members
                ):
                    self._seed_ran = True
                if first and self._begun and not self._timer_settled:
                    # Nothing of the first batch ran: the untuned config,
                    # and one random batch while seeds wait for the slots
                    # that are left.
                    self._recover(waiting=taken < count)
            if self._incumbent is None:
                recovery = self._recovery
                if not self._timer_settled and (recovery is None or recovery.waits):
                    # No seed was a valid config: the recovery. Or none of
                    # the seeds it waited for ran: what is left of it.
                    self._recover()
                if not self._timer_settled and self._earlier_winners:
                    # (one of them can still run)
                    self._settle_timer([], [])
                timed = [m for m in self.population if math.isfinite(self._first(m))]
                if not timed:
                    # The first compile error that a batch kept, where one
                    # did (``_first_batch``), and the prelude took no reading:
                    # alone, a config may run (``prelude_failure_cascade``).
                    if (
                        self._first_error is not None
                        and self.benchmark_provider.prelude_failure_cascade() is None
                    ):
                        raise self._first_error
                    raise exc.NoConfigFound
                # Where the search changed timers, it read what it had timed by then
                # again, together and in longer windows.  An older winner or a later
                # seed has its first reading only, which can be the lower one of a
                # slower kernel: it contests.
                together = {id(member) for member in self._read_together}
                start = [member for member in timed if id(member) in together]
                self._incumbent = min(start or timed, key=self._first)
                self._contest(timed)
            else:
                self._contest(window)
            if not converge or taken >= count or self._out_of_budget():
                break
            # The first window has nothing before it to gain on.
            if checkpoint is not None and not self._gained_since(checkpoint):
                break
            checkpoint = self._incumbent
            allowance = self._timed + self.convergence_window
        # The seeds left out wait for what the stages leave of the budget
        # (``_run_leftover``).
        self._untimed_seeds = seeds
        # As the other searches do after their initial population: a config
        # that compiles far longer than the seeds is not worth its wait.
        self.set_adaptive_compile_timeout(
            self.population,
            min_seconds=PATTERN_SEARCH_DEFAULTS.compile_timeout_lower_bound,
            quantile=PATTERN_SEARCH_DEFAULTS.compile_timeout_quantile,
        )

    # -- single changes --------------------------------------------------------

    def _coordinates(self, keys: Sequence[str], *, rest: bool = False) -> list[int]:
        """The flat coordinates of ``keys``, in that order (``rest``: then
        those of every other knob the policy does not say to leave), the ones
        the compiler's seeds disagree on most first within a key."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        seeds = self._compiler_seeds

        def disagreement(index: int) -> int:
            return len({repr(flat[index]) for flat in seeds})

        ordered: list[int] = []
        for key in keys:
            of_key = [
                index
                for index, (name, _position) in enumerate(identities)
                if name == key and index not in overridden
            ]
            ordered.extend(sorted(of_key, key=lambda index: -disagreement(index)))
        if rest:
            named = set(keys)
            others = [
                index
                for index, (name, _position) in enumerate(identities)
                if name not in named
                and name not in self.policy.leave
                and index not in overridden
            ]
            ordered.extend(sorted(others, key=lambda index: -disagreement(index)))
        return ordered

    def _base(self) -> FlatConfig:
        """The config a step changes: the incumbent's, or the one a kept
        move left it with (``_apply_move``)."""
        assert self._incumbent is not None
        return self._goes_on_from.get(id(self._incumbent), self._incumbent.flat_values)

    def _with(self, index: int, value: object) -> FlatConfig:
        flat = _copy_flat(self._base())
        flat[index] = value
        return self._fitted(flat)

    # -- loop axes -------------------------------------------------------------

    def _loop_axes(self) -> list[_Axis]:
        """The policy's axes as flat coordinates, without those whose thread
        count this kernel does not search."""
        at = {
            identity: index
            for index, identity in enumerate(
                self.config_gen._flat_coordinate_identities()
            )
        }
        axes = []
        for axis in self.policy.axes:
            threads = at.get(axis.threads)
            counts = (
                None
                if threads is None
                else self.config_gen.flat_spec[threads].search_values(limit=4096)
            )
            most = max((v for v in counts or () if type(v) is int), default=0)
            if threads is not None and most > 0:
                size, width, merged, merged_width = (
                    None if name is None else at.get(name)
                    for name in (axis.size, axis.width, axis.merged, axis.merged_width)
                )
                axes.append(
                    _Axis(
                        threads,
                        size,
                        width,
                        axis.extent,
                        merged,
                        merged_width,
                        axis.thread_limit,
                        tuple(at[name] for name in axis.thread_factors if name in at),
                        axis.folded,
                        most,
                    )
                )
        return axes

    def _searches(self, index: int, value: object) -> bool:
        values = self.config_gen.flat_spec[index].search_values(limit=4096)
        return values is not None and _position(values, value) is not None

    def _asked(self, flat: FlatConfig, axis: _Axis) -> tuple[int, int] | None:
        """The size ``flat`` gives ``axis`` and the thread count it asks
        for, an automatic one as the count it stands for (``LoopAxis``);
        None where they are not whole numbers."""
        size = axis.extent if axis.size is None else flat[axis.size]
        threads = flat[axis.threads]
        if type(size) is not int or type(threads) is not int:
            return None
        if axis.extent:
            size = min(size, axis.extent)
        if threads == 0:
            threads = min(size, axis.most_threads)
        if size < 1 or threads < 1:
            return None
        return size, threads

    def _axis_state(self, flat: FlatConfig, axis: _Axis) -> tuple[int, int] | None:
        """The size of ``axis`` under ``flat`` and the thread count it runs
        on; None where ``flat`` does not say: the count it asks for does not
        divide the size, or the backend lowers the count to fit the loop
        beside the others (``LoopAxis.thread_limit``), which ask for more
        threads together than they share."""
        asked = self._asked(flat, axis)
        if asked is None or asked[0] % asked[1]:
            return None
        if axis.thread_limit:
            together = 1
            for other in self._axes:
                beside = self._asked(flat, other)
                if beside is None:
                    return None
                together *= beside[1]
            for index in axis.thread_factors:
                factor = flat[index]
                if type(factor) is not int:
                    return None
                together *= factor
            if together > axis.thread_limit:
                return None
        return asked

    def _lane_loop(
        self, flat: FlatConfig, axis: _Axis
    ) -> tuple[int, int | None] | None:
        """The elements each thread of ``axis`` walks under ``flat`` and the
        coordinate of the width it reads them at (None: none), with the
        loops ``flat`` merges it with (``LoopAxis.merged``), read at the
        merged loop's width; None where ``flat`` does not say
        (``_axis_state``)."""
        members, width = [axis], axis.width
        if axis.merged is not None and flat[axis.merged] is True:
            members = [other for other in self._axes if other.merged == axis.merged]
            width = axis.merged_width
        lanes = 1
        for member in members:
            state = self._axis_state(flat, member)
            if state is None:
                return None
            lanes *= state[0] // state[1]
        return lanes, width

    def _folded_reads(self, flat: FlatConfig, axis: _Axis, width: int) -> bool:
        """Whether the backend runs ``axis`` under ``flat`` on fewer threads
        than ``flat`` asks for and reads ``width`` there
        (``LoopAxis.folded``): the loop is held whole on more threads than
        the backend folds it to, and ``width`` is one the folded loop
        reads."""
        asked = self._asked(flat, axis)
        if axis.folded is None or asked is None:
            return False
        whole, threads, widths = axis.folded
        held = axis.extent if axis.size is None else flat[axis.size]
        return (
            type(held) is int
            and held >= whole
            and asked[1] > threads
            and width in widths
        )

    def _fitted(self, flat: FlatConfig) -> FlatConfig:
        """``flat``, a step from the config the steps change (``_base``),
        with a width that the step left not dividing its lane loop as the
        widest one that does: the backend ignores a width that does not
        divide, so the step would be judged with a scalar lane loop. Read
        off the config the backend settles ``flat`` to (it can refit the
        thread counts); a lane loop the step did not change keeps its width,
        and so do a loop with one element per thread, which has no lanes to
        read, and a loop whose lane loop the settled config does not say
        (``_axis_state``): the backend may well use the width there. (A
        loop the config the step started from does not say counts as
        changed: the step brought it back among the loops the config
        describes.)

        A step that changes the width alone of a loop the backend folds
        keeps the width the backend reads on the folded loop
        (``_folded_reads``): the step is to that loop, which is another
        program than the one it started from. A step that changes such a
        loop's size or threads is fitted as any other. More threads on a
        loop that reads a thread's elements at once take the width that
        still covers them, with which the loop runs on the threads the step
        asks for; with the width it had it would run folded, which is the
        program a step to fewer threads gives."""
        if not self._axes:
            return flat
        base = self._base()
        try:
            settled, _config = self.config_gen.canonicalize_flat(_copy_flat(flat))
        except exc.InvalidConfig:
            # (``_time`` counts it)
            return flat
        fitted: FlatConfig | None = None
        for axis in self._axes:
            loop = self._lane_loop(settled, axis)
            if loop is None:
                continue
            lanes, index = loop
            if index is None:
                continue
            width = settled[index]
            if (
                lanes < 2
                or type(width) is not int
                or width < 2
                or lanes % width == 0
                or index in self.config_gen.overridden_flat_indices
                or (
                    loop == self._lane_loop(base, axis)
                    and (
                        _same_search_value(width, base[index])
                        or self._folded_reads(settled, axis, width)
                    )
                )
            ):
                continue
            values = self.config_gen.flat_spec[index].search_values(limit=4096)
            narrower = [
                v
                for v in values or ()
                if type(v) is int and 0 < v < width and lanes % v == 0
            ]
            if narrower:
                if fitted is None:
                    fitted = _copy_flat(flat)
                fitted[index] = settled[index] = max(narrower)
        return flat if fitted is None else fitted

    def _walk_makes(self, index: int, old: object, new: object) -> bool:
        """Whether the walk changes coordinate ``index`` from ``old`` to
        ``new``: any change of an unordered knob, a step to the next value
        of an ordered one, unless the policy leaves the knob."""
        key, _position_in_key = self.config_gen._flat_coordinate_identities()[index]
        spec = self.config_gen.flat_spec[index]
        if key in self.policy.leave:
            return False
        if not _is_ordered(spec):
            return True
        values = spec.search_values(limit=4096)
        if values is None:
            return False
        before, after = _position(values, old), _position(values, new)
        return before is not None and after is not None and abs(before - after) == 1

    def _axis_step(
        self, axis: _Axis, size_step: int, thread_step: int
    ) -> FlatConfig | None:
        """The config the steps change (``_base``) with the size of ``axis``
        and its thread count moved by those factors of two (1: twice, -1:
        half, 0: as it is), or None where that is no step of the geometry
        stage: a value a knob does not search or the user pinned, a size
        past the loop's extent, more threads than elements, or a step the
        walk makes.

        Automatic threads stay automatic where the count they stand for is
        the step's. Another count replaces them only where no seed ran
        (``_seed_ran``: the kernel has none, or all of them failed): there
        nothing chose them, and the walk's one step from automatic is a
        single thread; a seed's automatic count is a choice, the compiler's
        or the user's, and steps away from the compiler's did not pay. A
        lane loop that grows takes its width along where it was read at its
        full width; one that shrinks keeps a width that divides it
        (``_fitted``)."""
        base = self._base()
        state = self._axis_state(base, axis)
        if state is None:
            return None
        size, threads = state
        if (size_step < 0 and size % 2) or (thread_step < 0 and threads % 2):
            return None
        new_size = _scaled(size, size_step)
        new_threads = _scaled(threads, thread_step)
        flat = _copy_flat(base)
        if size_step:
            if axis.size is None:
                return None
            flat[axis.size] = new_size
        if base[axis.threads] != 0:
            flat[axis.threads] = new_threads
        elif new_threads != min(new_size, axis.most_threads):
            if self._seed_ran:
                return None
            flat[axis.threads] = new_threads
        if self._axis_state(flat, axis) != (new_size, new_threads):
            return None
        before, after = self._lane_loop(base, axis), self._lane_loop(flat, axis)
        if before is None or after is None:
            return None
        lanes, width = before
        if width is not None and after[0] > lanes and base[width] == lanes:
            values = self.config_gen.flat_spec[width].search_values(limit=4096)
            wider = [
                v
                for v in values or ()
                if type(v) is int and lanes < v <= after[0] and after[0] % v == 0
            ]
            if wider:
                flat[width] = max(wider)
        changed = [
            index
            for index, (old, new) in enumerate(zip(base, flat, strict=True))
            if not _same_search_value(old, new)
        ]
        if (
            not changed
            or any(
                index in self.config_gen.overridden_flat_indices
                or not self._searches(index, flat[index])
                for index in changed
            )
            or (
                len(changed) == 1
                and self._walk_makes(changed[0], base[changed[0]], flat[changed[0]])
            )
        ):
            return None
        return self._fitted(flat)

    def _whole_numbers(self, index: int) -> list[int]:
        """The whole numbers above zero that the knob at flat coordinate
        ``index`` searches, in ascending order."""
        values = self.config_gen.flat_spec[index].search_values(limit=4096)
        return sorted(v for v in values or () if type(v) is int and v > 0)

    def _sizes(self, axis: _Axis) -> list[int]:
        """The sizes that the knob of ``axis`` searches, in ascending order;
        none for a loop that no config sizes."""
        return [] if axis.size is None else self._whole_numbers(axis.size)

    def _lane_reads(self, flat: FlatConfig, axis: _Axis) -> tuple[int | None, int]:
        """Where the lane loop of ``axis`` is read under ``flat``, and what
        it holds beside the axis's own elements: the coordinate of its
        width (None: none) and the factor a thread's share of ``axis`` is
        multiplied by. The axis's own width and 1, unless ``flat`` merges
        the loop with others (``LoopAxis.merged``): a thread of the merged
        loop walks its share of every one of them, so the factor is the
        product of the others' shares, and the width is the merged loop's.
        No width where ``flat`` does not say another loop's share (its
        thread count does not divide it): the lane loop is not known."""
        if axis.merged is None or flat[axis.merged] is not True:
            return axis.width, 1
        beside = 1
        for other in self._axes:
            if other is not axis and other.merged == axis.merged:
                asked = self._asked(flat, other)
                if asked is None or asked[0] % asked[1]:
                    return None, 1
                beside *= asked[0] // asked[1]
        return axis.merged_width, beside

    def _layout(self, whole: Sequence[_Axis], *, lanes: bool) -> FlatConfig | None:
        """The config the steps change (``_base``) with the loops that a
        config sizes laid out anew: each axis of ``whole`` whole in a block,
        every other one at the smallest size its knob searches, all of them
        on automatic threads. Whole is the largest size the knob searches
        within the loop's extent. A loop whose axis names no extent
        (``LoopAxis.extent`` 0) has no such bound: the largest size its knob
        searches stands for the whole loop.

        With ``lanes``, the last axis of ``whole`` is read in lanes: at the
        widest width its knob searches, on the thread count that leaves
        each thread that many elements. Where the knob searches no such
        count (the loop holds more elements than its most threads read at
        once), it is on the most threads whose share a width divides, read
        at the widest of those; where the knob searches no width above one,
        it stays on automatic threads. The lane loop is the one the layout
        leaves that axis (``_lane_reads``): in a config that merges the
        loop with others, the width is the merged loop's and a thread's
        elements are its share of every loop merged. Without ``lanes`` (the
        plain form) that axis holds as many elements as it has threads for
        instead: one element per thread, which needs no lane loop.

        A thread count or a width that the user pinned stays, and the
        layout is made around it. A pinned count of the axis read in lanes
        is the one count that axis can be on (an automatic one as the
        count it stands for), and its plain form holds an element for each
        of those threads; a pinned width is the one width its lane loop
        can be read at; a pinned count of another axis is left as it is.
        None where the layout is not to be asked for: it would change a
        size the user pinned, or set a knob to a value it does not search
        (a thread count without an automatic value)."""
        base = self._base()
        pinned = self.config_gen.overridden_flat_indices
        flat = _copy_flat(base)
        lane = whole[-1]
        elements = 0
        for axis in self._axes:
            sizes = self._sizes(axis)
            if axis.size is None or not sizes:
                continue
            size = sizes[0]
            if any(axis is other for other in whole):
                bound = axis.extent or sizes[-1]
                if axis is lane and not lanes:
                    # One element per thread: no more of them than the
                    # knob has threads for, or than the count it is
                    # pinned at.
                    held = flat[axis.threads]
                    count = axis.most_threads
                    if axis.threads in pinned and type(held) is int and held > 0:
                        count = held
                    bound = min(bound, count)
                size = max((v for v in sizes if v <= bound), default=size)
            flat[axis.size] = size
            if axis.threads not in pinned:
                flat[axis.threads] = 0
            if axis is lane:
                # (a size past the extent is the extent, as in ``_asked``)
                elements = min(size, axis.extent) if axis.extent else size
        width_at, beside = self._lane_reads(flat, lane)
        if lanes and width_at is not None:
            # The thread counts and the widths the layout can take: the
            # values the knobs search, or the one a knob is pinned at.
            counts = self._whole_numbers(lane.threads)
            if lane.threads in pinned:
                asked = self._asked(flat, lane)
                counts = [] if asked is None else [asked[1]]
            widths = self._whole_numbers(width_at)
            if width_at in pinned:
                held = flat[width_at]
                widths = [held] if type(held) is int else []
            # Those, with a width above one, that divide the lane loop into
            # whole vectors; of them, those that leave a thread one.
            fits = [
                (threads, width)
                for threads in counts
                for width in widths
                if width > 1
                and elements % threads == 0
                and (elements // threads * beside) % width == 0
            ]
            at_once = [
                (threads, width)
                for threads, width in fits
                if elements // threads * beside == width
            ]
            if fits:
                threads, width = (
                    max(at_once, key=operator.itemgetter(1, 0))
                    if at_once
                    else max(fits)
                )
                flat[width_at] = width
                if lane.threads not in pinned:
                    flat[lane.threads] = threads
        if any(
            index in pinned or not self._searches(index, new)
            for index, (old, new) in enumerate(zip(base, flat, strict=True))
            if not _same_search_value(old, new)
        ):
            return None
        return self._fitted(flat)

    def _run_layouts(self) -> None:
        """Time the loop layouts of a search that starts from no seed (no
        seed compiled and ran, ``_seed_ran``; ``_autotune``), and let them
        contest the incumbent together. Nothing chose the sizes and thread
        counts such a search starts from, and the walk gets from them to
        another layout one value of one knob at a time, which a small
        budget does not last for.

        One layout per loop axis that a config sizes: that axis whole in a
        block and read in lanes, every other one at its smallest size
        (``_layout``). With three such axes or more, one more: every sized
        axis but the first one the policy lists whole. (With two axes that
        is the second one's own layout, and with one there is none.) That
        layout takes the policy's first sized axis for the outermost loop:
        it is every loop inside the outermost one where the policy lists a
        kernel's loops from the outside in. The CuTe backend lists a
        kernel's axes by block id, which is the nesting order of nested
        ``hl.tile`` loops and the registration order where a kernel
        registers its block sizes itself (``hl.register_block_size``). For
        a kernel that registers an inner loop's block size first, the
        layout can hold the outermost loop whole and an inner one at its
        smallest size: one trial, and no wrong result. A kernel whose axes
        have no size has no layout.

        Where a layout is not to be had with lanes, its plain form is asked
        for in its place: the layout would change a knob the user pinned
        and the plain form does not (a size pinned at the plain form's; a
        pinned thread count or width stays in both, ``_layout``); the
        backend declined it; or it did not run, which is a config that
        is not valid or that came back without a candidate reading (a
        compile error, a timeout, a wrong result, one the user's filter
        dropped). A layout that ran is not asked for again, whatever it
        read, and neither is one that is the incumbent's own config.

        The layouts are counted like any other config, and one whose code
        was timed before is free (the layout the search starts from is the
        incumbent). No more of them are asked for at a time than the budget
        has room for, as for the seeds: a layout that the budget cut from a
        batch would come back as one that did not run. So a layout the
        budget leaves out is asked for in no form, unless a config that
        cost nothing (one the backend declined, one whose code was timed
        before) left it a trial; the plain forms come after the layouts
        with lanes. Nothing is asked for again once the time budget has
        run out: a batch leaves configs out then."""
        sized = [axis for axis in self._axes if self._sizes(axis)]
        wholes: list[Sequence[_Axis]] = [[axis] for axis in sized]
        if len(sized) >= 3:
            wholes.append(sized[1:])
        # Each config to ask for, with the one to ask for where it does not
        # run. (All of them are made from the config the steps change now:
        # the stage's one contest comes last.)
        before = self._timed
        queue: list[tuple[FlatConfig, FlatConfig | None]] = []
        for whole in wholes:
            flat = self._layout(whole, lanes=True)
            plain = self._layout(whole, lanes=False)
            if flat is not None:
                queue.append((flat, plain))
            elif plain is not None:
                queue.append((plain, None))
        timed: list[PopulationMember | None] = []
        while queue and not self._out_of_budget():
            room = self._budget - self._timed
            batch, queue = queue[:room], queue[room:]
            members = self._time([flat for flat, _plain in batch], "Layouts")
            timed.extend(members)
            queue.extend(
                (plain, None)
                for (_flat, plain), member in zip(batch, members, strict=True)
                if plain is not None
                and (member is None or not math.isfinite(self._first(member)))
            )
        self._layouts_timed = self._timed - before
        self._contest(timed)

    def _run_geometry(self) -> None:
        """Step each loop axis by a factor of two where the walk cannot
        (``_axis_step``), and follow a step while it wins. A pass takes each
        step of each axis once; the next pass takes the axes that won again,
        from where they are now, until none wins. All its runs together time
        at most ``geometry_trials`` configs and at most an eighth of the
        budget: that is the most this stage can push the stages after it
        past the budget, where a kernel's best config is sometimes found
        among the last few."""
        axes = self._axes
        while axes:
            won: list[_Axis] = []
            for size_step, thread_step in _AXIS_STEPS:
                for axis in axes:
                    while self._geometry_left > 0 and not self._out_of_budget():
                        flat = self._axis_step(axis, size_step, thread_step)
                        if flat is None:
                            break
                        before = self._timed
                        results = self._time([flat], "Geometry")
                        self._geometry_left -= self._timed - before
                        if not self._contest(results):
                            break
                        self._geometry_taken += 1
                        if all(axis is not other for other in won):
                            won.append(axis)
            axes = won

    def _visit_ordered(self, index: int) -> None:
        """Step an ordered knob to its neighbours while that helps."""
        values = self.config_gen.flat_spec[index].search_values(limit=4096)
        if values is None:
            return
        position = _position(values, self._base()[index])
        if position is None:
            return
        neighbours = [
            values[p] for p in (position + 1, position - 1) if 0 <= p < len(values)
        ]
        results = self._time([self._with(index, v) for v in neighbours], "Walk")
        if not self._contest(results):
            return
        # Keep going the way that helped. (A repair can leave the winner
        # with a value that is none of this knob's: nothing to follow then.)
        now = _position(values, self._base()[index])
        if now is None or now == position:
            return
        step = 1 if now > position else -1
        position = now
        while 0 <= position + step < len(values) and not self._out_of_budget():
            position += step
            flat = self._with(index, values[position])
            if not self._contest(self._time([flat], "Walk")):
                break

    def _visit_unordered(self, index: int) -> None:
        """Try the other values of an unordered knob; keep the fastest."""
        spec = self.config_gen.flat_spec[index]
        limit = (
            _LIST_VALUES_PER_VISIT
            if isinstance(spec, ListOf)
            else _UNORDERED_VALUES_PER_VISIT
        )
        values = coordinate_values(spec, self._base()[index], limit)
        self._contest(self._time([self._with(index, v) for v in values], "Walk"))

    def _walk(self, coordinates: Sequence[int], passes: int) -> None:
        """Visit the coordinates in order for up to ``passes`` passes, until
        one changes nothing or the budget ends."""
        for _ in range(passes):
            before = self._incumbent
            for index in coordinates:
                if self._out_of_budget():
                    return
                if _is_ordered(self.config_gen.flat_spec[index]):
                    self._visit_ordered(index)
                else:
                    self._visit_unordered(index)
            if self._incumbent is before:
                return

    def _move_target(self, move: HeuristicMove, index: int) -> object:
        """What ``move`` sets coordinate ``index`` to, or ``UNSET`` where it
        does not apply: the wrong kind of knob, a value the knob does not
        search here, or the value it has."""
        spec = self.config_gen.flat_spec[index]
        current = self._base()[index]
        value: object
        if move.fill is not UNSET:
            if not isinstance(spec, ListOf):
                return UNSET
            searched = spec.inner.search_values(limit=4096)
            if searched is not None and _position(searched, move.fill) is None:
                return UNSET
            value = [move.fill] * spec.length
        elif move.to is not UNSET:
            if isinstance(spec, ListOf):
                return UNSET
            searched = spec.search_values(limit=4096)
            if searched is not None and _position(searched, move.to) is None:
                return UNSET
            value = move.to
        else:
            values = spec.search_values(limit=4096)
            if values is None:
                return UNSET
            position = _position(values, current)
            if position is None or not 0 <= position + move.step < len(values):
                return UNSET
            value = values[position + move.step]
        return UNSET if _same_search_value(value, current) else value

    def _timed_flat(self, flat: FlatConfig) -> FlatConfig | None:
        """The config ``flat`` was timed as when the search asked for it:
        the one the backend settles it to or, where the batch that timed it
        left its member with another one (the user's
        ``autotune_config_filter`` can rewrite a config), that one. None
        where the search never asked for it: it knows the config as what a
        batch made of another one, and not what the filter makes of it."""
        _settled, config = self.config_gen.canonicalize_flat(flat)
        return self._timed_as.get(config)

    def _move_is_due(self, move: HeuristicMove) -> bool:
        """Whether the incumbent is short enough for a move that is limited
        to short kernels (``HeuristicMove.below_us``)."""
        if move.below_us is None:
            return True
        assert self._incumbent is not None
        return (
            self.performance_unit == "ms"
            and self._first(self._incumbent) * 1000.0 < move.below_us
        )

    def _apply_move(self, move: HeuristicMove) -> None:
        """Try one policy move on every coordinate of its key, and again
        while a step that is followed helps. A move that sets more knobs
        together with its own changes them all in one config. A kept move's
        config that is the incumbent's own code stays without a reading, and
        one that took the place as the member of another config with its
        code is the config the steps go on from as well."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        keys = (move.key, *move.together)
        while not self._out_of_budget() and self._move_is_due(move):
            changes = [
                (index, value)
                for index, (key, _position) in enumerate(identities)
                if key in keys
                and index not in overridden
                and (value := self._move_target(move, index)) is not UNSET
            ]
            if not move.together:
                flats = list(itertools.starmap(self._with, changes))
            elif any(identities[index][0] == move.key for index, _ in changes):
                joint = _copy_flat(self._base())
                for index, value in changes:
                    joint[index] = value
                flats = [self._fitted(joint)]
            else:
                flats = []
            if not flats:
                break
            members = self._time(flats, "Moves")
            won = self._contest(members, keep=move.keep)
            if move.keep:
                # A config that came back as the incumbent itself is its
                # kernel under another config: it generates the code the
                # incumbent was timed with, in a search that drops source
                # aliases. There is nothing to read, and the same code is no
                # slower, so it stays as it does at a tie: the incumbent
                # keeps its member and its readings, and the steps go on
                # from the move's config (``_base``), as it was timed (a
                # change that the backend repairs away, or the user's filter
                # rewrites away, leaves the incumbent's own config; a config
                # the search did not time in its own name changes nothing).
                # A config that came back as another member, the one that
                # holds the kernel it generates, and took the place as that
                # member is the new incumbent's kernel under another config
                # in the same way: the steps go on from it too, not from
                # the config that member was timed with.
                for flat, member in zip(flats, members, strict=True):
                    timed = (
                        self._timed_flat(flat) if member is self._incumbent else None
                    )
                    if timed is not None:
                        self._goes_on_from[id(member)] = timed
                        break
            if not won or not (move.step and move.follow):
                break

    def _reads_launch_gaps(self) -> bool:
        """Whether a candidate reading holds the gap between the candidate's
        launch and the kernel that runs before it in its sequence. It does
        where the search is timed behind a sequence's work
        (``benchmark_prelude.timed_behind``) in the ``flush`` regime
        (``autotune_prelude_regime``) and reads its candidates from the
        CUDA activity trace: behind such work a trace reading runs to the
        candidate's end from where the work's last kernel ends when it runs
        alone, its start plus its duration in the runs of the work that
        close the window (``benchmarking.KernelSequenceWork``). Where the
        sequence runs from a CUDA graph, the windows of such a search
        replay the work and the candidate from graphs, between CUDA events,
        and read what the candidate adds to the work's time: the gap is
        then the device's in a replay. It does not
        where the search kept CUDA events behind the same work (the trace
        read none of its first configs, or its worker cannot trace):
        between two events a config that closes the gap reads as the one
        that leaves it, and a trial of it is a trial lost. Nor does it in
        the ``cycle`` regime, where the worker reads every window from
        CUDA-graph replays of
        back-to-back cycles of the work and the candidate
        (``benchmark_prelude.time_sequence_cycles``), not from the trace,
        and the gap is that of launches made call by call. Nor does it in
        a search that is timed alone. (Work that launches no kernel has no
        last kernel: the trace reads the candidate's own span behind it,
        and a sequence move costs such a search a trial, as it does where
        the device finishes the work before the host queues the
        candidate.) Asked after the seeds: the first batch with a config
        that ran settled the timer (``_first_batch``)."""
        return (
            self._benchmark_prelude is not None
            and self.settings.autotune_prelude_regime == "flush"
            and self.traces_candidates
        )

    def _run_moves(self, *, lead_only: bool = False) -> None:
        """Try the policy's moves, each from the incumbent of its turn: the
        sequence moves where the search's readings hold the launch gap
        (``_reads_launch_gaps``), the lead moves, then its other moves.
        ``lead_only`` leaves the other moves out: that is what a search
        that starts from no seed tries ahead of its loop geometry
        (``_autotune``). The moves are tried again after that geometry, in
        every branch and in every window of a search that runs until it
        converges: a move whose config was timed before costs nothing then,
        and from an incumbent that changed since, it is another config."""
        moves = self.policy.lead_moves
        if self._reads_launch_gaps():
            moves = (*self.policy.sequence_moves, *moves)
        if not lead_only:
            moves = (*moves, *self.policy.moves)
        for move in moves:
            if self._out_of_budget():
                break
            self._apply_move(move)

    # -- other structures ------------------------------------------------------

    def _bundle_flat(self, values: Mapping[str, object]) -> FlatConfig | None:
        """The incumbent with a bundle's values (None if none applies)."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        flat = _copy_flat(self._base())
        changed = False
        for index, (key, position) in enumerate(identities):
            if key not in values or index in overridden:
                continue
            value = values[key]
            spec = self.config_gen.flat_spec[index]
            if isinstance(spec, ListOf):
                value = value if isinstance(value, list) else [value] * spec.length
            else:
                if isinstance(value, list) and position is not None:
                    # A per-block knob the bundle names for every block.
                    if position >= len(value):
                        continue
                    value = value[position]
                searched = spec.search_values(limit=4096)
                if searched is not None and _position(searched, value) is None:
                    continue
            if not _same_search_value(flat[index], value):
                flat[index] = value
                changed = True
        return self._fitted(flat) if changed else None

    def _branch(self, flat: FlatConfig) -> None:
        (start,) = self._time([flat], "Branch")
        if (
            start is not None
            and start is not self._incumbent
            and math.isfinite(self._first(start))
        ):
            self._branch_from(start)

    def _branch_from(self, start: PopulationMember) -> None:
        """Search from ``start`` as if it were the incumbent, with a budget of
        its own that is renewed while the branch still makes progress and
        has something left to try, then let its best config contest the
        incumbent. Its first lot starts with the policy's moves
        (``_run_moves``), the lead moves ahead of the others: from ``start``
        a move is another config than it was from the incumbent, so one
        that lost there costs every branch a trial of its lot again, ahead
        of the branch's walk."""
        holder = self._incumbent
        assert holder is not None
        saved = self._budget
        self._incumbent = start
        coordinates = self._coordinates(self.policy.geometry, rest=True)
        try:
            first_lot = True
            while self._timed < saved:
                before = self._first(self._incumbent)
                timed, started_from = self._timed, self._incumbent
                self._budget = min(saved, self._timed + self.branch_trials)
                if self._out_of_budget():
                    break
                if first_lot:
                    self._run_moves()
                    first_lot = False
                self._walk(coordinates, 1)
                if 1 - self._first(self._incumbent) / before < self.branch_progress:
                    break
                if self._timed == timed and self._incumbent is started_from:
                    # Nothing was left to try. (Where ``branch_progress``
                    # asks for no progress, a lot like it would follow.)
                    break
        finally:
            self._budget = saved
            challenger = self._incumbent
            self._incumbent = holder
        self._contest([challenger])

    def _run_branches(self) -> None:
        """Change each structure in turn and search around the result."""
        for bundle in self.policy.bundles:
            if self._out_of_budget():
                return
            flat = self._bundle_flat(bundle)
            if flat is not None:
                self._branch(flat)
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        for key in self.policy.branch_keys:
            for index, (name, _position) in enumerate(identities):
                if name != key or index in overridden:
                    continue
                spec = self.config_gen.flat_spec[index]
                if _is_ordered(spec):
                    continue
                current = self._base()[index]
                for value in coordinate_values(
                    spec, current, _UNORDERED_VALUES_PER_VISIT
                ):
                    if self._out_of_budget():
                        return
                    self._branch(self._with(index, value))

    def _run_leftover(self) -> None:
        """What the stages leave of the budget: first the seeds that were not
        timed, most different first, then random configs. A batch at a time,
        with a branch from the fastest of a batch if it reads near the
        incumbent: a structure none of the first seeds has may be the right
        one.

        The random configs end once half or more of the configs that a
        batch of them counted timed out (one in ``_TIMEOUT_PART``), after
        that batch's branch: of the configs the batch counted, which
        leaves out those timed before and those the backend declined at no
        cost, the ones the provider reports as "timeout", as the batch
        left them. That is a config whose compile, or compile and first
        call, outran the compile deadline, and one whose timing or
        accuracy check outran the worker's. Either costs its deadline, a
        minute where a timed config
        costs seconds, and the batches are drawn alike: on a kernel whose
        random configs mostly take that long, the rest of the budget would
        go the same way. That holds for the rest of the search, the later
        windows of one that runs until it converges included. Not in the
        search of a kernel of a process group: the ranks have to take the
        same steps, and a config that timed out on one rank is a peer's
        failure on the others, which a compile error is too."""
        batch = max(self.restart_batch, 1)
        group = self.kernel.env.process_group_name is not None
        # At most as many batches as could each time one config. A batch
        # with a config the backend declined at no cost is not one of them:
        # the configs behind it take its trial.
        batches = max(self._budget, 1)
        while batches > 0 and not self._out_of_budget():
            # (as in ``_run_seeds``: only as many seeds as the budget allows)
            take = min(batch, self._budget - self._timed)
            flats = list(itertools.islice(self._untimed_seeds, take))
            desc = "Seeds"
            if not flats:
                if self.restart_batch <= 0 or self._restarts_ended:
                    break
                flats = [self.config_gen.random_flat() for _ in range(batch)]
                desc = "Restarts"
            assert self._incumbent is not None
            uncounted = len(self._uncounted)
            timed = self._time(flats, desc)
            # (the batch's own tally: the branch below times batches too,
            # and a config of it can repair a member that timed out here)
            counted, timeouts = self._batch_counted, self._batch_timeouts
            if len(self._uncounted) == uncounted:
                batches -= 1
            drawn = [
                member
                for member in timed
                if member is not None and math.isfinite(self._first(member))
            ]
            if drawn:
                start = min(drawn, key=self._first)
                bar = self._first(self._incumbent) * self.restart_ratio
                if start is not self._incumbent and self._first(start) < bar:
                    self._branch_from(start)
            if (
                desc == "Restarts"
                and not group
                and timeouts
                and timeouts * _TIMEOUT_PART >= counted
            ):
                self._restarts_ended = True
                self.log(
                    f"Random configs end: {timeouts} of the {counted} configs "
                    "the last batch counted timed out"
                )

    def _run_stages(self, early: Sequence[int], every: Sequence[int]) -> None:
        """The stages after the seeds, each until it has nothing left to try
        or the budget ends."""
        self._run_moves()
        self._run_geometry()
        self._walk(early, 1)
        self._walk(every, self.passes)
        self._run_geometry()
        self._run_branches()
        self._run_leftover()

    # -- the search --------------------------------------------------------------

    def _standing(self, member: PopulationMember) -> bool:
        """Whether ``member`` still has readings to stand on. A re-timing
        that gave no reading (a worker that died, a trace window that could
        not be read) leaves the earlier ones: the provider keeps them on
        purpose. A hard failure does not: a sticky device error reads
        infinite, and a quarantined member has no finite reading left."""
        return math.isfinite(self._first(member)) and math.isfinite(member.perf)

    def _confirm(self) -> PopulationMember:
        """Read the fastest configs again, together, and return the fastest
        of those that were read. The incumbent keeps its place where no
        confirmation ran, and where its own readings went missing without a
        failure: it was decided by readings beside its challengers.

        The rounds are timing work that ``autotune_budget_seconds`` covers.
        The time budget is asked before each of them, by the question the
        stages ask about it (``_autotune_budget_exceeded_across_ranks``,
        the one in ``_out_of_budget``), and once it is spent no further
        round is read and the incumbent is returned, as the single-pass
        verification of the other searches returns their best there
        (``final_rebenchmark_best``, which asks the same question). The
        ranks of a process group gather their answers to it here, for
        every kernel (``_out_of_time_on_a_rank``): they read each round
        together, and none of them reads one that another leaves out. A
        round that was read before the budget ran out confirms nothing by
        itself, but an incumbent that failed in it is not returned. A
        search that ended on its budget of timed configs still confirms:
        that budget counts candidates, and these are readings of configs
        it has timed."""
        incumbent = self._incumbent
        assert incumbent is not None
        ranked = sorted(filter(self._standing, self.population), key=self._first)
        finalists: list[PopulationMember] = []
        for member in [incumbent, *ranked]:
            if (
                self._standing(member)
                and all(member is not other for other in finalists)
                and len(finalists) < self.confirm_top
            ):
                finalists.append(member)
        rounds: list[list[float]] = []
        for _ in range(self.confirm_rounds):
            if self._out_of_time_on_a_rank():
                rounds = []
                break
            rounds.append(self._reread(finalists, "Confirming"))
        medians = (
            [statistics.median(column) for column in zip(*rounds, strict=True)]
            if rounds
            else [math.inf] * len(finalists)
        )
        # A finalist counts if it was read and its last re-timing did not
        # fail (a median of three can hide a failure in the last round).
        read = [
            (median, member)
            for median, member in zip(medians, finalists, strict=True)
            if math.isfinite(median) and self._standing(member)
        ]
        if self._standing(incumbent) and all(
            member is not incumbent for _median, member in read
        ):
            return incumbent
        if read:
            return min(read, key=operator.itemgetter(0))[1]
        # The incumbent failed and no finalist was read: the fastest config
        # that is still standing, if any.
        standing = sorted(filter(self._standing, self.population), key=self._first)
        if not standing:
            raise exc.NoConfigFound
        return standing[0]

    def _autotune(self) -> Config:
        converge = self.max_generations is not None
        self._budget = (
            max(self.max_generations or 0, 1) * self.convergence_window
            if converge
            else self.max_trials
        )
        self._timed = 0
        self._known = ConfigCache()
        self._timed_as = ConfigCache()
        self._uncounted = {}
        self._declined_limit = self._budget
        self._declined_seen = 0
        self._incumbent = None
        self._lost = set()
        self._slower = set()
        self._replaced_by = {}
        self._goes_on_from = {}
        self._begun = False
        self._timer_settled = False
        self._read_together = []
        self._recovery = None
        self._first_error = None
        self._seed_ran = False
        self._batch_counted = self._batch_timeouts = self._batch_attempted = 0
        self._restarts_ended = False
        self.stopped_because = ""
        self.population = []
        self._compiler_seeds = [
            flat for flat, _config in self.config_gen.seed_flat_config_pairs()
        ]
        self._axes = self._loop_axes()
        geometry_cap = min(self.geometry_trials, self._budget // _GEOMETRY_BUDGET_PART)
        self._geometry_left = geometry_cap
        self._geometry_taken = 0
        self._layouts_timed = 0
        budget = (
            f"until convergence (at most {self._budget} timed configs)"
            if converge
            else f"max_trials={self._budget}"
        )
        self.log(
            f"Starting HeuristicSearch {budget}, seed_trials={self.seed_trials}, "
            f"{len(self.policy.lead_moves)} lead and {len(self.policy.moves)} "
            "other policy moves, "
            f"{len(self._compiler_seeds)} compiler seeds"
        )
        self._run_seeds()
        assert self._incumbent is not None
        # (latest readings, for the log: re-timings where the seeds had one)
        seeds_best = self._incumbent.perf
        early = self._coordinates(self.policy.walk_first)
        every = self._coordinates(self.policy.walk_first, rest=True)
        # A search that runs until it converges goes on window by window of
        # timed configs: after each one the incumbent has to be faster, by
        # ``convergence_progress``, than the incumbent the window started
        # from. The stages start over in each window; what they tried
        # before costs nothing again.
        cap = self._budget
        rounds = 0
        while True:
            rounds += 1
            checkpoint = self._incumbent
            before = self._timed
            if converge:
                self._budget = min(cap, self._timed + self.convergence_window)
            if rounds == 1 and not self._seed_ran:
                # The search starts from no seed (the kernel has none, or
                # none of them ran), so nothing chose the loop geometry or
                # structure of its incumbent: those first, then the other
                # structures while most of the budget is left.
                # The geometry starts with the loop layouts, which are
                # further from the incumbent than the walk gets in a small
                # budget. Ahead of all that the moves that lead every
                # search (``_run_moves``): the geometry can take a small
                # budget whole, and a kernel that needs one of those moves
                # would end without it.
                self._run_moves(lead_only=True)
                self._run_layouts()
                self._walk(self._coordinates(self.policy.geometry), 1)
                self._run_geometry()
                self._walk(self._coordinates(self.policy.loop_structure), 1)
                self._run_branches()
            self._run_stages(early, every)
            self._budget = cap
            if not converge or self._out_of_budget():
                break
            if self._timed == before or not self._gained_since(checkpoint):
                self.stopped_because = "converged"
                break
        if not self.stopped_because:
            self.stopped_because = (
                "budget"
                if self._timed >= self._budget
                else "time budget"
                if self._autotune_budget_exceeded()
                else "stages done"
            )
        best = self._confirm()
        # (a declined config that was counted is one of the timed configs)
        declined = (
            f" ({self._declined_seen} declined by the backend, "
            f"{len(self._uncounted)} of them not counted)"
            if self._declined_seen
            else ""
        )
        geometry = (
            f", {geometry_cap - self._geometry_left} of them geometry "
            f"steps ({self._geometry_taken} taken)"
            if self._axes
            else ""
        )
        # (the layouts of a search that started from no seed)
        layouts = (
            f", {self._layouts_timed} of them loop layouts"
            if self._axes and not self._seed_ran
            else ""
        )
        self.log(
            f"HeuristicSearch stops ({self.stopped_because}) after {self._timed} "
            f"timed configs{declined} in {rounds} round(s){layouts}{geometry}: "
            f"best seed {self.format_performance(seeds_best)}, selected "
            f"{self.format_performance(best.perf)}"
        )
        self.population = [best, *[m for m in self.population if m is not best]]
        self._selected_member = best
        return best.config
