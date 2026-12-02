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
   costs time. The moves a policy lists for a search whose readings hold
   the launch gap behind the kernel before the candidate
   (``HeuristicPolicy.sequence_moves``) go ahead of the others in such a
   search (``_reads_launch_gaps``).
3. **Geometry.** Steps of the loops the policy says a config lays out on
   threads (:class:`LoopAxis`), which no change of one knob makes: a loop's
   size and its thread count together, a lane loop together with the width it
   is read at and, on a kernel without seeds, a thread count away from
   automatic (``_run_geometry``).
4. **Walk.** Coordinate descent over the other knobs, the ones the policy names
   first; knobs it says to leave as the seed has them are not walked. Then
   the geometry steps again, from the config the walk tuned.
5. **Branches.** A structure switch changed alone is usually a loss, because
   the loop geometry that suits the other structure is another. Each one is
   changed in turn and the geometry around the result searched before the
   branch's best config is compared with the incumbent.
6. **Leftover.** What is left of the budget goes to the seeds that were not
   timed, then to random configs, with a branch from any that reads near the
   incumbent.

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

``max_trials`` is the budget. With ``max_generations`` the search runs until
it converges instead: a generation is a window of ``convergence_window`` timed
configs, of the seeds first and of the stages after them, and the search goes
on for as long as a generation makes the incumbent faster by
``convergence_progress`` (the incumbent before and after it, read together),
at most ``max_generations`` of them. The first generation of seeds has
nothing to be compared with, so two are always timed where the cap allows:
every seed of a kernel that has no more than that.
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
                configs. 0 disables the random configs.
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
                knob's other values.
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
        self._timer_settled = False
        self._compiler_seeds: list[FlatConfig] = []
        # The policy's loop axes, what the geometry stage may still time and
        # how many of its steps the search took.
        self._axes: list[_Axis] = []
        self._geometry_left = 0
        self._geometry_taken = 0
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
        assert profile.heuristic_search is not None
        return {
            **dataclasses.asdict(profile.heuristic_search),
            **super().get_kwargs_from_profile(profile, settings),
        }

    def _algorithm_cache_policy(self) -> dict[str, object]:
        return {
            # 2: configs the backend declined are not counted.
            "heuristic_version": 2,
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
        # The time budget's answer is agreed across the ranks of a process
        # group, as in the other searches' loops: every rank takes the same
        # steps, so every rank asks at the same points.
        return (
            self._timed >= self._budget or self._autotune_budget_exceeded_across_ranks()
        )

    def _note_declined(self, members: Sequence[PopulationMember]) -> None:
        """Of ``members``, the batch just timed, those whose config the
        backend declined when it generated the code are not counted
        (``_counted``), ``_declined_limit`` of them over the search. Each
        attempt is one of them, whichever config it was asked as: a user's
        filter can give many candidates the one config the backend declines,
        and its code is generated for each that the batch attempted."""
        declined = ConfigSet(self.benchmark_provider.batch_declined_configs)
        if not declined:
            return
        for member in members:
            if member.status == "error" and member.config in declined:
                self._declined_seen += 1
                if len(self._uncounted) < self._declined_limit:
                    self._uncounted[id(member)] = member

    def _counted(self, member: PopulationMember) -> bool:
        """Whether ``member`` cost a compile or a timing, which is what the
        budget counts. A config the backend declined cost neither."""
        return member.status in _COUNTED_STATUSES and id(member) not in self._uncounted

    def _time(
        self, flats: Sequence[FlatConfig], desc: str
    ) -> list[PopulationMember | None]:
        """Time the configs the budget allows: a member per flat config,
        None for an invalid one, one that was not attempted or one the
        budget left out. A config asked for before gives the member it was
        timed as, and one that generates code already timed the member that
        holds that code, both at no cost. The budget cuts the batch before
        it is timed: a config it left out is not attempted in the place of
        one the backend declined at no cost, unless the caller asks again
        (the seeds do). The first configs timed are the search's first batch
        (``_first_batch``); a call without configs before that runs the
        first batch's recovery alone."""
        results: list[PopulationMember | None] = [None] * len(flats)
        fresh: list[tuple[int, PopulationMember, Config]] = []
        in_batch: ConfigCache[PopulationMember] = ConfigCache()
        repeats: list[tuple[int, PopulationMember]] = []
        for position, flat in enumerate(flats):
            member = self.make_unbenchmarked(_copy_flat(flat))
            if member is None:
                continue
            known = self._known.get(member.config)
            if known is not None:
                results[position] = known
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
        if not fresh and (self._timer_settled or flats):
            # Nothing to time. (Only the call without configs starts the
            # first batch's recovery: ``_run_seeds`` makes it once every
            # seed was considered and none was a valid config.)
            return results
        members = [member for _, member, _ in fresh]
        # The config each member is asked for and where its result goes (the
        # first batch asks for more configs than ``flats``: its recovery's).
        asked: dict[int, tuple[int | None, Config]] = {
            id(member): (position, config) for position, member, config in fresh
        }
        if not self._timer_settled:
            self._timer_settled = True
            kept = self._first_batch(members, budget_left, asked)
        else:
            kept = self.benchmark_population(
                members, desc=desc, raise_if_no_viable_config=False
            )
            self._note_declined(kept)
        resolved: dict[int, PopulationMember] = {}
        for member in kept:
            if not member.perfs:
                member.perfs.append(math.inf)
            if self._counted(member):
                self._timed += 1
            # A config that repeats code already timed is that code's
            # candidate: the member that holds the kernel stands for it.
            holder = self._kernel_holder(member, kept)
            resolved[id(member)] = holder
            # The config asked for names the member from here on, and the
            # search remembers what it was timed as. The config the batch
            # left the member with, which the user's filter can make another
            # than the one asked for, names it too where the search does not
            # know that config yet. That is an inference (the filter never
            # saw that config as a request): what the search timed in a
            # config's own name stands, and only that moves the config a
            # kept move goes on from (``_timed_flat``).
            if id(member) in asked:
                position, config = asked[id(member)]
                self._known[config] = holder
                self._timed_as[config] = member.flat_values
                if position is not None:
                    results[position] = holder
            if member.config not in self._known:
                self._known[member.config] = holder
            if all(holder is not other for other in self.population):
                self.population.append(holder)
        for position, member in repeats:
            if id(member) in resolved:
                results[position] = resolved[id(member)]
        return results

    def _first_batch(
        self,
        members: list[PopulationMember],
        budget_left: int,
        asked: dict[int, tuple[int | None, Config]],
    ) -> list[PopulationMember]:
        """Time the first batch, whose readings choose the timer of the
        candidates (``benchmark_initial_population`` does the same for the
        other searches), and recover where none of it compiled and ran: with
        the config the kernel runs with untuned, then with random configs,
        within the budget. So the search returns nothing slower than no
        tuning at all where that config runs; the compile error is raised
        only when nothing ran. Members that were never attempted, or that
        the settled timer cannot read, are not returned. The configs the
        recovery asks for join ``asked`` (``_time``)."""

        def ran(batch: Sequence[PopulationMember]) -> bool:
            return any(m.perfs and math.isfinite(m.perf) for m in batch)

        def time_batch(batch: list[PopulationMember], desc: str) -> None:
            self._benchmark_initial_batch(
                batch, desc=desc, raise_if_no_viable_config=False, visited=None
            )
            self._note_declined(batch)

        tried: list[PopulationMember] = []
        error: Exception | None = None
        if members:
            time_batch(members, "Initial population")
            tried.extend(members)
            error = self.benchmark_provider.take_no_viable_config_error()
        if not ran(tried):
            # The configs that were tried, as they were asked for and as
            # they were timed, which the user's filter can make another
            # config: the recovery asks for neither again. (A seed the batch
            # never attempted is none of them: the untuned config may be
            # one.)
            seen: ConfigCache[bool] = ConfigCache()
            for member in tried:
                seen[asked[id(member)][1]] = True
                seen[member.config] = True

            def untuned(room: int) -> list[FlatConfig]:
                return [self._untuned_flat()]

            def random_configs(room: int) -> list[FlatConfig]:
                # Unique valid draws, within a bounded number of attempts
                # (the helper lists the configs it was given first).
                wanted = min(max(self.restart_batch, 1), room)
                known = [self.config_gen.flatten(config) for config in seen]
                return self._pad_initial_population_with_unique_random(
                    known, len(known) + wanted, keep_every_draw=True
                )

            for desc, flats in (
                ("Untuned config", untuned),
                ("Random fallback population", random_configs),
            ):
                # (a config the user's filter dropped cost nothing, nor did
                # one the backend declined)
                room = budget_left - sum(map(self._counted, tried))
                batch: list[PopulationMember] = []
                for flat in flats(room) if room > 0 else []:
                    member = self.make_unbenchmarked(flat)
                    if (
                        member is not None
                        and len(batch) < room
                        and member.config not in seen
                    ):
                        seen[member.config] = True
                        batch.append(member)
                        asked[id(member)] = (
                            None,
                            _stored_config(member.config.config),
                        )
                if not batch:
                    continue
                time_batch(batch, desc)
                tried.extend(batch)
                for member in batch:
                    seen[member.config] = True
                error = self.benchmark_provider.take_no_viable_config_error() or error
                if ran(batch):
                    break
            if not ran(tried) and error is not None:
                raise error
        if tried:
            self._settle_candidate_timer(tried, None)
        return tried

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
        does not spend the search on them."""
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
        checkpoint: PopulationMember | None = None
        while True:
            window: list[PopulationMember | None] = []
            # A seed whose code was already timed is free: the next one
            # takes its place.
            while taken < count and not self._out_of_budget():
                # No more of them than can be timed: a seed taken here and
                # cut by the budget would never be attempted.
                room = min(allowance, self._budget) - self._timed
                if room <= 0:
                    break
                batch = list(itertools.islice(seeds, room))
                taken += len(batch)
                window.extend(self._time(batch, "Seeds"))
            if self._incumbent is None:
                if not self._timer_settled:
                    # No seed was a valid config: the first batch is its
                    # recovery.
                    self._time([], "Seeds")
                timed = [m for m in self.population if math.isfinite(self._first(m))]
                if not timed:
                    raise exc.NoConfigFound
                self._incumbent = min(timed, key=self._first)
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
        the step's. Another count replaces them only on a kernel without
        compiler seeds: there nothing chose them, and the walk's one step
        from automatic is a single thread; a seed's automatic count is the
        compiler's choice, and steps away from it did not pay. A lane loop
        that grows takes its width along where it was read at its full
        width; one that shrinks keeps a width that divides it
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
            if self._compiler_seeds:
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
        close the window (``benchmarking.KernelSequenceWork``). It does not
        where the search kept CUDA events behind the same work (the trace
        read none of its first configs, or its worker cannot trace):
        between two events a config that closes the gap reads as the one
        that leaves it, and a trial of it is a trial lost. Nor does it in
        the ``cycle`` regime, whichever timer the search settled on: there
        the worker reads every window from CUDA-graph replays of
        back-to-back cycles of the work and the candidate
        (``benchmark_prelude.time_sequence_cycles``), not from the trace,
        and the gap is that of launches made call by call. Nor does it in
        a search that is timed alone. (Work that launches no kernel has no
        last kernel: the trace reads the candidate's own span behind it,
        and a sequence move costs such a search a trial, as it does where
        the device finishes the work before the host queues the
        candidate.) Asked after the first batch, which settles the timer
        (``_first_batch``)."""
        return (
            self._benchmark_prelude is not None
            and self.settings.autotune_prelude_regime == "flush"
            and self.traces_candidates
        )

    def _run_moves(self) -> None:
        moves = self.policy.moves
        if self._reads_launch_gaps():
            moves = (*self.policy.sequence_moves, *moves)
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
        incumbent."""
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
        one."""
        batch = max(self.restart_batch, 1)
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
                if self.restart_batch <= 0:
                    break
                flats = [self.config_gen.random_flat() for _ in range(batch)]
                desc = "Restarts"
            assert self._incumbent is not None
            uncounted = len(self._uncounted)
            timed = self._time(flats, desc)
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
        failure: it was decided by readings beside its challengers."""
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
        rounds = [
            self._reread(finalists, "Confirming") for _ in range(self.confirm_rounds)
        ]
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
        self._timer_settled = False
        self.stopped_because = ""
        self.population = []
        self._compiler_seeds = [
            flat for flat, _config in self.config_gen.seed_flat_config_pairs()
        ]
        self._axes = self._loop_axes()
        geometry_cap = min(self.geometry_trials, self._budget // _GEOMETRY_BUDGET_PART)
        self._geometry_left = geometry_cap
        self._geometry_taken = 0
        budget = (
            f"until convergence (at most {self._budget} timed configs)"
            if converge
            else f"max_trials={self._budget}"
        )
        self.log(
            f"Starting HeuristicSearch {budget}, seed_trials={self.seed_trials}, "
            f"{len(self.policy.moves)} policy moves, "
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
            if rounds == 1 and not self._compiler_seeds:
                # Nothing chose the default's loop geometry or structure:
                # those first, then the other structures while most of the
                # budget is left.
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
        self.log(
            f"HeuristicSearch stops ({self.stopped_because}) after {self._timed} "
            f"timed configs{declined} in {rounds} round(s){geometry}: best seed "
            f"{self.format_performance(seeds_best)}, selected "
            f"{self.format_performance(best.perf)}"
        )
        self.population = [best, *[m for m in self.population if m is not best]]
        self._selected_member = best
        return best.config
