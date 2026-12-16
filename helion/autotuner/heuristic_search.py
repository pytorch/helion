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
   :class:`HeuristicPolicy` lists, most promising first (set a switch, move an
   ordered knob one value and on while that helps, fill a per-site list).
3. **Walk.** Coordinate descent over the other knobs, the ones the policy names
   first; knobs it says to leave as the seed has them are not walked.
4. **Branches.** A structure switch changed alone is usually a loss, because
   the loop geometry that suits the other structure is another. Each one is
   changed in turn and the geometry around the result searched before the
   branch's best config is compared with the incumbent.
5. **Leftover.** What is left of the budget goes to the seeds that were not
   timed, then to random configs, with a branch from any that reads near the
   incumbent.

Every step is decided by reading candidate and incumbent again, together: a
config's candidate reading and its re-timings are not on one scale (the
re-timing's longer, interleaved windows read a kernel of a few hundred
microseconds some 10-20% slower), and two candidate windows of one config can
differ by more than the steps a search takes.

The budget counts the configs that were compiled and timed (or failed in the
attempt). A config whose generated code was already timed is that code's
candidate again: it costs nothing and is not counted. So is a config the
user's filter dropped.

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

from .. import exc
from ..runtime.config import _config_value_key
from ..runtime.config_cache import ConfigCache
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
# The results that cost a compile or a timing: what the budget counts.
_COUNTED_STATUSES = frozenset(
    {"ok", "error", "timeout", "peer_compilation_fail", "accuracy_error"}
)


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
    """Seeds, policy moves, a walk, branches and what is left on the other
    seeds and random configs, within a budget of timed configs or until the
    stages stop paying (module docstring)."""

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
        self._incumbent: PopulationMember | None = None
        # (incumbent, candidate) pairs read together that the incumbent won,
        # and the member that took each replaced incumbent's place.
        self._lost: set[tuple[int, int]] = set()
        self._replaced_by: dict[int, PopulationMember] = {}
        self._timer_settled = False
        self._compiler_seeds: list[FlatConfig] = []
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
            "heuristic_version": 1,
            "max_trials": self.max_trials,
            "max_generations": self.max_generations,
            "seed_trials": self.seed_trials,
            "passes": self.passes,
            "branch_trials": self.branch_trials,
            "branch_progress": self.branch_progress,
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

    def _time(
        self, flats: Sequence[FlatConfig], desc: str
    ) -> list[PopulationMember | None]:
        """Time the configs the budget allows: a member per flat config,
        None for an invalid one, one that was not attempted or one the
        budget left out. A config asked for before gives the member it was
        timed as, and one that generates code already timed the member that
        holds that code, both at no cost. The first configs timed are the
        search's first batch (``_first_batch``); a call without configs
        before that runs the first batch's recovery alone."""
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
            fresh.append((position, member, member.config))
        budget_left = max(self._budget - self._timed, 0)
        fresh = fresh[:budget_left]
        if not fresh and (self._timer_settled or flats):
            # Nothing to time. (Only the call without configs starts the
            # first batch's recovery: ``_run_seeds`` makes it once every
            # seed was considered and none was a valid config.)
            return results
        members = [member for _, member, _ in fresh]
        if not self._timer_settled:
            self._timer_settled = True
            kept = self._first_batch(members, budget_left)
        else:
            kept = self.benchmark_population(
                members, desc=desc, raise_if_no_viable_config=False
            )
        asked = {id(member): (position, config) for position, member, config in fresh}
        resolved: dict[int, PopulationMember] = {}
        for member in kept:
            if not member.perfs:
                member.perfs.append(math.inf)
            if member.status in _COUNTED_STATUSES:
                self._timed += 1
            # A config that repeats code already timed is that code's
            # candidate: the member that holds the kernel stands for it.
            holder = self._kernel_holder(member, kept)
            resolved[id(member)] = holder
            # The batch leaves each member with the config it settled on,
            # which a repair can make another than the one asked for: both
            # name the member from here on.
            self._known[member.config] = holder
            if id(member) in asked:
                position, config = asked[id(member)]
                self._known[config] = holder
                results[position] = holder
            if all(holder is not other for other in self.population):
                self.population.append(holder)
        for position, member in repeats:
            if id(member) in resolved:
                results[position] = resolved[id(member)]
        return results

    def _first_batch(
        self, members: list[PopulationMember], budget_left: int
    ) -> list[PopulationMember]:
        """Time the first batch, whose readings choose the timer of the
        candidates (``benchmark_initial_population`` does the same for the
        other searches), and recover where none of it compiled and ran: with
        the config the kernel runs with untuned, then with random configs,
        within the budget. So the search returns nothing slower than no
        tuning at all where that config runs; the compile error is raised
        only when nothing ran. Members that were never attempted, or that
        the settled timer cannot read, are not returned."""

        def ran(batch: Sequence[PopulationMember]) -> bool:
            return any(m.perfs and math.isfinite(m.perf) for m in batch)

        def time_batch(batch: list[PopulationMember], desc: str) -> None:
            self._benchmark_initial_batch(
                batch, desc=desc, raise_if_no_viable_config=False, visited=None
            )

        tried: list[PopulationMember] = []
        error: Exception | None = None
        if members:
            time_batch(members, "Initial population")
            tried.extend(members)
            error = self.benchmark_provider.take_no_viable_config_error()
        if not ran(tried):
            seen: ConfigCache[bool] = ConfigCache((m.config, True) for m in tried)

            def untuned(room: int) -> list[FlatConfig]:
                return [self._untuned_flat()]

            def random_configs(room: int) -> list[FlatConfig]:
                # Unique valid draws, within a bounded number of attempts
                # (the helper lists the configs it was given first).
                wanted = min(max(self.restart_batch, 1), room)
                return self._pad_initial_population_with_unique_random(
                    [member.flat_values for member in tried],
                    len(tried) + wanted,
                    keep_every_draw=True,
                )

            for desc, flats in (
                ("Untuned config", untuned),
                ("Random fallback population", random_configs),
            ):
                # (a config the user's filter dropped cost nothing)
                room = budget_left - sum(
                    member.status in _COUNTED_STATUSES for member in tried
                )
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
                if not batch:
                    continue
                time_batch(batch, desc)
                tried.extend(batch)
                error = self.benchmark_provider.take_no_viable_config_error() or error
                if ran(batch):
                    break
            if not ran(tried) and error is not None:
                raise error
        if tried:
            self._settle_candidate_timer(tried, None)
        return tried

    def _contest(self, candidates: Sequence[PopulationMember | None]) -> bool:
        """Read the candidates that read near the incumbent again beside it;
        the fastest takes its place if it is faster by the tolerance."""
        holder = self._incumbent
        assert holder is not None
        # A candidate that took this incumbent's place before takes it again
        # (a search that runs until it converges starts its stages over).
        successor = self._replaced_by.get(id(holder))
        if successor is not None and any(successor is member for member in candidates):
            self._incumbent = successor
            return True
        slack = 0.0 if self.traces_candidates else self.contest_slack_events
        bar = self._first(holder) * (1 + slack - self.tolerance)
        near: list[PopulationMember] = []
        for member in candidates:
            if (
                member is not None
                and member is not holder
                and all(member is not other for other in near)
                and (id(holder), id(member)) not in self._lost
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
        if readings[fastest] < held * (1 - self.tolerance):
            winner = near[fastest]
            self._incumbent = winner
            self._replaced_by[id(holder)] = winner
            # The config it replaced does not challenge it again: two configs
            # that read within the noise of each other would trade places
            # for as long as the search runs.
            self._lost.add((id(winner), id(holder)))
            return True
        # Read beside this incumbent once: a later round that proposes them
        # again reads nothing. (A candidate without a reading was not
        # compared, unless it failed.)
        self._lost.update(
            (id(holder), id(member))
            for member, reading in zip(near, readings, strict=True)
            if math.isfinite(reading) or not self._standing(member)
        )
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

    def _with(self, index: int, value: object) -> FlatConfig:
        assert self._incumbent is not None
        flat = _copy_flat(self._incumbent.flat_values)
        flat[index] = value
        return flat

    def _visit_ordered(self, index: int) -> None:
        """Step an ordered knob to its neighbours while that helps."""
        values = self.config_gen.flat_spec[index].search_values(limit=4096)
        assert self._incumbent is not None
        if values is None:
            return
        position = _position(values, self._incumbent.flat_values[index])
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
        now = _position(values, self._incumbent.flat_values[index])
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
        assert self._incumbent is not None
        spec = self.config_gen.flat_spec[index]
        limit = (
            _LIST_VALUES_PER_VISIT
            if isinstance(spec, ListOf)
            else _UNORDERED_VALUES_PER_VISIT
        )
        values = coordinate_values(spec, self._incumbent.flat_values[index], limit)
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
        assert self._incumbent is not None
        spec = self.config_gen.flat_spec[index]
        current = self._incumbent.flat_values[index]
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

    def _apply_move(self, move: HeuristicMove) -> None:
        """Try one policy move on every coordinate of its key, and again
        while a step that is followed helps."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        while not self._out_of_budget():
            flats = []
            for index, (key, _position) in enumerate(identities):
                if key != move.key or index in overridden:
                    continue
                value = self._move_target(move, index)
                if value is not UNSET:
                    flats.append(self._with(index, value))
            if not flats or not self._contest(self._time(flats, "Moves")):
                break
            if not (move.step and move.follow):
                break

    def _run_moves(self) -> None:
        for move in self.policy.moves:
            if self._out_of_budget():
                break
            self._apply_move(move)

    # -- other structures ------------------------------------------------------

    def _bundle_flat(self, values: Mapping[str, object]) -> FlatConfig | None:
        """The incumbent with a bundle's values (None if none applies)."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        assert self._incumbent is not None
        flat = _copy_flat(self._incumbent.flat_values)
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
        return flat if changed else None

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
        its own that is renewed while the branch still makes progress, then
        let its best config contest the incumbent."""
        holder = self._incumbent
        assert holder is not None
        saved = self._budget
        self._incumbent = start
        coordinates = self._coordinates(self.policy.geometry, rest=True)
        try:
            first_lot = True
            while self._timed < saved:
                before = self._first(self._incumbent)
                self._budget = min(saved, self._timed + self.branch_trials)
                if self._out_of_budget():
                    break
                if first_lot:
                    self._run_moves()
                    first_lot = False
                self._walk(coordinates, 1)
                if 1 - self._first(self._incumbent) / before < self.branch_progress:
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
                assert self._incumbent is not None
                current = self._incumbent.flat_values[index]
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
        # At most as many batches as could each time one config.
        for _ in range(max(self._budget, 1)):
            if self._out_of_budget():
                break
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
            drawn = [
                member
                for member in self._time(flats, desc)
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
        self._walk(early, 1)
        self._walk(every, self.passes)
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
        self._incumbent = None
        self._lost = set()
        self._replaced_by = {}
        self._timer_settled = False
        self.stopped_because = ""
        self.population = []
        self._compiler_seeds = [
            flat for flat, _config in self.config_gen.seed_flat_config_pairs()
        ]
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
        self.log(
            f"HeuristicSearch stops ({self.stopped_because}) after {self._timed} "
            f"timed configs in {rounds} round(s): best seed "
            f"{self.format_performance(seeds_best)}, selected "
            f"{self.format_performance(best.perf)}"
        )
        self.population = [best, *[m for m in self.population if m is not best]]
        self._selected_member = best
        return best.config
