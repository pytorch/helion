"""Search classes of the autotune study, loaded by ``instrument.py --plugin``.

``register()`` adds them to ``helion.autotuner.search_algorithms``, so a job
selects one with ``HELION_AUTOTUNER``. Their inputs come from the environment:

``AUTOTUNE_STUDY_PLAN``
    A JSON file ``{"searches": [{"kernel": NAME, ...}, ...]}`` with one entry
    per search of the process, in the order the searches run.
``AUTOTUNE_STUDY_OUT``
    The directory the classes write their own records to
    (``<class>-<n>.json``, next to ``instrument.py``'s ``space-<n>.json``).

``OATSearch`` times every single-coordinate change of given base configs
(one-at-a-time sweeps): the sensitivity of a kernel to each knob around a
known config, which a search's own trials only sample.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import statistics
from typing import TYPE_CHECKING
from typing import Any

import helion
from helion import autotuner
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.base_search import performance
from helion.autotuner.config_fragment import BaseIntegerFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import PermutationFragment
from helion.autotuner.search_space_logger import canonical_config_id

if TYPE_CHECKING:
    from collections.abc import Sequence

    from helion.autotuner.config_fragment import ConfigSpecFragment
    from helion.autotuner.config_generation import FlatConfig
    from helion.runtime.config import Config

_ordinals = itertools.count()
# Most values of one coordinate a sweep times (a per-site list of 30 loads
# times 8 policies is cut to this many single-site changes).
MAX_VALUES_PER_COORDINATE = 96


def plan_entry(ordinal: int) -> dict[str, Any]:
    path = os.environ.get("AUTOTUNE_STUDY_PLAN")
    if not path:
        return {}
    searches = json.loads(Path(path).read_text())["searches"]
    return searches[ordinal] if ordinal < len(searches) else {}


def write_record(name: str, ordinal: int, record: dict[str, Any]) -> None:
    out = os.environ.get("AUTOTUNE_STUDY_OUT")
    if not out:
        return
    path = Path(out) / f"{name}-{ordinal:03d}.json"
    path.write_text(json.dumps(record, indent=1, default=repr))


def coordinate_values(spec: ConfigSpecFragment, current: object) -> list[object]:
    """Every other value of one flat coordinate (a per-site list: each uniform
    fill, then each single-site change)."""
    if isinstance(spec, ListOf):
        assert isinstance(current, list)
        inner = spec.inner.search_values(limit=64)
        if inner is None:
            return []
        values: list[object] = [[value] * spec.length for value in inner]
        if spec.length > 1:
            flips = [
                [*current[:site], value, *current[site + 1 :]]
                for site in range(spec.length)
                for value in inner
                if value != current[site]
            ]
            room = MAX_VALUES_PER_COORDINATE - len(values)
            if len(flips) > room:
                step = len(flips) / room
                flips = [flips[int(i * step)] for i in range(room)]
            values.extend(flips)
    elif isinstance(spec, PermutationFragment):
        assert isinstance(current, list)
        if spec.length <= 4:
            values = [list(p) for p in itertools.permutations(range(spec.length))]
        else:
            values = spec.pattern_neighbors(current)
    else:
        found = spec.search_values(limit=MAX_VALUES_PER_COORDINATE)
        values = list(found) if found is not None else spec.pattern_neighbors(current)
    unique: list[object] = []
    for value in values:
        if value != current and value not in unique:
            unique.append(value)
    return unique


class OATSearch(PopulationBasedSearch):
    """Times every single-coordinate change of the plan's base configs.

    The plan entry of a search names its bases (``{"bases": {NAME: config}}``).
    The config spec's default joins them as ``default`` when the entry says so
    (``"include_default": true``) or names no base that transfers.

    A config that several bases name is swept once, under the first of them;
    the record lists the other names as that base's ``aliases``, and the
    sweep answers for each of them (``analyze.oat_moves``).
    """

    def _algorithm_cache_policy(self) -> dict[str, object]:
        return {"oat_version": 1, "plan": os.environ.get("AUTOTUNE_STUDY_PLAN")}

    def _final_selection_enabled(self) -> bool:
        return False

    def _base_members(
        self, entry: dict[str, Any]
    ) -> tuple[list[tuple[str, PopulationMember]], dict[str, list[str]]]:
        """The bases to sweep, each config once under the first name it has,
        and per swept base the other names of its config."""
        bases: list[tuple[str, PopulationMember]] = []
        aliases: dict[str, list[str]] = {}
        candidates: list[tuple[str, FlatConfig]] = []
        for name, config in entry.get("bases", {}).items():
            pair = self.config_gen.transfer_seed(
                helion.Config.from_dict(config),
                log_func=self.log.warning,
                label=f"OAT base {name}",
            )
            if pair is not None:
                candidates.append((name, pair[0]))
        if entry.get("include_default", not candidates):
            candidates.append(("default", self.config_gen.default_flat()))
        for name, flat in candidates:
            member = self.make_unbenchmarked(flat)
            if member is None:
                continue
            same = next((n for n, m in bases if m.config == member.config), None)
            if same is None:
                bases.append((name, member))
                aliases[name] = []
            else:
                aliases[same].append(name)
        return bases, aliases

    def _autotune(self) -> Config:
        ordinal = next(_ordinals)
        entry = plan_entry(ordinal)
        identities = self.config_gen._flat_coordinate_identities()
        bases, aliases = self._base_members(entry)
        self.log(f"OATSearch: {len(bases)} base configs and their aliases: {aliases}")
        # The bases first: their readings choose the timer of the candidates.
        # A search that moves to the trace timer removes from the population
        # the bases the trace could not read: they are not swept, and a move
        # that reaches such a config is timed on the trace.
        self.population = [member for _, member in bases]
        self.benchmark_initial_population(self.population)
        read = {id(member) for member in self.population}
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "plan_kernel": entry.get("kernel"),
            "bases": [],
        }
        visited = {canonical_config_id(member.config) for member in self.population}
        for generation, (name, base) in enumerate(bases, 1):
            if id(base) not in read or not math.isfinite(base.perf):
                self.log.warning(f"OAT: base {name} has no reading; skipped")
                continue
            base_flat = list(base.flat_values)
            base_id = canonical_config_id(base.config)
            moves: list[dict[str, Any]] = []
            members: list[PopulationMember] = []
            for index, spec in enumerate(self.config_gen.flat_spec):
                key, sequence_index = identities[index]
                for value in coordinate_values(spec, base_flat[index]):
                    flat = [
                        list(item) if isinstance(item, list) else item
                        for item in base_flat
                    ]
                    flat[index] = value
                    move: dict[str, Any] = {
                        "flat_index": index,
                        "key": key,
                        "sequence_index": sequence_index,
                        "value": value,
                    }
                    moves.append(move)
                    member = self.make_unbenchmarked(flat)
                    if member is None:
                        move["outcome"] = "invalid"
                        continue
                    config_id = canonical_config_id(member.config)
                    move["config_id"] = config_id
                    if config_id == base_id:
                        move["outcome"] = "normalizes_to_base"
                    elif config_id in visited:
                        move["outcome"] = "repeat"
                    else:
                        move["outcome"] = "timed"
                        visited.add(config_id)
                        members.append(member)
            self.log(
                f"OAT base {name}: {len(moves)} moves, {len(members)} configs to time"
            )
            self.set_generation(generation)
            if members:
                self.benchmark_population(
                    members, desc=f"OAT {name}", raise_if_no_viable_config=False
                )
                self.population.extend(members)
            record["bases"].append(
                {
                    "name": name,
                    "aliases": aliases[name],
                    "config_id": base_id,
                    "config": base.config.config,
                    "moves": moves,
                }
            )
            write_record("oat", ordinal, record)
        # Two more readings of everything in contention, for the noise.
        for _ in range(2):
            self.rebenchmark_population(self.population, desc="OAT: reading again")
        write_record("oat", ordinal, record)
        return min(self.population, key=performance).config


# The policy of ``StagedSearch`` where ``AUTOTUNE_STUDY_POLICY`` (a JSON file)
# and the plan entry's ``policy`` do not say otherwise.
DEFAULT_POLICY: dict[str, Any] = {
    # Timed configs the search may spend (AUTOTUNE_STUDY_BUDGET overrides).
    "budget": 100,
    # How the compiler's seeds are ordered: "list" (as the compiler lists
    # them) or "diverse" (the first, then each time the seed that differs
    # from the ones already taken in the most knobs).
    "seed_order": "diverse",
    # Most timed configs spent on seeds (a fraction of the budget below 1).
    "seed_trials": 0.4,
    # Single changes tried first from the best seed, in order, each kept if
    # it helps: {"key": K, "to": V} sets a knob, {"key": K, "step": +1 or -1}
    # moves an ordered knob to its next or previous value (and on, while
    # that helps, with "follow"), {"key": K, "fill": V} sets every site of a
    # per-site list. A move applies to every coordinate of its key that it
    # changes; the ones that generate code already timed cost nothing.
    "moves": [],
    # Knob groups the coordinate descent walks, in order; "*" is every knob
    # no group names. A knob in no group is never moved.
    "tiers": [
        ["block_sizes", "num_threads", "reduction_loops", "cute_vector_widths"],
        ["*"],
    ],
    # Knobs that are never moved, whatever the tiers say.
    "skip": [],
    # A kernel the compiler has no seed for starts from the spec's default,
    # where the loop geometry is still to be found: these groups are walked
    # there before the moves (which assume a seed's geometry).
    "tiers_without_seeds": [
        ["block_sizes", "num_threads", "reduction_loops", "cute_vector_widths"],
        ["loop_orders", "flatten_loops"],
    ],
    # Structure knobs: a change of one of them alone is usually a loss,
    # because the loop geometry that suits the other structure is another.
    # With budget left after the walk, each is changed in turn and the
    # geometry around the changed config searched for up to branch_trials
    # timed configs before the result is compared with the incumbent.
    "branch_keys": [],
    # Whole structures to branch to: {"set": {knob: value, ...}}, the
    # values a branch starts with together.
    "bundles": [],
    # A branch gets this many timed configs, and as many again for as long
    # as the last lot made its best config faster by branch_progress.
    "branch_trials": 12,
    "branch_progress": 0.1,
    # What a branch searches: the policy's moves, then these knob groups.
    "branch_walk": [
        ["block_sizes", "num_threads", "reduction_loops", "cute_vector_widths"],
        ["*"],
    ],
    # With budget left after the branches, random configs: restart_batch of
    # them at a time, and a branch from the fastest of a batch if it reads
    # within restart_ratio of the incumbent. Where the seeds' structures
    # are all wrong for a kernel, a random config is sometimes nearer the
    # right one than any of them.
    "restart_batch": 0,
    "restart_ratio": 1.5,
    # Most values of one unordered knob tried per visit.
    "max_values": 8,
    # Within a group, the knobs the compiler's seeds disagree on most go
    # first ("seed_variance"), or the knobs go in the spec's order ("index").
    "order": "seed_variance",
    # A candidate is read again beside the incumbent, and takes its place
    # when that reading is faster by the tolerance, if its candidate reading
    # is within this fraction of the incumbent's. A search whose candidates
    # are read from the CUDA activity trace (short kernels) repeats its
    # readings to about 1%; one that times them with CUDA events reads a
    # config 5-10% off from one window to the next, so a candidate that
    # reads a little slower there may still be the faster one.
    "contest_slack_trace": 0.0,
    "contest_slack_events": 0.06,
    # Most candidates of one visit read again beside the incumbent.
    "contest_width": 3,
    # Passes over the tiers (a pass ends early when the budget does).
    "passes": 2,
    # A candidate takes the incumbent's place when, read again beside it,
    # it reads faster by this fraction. The fraction also comes off the
    # slack above: a candidate is read again when its candidate reading is
    # below (1 + slack - tolerance) times the incumbent's.
    "tolerance": 0.01,
    # The best configs by first reading that are read again at the end, and
    # how often; the fastest median is returned (with no round, the
    # incumbent).
    "confirm_top": 3,
    "confirm_rounds": 2,
}


def _is_ordered(spec: ConfigSpecFragment) -> bool:
    return isinstance(spec, (BaseIntegerFragment, NumThreadsFragment))


class StagedSearch(PopulationBasedSearch):
    """A search with a fixed number of timed configs (prototype).

    Seeds first, then coordinate descent from the best of them, knob group by
    knob group: an ordered knob (a block size, a thread count) by stepping to
    its neighbours while that helps, an unordered one by its other values.
    A config whose generated code was already timed costs nothing: the
    provider reports it deduplicated, and it is not counted against the
    budget. The plan entry's ``references`` (``{NAME: config}``) are timed
    outside the budget and read again beside the pick at the end, so the
    record compares them in one process.
    """

    _budget: int
    _timed: int
    _tolerance: float
    _known: dict[str, PopulationMember]
    _trajectory: list[dict[str, Any]]
    _incumbent: PopulationMember | None = None
    _timer_settled: bool = False
    _slack_trace: float = 0.0
    _slack_events: float = 0.06
    _contest_width: int = 3
    # The stage of the search that trajectory events are tagged with
    # ("seeds", "moves", "descend", "branch", "restart", "reference"). A
    # branch and a restart tag everything timed and contested for them,
    # under whichever phase name their moves and walks time it.
    _stage: str = "seeds"
    # Whether the incumbent is a branch's own (``_branch_from``): a contest
    # it loses there is no step of the search.
    _within_branch: bool = False

    def _algorithm_cache_policy(self) -> dict[str, object]:
        return {
            "staged_version": 0,
            "plan": os.environ.get("AUTOTUNE_STUDY_PLAN"),
            "policy": os.environ.get("AUTOTUNE_STUDY_POLICY"),
            "budget": os.environ.get("AUTOTUNE_STUDY_BUDGET"),
        }

    def _final_selection_enabled(self) -> bool:
        return False

    # -- bookkeeping -------------------------------------------------------

    def _first(self, member: PopulationMember) -> float:
        """A member's candidate reading. Later readings are re-timings in
        longer, interleaved windows, which read a kernel above about 64 us
        9-18% slower: the two are never compared."""
        own = member.perfs[member.timer_readings_from :] or member.perfs
        return own[0] if own and math.isfinite(own[0]) else math.inf

    def _reread(self, members: list[PopulationMember], desc: str) -> list[float]:
        """Re-time ``members`` together; each one's new reading (inf if none)."""
        before = [len(member.perfs) for member in members]
        self.rebenchmark(members, desc=desc, allow_single=True)
        return [
            member.perfs[-1]
            if len(member.perfs) > count and math.isfinite(member.perfs[-1])
            else math.inf
            for member, count in zip(members, before, strict=True)
        ]

    def _time(
        self,
        proposals: list[tuple[FlatConfig, dict[str, Any]]],
        phase: str,
        *,
        counted: bool = True,
    ) -> list[PopulationMember | None]:
        """Time the proposals the budget allows; a member per proposal, None
        for an invalid one, one the budget left out or one that timing the
        first batch removed (``benchmark_initial_population``)."""
        results: list[PopulationMember | None] = [None] * len(proposals)
        fresh: list[tuple[int, str, PopulationMember, dict[str, Any]]] = []
        for position, (flat, meta) in enumerate(proposals):
            member = self.make_unbenchmarked(
                [list(item) if isinstance(item, list) else item for item in flat]
            )
            if member is None:
                self._trajectory.append(
                    {
                        "phase": phase,
                        "stage": self._stage,
                        "outcome": "invalid",
                        **meta,
                    }
                )
                continue
            config_id = canonical_config_id(member.config)
            if config_id in self._known:
                results[position] = self._known[config_id]
                continue
            earlier = next((f for f in fresh if f[1] == config_id), None)
            if earlier is not None:
                results[position] = earlier[2]
                continue
            fresh.append((position, config_id, member, meta))
        if counted:
            fresh = fresh[: max(self._budget - self._timed, 0)]
        if not fresh:
            return results
        members = [member for _, _, member, _ in fresh]
        if not self._timer_settled:
            # The first batch's readings choose the timer of the candidates.
            # A search that moves to the trace timer removes from ``members``
            # the ones the trace could not read. They (and the proposals
            # that repeat them) stay unknown and uncounted, so a later
            # proposal of such a config is timed on the trace.
            self._timer_settled = True
            self.benchmark_initial_population(members)
            kept = {id(member) for member in members}
            removed = {id(item[2]) for item in fresh} - kept
            fresh = [item for item in fresh if id(item[2]) in kept]
            results = [None if id(m) in removed else m for m in results]
        else:
            self.benchmark_population(
                members, desc=phase, raise_if_no_viable_config=False
            )
        for position, config_id, member, meta in fresh:
            self._known[config_id] = member
            results[position] = member
            if not member.perfs:
                member.perfs.append(math.inf)
            timed = member.status != "deduplicated"
            if timed and counted:
                self._timed += 1
            if member not in self.population:
                self.population.append(member)
            self._trajectory.append(
                {
                    "phase": phase,
                    "stage": self._stage,
                    "outcome": member.status,
                    "config_id": config_id,
                    "perf_ms": (
                        self._first(member)
                        if math.isfinite(self._first(member))
                        else None
                    ),
                    "timed": self._timed,
                    "counted": counted,
                    **meta,
                }
            )
        return results

    def _contest(self, candidates: Sequence[PopulationMember | None]) -> bool:
        """Read the candidates that read near the incumbent again beside it;
        the fastest takes its place if it is faster by the tolerance.

        Candidate readings choose who is read again and nothing else: the
        longer, interleaved re-timing reads a kernel above about 64 us
        9-18% slower than its candidate window did, and two candidate
        windows of one config can differ by more than the steps a search
        takes.
        """
        assert self._incumbent is not None
        slack = self._slack_trace if self.traces_candidates else self._slack_events
        bar = self._first(self._incumbent) * (1 + slack - self._tolerance)
        near: list[PopulationMember] = []
        for member in candidates:
            if (
                member is not None
                and member is not self._incumbent
                and member not in near
                and self._first(member) < bar
            ):
                near.append(member)
        if not near:
            return False
        near = sorted(near, key=self._first)[: self._contest_width]
        held, *readings = self._reread([self._incumbent, *near], "contest")
        fastest = min(range(len(near)), key=lambda position: readings[position])
        self._trajectory.append(
            {
                "phase": "contest",
                "stage": self._stage,
                "within_branch": self._within_branch,
                "incumbent_ms": held if math.isfinite(held) else None,
                "candidates": [
                    {
                        "config_id": canonical_config_id(member.config),
                        "perf_ms": value if math.isfinite(value) else None,
                    }
                    for member, value in zip(near, readings, strict=True)
                ],
            }
        )
        if readings[fastest] < held * (1 - self._tolerance):
            self._incumbent = near[fastest]
            return True
        return False

    # -- phases ------------------------------------------------------------

    def _seed_flats(self, order: str) -> list[FlatConfig]:
        flats = [flat for flat, _config in self.config_gen.seed_flat_config_pairs()]
        if not flats:
            return [self.config_gen.default_flat()]
        # The config the kernel runs with untuned goes first where the
        # backend promoted a seed to it: that is the compiler's own pick.
        promoted = self.config_gen.transfer_seed(self.config_spec.default_config())
        if promoted is not None and promoted[0] in flats:
            flats.remove(promoted[0])
            flats.insert(0, promoted[0])
        if order == "list":
            return flats
        # Farthest first: each time the seed that differs most from the
        # nearest seed already taken, so the first few span the families.
        taken = [flats[0]]
        rest = flats[1:]
        while rest:

            def distance(flat: FlatConfig) -> int:
                return min(
                    sum(a != b for a, b in zip(flat, other, strict=True))
                    for other in taken
                )

            chosen = max(rest, key=distance)
            rest.remove(chosen)
            taken.append(chosen)
        return taken

    def _coordinates(
        self, policy: dict[str, Any], groups: list[list[str]]
    ) -> list[list[int]]:
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        named = {key for tier in groups for key in tier}
        seeds = [flat for flat, _config in self.config_gen.seed_flat_config_pairs()]

        def disagreement(index: int) -> int:
            return len({repr(flat[index]) for flat in seeds})

        tiers: list[list[int]] = []
        for tier in groups:
            indices = []
            for index, (key, _position) in enumerate(identities):
                if index in overridden or key in policy["skip"]:
                    continue
                if key in tier or ("*" in tier and key not in named):
                    indices.append(index)
            if policy["order"] == "seed_variance":
                indices.sort(key=lambda index: -disagreement(index))
            tiers.append(indices)
        return tiers

    def _visit_ordered(self, index: int) -> None:
        """Step an ordered knob to its neighbours while that helps."""
        spec = self.config_gen.flat_spec[index]
        values = spec.search_values(limit=4096)
        if values is None:
            return
        assert self._incumbent is not None
        key = self.config_gen._flat_coordinate_identities()[index]

        def proposal(value: object) -> tuple[FlatConfig, dict[str, Any]]:
            assert self._incumbent is not None
            flat = list(self._incumbent.flat_values)
            flat[index] = value
            return flat, {"key": key[0], "index": key[1], "value": value}

        current = self._incumbent.flat_values[index]
        if current not in values:
            return
        position = values.index(current)
        neighbours = [
            values[p] for p in (position + 1, position - 1) if 0 <= p < len(values)
        ]
        results = self._time([proposal(value) for value in neighbours], "descend")
        if not self._contest(results):
            return
        # Keep going the way that helped.
        now = values.index(self._incumbent.flat_values[index])
        step = 1 if now > position else -1
        position = now
        while 0 <= position + step < len(values) and self._timed < self._budget:
            position += step
            if not self._contest(self._time([proposal(values[position])], "descend")):
                break

    def _visit_unordered(self, index: int, policy: dict[str, Any]) -> None:
        """Try the other values of an unordered knob; keep the fastest."""
        spec = self.config_gen.flat_spec[index]
        assert self._incumbent is not None
        base = list(self._incumbent.flat_values)
        key = self.config_gen._flat_coordinate_identities()[index]
        values = coordinate_values(spec, base[index])[: policy["max_values"]]
        proposals = []
        for value in values:
            flat = [list(item) if isinstance(item, list) else item for item in base]
            flat[index] = value
            proposals.append((flat, {"key": key[0], "index": key[1], "value": value}))
        self._contest(self._time(proposals, "descend"))

    def _apply_move(self, move: dict[str, Any]) -> None:
        """Try one policy move on every coordinate of its key."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        assert self._incumbent is not None

        def target(index: int, steps: int) -> object | None:
            """The value the move gives coordinate ``index`` (None: no move)."""
            assert self._incumbent is not None
            spec = self.config_gen.flat_spec[index]
            current = self._incumbent.flat_values[index]
            if "fill" in move:
                if not isinstance(spec, ListOf):
                    return None
                value: object = [move["fill"]] * spec.length
            elif "to" in move:
                if isinstance(spec, ListOf):
                    return None
                value = move["to"]
            else:
                values = spec.search_values(limit=4096)
                if values is None or current not in values:
                    return None
                position = values.index(current) + steps
                if not 0 <= position < len(values):
                    return None
                value = values[position]
            return None if value == current else value

        def propose(steps: int) -> list[tuple[FlatConfig, dict[str, Any]]]:
            assert self._incumbent is not None
            proposals = []
            for index, (key, position) in enumerate(identities):
                if key != move["key"] or index in overridden:
                    continue
                value = target(index, steps)
                if value is None:
                    continue
                flat = [
                    list(item) if isinstance(item, list) else item
                    for item in self._incumbent.flat_values
                ]
                flat[index] = value
                proposals.append(
                    (flat, {"key": key, "index": position, "value": value})
                )
            return proposals

        steps = int(move.get("step", 0))
        while self._timed < self._budget:
            proposals = propose(steps)
            if not proposals:
                return
            if not self._contest(self._time(proposals, "moves")):
                return
            if not (steps and move.get("follow", True)):
                return

    def _walk(
        self, policy: dict[str, Any], groups: list[list[str]], passes: int
    ) -> None:
        """Visit the knobs of ``groups`` in order, for up to ``passes`` passes
        (until one changes nothing or the budget ends)."""
        tiers = self._coordinates(policy, groups)
        for _ in range(passes):
            before = self._incumbent
            for tier in tiers:
                for index in tier:
                    if self._timed >= self._budget:
                        return
                    if _is_ordered(self.config_gen.flat_spec[index]):
                        self._visit_ordered(index)
                    else:
                        self._visit_unordered(index, policy)
            if self._incumbent is before:
                return

    def _bundle_flat(self, values: dict[str, Any]) -> FlatConfig | None:
        """The incumbent with a bundle's values (None if none applies)."""
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        assert self._incumbent is not None
        flat = [
            list(item) if isinstance(item, list) else item
            for item in self._incumbent.flat_values
        ]
        changed = False
        for index, (key, position) in enumerate(identities):
            if key not in values or index in overridden:
                continue
            value = values[key]
            spec = self.config_gen.flat_spec[index]
            if isinstance(spec, ListOf):
                value = [value] * spec.length if not isinstance(value, list) else value
            elif isinstance(value, list) and position is not None:
                # A per-block knob the bundle names for every block.
                if position >= len(value):
                    continue
                value = value[position]
            if flat[index] != value:
                flat[index] = value
                changed = True
        return flat if changed else None

    def _branches(self, policy: dict[str, Any]) -> None:
        """Change each structure knob in turn and search around the result."""
        self._stage = "branch"
        for bundle in policy["bundles"]:
            if self._timed >= self._budget:
                return
            flat = self._bundle_flat(bundle["set"])
            if flat is not None:
                self._branch(policy, flat, {"bundle": bundle["set"]})
        identities = self.config_gen._flat_coordinate_identities()
        overridden = self.config_gen.overridden_flat_indices
        for key in policy["branch_keys"]:
            for index, (name, position) in enumerate(identities):
                if name != key or index in overridden:
                    continue
                spec = self.config_gen.flat_spec[index]
                if _is_ordered(spec):
                    continue
                assert self._incumbent is not None
                current = self._incumbent.flat_values[index]
                for value in coordinate_values(spec, current)[: policy["max_values"]]:
                    if self._timed >= self._budget:
                        return
                    assert self._incumbent is not None
                    flat = [
                        list(item) if isinstance(item, list) else item
                        for item in self._incumbent.flat_values
                    ]
                    flat[index] = value
                    self._branch(
                        policy, flat, {"key": key, "index": position, "value": value}
                    )

    def _branch(
        self, policy: dict[str, Any], flat: FlatConfig, meta: dict[str, Any]
    ) -> None:
        (start,) = self._time([(flat, meta)], "branch")
        if (
            start is None
            or start is self._incumbent
            or start.status == "deduplicated"
            or not math.isfinite(self._first(start))
        ):
            return
        self._branch_from(policy, start, meta)

    def _branch_from(
        self, policy: dict[str, Any], start: PopulationMember, meta: dict[str, Any]
    ) -> None:
        holder = self._incumbent
        assert holder is not None
        # Search from the changed config as if it were the incumbent, with
        # a budget of its own, then let its best config contest the holder.
        saved = self._budget
        self._incumbent = start
        self._within_branch = True
        try:
            first_lot = True
            while self._timed < saved:
                before = self._first(self._incumbent)
                self._budget = min(saved, self._timed + int(policy["branch_trials"]))
                if first_lot:
                    for move in policy["moves"]:
                        if self._timed >= self._budget:
                            break
                        self._apply_move(move)
                    first_lot = False
                self._walk(policy, policy["branch_walk"], 1)
                progress = 1 - self._first(self._incumbent) / before
                if progress < float(policy["branch_progress"]):
                    break
        finally:
            self._budget = saved
            challenger = self._incumbent
            self._incumbent = holder
            self._within_branch = False
        self._trajectory.append(
            {
                "phase": "branch_end",
                "stage": self._stage,
                **meta,
                "start_ms": self._first(start),
                "best_ms": self._first(challenger),
                "holder_ms": self._first(holder),
            }
        )
        self._contest([challenger])

    def _restarts(self, policy: dict[str, Any]) -> None:
        batch = int(policy["restart_batch"])
        self._stage = "restart"
        # At most as many rounds as could each time one config.
        for _ in range(self._budget if batch > 0 else 0):
            if self._timed >= self._budget:
                break
            assert self._incumbent is not None
            proposals = [
                (self.config_gen.random_flat(), {"random": True}) for _ in range(batch)
            ]
            drawn = [
                member
                for member in self._time(proposals, "restart")
                if member is not None and math.isfinite(self._first(member))
            ]
            if not drawn:
                continue
            start = min(drawn, key=self._first)
            bar = self._first(self._incumbent) * float(policy["restart_ratio"])
            if start is not self._incumbent and self._first(start) < bar:
                self._branch_from(policy, start, {"restart": True})

    def _autotune(self) -> Config:
        ordinal = next(_ordinals)
        entry = plan_entry(ordinal)
        policy = dict(DEFAULT_POLICY)
        if path := os.environ.get("AUTOTUNE_STUDY_POLICY"):
            policy.update(json.loads(Path(path).read_text()))
        policy.update(entry.get("policy", {}))
        self._budget = int(os.environ.get("AUTOTUNE_STUDY_BUDGET", policy["budget"]))
        self._timed = 0
        self._tolerance = float(policy["tolerance"])
        self._slack_trace = float(policy["contest_slack_trace"])
        self._slack_events = float(policy["contest_slack_events"])
        self._contest_width = int(policy["contest_width"])
        self._known = {}
        self._trajectory = []
        self._incumbent = None
        self._timer_settled = False
        self._stage = "seeds"
        self._within_branch = False
        self.population = []
        self.log(f"StagedSearch: budget {self._budget}, policy {policy}")

        # Seeds.
        seeds = self._seed_flats(policy["seed_order"])
        allowance = policy["seed_trials"]
        if allowance < 1:
            allowance = max(1, round(allowance * self._budget))
        allowance = min(int(allowance), self._budget)
        position = 0
        timed_seeds: list[PopulationMember] = []
        while position < len(seeds) and self._timed < allowance:
            batch = seeds[position : position + (allowance - self._timed)]
            position += len(batch)
            saved, self._budget = self._budget, allowance
            results = self._time([(flat, {"seed": True}) for flat in batch], "seeds")
            self._budget = saved
            timed_seeds.extend(m for m in results if m is not None)
        timed_seeds = [m for m in timed_seeds if math.isfinite(self._first(m))]
        if not timed_seeds:
            raise helion.exc.NoConfigFound
        self._incumbent = min(timed_seeds, key=self._first)
        self._contest(timed_seeds)
        seeds_best = self._incumbent

        # Without a seed, the loop geometry first, then the other
        # structures while most of the budget is left: nothing chose the
        # default's.
        if not self.config_gen.seed_flat_config_pairs():
            self._stage = "descend"
            self._walk(policy, policy["tiers_without_seeds"], 1)
            self._branches(policy)

        # The policy's moves, most promising first.
        self._stage = "moves"
        for move in policy["moves"]:
            if self._timed >= self._budget:
                break
            self._apply_move(move)

        # Coordinate descent, knob group by knob group.
        self._stage = "descend"
        self._walk(policy, policy["tiers"], int(policy["passes"]))

        # Other structures, each with a search of its own geometry.
        self._branches(policy)

        # What is left of the budget goes to random restarts.
        self._restarts(policy)

        # References, outside the budget.
        self._stage = "reference"
        references: dict[str, PopulationMember] = {}
        for name, config in entry.get("references", {}).items():
            pair = self.config_gen.transfer_seed(
                helion.Config.from_dict(config),
                log_func=self.log.warning,
                label=f"reference {name}",
            )
            if pair is None:
                continue
            (member,) = self._time(
                [(pair[0], {"reference": name})], "reference", counted=False
            )
            if member is not None and math.isfinite(member.perf):
                references[name] = member

        # Read the contenders again, interleaved, and return the fastest.
        ranked = sorted(
            (
                member
                for member in self._known.values()
                if math.isfinite(self._first(member))
                and member not in references.values()
            ),
            key=self._first,
        )
        contenders: list[PopulationMember] = []
        for member in [self._incumbent, *ranked]:
            if member not in contenders and len(contenders) < policy["confirm_top"]:
                contenders.append(member)
        # The references and the best seed are read beside the contenders,
        # for the record; only a contender is returned.
        finalists = list(contenders)
        for member in [*references.values(), seeds_best]:
            if member not in finalists:
                finalists.append(member)
        rounds = [
            self._reread(finalists, "confirming")
            for _ in range(int(policy["confirm_rounds"]))
        ]
        # Without a confirming round no finalist has a reading to rank by,
        # and the incumbent is returned.
        confirmed: dict[int, float] = {}
        if rounds:
            confirmed = {
                id(member): statistics.median(column)
                for member, column in zip(
                    finalists, zip(*rounds, strict=True), strict=True
                )
            }
        if rounds and any(math.isfinite(confirmed[id(m)]) for m in contenders):
            best = min(contenders, key=lambda member: confirmed[id(member)])
        else:
            best = self._incumbent

        def reading(member: PopulationMember) -> float | None:
            value = confirmed.get(id(member), math.inf)
            return value if math.isfinite(value) else None

        write_record(
            "staged",
            ordinal,
            {
                "ordinal": ordinal,
                "plan_kernel": entry.get("kernel"),
                "policy": policy,
                "budget": self._budget,
                "timed": self._timed,
                "tolerance": self._tolerance,
                "trajectory": self._trajectory,
                "seeds_best": {
                    "config_id": canonical_config_id(seeds_best.config),
                    "first": self._first(seeds_best),
                    "reading": reading(seeds_best),
                },
                "selected": {
                    "config_id": canonical_config_id(best.config),
                    "config": best.config.config,
                    "first": self._first(best),
                    "reading": reading(best),
                },
                "references": {
                    name: {
                        "config_id": canonical_config_id(member.config),
                        "first": self._first(member),
                        "reading": reading(member),
                    }
                    for name, member in references.items()
                },
            },
        )
        return best.config


def register() -> None:
    autotuner.search_algorithms["OATSearch"] = OATSearch
    autotuner.search_algorithms["StagedSearch"] = StagedSearch
