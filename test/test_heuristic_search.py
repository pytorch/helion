"""``HeuristicSearch`` on scripted readings: a hand-written flat spec stands in
for a kernel's config generation, so nothing compiles and no GPU is needed."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import random
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import unittest
from unittest.mock import patch

import pytest

from helion._testing.search_harness import mock_kernel
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner import search_algorithms
from helion.autotuner.base_search import BenchmarkResult
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.heuristic_policy import HeuristicMove
from helion.autotuner.heuristic_policy import HeuristicPolicy
from helion.autotuner.heuristic_search import HeuristicSearch
from helion.autotuner.heuristic_search import coordinate_values
from helion.autotuner.heuristic_search import most_different_first
from helion.exc import InvalidConfig
from helion.exc import NoConfigFound
from helion.runtime.config import Config
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from helion.autotuner.base_search import PopulationMember
    from helion.autotuner.base_search import _AutotunableKernel
    from helion.autotuner.config_fragment import ConfigSpecFragment

pytestmark = pytest.mark.cpu_only

# The flat coordinates of the scripted kernel: two block sizes and a thread
# count (ordered), an enum, a structure switch and a per-site list.
FIELDS: list[tuple[str, int | None, ConfigSpecFragment]] = [
    ("block_sizes", 0, PowerOfTwoFragment(1, 64, 8)),
    ("block_sizes", 1, PowerOfTwoFragment(1, 64, 8)),
    ("num_warps", None, PowerOfTwoFragment(1, 32, 4)),
    ("pid_type", None, EnumFragment(("flat", "xyz", "persistent_blocked"))),
    ("host_tensor_descriptors", None, BooleanFragment()),
    ("indexing", None, ListOf(EnumFragment(("pointer", "tensor_descriptor")), 3)),
]
B0, B1, WARPS, PID, HOST, INDEXING = range(len(FIELDS))
# Fragments a test swaps in for one coordinate.
FIELD_OVERRIDES: dict[int, ConfigSpecFragment] = {}
DEFAULT = [8, 8, 4, "flat", False, ["pointer"] * 3]


def flat(**changes: object) -> list[object]:
    """``DEFAULT`` with the named coordinates changed (``b0=16``)."""
    names = {
        "b0": B0,
        "b1": B1,
        "warps": WARPS,
        "pid": PID,
        "host": HOST,
        "indexing": INDEXING,
    }
    result = [list(v) if isinstance(v, list) else v for v in DEFAULT]
    for name, value in changes.items():
        result[names[name]] = value
    return result


class ScriptedGeneration:
    """What ``HeuristicSearch`` reads of a config generation, over ``FIELDS``."""

    def __init__(
        self,
        seeds: Sequence[list[object]],
        invalid: Callable[[list[object]], bool] | None = None,
        user_seeds: Sequence[list[object]] = (),
        draws: Sequence[list[object]] = (),
    ) -> None:
        self.flat_spec = [
            FIELD_OVERRIDES.get(index, fragment)
            for index, (_, _, fragment) in enumerate(FIELDS)
        ]
        self.overridden_flat_indices: set[int] = set()
        self.invalid_config_count = 0
        self.seeds = [list(seed) for seed in seeds]
        self.user_seeds = [list(seed) for seed in user_seeds]
        self.invalid = invalid
        # What the first random draws are, before the generator's own.
        self.draws = [list(draw) for draw in draws]
        self.rng = random.Random(0)

    def _flat_coordinate_identities(self) -> list[tuple[str, int | None]]:
        return [(key, position) for key, position, _ in FIELDS]

    def unflatten(self, values: Sequence[object]) -> Config:
        config: dict[str, object] = {}
        for (key, position, _), value in zip(FIELDS, values, strict=True):
            value = list(value) if isinstance(value, list) else value
            if position is None:
                config[key] = value
            else:
                cast("list[object]", config.setdefault(key, [])).append(value)
        return Config.from_dict(config)

    def flatten(self, config: Config) -> list[object]:
        values: list[object] = []
        for key, position, _ in FIELDS:
            value = config.config[key]
            values.append(value if position is None else cast("list", value)[position])
        return values

    def canonicalize_flat(self, values: list[object]) -> tuple[list[object], Config]:
        if self.invalid is not None and self.invalid(values):
            raise InvalidConfig("scripted")
        return list(values), self.unflatten(values)

    def default_flat(self) -> list[object]:
        return flat()

    def transfer_seed(
        self, config: Config, **kwargs: object
    ) -> tuple[list[object], Config] | None:
        try:
            return self.canonicalize_flat(self.flatten(config))
        except (KeyError, IndexError, InvalidConfig):
            return None

    def seed_flat_config_pairs(
        self, log_func: object = None
    ) -> list[tuple[list[object], Config]]:
        return [(list(seed), self.unflatten(seed)) for seed in self.seeds]

    def user_seed_flat_config_pairs(
        self, configs: Sequence[Config], log_func: object = None
    ) -> list[tuple[list[object], Config]]:
        return [(list(seed), self.unflatten(seed)) for seed in self.user_seeds]

    def random_flat(self) -> list[object]:
        if self.draws:
            return self.draws.pop(0)
        return [
            self.rng.choice(cast("list", fragment.search_values(limit=64)))
            if not isinstance(fragment, ListOf)
            else [
                self.rng.choice(("pointer", "tensor_descriptor"))
                for _ in range(fragment.length)
            ]
            for fragment in self.flat_spec
        ]


class ScriptedCompileError(Exception):
    """What a batch that compiled nothing reports: raised by a batch that
    was told to raise, kept for ``take_no_viable_config_error`` otherwise
    (as ``LocalBenchmarkProvider.benchmark`` does)."""


class Run:
    """What a scripted search timed: the flat config of every benchmarked
    config in order, and each re-timing's members."""

    def __init__(self) -> None:
        self.timed: list[list[object]] = []
        self.batches: list[str] = []
        self.batch_sizes: list[int] = []
        self.rereads: list[list[list[object]]] = []


@contextlib.contextmanager
def scripted(
    perf_of: Callable[[list[object]], float],
    *,
    seeds: Sequence[list[object]] = (),
    policy: HeuristicPolicy | None = None,
    reread: Callable[[list[object]], float | None] | None = None,
    same_code: Callable[[list[object]], object] | None = None,
    collapse: bool = False,
    invalid: Callable[[list[object]], bool] | None = None,
    default: list[object] | None = None,
    promoted: bool = True,
    user_seeds: Sequence[list[object]] = (),
    filtered: Callable[[list[object]], bool] | None = None,
    draws: Sequence[list[object]] = (),
    lead: Sequence[list[object]] = (),
    **kwargs: object,
) -> Iterator[tuple[HeuristicSearch, Run]]:
    """A ``HeuristicSearch`` over ``FIELDS`` whose configs read
    ``perf_of(flat)`` (and ``reread(flat)`` when re-timed, the same without
    it; a re-timing that returns None gives no reading). Configs with one
    ``same_code(flat)`` generate the same code: the later ones come back
    deduplicated, with the first one's compiled function, and with
    ``collapse`` the search treats them as that kernel's aliases, as it does
    on a backend that drops them. ``default`` is the config the kernel runs
    with untuned: a seed the backend promoted to it, or with ``promoted``
    false the reference config, to which nothing was promoted.
    ``user_seeds`` are the user's seed configs, ``filtered`` the configs the
    user's filter drops (they are not timed), ``draws`` the first random
    configs and ``lead`` the seeds the compiler ranks first."""
    generation = ScriptedGeneration(seeds, invalid, user_seeds, draws)
    kernel = mock_kernel(
        Settings(autotune_log_level=logging.CRITICAL),
        get_cached_path=lambda config: None,
    )
    kernel.config_spec.create_config_generation = lambda **kw: generation
    if default is not None:
        kernel.config_spec.default_config = lambda: generation.unflatten(default)
        if promoted:
            kernel.config_spec.compiler_default_config = generation.unflatten(default)
    kernel.config_spec.autotuner_lead_seeds = [generation.unflatten(v) for v in lead]
    if policy is not None:
        kernel.config_spec.search_surface.heuristic_search_policy = lambda spec: policy
    run = Run()
    codes: dict[object, Callable[..., object]] = {}

    def benchmark_batch(
        self: HeuristicSearch,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        run.batches.append(desc)
        run.batch_sizes.append(len(configs))
        results = []
        for config in configs:
            values = generation.flatten(config)
            if filtered is not None and filtered(values):
                results.append(
                    BenchmarkResult(
                        config=config,
                        fn=lambda *args, **kwargs: None,
                        perf=math.inf,
                        status="filtered",
                        compile_time=None,
                    )
                )
                continue
            status = "ok"

            def compiled(*args: object, **kwargs: object) -> None:
                return None

            fn: Callable[..., object] = compiled
            if same_code is not None:
                code = same_code(values)
                if code in codes:
                    status = "deduplicated"
                    fn = codes[code]
                else:
                    codes[code] = fn
            if status == "ok":
                run.timed.append(values)
            perf = perf_of(values)
            self._autotune_metrics.num_configs_tested += 1
            results.append(
                BenchmarkResult(
                    config=config,
                    fn=fn,
                    perf=perf,
                    status=status if math.isfinite(perf) else "error",
                    compile_time=0.01,
                )
            )
        errors = [r for r in results if r.status == "error"]
        if errors and all(not math.isfinite(r.perf) for r in results):
            # an infinite reading stands for a config that did not compile
            error = ScriptedCompileError(f"none of {len(results)} configs compiled")
            if raise_if_no_viable_config:
                raise error
            cast("Any", self.benchmark_provider)._no_viable_config_error = error
        return results

    def rebenchmark(
        self: HeuristicSearch,
        members: list[PopulationMember],
        *,
        desc: str = "Rebenchmarking",
        **kwargs: object,
    ) -> None:
        run.rereads.append([list(member.flat_values) for member in members])
        for member in members:
            reading = (reread or perf_of)(list(member.flat_values))
            if reading is not None:
                member.perfs.append(reading)

    with contextlib.ExitStack() as patches:
        patches.enter_context(
            patch.object(
                HeuristicSearch,
                "benchmark_batch",
                autospec=True,
                side_effect=benchmark_batch,
            )
        )
        patches.enter_context(
            patch.object(
                HeuristicSearch, "rebenchmark", autospec=True, side_effect=rebenchmark
            )
        )
        patches.enter_context(skip_accuracy_baseline())
        if collapse:
            patches.enter_context(
                patch.object(
                    HeuristicSearch, "_collapses_source_aliases", return_value=True
                )
            )
        search = HeuristicSearch(cast("_AutotunableKernel", kernel), (), **kwargs)
        yield search, run


def bowl(values: list[object]) -> float:
    """Fastest at block sizes (32, 16), 8 threads, ``xyz``, with every site
    a tensor descriptor: each coordinate helps on its own."""
    b0, b1, warps, pid, host, indexing = values
    cost = 1.0
    cost += 0.2 * abs(math.log2(cast("int", b0)) - 5)
    cost += 0.2 * abs(math.log2(cast("int", b1)) - 4)
    cost += 0.1 * abs(math.log2(cast("int", warps)) - 3)
    cost += {"flat": 0.1, "xyz": 0.0, "persistent_blocked": 0.3}[cast("str", pid)]
    cost += 0.5 if host else 0.0
    cost += 0.05 * cast("list", indexing).count("pointer")
    return cost


BOWL_BEST = [32, 16, 8, "xyz", False, ["tensor_descriptor"] * 3]


class TestHelpers(unittest.TestCase):
    def test_most_different_first_keeps_the_first_and_spreads_the_rest(self):
        a = [1, 1, 1, 1]
        near = [1, 1, 1, 2]
        far = [2, 2, 2, 2]
        middle = [1, 1, 2, 2]
        self.assertEqual(
            list(most_different_first([a, near, middle, far])), [a, far, middle, near]
        )
        self.assertEqual(list(most_different_first([])), [])

    def test_most_different_first_is_the_farthest_point_order(self):
        """Against the definition, on configs with ties: each config is the
        first of those farthest from the nearest one taken."""
        rng = random.Random(7)
        flats = [[rng.randrange(3) for _ in range(5)] for _ in range(60)]

        def distance(a: list[object], b: list[object]) -> int:
            return sum(x != y for x, y in zip(a, b, strict=True))

        taken = [flats[0]]
        rest = flats[1:]
        while rest:
            gaps = [min(distance(flat, other) for other in taken) for flat in rest]
            taken.append(rest.pop(gaps.index(max(gaps))))
        self.assertEqual(list(most_different_first(flats)), taken)

    def test_coordinate_values_of_a_per_site_list(self):
        fragment = ListOf(EnumFragment(("a", "b")), 3)
        self.assertEqual(
            coordinate_values(fragment, ["a", "a", "b"]),
            [
                ["a", "a", "a"],
                ["b", "b", "b"],
                ["b", "a", "b"],
                ["a", "b", "b"],
            ],
        )

    def test_coordinate_values_spread_single_site_changes_over_the_sites(self):
        fragment = ListOf(EnumFragment(("a", "b", "c")), 6)
        values = coordinate_values(fragment, ["a"] * 6, 9)
        self.assertEqual(values[:2], [["b"] * 6, ["c"] * 6])
        changed_sites = {
            site
            for value in values[2:]
            for site in range(6)
            if cast("list", value)[site] != "a"
        }
        # seven single-site changes over six sites reach every site
        self.assertEqual(len(values), 9)
        self.assertEqual(changed_sites, set(range(6)))

    def test_values_are_told_apart_by_compiled_identity(self):
        """1, True and 1.0 are equal in Python, as are 0.0 and -0.0, and can
        generate different code: each is a value of its own."""
        (other,) = coordinate_values(EnumFragment((0.0, -0.0)), 0.0)
        self.assertEqual(math.copysign(1.0, cast("float", other)), -1.0)
        (other,) = coordinate_values(EnumFragment((1, True)), 1)
        self.assertIs(other, True)
        self.assertEqual(
            list(most_different_first([[1, 0.0], [True, 0.0], [1, 0.0]])),
            [[1, 0.0], [True, 0.0], [1, 0.0]],
        )

    def test_a_move_names_exactly_one_change(self):
        for kwargs in ({}, {"to": 1, "step": 1}, {"fill": "a", "to": "a"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HeuristicMove("num_warps", **kwargs)
        # None is a value like any other
        self.assertEqual(
            HeuristicMove("reduction_loops", to=None).describe(),
            ["reduction_loops", "to", "None"],
        )

    def test_coordinate_values_leave_the_current_value_out(self):
        self.assertEqual(
            coordinate_values(EnumFragment(("a", "b", "c")), "b"), ["a", "c"]
        )
        self.assertEqual(coordinate_values(BooleanFragment(), True), [False])


class TestHeuristicSearch(unittest.TestCase):
    def test_registered_with_a_budget_per_effort(self):
        self.assertIs(search_algorithms["HeuristicSearch"], HeuristicSearch)
        settings = Settings(autotune_log_level=logging.CRITICAL)
        quick = HeuristicSearch.get_kwargs_from_profile(
            get_effort_profile("quick"), settings
        )
        full = HeuristicSearch.get_kwargs_from_profile(
            get_effort_profile("full"), settings
        )
        self.assertEqual((quick["max_trials"], quick["seed_trials"]), (10, 6))
        self.assertEqual((full["max_trials"], full["seed_trials"]), (100, 8))

    def test_max_generations_asks_for_a_search_until_convergence(self):
        """``autotune_max_generations`` caps the other searches' generations.
        This one's generation is a window of timed configs: with the setting
        it runs until it converges, at most that many windows (one at
        least), and without it the effort's fixed budget."""
        profile = get_effort_profile("full")
        kwargs = HeuristicSearch.get_kwargs_from_profile(profile, Settings())
        self.assertNotIn("max_generations", kwargs)
        capped = Settings(autotune_max_generations=3)
        kwargs = HeuristicSearch.get_kwargs_from_profile(profile, capped)
        self.assertEqual((kwargs["max_generations"], kwargs["max_trials"]), (3, 100))
        for generations, cap in ((3, 12), (1, 4), (0, 4)):
            with (
                self.subTest(generations=generations),
                scripted(
                    bowl,
                    seeds=[flat()],
                    max_generations=generations,
                    convergence_window=4,
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(len(run.timed), cap)
                self.assertEqual(search.stopped_because, "budget")
        # the fixed budget, whatever the window
        with scripted(bowl, seeds=[flat()], max_trials=7, convergence_window=4) as (
            search,
            run,
        ):
            search.autotune()
        self.assertEqual(len(run.timed), 7)

    def test_the_cache_policy_is_plain_data_that_no_process_changes(self):
        """The policy goes into the search's cache key: no object address
        (an unset field of a move) and no set order may reach it."""
        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("pid_type", to="xyz"),
                HeuristicMove("indexing", fill="tensor_descriptor"),
                HeuristicMove("num_warps", step=-1, follow=False),
            ),
            leave=frozenset({"pid_type", "indexing", "host_tensor_descriptors"}),
            bundles=({"pid_type": "xyz", "host_tensor_descriptors": True},),
        )
        with scripted(bowl, seeds=[flat()], policy=policy) as (search, run):
            described = search._algorithm_cache_policy()
        text = json.dumps(described, sort_keys=True)
        self.assertNotIn(" at 0x", text)
        self.assertEqual(
            cast("dict", described["policy"])["leave"],
            ["host_tensor_descriptors", "indexing", "pid_type"],
        )
        self.assertEqual(
            cast("dict", described["policy"])["moves"],
            [
                ["pid_type", "to", "'xyz'"],
                ["indexing", "fill", "'tensor_descriptor'"],
                ["num_warps", "step", -1, False],
            ],
        )

    def test_user_seeds_are_all_timed_first_in_the_users_order(self):
        compiler = [flat(b0=1 << i) for i in range(6)]
        user = [flat(warps=1), flat(warps=2), flat(warps=16)]
        with scripted(
            bowl, seeds=compiler, user_seeds=user, max_trials=5, seed_trials=2
        ) as (search, run):
            search.autotune()
        # more of them than ``seed_trials``: all three lead, then the stages
        self.assertEqual(run.timed[:3], user)

    def test_a_config_of_code_already_timed_is_that_kernels_candidate(self):
        """On a backend that drops source aliases, a config that generates
        the incumbent's code is the incumbent and one that generates a
        loser's code is that loser: neither is read again as a new
        candidate, and the finalists are three kernels."""

        def code(values: list[object]) -> object:
            # the thread count never changes the code
            return repr([*values[:WARPS], *values[WARPS + 1 :]])

        with scripted(
            bowl, seeds=[flat()], same_code=code, collapse=True, max_trials=30
        ) as (search, run):
            search.autotune()
        for members in run.rereads:
            self.assertEqual(len({code(values) for values in members}), len(members))
        self.assertEqual(
            len({code(list(m.flat_values)) for m in search.population}),
            len(search.population),
        )
        self.assertEqual(len(run.rereads[-1]), 3)

    def test_a_finalist_that_fails_when_confirmed_is_not_returned(self):
        fast, slow = flat(), flat(b0=16)

        def first(values: list[object]) -> float:
            return 1.0 if values == fast else 1.5

        def fails(values: list[object]) -> float | None:
            # the fast config errors when it is read again
            return math.inf if values == fast else 1.5

        with scripted(
            first, seeds=[fast, slow], reread=fails, max_trials=2, seed_trials=2
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), slow)

        with (
            scripted(
                first,
                seeds=[fast, slow],
                reread=lambda values: math.inf,
                max_trials=2,
                seed_trials=2,
            ) as (search, run),
            self.assertRaises(NoConfigFound),
        ):
            search.autotune()

    def test_a_re_timing_without_a_reading_leaves_a_config_standing(self):
        """A worker that died or a trace window that could not be read gives
        no reading and is no failure of the config: it keeps its earlier
        readings, and the incumbent its place."""
        fast, slow = flat(), flat(b0=16)

        def first(values: list[object]) -> float:
            return 1.0 if values == fast else 1.5

        def lost(values: list[object]) -> float | None:
            return None if values == fast else 1.5

        with scripted(
            first, seeds=[fast, slow], reread=lost, max_trials=2, seed_trials=2
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), fast)
        with scripted(
            first,
            seeds=[fast, slow],
            reread=lambda values: None,
            max_trials=2,
            seed_trials=2,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), fast)

    def test_a_contest_without_a_reading_of_the_incumbent_is_undecided(self):
        """The incumbent's first re-timing gives no reading: the candidate
        beside it does not take its place for that, and is not written off
        either: the next contest, with readings, decides."""
        calls = {"incumbent": 0}

        def first(values: list[object]) -> float:
            return 0.97 if values[PID] == "xyz" else 1.0

        def beside(values: list[object]) -> float | None:
            if values[PID] == "xyz":
                return 0.9
            calls["incumbent"] += 1
            return None if calls["incumbent"] == 1 else 1.0

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("pid_type", to="xyz"),
                HeuristicMove("pid_type", to="xyz"),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with scripted(
            first,
            seeds=[flat()],
            policy=policy,
            reread=beside,
            max_trials=3,
            restart_batch=0,
            confirm_rounds=0,
        ) as (search, run):
            best = search.autotune()
        # The same pair is read twice, by the two moves (no confirmation
        # runs): undecided, then decided.
        self.assertEqual(run.rereads, [[flat(), flat(pid="xyz")]] * 2)
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat(pid="xyz"))

    def test_progress_is_read_again_when_a_reading_went_missing(self):
        """The first round of a window's progress check gives no readings:
        the check reads the two incumbents again instead of taking the
        missing readings for "no progress" and stopping at the window's
        starting config."""
        with scripted(bowl, seeds=[flat()], max_generations=25) as (search, run):
            reread = search._reread
            calls: list[str] = []

            def flaky(members: list[PopulationMember], desc: str) -> list[float]:
                readings = reread(members, desc)
                calls.append(desc)
                if calls.count("Progress") == 1 and desc == "Progress":
                    # what ``_reread`` reports for members without a reading
                    return [math.inf] * len(members)
                return readings

            with patch.object(search, "_reread", flaky):
                best = search.autotune()
        # The first check's two rounds are undecided (one of them has no
        # readings), so it reads two more: without them the search would
        # have stopped there, after two progress readings in all.
        self.assertGreaterEqual(calls.count("Progress"), 4)
        self.assertEqual(ScriptedGeneration(()).flatten(best), BOWL_BEST)
        self.assertEqual(search.stopped_because, "converged")

    def test_a_failure_in_the_last_confirmation_round_is_a_failure(self):
        """Three rounds, the last of which errors for the fast config: the
        median of its readings is finite, the config is not returned."""
        fast, slow = flat(), flat(b0=16)
        confirmations = {"fast": 0}

        def first(values: list[object]) -> float:
            return 1.0 if values == fast else 1.5

        def fails_last(values: list[object]) -> float | None:
            if values != fast:
                return 1.5
            confirmations["fast"] += 1
            return math.inf if confirmations["fast"] == 3 else 1.0

        with scripted(
            first,
            seeds=[fast, slow],
            reread=fails_last,
            max_trials=2,
            seed_trials=2,
            confirm_rounds=3,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), slow)

    def test_without_confirmation_rounds_the_incumbent_is_returned(self):
        """A candidate that read faster in its own window and lost beside the
        incumbent is not returned for its candidate reading."""

        def first(values: list[object]) -> float:
            return 0.9 if values[PID] == "xyz" else 1.0

        def beside(values: list[object]) -> float:
            return 1.2 if values[PID] == "xyz" else 1.0

        policy = HeuristicPolicy(moves=(HeuristicMove("pid_type", to="xyz"),))
        with scripted(
            first,
            seeds=[flat()],
            policy=policy,
            reread=beside,
            max_trials=2,
            confirm_rounds=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_seeds_the_budget_cut_stay_queued(self):
        """With one trial left, a queued seed that costs nothing (it repeats
        code already timed) must not take the seeds behind it out of the
        queue: the next one is timed, before any random config."""

        def code(values: list[object]) -> object:
            # the thread count never changes the code
            return repr([*values[:WARPS], *values[WARPS + 1 :]])

        seeds = [
            flat(),  # the incumbent after the first two
            flat(b0=1, b1=1, pid="persistent_blocked"),
            flat(warps=1),  # the incumbent's code
            flat(b1=16),  # as near the first seed, so behind it in the queue
        ]
        policy = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        with scripted(
            bowl,
            seeds=seeds,
            policy=policy,
            same_code=code,
            collapse=True,
            max_trials=3,
            seed_trials=2,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed, [seeds[0], seeds[1], seeds[3]])
        self.assertNotIn("Restarts", run.batches)

    def test_moves_and_bundles_skip_values_a_knob_does_not_search(self):
        limited = EnumFragment(("flat", "xyz", "persistent_blocked"), ("flat", "xyz"))
        policy = HeuristicPolicy(
            moves=(HeuristicMove("pid_type", to="persistent_blocked"),),
            bundles=({"pid_type": "persistent_blocked"},),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with (
            patch.dict(FIELD_OVERRIDES, {PID: limited}),
            scripted(
                bowl, seeds=[flat()], policy=policy, max_trials=5, restart_batch=0
            ) as (search, run),
        ):
            search.autotune()
        self.assertEqual(run.timed, [flat()])

    def test_a_fixed_budget_is_the_number_of_timed_configs(self):
        for budget in (1, 4, 10, 40):
            with (
                self.subTest(budget=budget),
                scripted(bowl, seeds=[flat(), flat(b0=16)], max_trials=budget) as (
                    search,
                    run,
                ),
            ):
                search.autotune()
                self.assertEqual(len(run.timed), budget)
                self.assertEqual(search._timed, budget)

    def test_without_seeds_it_walks_from_the_default_to_the_optimum(self):
        with scripted(bowl, max_trials=100) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed[0], DEFAULT)
        self.assertEqual(ScriptedGeneration(()).flatten(best), BOWL_BEST)

    def test_convergence_stops_when_nothing_helps(self):
        with scripted(bowl, seeds=[flat()], max_generations=25) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), BOWL_BEST)
        self.assertEqual(search.stopped_because, "converged")
        # far fewer than the cap, and no config was timed twice
        self.assertLess(len(run.timed), 150)
        self.assertEqual(len({repr(v) for v in run.timed}), len(run.timed))

    def test_convergence_stops_when_a_window_gains_too_little(self):
        """One large gain, then a long slope of gains of a tenth of a percent
        each: the search stops after the first window that gains less than
        ``convergence_progress``, however many small steps are left."""

        def slope(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            small = math.log2(cast("int", b0)) + math.log2(cast("int", b1))
            small += math.log2(cast("int", warps))
            return (1.0 if pid == "xyz" else 2.0) * (1 - 0.001 * small)

        with scripted(
            slope,
            seeds=[flat(b0=1, b1=1, warps=1)],
            max_generations=25,
            tolerance=0.0005,
        ) as (search, run):
            search.autotune()
        self.assertEqual(search.stopped_because, "converged")
        self.assertLessEqual(len(run.timed), 1 + 2 * search.convergence_window)
        with scripted(
            slope,
            seeds=[flat(b0=1, b1=1, warps=1)],
            max_generations=25,
            tolerance=0.0005,
            convergence_progress=0.0005,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        # with a bar it can clear, it walks the whole slope
        self.assertEqual(ScriptedGeneration(()).flatten(best)[:4], [64, 64, 32, "xyz"])

    def test_a_plateau_with_noisy_rereadings_converges(self):
        """Configs that all read the same, with re-readings that scatter by
        3%: single contests are won by chance, but a round has to gain 2%
        beside the incumbent it started from, and a config that lost its
        place does not challenge again, so the search stops."""
        for seed in range(3):
            rng = random.Random(seed)

            def noisy(values: list[object], rng: random.Random = rng) -> float:
                return 1.0 + rng.uniform(-0.03, 0.03)

            with (
                self.subTest(seed=seed),
                scripted(
                    lambda values: 1.0, seeds=[flat()], reread=noisy, max_generations=25
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(search.stopped_because, "converged")
                self.assertLess(len(run.timed), 400)

    def test_a_replaced_incumbent_does_not_challenge_its_successor(self):
        def first(values: list[object]) -> float:
            return 1.0

        calls = {"n": 0}

        def alternating(values: list[object]) -> float:
            # whoever is read second in a contest reads 5% faster
            calls["n"] += 1
            return 1.0 if calls["n"] % 2 else 0.95

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("pid_type", to="xyz"),
                HeuristicMove("pid_type", to="flat"),
                HeuristicMove("pid_type", to="xyz"),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with scripted(
            first, seeds=[flat()], policy=policy, reread=alternating, max_trials=10
        ) as (search, run):
            search.autotune()
        pairs = [members for members in run.rereads if len(members) == 2]
        self.assertIn([flat(), flat(pid="xyz")], pairs)
        self.assertNotIn([flat(pid="xyz"), flat()], pairs[: -search.confirm_rounds])

    def test_seeds_run_most_different_first_after_the_promoted_default(self):
        seeds = [
            flat(),
            flat(b0=16),
            flat(b0=16, b1=16, warps=8, pid="xyz", host=True),
            flat(b0=16, b1=16),
        ]
        with scripted(
            bowl, seeds=seeds, default=seeds[3], max_trials=3, seed_trials=3
        ) as (
            search,
            run,
        ):
            search.autotune()
        # the promoted default, then the seed farthest from it (3 knobs),
        # then the one farthest from both (2 knobs from the default)
        self.assertEqual(run.timed, [seeds[3], seeds[2], seeds[0]])

    # The seeds of the lead tests, which name 5 and 1 as leads and 3 as the
    # default. Seed 2 differs from seeds 1, 3 and 5 in 5, 4 and 3 knobs, seed
    # 6 in 4, 5 and 6: seed 6 is the farthest from all of them, where seed 2
    # is the farthest from the last lead alone.
    LEAD_SEEDS = (
        flat(),
        flat(b0=16),
        flat(b0=32, b1=16, warps=8, pid="xyz", host=True),
        flat(b0=16, b1=16),
        flat(b0=32),
        flat(b0=32, b1=16),
        flat(
            b0=16,
            warps=8,
            pid="xyz",
            host=True,
            indexing=["tensor_descriptor"] * 3,
        ),
    )

    def test_lead_seeds_run_after_the_promoted_default_in_the_compilers_order(self):
        seeds = self.LEAD_SEEDS
        with scripted(
            bowl,
            seeds=seeds,
            default=seeds[3],
            # one that is no seed, and the promoted default again: neither
            # takes a place
            lead=[seeds[5], flat(b0=2), seeds[3], seeds[1]],
            max_trials=4,
            seed_trials=4,
        ) as (search, run):
            search.autotune()
        # the promoted default, the two lead seeds in the compiler's order,
        # then the seed farthest from all three
        self.assertEqual(run.timed, [seeds[3], seeds[5], seeds[1], seeds[6]])

    def test_lead_seeds_run_before_a_default_that_was_not_promoted(self):
        """A seed that is the reference config, with nothing promoted to
        it, is no pick of the compiler's: it goes first only where no lead
        seed does."""
        seeds = self.LEAD_SEEDS
        for lead, timed in (
            # the leads, then the seeds farthest from them: the default is
            # one knob from the first lead
            ([seeds[5], seeds[1]], [seeds[5], seeds[1], seeds[6], seeds[2]]),
            # the default, named a lead, takes its place among them
            ([seeds[5], seeds[3]], [seeds[5], seeds[3], seeds[6], seeds[2]]),
            # no lead, or none that is a seed: the default goes first, as
            # a promoted one does
            ([], [seeds[3], seeds[6], seeds[2], seeds[0]]),
            ([flat(b0=2)], [seeds[3], seeds[6], seeds[2], seeds[0]]),
        ):
            with (
                self.subTest(lead=lead),
                scripted(
                    bowl,
                    seeds=seeds,
                    default=seeds[3],
                    promoted=False,
                    lead=lead,
                    max_trials=4,
                    seed_trials=4,
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(run.timed, timed)

    def test_most_different_first_keeps_a_lead_and_spreads_from_all_of_it(self):
        a, b = [0, 0, 0, 0], [5, 5, 0, 0]
        # 2 from ``a`` and 4 from ``b``, 3 from each, 3 from ``a`` and 1
        # from ``b``: spread from ``b`` alone, ``near_a`` would be next
        near_a, middle, near_b = [0, 0, 1, 1], [5, 0, 9, 9], [5, 5, 1, 0]
        self.assertEqual(
            list(most_different_first([a, b, near_a, middle, near_b], lead=2)),
            [a, b, middle, near_a, near_b],
        )
        self.assertEqual(list(most_different_first([a, b], lead=5)), [a, b])
        # the first stays first whatever the lead
        self.assertEqual(
            list(most_different_first([a, b, middle], lead=0)), [a, middle, b]
        )

    def test_only_seed_trials_seeds_are_timed_under_a_fixed_budget(self):
        seeds = [flat(b0=1 << i) for i in range(7)]
        with scripted(bowl, seeds=seeds, max_trials=10, seed_trials=4) as (search, run):
            search.autotune()
        self.assertEqual(sum(values in seeds for values in run.timed[:4]), 4)
        self.assertEqual(run.batches[0], "Initial population")

    def test_leftover_budget_times_the_remaining_seeds_before_random_configs(self):
        """The seed with the right structure is the last one in the order the
        search takes them: the stages cannot reach it (the policy leaves both
        knobs), the leftover budget times it and its branch takes over."""

        def basins(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            other = pid == "persistent_blocked" and host
            return (0.5 if other else 1.0) + 0.01 * abs(math.log2(cast("int", b0)) - 5)

        seeds = [
            flat(),
            flat(b0=64, b1=64, warps=32),
            flat(b0=1, b1=1, warps=1),
            flat(b1=16),
            flat(pid="persistent_blocked", host=True),
        ]
        policy = HeuristicPolicy(
            leave=frozenset({"host_tensor_descriptors", "pid_type"})
        )
        with scripted(
            basins,
            seeds=seeds,
            policy=policy,
            max_trials=60,
            seed_trials=3,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertNotIn(seeds[4], run.timed[:3])
        self.assertIn(seeds[4], run.timed)
        self.assertIn("Seeds", run.batches)
        self.assertNotIn("Restarts", run.batches)
        values = ScriptedGeneration(()).flatten(best)
        self.assertEqual(
            (values[PID], values[HOST], values[B0]), ("persistent_blocked", True, 32)
        )

    def test_a_kernel_with_very_many_seeds_times_a_quarter_of_them_first(self):
        """Eight seeds of a hundred can all be the wrong structure: the first
        batch is a quarter of the seeds where that is more than
        ``seed_trials``, and never more than half the budget."""
        seeds = [
            flat(b0=1 << i, b1=1 << j, warps=1 << k)
            for i in range(7)
            for j in range(7)
            for k in range(2)
        ]
        self.assertEqual(len(seeds), 98)
        for budget, seed_trials, first_batch in (
            (100, 8, 25),  # a quarter of 98
            (20, 4, 10),  # half the budget
            (10, 6, 6),  # the allowance itself
        ):
            with (
                self.subTest(budget=budget),
                scripted(
                    bowl, seeds=seeds, max_trials=budget, seed_trials=seed_trials
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(run.batches[0], "Initial population")
                self.assertEqual(run.batch_sizes[0], first_batch)
                self.assertTrue(
                    all(values in seeds for values in run.timed[:first_batch])
                )

    def test_a_search_until_convergence_times_two_windows_of_seeds(self):
        """Whatever ``seed_trials`` says, and whether the second window
        helps or not: the first one has nothing to be compared with."""
        seeds = [flat(b0=1 << i) for i in range(7)]
        with scripted(
            lambda values: 1.0,
            seeds=seeds,
            max_generations=25,
            seed_trials=2,
            convergence_window=4,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.batch_sizes[:2], [4, 3])
        self.assertEqual(sorted(map(repr, run.timed[:7])), sorted(map(repr, seeds)))

    def test_a_search_until_convergence_takes_seeds_while_a_window_gains(self):
        """98 seeds in windows of ten. A window with a faster seed is
        followed by another; the first one without ends the seeds, and the
        others wait for what the stages leave (here everything: the policy
        leaves every knob, so they come one at a time)."""
        seeds = [
            flat(b0=1 << i, b1=1 << j, warps=1 << k)
            for i in range(7)
            for j in range(7)
            for k in range(2)
        ]
        order = list(most_different_first(seeds))
        policy = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        for faster, windows in (
            # the second and the third window each hold a faster seed
            ({15: 0.8, 25: 0.5}, 4),
            # only the first one does
            ({3: 0.5}, 2),
            # a seed of the second that is faster by less than the bar
            ({15: 0.99}, 2),
        ):
            readings = {repr(order[at]): perf for at, perf in faster.items()}
            with (
                self.subTest(faster=faster),
                scripted(
                    lambda values, readings=readings: readings.get(repr(values), 1.0),
                    seeds=seeds,
                    policy=policy,
                    max_generations=25,
                    convergence_window=10,
                    restart_batch=0,
                    # (no branch from a leftover seed that is not faster)
                    restart_ratio=1.0,
                    tolerance=0.001,
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(run.batch_sizes[: windows + 1], [10] * windows + [1])
                self.assertEqual(
                    run.batches[: windows + 1],
                    ["Initial population"] + ["Seeds"] * windows,
                )
                # the seeds in their order, the leftover ones included
                self.assertEqual(run.timed, order[: len(run.timed)])
                # one more window, of single seeds, that gained nothing
                self.assertEqual(len(run.timed), 10 * windows + 10)
                self.assertEqual(search.stopped_because, "converged")
                self.assertEqual(
                    ScriptedGeneration(()).flatten(best),
                    order[min(faster, key=faster.__getitem__)],
                )

    def test_a_kernel_with_thousands_of_seeds_orders_only_those_it_times(self):
        """3528 seeds: a search takes them from their order as it times
        them, under a budget and until it converges, and neither orders nor
        times the rest."""
        seeds = [
            flat(
                b0=1 << i,
                b1=1 << j,
                warps=1 << k,
                pid=pid,
                host=host,
                indexing=[at] * 3,
            )
            for i in range(7)
            for j in range(7)
            for k in range(6)
            for pid in ("flat", "xyz", "persistent_blocked")
            for host in (False, True)
            for at in ("pointer", "tensor_descriptor")
        ]
        self.assertEqual(len(seeds), 3528)
        drawn: list[list[object]] = []

        def counted(
            flats: Sequence[list[object]], lead: int = 1
        ) -> Iterator[list[object]]:
            for values in most_different_first(flats, lead):
                drawn.append(values)
                yield values

        for kwargs, most in (
            ({"max_trials": 10, "seed_trials": 6}, 10),
            ({"max_generations": 100, "convergence_window": 10}, 400),
        ):
            drawn.clear()
            with (
                self.subTest(kwargs=kwargs),
                patch(
                    "helion.autotuner.heuristic_search.most_different_first", counted
                ),
                scripted(bowl, seeds=seeds, **kwargs) as (search, run),
            ):
                search.autotune()
                self.assertLessEqual(len(run.timed), most)
                self.assertLessEqual(len(drawn), len(run.timed))
                self.assertGreaterEqual(len(drawn), 6)

    def test_policy_moves_come_right_after_the_seeds_in_order(self):
        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("pid_type", to="xyz"),
                HeuristicMove("indexing", fill="tensor_descriptor"),
                HeuristicMove("num_warps", step=1),
                HeuristicMove("cute_not_in_this_spec", to=True),
            )
        )
        with scripted(bowl, seeds=[flat()], policy=policy, max_trials=5) as (
            search,
            run,
        ):
            best = search.autotune()
        self.assertEqual(
            run.timed,
            [
                flat(),
                flat(pid="xyz"),
                flat(pid="xyz", indexing=["tensor_descriptor"] * 3),
                flat(pid="xyz", indexing=["tensor_descriptor"] * 3, warps=8),
                # the step helped, so it is followed (and no longer helps)
                flat(pid="xyz", indexing=["tensor_descriptor"] * 3, warps=16),
            ],
        )
        self.assertEqual(
            ScriptedGeneration(()).flatten(best),
            flat(pid="xyz", indexing=["tensor_descriptor"] * 3, warps=8),
        )

    def test_a_move_that_does_not_help_is_not_kept(self):
        policy = HeuristicPolicy(
            moves=(HeuristicMove("host_tensor_descriptors", to=True),)
        )
        with scripted(bowl, seeds=[flat()], policy=policy, max_trials=2) as (
            search,
            run,
        ):
            best = search.autotune()
        self.assertEqual(run.timed, [flat(), flat(host=True)])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_knobs_the_policy_leaves_are_never_walked(self):
        policy = HeuristicPolicy(leave=frozenset({"pid_type", "indexing"}))
        with scripted(
            bowl, seeds=[flat()], policy=policy, max_generations=25, restart_batch=0
        ) as (
            search,
            run,
        ):
            best = search.autotune()
        self.assertTrue(all(values[PID] == "flat" for values in run.timed))
        self.assertTrue(
            all(values[INDEXING] == ["pointer"] * 3 for values in run.timed)
        )
        self.assertEqual(
            ScriptedGeneration(()).flatten(best), flat(b0=32, b1=16, warps=8)
        )

    def test_walk_first_orders_the_walk(self):
        policy = HeuristicPolicy(walk_first=("num_warps", "pid_type"))
        with scripted(
            bowl, seeds=[flat()], policy=policy, max_trials=4, restart_batch=0
        ) as (
            search,
            run,
        ):
            search.autotune()
        self.assertEqual(run.timed[1:3], [flat(warps=8), flat(warps=2)])

    def test_a_structure_switch_wins_through_its_branch(self):
        """A switch that is a loss alone and a gain once the geometry around
        it is searched: the walk rejects it, its branch finds it."""

        def two_structures(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            if not host:
                return 2.0 + 0.1 * abs(math.log2(cast("int", b0)) - 3)
            # the other structure wants large blocks
            return 3.0 - 0.3 * math.log2(cast("int", b0))

        policy = HeuristicPolicy(
            leave=frozenset({"host_tensor_descriptors"}),
            branch_keys=("host_tensor_descriptors",),
            geometry=("block_sizes",),
        )
        with scripted(
            two_structures,
            seeds=[flat()],
            policy=policy,
            max_trials=40,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best)[:1], [64])
        self.assertTrue(ScriptedGeneration(()).flatten(best)[HOST])
        with scripted(
            two_structures,
            seeds=[flat()],
            policy=HeuristicPolicy(leave=frozenset({"host_tensor_descriptors"})),
            max_trials=40,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertFalse(ScriptedGeneration(()).flatten(best)[HOST])

    def test_a_bundle_changes_its_knobs_together(self):
        def needs_both(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            return 1.0 if (pid == "persistent_blocked" and host) else 2.0 + bowl(values)

        policy = HeuristicPolicy(
            leave=frozenset({"host_tensor_descriptors", "pid_type"}),
            bundles=(
                {"pid_type": "persistent_blocked", "host_tensor_descriptors": True},
            ),
        )
        with scripted(
            needs_both, seeds=[flat()], policy=policy, max_trials=60, restart_batch=0
        ) as (search, run):
            best = search.autotune()
        values = ScriptedGeneration(()).flatten(best)
        self.assertEqual((values[PID], values[HOST]), ("persistent_blocked", True))

    def test_configs_with_code_already_timed_are_free(self):
        # the thread count never changes the code
        def code(values: list[object]) -> object:
            return repr([*values[:WARPS], *values[WARPS + 1 :]])

        with scripted(
            bowl, seeds=[flat()], same_code=code, max_trials=8, restart_batch=0
        ) as (
            search,
            run,
        ):
            search.autotune()
        self.assertEqual(len(run.timed), 8)
        self.assertEqual(search._timed, 8)
        self.assertEqual(len({code(values) for values in run.timed}), 8)

    def test_a_candidate_is_accepted_on_the_reading_beside_the_incumbent(self):
        """A candidate window that reads faster does not move the search:
        the reading taken beside the incumbent decides."""

        def first(values: list[object]) -> float:
            return 0.9 if values[PID] == "xyz" else 1.0

        def beside(values: list[object]) -> float:
            # read together, the candidate is slower
            return 1.2 if values[PID] == "xyz" else 1.0

        policy = HeuristicPolicy(moves=(HeuristicMove("pid_type", to="xyz"),))
        with scripted(
            first, seeds=[flat()], policy=policy, reread=beside, max_trials=2
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())
        self.assertIn([flat(), flat(pid="xyz")], run.rereads)

    def test_incumbents_that_replaced_each_other_do_not_form_a_circle(self):
        """Three configs within the noise of each other: the second beats
        the first beside it, the third the second, and the first would beat
        the third (its second re-timing reads 10% faster than its first).
        It is the third's step target as well, through a config that
        generates its code. Were it let in, each would be the next one's
        recorded successor, and the followed step would go round them for
        ever without timing anything: a config does not challenge the
        incumbent that took its place through others."""
        first, second, third = flat(), flat(b0=4), flat(b0=4, b1=4)
        series = {repr(first): [1.0, 0.9], repr(second): [0.97], repr(third): [0.94]}
        proposals = 0

        def reread(values: list[object]) -> float:
            readings = series.get(repr(values), [1.0])
            return readings.pop(0) if len(readings) > 1 else readings[0]

        def counted(values: list[object]) -> bool:
            nonlocal proposals
            proposals += 1
            if proposals > 200:
                raise AssertionError("the search goes round in a circle")
            return False

        def code(values: list[object]) -> object:
            # block sizes (2, 4) generate the code of the first config
            return repr(first if values[:2] == [2, 4] else values)

        policy = HeuristicPolicy(
            moves=(HeuristicMove("block_sizes", step=-1, follow=True),),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with scripted(
            lambda values: 1.0,
            seeds=[first],
            policy=policy,
            reread=reread,
            same_code=code,
            collapse=True,
            invalid=counted,
            max_trials=10,
            restart_batch=0,
            contest_slack_events=0.06,
        ) as (search, run):
            search.autotune()
        self.assertEqual(
            run.timed,
            [first, second, flat(b1=4), flat(b0=2), third, flat(b0=4, b1=2)],
        )
        # the third's contest: beside the config that is new, not the first
        self.assertEqual(run.rereads[2], [third, flat(b0=4, b1=2)])
        self.assertEqual(search.stopped_because, "stages done")

    def test_a_lost_contest_is_not_read_again(self):
        def first(values: list[object]) -> float:
            return 0.9 if values[PID] == "xyz" else 1.0

        def beside(values: list[object]) -> float:
            return 1.2 if values[PID] == "xyz" else 1.0

        with scripted(
            first, seeds=[flat()], reread=beside, max_generations=25, restart_batch=0
        ) as (search, run):
            search.autotune()
        # (the last re-timings are the confirmation of the finalists)
        contests = [
            members
            for members in run.rereads[: -search.confirm_rounds]
            if members[0] == flat() and flat(pid="xyz") in members[1:]
        ]
        self.assertEqual(len(contests), 1)

    def test_invalid_configs_cost_nothing(self):
        def invalid(values: list[object]) -> bool:
            return values[PID] == "persistent_blocked"

        with scripted(bowl, seeds=[flat()], invalid=invalid, max_trials=30) as (
            search,
            run,
        ):
            best = search.autotune()
        self.assertTrue(
            all(values[PID] != "persistent_blocked" for values in run.timed)
        )
        self.assertEqual(len(run.timed), 30)
        self.assertEqual(ScriptedGeneration(()).flatten(best)[PID], "xyz")

    def test_restarts_spend_what_is_left_and_can_be_disabled(self):
        with scripted(bowl, seeds=[flat()], max_trials=200) as (search, run):
            search.autotune()
        self.assertEqual(len(run.timed), 200)
        self.assertIn("Restarts", run.batches)
        with scripted(bowl, seeds=[flat()], max_trials=200, restart_batch=0) as (
            search,
            run,
        ):
            search.autotune()
        self.assertLess(len(run.timed), 200)
        self.assertNotIn("Restarts", run.batches)
        self.assertEqual(search.stopped_because, "stages done")

    def test_a_restart_near_the_incumbent_starts_a_branch(self):
        """Two basins the walk cannot cross (the per-site list has to change
        at every site at once together with the enum): a restart lands in
        the other one and its branch takes over."""

        def basins(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            other = pid == "persistent_blocked" and host
            return (0.5 if other else 1.0) + 0.01 * abs(math.log2(cast("int", b0)) - 5)

        with scripted(
            basins,
            seeds=[flat()],
            policy=HeuristicPolicy(leave=frozenset({"host_tensor_descriptors"})),
            max_generations=25,
            convergence_window=80,
        ) as (search, run):
            best = search.autotune()
        values = ScriptedGeneration(()).flatten(best)
        self.assertEqual(
            (values[PID], values[HOST], values[B0]), ("persistent_blocked", True, 32)
        )

    def test_seeds_that_all_fail_fall_back_to_random_configs(self):
        def perf(values: list[object]) -> float:
            return math.inf if values == flat() else bowl(values)

        with scripted(perf, seeds=[flat()], max_trials=30) as (search, run):
            best = search.autotune()
        self.assertNotEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_when_every_seed_fails_the_untuned_config_is_tried_first(self):
        """The seeds do not compile: the config the kernel runs with untuned
        is timed next, before any random config, and no batch is told to
        raise while something is left to try (the scripted batches raise
        when they are)."""
        seeds = [flat(b0=64), flat(b0=32), flat(b0=16)]

        def perf(values: list[object]) -> float:
            # only the untuned config compiles
            return 1.0 if values == flat() else math.inf

        # one timed config left after the seeds: it is the untuned config
        with scripted(perf, seeds=seeds, max_trials=4, seed_trials=3) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [*seeds, flat()])
        self.assertEqual(run.batches[:2], ["Initial population", "Untuned config"])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())
        # with budget to spare, the random configs (which would not compile
        # either) are not tried in the first batch's recovery
        with scripted(perf, seeds=seeds, max_trials=30, seed_trials=3) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed[:4], [*seeds, flat()])
        self.assertNotIn("Random fallback population", run.batches)
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_seeds_the_filter_drops_leave_the_budget_to_the_recovery(self):
        """Four seeds the user's filter drops cost nothing: with a budget of
        four the untuned config, which the filter accepts, is still timed."""
        seeds = [flat(b0=64), flat(b0=32), flat(b0=16), flat(b0=4)]
        with scripted(
            bowl,
            seeds=seeds,
            filtered=lambda values: values in seeds,
            max_trials=4,
            seed_trials=4,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[0], flat())
        self.assertEqual(run.batches[:2], ["Initial population", "Untuned config"])
        self.assertEqual(search._timed, 4)

    def test_seeds_that_are_no_valid_config_leave_the_search_its_recovery(self):
        seeds = [flat(pid="persistent_blocked"), flat(pid="persistent_blocked", b0=16)]
        with scripted(
            bowl,
            seeds=seeds,
            invalid=lambda values: values[PID] == "persistent_blocked",
            max_trials=5,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.batches[0], "Untuned config")
        self.assertEqual(run.timed[0], flat())
        self.assertEqual(search._timed, 5)

    def test_an_invalid_first_seed_does_not_start_the_recovery(self):
        """One timed config, two user seeds: the first is no valid config,
        the second runs, and the untuned config would not compile. The
        second seed is timed and returned; the recovery, which would spend
        the budget on the untuned config, waits until every seed was
        considered."""
        user = [flat(pid="persistent_blocked"), flat(b0=16)]

        def perf(values: list[object]) -> float:
            return math.inf if values == flat() else bowl(values)

        with scripted(
            perf,
            seeds=[],
            user_seeds=user,
            invalid=lambda values: values[PID] == "persistent_blocked",
            max_trials=1,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [flat(b0=16)])
        self.assertEqual(run.batches, ["Initial population"])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat(b0=16))

    def test_random_recovery_replaces_the_draws_it_cannot_use(self):
        """The seed (which is the untuned config) fails, and the first eight
        random draws repeat it: the recovery draws on until it has configs
        to time."""

        def perf(values: list[object]) -> float:
            return math.inf if values == flat() else bowl(values)

        with scripted(perf, seeds=[flat()], draws=[flat()] * 8, max_trials=10) as (
            search,
            run,
        ):
            best = search.autotune()
        self.assertEqual(
            run.batches[:2], ["Initial population", "Random fallback population"]
        )
        self.assertEqual(run.batch_sizes[1], search.restart_batch)
        self.assertNotEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_when_the_untuned_config_fails_too_random_configs_are_tried(self):
        seeds = [flat(b0=64)]

        def perf(values: list[object]) -> float:
            if values in (flat(b0=64), flat()):
                return math.inf
            return bowl(values)

        with scripted(perf, seeds=seeds, max_trials=6) as (search, run):
            best = search.autotune()
        self.assertEqual(
            run.batches[:3],
            ["Initial population", "Untuned config", "Random fallback population"],
        )
        self.assertEqual(search._timed, 6)
        self.assertTrue(math.isfinite(perf(ScriptedGeneration(()).flatten(best))))

    def test_the_fallback_stays_within_the_budget(self):
        def perf(values: list[object]) -> float:
            return math.inf if values in (flat(b0=64), flat()) else bowl(values)

        # the failing seed, the failing untuned config and two random configs
        with scripted(perf, seeds=[flat(b0=64)], max_trials=4) as (search, run):
            search.autotune()
        self.assertEqual(search._timed, 4)
        # no budget left for a recovery: the compile error is raised
        with (
            scripted(perf, seeds=[flat(b0=64)], max_trials=1) as (search, run),
            self.assertRaises(ScriptedCompileError),
        ):
            search.autotune()
        self.assertEqual(search._timed, 0)
        self.assertEqual(run.timed, [flat(b0=64)])

    def test_no_config_that_runs_raises_the_compile_error(self):
        with (
            scripted(lambda values: math.inf, seeds=[flat()], max_trials=10) as (
                search,
                run,
            ),
            self.assertRaises(ScriptedCompileError),
        ):
            search.autotune()
        # the seed (which is the untuned config), then one batch of random
        # configs
        self.assertEqual(len(run.timed), 1 + search.restart_batch)

    def test_the_confirmation_returns_the_fastest_finalist_read_together(self):
        def first(values: list[object]) -> float:
            return {8: 1.0, 16: 1.005, 32: 1.008}.get(cast("int", values[B0]), 2.0)

        def beside(values: list[object]) -> float:
            # within the contest's tolerance during the search, so the
            # incumbent holds; the confirmation's median picks 16
            return {8: 1.0, 16: 0.995, 32: 1.02}.get(cast("int", values[B0]), 2.0)

        with scripted(
            first,
            seeds=[flat(), flat(b0=16), flat(b0=32)],
            reread=beside,
            max_trials=3,
            seed_trials=3,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat(b0=16))
        self.assertEqual(len(run.rereads[-1]), 3)


if __name__ == "__main__":
    unittest.main()
