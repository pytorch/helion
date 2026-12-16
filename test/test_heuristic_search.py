"""``HeuristicSearch`` on scripted readings: a hand-written flat spec stands in
for a kernel's config generation, so nothing compiles and no GPU is needed."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import random
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import unittest
from unittest.mock import PropertyMock
from unittest.mock import patch

import pytest

from helion._testing.search_harness import mock_kernel
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner import search_algorithms
from helion.autotuner.base_search import BenchmarkResult
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.heuristic_policy import HeuristicMove
from helion.autotuner.heuristic_policy import HeuristicPolicy
from helion.autotuner.heuristic_policy import LoopAxis
from helion.autotuner.heuristic_search import HeuristicSearch
from helion.autotuner.heuristic_search import coordinate_values
from helion.autotuner.heuristic_search import most_different_first
from helion.autotuner.logger import AutotuningLogger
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
    """What ``HeuristicSearch`` reads of a config generation, over ``FIELDS``
    (or ``fields``). ``repair`` is what the backend settles a flat config
    to when it canonicalizes it."""

    def __init__(
        self,
        seeds: Sequence[list[object]],
        invalid: Callable[[list[object]], bool] | None = None,
        user_seeds: Sequence[list[object]] = (),
        draws: Sequence[list[object]] = (),
        repair: Callable[[list[object]], list[object]] | None = None,
        fields: list[tuple[str, int | None, ConfigSpecFragment]] | None = None,
    ) -> None:
        self.fields = FIELDS if fields is None else fields
        self.flat_spec = [
            FIELD_OVERRIDES.get(index, fragment) if fields is None else fragment
            for index, (_, _, fragment) in enumerate(self.fields)
        ]
        self.overridden_flat_indices: set[int] = set()
        self.invalid_config_count = 0
        self.seeds = [list(seed) for seed in seeds]
        self.user_seeds = [list(seed) for seed in user_seeds]
        self.invalid = invalid
        # What the backend settles a config to, where that is another one.
        self.repair = repair
        # What the first random draws are, before the generator's own.
        self.draws = [list(draw) for draw in draws]
        self.rng = random.Random(0)

    def _flat_coordinate_identities(self) -> list[tuple[str, int | None]]:
        return [(key, position) for key, position, _ in self.fields]

    def unflatten(self, values: Sequence[object]) -> Config:
        config: dict[str, object] = {}
        for (key, position, _), value in zip(self.fields, values, strict=True):
            value = list(value) if isinstance(value, list) else value
            if position is None:
                config[key] = value
            else:
                cast("list[object]", config.setdefault(key, [])).append(value)
        return Config.from_dict(config)

    def flatten(self, config: Config) -> list[object]:
        values: list[object] = []
        for key, position, _ in self.fields:
            value = config.config[key]
            values.append(value if position is None else cast("list", value)[position])
        return values

    def canonicalize_flat(self, values: list[object]) -> tuple[list[object], Config]:
        if self.invalid is not None and self.invalid(values):
            raise InvalidConfig("scripted")
        if self.repair is not None:
            values = self.repair(list(values))
        return list(values), self.unflatten(values)

    def default_flat(self) -> list[object]:
        if self.fields is FIELDS:
            return flat()
        return [fragment.default() for fragment in self.flat_spec]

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
    config in order (``stages``: the batch each was timed in), of every
    config the backend declined, and each
    re-timing's members."""

    def __init__(self) -> None:
        self.timed: list[list[object]] = []
        self.declined: list[list[object]] = []
        self.stages: list[str] = []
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
    wrong: Callable[[list[object]], bool] | None = None,
    declined: Callable[[list[object]], bool] | None = None,
    repair: Callable[[list[object]], list[object]] | None = None,
    rewrite: Callable[[list[object]], list[object]] | None = None,
    in_place: bool = False,
    skipped: Callable[[list[object]], bool] | None = None,
    fields: list[tuple[str, int | None, ConfigSpecFragment]] | None = None,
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
    configs and ``lead`` the seeds the compiler ranks first.
    ``wrong`` configs compile, run and fail the accuracy check (a config
    that repeats the code of one that failed is rejected with it,
    unchecked), and ``declined`` ones are those the backend declines when it
    generates their code: both come back as the benchmark provider reports
    them. ``repair`` gives the config the backend settles a config to.
    ``rewrite(flat)`` is the config the user's filter hands the benchmark in
    the place of a candidate (``in_place``: the filter edits the config it
    is given); what is timed, declined, filtered or skipped is that config,
    and the result names it. ``skipped`` configs are those a batch does not
    attempt, as when the time budget stops it. ``fields`` are the kernel's
    flat coordinates where they are not ``FIELDS``."""
    generation = ScriptedGeneration(seeds, invalid, user_seeds, draws, repair, fields)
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
    # The compiled functions of the configs that failed the accuracy check.
    rejected: list[Callable[..., object]] = []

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
        batch_declined: list[Config] = []
        cast("Any", self.benchmark_provider).batch_declined_configs = batch_declined
        for config in configs:
            values = generation.flatten(config)
            if rewrite is not None:
                values = rewrite(values)
                rewritten = generation.unflatten(values)
                if in_place:
                    config.config.clear()
                    config.config.update(rewritten.config)
                else:
                    config = rewritten
            if skipped is not None and skipped(values):
                results.append(
                    BenchmarkResult(
                        config=config,
                        fn=lambda *args, **kwargs: None,
                        perf=math.inf,
                        status="skipped",
                        compile_time=None,
                    )
                )
                continue
            if declined is not None and declined(values):
                # no compile: an error the provider names as declined
                run.declined.append(values)
                batch_declined.append(config)
                results.append(
                    BenchmarkResult(
                        config=config,
                        fn=lambda *args, **kwargs: None,
                        perf=math.inf,
                        status="error",
                        compile_time=None,
                    )
                )
                continue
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
                run.stages.append(desc)
            perf = perf_of(values)
            self._autotune_metrics.num_configs_tested += 1
            if status == "deduplicated" and any(fn is other for other in rejected):
                # the provider rejects a source that failed the check for
                # every config that repeats it
                perf, status = math.inf, "source_rejected"
            elif status == "ok" and wrong is not None and wrong(values):
                # and gives a config whose output is wrong no reading
                perf, status = math.inf, "accuracy_error"
                rejected.append(fn)
            elif not math.isfinite(perf):
                status = "error"
            results.append(
                BenchmarkResult(
                    config=config,
                    fn=fn,
                    perf=perf,
                    status=status,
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

    def test_a_move_says_what_it_sets_together_and_below_which_duration(self):
        move = HeuristicMove(
            "host_tensor_descriptors",
            to=True,
            together=("pid_type",),
            keep=True,
            below_us=5.0,
        )
        self.assertEqual(
            move.describe(),
            [
                "host_tensor_descriptors",
                "to",
                "True",
                "together",
                ["pid_type"],
                "keep",
                "below_us",
                5.0,
            ],
        )
        self.assertEqual(
            HeuristicMove("num_warps", step=1, below_us=2.5).describe(),
            ["num_warps", "step", 1, True, "below_us", 2.5],
        )
        # only a value can be set on several knobs
        for kwargs in ({"step": 1}, {"fill": "pointer"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HeuristicMove("num_warps", together=("block_sizes",), **kwargs)
        # a step that stayed at a tie would be followed to its knob's end
        for follow in (True, False):
            with self.subTest(follow=follow), self.assertRaises(ValueError):
                HeuristicMove("num_warps", step=1, follow=follow, keep=True)
        self.assertEqual(
            HeuristicMove("indexing", fill="pointer", keep=True).describe(),
            ["indexing", "fill", "'pointer'", "keep"],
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
        # the moves of a search behind a sequence are part of the policy
        self.assertEqual(cast("dict", described["policy"])["sequence_moves"], [])
        launch = HeuristicMove("host_tensor_descriptors", to=True, below_us=100.0)
        self.assertEqual(
            dataclasses.replace(policy, sequence_moves=(launch,)).describe()[
                "sequence_moves"
            ],
            [["host_tensor_descriptors", "to", "True", "below_us", 100.0]],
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

    def test_a_move_sets_more_switches_with_its_own_in_one_config(self):
        """A switch and another the policy turns on with it are one timed
        config. A knob the kernel lacks is left out, as is one that is on
        already, and the move is tried only where it changes its own
        switch."""

        def perf(values: list[object]) -> float:
            return 1.0 - 0.1 * (values[PID] is True) - 0.1 * (values[HOST] is True)

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove(
                    "host_tensor_descriptors",
                    to=True,
                    together=("cute_not_in_this_spec", "pid_type"),
                ),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        for seed, timed in (
            (flat(pid=False), [flat(pid=True, host=True)]),
            (flat(pid=True), [flat(pid=True, host=True)]),
            (flat(pid=False, host=True), []),
            (flat(pid=True, host=True), []),
        ):
            with (
                self.subTest(seed=seed),
                patch.dict(FIELD_OVERRIDES, {PID: BooleanFragment()}),
                scripted(
                    perf, seeds=[seed], policy=policy, max_trials=5, restart_batch=0
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(run.timed, [seed, *timed])
                self.assertEqual(
                    ScriptedGeneration(()).flatten(best), timed[0] if timed else seed
                )

    def test_switches_set_together_are_not_tried_again_one_by_one(self):
        """The joint config is slower (one switch costs more than the other
        gains): the incumbent stays, and the move times nothing else."""

        def perf(values: list[object]) -> float:
            return 1.0 - 0.1 * (values[PID] is True) + 0.3 * (values[HOST] is True)

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove(
                    "host_tensor_descriptors", to=True, together=("pid_type",)
                ),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with (
            patch.dict(FIELD_OVERRIDES, {PID: BooleanFragment()}),
            scripted(
                perf,
                seeds=[flat(pid=False)],
                policy=policy,
                max_trials=5,
                restart_batch=0,
            ) as (search, run),
        ):
            best = search.autotune()
        self.assertEqual(run.timed, [flat(pid=False), flat(pid=True, host=True)])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat(pid=False))

    def test_a_kept_move_stays_unless_it_reads_slower(self):
        """A switch that changes nothing by itself and that the next move
        needs: kept, it is the incumbent at a tie (and where it reads slower
        by less than the tolerance), and the next move gains from there. One
        that is slower by more is not kept; nor is a tie without ``keep``.
        The same with the slack of a search that times with events and
        without any, as in one that reads its candidates from the trace:
        there the switch is read beside the incumbent only where it can
        stay."""

        def perf_with(switch_cost: float) -> Callable[[list[object]], float]:
            def perf(values: list[object]) -> float:
                if values[HOST] and values[PID] == "xyz":
                    return 0.7
                return 1.0 + (switch_cost if values[HOST] else 0.0)

            return perf

        cases = (
            (True, 0.0, True),
            (True, 0.005, True),
            (True, 0.02, False),
            (False, 0.0, False),
        )
        for slack in ({}, {"contest_slack_events": 0.0}):
            for keep, switch_cost, kept in cases:
                policy = HeuristicPolicy(
                    moves=(
                        HeuristicMove("host_tensor_descriptors", to=True, keep=keep),
                        HeuristicMove("pid_type", to="xyz"),
                    ),
                    leave=frozenset(key for key, _, _ in FIELDS),
                )
                with (
                    self.subTest(keep=keep, switch_cost=switch_cost, **slack),
                    scripted(
                        perf_with(switch_cost),
                        seeds=[flat()],
                        policy=policy,
                        max_trials=3,
                        restart_batch=0,
                        **slack,
                    ) as (search, run),
                ):
                    best = search.autotune()
                    self.assertEqual(
                        run.timed,
                        [
                            flat(),
                            flat(host=True),
                            flat(host=kept, pid="xyz"),
                        ],
                    )
                    self.assertEqual(
                        [flat(), flat(host=True)] in run.rereads,
                        kept or not slack,
                    )
                    self.assertEqual(
                        ScriptedGeneration(()).flatten(best),
                        flat(host=True, pid="xyz") if kept else flat(),
                    )

    def test_a_kept_move_that_generates_the_incumbents_code_stays(self):
        """A switch that changes no code where the incumbent is, and that
        the next move needs. On a backend that drops source aliases its
        config comes back as the incumbent itself, with nothing to read
        beside it: kept, it stays all the same, and the next move is tried
        with it. It stays on a backend that keeps its aliases as well, where
        the config is read beside the incumbent, at a tie. Without ``keep``
        the next move is tried without the switch on either."""

        def perf(values: list[object]) -> float:
            return 0.7 if values[HOST] and values[PID] == "xyz" else 1.0

        def code(values: list[object]) -> object:
            # the switch changes the code only with xyz
            if values[PID] == "flat":
                return repr([*values[:HOST], *values[HOST + 1 :]])
            return repr(values)

        leave = frozenset(key for key, _, _ in FIELDS)
        for collapse in (True, False):
            for keep in (True, False):
                policy = HeuristicPolicy(
                    moves=(
                        HeuristicMove("host_tensor_descriptors", to=True, keep=keep),
                        HeuristicMove("pid_type", to="xyz"),
                    ),
                    leave=leave,
                )
                with (
                    self.subTest(collapse=collapse, keep=keep),
                    scripted(
                        perf,
                        seeds=[flat()],
                        policy=policy,
                        same_code=code,
                        collapse=collapse,
                        max_trials=3,
                        restart_batch=0,
                    ) as (search, run),
                ):
                    best = search.autotune()
                    self.assertEqual(run.timed, [flat(), flat(host=keep, pid="xyz")])
                    # read beside the incumbent only as a member of its own
                    self.assertEqual(
                        [flat(), flat(host=True)] in run.rereads, not collapse
                    )
                    self.assertEqual(
                        ScriptedGeneration(()).flatten(best),
                        flat(host=True, pid="xyz") if keep else flat(),
                    )
        # Nothing gains from the switch: the search returns the incumbent
        # under the config it was timed with, which is the same code.
        policy = HeuristicPolicy(
            moves=(HeuristicMove("host_tensor_descriptors", to=True, keep=True),),
            leave=leave,
        )
        with scripted(
            lambda values: 1.0,
            seeds=[flat()],
            policy=policy,
            same_code=code,
            collapse=True,
            max_trials=3,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [flat()])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_a_kept_move_that_wins_as_another_configs_member_goes_on_from_it(self):
        """A kept move that sets two switches, the second of which changes
        the code only with more threads. Where a seed has the first switch
        alone, the move's config generates that seed's code: on a backend
        that drops source aliases it comes back as the seed's member, is
        read beside the incumbent as that member and takes the place at the
        tie. The step after it starts from the move's config all the same,
        with both switches, as it does where no seed has that code and the
        config is timed itself."""

        def perf(values: list[object]) -> float:
            return 0.7 if values[PID] is True and values[WARPS] == 8 else 1.0

        def code(values: list[object]) -> object:
            # the second switch changes the code only with more threads
            if values[WARPS] == 4:
                return repr([*values[:PID], *values[PID + 1 :]])
            return repr(values)

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove(
                    "host_tensor_descriptors",
                    to=True,
                    together=("pid_type",),
                    keep=True,
                ),
                HeuristicMove("num_warps", step=1, follow=False),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        seed, with_first = flat(pid=False), flat(pid=False, host=True)
        joint = flat(pid=True, host=True)
        # (the seed that has the move's code is read beside the incumbent
        # once as a seed and once as the move's config)
        for seeds, timed, read_as_seed in (
            ([seed], [seed, joint], 0),
            ([seed, with_first], [seed, with_first], 2),
        ):
            with (
                self.subTest(seeds=len(seeds)),
                patch.dict(FIELD_OVERRIDES, {PID: BooleanFragment()}),
                scripted(
                    perf,
                    seeds=seeds,
                    policy=policy,
                    same_code=code,
                    collapse=True,
                    max_trials=3,
                    restart_batch=0,
                ) as (search, run),
            ):
                best = search.autotune()
                step = flat(pid=True, host=True, warps=8)
                self.assertEqual(run.timed, [*timed, step])
                self.assertEqual(run.rereads.count([seed, with_first]), read_as_seed)
                self.assertEqual(ScriptedGeneration(()).flatten(best), step)

    def test_the_first_batchs_recovery_asks_for_no_config_twice(self):
        """The seed and the config the kernel runs with untuned are one
        config, which the user's filter rewrites to one that does not run.
        The recovery knows the seed by what was asked for, not only by what
        it was timed as: it does not time the untuned config, and the trial
        that is left goes to a random config, which runs."""

        def fewer_threads(values: list[object]) -> list[object]:
            values[WARPS] = 8 if values[WARPS] == 32 else values[WARPS]
            return values

        with scripted(
            lambda values: math.inf if values[WARPS] == 8 else 1.0,
            seeds=[flat(warps=32)],
            default=flat(warps=32),
            draws=[flat(warps=4)],
            rewrite=fewer_threads,
            max_trials=2,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [flat(warps=8), flat(warps=4)])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat(warps=4))

    def test_the_recovery_times_an_untuned_config_the_first_batch_left_out(self):
        """The config the kernel runs with untuned is one of the seeds, and
        the first batch does not get to it (the time budget stops the batch
        after a seed that does not run). It was asked for and not tried: the
        recovery times it, and the search returns it."""
        left_out = [flat()]

        def not_attempted(values: list[object]) -> bool:
            # the first time it is asked for
            if values in left_out:
                left_out.remove(values)
                return True
            return False

        with scripted(
            lambda values: 1.0 if values == flat() else math.inf,
            seeds=[flat(b0=2), flat()],
            skipped=not_attempted,
            max_trials=2,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [flat(b0=2), flat()])
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

    def test_a_kept_move_stays_on_a_config_the_first_batchs_recovery_timed(self):
        """No seed runs, nor does the config the kernel runs with untuned:
        the first batch goes on to random configs, and times the switch's
        config among them, which generates the code of the one that becomes
        the incumbent. The search asked for that config as it asks for a
        move's: the kept move finds it known, as the incumbent itself, and
        stays, and the next move is tried with the switch."""

        def perf(values: list[object]) -> float:
            if values[B0] != 8:
                return math.inf
            return 0.7 if values[HOST] and values[PID] == "xyz" else 1.0

        def code(values: list[object]) -> object:
            # the switch changes the code only with xyz
            if values[PID] == "flat":
                return repr([*values[:HOST], *values[HOST + 1 :]])
            return repr(values)

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("host_tensor_descriptors", to=True, keep=True),
                HeuristicMove("pid_type", to="xyz"),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with scripted(
            perf,
            seeds=[flat(b0=2)],
            default=flat(b0=1),
            draws=[flat(), flat(host=True)],
            policy=policy,
            same_code=code,
            collapse=True,
            max_trials=4,
            restart_batch=2,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            run.timed,
            [flat(b0=2), flat(b0=1), flat(), flat(host=True, pid="xyz")],
        )
        self.assertEqual(
            ScriptedGeneration(()).flatten(best), flat(host=True, pid="xyz")
        )

    def test_a_kept_move_whose_change_is_undone_changes_nothing(self):
        """A kept move asks for more threads than the loop has elements and
        is timed with the count the incumbent has: the backend settles the
        config to it, or the user's filter rewrites it, and the rewritten
        config (the incumbent's code again) is what is benchmarked. That is
        the incumbent's own config: the step after the move starts from the
        count the incumbent runs with, not from the one asked for. Asked
        for a second time, the config is known under the name it was asked
        by, which a filter that edits the config it is given does not
        change: it is not benchmarked again."""

        def fits(values: list[object]) -> list[object]:
            # no more threads than the first loop has elements
            values[WARPS] = min(cast("int", values[WARPS]), cast("int", values[B0]))
            return values

        more_threads = HeuristicMove("num_warps", to=32, keep=True)
        policy = HeuristicPolicy(
            moves=(
                more_threads,
                more_threads,
                HeuristicMove("num_warps", step=-1, follow=False),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        dropped = {"same_code": repr, "collapse": True}
        # how the change is undone, and the batches the three moves time
        # (the backend's config is the incumbent's before any batch)
        undone: dict[str, tuple[dict[str, Any], int]] = {
            "by the backend": ({"repair": fits}, 1),
            "by the filter": ({"rewrite": fits, **dropped}, 2),
            "by the filter, in place": (
                {"rewrite": fits, "in_place": True, **dropped},
                2,
            ),
            "by the filter, aliases kept": ({"rewrite": fits, "same_code": repr}, 2),
        }
        for name, (how, batches) in undone.items():
            with (
                self.subTest(name),
                scripted(
                    lambda values: 0.8 if values[WARPS] == 4 else 1.0,
                    seeds=[flat(warps=8)],
                    policy=policy,
                    max_trials=3,
                    restart_batch=0,
                    **how,
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(run.timed, [flat(warps=8), flat(warps=4)])
                self.assertEqual(run.batches.count("Moves"), batches)
                self.assertEqual(ScriptedGeneration(()).flatten(best), flat(warps=4))

    def test_a_config_names_what_it_was_timed_as_not_what_another_settled_to(self):
        """A filter that makes 32 threads of 16, and 8 of 32. The seed with
        16 comes back with 32, which generates the incumbent's code; the
        seed with 32, where there is one, is timed with 8, which is slower.
        Neither makes 32 the incumbent's config for a kept move to 32. Where
        the search timed 32 itself, the move gets that config, which stays
        out. Where it only saw another config settle to 32, it does not
        know what the filter makes of 32: nothing stays. Either way the
        step after the move starts from the incumbent's own thread count."""

        def rewrite(values: list[object]) -> list[object]:
            values[WARPS] = {32: 8, 16: 32}.get(
                cast("int", values[WARPS]), values[WARPS]
            )
            return values

        def code(values: list[object]) -> object:
            # 32 threads generate the code of 4
            return repr(flat(warps=4) if values[WARPS] == 32 else values)

        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("num_warps", to=32, keep=True),
                HeuristicMove("num_warps", step=-1, follow=False),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        readings = {8: 1.2, 2: 0.8}
        for seeds, timed in (
            (
                [flat(warps=4), flat(warps=32), flat(warps=16)],
                [flat(warps=4), flat(warps=8), flat(warps=2)],
            ),
            ([flat(warps=4), flat(warps=16)], [flat(warps=4), flat(warps=2)]),
        ):
            with (
                self.subTest(seeds=seeds),
                scripted(
                    lambda values: readings.get(cast("int", values[WARPS]), 1.0),
                    seeds=seeds,
                    policy=policy,
                    rewrite=rewrite,
                    same_code=code,
                    collapse=True,
                    max_trials=3,
                    seed_trials=3,
                    restart_batch=0,
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(run.timed, timed)
                self.assertEqual(ScriptedGeneration(()).flatten(best), flat(warps=2))

    def test_a_kept_move_reads_again_what_was_only_not_faster(self):
        """The config of a kept move is one of two seeds, so the seeds'
        contest reads it beside the other first, where it has to read
        faster. At a tie there (or slower by less than the tolerance) it
        lost, and the kept move reads it again by its own rule: it stays,
        and the next move gains from it. One that read slower by the
        tolerance is not read again, nor is one whose move is not kept."""

        def perf_with(switch_cost: float) -> Callable[[list[object]], float]:
            def perf(values: list[object]) -> float:
                if values[HOST] and values[PID] == "xyz":
                    return 0.7
                return 1.0 + (switch_cost if values[HOST] else 0.0)

            return perf

        for keep, switch_cost, kept in (
            (True, 0.0, True),
            (True, 0.005, True),
            (True, 0.03, False),
            (False, 0.0, False),
        ):
            policy = HeuristicPolicy(
                moves=(
                    HeuristicMove("host_tensor_descriptors", to=True, keep=keep),
                    HeuristicMove("pid_type", to="xyz"),
                ),
                leave=frozenset(key for key, _, _ in FIELDS),
            )
            with (
                self.subTest(keep=keep, switch_cost=switch_cost),
                scripted(
                    perf_with(switch_cost),
                    seeds=[flat(), flat(host=True)],
                    policy=policy,
                    max_trials=3,
                    seed_trials=2,
                    restart_batch=0,
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(
                    run.timed, [flat(), flat(host=True), flat(host=kept, pid="xyz")]
                )
                self.assertEqual(
                    run.rereads.count([flat(), flat(host=True)]), 2 if kept else 1
                )
                self.assertEqual(
                    ScriptedGeneration(()).flatten(best),
                    flat(host=True, pid="xyz") if kept else flat(),
                )

    def test_a_place_taken_at_a_tie_is_taken_again_by_a_kept_move_only(self):
        """A config that took an incumbent's place takes it again without a
        reading wherever that incumbent is searched from again (the start of
        a branch, a search that starts its stages over). One that took it at
        a tie, as a kept move, takes it again as that move and not from a
        step that has to read faster: beside that incumbent it did not. One
        that read faster for the kept move takes it again from any step,
        also where an earlier reading of the two was a tie."""
        policy = HeuristicPolicy(
            moves=(HeuristicMove("host_tensor_descriptors", to=True, keep=True),),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        for seeds, beside, by_any_step in (
            ([flat()], [1.0], False),
            ([flat()], [0.9], True),
            # the seeds' contest reads the two first, at a tie
            ([flat(), flat(host=True)], [1.0, 0.9], True),
        ):
            readings = list(beside)

            def reread(values: list[object], readings: list[float] = readings) -> float:
                if not values[HOST]:
                    return 1.0
                return readings.pop(0) if len(readings) > 1 else readings[0]

            with (
                self.subTest(seeds=len(seeds), beside=beside),
                scripted(
                    lambda values: 1.0,
                    seeds=seeds,
                    policy=policy,
                    reread=reread,
                    max_trials=3,
                    restart_batch=0,
                ) as (search, run),
            ):
                search.autotune()
                members = {repr(m.flat_values): m for m in search.population}
                seed, switch = members[repr(flat())], members[repr(flat(host=True))]
                self.assertIs(search._incumbent, switch)
                read = len(run.rereads)
                search._incumbent = seed
                self.assertEqual(search._contest([switch]), by_any_step)
                self.assertIs(search._incumbent, switch if by_any_step else seed)
                search._incumbent = seed
                self.assertTrue(search._contest([switch], keep=True))
                self.assertIs(search._incumbent, switch)
                # (both were answered by the readings the search took)
                self.assertEqual(len(run.rereads), read)

    def test_a_move_for_short_kernels_waits_for_a_short_incumbent(self):
        """``below_us`` is a bound on the incumbent's candidate reading, in
        microseconds of a reading in milliseconds: the move is tried below
        it, and not in a search whose readings are no durations."""
        policy = HeuristicPolicy(
            moves=(HeuristicMove("host_tensor_descriptors", to=True, below_us=5.0),),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        for seed_ms, unit, tried in (
            (0.004, "ms", True),
            (0.005, "ms", False),
            (0.3, "ms", False),
            (0.004, "ratio", False),
        ):

            def perf(values: list[object], seed_ms: float = seed_ms) -> float:
                return seed_ms * (0.7 if values[HOST] else 1.0)

            with (
                self.subTest(seed_ms=seed_ms, unit=unit),
                patch.object(
                    HeuristicSearch,
                    "performance_unit",
                    new_callable=PropertyMock,
                    return_value=unit,
                ),
                scripted(
                    perf, seeds=[flat()], policy=policy, max_trials=4, restart_batch=0
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(
                    run.timed, [flat(), flat(host=True)] if tried else [flat()]
                )
                self.assertEqual(
                    ScriptedGeneration(()).flatten(best),
                    flat(host=True) if tried else flat(),
                )

    def test_a_short_kernel_move_is_due_once_the_incumbent_is_short(self):
        """The bound is read when the move's turn comes, on the incumbent of
        that moment: an earlier move that brought it below the bound makes
        the move due, and so does a branch whose start reads below it, for
        the moves of that branch."""
        short = HeuristicMove("host_tensor_descriptors", to=True, below_us=5.0)
        leave = frozenset(key for key, _, _ in FIELDS)

        def perf(values: list[object]) -> float:
            reading = 0.006 if values[PID] == "flat" else 0.004
            return reading * (0.7 if values[HOST] else 1.0)

        for name, policy in (
            (
                "an earlier move",
                HeuristicPolicy(
                    moves=(HeuristicMove("pid_type", to="xyz"), short), leave=leave
                ),
            ),
            (
                # the seed is too long for the move; the branch's start is not
                "a branch",
                HeuristicPolicy(
                    moves=(short,), leave=leave, branch_keys=("pid_type",), geometry=()
                ),
            ),
        ):
            with (
                self.subTest(name),
                scripted(
                    perf, seeds=[flat()], policy=policy, max_trials=3, restart_batch=0
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(
                    run.timed, [flat(), flat(pid="xyz"), flat(pid="xyz", host=True)]
                )
                self.assertEqual(
                    ScriptedGeneration(()).flatten(best), flat(pid="xyz", host=True)
                )

    def test_sequence_moves_lead_where_the_trace_reads_behind_a_sequence(self):
        """A policy's sequence moves are tried, ahead of its other moves, in
        a search that is timed behind a sequence's work and reads its
        candidates from the CUDA activity trace: there a reading holds the
        gap between the two launches. They are tried in no other search:
        not in one that kept CUDA events behind the work, where the gap
        does not show, not in one timed behind the work in the ``cycle``
        regime, whose worker reads CUDA-graph replays of cycles whichever
        timer the search settled on, and not in one timed alone, whichever
        timer reads it. A sequence move with a bound waits for a short
        incumbent like any other move. (A search behind a sequence takes
        its readings in the benchmark worker, which a scripted search does
        not start: the test leaves the search with what the first batch of
        such a search leaves it with, the prelude it was made behind and
        its timer.)"""
        launch = HeuristicMove("host_tensor_descriptors", to=True)
        prelude = BenchmarkPrelude((PreludeStep(lambda: None, ()),), ())
        leave = frozenset(key for key, _, _ in FIELDS)

        def perf(values: list[object]) -> float:
            reading = 0.02 * (0.9 if values[PID] == "xyz" else 1.0)
            return reading * (0.7 if values[HOST] else 1.0)

        for behind, traced, regime, move, tried in (
            (True, True, "flush", launch, True),
            (True, False, "flush", launch, False),
            (False, True, "flush", launch, False),
            (False, False, "flush", launch, False),
            # in cycles, whichever timer the search settled on
            (True, True, "cycle", launch, False),
            (True, False, "cycle", launch, False),
            # 20 us: under a bound of 25 us, at one of 20 us
            (True, True, "flush", dataclasses.replace(launch, below_us=25.0), True),
            (True, True, "flush", dataclasses.replace(launch, below_us=20.0), False),
        ):
            policy = HeuristicPolicy(
                moves=(HeuristicMove("pid_type", to="xyz"),),
                sequence_moves=(move,),
                leave=leave,
            )

            def settle(
                self: HeuristicSearch,
                members: list[PopulationMember],
                visited: object = None,
                behind: bool = behind,
                traced: bool = traced,
            ) -> None:
                self._benchmark_prelude = prelude if behind else None
                self.traces_candidates = traced

            with (
                self.subTest(
                    behind=behind,
                    traced=traced,
                    regime=regime,
                    below_us=move.below_us,
                ),
                patch.object(
                    HeuristicSearch,
                    "_settle_candidate_timer",
                    autospec=True,
                    side_effect=settle,
                ),
                # (the setting of the kernel the search is made for)
                patch.dict(os.environ, {"HELION_AUTOTUNE_PRELUDE_REGIME": regime}),
                scripted(
                    perf, seeds=[flat()], policy=policy, max_trials=3, restart_batch=0
                ) as (search, run),
            ):
                self.assertEqual(search.settings.autotune_prelude_regime, regime)
                best = search.autotune()
                self.assertIs(
                    search._reads_launch_gaps(),
                    behind and traced and regime == "flush",
                )
                self.assertEqual(
                    run.timed,
                    [flat(), flat(host=True), flat(host=True, pid="xyz")]
                    if tried
                    else [flat(), flat(pid="xyz")],
                )
                self.assertEqual(run.stages[1:], ["Moves"] * (len(run.timed) - 1))
                self.assertEqual(
                    ScriptedGeneration(()).flatten(best),
                    flat(host=True, pid="xyz") if tried else flat(pid="xyz"),
                )

    def test_sequence_moves_lead_the_moves_of_a_branch(self):
        """A branch tries the policy's moves from its start, and the
        sequence moves ahead of them where the search's readings hold the
        launch gap: a structure the seeds lack gets the launch move as the
        seeds' structure did."""
        launch = HeuristicMove("host_tensor_descriptors", to=True)
        prelude = BenchmarkPrelude((PreludeStep(lambda: None, ()),), ())
        policy = HeuristicPolicy(
            sequence_moves=(launch,),
            leave=frozenset(key for key, _, _ in FIELDS),
            branch_keys=("pid_type",),
            geometry=(),
        )

        def perf(values: list[object]) -> float:
            # the launch loses on the seed's structure and wins on ``xyz``
            if values[PID] == "flat":
                return 0.02 * (1.2 if values[HOST] else 1.0)
            if values[PID] == "xyz":
                return 0.021 * (0.7 if values[HOST] else 1.0)
            return 0.05

        def settle(
            self: HeuristicSearch,
            members: list[PopulationMember],
            visited: object = None,
        ) -> None:
            self._benchmark_prelude = prelude
            self.traces_candidates = True

        with (
            patch.object(
                HeuristicSearch,
                "_settle_candidate_timer",
                autospec=True,
                side_effect=settle,
            ),
            # (the setting of the kernel the search is made for)
            patch.dict(os.environ, {"HELION_AUTOTUNE_PRELUDE_REGIME": "flush"}),
            scripted(
                perf, seeds=[flat()], policy=policy, max_trials=4, restart_batch=0
            ) as (search, run),
        ):
            best = search.autotune()
        self.assertEqual(
            run.timed,
            [flat(), flat(host=True), flat(pid="xyz"), flat(pid="xyz", host=True)],
        )
        self.assertEqual(run.stages[1:], ["Moves", "Branch", "Moves"])
        self.assertEqual(
            ScriptedGeneration(()).flatten(best), flat(pid="xyz", host=True)
        )

    def test_a_branch_with_nothing_left_to_try_ends(self):
        """A branch goes on, a lot of trials at a time, while the last lot
        made it faster by ``branch_progress``. A lot that timed nothing and
        left the branch where it was ends it whatever progress is asked
        for: with none asked for, such a lot would follow the other for
        ever."""
        policy = HeuristicPolicy(
            leave=frozenset(key for key, _, _ in FIELDS),
            branch_keys=("pid_type",),
            geometry=(),
        )
        for branch_progress in (0.0, 0.1):
            walks = 0
            with (
                self.subTest(branch_progress=branch_progress),
                scripted(
                    lambda values: 1.0,
                    seeds=[flat()],
                    policy=policy,
                    max_trials=4,
                    restart_batch=0,
                    branch_progress=branch_progress,
                ) as (search, run),
            ):
                walk = search._walk

                def counted(
                    coordinates: Sequence[int],
                    passes: int,
                    walk: Callable[..., None] = walk,
                ) -> None:
                    nonlocal walks
                    walks += 1
                    if walks > 50:
                        raise AssertionError("the branch does not end")
                    walk(coordinates, passes)

                with patch.object(search, "_walk", counted):
                    search.autotune()
                self.assertEqual(
                    run.timed,
                    [flat(), flat(pid="xyz"), flat(pid="persistent_blocked")],
                )
                self.assertEqual(search.stopped_because, "stages done")

    def test_a_config_that_fails_its_accuracy_check_is_never_the_incumbent(self):
        """A move whose config would read at half the time and computes the
        wrong result: it is timed and counted, has no reading, is never read
        beside the incumbent and is not returned; the move after it starts
        from the seed. The same for a move that stays unless it reads slower
        (no reading is not a tie), and for a seed. A config that repeats the
        code of one that failed is rejected with it, which costs nothing."""

        def perf(values: list[object]) -> float:
            return bowl(values) * (0.5 if values[HOST] else 1.0)

        def wrong(values: list[object]) -> bool:
            return bool(values[HOST])

        def one_wrong_kernel(values: list[object]) -> object:
            return "wrong" if values[HOST] else repr(values)

        def wrong_as_timed(values: list[object]) -> bool:
            # (a config that repeats rejected code is not checked again)
            assert values != flat(host=True)
            return wrong(values)

        for keep, seeds, code, checked, timed in (
            (False, [flat()], None, wrong, [flat(), flat(host=True), flat(pid="xyz")]),
            (True, [flat()], None, wrong, [flat(), flat(host=True), flat(pid="xyz")]),
            (
                False,
                [flat(host=True), flat()],
                None,
                wrong,
                [flat(host=True), flat(), flat(pid="xyz")],
            ),
            # the move's config repeats the code of the wrong seed
            (
                False,
                [flat(), flat(host=True), flat(host=True, pid="xyz")],
                one_wrong_kernel,
                wrong_as_timed,
                [flat(), flat(host=True, pid="xyz"), flat(pid="xyz")],
            ),
        ):
            policy = HeuristicPolicy(
                moves=(
                    HeuristicMove("host_tensor_descriptors", to=True, keep=keep),
                    HeuristicMove("pid_type", to="xyz"),
                ),
                leave=frozenset(key for key, _, _ in FIELDS),
            )
            with (
                self.subTest(keep=keep, seeds=seeds),
                scripted(
                    perf,
                    seeds=seeds,
                    policy=policy,
                    wrong=checked,
                    same_code=code,
                    max_trials=3,
                    seed_trials=2,
                    restart_batch=0,
                ) as (search, run),
            ):
                incumbents: list[list[object]] = []
                contest = search._contest

                def watched(
                    candidates: Sequence[PopulationMember | None],
                    *,
                    keep: bool = False,
                    search: HeuristicSearch = search,
                    incumbents: list[list[object]] = incumbents,
                    contest: Callable[..., bool] = contest,
                ) -> bool:
                    won = contest(candidates, keep=keep)
                    assert search._incumbent is not None
                    incumbents.append(list(search._incumbent.flat_values))
                    return won

                with patch.object(search, "_contest", watched):
                    best = search.autotune()
                self.assertEqual(run.timed, timed)
                self.assertEqual(search._timed, 3)
                self.assertTrue(incumbents)
                self.assertFalse(any(wrong(values) for values in incumbents))
                self.assertFalse(
                    any(wrong(values) for members in run.rereads for values in members)
                )
                self.assertEqual(ScriptedGeneration(()).flatten(best), flat(pid="xyz"))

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

    def test_configs_the_backend_declines_are_not_counted(self):
        """Seeds the backend declines when it generates their code cost no
        compile: the seeds behind them take their trials, in the first batch
        and after it. So does a move the backend declines."""
        seeds = [flat(b0=1 << i) for i in range(7)]
        order = list(most_different_first(seeds))
        policy = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        with scripted(
            bowl,
            seeds=seeds,
            policy=policy,
            declined=lambda values: values in (order[1], order[2], order[4]),
            max_trials=4,
            seed_trials=4,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed, [order[0], order[3], order[5], order[6]])
        self.assertEqual(run.declined, [order[1], order[2], order[4]])
        self.assertEqual(run.batch_sizes[:3], [4, 2, 1])
        self.assertEqual(search._timed, 4)

        moves = HeuristicPolicy(
            moves=(
                HeuristicMove("host_tensor_descriptors", to=True),
                HeuristicMove("pid_type", to="xyz"),
                HeuristicMove("num_warps", step=1, follow=False),
            ),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        with scripted(
            bowl,
            seeds=[flat()],
            policy=moves,
            declined=lambda values: bool(values[HOST]),
            max_trials=3,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [flat(), flat(pid="xyz"), flat(pid="xyz", warps=8)])
        self.assertEqual(run.declined, [flat(host=True)])
        self.assertEqual(search._timed, 3)
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat(pid="xyz", warps=8))

    def test_no_more_declined_configs_are_free_than_the_budget_has_trials(self):
        """A kernel whose backend declines every seed but the first: four
        of them are free under a budget of four, the next ones are counted
        as failed trials were, and the search ends. Its log says how many
        were declined and how many of those were free."""
        others = [
            flat(b0=1 << i, b1=1 << j)
            for i in range(5)
            for j in range(4)
            if (1 << i, 1 << j) != (8, 8)
        ]
        self.assertEqual(len(others), 19)
        policy = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        with (
            scripted(
                bowl,
                seeds=[flat(), *others],
                policy=policy,
                declined=lambda values: values != flat(),
                max_trials=4,
                seed_trials=4,
                restart_batch=0,
            ) as (search, run),
            patch.object(AutotuningLogger, "__call__", autospec=True) as log,
        ):
            best = search.autotune()
        self.assertEqual(run.timed, [flat()])
        # four free ones, then three that take the trials that are left
        self.assertEqual(len(run.declined), 7)
        self.assertEqual(search._timed, 4)
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())
        (stops,) = (
            call.args[1]
            for call in log.call_args_list
            if str(call.args[1]).startswith("HeuristicSearch stops")
        )
        self.assertIn(
            "after 4 timed configs (7 declined by the backend, 4 of them not "
            "counted) in 1 round(s)",
            stops,
        )

    def test_every_attempt_at_a_declined_config_is_one_of_the_free_ones(self):
        """A user's filter can hand the benchmark one config in the place of
        many candidates. Where the backend declines it, its code is
        generated for each of them: three attempts are free under a budget
        of three and the next ones are counted, though all are one config."""
        pinned = flat(host=True)
        others = [flat(b0=1 << i, b1=1, host=True) for i in range(7)]
        policy = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        with scripted(
            bowl,
            seeds=[flat(), *others],
            policy=policy,
            rewrite=lambda values: pinned if values[HOST] else values,
            declined=lambda values: bool(values[HOST]),
            max_trials=3,
            seed_trials=8,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed, [flat()])
        # three free attempts, then two that take the trials that are left
        self.assertEqual(run.declined, [pinned] * 5)
        self.assertEqual(search._timed, 3)
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

        # A candidate with that config that the batch never attempted (the
        # time budget ended it) is no attempt.
        with scripted(bowl, seeds=[flat()], max_trials=3) as (search, run):
            search._declined_limit = 3
            tried, left_out = (search.make_unbenchmarked(pinned) for _ in range(2))
            assert tried is not None and left_out is not None
            tried.status, left_out.status = "error", "skipped"
            search.benchmark_provider = cast(
                "Any", SimpleNamespace(batch_declined_configs=[tried.config])
            )
            search._note_declined([tried, left_out])
            self.assertEqual(list(search._uncounted.values()), [tried])
            self.assertEqual(search._declined_seen, 1)

    def test_leftover_seeds_behind_declined_ones_take_the_trial_that_is_left(self):
        """The seeds stage leaves one trial, and the backend declines the
        next four seeds: each is a batch of the leftover that timed nothing,
        and the seed behind them still takes the trial."""
        seeds = [flat(b0=1 << i) for i in range(4)] + [
            flat(b0=1 << i, b1=1) for i in range(4)
        ]
        order = list(most_different_first(seeds))
        policy = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        with scripted(
            bowl,
            seeds=seeds,
            policy=policy,
            declined=lambda values: values in order[3:7],
            max_trials=4,
            seed_trials=3,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed, [*order[:3], order[7]])
        self.assertEqual(run.declined, order[3:7])
        self.assertEqual(run.batch_sizes, [3, 1, 1, 1, 1, 1])
        self.assertEqual(search._timed, 4)

    def test_a_declined_first_batch_leaves_the_budget_to_the_recovery(self):
        """Every seed is declined: the untuned config is timed, within a
        budget the declined seeds did not use."""
        seeds = [flat(b0=64), flat(b0=32), flat(b0=16)]
        with scripted(
            bowl,
            seeds=seeds,
            declined=lambda values: values in seeds,
            max_trials=1,
            seed_trials=3,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.declined, [seeds[0]])
        self.assertEqual(run.timed, [flat()])
        self.assertEqual(run.batches[:2], ["Initial population", "Untuned config"])
        self.assertEqual(search._timed, 1)
        self.assertEqual(ScriptedGeneration(()).flatten(best), flat())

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


# The flat coordinates of a scripted kernel with two loops that a config lays
# out on threads: a size, a thread count and a lane width each, a switch that
# merges the two loops into one, read at the second loop's width, and a knob
# that is none of an axis's.
LOOP_FIELDS: list[tuple[str, int | None, ConfigSpecFragment]] = [
    ("block_sizes", 0, PowerOfTwoFragment(1, 256, 16)),
    ("block_sizes", 1, PowerOfTwoFragment(1, 256, 16)),
    ("num_threads", 0, NumThreadsFragment(64)),
    ("num_threads", 1, NumThreadsFragment(64)),
    ("lane_widths", 0, EnumFragment((1, 2, 4, 8))),
    ("lane_widths", 1, EnumFragment((1, 2, 4, 8))),
    ("flatten_loops", 0, BooleanFragment()),
    ("pid_type", None, EnumFragment(("flat", "xyz"))),
]
S0, S1, T0, T1, W0, W1, MERGE, LOOP_PID = range(len(LOOP_FIELDS))
LOOP_AXES = tuple(
    LoopAxis(
        threads=("num_threads", position),
        size=("block_sizes", position),
        width=("lane_widths", position),
        merged=("flatten_loops", 0),
        merged_width=("lane_widths", 1),
    )
    for position in (0, 1)
)
LOOP_POLICY = HeuristicPolicy(axes=LOOP_AXES)


def loops(
    s0: int = 16,
    t0: int = 8,
    w0: int = 2,
    s1: int = 1,
    t1: int = 0,
    w1: int = 1,
    merge: bool = False,
    pid: str = "flat",
) -> list[object]:
    """A flat config over ``LOOP_FIELDS``: by default a first loop of 16
    elements on 8 threads, each reading its 2 at once, and a second loop of
    one element on automatic threads."""
    return [s0, s1, t0, t1, w0, w1, merge, pid]


def lane_loops(values: list[object]) -> list[tuple[int, int, int]]:
    """(threads, elements per thread, effective width) of the lane loops a
    backend makes of a config over ``LOOP_FIELDS``: automatic threads are
    one per element (64 at most), merged loops are one loop read at the
    width of the last, and a width that does not divide the lane loop is
    ignored."""
    s0, s1, t0, t1, w0, w1, merge, _pid = cast("list[int]", values)
    t0, t1 = t0 or min(s0, 64), t1 or min(s1, 64)
    found = [(t0 * t1, (s0 * s1) // (t0 * t1), w1)]
    if not merge:
        found = [(t0, s0 // t0, w0), (t1, s1 // t1, w1)]
    return [
        (threads, lanes, width if lanes % width == 0 else 1)
        for threads, lanes, width in found
    ]


def lane_cost(threads_at: int, lanes_at: int) -> Callable[[list[object]], float]:
    """Readings of a kernel that is fastest with its first lane loop on
    ``threads_at`` threads walking ``lanes_at`` elements each, read at full
    width, and with its second loop left alone."""

    def cost(values: list[object]) -> float:
        threads, lanes, width = lane_loops(values)[0]
        return (
            1.0
            + 0.1 * abs(math.log2(threads / threads_at))
            + 0.3 * abs(math.log2(lanes / lanes_at))
            + 0.2 * math.log2(lanes / width)
            + 0.05 * (values[S1] != 1 and not values[MERGE])
        )

    return cost


def ignored_width(values: list[object]) -> bool:
    """Whether a config sets a lane loop a width the backend ignores."""
    return any(
        lanes > 1 and lanes % cast("int", width)
        for (_, lanes, _), width in zip(
            lane_loops(values),
            [values[W1]] if values[MERGE] else [values[W0], values[W1]],
            strict=True,
        )
    )


def timed_in(run: Run, stage: str) -> list[list[object]]:
    """The configs ``run`` timed in the batches of ``stage``."""
    return [
        values
        for values, timed_stage in zip(run.timed, run.stages, strict=True)
        if timed_stage == stage
    ]


def geometry_steps(run: Run) -> list[list[object]]:
    return timed_in(run, "Geometry")


class TestGeometry(unittest.TestCase):
    """The geometry stage and the widths every step keeps fitting, on
    ``LOOP_FIELDS``."""

    def test_a_tile_step_moves_size_and_threads_together(self):
        """Twice the threads alone leave one element per thread, twice the
        size alone a lane loop of four: only both together are faster, and
        are followed while they are."""
        cost = lane_cost(threads_at=32, lanes_at=2)
        with scripted(
            cost,
            seeds=[loops()],
            fields=LOOP_FIELDS,
            policy=LOOP_POLICY,
            max_trials=48,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            run.timed[:6],
            [
                loops(),
                loops(s0=32, t0=16),
                loops(s0=64, t0=32),
                # as far as it helps; the tile down is a config timed before
                loops(s0=128, t0=64),
                # the lane loop up, by the size and by the threads, with
                # the width it was read at in full
                loops(s0=128, t0=32, w0=4),
                loops(s0=64, t0=16, w0=4),
            ],
        )
        self.assertEqual(run.stages[1:6], ["Geometry"] * 5)
        self.assertEqual(geometry_steps(run), run.timed[1:6])
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best),
            loops(s0=64, t0=32),
        )
        # without the axes the search never leaves the seed's geometry
        with scripted(
            cost, seeds=[loops()], fields=LOOP_FIELDS, max_trials=60, restart_batch=0
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best)[:W1], loops()[:W1]
        )

    def test_a_lane_loop_grows_with_the_width_it_was_read_at_in_full(self):
        """More elements per thread at the same width lose, and so does a
        width the lane loop does not have yet: the size step takes both."""
        with scripted(
            lane_cost(threads_at=8, lanes_at=8),
            seeds=[loops()],
            fields=LOOP_FIELDS,
            policy=LOOP_POLICY,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            geometry_steps(run),
            [
                loops(s0=32, t0=16),
                loops(s0=8, t0=4),
                loops(s0=32, w0=4),
                loops(s0=64, w0=8),
                # (no wider width to read 16 elements at: that size step is
                # the walk's; from here the tile steps)
                loops(s0=128, t0=16, w0=8),
                loops(s0=32, t0=4, w0=8),
            ],
        )
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best),
            loops(s0=64, w0=8),
        )

    def test_a_split_step_moves_the_threads_of_a_loop_no_knob_sizes(self):
        """A loop without a size knob holds its extent: its lane loop grows
        by halving the threads, with its width."""
        row = LoopAxis(threads=("num_threads", 0), width=("lane_widths", 0), extent=64)

        def cost(values: list[object]) -> float:
            threads, width = cast("int", values[T0]), cast("int", values[W0])
            lanes = 64 // (threads or 64)
            return 1.0 + 0.1 * abs(math.log2(lanes / 4)) + 0.2 * (width != lanes)

        with scripted(
            cost,
            seeds=[loops(t0=32)],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(axes=(row,)),
            max_trials=24,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            run.timed[:3],
            [loops(t0=32), loops(t0=16, w0=4), loops(t0=8, w0=8)],
        )
        self.assertEqual(geometry_steps(run), run.timed[1:3])
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best),
            loops(t0=16, w0=4),
        )

    def test_threads_leave_automatic_only_where_no_seed_chose_them(self):
        """The knob's only value next to automatic is one thread. On a
        kernel without compiler seeds, where nothing chose automatic, the
        stage takes the count it stands for and steps from that: the lane
        loop up by the size (the threads stay as many) and by the threads.
        A seed's automatic count is the compiler's choice: its only steps
        are the size alone, which the walk makes."""
        start = ScriptedGeneration((), fields=LOOP_FIELDS).default_flat()
        self.assertEqual(start, loops(t0=0, w0=1, s1=16))
        target = loops(t0=8, w0=2, s1=16)

        def cost(values: list[object]) -> float:
            return 0.9 if values == target else 1.0

        with scripted(
            cost, fields=LOOP_FIELDS, policy=LOOP_POLICY, max_trials=60, restart_batch=0
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            geometry_steps(run)[:3],
            [
                loops(s0=32, t0=16, w0=2, s1=16),
                loops(t0=0, w0=1, s1=32, t1=16, w1=2),
                target,
            ],
        )
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best), target
        )
        with scripted(
            cost,
            seeds=[start],
            fields=LOOP_FIELDS,
            policy=LOOP_POLICY,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(geometry_steps(run), [])
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best), start
        )

    def test_a_size_past_the_extent_is_the_extent(self):
        """A size of a loop's extent or more holds the whole loop: twice
        that is no step, and half of it starts from the extent (which is
        more than one value down the knob, so the walk does not make it)."""
        row = dataclasses.replace(LOOP_AXES[0], extent=32)
        with scripted(
            lambda values: 1.0,
            seeds=[loops(s0=128, t0=16)],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(axes=(row,)),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(
            geometry_steps(run),
            [
                # 32 elements on 16 threads: half of both, and no tile up
                loops(s0=16, t0=8),
                # the lane loop of two, read in full, up by the threads
                loops(s0=128, t0=8, w0=4),
                # and down by the size
                loops(s0=16, t0=16),
            ],
        )

    def test_every_step_keeps_a_width_that_divides_its_lane_loop(self):
        """A policy move and the walk's steps that halve a lane loop take
        the widest width that still divides it: none of them times a config
        whose width the backend ignores, which reads as the scalar loop."""
        cost = lane_cost(threads_at=4, lanes_at=4)
        seed = loops(t0=4, w0=4)
        policy = HeuristicPolicy(
            moves=(
                HeuristicMove("block_sizes", step=-1),
                HeuristicMove("num_threads", step=1),
            ),
            axes=LOOP_AXES,
        )
        with scripted(
            cost,
            seeds=[seed],
            fields=LOOP_FIELDS,
            policy=policy,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed[1:3], [loops(s0=8, t0=4, w0=2), loops(t0=8, w0=2)])
        self.assertEqual([v for v in run.timed if ignored_width(v)], [])
        self.assertEqual(ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best), seed)
        # the same search without the axes times those steps as they are
        with scripted(
            cost,
            seeds=[seed],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(moves=policy.moves),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[1:3], [loops(s0=8, t0=4, w0=4), loops(t0=8, w0=4)])
        # a loop the step leaves one element per thread keeps its width:
        # nothing reads it
        with scripted(
            cost, seeds=[loops()], fields=LOOP_FIELDS, policy=policy, max_trials=2
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[1], loops(s0=8))

    def test_a_move_that_sets_switches_together_is_fitted(self):
        """A move's joint config is a step like any other: one that splits
        a merged loop of four elements per thread into two loops of two
        narrows both widths, which no longer divide."""
        fields = [*LOOP_FIELDS, ("row_switch", None, BooleanFragment())]
        seed = [*loops(s0=8, t0=4, w0=4, s1=64, t1=32, w1=4, merge=True), True]
        move = HeuristicMove("flatten_loops", to=False, together=("row_switch",))
        for axes, widths in ((LOOP_AXES, (2, 2)), ((), (4, 4))):
            with (
                self.subTest(axes=len(axes)),
                scripted(
                    lambda values: 1.0,
                    seeds=[seed],
                    fields=fields,
                    policy=HeuristicPolicy(moves=(move,), axes=axes),
                    max_trials=2,
                ) as (search, run),
            ):
                search.autotune()
                w0, w1 = widths
                self.assertEqual(
                    run.timed[1],
                    [*loops(s0=8, t0=4, w0=w0, s1=64, t1=32, w1=w1), False],
                )

    def test_a_width_is_fitted_to_the_config_the_backend_settles(self):
        """The backend can refit a thread count: a step it undoes changes no
        lane loop, and is the incumbent again instead of the incumbent with
        a narrower width. (32 elements on 8 threads read 4 at a time; as
        asked, 16 threads would leave a lane loop of 2.)"""

        def settle(values: list[object]) -> list[object]:
            values[T0] = min(cast("int", values[T0]), 8)
            return values

        with scripted(
            lambda values: 1.0,
            seeds=[loops(s0=32, t0=8, w0=4)],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(axes=LOOP_AXES, leave=frozenset({"lane_widths"})),
            repair=settle,
            geometry_trials=0,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(
            [
                values
                for values in run.timed
                if values[S0] == 32 and values[T0] in (8, 16) and values[W0] != 4
            ],
            [],
        )
        # the walk did step the threads: down, where the backend lets it
        self.assertIn(loops(s0=32, t0=4, w0=4), run.timed)

    def test_a_lane_loop_a_step_does_not_change_keeps_its_width(self):
        """The fit repairs what a step breaks. A width that did not divide
        its lane loop before the step (a seed's) is the seed's choice, and
        stays through the steps of the other loop."""
        seed = loops(s1=16, t1=8, w1=4)
        with scripted(
            lambda values: 1.0,
            seeds=[seed],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                moves=(HeuristicMove("num_threads", step=-1),),
                axes=LOOP_AXES,
                leave=frozenset({"lane_widths"}),
            ),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        second = [v for v in run.timed if (v[S1], v[T1]) == (16, 8)]
        # the move, the stage's steps and the walk's of the first loop
        self.assertIn(loops(t0=4, w0=2, s1=16, t1=8, w1=4), second)
        self.assertGreater(len(second), 8)
        self.assertEqual({v[W1] for v in second}, {4})

    def test_the_stage_steps_from_the_config_a_kept_move_left(self):
        """A kept move whose config is the incumbent's own code stays
        without a reading, and the steps after it start from its config
        (``HeuristicMove.keep``): the stage's as well. Its tile step is the
        first config timed with the switch, which changes the code on the
        larger tiles only."""

        def code(values: list[object]) -> object:
            return repr(values[:LOOP_PID] if values[S0] <= 16 else values)

        with scripted(
            lane_cost(threads_at=16, lanes_at=2),
            seeds=[loops()],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                moves=(HeuristicMove("pid_type", to="xyz", keep=True),),
                axes=LOOP_AXES,
            ),
            same_code=code,
            collapse=True,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed[:2], [loops(), loops(s0=32, t0=16, pid="xyz")])
        self.assertEqual(run.stages[1], "Geometry")
        self.assertEqual({v[LOOP_PID] for v in geometry_steps(run)}, {"xyz"})
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best),
            loops(s0=32, t0=16, pid="xyz"),
        )

    def test_a_step_from_a_kept_config_is_fitted_against_that_config(self):
        """The fit reads what a step changes off the config the step starts
        from. A kept move that merges the loops, where the second has one
        element, is the incumbent's own code and stays. The walk's step that
        splits them again brings the first loop back, and its width (the
        seed's, which does not divide) is fitted. Read against the
        incumbent's own config that loop would be unchanged, and the step
        the incumbent again."""

        def code(values: list[object]) -> object:
            # a loop of one element is no loop, merged or not
            return repr([loop for loop in lane_loops(values) if loop[:2] != (1, 1)])

        with scripted(
            lambda values: 1.0,
            seeds=[loops(w0=4)],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                moves=(HeuristicMove("flatten_loops", to=True, keep=True),),
                axes=LOOP_AXES,
                leave=frozenset(
                    {"block_sizes", "num_threads", "lane_widths", "pid_type"}
                ),
            ),
            same_code=code,
            collapse=True,
            geometry_trials=0,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed, [loops(w0=4), loops(w0=2)])
        self.assertEqual(timed_in(run, "Walk"), [loops(w0=2)])

    def test_a_coordinate_the_user_pinned_is_neither_fitted_nor_stepped(self):
        policy = HeuristicPolicy(
            moves=(HeuristicMove("block_sizes", step=-1),), axes=LOOP_AXES[:1]
        )
        # a pinned width stays where a step leaves it not dividing
        with scripted(
            lambda values: 1.0,
            seeds=[loops(t0=4, w0=4)],
            fields=LOOP_FIELDS,
            policy=policy,
            max_trials=2,
        ) as (search, run):
            search.config_gen.overridden_flat_indices.add(W0)
            search.autotune()
        self.assertEqual(run.timed[1], loops(s0=8, t0=4, w0=4))
        # a pinned size is in no step of the stage: the threads still are
        with scripted(
            lambda values: 1.0,
            seeds=[loops()],
            fields=LOOP_FIELDS,
            policy=policy,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.config_gen.overridden_flat_indices.add(S0)
            search.autotune()
        self.assertEqual(geometry_steps(run), [loops(t0=4, w0=4)])

    def test_a_loop_the_backend_fits_beside_the_others_is_read_within_its_limit(
        self,
    ):
        """A backend lowers such a loop's thread count where the loops ask
        for more threads together than they share, and the config keeps the
        count: the lane loop is then not the one the config reads as, and
        the search neither narrows its width nor steps it. Here a row
        shares 64 threads with a tile on 8: it is read on up to 8."""
        tile, row = (dataclasses.replace(axis, merged=None) for axis in LOOP_AXES)
        limited = HeuristicPolicy(
            axes=(tile, dataclasses.replace(row, thread_limit=64)),
            leave=frozenset({"lane_widths", "flatten_loops", "pid_type"}),
        )
        unlimited = dataclasses.replace(limited, axes=(tile, row))

        def cost(values: list[object]) -> float:
            # more threads on the row read faster: the walk steps them up
            return 2.0 - 0.1 * math.log2(cast("int", values[T1]))

        def walked(policy: HeuristicPolicy) -> list[list[object]]:
            with scripted(
                cost,
                seeds=[loops(s0=8, t0=8, w0=1, s1=64, t1=8, w1=8)],
                fields=LOOP_FIELDS,
                policy=policy,
                geometry_trials=0,
                max_trials=60,
                restart_batch=0,
            ) as (search, run):
                search.autotune()
            return run.timed

        # 16 threads are past the limit: the width of 8 stays, where a row
        # on threads of its own would have 4 elements to read
        kept = loops(s0=8, t0=8, w0=1, s1=64, t1=16, w1=8)
        narrowed = loops(s0=8, t0=8, w0=1, s1=64, t1=16, w1=4)
        timed = walked(limited)
        self.assertIn(kept, timed)
        self.assertNotIn(narrowed, timed)
        self.assertIn(narrowed, walked(unlimited))
        # within the limit the row is fitted as any loop is
        self.assertIn(loops(s0=8, t0=8, w0=1, s1=32, t1=8, w1=4), timed)

        def stepped(policy: HeuristicPolicy) -> list[list[object]]:
            with scripted(
                lambda values: 1.0,
                seeds=[kept],
                fields=LOOP_FIELDS,
                policy=policy,
                max_trials=60,
                restart_batch=0,
            ) as (search, run):
                search.autotune()
            return geometry_steps(run)

        # the stage takes no step of a row past its limit, and the tile's
        # steps leave the row's width while it stays there
        steps = stepped(limited)
        self.assertEqual({(v[S1], v[T1]) for v in steps}, {(64, 16)})
        self.assertIn(loops(s0=16, t0=16, w0=1, s1=64, t1=16, w1=8), steps)
        # half the tile's threads bring the row within the limit: it is
        # read again, on its 16 threads, and fitted
        self.assertIn(loops(s0=4, t0=4, w0=1, s1=64, t1=16, w1=4), steps)
        self.assertIn(loops(s0=8, t0=8, w0=1, s1=128, t1=32, w1=8), stepped(unlimited))

    def test_merged_loops_share_a_lane_loop_read_at_the_merged_width(self):
        """Two loops a switch merges are one loop, read at the width the
        policy names for it (here the second loop's): a step of the first
        loop fits that width, and grows it."""
        seed = loops(s0=8, t0=4, w0=1, s1=64, t1=32, w1=4, merge=True)
        cost = lane_cost(threads_at=128, lanes_at=8)
        with scripted(
            cost,
            seeds=[seed],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                moves=(HeuristicMove("block_sizes", step=-1),), axes=LOOP_AXES
            ),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        # the move: half the first loop leaves a lane loop of two
        self.assertEqual(
            run.timed[1], loops(s0=4, t0=4, w0=1, s1=64, t1=32, w1=2, merge=True)
        )
        self.assertEqual([v for v in run.timed if ignored_width(v)], [])
        # the stage: the lane loop of four up by the first loop's size
        self.assertIn(
            loops(s0=16, t0=4, w0=1, s1=64, t1=32, w1=8, merge=True),
            geometry_steps(run),
        )
        self.assertEqual(
            lane_loops(ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best))[0],
            (128, 8, 8),
        )

    def test_a_merged_loop_is_read_at_the_width_the_policy_names(self):
        """The merged loop's width is the backend's to name: it need not be
        the last axis's. Half the first loop leaves a merged lane loop of
        two: the fit narrows the width the merged loop is read at and no
        other, and none where no knob has it."""
        move = HeuristicMove("block_sizes", step=-1)
        for merged_width, seed, stepped in (
            # read at the first loop's width, where the second's stays
            (
                ("lane_widths", 0),
                loops(s0=8, t0=4, w0=4, s1=64, t1=32, w1=8, merge=True),
                loops(s0=4, t0=4, w0=2, s1=64, t1=32, w1=8, merge=True),
            ),
            # read at the second loop's: the first's stays
            (
                ("lane_widths", 1),
                loops(s0=8, t0=4, w0=8, s1=64, t1=32, w1=4, merge=True),
                loops(s0=4, t0=4, w0=8, s1=64, t1=32, w1=2, merge=True),
            ),
            # no width of the merged loop: nothing to fit
            (
                None,
                loops(s0=8, t0=4, w0=4, s1=64, t1=32, w1=4, merge=True),
                loops(s0=4, t0=4, w0=4, s1=64, t1=32, w1=4, merge=True),
            ),
        ):
            axes = tuple(
                dataclasses.replace(axis, merged_width=merged_width)
                for axis in LOOP_AXES
            )
            with (
                self.subTest(merged_width=merged_width),
                scripted(
                    lambda values: 1.0,
                    seeds=[seed],
                    fields=LOOP_FIELDS,
                    policy=HeuristicPolicy(moves=(move,), axes=axes),
                    max_trials=2,
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(run.timed, [seed, stepped])

    def test_a_width_step_of_a_folded_loop_keeps_the_width_the_backend_reads(self):
        """A backend can run a loop it holds whole on fewer threads than
        its config asks for, unless each thread reads its elements at once,
        and read some widths there. A row of 64 elements, held whole from a
        size of 128 on, on 8 threads where its config asks for more: on 16
        threads with a width of 4 each thread reads its 4 elements at once.
        A width of 8 does not divide those 4, but the row then runs on 8
        threads of 8 elements: the step is to that row, and is timed as it
        is."""
        row = LoopAxis(
            threads=("num_threads", 0),
            size=("block_sizes", 0),
            width=("lane_widths", 0),
            extent=64,
            folded=(128, 8, (2, 4, 8)),
        )

        def walked(seed: list[object], axis: LoopAxis = row) -> list[list[object]]:
            with scripted(
                lambda values: 1.0,
                seeds=[seed],
                fields=LOOP_FIELDS,
                policy=HeuristicPolicy(
                    axes=(axis,),
                    leave=frozenset({"block_sizes", "flatten_loops", "pid_type"}),
                ),
                geometry_trials=0,
                max_trials=60,
                restart_batch=0,
            ) as (search, run):
                search.autotune()
            return run.timed

        whole = loops(s0=128, t0=16, w0=4)
        wide = loops(s0=128, t0=16, w0=8)
        self.assertIn(wide, walked(whole))
        # a loop the backend does not fold is fitted: the step is the
        # incumbent again
        self.assertNotIn(wide, walked(whole, dataclasses.replace(row, folded=None)))
        # so is a width the folded loop does not read: 8, a thread's eight
        # elements at once, where the backend reads them 2 or 4 at a time
        narrow = dataclasses.replace(row, folded=(128, 8, (2, 4)))
        self.assertNotIn(wide, walked(whole, narrow))
        # a row on no more threads than the backend folds it to
        self.assertNotIn(
            wide, walked(whole, dataclasses.replace(row, folded=(128, 16, (2, 4, 8))))
        )
        # and a size below the one that holds the row whole
        self.assertNotIn(loops(s0=64, t0=16, w0=8), walked(loops(s0=64, t0=16, w0=4)))
        # a row no knob sizes holds its extent
        unsized = dataclasses.replace(row, size=None)
        seed = loops(t0=16, w0=4)
        self.assertNotIn(loops(t0=16, w0=8), walked(seed, unsized))
        held = dataclasses.replace(unsized, folded=(64, 8, (2, 4, 8)))
        self.assertIn(loops(t0=16, w0=8), walked(seed, held))
        # A step of the threads is fitted as before: with the width that
        # covers a thread's elements the row runs on the threads the step
        # asks for, where the width of 4 would run it folded.
        timed = walked(whole)
        self.assertIn(loops(s0=128, t0=32, w0=2), timed)
        self.assertNotIn(loops(s0=128, t0=32, w0=4), timed)

    def test_knobs_that_multiply_a_blocks_threads_count_against_the_limit(self):
        """A block can hold several of its loops side by side, each on
        threads of its own: the knob that says how many counts against a
        row's limit with the thread counts. A row that shares 64 threads is
        read on 32 of them, and fitted, while the block holds one tile; with
        four it is past its limit, and keeps its width."""
        fields = [*LOOP_FIELDS, ("tiles_per_block", None, EnumFragment((1, 2, 4)))]
        row = LoopAxis(
            threads=("num_threads", 1),
            size=("block_sizes", 1),
            width=("lane_widths", 1),
            thread_limit=64,
            thread_factors=(("tiles_per_block", None), ("not_in_this_spec", None)),
        )

        def walked(
            tiles: int, axis: LoopAxis = row, threads: int = 16
        ) -> list[list[object]]:
            with scripted(
                lambda values: 1.0,
                seeds=[[*loops(s1=64, t1=threads, w1=4), tiles]],
                fields=fields,
                policy=HeuristicPolicy(
                    axes=(axis,),
                    leave=frozenset(
                        {"block_sizes", "lane_widths", "flatten_loops", "pid_type"}
                    ),
                ),
                geometry_trials=0,
                max_trials=60,
                restart_batch=0,
            ) as (search, run):
                search.autotune()
            return run.timed

        # 64 elements on 32 threads: a lane loop of two
        self.assertIn([*loops(s1=64, t1=32, w1=2), 1], walked(1))
        timed = walked(4)
        self.assertIn([*loops(s1=64, t1=32, w1=4), 4], timed)
        self.assertNotIn([*loops(s1=64, t1=32, w1=2), 4], timed)
        # a step of that knob brings such a row back within its limit: it
        # is read again, and fitted
        self.assertIn([*loops(s1=64, t1=32, w1=2), 2], walked(4, threads=32))
        # without the knob the row is read whatever the block holds
        alone = dataclasses.replace(row, thread_factors=())
        self.assertIn([*loops(s1=64, t1=32, w1=2), 4], walked(4, alone))

    def test_the_stage_times_at_most_geometry_trials_configs(self):
        """Its cap holds over the whole search, however often it runs and
        however long a step keeps winning: that is all it can take from the
        stages after it. The cap is ``geometry_trials``, and an eighth of
        the budget where that is fewer: a search with a small budget of its
        own does not spend most of it here."""

        def cost(values: list[object]) -> float:
            # every tile step up wins, and the other knob gives the walk a
            # change to make between the stage's two runs
            threads = cast("int", values[T0]) or 64
            return 2.0 - 0.1 * math.log2(threads) - 0.2 * (values[LOOP_PID] == "xyz")

        # (geometry_trials, max_trials): the cap, and the threads the tile
        # steps reach within it
        for (trials, budget), (cap, last) in {
            (3, 96): (3, 8),
            (0, 96): (0, 1),
            (12, 96): (12, 64),
            (12, 40): (5, 32),
            (12, 20): (2, 4),
            (12, 7): (0, 1),
        }.items():
            with (
                self.subTest(geometry_trials=trials, max_trials=budget),
                scripted(
                    cost,
                    seeds=[loops(s0=1, t0=1, w0=1)],
                    fields=LOOP_FIELDS,
                    policy=LOOP_POLICY,
                    geometry_trials=trials,
                    max_trials=budget,
                    restart_batch=0,
                ) as (search, run),
            ):
                search.autotune()
                steps = geometry_steps(run)
                self.assertLessEqual(len(steps), cap)
                self.assertEqual(max([1, *(cast("int", v[T0]) for v in steps)]), last)
                self.assertIn("Walk", run.stages)
        # 12 of the 100 configs; the 10 end in the policy's moves
        for effort, trials in (("full", 12), ("quick", 0)):
            kwargs = HeuristicSearch.get_kwargs_from_profile(
                get_effort_profile(effort), Settings()
            )
            self.assertEqual(kwargs["geometry_trials"], trials)

    def test_a_pass_goes_on_with_the_axes_that_won(self):
        """The first pass takes each step of each axis once. Only the axis
        whose step won is stepped again from where it is now: the steps of
        the other are new configs around the new incumbent, and are not
        timed a second time. That ends the stage's run, well within its
        cap."""
        seed = loops(s1=16, t1=8, w1=2)
        target = loops(t0=4, w0=4, s1=16, t1=8, w1=2)
        with scripted(
            lambda values: 0.9 if values == target else 1.0,
            seeds=[seed],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                axes=LOOP_AXES, leave=frozenset({"pid_type", "flatten_loops"})
            ),
            geometry_trials=40,
            max_trials=160,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        # the stage's first run: the configs before the walk's
        steps = run.timed[1 : run.stages.index("Walk")]
        self.assertEqual(steps, geometry_steps(run)[: len(steps)])
        self.assertEqual(len(steps), 11)
        won = steps.index(target)
        # before the win: three steps of each axis; the win is the first
        # axis's fourth
        self.assertEqual(won, 6)
        self.assertEqual(
            steps[won + 1 :],
            [
                # the step that won, once more
                loops(t0=2, w0=8, s1=16, t1=8, w1=2),
                # the second axis's fourth step
                loops(t0=4, w0=4, s1=16, t1=4, w1=4),
                # the first axis again, from the config that won (its tile
                # up is a config the first pass timed)
                loops(s0=8, t0=2, w0=4, s1=16, t1=8, w1=2),
                loops(s0=32, t0=4, w0=8, s1=16, t1=8, w1=2),
            ],
        )

    def test_the_stage_leaves_the_walks_own_steps_to_the_walk(self):
        """A step that changes one knob to its next value is the walk's:
        the stage times none, so it costs nothing on a loop whose other
        steps do not exist (one thread on the largest size: no tile step,
        and a lane loop that can only shrink)."""
        seed = loops(s1=256, t1=1, w1=8)
        with scripted(
            lambda values: 1.0,
            seeds=[seed],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(axes=LOOP_AXES[1:]),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(geometry_steps(run), [])
        walked = timed_in(run, "Walk")
        self.assertIn(loops(s1=128, t1=1, w1=8), walked)
        self.assertIn(loops(s1=256, t1=2, w1=8), walked)

    def test_the_stage_halves_a_lane_loop_by_a_knob_the_walk_leaves(self):
        """Half a lane loop is one knob's step. The walk does not step a
        knob the policy leaves, so there the stage does: twice the threads,
        with the widest width the smaller lane loop has."""
        with scripted(
            lambda values: 1.0,
            seeds=[loops(t0=4, w0=4)],
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                axes=LOOP_AXES[:1], leave=frozenset({"num_threads"})
            ),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertIn(loops(t0=8, w0=2), geometry_steps(run))
        # half the size is the walk's all the same
        self.assertNotIn(loops(s0=8, t0=4, w0=2), geometry_steps(run))
        self.assertIn(loops(s0=8, t0=4, w0=2), timed_in(run, "Walk"))

    def test_the_stage_runs_again_from_the_config_the_walk_tuned(self):
        """A tile step that gains nothing from the seed gains once the walk
        has changed another knob: the stage's run after the walks takes
        it, which no single change does."""

        def cost(values: list[object]) -> float:
            if values[LOOP_PID] != "xyz":
                return 1.0
            return 0.9 - 0.05 * (values[S0] == 32 and values[T0] == 16)

        with scripted(
            cost,
            seeds=[loops()],
            fields=LOOP_FIELDS,
            policy=LOOP_POLICY,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        walk = run.stages.index("Walk")
        # the run after the moves timed the step, which lost there
        self.assertIn(loops(s0=32, t0=16), run.timed[:walk])
        after = run.stages.index("Geometry", walk)
        self.assertEqual(run.timed[after], loops(s0=32, t0=16, pid="xyz"))
        self.assertEqual(
            ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best),
            loops(s0=32, t0=16, pid="xyz"),
        )

    def test_a_kernel_without_seeds_steps_its_axes_after_the_geometry_walk(self):
        """Nothing chose the default's geometry: the stage follows the walk
        of it, before the branches to other structures."""
        policy = HeuristicPolicy(
            axes=LOOP_AXES,
            leave=frozenset({"pid_type"}),
            branch_keys=("pid_type",),
            geometry=("block_sizes", "num_threads"),
        )
        with scripted(
            lane_cost(threads_at=32, lanes_at=2),
            fields=LOOP_FIELDS,
            policy=policy,
            max_trials=40,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertLess(run.stages.index("Geometry"), run.stages.index("Branch"))
        self.assertLess(run.stages.index("Walk"), run.stages.index("Geometry"))

    def test_a_search_until_convergence_shares_one_cap_over_its_windows(self):
        """A search that runs until it converges starts its stages over in
        every window of timed configs, and the geometry stage goes on where
        the window before ended it. Its cap is of the whole search (an
        eighth of the most the search may time), not of a window."""

        def cost(values: list[object]) -> float:
            # every tile step up wins
            threads = cast("int", values[T0]) or 64
            return 2.0 - 0.1 * math.log2(threads) - 0.2 * (values[LOOP_PID] == "xyz")

        # (max_generations): the cap, the stage's configs and the threads
        # its tile steps reach
        for generations, (cap, taken, last) in {8: (4, 4, 16), 24: (12, 8, 64)}.items():
            with (
                self.subTest(max_generations=generations),
                scripted(
                    cost,
                    seeds=[loops(s0=1, t0=1, w0=1)],
                    fields=LOOP_FIELDS,
                    policy=LOOP_POLICY,
                    max_generations=generations,
                    convergence_window=4,
                    restart_batch=0,
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(search.stopped_because, "converged")
                steps = geometry_steps(run)
                self.assertLessEqual(taken, cap)
                self.assertEqual(len(steps), taken)
                self.assertEqual(max(cast("int", v[T0]) for v in steps), last)
                # A window is four timed configs, the first one the four
                # after the seed: all of them steps of the stage. With a cap
                # of four the later windows take none, though the tile step
                # still wins; with twelve the stage goes on in the second
                # window, up to the most threads and on to the lane steps.
                self.assertEqual(
                    run.stages[: 1 + taken],
                    ["Initial population", *["Geometry"] * taken],
                )
                self.assertIn("Walk", run.stages)

    def test_without_axes_the_search_is_the_one_without_the_stage(self):
        for policy in (
            None,
            HeuristicPolicy(moves=(HeuristicMove("num_warps", step=1),)),
        ):
            runs = []
            for trials in (0, 12):
                with scripted(
                    bowl,
                    seeds=[flat()],
                    policy=policy,
                    geometry_trials=trials,
                    max_trials=40,
                    restart_batch=0,
                ) as (search, run):
                    search.autotune()
                runs.append(run.timed)
                self.assertNotIn("Geometry", run.stages)
            self.assertEqual(*runs)

    def test_the_axes_are_part_of_the_cache_policy(self):
        with scripted(
            lane_cost(8, 2), seeds=[loops()], fields=LOOP_FIELDS, policy=LOOP_POLICY
        ) as (search, run):
            described = search._algorithm_cache_policy()
        self.assertEqual(described["geometry_trials"], 12)
        self.assertEqual(
            json.loads(json.dumps(described["policy"]))["axes"],
            [
                [
                    ["num_threads", position],
                    ["block_sizes", position],
                    ["lane_widths", position],
                    ["flatten_loops", 0],
                    ["lane_widths", 1],
                    0,
                    0,
                    [],
                    None,
                ]
                for position in (0, 1)
            ],
        )
        # a loop whose threads the backend fits beside the others, and
        # folds where it is held whole
        row = dataclasses.replace(
            LOOP_AXES[1],
            extent=64,
            thread_limit=1024,
            thread_factors=(("tiles_per_block", None),),
            folded=(128, 32, (2, 4)),
        )
        self.assertEqual(
            json.loads(json.dumps(row.describe()[-4:])),
            [64, 1024, [["tiles_per_block", None]], [128, 32, [2, 4]]],
        )


if __name__ == "__main__":
    unittest.main()
