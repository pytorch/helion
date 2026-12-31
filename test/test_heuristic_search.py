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
from helion.autotuner import heuristic_search
from helion.autotuner import search_algorithms
from helion.autotuner.base_search import BenchmarkResult
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeSearchFailed
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_prelude import followed_in_sequence
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.heuristic_policy import HeuristicMove
from helion.autotuner.heuristic_policy import HeuristicPolicy
from helion.autotuner.heuristic_policy import LoopAxis
from helion.autotuner.heuristic_search import _RECOVERY_TRIALS
from helion.autotuner.heuristic_search import HeuristicSearch
from helion.autotuner.heuristic_search import coordinate_values
from helion.autotuner.heuristic_search import most_different_first
from helion.autotuner.logger import AutotuningLogger
from helion.exc import InvalidConfig
from helion.exc import NoConfigFound
from helion.runtime.config import Config
from helion.runtime.config_cache import ConfigCache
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
    timeout: Callable[[list[object]], bool] | None = None,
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
    attempt, as when the time budget stops it. ``timeout`` configs time
    out: no reading, and the provider's "timeout".
    ``fields`` are the kernel's flat coordinates where they are not
    ``FIELDS``."""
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
            elif status == "ok" and timeout is not None and timeout(values):
                perf, status = math.inf, "timeout"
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


def start_from(
    search: HeuristicSearch,
    users: Sequence[list[object]],
    winners: Sequence[list[object]],
) -> None:
    """Gives ``search`` the user's seeds, and what earlier searches returned."""
    generation = cast("ScriptedGeneration", search.config_gen)
    generation.user_seed_flat_config_pairs = lambda configs, log_func=None: [
        (generation.flatten(config), config) for config in configs
    ]
    asked = tuple(generation.unflatten(values) for values in users)
    search._autotune_seed_configs = lambda: asked
    search._earlier_winners = [generation.unflatten(values) for values in winners]


@contextlib.contextmanager
def repairing(
    failed: list[object],
    proves: list[object],
    functions: list[object] | None = None,
) -> Iterator[None]:
    """Within it, inside ``scripted``, the provider repairs the config
    ``failed`` with the result of the config ``proves`` once that one is
    benchmarked: the two generate the same code, which ``failed`` did not
    get to run (``_apply_effective_source_repairs``). ``functions`` takes
    the compiled function of ``proves``."""
    generation = ScriptedGeneration(())
    repairs: ConfigCache[BenchmarkResult] = ConfigCache()
    scripted_batch = HeuristicSearch.benchmark_batch

    def batch(
        self: HeuristicSearch, configs: list[Config], **kwargs: Any
    ) -> list[BenchmarkResult]:
        results = scripted_batch(self, configs, **kwargs)
        for result in results:
            if generation.flatten(result.config) == proves:
                if functions is not None:
                    functions.append(result.fn)
                repairs[generation.unflatten(failed)] = BenchmarkResult(
                    config=generation.unflatten(failed),
                    fn=result.fn,
                    perf=result.perf,
                    status="deduplicated",
                    compile_time=None,
                )
        return results

    def take(provider: LocalBenchmarkProvider) -> ConfigCache[BenchmarkResult]:
        taken: ConfigCache[BenchmarkResult] = ConfigCache()
        for config in [*repairs]:
            taken[config] = repairs.pop(config)
        return taken

    with (
        patch.object(HeuristicSearch, "benchmark_batch", new=batch),
        patch.object(
            LocalBenchmarkProvider,
            "take_effective_source_repairs",
            autospec=True,
            side_effect=take,
        ),
    ):
        yield


BOWL_BEST = [32, 16, 8, "xyz", False, ["tensor_descriptor"] * 3]
# The batches of a search whose first batch ran nothing, up to where its
# recovery stops for the seeds that still wait.
RECOVERY_BEGUN = ["Initial population", "Untuned config", "Random fallback population"]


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
        # and so are its lead moves: a search's cache key changes with them
        self.assertEqual(cast("dict", described["policy"])["lead_moves"], [])
        leading = dataclasses.replace(policy, lead_moves=(launch,))
        with scripted(bowl, seeds=[flat()], policy=leading) as (search, run):
            with_lead = search._algorithm_cache_policy()
        self.assertEqual(
            cast("dict", with_lead["policy"])["lead_moves"],
            [["host_tensor_descriptors", "to", "True", "below_us", 100.0]],
        )
        self.assertEqual(
            {
                **with_lead,
                "policy": {**cast("dict", with_lead["policy"]), "lead_moves": []},
            },
            described,
        )
        # (a result cached by a search that had no lead moves, and one batch
        # of random configs for a first batch that did not run, is not this
        # search's; nor is one of a search that took no seed past a spent
        # time budget, and confirmed past it)
        self.assertGreaterEqual(cast("int", described["heuristic_version"]), 4)

    def test_user_seeds_are_all_timed_first_in_the_users_order(self):
        compiler = [flat(b0=1 << i) for i in range(6)]
        user = [flat(warps=1), flat(warps=2), flat(warps=16)]
        with scripted(
            bowl, seeds=compiler, user_seeds=user, max_trials=5, seed_trials=2
        ) as (search, run):
            search.autotune()
        # more of them than ``seed_trials``: all three lead, then the stages
        self.assertEqual(run.timed[:3], user)

    def test_an_earlier_winner_takes_no_other_configs_trial(self):
        """The search times it behind its first batch.  All that it times without it
        stays in the same order, up to ``max_trials`` configs."""
        user, winner, older = flat(warps=1), flat(warps=2, b0=2), flat(warps=1, b0=1)
        fastest = flat(b0=32, b1=16, warps=8, pid="xyz")
        runs = []
        for winners in ([], [winner, older], [fastest]):
            with scripted(
                bowl,
                seeds=[flat(b0=1 << i) for i in range(6)],
                max_trials=9,
                seed_trials=3,
            ) as (search, run):
                start_from(search, [user], winners)
                best = search.config_gen.flatten(search.autotune())
            runs.append((run, best))
        (alone, first_best), (beside, best), (_, given_best) = runs
        size = alone.batch_sizes[0]
        self.assertEqual(len(alone.timed), 9)
        self.assertEqual(beside.batch_sizes[:3], [size, 1, 1])
        self.assertEqual(
            beside.timed, [*alone.timed[:size], winner, older, *alone.timed[size:]]
        )
        # It is where the search goes on from if it is faster.
        self.assertEqual(best, first_best)
        self.assertNotEqual(first_best, fastest)
        self.assertEqual(given_best, fastest)

    def test_an_earlier_winner_helps_to_choose_the_timer(self):
        """A winner that the settled timer cannot read leaves the search."""
        winner = flat(b0=32, b1=16, warps=8, pid="xyz")
        for readable in (True, False):
            with scripted(bowl, seeds=[flat(), flat(b0=2)], max_trials=6) as (
                search,
                run,
            ):
                start_from(search, [], [winner])
                settled: list[bool] = []

                def settle(
                    members: list[PopulationMember],
                    visited: object,
                    stays: bool = readable,
                    settled: list[bool] = settled,
                ) -> None:
                    if settled:
                        return
                    settled.append(True)
                    given = members.pop()
                    self.assertEqual(given.flat_values, winner)
                    if stays:
                        members.append(given)

                with patch.object(search, "_settle_candidate_timer", settle):
                    best = search.config_gen.flatten(search.autotune())
            self.assertEqual(best == winner, readable)

    def test_an_older_winner_contests_what_was_read_in_longer_windows(self):
        """The choice of the timer reads the newest winner again. What is timed behind
        it has a candidate's shorter window: an older winner, and a seed that takes the
        place of a dropped one. The search went on from a slower one of these."""
        newest, older = flat(b0=32), flat(b0=2)
        dropped, later = flat(b0=16), flat(b0=4)
        first = {repr(newest): 330.0, repr(older): 315.0, repr(later): 321.0}
        again = {repr(newest): 330.0, repr(older): 346.0, repr(later): 355.0}
        for users, winners, behind in (
            ([], [newest, older], [older]),
            ([flat(), dropped, later], [newest, older], [older, later]),
            ([flat(), dropped, later], [newest], [later]),
            ([flat(), newest, dropped, later], [newest], [later]),
        ):
            with (
                self.subTest(users=users, behind=behind),
                scripted(
                    lambda values: first.get(repr(values), 400.0),
                    reread=lambda values: again.get(repr(values), 400.0),
                    filtered=lambda values: values == dropped,
                    seeds=[flat()],
                    max_trials=max(1, len(users) - 1),
                    confirm_top=1,
                ) as (search, run),
            ):
                start_from(search, users, winners)

                def settle(
                    _members: list[PopulationMember],
                    _visited: object,
                    search: HeuristicSearch = search,
                ) -> None:
                    search.traces_candidates = True

                with patch.object(search, "_settle_candidate_timer", settle):
                    best = search.config_gen.flatten(search.autotune())
                self.assertEqual(run.timed, [flat(), newest, *behind])
                self.assertEqual(run.rereads[0], [newest, *behind])
                self.assertEqual(best, newest)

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

    def test_a_move_of_the_wrong_kind_for_its_knob_changes_nothing(self):
        """``fill`` is for a per-site list, one coordinate that holds a
        value per site, and ``to`` for a knob that is none. A knob with a
        coordinate of its own per block is no list: a fill passes over it,
        as ``to`` passes over a list, and ``to`` sets each of its
        coordinates in a config of its own."""
        fields: list[tuple[str, int | None, ConfigSpecFragment]] = [
            ("flatten_loops", 0, BooleanFragment()),
            ("flatten_loops", 1, BooleanFragment()),
            ("indexing", None, ListOf(EnumFragment(("pointer", "descriptor")), 2)),
        ]
        seed: list[object] = [True, True, ["pointer", "pointer"]]
        for moves, timed in (
            (
                (
                    HeuristicMove("flatten_loops", fill=False),
                    HeuristicMove("indexing", to="descriptor"),
                ),
                [],
            ),
            (
                (
                    HeuristicMove("flatten_loops", to=False),
                    HeuristicMove("indexing", fill="descriptor"),
                ),
                [
                    [False, True, ["pointer", "pointer"]],
                    [True, False, ["pointer", "pointer"]],
                    [True, True, ["descriptor", "descriptor"]],
                ],
            ),
        ):
            policy = HeuristicPolicy(
                lead_moves=moves,
                leave=frozenset({"flatten_loops", "indexing"}),
                loop_structure=(),
            )
            with (
                self.subTest(moves=moves),
                scripted(
                    lambda values: 1.0 + (values != seed),
                    seeds=[seed],
                    fields=fields,
                    policy=policy,
                    max_trials=6,
                    restart_batch=0,
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(run.timed, [seed, *timed])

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
        stays, and the next move is tried with the switch. (No compiler
        seed ran, so the search goes through the loop geometry before its
        moves: this policy names none.)"""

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
            geometry=(),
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
        for seeds, winners, timed in (
            (
                [flat(warps=4), flat(warps=32), flat(warps=16)],
                [],
                [flat(warps=4), flat(warps=8), flat(warps=2)],
            ),
            ([flat(warps=4), flat(warps=16)], [], [flat(warps=4), flat(warps=2)]),
            # (nor does an earlier winner with 16)
            ([flat(warps=4)], [flat(warps=16)], [flat(warps=4), flat(warps=2)]),
        ):
            with (
                self.subTest(seeds=seeds, winners=winners),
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
                start_from(search, [], winners)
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

    def test_lead_moves_come_after_the_sequence_moves_and_before_the_others(self):
        """The moves stage of a kernel with seeds: the sequence moves where
        the search's readings hold the launch gap, then the policy's lead
        moves, then its other moves, each from the incumbent the one before
        left. A search timed alone has no sequence move and starts with the
        lead moves."""
        every = ["tensor_descriptor"] * 3
        policy = HeuristicPolicy(
            moves=(HeuristicMove("pid_type", to="xyz"),),
            lead_moves=(
                HeuristicMove("indexing", fill="tensor_descriptor"),
                HeuristicMove("num_warps", step=1, follow=False),
            ),
            sequence_moves=(HeuristicMove("host_tensor_descriptors", to=True),),
            leave=frozenset(key for key, _, _ in FIELDS),
        )
        prelude = BenchmarkPrelude((PreludeStep(lambda: None, ()),), ())

        def perf(values: list[object]) -> float:
            # every move helps
            reading = 0.02 * (0.7 if values[HOST] else 1.0)
            reading *= 0.8 if values[INDEXING] == every else 1.0
            reading *= 0.85 if values[WARPS] == 8 else 1.0
            return reading * (0.9 if values[PID] == "xyz" else 1.0)

        for reads_gaps, timed in (
            (
                True,
                [
                    flat(),
                    flat(host=True),
                    flat(host=True, indexing=every),
                    flat(host=True, indexing=every, warps=8),
                    flat(host=True, indexing=every, warps=8, pid="xyz"),
                ],
            ),
            (
                False,
                [
                    flat(),
                    flat(indexing=every),
                    flat(indexing=every, warps=8),
                    flat(indexing=every, warps=8, pid="xyz"),
                ],
            ),
        ):

            def settle(
                self: HeuristicSearch,
                members: list[PopulationMember],
                visited: object = None,
                reads_gaps: bool = reads_gaps,
            ) -> None:
                self._benchmark_prelude = prelude if reads_gaps else None
                self.traces_candidates = reads_gaps

            with (
                self.subTest(reads_gaps=reads_gaps),
                patch.object(
                    HeuristicSearch,
                    "_settle_candidate_timer",
                    autospec=True,
                    side_effect=settle,
                ),
                # (the setting of the kernel the search is made for)
                patch.dict(os.environ, {"HELION_AUTOTUNE_PRELUDE_REGIME": "flush"}),
                scripted(
                    perf, seeds=[flat()], policy=policy, max_trials=5, restart_batch=0
                ) as (search, run),
            ):
                best = search.autotune()
                self.assertEqual(run.timed, timed)
                self.assertEqual(run.stages[1:], ["Moves"] * (len(timed) - 1))
                self.assertEqual(ScriptedGeneration(()).flatten(best), timed[-1])

    def test_lead_moves_lead_the_moves_of_a_branch(self):
        """A branch tries the lead moves from its start, ahead of the
        policy's other moves, as the search did from its best seed."""
        policy = HeuristicPolicy(
            moves=(HeuristicMove("num_warps", step=1, follow=False),),
            lead_moves=(HeuristicMove("host_tensor_descriptors", to=True),),
            leave=frozenset(key for key, _, _ in FIELDS),
            branch_keys=("pid_type",),
            geometry=(),
        )

        def perf(values: list[object]) -> float:
            # both moves lose on the seed's structure and win on ``xyz``
            gain = 0.7 if values[PID] == "xyz" else 1.2
            reading = 1.0 if values[PID] == "flat" else 1.05
            reading *= gain if values[HOST] else 1.0
            return reading * (gain if values[WARPS] == 8 else 1.0)

        with scripted(
            perf, seeds=[flat()], policy=policy, max_trials=6, restart_batch=0
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            run.timed,
            [
                flat(),
                flat(host=True),
                flat(warps=8),
                flat(pid="xyz"),
                flat(pid="xyz", host=True),
                flat(pid="xyz", host=True, warps=8),
            ],
        )
        self.assertEqual(run.stages[1:], ["Moves", "Moves", "Branch", "Moves", "Moves"])
        self.assertEqual(
            ScriptedGeneration(()).flatten(best), flat(pid="xyz", host=True, warps=8)
        )

    def test_a_kernel_without_seeds_tries_the_lead_moves_before_its_geometry(self):
        """A kernel without compiler seeds walks its loop geometry before
        the policy's moves, which a small budget never reaches. The lead
        moves go ahead of that walk (behind the sequence moves, where the
        search's readings hold the launch gap), and one for a knob the
        kernel lacks costs no trial. After the walk the moves stage tries
        them again from the incumbent the walk left, then the other moves:
        the one that won is that incumbent's value and costs nothing, the
        one that lost is another config there."""
        every = ["tensor_descriptor"] * 3
        policy = HeuristicPolicy(
            moves=(HeuristicMove("pid_type", to="xyz"),),
            lead_moves=(
                HeuristicMove("cute_not_in_this_spec", to=True),
                # loses on ``bowl``
                HeuristicMove("host_tensor_descriptors", to=True),
                # wins
                HeuristicMove("indexing", fill="tensor_descriptor"),
            ),
            geometry=("block_sizes",),
            leave=frozenset({"num_warps", "pid_type", "host_tensor_descriptors"}),
        )
        with scripted(bowl, policy=policy, max_trials=4, restart_batch=0) as (
            search,
            run,
        ):
            search.autotune()
        self.assertEqual(
            run.timed,
            [
                flat(),
                flat(host=True),
                flat(indexing=every),
                # the walk's first config, from the lead move that won
                flat(indexing=every, b0=16),
            ],
        )
        self.assertEqual(run.stages, ["Initial population", "Moves", "Moves", "Walk"])
        # without lead moves the same budget goes to the geometry
        with scripted(
            bowl,
            policy=dataclasses.replace(policy, lead_moves=()),
            max_trials=4,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[:2], [flat(), flat(b0=16)])
        self.assertEqual(run.stages[1:], ["Walk"] * 3)

        # with a budget for all of it: the lead moves, the geometry walk,
        # then the moves stage from the config the walk tuned
        with scripted(bowl, policy=policy, max_trials=40, restart_batch=0) as (
            search,
            run,
        ):
            best = search.autotune()
        tuned = flat(indexing=every, b0=32, b1=16)
        self.assertEqual(
            timed_in(run, "Moves"),
            [
                flat(host=True),
                flat(indexing=every),
                [*tuned[:HOST], True, *tuned[HOST + 1 :]],
                [*tuned[:PID], "xyz", *tuned[PID + 1 :]],
            ],
        )
        self.assertEqual(run.stages[1:3], ["Moves", "Moves"])
        first_other = run.timed.index([*tuned[:HOST], True, *tuned[HOST + 1 :]])
        self.assertEqual(set(run.stages[3:first_other]), {"Walk"})
        self.assertEqual(
            ScriptedGeneration(()).flatten(best),
            [*tuned[:PID], "xyz", *tuned[PID + 1 :]],
        )

        # where the readings hold the launch gap, the sequence move first
        prelude = BenchmarkPrelude((PreludeStep(lambda: None, ()),), ())

        def settle(
            self: HeuristicSearch,
            members: list[PopulationMember],
            visited: object = None,
        ) -> None:
            self._benchmark_prelude = prelude
            self.traces_candidates = True

        behind = dataclasses.replace(
            policy,
            sequence_moves=(HeuristicMove("num_warps", step=1, follow=False),),
        )
        with (
            patch.object(
                HeuristicSearch,
                "_settle_candidate_timer",
                autospec=True,
                side_effect=settle,
            ),
            # (the setting of the kernel the search is made for)
            patch.dict(os.environ, {"HELION_AUTOTUNE_PRELUDE_REGIME": "flush"}),
            scripted(bowl, policy=behind, max_trials=5, restart_batch=0) as (
                search,
                run,
            ),
        ):
            search.autotune()
        self.assertEqual(
            run.timed,
            [
                flat(),
                flat(warps=8),
                flat(warps=8, host=True),
                flat(warps=8, indexing=every),
                flat(warps=8, indexing=every, b0=16),
            ],
        )
        self.assertEqual(run.stages[1:], ["Moves", "Moves", "Moves", "Walk"])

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

    def test_random_configs_end_with_a_batch_that_mostly_times_out(self):
        """A random config that times out costs a deadline, far more than a
        timed config, and the batches are drawn alike: half a batch of them
        ends the random configs, where the rest of the budget would go the
        same way. Fewer do not."""
        still = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        # (none reads near the incumbent: no branch)
        draws = [
            flat(b0=b0, b1=1 << i, pid="persistent_blocked", host=True)
            for b0 in (1, 2)
            for i in range(4)
        ]

        def searched(slow: list[list[object]], **kwargs: Any) -> tuple[Run, str]:
            with scripted(
                bowl,
                seeds=[flat()],
                policy=still,
                draws=draws,
                timeout=lambda values: values in slow,
                restart_batch=4,
                **kwargs,
            ) as (search, run):
                search.autotune()
            return run, search.stopped_because

        # two of the first four: the batch is the last one
        run, stopped = searched(draws[:2], max_trials=40)
        self.assertEqual(run.timed, [flat(), *draws[:4]])
        self.assertEqual(run.batches.count("Restarts"), 1)
        self.assertEqual(stopped, "stages done")
        # one of four: the random configs go on to the budget
        run, stopped = searched(draws[:1], max_trials=9)
        self.assertEqual(run.timed, [flat(), *draws])
        self.assertEqual(run.batches.count("Restarts"), 2)
        self.assertEqual(stopped, "budget")
        # a later batch ends them as the first one does
        run, stopped = searched(draws[4:7], max_trials=40)
        self.assertEqual(run.timed, [flat(), *draws])
        self.assertEqual(run.batches.count("Restarts"), 2)
        self.assertEqual(stopped, "stages done")
        # none: the budget ends them
        run, stopped = searched([], max_trials=40)
        self.assertEqual(len(run.timed), 40)
        self.assertEqual(stopped, "budget")
        # configs that do not compile cost no deadline: three of four leave
        # the random configs their next batch
        broken = draws[:3]
        with scripted(
            lambda values: math.inf if values in broken else bowl(values),
            seeds=[flat()],
            policy=still,
            draws=draws,
            restart_batch=4,
            max_trials=9,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed, [flat(), *draws])
        self.assertEqual(run.batches.count("Restarts"), 2)
        self.assertEqual(search.stopped_because, "budget")

    def test_the_batch_that_ends_the_random_configs_still_starts_its_branch(self):
        """The two basins of ``test_a_restart_near_the_incumbent_starts_a_
        branch``: a draw of the batch that ends the random configs lands in
        the other one, and its branch is searched before the stage ends."""

        def basins(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            other = pid == "persistent_blocked" and host
            return (0.5 if other else 1.0) + 0.01 * abs(math.log2(cast("int", b0)) - 5)

        draws = [
            flat(b0=1, b1=1, warps=1),
            flat(b0=1, b1=2, warps=1),
            flat(b0=8, pid="persistent_blocked", host=True),
            flat(b0=1, b1=4, warps=1),
        ]
        with scripted(
            basins,
            seeds=[flat()],
            policy=HeuristicPolicy(leave=frozenset({"host_tensor_descriptors"})),
            draws=draws,
            timeout=lambda values: values in draws[:2],
            restart_batch=4,
            max_trials=200,
        ) as (search, run):
            best = search.autotune()
        values = ScriptedGeneration(()).flatten(best)
        self.assertEqual(
            (values[PID], values[HOST], values[B0]), ("persistent_blocked", True, 32)
        )
        self.assertEqual(run.batches.count("Restarts"), 1)
        # (the branch's walk came after the batch)
        self.assertIn("Walk", run.batches[run.batches.index("Restarts") :])
        self.assertEqual(search.stopped_because, "stages done")

    def test_the_random_configs_end_on_what_their_batch_was_charged_for(self):
        """The half is of the configs the batch counted: a draw that was
        timed before costs nothing now, whatever it did then, and one the
        backend declines at no cost is no config of the batch either."""
        still = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        far = [
            flat(b0=b0, b1=1 << i, pid="persistent_blocked", host=True)
            for b0 in (1, 2)
            for i in range(4)
        ]
        # The second batch draws the config that timed out in the first one
        # again, beside one that times out and two that run: one of three.
        draws = [*far[:4], far[0], *far[4:7]]
        with scripted(
            bowl,
            seeds=[flat()],
            policy=still,
            draws=draws,
            timeout=lambda values: values in (far[0], far[4]),
            restart_batch=4,
            max_trials=9,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[:8], [flat(), *far[:7]])
        self.assertEqual(run.batches.count("Restarts"), 3)
        self.assertEqual(search.stopped_because, "budget")
        # Two declined draws, one that times out and one that runs: one of
        # the two that the batch counted.
        with scripted(
            bowl,
            seeds=[flat()],
            policy=still,
            draws=far,
            declined=lambda values: values in far[:2],
            timeout=lambda values: values == far[2],
            restart_batch=4,
            max_trials=40,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed, [flat(), *far[2:4]])
        self.assertEqual(run.batches.count("Restarts"), 1)
        self.assertEqual(search.stopped_because, "stages done")

    def test_a_branch_that_repairs_a_timeout_does_not_change_its_batch(self):
        """A config of the batch's branch that generates the code of a draw
        that timed out, and runs, gives that draw its reading. The batch
        still timed out by half, and ends the random configs."""

        def basins(values: list[object]) -> float:
            b0, b1, warps, pid, host, indexing = values
            other = pid == "persistent_blocked" and host
            return (0.5 if other else 1.0) + 0.01 * abs(math.log2(cast("int", b0)) - 5)

        draws = [
            flat(b0=1, b1=1, warps=1),
            flat(b0=1, b1=2, warps=1),
            flat(b0=8, pid="persistent_blocked", host=True),
            flat(b0=1, b1=4, warps=1),
        ]
        # (a config the branch's walk times on its way to b0=32)
        proves = flat(b0=16, pid="persistent_blocked", host=True)
        with (
            scripted(
                basins,
                seeds=[flat()],
                policy=HeuristicPolicy(leave=frozenset({"host_tensor_descriptors"})),
                draws=draws,
                timeout=lambda values: values in draws[:2],
                restart_batch=4,
                max_trials=200,
            ) as (search, run),
            repairing(draws[0], proves),
        ):
            search.autotune()
            repaired = search._known[ScriptedGeneration(()).unflatten(draws[0])]
        self.assertIn(proves, run.timed)
        self.assertEqual(repaired.status, "deduplicated")
        self.assertEqual(run.batches.count("Restarts"), 1)
        self.assertEqual(search.stopped_because, "stages done")

    def test_waiting_seeds_that_time_out_end_nothing(self):
        """Only random configs are drawn alike: seeds that waited and timed
        out leave the random configs their batches."""
        still = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        seeds = [flat(), *(flat(b0=1 << i, host=True) for i in range(4))]
        with scripted(
            bowl,
            seeds=seeds,
            policy=still,
            timeout=lambda values: values in seeds[1:],
            seed_trials=1,
            restart_batch=4,
            max_trials=20,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.batches[:2], ["Initial population", "Seeds"])
        self.assertIn("Restarts", run.batches)
        self.assertEqual(len(run.timed), 20)
        self.assertEqual(search.stopped_because, "budget")

    def test_random_configs_that_ended_stay_ended_in_later_windows(self):
        """A search that runs until it converges starts its stages over in
        every window: the random configs that a batch ended are not drawn
        again in a later one."""
        draws = [
            flat(b0=1, b1=1 << i, pid="persistent_blocked", host=True) for i in range(4)
        ]
        with scripted(
            bowl,
            seeds=[flat()],
            draws=draws,
            timeout=lambda values: values in draws[:3],
            restart_batch=4,
            max_generations=4,
            convergence_window=120,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.batches.count("Restarts"), 1)
        self.assertEqual(search.stopped_because, "converged")

    def test_in_a_process_group_the_random_configs_go_on_to_the_budget(self):
        """The ranks of a process group take the same steps, and a config
        that timed out on one rank is a peer's failure on the others, as a
        compile error is: such a search does not count them."""
        still = HeuristicPolicy(leave=frozenset(key for key, _, _ in FIELDS))
        draws = [
            flat(b0=b0, b1=1 << i, pid="persistent_blocked", host=True)
            for b0 in (1, 2)
            for i in range(4)
        ]
        with (
            scripted(
                bowl,
                seeds=[flat()],
                policy=still,
                draws=draws,
                timeout=lambda values: values in draws[:3],
                restart_batch=4,
                max_trials=9,
            ) as (search, run),
            patch.object(
                HeuristicSearch,
                "_autotune_budget_exceeded_across_ranks",
                autospec=True,
                return_value=False,
            ),
        ):
            search.kernel.env.process_group_name = "ranks"
            search.autotune()
        self.assertEqual(run.timed, [flat(), *draws])
        self.assertEqual(run.batches.count("Restarts"), 2)
        self.assertEqual(search.stopped_because, "budget")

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
        self.assertEqual(search._timed, 1)
        self.assertEqual(run.timed, [flat(b0=64)])

    def test_no_config_that_runs_raises_the_compile_error(self):
        """No config compiles: the recovery draws random configs a batch at
        a time for as long as the budget has room, asks for none of them
        twice, and the search ends with the compile error of its first
        batch, the seeds', not with that of its last random draw."""
        seeds = [flat(), flat(b0=16)]
        with (
            scripted(lambda values: math.inf, seeds=seeds, max_trials=13) as (
                search,
                run,
            ),
            self.assertRaises(ScriptedCompileError) as raised,
        ):
            search.autotune()
        # the seeds (one is the untuned config), then the eleven trials
        # that are left: a batch of random configs, and what is left of one
        self.assertEqual(
            run.batches,
            ["Initial population"] + ["Random fallback population"] * 2,
        )
        self.assertEqual(run.batch_sizes, [2, search.restart_batch, 3])
        self.assertEqual(len(run.timed), 13)
        self.assertEqual(len({repr(values) for values in run.timed}), 13)
        self.assertEqual(str(raised.exception), "none of 2 configs compiled")

    def test_a_search_whose_prelude_took_a_reading_ends_without_a_config(self):
        """The seeds do not compile, and a random config has no reading because of
        the prelude (it ran out of memory beside its arguments, say). The search does
        not end with the seeds' compile error, but as one that may find a config
        alone (``BaseSearch.autotune``)."""
        with (
            patch.object(LocalBenchmarkProvider, "_prelude_failures", 1),
            scripted(lambda values: math.inf, seeds=[flat()], max_trials=4) as (
                search,
                _run,
            ),
            self.assertRaises(PreludeSearchFailed),
        ):
            search.autotune()

    def test_the_recovery_draws_random_batches_until_a_config_runs(self):
        """A kernel whose compiler accepts few configs: the seed does not
        compile, nor do the random configs of two batches. The third batch
        holds one that does, and the search goes on from it within its
        budget. A draw that repeats a config that failed is not timed
        again."""
        failing = [flat(b0=1), flat(b0=2), flat(b0=4), flat(b0=16)]
        runs = flat(b0=32, pid="xyz")

        def perf(values: list[object]) -> float:
            return bowl(values) if values == runs else math.inf

        with scripted(
            perf,
            seeds=[flat()],
            draws=[*failing[:2], failing[0], *failing[2:], runs, flat(b0=64)],
            max_trials=8,
            restart_batch=2,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.timed[:7], [flat(), *failing, runs, flat(b0=64)])
        self.assertEqual(
            run.batches[:4],
            ["Initial population"] + ["Random fallback population"] * 3,
        )
        self.assertEqual(run.batch_sizes[:4], [1, 2, 2, 2])
        self.assertNotIn("Random fallback population", run.batches[4:])
        # the eighth trial is a step from the config that runs
        self.assertEqual(len(run.timed), 8)
        self.assertEqual(search._timed, 8)
        self.assertEqual(ScriptedGeneration(()).flatten(best), runs)

    def test_the_recovery_ends_when_no_untried_config_is_left(self):
        """A kernel with four valid configs, none of which compiles, and a
        budget of a hundred: the recovery times each once and ends when a
        draw gives it no config it has not tried."""
        fields: list[tuple[str, int | None, ConfigSpecFragment]] = [
            ("pid_type", None, EnumFragment(("flat", "xyz"))),
            ("host_tensor_descriptors", None, BooleanFragment()),
        ]
        with (
            scripted(lambda values: math.inf, fields=fields, max_trials=100) as (
                search,
                run,
            ),
            self.assertRaises(ScriptedCompileError),
        ):
            search.autotune()
        self.assertEqual(
            sorted(run.timed, key=repr),
            [["flat", False], ["flat", True], ["xyz", False], ["xyz", True]],
        )
        self.assertEqual(
            run.batches, ["Initial population", "Random fallback population"]
        )

    def test_the_recovery_ends_where_every_draw_is_declined_or_dropped(self):
        """Configs that cost nothing do not keep the recovery going. Where
        the backend declines every config, as many are free as the budget
        has trials and the ones after them are counted: the recovery ends
        after twice the budget. Where the user's filter drops every config,
        none is counted and none declined: the recovery draws as many
        batches as the budget has trials."""
        for batch, sizes in ((3, [1, 3, 3, 1]), (1, [1] * 8)):
            with (
                self.subTest(restart_batch=batch),
                scripted(
                    bowl,
                    seeds=[flat()],
                    declined=lambda values: True,
                    max_trials=4,
                    restart_batch=batch,
                ) as (search, run),
            ):
                with self.assertRaises(ScriptedCompileError):
                    search.autotune()
                self.assertEqual(run.timed, [])
                # the seed and three draws are free, the four draws after
                # them are the budget's trials: a batch with a free one is
                # none of the batches the recovery is bounded by
                self.assertEqual(run.batch_sizes, sizes)
                self.assertEqual(len(run.declined), 8)
                self.assertEqual(len({repr(values) for values in run.declined}), 8)
                self.assertEqual(len(search._uncounted), 4)

        with (
            scripted(
                bowl,
                seeds=[flat()],
                filtered=lambda values: True,
                max_trials=3,
                restart_batch=2,
            ) as (search, run),
            self.assertRaises(NoConfigFound),
        ):
            search.autotune()
        self.assertEqual(run.timed, [])
        self.assertEqual(
            run.batches,
            ["Initial population"] + ["Random fallback population"] * 3,
        )
        self.assertEqual(run.batch_sizes, [1, 2, 2, 2])

    def test_the_recovery_draws_one_batch_once_the_time_budget_ran_out(self):
        """Past ``autotune_budget_seconds`` a batch still attempts a few
        configs while nothing was measured: the recovery draws the batch it
        always drew and no further one, however many trials are left. It
        draws that batch where the time ran out in the seeds' batch as well
        as where it ran out in its own."""
        for spent in (1, 2):
            with (
                self.subTest(batches_within_the_time=spent),
                scripted(
                    lambda values: math.inf,
                    seeds=[flat()],
                    max_trials=30,
                    restart_batch=2,
                ) as (search, run),
                patch.object(
                    HeuristicSearch,
                    "_autotune_budget_exceeded_across_ranks",
                    autospec=True,
                    side_effect=lambda self, spent=spent: len(run.batches) >= spent,
                ),
            ):
                with self.assertRaises(ScriptedCompileError):
                    search.autotune()
                self.assertEqual(
                    run.batches, ["Initial population", "Random fallback population"]
                )
                self.assertEqual(len(run.timed), 3)

    def test_the_recovery_asks_for_no_config_a_draw_was_timed_as(self):
        """The user's filter can hand the benchmark another config than the
        one a draw of the recovery asked for. That config was tried as much
        as the one asked for: a later draw of either is not timed again."""
        asked, timed_as = flat(b0=1), flat(b0=2)

        def rewrite(values: list[object]) -> list[object]:
            return list(timed_as) if values == asked else values

        with (
            scripted(
                lambda values: math.inf,
                seeds=[flat()],
                draws=[asked, flat(b0=4), timed_as, asked, flat(b0=16), flat(b0=32)],
                rewrite=rewrite,
                max_trials=5,
                restart_batch=2,
            ) as (search, run),
            self.assertRaises(ScriptedCompileError),
        ):
            search.autotune()
        self.assertEqual(
            run.timed, [flat(), timed_as, flat(b0=4), flat(b0=16), flat(b0=32)]
        )
        self.assertEqual(run.batch_sizes, [1, 2, 2])

    def test_the_recovery_of_a_large_budget_ends_after_its_own_trials(self):
        """A search that runs until it converges has its whole cap as its
        budget when the first batch is timed, and ``max_trials`` can be
        large. Where nothing compiles, the recovery goes through
        ``_RECOVERY_TRIALS`` configs of its own and no more, which is what a
        full search's budget gives it; where the backend declines every
        config, as many are free before that. A config that runs among them
        is found, and the search goes on from it."""
        self.assertEqual(_RECOVERY_TRIALS, 100)
        for budget in (
            {"max_generations": 20},
            {"max_generations": 3},
            {"max_trials": 300},
        ):
            with self.subTest(**budget, failure="compile"):
                with (
                    scripted(lambda values: math.inf, seeds=[flat()], **budget) as (
                        search,
                        run,
                    ),
                    self.assertRaises(ScriptedCompileError) as raised,
                ):
                    search.autotune()
                # the seed, which is the untuned config, then the recovery's
                self.assertEqual(len(run.timed), 1 + _RECOVERY_TRIALS)
                self.assertEqual(len({repr(values) for values in run.timed}), 101)
                self.assertEqual(run.batch_sizes, [1, *[search.restart_batch] * 12, 4])
                self.assertEqual(str(raised.exception), "none of 1 configs compiled")
            with self.subTest(**budget, failure="declined"):
                with (
                    scripted(
                        bowl, seeds=[flat()], declined=lambda values: True, **budget
                    ) as (search, run),
                    self.assertRaises(ScriptedCompileError),
                ):
                    search.autotune()
                self.assertEqual(run.timed, [])
                # the seed, then a hundred that are free and a hundred that
                # are the recovery's trials
                self.assertEqual(len(run.declined), 1 + 2 * _RECOVERY_TRIALS)
                self.assertEqual(len(search._uncounted), 1 + _RECOVERY_TRIALS)

        # configs that cost nothing, which the user's filter drops: as many
        # batches as the recovery has trials
        with (
            scripted(
                bowl,
                seeds=[flat()],
                filtered=lambda values: True,
                max_trials=300,
                restart_batch=2,
            ) as (search, run),
            self.assertRaises(NoConfigFound),
        ):
            search.autotune()
        self.assertEqual(run.batch_sizes, [1, *[2] * _RECOVERY_TRIALS])

        # the budget of a full search and smaller ones are the bound, as
        # they are without the limit
        with (
            scripted(lambda values: math.inf, seeds=[flat()], max_trials=100) as (
                search,
                run,
            ),
            self.assertRaises(ScriptedCompileError),
        ):
            search.autotune()
        self.assertEqual(len(run.timed), 100)

        # one config in six runs: the recovery of a search that runs until
        # it converges finds one, and the search ends as any other
        def perf(values: list[object]) -> float:
            runs = values[PID] == "persistent_blocked" and values[HOST]
            return bowl(values) if runs else math.inf

        with scripted(perf, seeds=[flat()], max_generations=20) as (search, run):
            best = search.autotune()
        self.assertEqual(run.batches[1], "Random fallback population")
        self.assertTrue(math.isfinite(perf(ScriptedGeneration(()).flatten(best))))
        self.assertLessEqual(search._timed, 20 * search.convergence_window)

    def test_seeds_that_wait_take_their_slots_before_further_random_batches(self):
        """Nothing of the first batch ran, and seeds still wait for a slot
        of their allowance, which the first batch's free configs left: the
        recovery times the untuned config and one random batch, the seeds
        take their slots, and the one that runs is returned. The recovery's
        further random batches would have spent the budget ahead of it.
        That seed's reading is the search's first: it settles the timer of
        the candidates, as a reading of the first batch does."""
        # Four user seeds under a budget of three: the user's filter drops
        # the first three, one of which is the untuned config, and every
        # config but the fourth seed gives a wrong result.
        user = [flat(), flat(b0=16), flat(b0=32), flat(b0=4)]
        # the configs with a reading among those each settling was given
        settled: list[list[list[object]]] = []

        def settle(
            self: HeuristicSearch,
            members: list[PopulationMember],
            visited: object = None,
        ) -> None:
            settled.append(
                [
                    list(member.flat_values)
                    for member in members
                    if member.perfs and math.isfinite(member.perf)
                ]
            )

        with (
            patch.object(
                HeuristicSearch,
                "_settle_candidate_timer",
                autospec=True,
                side_effect=settle,
            ),
            scripted(
                bowl,
                user_seeds=user,
                filtered=lambda values: values in user[:3],
                wrong=lambda values: values != user[3],
                draws=[flat(b0=1), flat(b0=2), flat(b0=64)],
                max_trials=3,
                restart_batch=1,
            ) as (search, run),
        ):
            best = search.autotune()
        self.assertEqual(
            run.batches[:3],
            ["Initial population", "Random fallback population", "Seeds"],
        )
        self.assertEqual(run.batch_sizes[:3], [3, 1, 1])
        self.assertEqual(run.timed[:2], [flat(b0=1), user[3]])
        self.assertEqual(run.batches.count("Random fallback population"), 1)
        self.assertTrue(search._seed_ran)
        self.assertEqual(search._timed, 3)
        self.assertEqual(ScriptedGeneration(()).flatten(best), user[3])
        self.assertEqual(settled, [[user[3]]])

        # The seed that waited takes the last trial and does not compile:
        # the search ends with that compile error, the only one a batch
        # kept.
        user = [flat(), flat(b0=16), flat(b0=4)]
        with (
            scripted(
                lambda values: math.inf if values == user[2] else bowl(values),
                user_seeds=user,
                filtered=lambda values: values in user[:2],
                wrong=lambda values: values not in user,
                draws=[flat(b0=1)],
                max_trials=2,
                restart_batch=1,
            ) as (search, run),
            self.assertRaises(ScriptedCompileError) as raised,
        ):
            search.autotune()
        self.assertEqual(
            run.batches, ["Initial population", "Random fallback population", "Seeds"]
        )
        self.assertEqual(run.timed, [flat(b0=1), user[2]])
        self.assertEqual(str(raised.exception), "none of 1 configs compiled")

        # A first batch with a compile error of its own: the error waits
        # for the seeds as well, and is not raised where one of them runs.
        seeds = [flat(b0=1 << i, b1=1 << i) for i in range(6) if i != 3]
        order = list(most_different_first(seeds))
        with scripted(
            lambda values: bowl(values) if values == order[4] else math.inf,
            seeds=seeds,
            declined=lambda values: values in order[:3],
            draws=[flat(b0=1)],
            max_trials=8,
            seed_trials=4,
            restart_batch=1,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(run.declined, order[:3])
        self.assertEqual(
            run.batches[:4],
            [*RECOVERY_BEGUN, "Seeds"],
        )
        self.assertEqual(run.timed[:4], [order[3], flat(), flat(b0=1), order[4]])
        self.assertEqual(run.batches.count("Random fallback population"), 1)
        self.assertTrue(search._seed_ran)
        self.assertEqual(ScriptedGeneration(()).flatten(best), order[4])

    def test_the_recovery_goes_on_where_no_seed_that_waited_ran(self):
        """The backend declines every compiler seed, at no cost, the kernel
        has more of them than the first batch takes, and the config it runs
        with untuned does not compile. The recovery times that config and
        one random batch, the seeds that waited take the slots that are
        left (and are declined), and the recovery goes on with random
        batches until a config runs: the search starts from that config, as
        one that starts from no seed."""
        seeds = [flat(b0=1 << i) for i in range(7) if i != 3]
        order = list(most_different_first(seeds))
        runs = flat(b1=4)

        def perf(values: list[object]) -> float:
            fails = values == flat() or (values[B1] != 8 and values != runs)
            return math.inf if fails else bowl(values)

        with scripted(
            perf,
            seeds=seeds,
            declined=lambda values: values in seeds,
            draws=[flat(b1=1), flat(b1=2), runs],
            max_trials=10,
            seed_trials=4,
            restart_batch=1,
        ) as (search, run):
            best = search.autotune()
        self.assertEqual(
            run.batches[:6],
            [*RECOVERY_BEGUN, "Seeds", *["Random fallback population"] * 2],
        )
        self.assertEqual(run.batch_sizes[:6], [4, 1, 1, 2, 1, 1])
        self.assertEqual(run.declined, order)
        self.assertEqual(run.timed[:4], [flat(), flat(b1=1), flat(b1=2), runs])
        self.assertEqual(run.batches.count("Random fallback population"), 3)
        self.assertFalse(search._seed_ran)
        self.assertEqual(len(search._uncounted), 6)
        self.assertEqual(search._timed, 10)
        self.assertTrue(math.isfinite(perf(ScriptedGeneration(()).flatten(best))))

        # no config runs: the error is the first batch's, raised once the
        # seeds that waited and the recovery's own trials are through
        with (
            scripted(
                lambda values: math.inf,
                seeds=seeds,
                declined=lambda values: values in seeds,
                max_trials=10,
                seed_trials=4,
                restart_batch=1,
            ) as (search, run),
            self.assertRaises(ScriptedCompileError) as raised,
        ):
            search.autotune()
        self.assertEqual(str(raised.exception), "none of 4 configs compiled")
        self.assertEqual(run.declined, order)
        self.assertEqual(
            run.batches,
            [*RECOVERY_BEGUN, "Seeds", *["Random fallback population"] * 8],
        )
        self.assertEqual(len(run.timed), 10)

    # A seed that fails, and two draws of its recovery: one generates the
    # seed's code and runs, so the provider gives the seed's member its
    # reading (``_apply_effective_source_repairs``), and another config.
    REPAIRED_SEED, REPAIRING_DRAW, OTHER_DRAW = flat(b0=64), flat(b0=32), flat(b0=16)

    def repaired(
        self, *, readable: bool, reread: dict[str, float], **kwargs: Any
    ) -> tuple[HeuristicSearch, Run, list[object]]:
        """The search of ``REPAIRED_SEED`` under a budget of four, and the
        config it returns. ``readable``: whether the timer the search
        settles on reads the kernel of the draw that repairs the seed
        (where it does not, the settling drops the members with that
        kernel, as a move to the CUDA activity trace does).
        ``reread[repr(flat)]`` is what a config reads when it is re-timed,
        where that is not its first reading."""
        generation = ScriptedGeneration(())
        seed, draw, other = self.REPAIRED_SEED, self.REPAIRING_DRAW, self.OTHER_DRAW
        readings = {repr(draw): 0.5, repr(seed): 0.5, repr(other): 1.0}
        # the function of the draw's kernel, where the timer cannot read it
        unreadable: list[object] = []

        def settle(
            self: HeuristicSearch,
            members: list[PopulationMember],
            visited: object = None,
        ) -> None:
            members[:] = [m for m in members if all(m.fn is not f for f in unreadable)]

        with (
            scripted(
                # the seed and the untuned config do not compile
                lambda values: (
                    readings.get(repr(values), 2.0)
                    if values not in (seed, flat())
                    else math.inf
                ),
                reread=lambda values: reread.get(
                    repr(values), readings.get(repr(values), 2.0)
                ),
                seeds=[seed],
                draws=[draw, other],
                # (no step of the search comes back to the seed's config)
                policy=HeuristicPolicy(
                    leave=frozenset(key for key, _, _ in FIELDS), geometry=()
                ),
                max_trials=4,
                restart_batch=2,
                **kwargs,
            ) as (search, run),
            repairing(seed, draw, None if readable else unreadable),
            patch.object(
                HeuristicSearch,
                "_settle_candidate_timer",
                autospec=True,
                side_effect=settle,
            ),
        ):
            best = search.autotune()
        self.assertEqual(run.timed[:4], [seed, flat(), draw, other])
        return search, run, generation.flatten(best)

    def test_a_seed_that_a_draw_repaired_leaves_with_it_on_a_timer_that_reads_neither(
        self,
    ):
        """The timer is settled over everything tried, the repaired seed
        with the draw whose reading it took. Where the search moves to a
        timer that reads another config and not that kernel, both leave
        the search: the seed is not the incumbent on a reading the search's
        timer does not give, and its config is not known as timed."""
        generation = ScriptedGeneration(())
        seed, draw, other = self.REPAIRED_SEED, self.REPAIRING_DRAW, self.OTHER_DRAW
        search, run, best = self.repaired(readable=False, reread={})
        self.assertEqual(best, other)
        self.assertNotIn(seed, [list(m.flat_values) for m in search.population])
        self.assertNotIn(draw, [list(m.flat_values) for m in search.population])
        for values in (seed, draw):
            self.assertNotIn(generation.unflatten(values), search._known)
        # (the untuned config failed and has no reading that a timer could
        # not read: it stays tried)
        self.assertIn(generation.unflatten(flat()), search._known)
        self.assertIn(flat(), [list(m.flat_values) for m in search.population])
        # The seed was counted when it failed. The draw was compiled and
        # timed and is not counted: the search does not keep a config of
        # the batch that settles the timer which that timer cannot read,
        # and such a config leaves it one more trial.
        self.assertEqual(search._timed, 4)
        self.assertEqual(len(run.timed), 5)

    def test_a_seed_that_a_draw_repaired_is_one_kernel_with_the_draw(self):
        """Where the settled timer reads the draw, a search that drops
        source aliases has one member for the kernel that the repaired seed
        and the draw share: the draw's, which also stands for the seed's
        config. The kernel takes one place among the configs that are
        confirmed, so the other draw, which reads fastest there, is
        returned (with two places for one kernel it would not be read)."""
        generation = ScriptedGeneration(())
        seed, draw, other = self.REPAIRED_SEED, self.REPAIRING_DRAW, self.OTHER_DRAW
        search, run, best = self.repaired(
            readable=True, reread={repr(other): 0.3}, collapse=True, confirm_top=2
        )
        self.assertEqual(best, other)
        population = [list(m.flat_values) for m in search.population]
        self.assertEqual(population.count(draw), 1)
        self.assertNotIn(seed, population)
        holder = search._known.get(generation.unflatten(draw))
        assert holder is not None
        self.assertEqual(list(holder.flat_values), draw)
        self.assertIs(search._known.get(generation.unflatten(seed)), holder)
        # every config was counted once: the seed when it failed
        self.assertEqual(search._timed, 4)
        self.assertEqual(len(run.timed), 4)

    def test_a_known_config_that_its_batch_repairs_comes_back_as_its_kernel(self):
        """A batch can ask for a config that failed before, which the search
        knows, beside a new config that generates its code and runs: the
        provider repairs the known member. The call returns the member that
        holds the kernel for both configs, so a restart batch that draws
        the two starts no branch from a second config of that kernel."""
        generation = ScriptedGeneration(())
        failed, proves = flat(b0=64), flat(b0=32)
        with (
            scripted(
                lambda values: math.inf if values == failed else bowl(values),
                seeds=[flat(), failed],
                policy=HeuristicPolicy(
                    leave=frozenset(key for key, _, _ in FIELDS), geometry=()
                ),
                collapse=True,
                max_trials=4,
                restart_batch=0,
            ) as (search, run),
            repairing(failed, proves),
        ):
            search.autotune()
            self.assertEqual(run.timed, [flat(), failed])
            known = search._known.get(generation.unflatten(failed))
            assert known is not None
            self.assertFalse(math.isfinite(search._first(known)))
            first, second = search._time([failed, proves], "Restarts")
            assert first is not None and second is not None
            self.assertEqual(list(second.flat_values), proves)
            self.assertIs(first, second)
            self.assertIsNot(first, known)
            self.assertIs(search._known.get(generation.unflatten(failed)), second)
            self.assertNotIn(failed, [list(m.flat_values) for m in search.population])
            self.assertEqual(search._timed, 3)

    def test_an_earlier_winner_repairs_a_failed_config(self):
        """It generates the code of a config of the first batch that failed, and runs.
        That config is one more of its kernel, as where a later batch proves it."""
        generation = ScriptedGeneration(())
        failed, proves = flat(b0=64), flat(b0=32)
        # (beside a seed that runs, and alone)
        for seeds in ([flat(), failed], [failed]):
            with (
                self.subTest(seeds=seeds),
                scripted(
                    lambda values: math.inf if values == failed else bowl(values),
                    seeds=seeds,
                    collapse=True,
                    max_trials=len(seeds),
                    restart_batch=0,
                ) as (search, run),
                repairing(failed, proves),
            ):
                start_from(search, [], [proves])
                search.autotune()
                self.assertEqual(run.timed[: len(seeds) + 1], [*seeds, proves])
                known = search._known.get(generation.unflatten(failed))
                assert known is not None
                self.assertEqual(list(known.flat_values), proves)
                held = [list(m.flat_values) for m in search.population]
                self.assertNotIn(failed, held)

    def test_a_known_config_that_leaves_with_its_repair_is_not_returned(self):
        """The batch that settles the timer can ask for a config that failed
        before, which the search knows, beside a new config that generates
        its code and runs (a repair) and a third config. Where the settled
        timer reads the third and not that kernel, both configs of the
        kernel leave the search (``_first_batch``), and the call returns no
        member for either: a seed among them is no seed that ran."""
        # Seven user seeds under a budget of four. The filter drops the
        # first four, and the random draw; the untuned config, which is the
        # fifth seed, does not compile when the recovery times it; the
        # seeds that waited are asked for in one batch.
        dropped = [flat(b0=1 << i, b1=1) for i in range(4)]
        failed, proves, other = flat(), flat(b0=32), flat(b0=16)
        draw = flat(b0=64, b1=64)
        unreadable: list[object] = []
        calls: list[tuple[list[list[object]], list[PopulationMember | None]]] = []
        time = HeuristicSearch._time

        def timed(
            self: HeuristicSearch, flats: Sequence[list[object]], *args: Any, **kw: Any
        ) -> list[PopulationMember | None]:
            results = time(self, flats, *args, **kw)
            calls.append(([list(flat) for flat in flats], results))
            return results

        def settle(
            self: HeuristicSearch,
            members: list[PopulationMember],
            visited: object = None,
        ) -> None:
            members[:] = [m for m in members if all(m.fn is not f for f in unreadable)]

        with (
            scripted(
                lambda values: math.inf if values == failed else bowl(values),
                user_seeds=[*dropped, failed, proves, other],
                filtered=lambda values: values in [*dropped, draw],
                draws=[draw],
                policy=HeuristicPolicy(
                    leave=frozenset(key for key, _, _ in FIELDS), geometry=()
                ),
                max_trials=4,
                restart_batch=1,
            ) as (search, run),
            repairing(failed, proves, unreadable),
            patch.object(HeuristicSearch, "_time", new=timed),
            patch.object(
                HeuristicSearch,
                "_settle_candidate_timer",
                autospec=True,
                side_effect=settle,
            ),
        ):
            best = search.autotune()
            (results,) = (
                results for flats, results in calls if flats == [failed, proves, other]
            )
            self.assertEqual(run.batches[:4], [*RECOVERY_BEGUN, "Seeds"])
            self.assertEqual(run.timed[:3], [failed, proves, other])
            self.assertIsNone(results[0])
            self.assertIsNone(results[1])
            kept = results[2]
            assert kept is not None
            self.assertEqual(list(kept.flat_values), other)
            generation = ScriptedGeneration(())
            for values in (failed, proves):
                self.assertNotIn(generation.unflatten(values), search._known)
            self.assertEqual(generation.flatten(best), other)

    def test_a_candidate_that_a_later_batch_repaired_contests_as_its_kernel(self):
        """A stage keeps the members it timed until it lets them contest
        the incumbent, and one of them can have failed and taken a later
        config's reading since (a repair): it is then a second config of
        that config's kernel. The contest reads it as the member that holds
        the kernel, which is the one that takes the incumbent's place."""
        seeds = [flat(b0=16), flat(b1=16)]
        faster: list[list[object]] = []
        with scripted(
            bowl,
            reread=lambda values: 0.1 if values in faster else bowl(values),
            seeds=seeds,
            policy=HeuristicPolicy(
                leave=frozenset(key for key, _, _ in FIELDS), geometry=()
            ),
            collapse=True,
            max_trials=2,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
            incumbent = search._incumbent
            assert incumbent is not None
            (kernel,) = (m for m in search.population if m is not incumbent)
            # what a repair leaves of a member that failed: the kernel's
            # function and reading, under its own config
            repaired = search.make_unbenchmarked(flat(b0=4))
            assert repaired is not None
            repaired.fn, repaired.status = kernel.fn, "deduplicated"
            repaired.perfs = [kernel.perf]
            self.assertIs(search._kernel_holder(repaired), kernel)
            # (what the seeds' contest remembers of the pair)
            search._lost.clear()
            search._slower.clear()
            faster.append(list(kernel.flat_values))
            self.assertTrue(search._contest([repaired, kernel]))
            self.assertIs(search._incumbent, kernel)
            self.assertEqual(
                run.rereads[-1],
                [list(incumbent.flat_values), list(kernel.flat_values)],
            )

    def test_the_recovery_has_what_the_first_batch_left_of_the_budget(self):
        """The recovery's allowances are the room the budget has after the
        first batch. Nine seeds that failed leave a budget of ten one
        trial: the recovery counts one config of its own, one config that
        the backend declines is free in it, and it draws one batch of
        configs that cost nothing."""
        seeds = [flat(b0=1 << i, b1=1 << j) for i in range(3) for j in range(3)]

        def perf(values: list[object]) -> float:
            return math.inf if values in seeds else bowl(values)

        with (
            scripted(
                perf,
                seeds=seeds,
                declined=lambda values: values not in seeds,
                max_trials=10,
                seed_trials=9,
            ) as (search, run),
            self.assertRaises(ScriptedCompileError) as raised,
        ):
            search.autotune()
        self.assertEqual(len(run.timed), 9)
        # the untuned config, which is free, and one draw, which is the trial
        self.assertEqual(run.declined[0], flat())
        self.assertEqual(len(run.declined), 2)
        self.assertEqual(len(search._uncounted), 1)
        self.assertEqual(search._timed, 10)
        self.assertEqual(str(raised.exception), "none of 9 configs compiled")

        with (
            scripted(
                perf,
                seeds=seeds,
                filtered=lambda values: values not in seeds,
                max_trials=10,
                seed_trials=9,
            ) as (search, run),
            self.assertRaises(ScriptedCompileError),
        ):
            search.autotune()
        self.assertEqual(run.batches, RECOVERY_BEGUN)
        self.assertEqual(run.batch_sizes, [9, 1, 1])
        self.assertEqual(search._timed, 9)

    def test_in_a_process_group_the_recovery_draws_one_random_batch(self):
        """The ranks of a process group take the same steps, and each reads
        the time budget off its own clock: the recovery of such a search is
        the untuned config and one random batch, without the further
        batches, whose loop asks for the time budget. With seeds that wait,
        it raises the compile error after that batch, as it does without
        them; where no config had one, those seeds take their slots, as
        they do outside a group."""

        def searched(
            group: bool, **kwargs: Any
        ) -> tuple[Run, list[int], list[object] | None]:
            asked: list[int] = []

            def exceeded(self: HeuristicSearch) -> bool:
                asked.append(len(run.batches))
                return False

            with (
                scripted(**kwargs) as (search, run),
                patch.object(
                    HeuristicSearch,
                    "_autotune_budget_exceeded_across_ranks",
                    autospec=True,
                    side_effect=exceeded,
                ),
            ):
                search.kernel.env.process_group_name = "ranks" if group else None
                try:
                    best = ScriptedGeneration(()).flatten(search.autotune())
                except ScriptedCompileError:
                    best = None
            return run, asked, best

        # nothing compiles
        nothing: dict[str, Any] = {
            "perf_of": lambda values: math.inf,
            "seeds": [flat()],
            "max_trials": 7,
            "restart_batch": 2,
        }
        run, asked, best = searched(True, **nothing)
        self.assertIsNone(best)
        self.assertEqual(
            run.batches, ["Initial population", "Random fallback population"]
        )
        # (asked once, by the seeds, before anything was timed)
        self.assertEqual(asked, [0])
        run, asked, best = searched(False, **nothing)
        self.assertIsNone(best)
        self.assertEqual(
            run.batches,
            ["Initial population"] + ["Random fallback population"] * 3,
        )
        self.assertEqual(asked, [0, 2, 3])

        # The user's filter drops the first four seeds and the fifth waits;
        # the untuned config and the random draw do not compile.
        seeds = [flat(b0=1 << i) for i in range(6) if i != 3]
        order = list(most_different_first(seeds))
        waits: dict[str, Any] = {
            "perf_of": lambda values: bowl(values) if values == order[4] else math.inf,
            "seeds": seeds,
            "filtered": lambda values: values in order[:4],
            "draws": [flat(b1=16)],
            "max_trials": 6,
            "seed_trials": 4,
            "restart_batch": 1,
        }
        run, asked, best = searched(True, **waits)
        self.assertIsNone(best)
        self.assertEqual(run.batches, RECOVERY_BEGUN)
        self.assertEqual(asked, [0])
        run, asked, best = searched(False, **waits)
        self.assertEqual(best, order[4])
        self.assertEqual(
            run.batches[:4],
            [*RECOVERY_BEGUN, "Seeds"],
        )

        # The filter drops the untuned config and the draw as well: no
        # compile error ends the group's search, and the fifth seed runs.
        # (The seeds' loop asks before it takes that seed, as it did.)
        dropped = {**waits, "filtered": lambda values: values != order[4]}
        run, asked, best = searched(True, **dropped)
        self.assertEqual(best, order[4])
        self.assertEqual(run.batches[:4], [*RECOVERY_BEGUN, "Seeds"])
        self.assertEqual(asked[:2], [0, 3])
        self.assertNotIn("Random fallback population", run.batches[3:])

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

    def test_the_confirmation_reads_nothing_once_the_time_budget_is_spent(self):
        """The confirmation's rounds are timing work that
        ``autotune_budget_seconds`` covers. The time budget is asked before
        each round, and once it is spent the search returns its incumbent
        without a further reading, as the single-pass verification of the
        other searches returns their best there: a round that was read
        before confirms nothing by itself, but an incumbent that failed in
        it is not returned. A search that ended on its budget of timed
        configs, with time left, still confirms."""

        def first(values: list[object]) -> float:
            return {8: 1.0, 16: 1.005, 32: 1.008}.get(cast("int", values[B0]), 2.0)

        def searched(
            rounds_within_the_time: int | None, fails: bool = False
        ) -> tuple[list[object], list[int], list[int]]:
            # The finalists of each confirmation round, and the rounds read
            # at each question about the time budget.
            confirmed: list[int] = []
            asked: list[int] = []
            reread = HeuristicSearch._reread

            def beside(values: list[object]) -> float:
                # As in the test above: the incumbent holds during the
                # search, and the confirmation's median picks 16.
                if fails and confirmed and values == flat():
                    # the incumbent errors when it is confirmed
                    return math.inf
                return {8: 1.0, 16: 0.995, 32: 1.02}.get(cast("int", values[B0]), 2.0)

            def counted(
                self: HeuristicSearch, members: list[PopulationMember], desc: str
            ) -> list[float]:
                if desc == "Confirming":
                    confirmed.append(len(members))
                return reread(self, members, desc)

            def spent(self: HeuristicSearch) -> bool:
                asked.append(len(confirmed))
                # (not before the seeds, which ask ahead of their batch)
                return (
                    rounds_within_the_time is not None
                    and bool(run.batches)
                    and len(confirmed) >= rounds_within_the_time
                )

            with (
                scripted(
                    first,
                    seeds=[flat(), flat(b0=16), flat(b0=32)],
                    reread=beside,
                    max_trials=3,
                    seed_trials=3,
                ) as (search, run),
                patch.object(
                    HeuristicSearch, "_reread", autospec=True, side_effect=counted
                ),
                patch.object(
                    HeuristicSearch,
                    "_autotune_budget_exceeded_across_ranks",
                    autospec=True,
                    side_effect=spent,
                ),
            ):
                best = ScriptedGeneration(()).flatten(search.autotune())
                # (the budget of timed configs ended every one of them)
                self.assertEqual(search.stopped_because, "budget")
            return best, confirmed, asked

        # Time left: both rounds, each asked for, and the median's pick.
        best, confirmed, asked = searched(None)
        self.assertEqual(best, flat(b0=16))
        self.assertEqual(confirmed, [3, 3])
        self.assertEqual(asked, [0, 0, 1])
        # Spent before the first round: the incumbent, and no reading.
        best, confirmed, asked = searched(0)
        self.assertEqual(best, flat())
        self.assertEqual(confirmed, [])
        self.assertEqual(asked, [0, 0])
        # Spent before the second: the round that was read decides nothing.
        best, confirmed, asked = searched(1)
        self.assertEqual(best, flat())
        self.assertEqual(confirmed, [3])
        self.assertEqual(asked, [0, 0, 1])
        # Unless the incumbent failed in it: the fastest config that stands.
        best, confirmed, asked = searched(1, fails=True)
        self.assertEqual(best, flat(b0=16))
        self.assertEqual(confirmed, [3])

    def test_the_ranks_of_a_process_group_confirm_together(self):
        """A confirmation round is a re-timing that the ranks of a process
        group make together, so they agree on whether to read it: before
        each round the ranks gather their answers about the time budget,
        for every kernel, and no rank reads a round once the budget is
        spent on one of them. (The stages' question about the time budget
        gathers the answers only for a kernel with the CuTe flash search
        surface: here each rank would read its own clock.)"""

        def first(values: list[object]) -> float:
            return {8: 1.0, 16: 1.005, 32: 1.008}.get(cast("int", values[B0]), 2.0)

        def beside(values: list[object]) -> float:
            return {8: 1.0, 16: 0.995, 32: 1.02}.get(cast("int", values[B0]), 2.0)

        def searched(
            rounds_of_the_peer: int | None, group: str | None = "ranks"
        ) -> tuple[list[object], list[int], list[tuple[bool, str | None]]]:
            # The finalists of each confirmation round, and what was
            # gathered: this rank's answer and the group asked.
            confirmed: list[int] = []
            gathered: list[tuple[bool, str | None]] = []
            reread = HeuristicSearch._reread

            def counted(
                self: HeuristicSearch, members: list[PopulationMember], desc: str
            ) -> list[float]:
                if desc == "Confirming":
                    confirmed.append(len(members))
                return reread(self, members, desc)

            def gather(answer: bool, process_group_name: str | None = None) -> list:
                gathered.append((answer, process_group_name))
                if process_group_name is None:
                    return [answer]
                # (the other rank: out of time after that many rounds)
                peer = (
                    rounds_of_the_peer is not None
                    and len(confirmed) >= rounds_of_the_peer
                )
                return [answer, peer]

            with (
                scripted(
                    first,
                    seeds=[flat(), flat(b0=16), flat(b0=32)],
                    reread=beside,
                    max_trials=3,
                    seed_trials=3,
                ) as (search, run),
                patch.object(
                    HeuristicSearch, "_reread", autospec=True, side_effect=counted
                ),
                # This rank has time left at every question.
                patch.object(
                    HeuristicSearch,
                    "_autotune_budget_exceeded_across_ranks",
                    autospec=True,
                    return_value=False,
                ),
                patch.object(heuristic_search, "all_gather_object", side_effect=gather),
            ):
                search.kernel.env.process_group_name = group
                best = ScriptedGeneration(()).flatten(search.autotune())
            return best, confirmed, gathered

        # Every rank has time: both rounds, each agreed on, and the pick.
        best, confirmed, gathered = searched(None)
        self.assertEqual(best, flat(b0=16))
        self.assertEqual(confirmed, [3, 3])
        # (only the confirmation gathers: the seeds asked before it)
        self.assertEqual(gathered, [(False, "ranks")] * 2)
        # Another rank is out of time before the first round: this one
        # reads none either, and returns its incumbent.
        best, confirmed, gathered = searched(0)
        self.assertEqual(best, flat())
        self.assertEqual(confirmed, [])
        self.assertEqual(gathered, [(False, "ranks")])
        # And before the second: no rank reads it.
        best, confirmed, gathered = searched(1)
        self.assertEqual(best, flat())
        self.assertEqual(confirmed, [3])
        self.assertEqual(gathered, [(False, "ranks")] * 2)
        # Outside a group the answer is this process's.
        best, confirmed, gathered = searched(0, group=None)
        self.assertEqual(best, flat(b0=16))
        self.assertEqual(confirmed, [3, 3])
        self.assertEqual(gathered, [(False, None)] * 2)

    def test_a_spent_time_budget_leaves_the_search_its_first_batch(self):
        """The time budget ends the seeds once the provider attempted one
        of them, or a config ran, and not before. A search whose time
        budget is spent ahead of its first batch still hands that to the
        provider, which attempts a few of its configs while nothing was
        measured (a ``skipped`` config here is one it left out), as it
        does for a batch that the time runs out in; and it hands over the
        seeds after a batch of which the user's filter dropped every
        config. So the search returns the first of its seeds that runs,
        the user's ahead of the compiler's, where it took no seed and went
        to its recovery (the untuned config, one batch of random configs):
        a kernel whose filter drops those and admits a seed ended in
        ``NoConfigFound``. Where no seed that was attempted runs, the
        search goes to that recovery, as it did."""
        user = [flat(b0=16, warps=8), flat(b0=32, warps=8)]
        compiler = [flat(b0=1), flat(b0=2), flat(b0=4)]
        # (the order the search takes the compiler's seeds in)
        order = list(most_different_first(compiler))
        draws = [flat(b0=16), flat(b0=32)]

        def searched(
            group: bool = False, **kwargs: Any
        ) -> tuple[Run, list[object] | type[Exception]]:
            with (
                scripted(
                    kwargs.pop("perf_of", bowl),
                    **{
                        "seeds": compiler,
                        "draws": draws,
                        "restart_batch": 2,
                        "max_trials": 20,
                        **kwargs,
                    },
                ) as (search, run),
                patch.object(
                    HeuristicSearch,
                    "_autotune_budget_exceeded_across_ranks",
                    autospec=True,
                    return_value=True,
                ),
            ):
                if group:
                    search.kernel.env.process_group_name = "ranks"
                try:
                    return run, ScriptedGeneration(()).flatten(search.autotune())
                except (NoConfigFound, ScriptedCompileError) as error:
                    return run, type(error)

        # The filter admits one seed of the user's: it is timed once, in
        # the first batch, and returned without a further reading (the
        # confirmation is past the time budget too).
        run, best = searched(
            user_seeds=user[:1], filtered=lambda values: values != user[0]
        )
        self.assertEqual(best, user[0])
        self.assertEqual(run.batches, ["Initial population"])
        self.assertEqual(run.batch_sizes, [4])
        self.assertEqual(run.timed, user[:1])
        self.assertEqual(run.rereads, [])
        # It admits one seed of the compiler's, of a kernel without a
        # user's: that one, where the recovery found no config.
        run, best = searched(filtered=lambda values: values != compiler[0])
        self.assertEqual(best, compiler[0])
        self.assertEqual(run.batches, ["Initial population"])
        self.assertEqual(run.timed, compiler[:1])
        # The provider stops at the first config that runs: the user's
        # first seed that does, ahead of the compiler's.
        run, best = searched(
            user_seeds=user,
            perf_of=lambda values: math.inf if values == user[0] else bowl(values),
            skipped=lambda values: values in compiler,
        )
        self.assertEqual(best, user[1])
        self.assertEqual(run.batches, ["Initial population"])
        self.assertEqual(run.timed, user)
        # Without a user's seed, the compiler's first.
        run, best = searched(skipped=lambda values: values in order[1:])
        self.assertEqual(best, order[0])
        self.assertEqual(run.batches, ["Initial population"])
        self.assertEqual(run.timed, order[:1])
        # As for the ranks of a process group, which take the batch
        # whatever their own clocks say.
        run, best = searched(group=True, skipped=lambda values: values in order[1:])
        self.assertEqual(best, order[0])
        self.assertEqual(run.batches, ["Initial population"])
        # The budget of timed configs cuts the first batch as it cuts any.
        run, best = searched(user_seeds=user, max_trials=1)
        self.assertEqual(best, user[0])
        self.assertEqual(run.batch_sizes, [1])
        self.assertEqual(run.timed, user[:1])
        # The seeds end with the batch of which the provider attempted a
        # config: one that waits for the slot which a config the filter
        # dropped left is not taken.
        run, best = searched(seed_trials=2, filtered=lambda values: values == order[0])
        self.assertEqual(best, order[1])
        self.assertEqual(run.batches, ["Initial population"])
        self.assertEqual(run.batch_sizes, [2])
        self.assertEqual(run.timed, order[1:2])
        # Also where the backend declined that config, which costs no
        # trial: the provider spent an attempt on it. (Nothing of the
        # recovery runs here, and the seed that waits is not taken.)
        run, best = searched(
            seed_trials=2,
            declined=lambda values: values in order[:2],
            filtered=lambda values: values in draws,
            perf_of=lambda values: math.inf if values == flat() else bowl(values),
        )
        self.assertIs(best, ScriptedCompileError)
        self.assertEqual(run.batches, RECOVERY_BEGUN)
        self.assertEqual(run.declined, order[:2])
        self.assertEqual(run.timed, [flat()])
        # The provider attempted no config of a batch of which the filter
        # dropped every one: the seeds go on behind it (and behind its
        # recovery, whose configs the filter drops too) to the one the
        # filter admits.
        run, best = searched(seed_trials=2, filtered=lambda values: values != order[2])
        self.assertEqual(best, order[2])
        self.assertEqual(run.batches, [*RECOVERY_BEGUN, "Seeds"])
        self.assertEqual(run.batch_sizes, [2, 1, 2, 1])
        self.assertEqual(run.timed, order[2:])
        # And behind a recovery whose untuned config was attempted and did
        # not run: the time budget ends the seeds by the seeds' attempts.
        run, best = searched(
            seed_trials=2,
            filtered=lambda values: values in [*order[:2], *draws],
            perf_of=lambda values: math.inf if values == flat() else bowl(values),
        )
        self.assertEqual(best, order[2])
        self.assertEqual(run.batches, [*RECOVERY_BEGUN, "Seeds"])
        self.assertEqual(run.timed, [flat(), order[2]])
        # Not behind one whose untuned config ran: the search has a
        # reading, and the provider would attempt no further seed.
        run, best = searched(seed_trials=2, filtered=lambda values: values in order[:2])
        self.assertEqual(best, flat())
        self.assertEqual(run.batches, ["Initial population", "Untuned config"])
        self.assertEqual(run.timed, [flat()])
        # The seeds that wait take what the allowance has left, as in a
        # search with time: a recovery whose trials used it up leaves them
        # none.
        run, best = searched(
            seed_trials=2,
            filtered=lambda values: values in order[:2],
            perf_of=lambda values: bowl(values) if values == order[2] else math.inf,
        )
        self.assertIs(best, ScriptedCompileError)
        self.assertEqual(run.batches, RECOVERY_BEGUN)
        self.assertEqual(run.timed, [flat(), *draws])
        # No seed of the batch runs: the recovery, which draws one batch
        # past the time budget, and its untuned config where that runs.
        run, best = searched(
            perf_of=lambda values: math.inf if values in compiler else bowl(values)
        )
        self.assertEqual(best, flat())
        self.assertEqual(run.batches, ["Initial population", "Untuned config"])
        self.assertEqual(run.timed, [*order, flat()])
        run, best = searched(perf_of=lambda values: math.inf)
        self.assertIs(best, ScriptedCompileError)
        self.assertEqual(run.batches, RECOVERY_BEGUN)
        self.assertEqual(run.timed, [*order, flat(), *draws])
        # And where the filter drops every config, no config.
        run, best = searched(filtered=lambda values: True)
        self.assertIs(best, NoConfigFound)
        self.assertEqual(run.batches, RECOVERY_BEGUN)
        self.assertEqual(run.timed, [])

    def test_the_search_of_a_followed_kernel_ends_in_the_confirmation_too(self):
        """This search, named for a kernel that another kernel of its
        sequence runs right behind (``followed_in_sequence``, helion.inductor's
        mark), searches it as any other. The mark is read by the final
        verification of the searches that end in it
        (``final_rebenchmark_best``: the releasing twin of the fastest
        finalist, and the band in which the backend's preference decides).
        This search holds the mark and runs none of that step: it times the
        same configs in the same batches, reads the same ones again and
        returns the same one. (Which is why CuTe's default at quick effort
        leaves such a kernel to LFBOTreeSearch: test_default_autotuner.py.)"""
        verification = (
            "_finalize",
            "final_rebenchmark_best",
            "_releasing_twins",
            "_select_finalist",
            "_prefer_backend_preference_within_tolerance",
        )

        def searched(followed: bool) -> tuple[Run, list[object]]:
            with (
                followed_in_sequence(followed),
                scripted(bowl, seeds=[flat(), flat(b0=16)], max_trials=20) as (
                    search,
                    run,
                ),
                contextlib.ExitStack() as stack,
            ):
                steps = [
                    stack.enter_context(
                        patch.object(HeuristicSearch, name, autospec=True)
                    )
                    for name in verification
                ]
                best = search.autotune()
                self.assertIs(search._followed_in_sequence, followed)
                for step in steps:
                    step.assert_not_called()
            return run, ScriptedGeneration(()).flatten(best)

        (marked, kept), (plain, expected) = searched(True), searched(False)
        self.assertEqual(kept, expected)
        self.assertEqual(marked.timed, plain.timed)
        self.assertEqual(marked.stages, plain.stages)
        self.assertEqual(marked.batches, plain.batches)
        self.assertEqual(marked.batch_sizes, plain.batch_sizes)
        self.assertEqual(marked.rereads, plain.rereads)
        # (a search that did something: its confirmation among the re-timings)
        self.assertEqual(len(plain.timed), 20)
        self.assertEqual(len(plain.rereads[-1]), 3)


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


def layout_fields(
    *loops: tuple[int, int, int],
) -> list[tuple[str, int | None, ConfigSpecFragment]]:
    """The flat coordinates of a scripted kernel with one loop per (untuned
    size, largest size, most threads): the sizes, then the thread counts,
    then the widths of the lane loops (1 to 16), and a knob that is none of
    an axis's."""
    return [
        *(
            ("block_sizes", loop, PowerOfTwoFragment(1, largest, untuned))
            for loop, (untuned, largest, _) in enumerate(loops)
        ),
        *(
            ("num_threads", loop, NumThreadsFragment(most))
            for loop, (_, _, most) in enumerate(loops)
        ),
        *(
            ("lane_widths", loop, EnumFragment((1, 2, 4, 8, 16)))
            for loop in range(len(loops))
        ),
        ("pid_type", None, EnumFragment(("flat", "xyz"))),
    ]


def layout_axes(count: int, extent: int = 0) -> tuple[LoopAxis, ...]:
    """The axes of the loops of ``layout_fields``, outermost first, each
    with ``extent``."""
    return tuple(
        LoopAxis(
            threads=("num_threads", loop),
            size=("block_sizes", loop),
            width=("lane_widths", loop),
            extent=extent,
        )
        for loop in range(count)
    )


def laid(
    sizes: Sequence[int],
    threads: Sequence[int] | None = None,
    widths: Sequence[int] | None = None,
    pid: str = "flat",
) -> list[object]:
    """A flat config over ``layout_fields``: the loops' sizes, their thread
    counts (automatic without them) and their widths (1 without them)."""
    return [
        *sizes,
        *(threads or [0] * len(sizes)),
        *(widths or [1] * len(sizes)),
        pid,
    ]


class TestLayouts(unittest.TestCase):
    """A search that starts from no seed: which searches do, and the loop
    layouts such a search times ahead of its geometry walk."""

    # Three nested loops, as the kernel the layouts were measured on has
    # them: 8 x 64 x 4096 elements, untuned in tiles of 2 x 16 x 16.
    NESTED = ((2, 8, 8), (16, 64, 64), (16, 4096, 1024))

    def layouts(
        self,
        nest: Sequence[tuple[int, int, int]],
        policy: HeuristicPolicy | None = None,
        perf: Callable[[list[object]], float] = lambda values: 1.0,
        pinned: Sequence[int] = (),
        start: list[object] | None = None,
        **kwargs: Any,
    ) -> Run:
        """What a search that starts from no seed times over
        ``layout_fields(*nest)`` (or ``fields``), with the coordinates
        ``pinned``: the search of a kernel without seeds or, with
        ``start``, of one that runs with that config untuned and whose one
        compiler seed the backend declines, at no cost. (A seed that ran
        would have chosen the geometry: no layout.)"""
        kwargs.setdefault("max_trials", 60)
        kwargs.setdefault("fields", layout_fields(*nest))
        if start is not None:
            seed = [*start[:-1], "xyz"]
            kwargs.update(
                seeds=[seed], declined=lambda values: values == seed, default=start
            )
        with scripted(
            perf,
            policy=policy or HeuristicPolicy(axes=layout_axes(len(nest))),
            restart_batch=0,
            **kwargs,
        ) as (search, run):
            search.config_gen.overridden_flat_indices.update(pinned)
            search.autotune()
        if start is not None:
            self.assertEqual(run.timed[0], start)
        return run

    def test_a_search_whose_seeds_all_fail_starts_from_no_seed(self):
        """A kernel with seeds of which none compiles and runs (the backend
        declines them, at no cost, or they fail) starts from the config it
        runs with untuned, whose geometry nothing chose. Its search is the
        one of a kernel without seeds: the lead moves, the loop layouts and
        the geometry walk, in that order, and geometry steps that replace
        automatic threads, which is how it reaches the fastest config
        here."""
        start = ScriptedGeneration((), fields=LOOP_FIELDS).default_flat()
        self.assertEqual(start, loops(t0=0, w0=1, s1=16))
        target = loops(t0=8, w0=2, s1=16)
        bad = [loops(s0=4, t0=4), loops(s0=2, t0=2)]
        policy = HeuristicPolicy(
            axes=LOOP_AXES, lead_moves=(HeuristicMove("pid_type", to="xyz"),)
        )

        def cost(values: list[object]) -> float:
            if values in bad:
                return math.inf
            return 0.9 if values == target else 1.0

        def search(**kwargs: Any) -> tuple[HeuristicSearch, Run, list[object]]:
            with scripted(
                cost,
                fields=LOOP_FIELDS,
                policy=policy,
                max_trials=60,
                restart_batch=0,
                **kwargs,
            ) as (search, run):
                best = search.autotune()
            return search, run, ScriptedGeneration((), fields=LOOP_FIELDS).flatten(best)

        first_round = [
            # the lead move
            loops(t0=0, w0=1, s1=16, pid="xyz"),
            # each loop whole, in lanes of 8 on 32 threads, the other at one
            # element
            loops(s0=256, t0=32, w0=8, s1=1),
            loops(s0=1, t0=0, w0=1, s1=256, t1=32, w1=8),
            # the walk's first step
            loops(s0=32, t0=0, w0=1, s1=16),
        ]
        for seeds, kwargs in {
            "declined": {"seeds": bad, "declined": lambda values: values in bad},
            "failed": {"seeds": bad},
            "the user's, failed": {"user_seeds": bad},
            # as a kernel without any seed does
            "no seeds": {},
        }.items():
            with self.subTest(seeds=seeds):
                searched, run, best = search(**kwargs)
                self.assertFalse(searched._seed_ran)
                begun = run.timed.index(start)
                self.assertEqual(run.timed[begun + 1 : begun + 5], first_round)
                self.assertEqual(
                    run.stages[begun + 1 : begun + 5],
                    ["Moves", "Layouts", "Layouts", "Walk"],
                )
                # the stage's steps from automatic threads to a count
                self.assertEqual(
                    geometry_steps(run)[:3],
                    [
                        loops(s0=32, t0=16, w0=2, s1=16),
                        loops(t0=0, w0=1, s1=32, t1=16, w1=2),
                        target,
                    ],
                )
                self.assertEqual(best, target)
                self.assertEqual(run.declined, bad if seeds == "declined" else [])

        # One seed that runs chose the geometry, the compiler's or the
        # user's: the usual stages, from that seed, without a layout, and
        # its automatic threads stay.
        for whose, kwargs in {
            "the compiler's": {"seeds": [*bad, start]},
            "the user's": {"seeds": bad, "user_seeds": [start]},
        }.items():
            with self.subTest(ran=whose):
                searched, run, best = search(
                    declined=lambda values: values in bad, **kwargs
                )
                self.assertTrue(searched._seed_ran)
                self.assertEqual(
                    run.timed[:2], [start, loops(t0=0, w0=1, s1=16, pid="xyz")]
                )
                self.assertNotIn("Layouts", run.batches)
                self.assertEqual(geometry_steps(run), [])
                self.assertEqual(best, start)

    def test_an_earlier_winner_chose_no_geometry(self):
        """A search whose own seeds do not run, or that has none, starts from the
        default config or from the one that the kernel runs with untuned, and lays the
        loops out, also where the winner of an earlier search runs.  That search may
        have ended after a few configs."""
        winner = loops(s0=1, t0=1, w0=1, s1=2)
        start = loops(t0=0, w0=1, s1=16)
        bad = [loops(s0=4, t0=4), loops(s0=2, t0=2)]
        waiting = loops(s0=64, t0=0, w0=1, s1=16)

        def cost(values: list[object]) -> float:
            return math.inf if values in bad else 2.0 if values == winner else 1.0

        for case, users, first, kwargs in (
            ("no seeds", [], [start], {}),
            ("seeds that fail", [], bad, {"seeds": bad}),
            (
                "seeds that the backend declines",
                [],
                bad,
                {"seeds": bad, "declined": lambda values: values in bad},
            ),
            (
                "the user's seeds, that fail, and a seed that waits",
                bad,
                bad,
                {"seeds": [waiting], "seed_trials": 2},
            ),
        ):
            timed = []
            for winners in ([], [winner]):
                with scripted(
                    cost,
                    fields=LOOP_FIELDS,
                    policy=LOOP_POLICY,
                    max_trials=12,
                    restart_batch=0,
                    **kwargs,
                ) as (search, run):
                    start_from(search, users, winners)
                    search.autotune()
                timed.append(run.timed)
                with self.subTest(case=case, winners=winners):
                    self.assertFalse(search._seed_ran)
                    self.assertEqual(run.batch_sizes[0], len(first))
                    self.assertIn("Layouts", run.batches)
            alone, beside = timed
            with self.subTest(case=case):
                self.assertIn(start, alone)
                self.assertEqual([v for v in beside if v != winner], alone)
                self.assertEqual(beside.count(winner), 1)

    def test_a_seed_of_the_users_that_ran_chose_the_geometry_too(self):
        """A seed that ran chose the geometry the search starts from, the
        user's as much as the compiler's: the search goes through the usual
        stages from it, without a layout. That holds for a kernel whose
        only seeds are the user's, for one whose compiler seeds failed
        beside it and for one whose compiler seeds wait behind the user's,
        which take the seeds' allowance. Where the user's seeds all fail,
        and no compiler seed ran, the search starts from no seed."""
        start = loops(t0=0, w0=1, s1=16)
        bad = [loops(s0=4, t0=4), loops(s0=2, t0=2)]
        waiting = loops(s0=64, t0=0, w0=1, s1=16)

        def searched(**kwargs: Any) -> tuple[bool, Run]:
            with scripted(
                lambda values: math.inf if values in bad else 1.0,
                fields=LOOP_FIELDS,
                policy=LOOP_POLICY,
                max_trials=12,
                restart_batch=0,
                **kwargs,
            ) as (search, run):
                search.autotune()
            return search._seed_ran, run

        for case, (kwargs, ran) in {
            "the user's seed alone, which runs": ({"user_seeds": [start]}, True),
            # (the recovery's untuned config, which runs, is no seed)
            "the user's seed alone, which fails": ({"user_seeds": bad[:1]}, False),
            "it runs beside a compiler seed that fails": (
                {"user_seeds": [start], "seeds": bad[:1]},
                True,
            ),
            "the user's two run, and the compiler's seed waits behind them": (
                {
                    "user_seeds": [start, loops(s0=32, t0=0, w0=1, s1=16)],
                    "seeds": [waiting],
                    "seed_trials": 2,
                },
                True,
            ),
            "the user's two fail, and the compiler's seed waits behind them": (
                {"user_seeds": bad, "seeds": [waiting], "seed_trials": 2},
                False,
            ),
            "it fails beside a compiler seed that runs": (
                {"user_seeds": bad[:1], "seeds": [start]},
                True,
            ),
        }.items():
            with self.subTest(case=case):
                seed_ran, run = searched(**kwargs)
                self.assertEqual(seed_ran, ran)
                self.assertEqual("Layouts" in run.batches, not ran)
                if not ran:
                    layouts = run.stages.index("Layouts")
                    self.assertLess(layouts, run.stages.index("Walk"))
                    # (a seed that waits is timed with what the stages
                    # leave of the budget, if at all)
                    self.assertNotIn(waiting, run.timed[:layouts])

    def test_a_seed_of_a_later_window_chose_the_geometry(self):
        """A search that runs until it converges takes its seeds a window at
        a time. A seed that runs in the second window, after a first one of
        seeds that failed and the recovery's untuned config, is a seed that
        ran."""
        start = loops(t0=0, w0=1, s1=16)
        # (the seeds are taken most different first: the one that runs is
        # the nearest to the first)
        bad = [loops(s0=4, t0=4), loops(s0=2, t0=2, w0=1, s1=2, pid="xyz")]
        good = loops(s0=4, t0=4, w0=1)
        with scripted(
            lambda values: math.inf if values in bad else 1.0,
            seeds=[*bad, good],
            fields=LOOP_FIELDS,
            policy=LOOP_POLICY,
            max_generations=6,
            convergence_window=2,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[:4], [*bad, start, good])
        self.assertEqual(
            run.batches[:3], ["Initial population", "Untuned config", "Seeds"]
        )
        self.assertTrue(search._seed_ran)
        self.assertNotIn("Layouts", run.batches)
        # without that seed, the same search lays the loops out
        with scripted(
            lambda values: math.inf if values in bad else 1.0,
            seeds=bad,
            fields=LOOP_FIELDS,
            policy=LOOP_POLICY,
            max_generations=6,
            convergence_window=2,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertFalse(search._seed_ran)
        self.assertEqual(run.stages[3], "Layouts")

    def test_one_layout_per_sized_loop_and_one_inside_the_outermost(self):
        """Each loop that a config sizes in turn whole in a block, in lanes
        of the widest width on the threads that leave each thread that many
        elements, with the other loops at one element on automatic threads;
        and, with three loops, the two inside the outermost whole. They are
        timed in one batch, ahead of the walk."""
        run = self.layouts(self.NESTED)
        self.assertEqual(
            timed_in(run, "Layouts"),
            [
                # 8 elements are one thread's, at once
                laid([8, 1, 1], [1, 0, 0], [8, 1, 1]),
                laid([1, 64, 1], [0, 4, 0], [1, 16, 1]),
                laid([1, 1, 4096], [0, 0, 256], [1, 1, 16]),
                # the middle loop whole on automatic threads, the innermost
                # in lanes
                laid([1, 64, 4096], [0, 0, 256], [1, 1, 16]),
            ],
        )
        self.assertEqual(run.timed[0], laid([2, 16, 16]))
        self.assertEqual(run.stages[1:6], [*["Layouts"] * 4, "Walk"])
        self.assertEqual(run.batches.count("Layouts"), 1)
        self.assertEqual(run.batch_sizes[run.batches.index("Layouts")], 4)

        # Two loops: the layout inside the outermost is the second loop's
        # own. Its 4096 elements are more than 64 threads read at once: on
        # all of them, each reading its 64 elements 16 at a time.
        run = self.layouts(((16, 64, 64), (16, 4096, 64)))
        self.assertEqual(
            timed_in(run, "Layouts"),
            [
                laid([64, 1], [4, 0], [16, 1]),
                laid([1, 4096], [0, 64], [1, 16]),
            ],
        )

        # From a config with thread counts and widths of its own: every
        # sized loop goes to automatic threads but the one in lanes, and a
        # loop of one element keeps its width, which nothing reads.
        run = self.layouts(
            ((16, 64, 64), (16, 4096, 64)), start=laid([16, 16], [8, 4], [2, 4])
        )
        self.assertEqual(
            timed_in(run, "Layouts"),
            [
                laid([64, 1], [4, 0], [16, 4]),
                laid([1, 4096], [0, 64], [2, 16]),
            ],
        )

        # Four loops: the fifth layout holds every loop but the first
        # whole, the ones before the last on automatic threads.
        run = self.layouts(((2, 8, 8), (4, 16, 16), (16, 64, 64), (16, 4096, 1024)))
        layouts = timed_in(run, "Layouts")
        self.assertEqual(len(layouts), 5)
        self.assertEqual(
            layouts[3:],
            [
                laid([1, 1, 1, 4096], [0, 0, 0, 256], [1, 1, 1, 16]),
                laid([1, 16, 64, 4096], [0, 0, 0, 256], [1, 1, 1, 16]),
            ],
        )

    def test_a_layout_keeps_a_width_that_divides_its_lane_loop(self):
        """A layout is fitted as every step is. The one inside the
        outermost holds the middle loop whole on automatic threads: 256
        elements on its knob's 64 threads leave each thread 4, and the
        config the search starts from reads that loop 8 wide, which the
        backend would ignore. The layout takes the widest width that
        divides instead. The same width is left alone where the loop has
        one element per thread."""
        run = self.layouts(
            ((2, 8, 8), (16, 256, 64), (16, 4096, 1024)),
            start=laid([2, 16, 16], widths=[1, 8, 1]),
        )
        self.assertEqual(
            timed_in(run, "Layouts"),
            [
                laid([8, 1, 1], [1, 0, 0], [8, 8, 1]),
                laid([1, 256, 1], [0, 16, 0], [1, 16, 1]),
                laid([1, 1, 4096], [0, 0, 256], [1, 8, 16]),
                laid([1, 256, 4096], [0, 0, 256], [1, 4, 16]),
            ],
        )

    def test_a_layout_holds_a_loop_whole_within_its_extent(self):
        """Whole is the largest size the knob searches within the loop's
        extent, and without an extent the largest size it searches. One
        sized loop has one layout; a loop that no config sizes is left as
        it is, and a kernel without a sized loop has no layout."""
        loop = ((16, 256, 64),)
        for extent, layout in {
            0: laid([256], [16], [16]),
            # 64 is the largest of the knob's sizes within 96 elements
            96: laid([64], [4], [16]),
            2: laid([2], [1], [2]),
        }.items():
            with self.subTest(extent=extent):
                run = self.layouts(
                    loop, HeuristicPolicy(axes=layout_axes(1, extent=extent))
                )
                self.assertEqual(timed_in(run, "Layouts"), [layout])
        # A knob without a size that small: its smallest size holds the
        # whole loop, whose 32 elements two threads read at once.
        fields = layout_fields((64, 256, 64))
        fields[0] = ("block_sizes", 0, PowerOfTwoFragment(64, 256, 128))
        with scripted(
            lambda values: 1.0,
            fields=fields,
            policy=HeuristicPolicy(axes=layout_axes(1, extent=32)),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(timed_in(run, "Layouts"), [laid([64], [2], [16])])

        # beside a row that no config sizes: the row keeps its threads
        row = LoopAxis(threads=("num_threads", 1), width=("lane_widths", 1), extent=64)
        fields = layout_fields(*loop, (16, 256, 64))
        with scripted(
            lambda values: 1.0,
            fields=fields,
            policy=HeuristicPolicy(axes=(*layout_axes(1), row)),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(timed_in(run, "Layouts"), [laid([256, 16], [16, 0], [16, 1])])
        with scripted(
            lambda values: 1.0,
            fields=fields,
            policy=HeuristicPolicy(axes=(row,)),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertNotIn("Layouts", run.batches)
        self.assertIn("Walk", run.batches)

    def test_a_layout_that_does_not_run_is_asked_for_again_plain(self):
        """A layout that the backend declines (at no cost), that fails or
        that gives a wrong result is asked for again in its plain form: the
        loop it reads in lanes holds as many elements as its knob has
        threads for instead, on automatic threads, with the widths as they
        were. A layout that ran is not asked for again. Both batches
        contest the incumbent together."""
        nest = ((2, 8, 8), (16, 64, 16), (16, 4096, 1024))
        outer = laid([8, 1, 1], [1, 0, 0], [8, 1, 1])
        middle = laid([1, 64, 1], [0, 4, 0], [1, 16, 1])
        inner = laid([1, 1, 4096], [0, 0, 256], [1, 1, 16])
        inside = laid([1, 64, 4096], [0, 0, 256], [1, 1, 16])
        # 8, 16 and 1024 threads at most
        plain_outer = laid([8, 1, 1])
        plain_middle = laid([1, 16, 1])
        plain_inner = laid([1, 1, 1024])
        plain_inside = laid([1, 64, 1024])

        def perf(values: list[object]) -> float:
            if values == middle:
                return math.inf
            return {repr(inner): 0.8, repr(plain_outer): 0.5}.get(repr(values), 1.0)

        run = self.layouts(
            nest,
            perf=perf,
            declined=lambda values: values == outer,
            wrong=lambda values: values == inside,
        )
        self.assertEqual(run.declined, [outer])
        self.assertEqual(
            timed_in(run, "Layouts"),
            [middle, inner, inside, plain_outer, plain_middle, plain_inside],
        )
        sizes = [
            size
            for size, batch in zip(run.batch_sizes, run.batches, strict=True)
            if batch == "Layouts"
        ]
        self.assertEqual(sizes, [4, 3])
        # one reading of the fastest three, from both batches, beside the
        # incumbent, and the walk goes on from the one that won
        self.assertEqual(
            run.rereads[0], [laid([2, 16, 16]), plain_outer, inner, plain_middle]
        )
        self.assertEqual(timed_in(run, "Walk")[0], laid([4, 1, 1]))
        self.assertNotIn(plain_inner, run.timed)

        # a layout that is no valid config did not run either
        run = self.layouts(nest, invalid=lambda values: values == inner)
        self.assertEqual(timed_in(run, "Layouts"), [outer, middle, inside, plain_inner])

    def test_layouts_the_budget_leaves_out_are_asked_for_in_no_form(self):
        """No more layouts are asked for at a time than the budget has room
        for. One that waits is no layout that did not run: it is asked for
        with its lanes once a config the backend declined at no cost has
        left it a trial, ahead of that config's plain form, and in no form
        where the budget ends first."""
        nest = ((2, 8, 8), (16, 64, 16), (16, 4096, 1024))
        outer = laid([8, 1, 1], [1, 0, 0], [8, 1, 1])
        middle = laid([1, 64, 1], [0, 4, 0], [1, 16, 1])
        inner = laid([1, 1, 4096], [0, 0, 256], [1, 1, 16])
        # the untuned config and room for two layouts
        run = self.layouts(nest, max_trials=3)
        self.assertEqual(run.timed, [laid([2, 16, 16]), outer, middle])
        # the first one is declined: the third takes its trial
        run = self.layouts(nest, max_trials=3, declined=lambda values: values == outer)
        self.assertEqual(run.declined, [outer])
        self.assertEqual(run.timed, [laid([2, 16, 16]), middle, inner])
        self.assertEqual(run.stages[1:], ["Layouts", "Layouts"])
        self.assertEqual(run.batch_sizes[1:], [2, 1])

        # Past ``autotune_budget_seconds`` a batch leaves configs out: such
        # a layout was not attempted, and gets no plain form either.
        with (
            scripted(
                lambda values: 1.0,
                fields=layout_fields(*nest),
                policy=HeuristicPolicy(axes=layout_axes(3)),
                skipped=lambda values: values in (middle, inner),
                max_trials=60,
                restart_batch=0,
            ) as (search, run),
            patch.object(
                HeuristicSearch,
                "_autotune_budget_exceeded_across_ranks",
                autospec=True,
                side_effect=lambda self: "Layouts" in run.batches,
            ),
        ):
            search.autotune()
        self.assertEqual(run.batches, ["Initial population", "Layouts"])
        self.assertEqual(
            run.timed,
            [laid([2, 16, 16]), outer, laid([1, 64, 4096], [0, 0, 256], [1, 1, 16])],
        )

    def test_a_layout_changes_no_knob_the_user_pinned(self):
        """A thread count or a width that the user pinned stays, and the
        layout is made around it: the loop is read in lanes on the pinned
        count (an automatic one as the count it stands for) or at the
        pinned width, and another loop's pinned count is left as it is. A
        layout that would change a pinned size is not asked for; its plain
        form is, where that changes none."""
        nest = ((1, 64, 64), (32, 256, 16))
        untuned = laid([1, 32])
        first = laid([64, 1], [4, 0], [16, 1])
        second = laid([1, 256], [0, 16], [1, 16])
        size0, size1, threads0, threads1, _width0, width1, _pid = range(7)
        for start, pinned, layouts in (
            (untuned, (), [first, second]),
            # the first loop stays at one element: the second loop's layout
            (untuned, (size0,), [second]),
            (untuned, (size1,), []),
            # the plain form holds the 16 elements the size is pinned at
            (laid([4, 16]), (size1,), [laid([1, 16])]),
            # automatic threads stay: 64 threads have an element each, and
            # 16 threads have 16, read at once
            (untuned, (threads0,), [laid([64, 1]), second]),
            (untuned, (threads1,), [first, laid([1, 256], widths=[1, 16])]),
            # 8 threads stay: they read their 8 elements at once, and are
            # left to the first loop where the second is laid out
            (
                laid([1, 32], [8, 0]),
                (threads0,),
                [laid([64, 1], [8, 0], [8, 1]), laid([1, 256], [8, 16], [1, 16])],
            ),
            # a width of 1 stays: whole on automatic threads, with nothing
            # to read in lanes
            (untuned, (width1,), [first, laid([1, 256])]),
            # a width of 4 stays: on the most threads, read 4 at a time
            (
                laid([1, 32], widths=[1, 4]),
                (width1,),
                [laid([64, 1], [4, 0], [16, 4]), laid([1, 256], [0, 16], [1, 4])],
            ),
        ):
            with self.subTest(start=start, pinned=pinned):
                run = self.layouts(nest, pinned=pinned, start=start)
                self.assertEqual(timed_in(run, "Layouts"), layouts)
                for index in pinned:
                    self.assertEqual(
                        {repr(values[index]) for values in run.timed},
                        {repr(start[index])},
                    )

        # The plain form of a loop on a pinned count holds an element for
        # each of those threads, not for each the knob has.
        lanes = laid([64, 1], [8, 0], [8, 1])
        run = self.layouts(
            nest,
            perf=lambda values: math.inf if values == lanes else 1.0,
            pinned=(threads0,),
            start=laid([1, 32], [8, 0]),
        )
        self.assertEqual(
            timed_in(run, "Layouts"),
            [lanes, laid([1, 256], [8, 16], [1, 16]), laid([8, 1], [8, 0])],
        )

    def test_a_layout_sets_no_knob_to_a_value_it_does_not_search(self):
        """A thread count without an automatic value is set to none: the
        loop's own layout in lanes keeps a count the knob searches, and no
        other layout is asked for. A loop whose knob searches no width
        above one is whole on automatic threads, and plain where that does
        not run."""
        fields = layout_fields((16, 64, 64), (16, 256, 16))
        fields[2] = ("num_threads", 0, PowerOfTwoFragment(1, 64, 4))
        with scripted(
            lambda values: 1.0,
            fields=fields,
            policy=HeuristicPolicy(axes=layout_axes(2)),
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(run.timed[0], laid([16, 16], [4, 0]))
        self.assertEqual(timed_in(run, "Layouts"), [laid([64, 1], [4, 0], [16, 1])])

        # A size knob whose values the search does not list is no loop to
        # lay out: it keeps its size and its threads in the other's layout.
        nest = ((16, 64, 64), (16, 256, 16))
        fields = layout_fields(*nest)
        fields[0] = ("block_sizes", 0, IntegerFragment(1, 100000, 16))
        run = self.layouts(nest, fields=fields, start=laid([16, 16], [8, 0]))
        self.assertEqual(timed_in(run, "Layouts"), [laid([16, 256], [8, 16], [1, 16])])

        fields = layout_fields((16, 256, 64))
        fields[2] = ("lane_widths", 0, EnumFragment((1,)))
        whole = laid([256])
        for failed, layouts in ((False, [whole]), (True, [whole, laid([64])])):
            with (
                self.subTest(failed=failed),
                scripted(
                    lambda values, failed=failed: (
                        math.inf if failed and values == whole else 1.0
                    ),
                    fields=fields,
                    policy=HeuristicPolicy(axes=layout_axes(1)),
                    max_trials=60,
                    restart_batch=0,
                ) as (search, run),
            ):
                search.autotune()
                self.assertEqual(timed_in(run, "Layouts"), layouts)

    def test_a_loop_without_a_width_knob_is_whole_on_automatic_threads(self):
        """A sized loop whose axis names no width has no lanes to read: its
        layout is the loop whole on automatic threads, and plain where that
        does not run. A layout that is the config the search starts from is
        the incumbent: it costs nothing, and neither it nor its plain form
        is timed."""
        bare = HeuristicPolicy(
            axes=(LoopAxis(threads=("num_threads", 0), size=("block_sizes", 0)),)
        )
        whole = laid([256])
        for failed, layouts in ((False, [whole]), (True, [whole, laid([64])])):
            with self.subTest(failed=failed):
                run = self.layouts(
                    ((16, 256, 64),),
                    bare,
                    perf=lambda values, failed=failed: (
                        math.inf if failed and values == whole else 1.0
                    ),
                )
                self.assertEqual(timed_in(run, "Layouts"), layouts)
        # untuned at its largest size, which is its layout
        run = self.layouts(((256, 256, 64),), bare)
        self.assertEqual(run.timed[0], whole)
        self.assertNotIn("Layouts", run.batches)
        self.assertIn("Walk", run.batches)

    def test_a_layout_reads_a_merged_loop_in_lanes_at_its_width(self):
        """Loops that a config merges are one loop, read at the width the
        policy names for it (``LoopAxis.merged``). A layout of such a config
        reads that loop in lanes: the width it sets is the merged loop's,
        and a thread's elements are its share of every loop merged. Where
        no knob has the merged loop's width, the loop is whole on automatic
        threads."""
        start = loops(t0=0, w0=1, s1=16, merge=True)
        run = self.layouts((), LOOP_POLICY, fields=LOOP_FIELDS, start=start)
        layouts = timed_in(run, "Layouts")
        self.assertEqual(
            layouts,
            [
                # the first loop whole: read at the second loop's width
                loops(s0=256, t0=32, w0=1, s1=1, w1=8, merge=True),
                loops(s0=1, t0=0, w0=1, s1=256, t1=32, w1=8, merge=True),
            ],
        )
        self.assertEqual([lane_loops(values) for values in layouts], [[(32, 8, 8)]] * 2)

        # A row that no config sizes, merged with the first loop: its 64
        # elements on 16 threads are 4 for each element of a thread's share
        # of that loop. No thread count leaves a thread as many as a width
        # reads at once: on the most threads, whose 16 are read 8 at a time
        # (the loop's own share would be read at once on 32 threads).
        row = LoopAxis(
            threads=("num_threads", 1),
            width=("lane_widths", 1),
            extent=64,
            merged=("flatten_loops", 0),
            merged_width=("lane_widths", 1),
        )
        run = self.layouts(
            (),
            HeuristicPolicy(axes=(LOOP_AXES[0], row)),
            fields=LOOP_FIELDS,
            start=loops(t0=0, w0=1, s1=16, t1=16, merge=True),
        )
        self.assertEqual(
            timed_in(run, "Layouts"),
            [loops(s0=256, t0=64, w0=1, s1=16, t1=16, w1=8, merge=True)],
        )
        # a row whose threads do not divide it: the config does not say
        # what a thread walks, and the loop stays on automatic threads
        run = self.layouts(
            (),
            HeuristicPolicy(axes=(LOOP_AXES[0], dataclasses.replace(row, extent=48))),
            fields=LOOP_FIELDS,
            start=loops(t0=0, w0=1, s1=16, t1=32, merge=True),
        )
        self.assertEqual(
            timed_in(run, "Layouts"),
            [loops(s0=256, t0=0, w0=1, s1=16, t1=32, merge=True)],
        )

        # no width of the merged loop: nothing to read in lanes
        axes = tuple(dataclasses.replace(axis, merged_width=None) for axis in LOOP_AXES)
        run = self.layouts(
            (), HeuristicPolicy(axes=axes), fields=LOOP_FIELDS, start=start
        )
        self.assertEqual(
            timed_in(run, "Layouts"),
            [
                loops(s0=256, t0=0, w0=1, s1=1, merge=True),
                loops(s0=1, t0=0, w0=1, s1=256, merge=True),
            ],
        )

    def test_the_fastest_layout_is_the_incumbent_the_walk_goes_on_from(self):
        """The layouts are made from the incumbent the lead moves left.
        They are read again beside it together, the fastest takes its
        place, and the geometry walk starts from it."""
        moved = laid([16, 16], pid="xyz")
        first = laid([64, 1], [4, 0], [16, 1], pid="xyz")
        second = laid([1, 4096], [0, 256], [1, 16], pid="xyz")

        def perf(values: list[object]) -> float:
            *geometry, pid = values
            reading = {repr(first[:-1]): 0.8, repr(second[:-1]): 0.5}.get(
                repr(geometry), 1.0
            )
            return reading * (0.9 if pid == "xyz" else 1.0)

        with (
            scripted(
                perf,
                fields=layout_fields((16, 64, 64), (16, 4096, 1024)),
                policy=HeuristicPolicy(
                    axes=layout_axes(2),
                    lead_moves=(HeuristicMove("pid_type", to="xyz"),),
                ),
                max_trials=60,
                restart_batch=0,
            ) as (search, run),
            patch.object(AutotuningLogger, "__call__", autospec=True) as log,
        ):
            best = search.autotune()
        self.assertEqual(run.timed[:4], [laid([16, 16]), moved, first, second])
        self.assertEqual(
            run.stages[:4], ["Initial population", "Moves", *["Layouts"] * 2]
        )
        self.assertEqual(
            run.rereads[:2], [[laid([16, 16]), moved], [moved, second, first]]
        )
        # the walk's first step: the next size of the first loop
        self.assertEqual(run.stages[4], "Walk")
        self.assertEqual(run.timed[4], laid([2, 4096], [0, 256], [1, 16], pid="xyz"))
        self.assertEqual(search.config_gen.flatten(best), second)
        # the search says how many of its configs were layouts
        (stops,) = (
            call.args[1]
            for call in log.call_args_list
            if str(call.args[1]).startswith("HeuristicSearch stops")
        )
        self.assertIn("in 1 round(s), 2 of them loop layouts, ", stops)

    def test_the_layouts_are_made_from_the_config_a_kept_move_left(self):
        """A kept lead move whose config is the incumbent's own code stays
        without a reading, and the steps after it start from its config
        (``HeuristicMove.keep``): the layouts as well. The first one is the
        first config timed with the switch, which changes the code on the
        larger tiles only."""

        def code(values: list[object]) -> object:
            return repr(values[:LOOP_PID] if values[S0] <= 16 else values)

        with scripted(
            lambda values: 1.0,
            fields=LOOP_FIELDS,
            policy=HeuristicPolicy(
                lead_moves=(HeuristicMove("pid_type", to="xyz", keep=True),),
                axes=LOOP_AXES,
            ),
            same_code=code,
            collapse=True,
            max_trials=60,
            restart_batch=0,
        ) as (search, run):
            search.autotune()
        self.assertEqual(
            run.timed[:3],
            [
                loops(t0=0, w0=1, s1=16),
                loops(s0=256, t0=32, w0=8, s1=1, pid="xyz"),
                loops(s0=1, t0=0, w0=1, s1=256, t1=32, w1=8, pid="xyz"),
            ],
        )
        self.assertEqual(run.stages[1:3], ["Layouts", "Layouts"])

    def test_the_layouts_are_timed_in_the_first_window_alone(self):
        """A search that runs until it converges starts its stages over in
        every window of timed configs, from an incumbent that changed. The
        layouts are the start of the search, not a stage: from the new
        incumbent they would be other configs (a loop of one element keeps
        the incumbent's width), and are not timed again."""
        first = laid([64, 1], [4, 0], [16, 1])
        second = laid([1, 4096], [0, 256], [1, 16])
        with scripted(
            # the larger the first loop, the faster
            lambda values: 2.0 - 0.1 * math.log2(cast("int", values[0])),
            fields=layout_fields((16, 64, 64), (16, 4096, 1024)),
            policy=HeuristicPolicy(axes=layout_axes(2)),
            max_generations=6,
            convergence_window=4,
            restart_batch=0,
        ) as (search, run):
            best = search.autotune()
        # the first window: the layouts and two steps of the walk
        self.assertEqual(
            run.stages[:5], ["Initial population", *["Layouts"] * 2, *["Walk"] * 2]
        )
        self.assertEqual(search.config_gen.flatten(best), first)
        # the stages went on in a second window, from the first layout
        self.assertGreater(len(run.timed), 5)
        self.assertEqual(search.stopped_because, "converged")
        self.assertEqual(timed_in(run, "Layouts"), [first, second])
        self.assertNotIn(laid([1, 4096], [0, 256], [16, 16]), run.timed)


if __name__ == "__main__":
    unittest.main()
