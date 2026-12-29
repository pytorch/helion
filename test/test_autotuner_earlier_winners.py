"""A search of a kernel that was tuned before, under a cache key that is no hit any
more, starts from what those searches returned.

The kernel is ``B`` in ``A; B``: the key of its search names ``A``."""

from __future__ import annotations

import copy
import json
import math
import os
import random
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_prelude import timed_behind
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import ConfigSpecFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.finite_search import CachedFiniteSearch
from helion.autotuner.llm_search import LLMGuidedSearch
from helion.autotuner.local_cache import _within_limits
from helion.autotuner.metrics import AutotuneMetrics
import helion.language as hl
from helion.runtime.config_cache import ConfigSet
from helion.runtime.settings import default_autotuner_fn

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from helion.autotuner.local_cache import LocalAutotuneCache

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("ref mode compiles no search space"),
]


def _scaled(x: torch.Tensor, factor: int) -> torch.Tensor:
    """The kernel ahead: each factor stands for another one."""
    return x * factor


@helion.kernel(autotune_effort="none", static_shapes=True)
def _doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] * 2
    return out


# Limits that a kernel's source names and does not hold.
_CHUNK: ConfigSpecFragment = IntegerFragment(0, 3, 1)
_LARGEST = 512


@helion.kernel(autotune_effort="none", static_shapes=True)
def _by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    chunk = hl.register_tunable("chunk", _CHUNK)
    size = hl.register_block_size(1, _LARGEST)
    for tile in hl.tile(x.size(0), block_size=size):
        out[tile] = x[tile] * chunk
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def _matmul_of_few_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=x.dtype, device=x.device)
    rows = hl.register_block_size(1, 8)
    for tile_m, tile_n in hl.tile(out.size(), block_size=[rows, 64]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1), block_size=64):
            acc = acc + x[tile_m, tile_k] @ y[tile_k, tile_n]
        out[tile_m, tile_n] = acc
    return out


class _Unlisted(ConfigSpecFragment):
    """A tunable of the user's own that does not list its values."""

    def default(self) -> int:
        return 1

    def random(self) -> int:
        return 1


def _cache_around_a_search(bound: object, args: tuple[object, ...]) -> object:
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.version.cuda", "13"),
    ):
        return default_autotuner_fn(bound, args)


def _cache_of_a_tunable(**settings: object) -> LocalAutotuneCache:
    """The cache around a search of ``_by_a_tunable``."""
    x = torch.empty(512)
    kernel = helion.kernel(
        _by_a_tunable.fn, static_shapes=True, autotune_effort="full", **settings
    )
    return _cache_around_a_search(cpu_bind(kernel, (x,)), (x,))


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The directory of the cache, for searches on a device that is not there."""
    monkeypatch.setenv("HELION_CACHE_DIR", str(tmp_path))
    for name in ("HELION_SKIP_CACHE", "HELION_ASSERT_CACHE_HIT"):
        monkeypatch.delenv(name, raising=False)
    state = random.getstate()
    for module in ("local_cache", "base_search"):
        for name, answer in (
            ("extract_device", torch.device("cuda:0")),
            ("get_device_name", "a GPU"),
        ):
            monkeypatch.setattr(
                f"helion.autotuner.{module}.{name}", Mock(return_value=answer)
            )
    with cpu_target():
        yield tmp_path
    random.setstate(state)


@pytest.fixture
def behind(cache_dir: Path) -> Iterator[Callable[..., LocalAutotuneCache]]:
    """The cache around a search of ``_doubled`` behind ``_scaled`` by a factor."""
    x = torch.empty(512, 512)

    def cache(
        factor: int, search: str = "LFBOTreeSearch", strategy: str = "from_random"
    ) -> LocalAutotuneCache:
        step = PreludeStep(_scaled, (x, factor))
        names = {
            "HELION_AUTOTUNER": search,
            "HELION_AUTOTUNER_INITIAL_POPULATION": strategy,
        }
        with (
            patch.dict(os.environ, names),
            timed_behind(BenchmarkPrelude((step,), (x,))),
        ):
            return _cache_around_a_search(bound, (x,))

    kernel = helion.kernel(
        _doubled.fn,
        static_shapes=True,
        autotune_effort="full",
        autotune_seed_configs=helion.Config(block_sizes=[[8, 4]]),
    )
    bound = cpu_bind(kernel, (x,))
    with bound.env:
        yield cache


def _first_batches(
    cache: LocalAutotuneCache,
    *,
    fails: Callable[[helion.Config], bool] = lambda config: False,
    spent: bool = False,
    settles: bool = False,
    rewritten: tuple[helion.Config, helion.Config] | None = None,
    chosen_behind: list[int] | None = None,
    **kwargs: object,
) -> list[list[helion.Config]]:
    """The batches that the search of ``cache`` times until all that earlier searches
    returned is timed, or until a caller stops it (``settles``).  Where its time is
    ``spent``, a batch whose budget hook says so is left out behind the first.  The
    user's filter makes the second of ``rewritten`` of the first, in place.
    ``chosen_behind`` takes the number of batches behind which the search chooses the
    timer of its candidates."""
    search, batches = cache.autotuner, []
    choices: list[int] = []
    hook = Mock(return_value=spent)
    provider = search.benchmark_provider = Mock(
        batch_declined_configs=(),
        batch_first_compile_error=None,
        budget_exceeded_fn=hook,
        renders_one_in_worker=False,
    )
    provider.set_budget_exceeded_fn = lambda fn: setattr(
        provider, "budget_exceeded_fn", fn
    )
    provider.take_effective_source_repairs.return_value = {}
    provider.take_no_viable_config_error.return_value = None
    provider.prelude_failure_cascade.return_value = None

    def time(configs: list[helion.Config], **_kwargs: object) -> list[BenchmarkResult]:
        if not batches or not provider.budget_exceeded_fn():
            batches.append(copy.deepcopy(configs))
        # A pin takes time for the final selection, and a render in this process can
        # change the code of the configs that were timed.
        late = [w for w in search._earlier_winners if w not in configs]
        if not provider.renders_one_in_worker:
            assert not any(w in search._pinned_finalist_configs for w in late)
        assert provider.renders_one_in_worker == (
            configs[0] in search._earlier_winners and len(batches) > 1
        )
        # (the hook is lifted for the newest winner alone)
        lifted = provider.budget_exceeded_fn is not hook
        assert not lifted or configs == list(search._earlier_winners[:1])
        for config in configs:
            if rewritten is not None and config == rewritten[0]:
                config.config = copy.deepcopy(rewritten[1].config)
        return [
            BenchmarkResult(config, Mock(), math.inf, "error", None)
            if fails(config)
            else BenchmarkResult(config, Mock(), 1.0, "ok", None)
            for config in configs
        ]

    def choose_timer(*_args: object) -> None:
        choices.append(len(batches))
        # (behind the winners the search asks again, for one in which only they run)
        if not settles and len(choices) > bool(search._earlier_winners):
            raise InterruptedError

    search._autotune_metrics = AutotuneMetrics()
    random.seed(1)
    with (
        patch.object(search, "autotune", lambda skip_cache: search._autotune()),
        patch.object(search, "_autotune_budget_exceeded", return_value=spent),
        patch.object(search, "benchmark_batch", side_effect=time),
        patch.object(search, "_settle_candidate_timer", choose_timer),
        pytest.raises(InterruptedError),
    ):
        cache.autotune(**kwargs)
    if chosen_behind is not None:
        chosen_behind.append(choices[0])
    assert provider.budget_exceeded_fn is hook
    assert provider.renders_one_in_worker is False
    return batches


_SEARCHES = [
    "HeuristicSearch",
    "PatternSearch",
    "LFBOPatternSearch",
    "LFBOTreeSearch",
    "DifferentialEvolutionSearch",
    "DESurrogateHybrid",
]


@pytest.mark.parametrize("search", _SEARCHES)
def test_a_search_starts_from_the_winners_of_its_kernel(behind, search: str) -> None:
    # ``A; B``, and then ``A'; B``: B is searched again, and times what its
    # searches behind other kernels returned.
    (cold,) = _first_batches(behind(0, search))
    generation = behind(0).autotuner.config_gen
    random.seed(2)
    winners = [generation.random_config() for _ in range(3)]
    assert not any(winner in cold for winner in winners)
    for factor, winner in enumerate(winners, start=1):
        earlier = behind(factor, search)
        earlier.put(winner)
        os.utime(earlier._get_local_cache_path(), (factor, factor))
    # The search's own first configs stay as they are, and stand ahead.  The newest
    # winner has a batch of its own, which is timed also when the time is spent.
    older, old, newest = winners
    assert _first_batches(behind(4, search), spent=True) == [cold, [newest]]
    cache, chosen_behind = behind(4, search), []
    batches = _first_batches(cache, chosen_behind=chosen_behind)
    assert batches == [cold, [newest], [old, older]]
    # The choice of the timer reads the first configs again.  With the others ahead of
    # it, a budget of 20 seconds ended there, and a new benchmark worker had to start.
    assert chosen_behind == [2]
    # The user's filter makes the second one of the newest.
    batches = _first_batches(behind(4, search), rewritten=(newest, old))
    assert batches == [cold, [newest], [older]]
    # The pattern searches hold them on the shortlist of the final selection.
    pins = cache.autotuner._pinned_finalist_configs
    pinned = "Pattern" in search or "Tree" in search
    assert [winner in pins for winner in winners] == [pinned] * 3


@pytest.mark.parametrize("search", _SEARCHES)
def test_an_earlier_winner_among_the_first_configs_is_timed_once(
    behind, search: str
) -> None:
    cache = behind(0, search)
    (cold,) = _first_batches(cache)
    # (one that the search does not pin by itself, where it pins any)
    pins = cache.autotuner._pinned_finalist_configs
    drawn = next(config for config in reversed(cold) if config not in pins)
    random.seed(2)
    made, older = [behind(0).autotuner.config_gen.random_config() for _ in range(2)]
    # (the last one is what the user's filter makes of the first)
    for factor, winner in enumerate((older, made, drawn, cold[0]), start=1):
        cache = behind(factor, search)
        cache.put(winner)
        os.utime(cache._get_local_cache_path(), (factor, factor))
    rewritten = cold[0], made
    cache = behind(5, search)
    assert _first_batches(cache, rewritten=rewritten) == [cold, [older]]
    # The pattern searches keep it for the final selection.
    held = cache.autotuner._pinned_finalist_members
    assert (drawn in held) == ("Pattern" in search or "Tree" in search)
    # The newest was timed already.  No other gets its attempt past the time budget.
    batches = _first_batches(behind(5, search), rewritten=rewritten, spent=True)
    assert batches == [cold]


@pytest.mark.parametrize("search", _SEARCHES)
def test_an_earlier_winner_runs_where_nothing_else_does(behind, search: str) -> None:
    random.seed(2)
    winner = behind(0).autotuner.config_gen.random_config()
    behind(1).put(winner)
    batches = _first_batches(behind(2, search), fails=lambda config: config != winner)
    assert batches[-1] == [winner]


def test_the_flash_qualification_knows_the_earlier_winners(behind) -> None:
    """It takes a config that was timed and is not in its population for one that is
    left to time, and proposes no config twice."""
    random.seed(2)
    winner = behind(0).autotuner.config_gen.random_config()
    behind(1).put(winner)
    cache, given = behind(2), []

    def qualify(visited: ConfigSet, *, initial_population: list[PopulationMember]):
        given.append({member.config for member in initial_population} == set(visited))
        given.append(initial_population[-1].config == winner)
        raise InterruptedError

    with (
        patch.object(cache.autotuner, "_run_flash_structural_qualification", qualify),
        patch.object(cache.autotuner, "rebenchmark_population"),
    ):
        _first_batches(cache, settles=True)
    assert given == [True, True]


def test_a_search_can_go_without_the_earlier_winners(behind, monkeypatch) -> None:
    cold = _first_batches(behind(0))
    random.seed(2)
    winner = behind(0).autotuner.config_gen.random_config()
    behind(1).put(winner)
    assert _first_batches(behind(2), skip_cache=True) == cold
    # A limit of 0 or less keeps every search from the cache.
    named = [helion.Config(block_sizes=[size, size]) for size in (4, 8)]
    for limit, reads in ((20, True), (0, False), (-1, False)):
        cache = behind(2)
        monkeypatch.setattr(
            cache.autotuner.settings, "autotune_best_available_max_configs", limit
        )
        assert _first_batches(cache) == [*cold, *([[winner]] if reads else [])]
        search = behind(2, strategy="from_best_available").autotuner
        rows = search._generate_best_available_population_flat()
        assert (winner in map(search.config_gen.unflatten, rows)) is reads
        finite = CachedFiniteSearch(search.kernel, search.args, configs=named)
        assert (winner in finite.configs) is reads
    # A search that would not time them does not read the cache for them, nor does one
    # whose population looks for cached configs by itself.
    assert LLMGuidedSearch.starts_from_earlier_winners is False
    others = [Mock(spec=LLMGuidedSearch, starts_from_earlier_winners=False)]
    for name in ("LFBOTreeSearch", "DifferentialEvolutionSearch"):
        search = behind(2, name, "from_best_available").autotuner
        assert search.starts_from_earlier_winners is False
        others.append(search)
    for search in others:
        cache.autotuner = search
        with (
            patch.object(cache, "_find_earlier_winners") as find,
            patch.object(search, "autotune"),
        ):
            cache._run_search(skip_cache=False)
        find.assert_not_called()


@pytest.mark.parametrize("name", ["PatternSearch", "LFBOTreeSearch"])
def test_an_earlier_winner_starts_a_path_of_its_own(behind, name: str) -> None:
    search = behind(0, name).autotuner
    copies = search.copies
    random.seed(2)
    drawn = ConfigSet()
    while len(drawn) < copies + 4:
        drawn.add(search.config_gen.random_config())
    configs = list(drawn)
    search.population = [
        PopulationMember(Mock(), [perf], search.config_gen.flatten(config), config)
        for perf, config in enumerate(configs[:-1], start=1)
    ]
    search.population.append(PopulationMember(Mock(), [math.inf], [], configs[-1]))
    members = [*search.population]

    def starts() -> list[helion.Config]:
        if name == "PatternSearch":
            return [member.config for member in search._starting_members()]
        return [member.config for member, _ in search._select_starting_paths()]

    assert starts() == configs[:copies]
    # The faster of two winners starts one path more, and the slower one none.
    search._given_by_earlier_searches = members[1::-1]
    assert starts() == [*configs[2 : copies + 2], configs[0]]
    # One that is slower here than the others starts it as well, but not one that
    # does not run any more.
    search._given_by_earlier_searches = [members[-1], members[-2]]
    assert starts() == [*configs[:copies], configs[-2]]
    search._given_by_earlier_searches = members[-1:]
    assert starts() == configs[:copies]
    # A config with the same code as a winner keeps its place.
    search._given_by_earlier_searches = members[:1]
    search.population[1].fn = search.population[0].fn
    with patch.object(
        search, "_is_source_alias", lambda member: member is search.population[1]
    ):
        assert starts() == configs[1 : copies + 1]
    # Without aliases, as over several shapes, where a config names the function of
    # the first shape alone, the two are kernels of their own, also where one fails.
    assert starts() == [*configs[1 : copies + 1], configs[0]]
    search.population[1].perfs[:] = [math.inf]
    search.population.append(search.population.pop(1))
    assert starts() == [*configs[2 : copies + 2], configs[0]]


def test_which_cache_entries_are_earlier_winners(behind, tmp_path, monkeypatch) -> None:
    cache, before = behind(0), behind(1)
    search = cache.autotuner
    random.seed(2)
    winner, newer = (search.config_gen.random_config() for _ in range(2))
    before.put(winner)
    path = before._get_local_cache_path()
    raw = path.read_text()

    def found(text: str) -> list[helion.Config]:
        path.write_text(text)
        return cache._find_earlier_winners(search)

    def changed(name: str) -> str:
        data = json.loads(raw)
        assert name in data["key"]["fields"]
        data["key"]["fields"][name] = "another"
        return json.dumps(data)

    # The same kernel, however it was searched: by another compiler, whose
    # seeds or options differ, say.
    for name in ("config_spec_hash", "runtime_name", "best_of_k", "search_policy_hash"):
        assert found(changed(name)) == [winner], name
    for name in (
        "kernel_source_hash",
        "specialization_key",
        "extra_results",
        "extra_cache_key",
        "backend",
        "hardware",
    ):
        assert found(changed(name)) == [], name
    # A config that this search would not time as it is.
    data = json.loads(raw)
    data["config"] = helion.Config(**winner.config, a_retired_option=1).to_json()
    assert found(json.dumps(data)) == []
    with patch.object(search.config_gen, "transfer_seed", return_value=([], newer)):
        assert found(raw) == []
    for name, answer in (("_can_reuse", False), ("_refused", True)):
        with patch.object(cache, name, return_value=answer):
            assert found(raw) == [], name
    with patch(
        "helion.autotuner.local_cache.bound_structural_policy", return_value="another"
    ):
        assert found(raw) == []
    # Files that a crash or a cleanup leaves, or another program.
    data = json.loads(raw)
    data["key"]["fields"] = [cache.key.kernel_source_hash]
    for text in ("", raw[:-9], raw.replace("{", "[", 1), json.dumps(data)):
        assert found(text) == []
    (tmp_path / "gone.best_config").symlink_to(tmp_path / "no file")
    # However many other kernels were tuned since.
    monkeypatch.setattr(search.settings, "autotune_best_available_max_cache_scan", 1)
    for i in range(3):
        (tmp_path / f"{i}.best_config").write_text(changed("kernel_source_hash"))
    path.write_text(raw)
    os.utime(path, (1, 1))
    assert cache._find_earlier_winners(search) == [winner]
    behind(2).put(newer)
    assert cache._find_earlier_winners(search) == [newer, winner]
    monkeypatch.setattr(search.settings, "autotune_best_available_max_configs", 1)
    assert cache._find_earlier_winners(search) == [newer]
    with patch.object(cache.kernel.env, "process_group_name", "ranks"):
        assert cache._find_earlier_winners(search) == []
    monkeypatch.setattr(search.settings, "autotune_best_available_max_configs", 0)
    assert cache._find_earlier_winners(search) == []


def test_an_earlier_winner_keeps_to_the_limits_of_the_search(
    cache_dir, monkeypatch
) -> None:
    """The source of the kernel, and so its hash, stays the same when ``_CHUNK`` or
    ``_LARGEST`` changes.  A winner with ``chunk=0`` would win again where the user has
    ruled 0 out."""
    files = [str(cache_dir / name) for name in ("a.acf", "b.acf")]
    for file in files:
        (cache_dir / file).write_bytes(b"controls")

    def found(option: str, **settings: object) -> list[object]:
        cache = _cache_of_a_tunable(**settings)
        with cache.kernel.env:
            # (a config of the CuTe backend does not name the ``pid_type`` ``flat``)
            return sorted(
                {"pid_type": "flat", **winner.config}[option]
                for winner in cache._find_earlier_winners(cache.autotuner)
            )

    def save(name: str, values: list[object], **settings: object) -> None:
        for file in cache_dir.glob("*.best_config"):
            file.unlink()
        cache = _cache_of_a_tunable(**settings)
        with cache.kernel.env:
            random.seed(1)
            generation = cache.autotuner.config_gen
            draw = {**generation.random_config().config, "chunk": 2}
            for i, value in enumerate(values):
                # (as a search returns it: threads that fit the block, say)
                _row, won = generation.transfer_seed(
                    helion.Config(**{**draw, name: value})
                )
                cache.put(won)
                cache._get_local_cache_path().rename(cache_dir / f"{i}.best_config")

    save("chunk", [0, 1, 2, 3])
    assert found("chunk") == [0, 1, 2, 3]
    for domain, left in (
        (IntegerFragment(1, 10**6), [1, 2, 3]),
        (PowerOfTwoFragment(1, 2), [1, 2]),
        (EnumFragment((0, 3)), [0, 3]),
        (EnumFragment(tuple(range(2, 300))), [2, 3]),
        (BooleanFragment(), []),
        (_Unlisted(), []),
    ):
        monkeypatch.setitem(globals(), "_CHUNK", domain)
        assert found("chunk") == left, domain
    monkeypatch.setitem(globals(), "_CHUNK", IntegerFragment(0, 3, 1))

    save("block_sizes", [[128], [32]])
    assert found("block_sizes") == [[32], [128]]
    monkeypatch.setitem(globals(), "_LARGEST", 64)
    assert found("block_sizes") == [[32]]
    monkeypatch.setitem(globals(), "_LARGEST", 512)
    # (what a damaged entry says need not compare with a limit)
    file = cache_dir / "0.best_config"
    data = json.loads(file.read_text())
    config = {**json.loads(data["config"]), "block_sizes": [[128]]}
    file.write_text(json.dumps({**data, "config": json.dumps(config)}))
    assert found("block_sizes") == [[32]]

    # (the CuTe search of this kernel has no other ``pid_type`` than ``flat``)
    save("pid_type", ["flat", "persistent_blocked"])
    pids = found("pid_type")
    assert "flat" in pids
    assert found("pid_type", autotune_force_persistent=True) == pids[1:]

    acf = "advanced_controls_file"
    save(acf, files, autotune_search_acf=files)
    assert found(acf, autotune_search_acf=files) == files
    assert found(acf, autotune_search_acf=files[:1]) == files[:1]
    assert found(acf) == []
    # A winner without a file is timed without one, however it was saved.
    for settings in ({}, {"autotune_search_acf": files}):
        save(acf, [""], **settings)
        assert found(acf, autotune_search_acf=files) == [""]
        assert found("chunk") == [2]


def test_a_search_holds_the_earlier_winners_while_it_runs(behind) -> None:
    random.seed(2)
    winner = behind(0).autotuner.config_gen.random_config()
    behind(1).put(winner)
    cache = behind(2)
    search, seen = cache.autotuner, []
    with patch.object(
        search,
        "autotune",
        side_effect=lambda **_: seen.append([*search._earlier_winners]),
    ):
        cache._run_search(skip_cache=False)
        cache._run_search(skip_cache=True)
    assert seen == [[winner], []]
    assert search._earlier_winners == ()


def test_a_block_that_the_compiler_raised_keeps_to_the_bounds() -> None:
    """Triton gives a matmul 16 rows or more, also where the kernel asks for 8 at
    most.  By the 8 no earlier winner of such a kernel would ever be used."""
    x, y = torch.empty(8, 256), torch.empty(256, 256)
    with cpu_target():
        bound = cpu_bind(_matmul_of_few_rows, (x, y))
        with bound.env:
            spec = bound.config_spec
            search = Mock(config_spec=spec, settings=bound.settings)
            random.seed(0)
            draw = spec.create_config_generation().random_config
            configs = [spec.default_config(), *(draw() for _ in range(20))]
            larger = helion.Config(**{**configs[0].config, "block_sizes": [1 << 14]})
            assert all(_within_limits(config, search) for config in configs)
            assert not _within_limits(larger, search)
    assert any(block.registered_bounds == (1, 8) for block in spec.block_sizes)
