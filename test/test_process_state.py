"""Searches of several threads at once, and what they change outside of themselves."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import functools
import importlib
import itertools
import logging
import os
import pickle
import pkgutil
import random
import sys
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import TypeVar
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _dist_utils
from helion import _process_state
from helion._compiler.backend_registry import get_backend_class
from helion._dist_utils import SeedEnsemble
from helion._dist_utils import sync_seed
from helion._process_state import changed_variable
from helion._process_state import outside_of_searches
from helion._process_state import own_settings
from helion._process_state import random_here
from helion._process_state import seeded_random
from helion._process_state import settings_here
from helion._process_state import temporary_cache_directory
from helion._process_state import variable_here
from helion._process_state import with_own_settings
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.search_harness import mock_kernel
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner import RandomSearch
from helion.autotuner import benchmark_worker
from helion.autotuner import precompile_future
from helion.autotuner import process_utils
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_worker import BenchmarkWorker
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.precompile_future import PrecompileFuture
import helion.language as hl
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_NAME = "HELION_A_TEST_OF_SEARCHES_AT_ONCE"
_T = TypeVar("_T")


@pytest.fixture(autouse=True)
def _callers_random_state() -> Iterator[None]:
    state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        yield
    random.setstate(state)


class _Search:
    """A block that a thread of its own enters at ``start`` and leaves at ``end``."""

    def __init__(
        self, block: Callable[[], contextlib.AbstractContextManager[object]]
    ) -> None:
        self._thread, self._block = ThreadPoolExecutor(1), block
        self._entered: contextlib.AbstractContextManager[object] | None = None

    def start(self) -> None:
        def enter() -> None:
            self._entered = self._block()
            self._entered.__enter__()

        self._thread.submit(enter).result()

    def run(self, function: Callable[[], _T]) -> _T:
        return self._thread.submit(function).result()

    def end(self) -> None:
        assert self._entered is not None
        self.run(functools.partial(self._entered.__exit__, None, None, None))


def test_a_value_is_that_of_the_last_search_that_runs() -> None:
    """Three searches in three threads, in each order in which they can start and end: the
    values are what the last one that started, and still runs, has set.  Behind all of
    them they are the caller's."""

    def value() -> object:
        return random.getstate(), os.environ.get(_NAME)

    ended = []

    @contextlib.contextmanager
    def search(number: int) -> Iterator[None]:
        saved = [seeded_random(number), changed_variable(_NAME, str(number))]
        with saved[0], saved[1]:
            yield
        ended.extend(saved)

    random.seed(60)
    callers = value()
    values = {}
    for number in range(3):
        with search(number):
            values[number] = value()
    assert value() == callers
    for order in set(itertools.permutations([0, 0, 1, 1, 2, 2])):
        searches = [_Search(functools.partial(search, number)) for number in range(3)]
        running: list[int] = []
        for number in order:
            if number in running:
                running.remove(number)
                searches[number].end()
            else:
                running.append(number)
                searches[number].start()
            assert value() == (values[running[-1]] if running else callers), order


def test_each_search_draws_from_its_seed() -> None:
    """The numbers of one seed do not depend on a search in another thread.  Python's
    ``random`` has them as well, for what the application draws."""
    # (Pallas has one config only for 64 elements.)
    bound = cpu_bind(_double, (torch.ones(4096),))
    configs = bound.config_spec.create_config_generation()

    def draw(generator: random.Random = random_here) -> list[object]:
        return [
            generator.random(),
            generator.choice(range(1000)),
            generator.sample(range(1000), 3),
            generator.getrandbits(70),
            generator.getstate(),
        ]

    def of_seed(seed: int, count: int) -> list[list[object]]:
        generator = random.Random(seed)
        return [draw(generator) for _ in range(count)]

    def configs_of_seed(seed: int) -> list[object]:
        # (Outside of a search, ``random_here`` is Python's ``random``.)
        random.seed(seed)
        return [configs.random_flat() for _ in range(3)]

    expected = {seed: of_seed(seed, 2) for seed in (7, 8)}
    expected_configs = {seed: configs_of_seed(seed) for seed in (7, 8)}
    assert expected_configs[7] != expected_configs[8]
    random.seed(60)
    callers = random.getstate()
    settings = Settings()

    @contextlib.contextmanager
    def search(seed: int) -> Iterator[None]:
        with own_settings(settings), seeded_random(seed):
            yield

    searches = {seed: _Search(functools.partial(search, seed)) for seed in (7, 8)}
    for searching in searches.values():
        searching.start()
    drawn = {seed: [] for seed in searches}
    for _ in range(2):
        for seed, searching in searches.items():
            drawn[seed].append(searching.run(draw))
    assert drawn == expected
    sampled = {seed: [] for seed in searches}
    for seed, searching in searches.items():
        searching.run(functools.partial(random_here.seed, seed))
    for _ in range(3):
        for seed, searching in searches.items():
            sampled[seed].append(searching.run(configs.random_flat))
    assert sampled == expected_configs
    for searching in searches.values():
        searching.end()
    assert random.getstate() == random_here.getstate() == callers
    with search(7):
        assert random.getstate() == random_here.getstate()
        with seeded_random(8):
            assert draw() == expected[8][0]
        assert draw() == expected[7][0]
        # Ranks of a process group draw alike, and differently behind it.
        SeedEnsemble.set_seeds(SeedEnsemble(torch_seed=3, py_random_seed=8))
        assert draw() == expected[8][0]
        random_here.setstate(callers)
        assert random_here.getstate() == callers != random.getstate()
    assert random_here.getstate() == callers
    with own_settings(settings):
        with seeded_random(7):
            pass
        assert random_here.getstate() == callers


def test_the_ranks_of_a_search_go_on_from_its_own_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next seed that they agree on is one more than the last.  That was PyTorch's,
    which a search in another thread has set since."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    monkeypatch.setattr(_dist_utils, "sync_object", lambda seeds, **_: seeds)
    settings = Settings()

    @contextlib.contextmanager
    def search() -> Iterator[None]:
        with own_settings(settings), seeded_random(7):
            yield

    def draw() -> tuple[float, float]:
        with sync_seed(process_group_name="a group"):
            drawn = random_here.random()
        return drawn, random_here.random()

    def of_seeds(*seeds: int) -> tuple[float, ...]:
        return tuple(random.Random(seed).random() for seed in seeds)

    torch.manual_seed(10)
    first, second = _Search(search), _Search(search)
    first.start()
    second.start()
    # Each goes on from PyTorch's seed at its start, whichever of them draws first.
    assert second.run(draw) == of_seeds(11, 14)
    assert first.run(draw) == of_seeds(11, 14)
    assert first.run(draw) == of_seeds(15, 18)
    assert second.run(draw) == of_seeds(15, 18)
    # Here the second search sets one while the ranks of the first draw alike.
    agreed = sync_seed(process_group_name="a group")
    first.run(agreed.__enter__)
    assert second.run(draw) == of_seeds(19, 22)
    first.run(functools.partial(agreed.__exit__, None, None, None))
    assert (first.run(random_here.random),) == of_seeds(22)
    first.end()
    second.end()
    # The trials of best-of-K are one search.
    torch.manual_seed(10)
    with own_settings(settings):
        for seeds in ((11, 14), (15, 18)):
            with seeded_random(7):
                assert draw() == of_seeds(*seeds)
            torch.manual_seed(50)  # by another search
    # A search inside of another one is not: of another kernel, and of the same one.
    torch.manual_seed(10)
    with own_settings(settings), seeded_random(7):
        for seeds in ((11, 14), (15, 18)):
            with own_settings(Settings()), seeded_random(7):
                assert draw() == of_seeds(*seeds)
        for seeds in ((19, 22), (23, 26)):
            with (
                temporary_cache_directory(
                    "THE_CACHE_DIR_OF_A_BACKEND", "helion_a_test_"
                ),
                own_settings(settings_here(settings)),
                seeded_random(7),
            ):
                assert draw() == of_seeds(*seeds)
        assert draw() == of_seeds(11, 14)
    torch.manual_seed(30)
    assert draw() == of_seeds(31, 34)
    assert draw() == of_seeds(35, 38)
    # No seed of PyTorch is larger than this one.
    torch.manual_seed(2**64 - 1)
    assert draw() == of_seeds(0, 3)
    torch.manual_seed(2**64 - 2)
    assert draw() == of_seeds(2**64 - 1, 2)


def _of_python(function: object) -> bool:
    return isinstance(getattr(function, "__self__", None), random.Random)


def test_the_autotuner_draws_from_the_generator_of_its_search() -> None:
    """(``accuracy`` makes a generator of its own.)"""
    draws = [v for v in vars(random).values() if _of_python(v)]
    assert random.choice in draws
    for module in pkgutil.iter_modules(helion.autotuner.__path__):
        names = vars(importlib.import_module(f"helion.autotuner.{module.name}"))
        assert names.get("random") is not random or module.name == "accuracy"
        assert not any(value is draw for value in names.values() for draw in draws)


def test_a_search_that_was_dropped_takes_over_nothing() -> None:
    random.seed(60)
    callers = random.getstate()
    with seeded_random(1):
        seeded_random(2)
    assert random.getstate() == random_here.getstate() == callers
    # One that was prepared, and not run, leaves no generator to its thread.
    seeded_random(3)
    random.setstate(callers)
    assert random_here.getstate() == callers


def test_a_random_search_draws_its_configs_from_its_seed() -> None:
    """It does so when it is made, before it runs."""
    drawn = []

    def random_population(count: int, user_seed_configs: object) -> list[helion.Config]:
        random.random()  # (of another thread)
        drawn.append(random_here.random())
        return [helion.Config(block_sizes=[2**i]) for i in range(count)]

    kernel = mock_kernel(
        Settings(autotune_log_level=logging.CRITICAL, autotune_random_seed=7)
    )
    kernel.config_spec.create_config_generation = lambda **_: SimpleNamespace(
        invalid_config_count=0, random_population=random_population
    )
    RandomSearch(kernel, (), count=2)  # pyrefly: ignore[bad-argument-type]
    assert drawn == [random.Random(7).random()]


def test_a_value_is_saved_and_changed_in_one_step() -> None:
    """Where two threads saved first, and then both changed it, the one that ended first
    put back the caller's value under the other one."""
    held = []

    def step(*_: object) -> None:
        held.append(_process_state._lock.locked())

    with _process_state.Saved("a test", step, step, step):
        assert held == [True, True]
    assert held == [True] * 3


class _Binding(SimpleNamespace):
    """A binding of a kernel that has the settings ``shared``."""

    kernel = SimpleNamespace(_selects_given_config=lambda force: False)

    @property
    def settings(self) -> Settings:
        return settings_here(self.shared)

    def _fixed_config(self, **_: object) -> None:
        pass

    def _unsearched_config(self, config: object, **_: object) -> object:
        return config


# Each of these has an ``autotune`` of its own, and ``cute`` and ``metal`` set a budget.
@pytest.mark.parametrize("backend", ["triton", "cute", "metal"])
def test_searches_at_once_have_settings_of_their_own(backend: str) -> None:
    """Two threads search one kernel at two bindings, which share its settings.  A timeout
    that one search had narrowed held for the other one, which cut off more compiles.  The
    first one that ended put the caller's values back while the other one still ran, and
    the other one left what the first had set for good."""

    def state(settings: Settings) -> tuple[int, int | None, int]:
        return (
            settings.autotune_compile_timeout,
            settings.autotune_budget_seconds,
            settings.autotune_random_seed,
        )

    def autotuner_fn(bound: _Binding, args: object, **_: object) -> SimpleNamespace:
        return SimpleNamespace(autotune=lambda skip_cache: bound.search(bound))

    compiler = get_backend_class(backend)()
    shared = Settings(
        autotune_budget_seconds=None,
        autotune_compile_timeout=60,
        autotune_effort="quick",
        autotune_log_level=logging.CRITICAL,
        autotune_random_seed=7,
        autotuner_fn=autotuner_fn,  # pyrefly: ignore[bad-argument-type]
    )

    def autotune(search: Callable[[_Binding], None]) -> None:
        env = SimpleNamespace(backend_state=compiler.new_env_state())
        bound = _Binding(env=env, shared=shared, search=search)
        compiler.autotune(bound, ())  # pyrefly: ignore[bad-argument-type]

    callers = copy.copy(shared)
    budget = None if backend == "triton" else 600 if backend == "cute" else 300
    at_once = threading.Barrier(2, timeout=60)

    def search(number: int, bound: _Binding) -> None:
        settings = bound.settings
        assert state(settings) == (60, budget, 7)
        at_once.wait()
        settings.autotune_compile_timeout = 30 + number
        settings.autotune_random_seed = number
        at_once.wait()
        # An autotuner that hands another binding of the kernel to the backend shares them.
        seen = []
        autotune(lambda inner: seen.append(inner.settings))
        assert seen[0] is settings
        assert bound.settings is settings
        assert state(settings) == (30 + number, budget, number)
        assert shared == callers

    with ThreadPoolExecutor(2) as pool:
        for each in [
            pool.submit(autotune, functools.partial(search, number))
            for number in range(2)
        ]:
            each.result()
    assert shared == callers
    assert settings_here(shared) is shared


@helion.kernel(autotune_effort="none")
def _double(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2
    return out


@pytest.mark.parametrize("trials", [1, 2])
def test_searches_that_the_application_builds_have_settings_of_their_own(
    trials: int,
) -> None:
    """As with ``RandomSearch(bound, args).autotune()``.  For best-of-K, an autotune cache
    sets those of each trial."""
    shared = Settings(
        autotune_best_of_k=trials,
        autotune_compile_timeout=60,
        autotune_log_level=logging.CRITICAL,
        autotune_random_seed=7,
    )
    callers = copy.copy(shared)
    at_once = threading.Barrier(2, timeout=60)

    class Search(BaseSearch):
        seeds: list[int]

        def _autotune(self) -> helion.Config:
            at_once.wait()
            settings = self.settings
            assert settings is self.benchmark_provider.settings is not shared
            assert settings is settings_here(shared)
            assert settings.autotune_compile_timeout == 60
            self.seeds.append(settings.autotune_random_seed)
            settings.autotune_compile_timeout = 30
            at_once.wait()
            assert shared == callers
            return self.config_spec.default_config()

    def search(seeds: list[int]) -> Search:
        kernel = mock_kernel(shared, get_cached_path=lambda config: None)
        made = Search(kernel, ())  # pyrefly: ignore[bad-argument-type]
        made.seeds = seeds
        return made

    def tune() -> list[int]:
        seeds: list[int] = []
        tuned = search(seeds)
        if trials == 1:
            # A second run of the same search has settings of its own, too.
            tuned.autotune()
            tuned.autotune()
        else:
            cache = object.__new__(LocalAutotuneCache)
            cache.autotuner, cache.args = tuned, ()
            cache._autotuner_factory = functools.partial(search, seeds)
            cache._release_trial_state = lambda: None  # pyrefly: ignore[bad-assignment]
            cache._rebench_trial_configs = lambda configs: [1.0] * len(configs)  # pyrefly: ignore[bad-assignment]
            cache._run_autotune_trials(skip_cache=True)
        return seeds

    with skip_accuracy_baseline(), ThreadPoolExecutor(2) as pool:
        for each in [pool.submit(tune) for _ in range(2)]:
            assert each.result() == ([7, 7] if trials == 1 else [7, 8])
    assert shared == callers


def test_the_settings_of_a_search_hold_in_its_thread() -> None:
    """``asyncio.to_thread`` hands the context of the caller to another thread.  A kernel
    with equal settings has nothing to do with it."""
    shared = _double.settings
    other = copy.copy(shared)
    assert shared == other

    @with_own_settings
    def autotune(_: object, bound: BoundKernel[object]) -> None:
        assert bound.settings is not shared
        assert settings_here(other) is other
        with (
            temporary_cache_directory(_NAME, "helion_a_test_") as directory,
            own_settings(other),
        ):
            assert settings_here(other) is not other
            assert bound.settings is not shared
            assert variable_here(_NAME) == directory
        with outside_of_searches():
            assert bound.settings is shared
        assert bound.settings is not shared
        # A search that an autotuner runs shares the copy of ``Backend.autotune``.
        with own_settings(bound.settings):
            assert settings_here(bound.settings) is bound.settings
        elsewhere = asyncio.run(asyncio.to_thread(settings_here, shared))
        assert elsewhere is shared

    bound = cpu_bind(_double, (torch.ones(64),))
    autotune(None, bound)
    assert bound.settings is shared
    assert not _process_state._here.values


def test_an_ahead_of_time_measurement_has_settings_of_its_own() -> None:
    shared = Settings(autotune_precompile="spawn")

    def measure() -> list[object]:
        settings_here(shared).autotune_precompile = None
        assert shared.autotune_precompile == "spawn"
        return []

    autotuner = SimpleNamespace(
        settings=shared, _restore_caller_random_state=lambda: None
    )
    cache = SimpleNamespace(autotuner=autotuner, _measure_all_configs=measure)
    assert AOTAutotuneCache.measure_all_configs(cache) == []  # pyrefly: ignore[bad-argument-type]


@pytest.fixture
def _temporary_directories(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HELION_KEEP_CACHE", raising=False)
    monkeypatch.delenv("HELION_KEEP_TRITON_CACHE", raising=False)


def test_the_shapes_of_collect_fn_are_tuned_outside_of_the_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In it, their winners were compiled to its directory, and deleted with that."""
    seen = []
    cache = object.__new__(AOTAutotuneCache)
    cache.mode, cache._measure_fn = "collect", None
    cache._collect_fn = lambda: iter(())
    cache.kernel = SimpleNamespace(kernel=SimpleNamespace(_aot_workflow_done=False))  # pyrefly: ignore[bad-assignment]
    monkeypatch.setattr(
        cache, "_run_collect_fn_workflow", lambda: seen.append(variable_here(_NAME))
    )
    with temporary_cache_directory(_NAME, "helion_a_test_") as directory:
        cache._maybe_run_input_fn_workflows()
        assert variable_here(_NAME) == directory
    assert seen == [None]


def _cache_variable() -> str:
    # (TileIR compiles with Triton.)
    return "CUTE_DSL_CACHE_DIR" if _get_backend() == "cute" else "TRITON_CACHE_DIR"


def _cache_directory() -> str:
    """That which a compile of the backend in this thread writes to."""
    if _get_backend() != "cute":
        import triton

        return triton.knobs.cache.dir
    from helion.runtime.cute.compile_cache import CompiledCuteLauncher

    return CompiledCuteLauncher(lambda: None, None, "a key")._cache_file_paths()[0]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.usefixtures("_temporary_directories")
def test_a_search_compiles_to_a_directory_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """It was in the environment: a launch in another thread compiled to it as well, and
    raised `FileNotFoundError` when the search ended.  Of two searches, the one that ended
    last left the deleted directory of the other one there for good."""
    name = _cache_variable()
    compiler = get_backend_class(_get_backend())()
    monkeypatch.setenv(name, str(tmp_path))
    searches = [_Search(compiler.make_ephemeral_cache) for _ in range(2)]
    for search in searches:
        search.start()
    directories = [search.run(_cache_directory) for search in searches]

    def inside_and_behind() -> tuple[str, str]:
        with compiler.make_ephemeral_cache():
            inside = _cache_directory()
        return inside, _cache_directory()

    inside, behind = searches[0].run(inside_and_behind)
    assert inside not in directories and behind == directories[0]
    assert len({*directories, str(tmp_path)}) == 3
    assert all(map(os.path.isdir, directories))
    assert _cache_directory() == os.environ[name] == str(tmp_path)
    for search, directory in zip(searches, directories, strict=True):
        assert search.run(_cache_directory) == directory
        search.end()
        assert search.run(_cache_directory) == str(tmp_path)
        assert not os.path.exists(directory)


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.usefixtures("_temporary_directories")
def test_a_search_sets_no_cache_directory_for_the_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Its first compile would leave the default one there, also if the search fails."""
    name = _cache_variable()
    monkeypatch.setenv(name, "")  # (for the test's end)
    monkeypatch.delenv(name)
    monkeypatch.setenv("HELION_CACHE_DIR", str(tmp_path))
    compiler = get_backend_class(_get_backend())()
    with compiler.make_ephemeral_cache():
        compiler.setup_compile_cache_dir(0)
        assert name not in os.environ
    compiler.setup_compile_cache_dir(0)
    assert os.environ[name] == _cache_directory()


def _directory_there(*_: object) -> str:
    return _cache_directory()


class _Started(Exception):
    """In place of a process."""


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.skipif(sys.platform == "win32", reason="starts others there")
@pytest.mark.usefixtures("_temporary_directories")
def test_a_process_that_a_search_spawns_compiles_to_its_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = []

    def start(mode: str, target: Callable[..., str], *_: object, **__: object) -> None:
        assert mode == "spawn"
        started.append(pickle.loads(pickle.dumps(target)))
        raise _Started

    def directories_there() -> list[str]:
        started.clear()
        with pytest.raises(_Started):
            BenchmarkWorker()._start()
        with pytest.raises(_Started):
            PrecompileFuture.create(context, helion.Config(), None, (), "", "")
        return [directory_there(target) for target in started]

    def directory_there(target: Callable[..., str]) -> str:
        # (In a thread that runs no search.)
        with patch.dict(os.environ), ThreadPoolExecutor(1) as pool:
            return pool.submit(target).result()

    context = SimpleNamespace(
        kernel=SimpleNamespace(format_kernel_decorator=lambda *_: ""),
        settings=Settings(autotune_precompile="spawn"),
    )
    monkeypatch.setattr(benchmark_worker, "_worker_loop", _directory_there)
    monkeypatch.setattr(
        precompile_future, "_run_kernel_in_subprocess_spawn", _directory_there
    )
    monkeypatch.setattr(benchmark_worker, "SupervisedWorker", start)
    monkeypatch.setattr(process_utils, "SupervisedPrecompile", start)
    monkeypatch.setattr(precompile_future, "_serialize_compiled_fn", lambda _: None)
    # (It reads a knob that Triton has only since 3.6.)
    monkeypatch.setattr(precompile_future, "_stage_passes", tuple)
    compiler = get_backend_class(_get_backend())()
    users = _cache_directory()
    with compiler.make_ephemeral_cache():
        directory = _cache_directory()
        assert directories_there() == [directory] * 2
    assert directories_there() == [users] * 2


@skipUnlessBackends(["triton"])
@pytest.mark.usefixtures("_temporary_directories")
def test_the_directory_that_the_user_set_in_triton_gets_no_candidates(
    tmp_path: Path,
) -> None:
    import triton

    compiler = get_backend_class("triton")()
    with triton.knobs.cache.scope():
        triton.knobs.cache.dir = str(tmp_path)
        with compiler.make_ephemeral_cache():
            assert triton.knobs.cache.dir != str(tmp_path)
        assert triton.knobs.cache.dir == str(tmp_path)


@skipUnlessBackends(["triton"])
@pytest.mark.usefixtures("_temporary_directories")
def test_triton_compiles_the_candidates_in_the_thread_of_the_search() -> None:
    """In ``AsyncCompileMode`` another thread does, which writes to the user's cache."""
    import triton
    from triton.runtime._async_compile import active_mode

    compiler = get_backend_class("triton")()
    with ThreadPoolExecutor(1) as pool, triton.AsyncCompileMode(pool) as mode:
        with compiler.make_ephemeral_cache():
            assert active_mode.get() is None
        assert active_mode.get() is mode


@pytest.mark.skipif(sys.platform == "win32", reason="forks")
def test_a_forked_process_does_not_wait_for_a_thread_of_its_parent() -> None:
    held, forked = threading.Event(), threading.Event()

    def hold() -> None:
        with _process_state._lock:
            held.set()
            assert forked.wait(60)

    with ThreadPoolExecutor(1) as pool:
        pool.submit(hold)
        assert held.wait(60)
        pid = os.fork()
        if pid == 0:
            os._exit(0 if _process_state._lock.acquire(blocking=False) else 1)
        forked.set()
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.parametrize("user", [None, "0"])
def test_a_search_leaves_the_variables_that_others_set(
    user: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It put the whole environment back as it had found it.  An earlier search takes its
    variables along when it ends, but for those that this one needs."""
    names = ("TRITON_LOCAL_BUILD", "TRITON_STORE_BINARY_ONLY")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    if user is not None:
        monkeypatch.setenv(names[1], user)
    monkeypatch.setenv(_NAME, "before")
    earlier = [changed_variable(names[0], "1"), changed_variable(names[1], user or "1")]
    seen = []

    class Search(BaseSearch):
        def _autotune(self) -> helion.Config:
            for variable in earlier:
                variable.restore()
            seen.extend(os.environ[name] for name in names)
            os.environ[_NAME] = "of another thread"
            return self.config_spec.default_config()

    kernel = mock_kernel(
        Settings(autotune_log_level=logging.CRITICAL),
        get_cached_path=lambda config: None,
    )
    with skip_accuracy_baseline():
        Search(kernel, ()).autotune()  # pyrefly: ignore[bad-argument-type]
    assert seen == ["1", user or "1"]
    assert [os.environ.get(name) for name in names] == [None, user]
    assert os.environ[_NAME] == "of another thread"
