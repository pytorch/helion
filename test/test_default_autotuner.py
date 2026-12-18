"""The search ``default_autotuner_fn`` builds where the user names none:
LFBOTreeSearch, or the one that the kernel's backend answers
(``Backend.default_autotuner``; on CuTe at quick effort, HeuristicSearch with
the full effort's budget, where no kernel of its sequence runs right behind
the kernel). No test here runs a search."""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import inspect
import logging
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion._compat import requires_torch_version
from helion._compiler.backend import Backend
from helion._compiler.cute.backend import _CUTE_DEFAULT_AUTOTUNE_BUDGET_SECONDS
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner import HeuristicSearch
from helion.autotuner import LFBOTreeSearch
from helion.autotuner import PatternSearch
from helion.autotuner import RandomSearch
from helion.autotuner.benchmark_prelude import followed_in_sequence
from helion.autotuner.benchmark_prelude import is_followed_in_sequence
from helion.autotuner.effort_profile import _PROFILES
from helion.autotuner.effort_profile import HEURISTIC_SEARCH_DEFAULTS
from helion.autotuner.effort_profile import QUICK_HEURISTIC_SEARCH_DEFAULTS
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.local_cache import _search_policy_hash
from helion.autotuner.pattern_search import InitialPopulationStrategy
import helion.language as hl
from helion.runtime.settings import default_autotuner_fn

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping
    from unittest.mock import MagicMock

    from helion.autotuner.base_search import BaseSearch
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.settings import AutotunerFunction

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads compiler state, which ref mode does not build"),
]

ARGS = (torch.empty(64, 128), torch.empty(64, 128))
# What a stand-in backend answers: a search by its registered name, and two
# of its constructor arguments at values no effort profile has.
ANSWER = ("HeuristicSearch", {"max_trials": 37, "seed_trials": 5})


def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(a)
    for tile in hl.tile(out.size()):
        out[tile] = a[tile] + b[tile]
    return out


@pytest.fixture(autouse=True)
def _no_search_settings_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELION_AUTOTUNER",
        "HELION_AUTOTUNER_INITIAL_POPULATION",
        "HELION_AUTOTUNE_BUDGET_SECONDS",
        "HELION_AUTOTUNE_EFFORT",
        "HELION_AUTOTUNE_FINISHING_ROUNDS",
        "HELION_AUTOTUNE_MAX_GENERATIONS",
        "HELION_CAP_AUTOTUNE_NUM_NEIGHBORS",
    ):
        monkeypatch.delenv(name, raising=False)


def _search(
    bound: BoundKernel,
    autotuner_fn: AutotunerFunction = default_autotuner_fn,
    **kwargs: object,
) -> BaseSearch:
    """The search of the autotuner that ``autotuner_fn`` builds for
    ``bound``, which is ``default_autotuner_fn``'s: the cache layer around
    the search."""
    # CPU tensors have no device to key the autotune cache by: hold that
    # query. The factory and the search's constructor are the real ones.
    with bound.env, patch.object(LocalAutotuneCache, "_generate_key"):
        cache = autotuner_fn(bound, ARGS, **kwargs)
    assert isinstance(cache, LocalAutotuneCache)
    return cache.autotuner


# -- any backend: a stand-in for the backend's answer ------------------------


@contextmanager
def _answering(
    answer: tuple[str, Mapping[str, object]] | None = ANSWER, **settings: object
) -> Generator[tuple[BoundKernel, MagicMock], None, None]:
    """A kernel bound on the CPU at quick effort for the backend under test,
    whose backend answers ``answer``; and the hook, for what it was asked."""
    kernel = helion.kernel(_add, autotune_effort="quick", **settings)
    with cpu_render_target():
        bound = kernel.bind(ARGS)
        with patch.object(
            type(bound.env.backend),
            "default_autotuner",
            autospec=True,
            return_value=answer,
        ) as hook:
            yield bound, hook


def _budget(search: BaseSearch) -> tuple[int, int, int | None]:
    assert type(search) is HeuristicSearch
    return search.max_trials, search.seed_trials, search.max_generations


def _population(search: BaseSearch) -> tuple[int, int, int]:
    assert type(search) is LFBOTreeSearch
    return search.initial_population, search.copies, search.max_generations


def _quick_population() -> tuple[int, int, int]:
    quick = get_effort_profile("quick").lfbo_pattern_search
    assert quick is not None
    return quick.initial_population, quick.copies, quick.max_generations


def test_the_base_backend_answers_no_search() -> None:
    with _answering() as (bound, _hook):
        assert Backend.default_autotuner(bound.env.backend, bound) is None


def test_the_backends_search_runs_with_its_arguments() -> None:
    with _answering() as (bound, hook):
        search = _search(bound)
        # Asked once, of the kernel's backend, about the kernel.
        (asked,) = hook.call_args_list
        backend, kernel = asked.args
        assert type(backend) is type(bound.env.backend) and kernel is bound
    assert _budget(search) == (37, 5, None)
    # An argument it does not give is the effort profile's, as for a search
    # the user names.
    quick = QUICK_HEURISTIC_SEARCH_DEFAULTS.geometry_trials
    assert search.geometry_trials == quick
    assert quick != HEURISTIC_SEARCH_DEFAULTS.geometry_trials


@contextmanager
def _no_heuristic_section() -> Generator[None, None, None]:
    """The quick profile without a ``heuristic_search`` section: the field
    is the profile's last, with a default, so a profile made without it
    (test_autodiff.py's, which shrinks the other searches) has none."""
    bare = dataclasses.replace(get_effort_profile("quick"), heuristic_search=None)
    with patch.dict(_PROFILES, {"quick": bare}):
        yield


def test_the_backends_search_needs_no_section_of_the_profile() -> None:
    with _no_heuristic_section(), _answering() as (bound, _hook):
        search = _search(bound)
    # The answer stands in for the section, and the constructor's defaults
    # for what the answer does not give.
    assert _budget(search) == (37, 5, None)
    assert search.geometry_trials == HEURISTIC_SEARCH_DEFAULTS.geometry_trials


def test_no_answer_leaves_lfbo_with_the_profiles_arguments() -> None:
    with _answering(None) as (bound, hook):
        search = _search(bound)
        hook.assert_called_once()
    assert _population(search) == _quick_population()


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_name_asks_the_backend(
    monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    monkeypatch.setenv("HELION_AUTOTUNER", blank)
    with _answering() as (bound, hook):
        assert _budget(_search(bound)) == (37, 5, None)
        hook.assert_called_once()


def test_a_named_search_is_built_from_the_profile_and_the_backend_is_not_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _answering() as (bound, hook):
        # The backend's own search, named: the quick profile's ten configs.
        monkeypatch.setenv("HELION_AUTOTUNER", "HeuristicSearch")
        quick = QUICK_HEURISTIC_SEARCH_DEFAULTS
        assert _budget(_search(bound)) == (quick.max_trials, quick.seed_trials, None)
        monkeypatch.setenv("HELION_AUTOTUNER", "LFBOTreeSearch")
        assert _population(_search(bound)) == _quick_population()
        monkeypatch.setenv("HELION_AUTOTUNER", "PatternSearch")
        assert type(_search(bound)) is PatternSearch
        hook.assert_not_called()


def test_the_callers_keywords_win_over_the_backends() -> None:
    with _answering() as (bound, _hook):
        assert _budget(_search(bound, max_trials=7)) == (7, 5, None)
        # (one that both searches take stays with the backend's search)
        assert _budget(_search(bound, max_generations=3)) == (37, 5, 3)


def test_the_keywords_that_both_searches_take() -> None:
    # docs/api/autotuner.md names them: any other keyword of a caller is one
    # search's alone, and decides between the two below. Of these two,
    # finishing_rounds decides as well where it asks for rounds, which only
    # one of the searches runs.
    shared = set(inspect.signature(HeuristicSearch.__init__).parameters) & set(
        inspect.signature(LFBOTreeSearch.__init__).parameters
    )
    assert shared == {"self", "kernel", "args", "max_generations", "finishing_rounds"}


def test_a_keyword_the_backends_search_does_not_take_keeps_lfbo() -> None:
    with _answering() as (bound, _hook):
        search = _search(bound, initial_population=10)
        # Beside one it does take, too: the call has one search.
        both = _search(bound, initial_population=10, max_generations=3)
    _, copies, generations = _quick_population()
    assert _population(search) == (10, copies, generations)
    assert _population(both) == (10, copies, 3)


def test_max_generations_from_the_settings_reaches_the_backends_search() -> None:
    with _answering(autotune_max_generations=3) as (bound, _hook):
        assert _budget(_search(bound)) == (37, 5, 3)
        assert _budget(_search(bound, max_generations=2)) == (37, 5, 2)
    # An argument the settings name is the settings', not the backend's.
    answer = ("HeuristicSearch", {"max_trials": 37, "max_generations": 9})
    with _answering(answer, autotune_max_generations=3) as (bound, _hook):
        assert _search(bound).max_generations == 3
    with _answering(answer) as (bound, _hook):
        assert _search(bound).max_generations == 9


@pytest.mark.parametrize(
    ("variable", "value", "argument", "expected"),
    [
        (
            "HELION_AUTOTUNER_INITIAL_POPULATION",
            "from_random",
            "initial_population_strategy",
            InitialPopulationStrategy.FROM_RANDOM,
        ),
        ("HELION_CAP_AUTOTUNE_NUM_NEIGHBORS", "50", "num_neighbors_cap", 50),
    ],
)
def test_a_setting_the_backends_search_does_not_take_keeps_lfbo(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
    argument: str,
    expected: object,
) -> None:
    monkeypatch.setenv(variable, value)
    with _answering() as (bound, _hook):
        search = _search(bound)
    assert _population(search) == _quick_population()
    assert getattr(search, argument) == expected


def test_the_population_strategy_of_the_kernel_keeps_lfbo() -> None:
    # (the quick profile's own strategy, asked for by name)
    with _answering(autotune_initial_population_strategy="from_best_available") as (
        bound,
        _hook,
    ):
        search = _search(bound)
    assert _population(search) == _quick_population()


def test_finishing_rounds_keep_a_search_that_runs_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel that asks for finishing rounds keeps LFBOTreeSearch where
    the backend's search takes ``finishing_rounds`` and runs none
    (HeuristicSearch): a positive value, of the caller's keyword or, without
    the keyword, of ``HELION_AUTOTUNE_FINISHING_ROUNDS``. 0 asks for none:
    it is an argument the user names like any other, which the backend's
    search takes."""
    assert LFBOTreeSearch.runs_finishing_rounds
    assert not HeuristicSearch.runs_finishing_rounds
    answer = ("HeuristicSearch", {"max_trials": 37, "finishing_rounds": 9})
    with _answering(answer) as (bound, _hook):
        # (what the backend answers is not something the user asks for)
        assert _search(bound).finishing_rounds == 9
        keyword = _search(bound, finishing_rounds=2)
        # (any integer that a search counts its rounds by)
        numpy_integer = _search(bound, finishing_rounds=np.int64(2))
        no_rounds = _search(bound, finishing_rounds=0)
        monkeypatch.setenv("HELION_AUTOTUNE_FINISHING_ROUNDS", "3")
        environment = _search(bound)
        # The keyword first, as a search takes the argument.
        keyword_first = _search(bound, finishing_rounds=0)
        monkeypatch.setenv("HELION_AUTOTUNE_FINISHING_ROUNDS", "0")
        zero = _search(bound)
        keyword_asks = _search(bound, finishing_rounds=1)
    for search, rounds in (
        (keyword, 2),
        (numpy_integer, 2),
        (environment, 3),
        (keyword_asks, 1),
    ):
        assert _population(search) == _quick_population()
        assert search.finishing_rounds == rounds
    for search in (no_rounds, keyword_first, zero):
        # As max_generations above: the user's value, not the backend's 9.
        assert _budget(search) == (
            37,
            QUICK_HEURISTIC_SEARCH_DEFAULTS.seed_trials,
            None,
        )
        assert search.finishing_rounds == 0
    # A backend's search that runs its finishing rounds takes the request.
    with _answering(("PatternSearch", {"initial_population": 7})) as (bound, _hook):
        runs = _search(bound, finishing_rounds=2)
    assert type(runs) is PatternSearch
    assert (runs.initial_population, runs.finishing_rounds) == (7, 2)
    # One without the argument is the backend's only for a kernel that does
    # not name it.
    monkeypatch.setenv("HELION_AUTOTUNE_FINISHING_ROUNDS", "3")
    with _answering(("RandomSearch", {"count": 3})) as (bound, _hook):
        kept = _search(bound)
        monkeypatch.setenv("HELION_AUTOTUNE_FINISHING_ROUNDS", "0")
        named = _search(bound)
        monkeypatch.delenv("HELION_AUTOTUNE_FINISHING_ROUNDS")
        answered = _search(bound)
    assert _population(kept) == _quick_population()
    assert kept.finishing_rounds == 3
    assert _population(named) == _quick_population()
    assert named.finishing_rounds == 0
    assert type(answered) is RandomSearch and answered.count == 3


# -- CuTe: quick effort ------------------------------------------------------


@contextmanager
def _cute(
    effort: str = "quick", **settings: object
) -> Generator[BoundKernel, None, None]:
    kernel = helion.kernel(
        _add,
        backend="cute",
        static_shapes=True,
        autotune_effort=effort,
        autotune_log_level=logging.CRITICAL,
        **settings,
    )
    with cpu_target():
        yield cpu_bind(kernel, ARGS)


def _fields(search: BaseSearch) -> dict[str, object]:
    """The budget and step sizes ``search`` was built with."""
    assert type(search) is HeuristicSearch
    return {
        field.name: getattr(search, field.name)
        for field in dataclasses.fields(HEURISTIC_SEARCH_DEFAULTS)
    }


@onlyBackends(["cute"])
def test_cute_quick_effort_runs_the_heuristic_search_at_the_full_budget() -> None:
    with _cute() as bound:
        search = _search(bound)
    assert _fields(search) == dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS)
    assert (search.max_trials, search.max_generations) == (100, None)
    # The backend gives every field of the budget: a profile without a
    # section for the search builds the same one.
    with _no_heuristic_section(), _cute() as bound:
        bare = _search(bound)
    assert _fields(bare) == dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS)


@onlyBackends(["cute"])
@pytest.mark.parametrize("effort", ["full", "none"])
def test_cute_answers_no_search_at_another_effort(effort: str) -> None:
    with _cute(effort) as bound:
        assert bound.env.backend.default_autotuner(bound) is None
        if effort == "none":
            # (no search is built at this effort)
            return
        search = _search(bound)
    full = get_effort_profile("full").lfbo_pattern_search
    assert full is not None
    assert _population(search) == (
        full.initial_population,
        full.copies,
        full.max_generations,
    )


@onlyBackends(["cute"])
def test_cute_quick_effort_keeps_a_named_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _cute() as bound:
        monkeypatch.setenv("HELION_AUTOTUNER", "HeuristicSearch")
        named = _search(bound)
        # The search that quick effort ran before the backend answered one.
        monkeypatch.setenv("HELION_AUTOTUNER", "LFBOTreeSearch")
        before = _search(bound)
    assert _fields(named) == dataclasses.asdict(QUICK_HEURISTIC_SEARCH_DEFAULTS)
    assert (named.max_trials, named.max_generations) == (10, None)
    assert _population(before) == _quick_population() == (30, 2, 5)


@onlyBackends(["cute"])
def test_cute_quick_effort_keeps_lfbo_for_what_only_it_takes() -> None:
    with _cute() as bound:
        assert bound.env.backend.default_autotuner(bound) is not None
        # The kernel of a torch.distributed process group.
        bound.env.process_group_name = "ranks"
        assert bound.env.backend.default_autotuner(bound) is None
        ranks = _search(bound)
    with _cute() as bound:
        keyword = _search(bound, initial_population=10)
    with _cute(autotune_initial_population_strategy="from_random") as bound:
        strategy = _search(bound)
    with _cute(autotune_max_generations=2) as bound:
        # HeuristicSearch has the argument: it runs until it converges.
        converging = _search(bound)
    assert _population(ranks) == _quick_population()
    assert _population(keyword) == (10, 2, 5)
    assert _population(strategy) == _quick_population()
    assert strategy.initial_population_strategy is InitialPopulationStrategy.FROM_RANDOM
    assert _fields(converging) == dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS)
    assert converging.max_generations == 2


@onlyBackends(["cute"])
def test_cute_quick_effort_keeps_lfbo_for_finishing_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _cute() as bound:
        keyword = _search(bound, finishing_rounds=2)
        beside = _search(bound, copies=3, finishing_rounds=2)
        no_rounds = _search(bound, finishing_rounds=0)
        monkeypatch.setenv("HELION_AUTOTUNE_FINISHING_ROUNDS", "2")
        environment = _search(bound)
        monkeypatch.setenv("HELION_AUTOTUNE_FINISHING_ROUNDS", "0")
        zero = _search(bound)
    # HeuristicSearch has the argument and no finishing rounds to run: a
    # kernel that asks for some keeps the search that runs them.
    for search in (keyword, environment):
        assert _population(search) == (30, 2, 5)
        assert search.finishing_rounds == 2
    assert _population(beside) == (30, 3, 5)
    assert beside.finishing_rounds == 2
    # 0 asks for none: the kernel stays with the default, at its 100 configs.
    for search in (no_rounds, zero):
        assert _fields(search) == dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS)
        assert search.finishing_rounds == 0


@onlyBackends(["cute"])
def test_cute_quick_effort_keeps_lfbo_for_a_followed_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel that another kernel of its sequence runs right behind
    (``followed_in_sequence``, helion.inductor's mark) keeps LFBOTreeSearch,
    whose final verification reads the mark: it times the releasing twin of
    the fastest finalist and widens the band in which a releasing config is
    preferred. The backend's search reads the mark nowhere
    (test_heuristic_search.py): it is the search of the same kernel outside
    the mark, and of a kernel under it only where the user names it."""
    with _cute() as bound:
        with followed_in_sequence():
            assert bound.env.backend.default_autotuner(bound) is None
            followed = _search(bound)
            # (the settings shape the search the kernel keeps)
            capped = _search(bound, max_generations=3)
            monkeypatch.setenv("HELION_AUTOTUNER", "HeuristicSearch")
            named = _search(bound)
            monkeypatch.delenv("HELION_AUTOTUNER")
        # The block of a kernel without the mark, as the last of a graph.
        with followed_in_sequence(False):
            assert bound.env.backend.default_autotuner(bound) is not None
            last = _search(bound)
        outside = _search(bound)
    population, copies, _generations = _quick_population()
    assert _population(followed) == _quick_population()
    assert _population(capped) == (population, copies, 3)
    assert followed._followed_in_sequence and capped._followed_in_sequence
    assert _fields(named) == dataclasses.asdict(QUICK_HEURISTIC_SEARCH_DEFAULTS)
    assert named._followed_in_sequence
    for search in (last, outside):
        assert _fields(search) == dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS)
        assert not search._followed_in_sequence


@onlyBackends(["cute"])
@pytest.mark.parametrize("followed", [True, False])
def test_cute_quick_effort_selects_alike_in_the_tuner_process(followed: bool) -> None:
    """helion.inductor's ``autotuner_fn`` builds a kernel's search twice: in
    the process that runs the graph, under ``kernel_sequence``'s mark, and
    in its tuner process, which searches. The mark is a context variable,
    which the other process does not see: the request carries it
    (``_Search.followed``) and the tuner process sets it again around its
    search. So both build the same search, and the tuner process writes its
    winner under the key the parent reads: a flash kernel's names the
    search and its arguments (``_KeyMismatch`` otherwise, and the search
    would run in the parent). Here the two sides run in this process on CPU
    tensors, each through ``autotuner_fn``; test_inductor_backend.py's
    test_tuner_process sends a compiled graph's request on a GPU."""
    if not requires_torch_version("2.16"):
        pytest.skip("helion.inductor needs torch 2.16")
    from helion.inductor import tuner

    with _cute(autotuner_fn=tuner.autotuner_fn) as bound:
        with followed_in_sequence(followed):
            parent = _search(bound, bound.settings.autotuner_fn)
            # (as _TunerProcess.run reads the mark for its request)
            sent = is_followed_in_sequence()
        assert not is_followed_in_sequence()
        # As tuner._search: default_autotuner_fn's autotuner, under the mark
        # of the request.
        with patch.object(tuner, "_in_tuner", True), followed_in_sequence(sent):
            searched = _search(bound, bound.settings.autotuner_fn)
        with bound.env:
            keys = [
                _search_policy_hash(search, cute_flash_search_enabled=True)
                for search in (parent, searched)
            ]
    assert type(parent) is type(searched)
    assert type(parent) is (LFBOTreeSearch if followed else HeuristicSearch)
    assert parent._followed_in_sequence is searched._followed_in_sequence is followed
    assert keys[0] == keys[1]


@onlyBackends(["cute"])
def test_cute_quick_effort_searches_under_the_default_time_budget() -> None:
    seen = []

    def searched(cache: LocalAutotuneCache, *, skip_cache: bool = False):
        search = cache.autotuner
        seen.append((_fields(search), search.settings.autotune_budget_seconds))
        return search.config_spec.default_config()

    with _cute() as bound:
        assert bound.settings.autotune_budget_seconds is None
        with (
            patch.object(LocalAutotuneCache, "_generate_key"),
            patch.object(
                LocalAutotuneCache, "autotune", autospec=True, side_effect=searched
            ),
        ):
            bound.env.backend.autotune(bound, ARGS)
        assert bound.settings.autotune_budget_seconds is None
    assert _CUTE_DEFAULT_AUTOTUNE_BUDGET_SECONDS == 600
    assert seen == [(dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS), 600)]


@onlyBackends(["cute"])
def test_cute_quick_effort_reads_the_entry_the_earlier_default_wrote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache key of an ordinary kernel does not name its search: an
    entry that LFBOTreeSearch wrote at quick effort answers the kernel, and
    the search that replaced it as the default is not run for it. The key of
    a flash kernel names the search and its arguments, so such a kernel is
    searched once more."""
    with _cute() as bound:
        assert not bound.config_spec.cute_flash_search_enabled
        default = _search(bound)
        monkeypatch.setenv("HELION_AUTOTUNER", "LFBOTreeSearch")
        before = _search(bound)
        assert type(default) is HeuristicSearch and type(before) is LFBOTreeSearch
        with bound.env:
            ordinary, flash = (
                [
                    _search_policy_hash(search, cute_flash_search_enabled=enabled)
                    for search in (default, before)
                ]
                for enabled in (False, True)
            )
    assert ordinary[0] == ordinary[1]
    assert flash[0] != flash[1]
