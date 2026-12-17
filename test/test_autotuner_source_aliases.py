"""Source aliases in the population searches.

A source alias is a candidate whose generated source an earlier candidate of
the run already produced (``status == "deduplicated"``): another config of the
same kernel.  On a backend that collapses them
(``Backend.collapses_generated_source_aliases``) a search path and the polish
descent do not move to one, a generation does not keep one in its population,
the final selection's history does not record one, no two search paths start
from one kernel, and one member holds each kernel
(``PopulationBasedSearch._kernel_holder``): it is the one a re-timing times,
once however many configs of the kernel a population holds, and every other
config of the kernel has its reading.

The second section covers the config such a search returns
(``Backend.simplified_selected_config``).  The last section covers the drop
together with the search's timer (``PopulationBasedSearch.traces_candidates``):
what a tie is follows the timer, and who ends the polish descent follows the
drop.
"""

from __future__ import annotations

import contextlib
from contextlib import nullcontext
import dataclasses
import functools
import json
import logging
import math
import random
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import Mock
from unittest.mock import patch

import pytest

import helion
from helion._compiler.backend import Backend
from helion._compiler.cute.autotune.config_keys import CUTE_LOAD_HINT_FORM_KEYS
from helion._compiler.cute.backend import CuteBackend
from helion._testing.search_harness import mock_kernel
from helion.autotuner import LFBOTreeSearch
from helion.autotuner import PatternSearch
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_provider import BenchmarkProvider
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmarking import KERNEL_TRACE_TICK_US
from helion.autotuner.handoff import _active_handoff
from helion.autotuner.llm_search import LLMGuidedSearch
from helion.autotuner.logger import AutotuneLogEntry
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.render_pool import RenderFuture
from helion.autotuner.render_pool import RenderStatus
from helion.autotuner.search_space_logger import canonical_config_id
from helion.autotuner.speculative_questions import answer_in_waves
from helion.runtime.config import _config_key
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from helion.autotuner.base_search import _AutotunableKernel
    from helion.autotuner.handoff import _HandoffSession

pytestmark = pytest.mark.cpu_only


def _spec(*, collapse: bool) -> SimpleNamespace:
    return SimpleNamespace(
        cute_flash_search_enabled=False,
        backend=SimpleNamespace(
            collapses_generated_source_aliases=lambda config_spec: collapse
        ),
    )


def _provider(*, settles: bool = True, **attrs: object) -> SimpleNamespace:
    """A stand-in benchmark provider: one that reports source aliases
    (``BenchmarkProvider.settles_source_aliases``) unless told otherwise."""
    return SimpleNamespace(settles_source_aliases=lambda: settles, **attrs)


def _member(perf: float | None, num_warps: int, status: str = "ok") -> PopulationMember:
    return PopulationMember(
        lambda: None,
        [] if perf is None else [perf],
        (num_warps,),
        helion.Config(num_warps=num_warps),
        status=status,  # type: ignore[arg-type]
    )


def _holding_search(
    *, collapse: bool, search_type: type[PopulationBasedSearch] = PopulationBasedSearch
) -> PopulationBasedSearch:
    """A bare search with what settling and re-timing members read: an
    empty population, final selection history and pins."""
    search = object.__new__(search_type)
    search.config_spec = _spec(collapse=collapse)  # type: ignore[assignment]
    search.benchmark_provider = _provider()  # type: ignore[assignment]
    search.population = []
    search._kernels = {}
    search._benchmarked_members = {}
    search._pinned_finalist_configs = set()  # type: ignore[assignment]
    search._pinned_finalist_members = {}
    return search


def _alias(kernel: PopulationMember, num_warps: int) -> PopulationMember:
    """Another config of ``kernel``'s code, with the reading it has now."""
    alias = _member(kernel.perf, num_warps, "deduplicated")
    alias.fn = kernel.fn
    return alias


def _benchmark(outcomes: dict[int, tuple[float, str]]) -> Mock:
    """A ``benchmark_population`` that gives each member its (perf, status)."""

    def run(members: list[PopulationMember], desc: str = "") -> None:
        for member in members:
            perf, status = outcomes[id(member)]
            member.perfs.append(perf)
            member.status = status  # type: ignore[assignment]

    return Mock(side_effect=run)


def test_cute_deduplicates_every_search_and_collapses_outside_flash() -> None:
    backend = CuteBackend()
    plain = SimpleNamespace(cute_flash_search_enabled=False)
    flash = SimpleNamespace(cute_flash_search_enabled=True)
    assert backend.should_deduplicate_generated_sources(plain)  # type: ignore[arg-type]
    assert backend.should_deduplicate_generated_sources(flash)  # type: ignore[arg-type]
    assert backend.collapses_generated_source_aliases(plain)  # type: ignore[arg-type]
    # The flash search keeps its own alias policy.
    assert not backend.collapses_generated_source_aliases(flash)  # type: ignore[arg-type]
    # Other backends keep every alias a candidate of its own.
    assert not Backend.collapses_generated_source_aliases(backend, plain)  # type: ignore[arg-type]


@pytest.mark.parametrize("collapse", [True, False])
def test_without_source_aliases_drops_only_new_aliases(collapse: bool) -> None:
    search = object.__new__(PopulationBasedSearch)
    search.config_spec = _spec(collapse=collapse)  # type: ignore[assignment]
    search.benchmark_provider = _provider()  # type: ignore[assignment]
    incumbent = _member(10.0, 1, "deduplicated")  # an earlier batch's alias
    fresh = _member(9.0, 2)
    alias = _member(8.0, 3, "deduplicated")
    failed = _member(float("inf"), 4, "error")
    members = [incumbent, fresh, alias, failed]

    kept = search._without_source_aliases(members, members[1:])

    assert kept == ([incumbent, fresh, failed] if collapse else members)
    assert search._is_source_alias(alias) is collapse
    assert not search._is_source_alias(fresh)


@pytest.mark.parametrize("backend_collapses", [True, False])
@pytest.mark.parametrize("provider_settles", [True, False])
def test_a_search_drops_aliases_only_where_its_provider_reports_them(
    provider_settles: bool, backend_collapses: bool
) -> None:
    """The backend asks for the collapse; whether a search has aliases to
    drop is its provider's to say.  A multi-shape provider reports none
    (its ``benchmark`` results are joint readings of every shape) and a
    local one none once torch.distributed is initialized, so there a
    ``"deduplicated"`` member (a source repair of a multi-shape flash
    search, say) is a candidate of its own and every member of a re-timed
    list is timed."""
    search = _holding_search(collapse=backend_collapses)
    search.benchmark_provider = _provider(settles=provider_settles)  # type: ignore[assignment]
    drops = backend_collapses and provider_settles
    kernel = _member(10.0, 1)
    alias = _alias(kernel, 2)
    timed: list[list[PopulationMember]] = []
    search.rebenchmark = lambda members, **kwargs: timed.append(members)  # type: ignore[method-assign]

    assert search._collapses_source_aliases() is drops
    assert search._is_source_alias(alias) is drops
    search._settle_benchmarked_members([kernel, alias], [kernel, alias])
    assert (search._kernel_holder(alias) is kernel) is drops
    search._rebenchmark_kernels([kernel, alias])
    assert timed == [[kernel] if drops else [kernel, alias]]


def test_multi_shape_provider_reports_no_aliases() -> None:
    provider = MultiShapeBenchmarkProvider.__new__(MultiShapeBenchmarkProvider)
    assert not provider.settles_source_aliases()
    # The default of a provider that is none of the built-in ones.
    assert not BenchmarkProvider.settles_source_aliases(provider)


def _polish_search(*, collapse: bool, settles: bool = True) -> LFBOTreeSearch:
    search = cast(
        "LFBOTreeSearch",
        _holding_search(collapse=collapse, search_type=LFBOTreeSearch),
    )
    search.benchmark_provider = _provider(settles=settles)  # type: ignore[assignment]
    search.polish_rounds = 10
    search.min_improvement_delta = 0.001
    search.log = Mock()
    search._budgeted_range = lambda *args: iter(range(*args))  # type: ignore[method-assign]
    search.set_generation = Mock()  # type: ignore[method-assign]
    search._autotune_metrics = SimpleNamespace(num_generations=5)  # type: ignore[assignment]
    search.format_performance = lambda perf: f"{perf:.4f}"  # type: ignore[method-assign]
    search.rebenchmark_population = Mock()  # type: ignore[method-assign]
    return search


@pytest.mark.parametrize("collapse", [True, False])
def test_polish_does_not_move_to_a_source_alias(collapse: bool) -> None:
    """Two neighbors repeat earlier code and read below the incumbent (the
    cached reading of that code); the only new code is slower."""
    search = _polish_search(collapse=collapse)
    start = _member(10.0, 1)
    alias_a = _member(None, 2)
    alias_b = _member(None, 3)
    slower = _member(None, 4)
    search.population = [start]
    visited = {start.config}
    members = {m.flat_values: m for m in (alias_a, alias_b, slower)}
    search.benchmark_population = _benchmark(  # type: ignore[method-assign]
        {
            id(alias_a): (9.0, "deduplicated"),
            id(alias_b): (9.5, "deduplicated"),
            id(slower): (11.0, "ok"),
        }
    )
    with (
        patch.object(
            PatternSearch,
            "_generate_neighbors",
            side_effect=lambda self_, base: (
                [*members] if base == start.flat_values else []
            ),
        ),
        patch.object(search, "make_unbenchmarked", side_effect=members.get),
    ):
        search._polish_descent(visited)  # type: ignore[arg-type]

    (verified,), _kwargs = search.rebenchmark_population.call_args_list[0]  # type: ignore[attr-defined]
    messages = [call.args[0] for call in search.log.call_args_list]  # type: ignore[attr-defined]
    if collapse:
        # One round: the incumbent stands, the aliases are neither verified
        # nor population members, and the log says how many were dropped.
        assert search.best is start
        assert search.population == [start, slower]
        assert verified == [start, slower]
        assert messages == [
            "Polish round 1: 3 neighbors (2 repeat earlier code), best 10.0000"
        ]
    else:
        # Every alias is a candidate of its own: the descent moves to one.
        assert search.best is alias_a
        assert verified == [start, alias_a, alias_b, slower]
        assert messages[0] == "Polish round 1: 3 neighbors, best 9.0000"
    assert search.benchmark_population.call_count == 1  # type: ignore[attr-defined]


_Rounds = list[tuple[PopulationMember, list[tuple[PopulationMember, float]]]]


def _descend(
    search: LFBOTreeSearch,
    start: PopulationMember,
    rounds: _Rounds,
    rereads: list[tuple[PopulationMember, float]] | None = None,
) -> tuple[list[PopulationMember], list[str]]:
    """Run the polish descent from ``start`` over a scripted neighborhood.

    ``rounds`` gives, per incumbent, the new kernels of its round with their
    first readings, and ``rereads`` the reading every later verification
    gives a kernel it re-times.  Returns the incumbent of every round and
    the log.
    """
    by_flat = {start.flat_values: start}
    by_base = {}
    first = {}
    for base, new in rounds:
        by_base[base.flat_values] = [member.flat_values for member, _perf in new]
        for member, perf in new:
            by_flat[member.flat_values] = member
            first[id(member)] = (perf, "ok")
    again = {id(member): perf for member, perf in rereads or []}

    def verify(candidates: list[PopulationMember], desc: str = "") -> None:
        # The round's own new kernels keep their first reading.
        if id(candidates[0]) in again:
            candidates[0].perfs.append(again[id(candidates[0])])

    search.population = [start]
    search.benchmark_population = _benchmark(first)  # type: ignore[method-assign]
    search.rebenchmark_population = Mock(side_effect=verify)  # type: ignore[method-assign]
    with (
        patch.object(
            PatternSearch,
            "_generate_neighbors",
            side_effect=lambda self_, base: by_base.get(base, []),
        ) as generate,
        patch.object(search, "make_unbenchmarked", side_effect=by_flat.get),
    ):
        search._polish_descent({start.config})  # type: ignore[arg-type]
    incumbents = [by_flat[call.args[1]] for call in generate.call_args_list]
    messages = [call.args[0] for call in search.log.call_args_list]  # type: ignore[attr-defined]
    return incumbents, messages


@pytest.mark.parametrize("collapse", [True, False])
def test_polish_crosses_a_plateau_of_new_code(collapse: bool) -> None:
    """No neighbor reads below the incumbent and two new kernels read exactly
    the same (the timer's step): the descent moves to one of them."""
    search = _polish_search(collapse=collapse)
    start = _member(10.0, 1)
    slower = _member(None, 2)
    tie = _member(None, 3)
    second_tie = _member(None, 4)
    beyond = _member(None, 5)

    incumbents, messages = _descend(
        search,
        start,
        [
            (start, [(slower, 11.0), (tie, 10.0), (second_tie, 10.0)]),
            (tie, [(beyond, 12.0)]),
        ],
    )

    if collapse:
        # Round 2 starts from the tie and ends the descent: its only
        # neighbor is slower and nothing reads level.
        assert incumbents == [start, tie]
        assert messages == [
            (
                "Polish round 1: 3 neighbors, best 10.0000"
                " (level with the incumbent: new code)"
            ),
            "Polish round 2: 1 neighbors, best 10.0000",
        ]
        assert beyond in search.population
    else:
        # A tie is no improvement: the descent ends on the incumbent.
        assert incumbents == [start]
        assert messages == ["Polish round 1: 3 neighbors, best 10.0000"]


def test_polish_keeps_its_stop_rule_where_the_provider_reports_no_aliases() -> None:
    """A multi-shape search, or one in a process with torch.distributed
    initialized, on a backend that asks for the collapse: no alias is ever
    dropped, so a neighbor that reads level may be a copy of the incumbent,
    timed on its own.  The descent ends on its first round without an
    improvement, as it does on a backend that keeps its aliases, and takes
    no level move and no patience."""
    search = _polish_search(collapse=True, settles=False)
    start = _member(10.0, 1)
    copy = _member(None, 2)
    beyond = _member(None, 3)

    incumbents, messages = _descend(
        search, start, [(start, [(copy, 10.0)]), (copy, [(beyond, 5.0)])]
    )

    assert incumbents == [start]
    assert messages == ["Polish round 1: 1 neighbors, best 10.0000"]
    assert beyond not in search.population


# One 32 ns timer step at a 40 us incumbent is 0.08%, below the 0.1%
# min_improvement_delta: a step better, a tie and a step worse are one case.
@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("reading", [39.968, 40.0, 40.032])
def test_polish_treats_a_step_below_the_delta_as_the_plateau(
    reading: float, collapse: bool
) -> None:
    search = _polish_search(collapse=collapse)
    start = _member(40.0, 1)
    near = _member(None, 2)
    slower = _member(None, 3)
    beyond = _member(None, 4)

    incumbents, _messages = _descend(
        search,
        start,
        [(start, [(slower, 41.0), (near, reading)]), (near, [(beyond, 30.0)])],
    )

    # With the aliases dropped the descent reaches the faster kernel behind
    # the neighbor in all three cases; without, it ends in all three.
    assert incumbents == ([start, near, beyond] if collapse else [start])
    assert (beyond in search.population) is collapse


def test_polish_does_not_cross_to_code_that_reads_worse_than_the_delta() -> None:
    search = _polish_search(collapse=True)
    start = _member(40.0, 1)
    worse = _member(None, 2)
    beyond = _member(None, 3)

    incumbents, messages = _descend(
        search, start, [(start, [(worse, 40.1)]), (worse, [(beyond, 30.0)])]
    )

    assert incumbents == [start]
    assert messages == ["Polish round 1: 1 neighbors, best 40.0000"]


def test_polish_moves_to_the_lowest_reading_level_kernel() -> None:
    search = _polish_search(collapse=True)
    start = _member(40.0, 1)
    above = _member(None, 2)
    below = _member(None, 3)
    tie = _member(None, 4)

    # ``below`` is the round's best but less than the delta under the
    # incumbent; ``above`` comes first in neighbor order.
    incumbents, _messages = _descend(
        search, start, [(start, [(above, 40.02), (below, 39.99), (tie, 40.0)])]
    )
    assert incumbents == [start, below]

    # With the incumbent the round's best, the lowest level reading above it.
    search = _polish_search(collapse=True)
    start = _member(40.0, 1)
    higher = _member(None, 2)
    lower = _member(None, 3)
    incumbents, _messages = _descend(
        search, start, [(start, [(higher, 40.03), (lower, 40.01)])]
    )
    assert incumbents == [start, lower]


def _chain(readings: list[float]) -> tuple[list[PopulationMember], _Rounds]:
    """A start kernel and one new kernel per round, each the next's base."""
    members = [_member(readings[0], 1)]
    members += [_member(None, index + 2) for index in range(len(readings) - 1)]
    rounds = [
        (base, [(new, perf)])
        for base, new, perf in zip(members, members[1:], readings[1:], strict=False)
    ]
    return members, rounds


@pytest.mark.parametrize(
    ("patience", "rounds_run"), [(0, 1), (1, 1), (2, 2), (3, 3), (10, 7)]
)
def test_polish_patience_bounds_the_rounds_on_a_plateau(
    patience: int, rounds_run: int
) -> None:
    """Eight kernels that all read the same: the descent crosses the plateau
    for ``polish_patience`` rounds (seven rounds exhaust the chain)."""
    search = _polish_search(collapse=True)
    search.polish_patience = patience
    members, rounds = _chain([10.0] * 8)

    incumbents, messages = _descend(search, members[0], rounds)

    if rounds_run < 7:
        assert incumbents == members[:rounds_run]
        assert messages[-1] == (
            f"Polish stops: {rounds_run} rounds without a reading below 10.0000"
        )
    else:
        assert incumbents == members
        assert messages[-1] == "Polish round 8: no unvisited neighbors"


def test_polish_patience_restarts_at_a_new_lowest_reading() -> None:
    search = _polish_search(collapse=True)
    # Two level rounds, an improvement, then three more level rounds.
    members, rounds = _chain([10.0, 10.0, 10.0, 9.0, 9.0, 9.0, 9.0, 9.0])

    incumbents, messages = _descend(search, members[0], rounds)

    assert incumbents == members[:6]
    assert messages[-1] == "Polish stops: 3 rounds without a reading below 9.0000"


def test_polish_patience_counts_a_level_step_at_a_lower_reading() -> None:
    """The verification re-reads the incumbent 1% down and new code ties
    that reading: the incumbent has read as low itself, so the round is no
    new lowest reading."""
    search = _polish_search(collapse=True)
    search.polish_patience = 1
    members, rounds = _chain([10.0, 9.9, 9.9])

    incumbents, messages = _descend(
        search, members[0], rounds, rereads=[(members[0], 9.9)]
    )

    assert incumbents == members[:1]
    assert messages == [
        "Polish round 1: 1 neighbors, best 9.9000 (level with the incumbent: new code)",
        "Polish stops: 1 rounds without a reading below 9.9000",
    ]


@pytest.mark.parametrize("collapse", [True, False])
def test_polish_patience_counts_a_step_from_a_noisy_incumbent(collapse: bool) -> None:
    """Every verification re-reads the incumbent 10% up, so each round's new
    kernel is an improvement on the incumbent's latest reading without ever
    reading below the descent's lowest.  With the aliases dropped these
    rounds use up the patience; without, the descent keeps its old rule."""
    search = _polish_search(collapse=collapse)
    search.polish_patience = 2
    members, rounds = _chain([10.0, 9.0, 9.0, 9.0, 9.0, 9.0])

    incumbents, messages = _descend(
        search, members[0], rounds, rereads=[(member, 9.9) for member in members[1:]]
    )

    if collapse:
        # Round 1 is the new lowest reading; rounds 2 and 3 are not.
        assert incumbents == members[:3]
        assert messages[-1] == "Polish stops: 2 rounds without a reading below 9.0000"
    else:
        assert incumbents == members
        assert not any(message.startswith("Polish stops") for message in messages)


def test_level_rule_and_stop_rule_share_one_tolerance() -> None:
    """New code reads level with the incumbent exactly where the stop rule
    counts the step to it as no improvement: one check
    (``PatternSearch._reads_level``) at the one delta, for the paths of a
    pattern search and for the polish descent.  Checked every 0.01% from 3%
    below the incumbent to 3% above it, across the 0.1% delta."""
    for search in (_polish_search(collapse=True), object.__new__(PatternSearch)):
        search.min_improvement_delta = 0.001
        search.log = Mock()
        current = _member(0.0032, 1)
        level = []
        for step in range(-300, 301):
            candidate = _member(0.0032 * (1.0 + step / 10000), 2)
            if candidate.perf != current.perf:
                reads_level = search._reads_level(candidate.perf, current.perf)
                assert reads_level is search._check_early_stopping(candidate, current)
                level.append(reads_level)
        # Level within 0.1% on either side, and nowhere else.
        assert 0 < sum(level) < 30
        assert not level[0] and not level[-1]
    # A search without a delta takes every step: only equal readings tie.
    search.min_improvement_delta = 0.0
    assert search._reads_level(0.0032, 0.0032)
    assert not search._reads_level(0.0032 * 0.99999, 0.0032)
    assert not search._check_early_stopping(_member(0.0032, 3), _member(0.0032, 4))


def _advance(steps: Iterator[list[PopulationMember]]) -> list[PopulationMember] | None:
    return next(steps, None)


@pytest.mark.parametrize("collapse", [True, False])
def test_pattern_search_path_does_not_move_to_a_source_alias(collapse: bool) -> None:
    search = object.__new__(PatternSearch)
    search.config_spec = _spec(collapse=collapse)  # type: ignore[assignment]
    search.benchmark_provider = _provider()  # type: ignore[assignment]
    search.max_generations = 5
    search.min_improvement_delta = 0.001
    start = _member(10.0, 1)
    alias = _member(None, 2)
    slower = _member(None, 3)
    beyond = _member(None, 4)
    by_base = {
        start.flat_values: [alias.flat_values, slower.flat_values],
        alias.flat_values: [beyond.flat_values],
    }
    members = {m.flat_values: m for m in (alias, slower, beyond)}
    visited = {start.config}
    with (
        patch.object(
            search, "_generate_neighbors", side_effect=lambda base: by_base[base]
        ),
        patch.object(search, "make_unbenchmarked", side_effect=members.get),
    ):
        steps = search._pattern_search_from(start, visited)  # type: ignore[arg-type]
        assert _advance(steps) == [start, alias, slower]
        _benchmark({id(alias): (9.0, "deduplicated"), id(slower): (11.0, "ok")})(
            [alias, slower]
        )
        following = _advance(steps)

    # The path ends where no new code beats its incumbent; without the
    # collapse it continues from the alias.
    assert following == (None if collapse else [alias, beyond])


@pytest.mark.parametrize("collapse", [True, False])
def test_lfbo_path_does_not_move_to_a_source_alias(collapse: bool) -> None:
    search = object.__new__(LFBOTreeSearch)
    search.config_spec = _spec(collapse=collapse)  # type: ignore[assignment]
    search.benchmark_provider = _provider()  # type: ignore[assignment]
    search.max_generations = 5
    search.min_improvement_delta = 0.001
    search.patience = 0
    search.frac_selected = 1.0
    search.log = Mock()
    search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))  # type: ignore[assignment]
    start = _member(10.0, 1)
    alias = _member(None, 2)
    slower = _member(None, 3)
    beyond = _member(None, 4)
    by_base = {
        start.flat_values: [alias.flat_values, slower.flat_values],
        alias.flat_values: [beyond.flat_values],
    }
    members = {m.flat_values: m for m in (alias, slower, beyond)}
    with (
        patch.object(
            search, "_generate_neighbors", side_effect=lambda base: by_base[base]
        ),
        patch.object(search, "make_unbenchmarked", side_effect=members.get),
        patch.object(
            search, "_surrogate_select", side_effect=lambda candidates, n: candidates
        ),
    ):
        steps = search._pruned_pattern_search_from(0, start, set())
        assert _advance(steps) == [start, alias, slower]
        _benchmark({id(alias): (9.0, "deduplicated"), id(slower): (11.0, "ok")})(
            [alias, slower]
        )
        following = _advance(steps)

    assert following == (None if collapse else [alias, beyond])


def _pinning_search(
    *, collapse: bool, search_type: type[PopulationBasedSearch] = PopulationBasedSearch
) -> PopulationBasedSearch:
    """A bare search that ``benchmark_population`` runs on."""
    search = _holding_search(collapse=collapse, search_type=search_type)
    search.config_gen = SimpleNamespace(flatten=lambda config: [config.num_warps])  # type: ignore[assignment]
    search._benchmarking_initial_population = False
    search.benchmark_provider = _provider(take_effective_source_repairs=list)  # type: ignore[assignment]
    return search


@pytest.mark.parametrize("collapse", [True, False])
def test_final_selection_history_skips_source_aliases(collapse: bool) -> None:
    search = _pinning_search(collapse=collapse)
    fresh = _member(None, 2)
    alias = _member(None, 3)
    results = [
        SimpleNamespace(
            config=fresh.config, perf=9.0, fn=fresh.fn, status="ok", compile_time=1.0
        ),
        SimpleNamespace(
            config=alias.config,
            perf=8.0,
            fn=fresh.fn,
            status="deduplicated",
            compile_time=None,
        ),
    ]
    with (
        patch.object(search, "benchmark_batch", return_value=results),
        patch.object(search, "_record_benchmarked_member") as record,
    ):
        search.benchmark_population([fresh, alias])

    recorded = [call.args[0] for call in record.call_args_list]
    assert recorded == ([fresh] if collapse else [fresh, alias])
    # The alias still carries a reading (the surrogate trains on it): its
    # kernel's, where the search counts it as that kernel.
    assert alias.perf == (9.0 if collapse else 8.0)
    assert alias.status == "deduplicated"


@pytest.mark.parametrize("collapse", [True, False])
def test_a_pinned_source_alias_pins_the_config_that_holds_its_kernel(
    collapse: bool,
) -> None:
    """A pinned seed repeats the code an unpinned config produced.  The
    alias takes no entry in the final selection, so the pin goes to the
    config that holds the kernel: the kernel reaches the final selection
    whichever of its configs was benchmarked first."""
    search = _pinning_search(collapse=collapse)
    first = _member(None, 2)
    seed = _member(None, 3)
    other = _member(None, 4)
    search._pinned_finalist_configs.add(seed.config)
    results = [
        SimpleNamespace(
            config=seed.config,
            perf=9.0,
            fn=first.fn,
            status="deduplicated",
            compile_time=None,
        ),
        SimpleNamespace(
            config=first.config, perf=9.0, fn=first.fn, status="ok", compile_time=1.0
        ),
        SimpleNamespace(
            config=other.config, perf=8.0, fn=other.fn, status="ok", compile_time=1.0
        ),
    ]
    with (
        patch.object(search, "benchmark_batch", return_value=results),
        patch.object(search, "_final_rebenchmark_top_k", return_value=8),
    ):
        search.benchmark_population([seed, first, other])

    pinned = {config.num_warps for config in search._pinned_finalist_members}
    assert pinned == ({2} if collapse else {3})
    assert (first.config in search._pinned_finalist_configs) is collapse
    assert other.config not in search._pinned_finalist_configs


@pytest.mark.parametrize("explicit", [True, False])
def test_a_pin_that_passes_to_the_kernels_config_keeps_what_it_was(
    explicit: bool,
) -> None:
    """A pin is made for a compiler seed or for another reason (a user's
    seed, the autotuning reference config): a backend may take a compiler
    seed out of the final selection's shortlist by its reading
    (``Backend.final_selection_seed_spread``), never a config another pin
    holds.  The pin that passes to the config holding the kernel is of the
    kind the alias's was."""
    search = _pinning_search(collapse=True)
    first = _member(None, 2)
    seed = _member(None, 3)
    search.pin_finalist_config(seed.config, compiler_seed=not explicit)
    results = [
        SimpleNamespace(
            config=seed.config,
            perf=9.0,
            fn=first.fn,
            status="deduplicated",
            compile_time=None,
        ),
        SimpleNamespace(
            config=first.config, perf=9.0, fn=first.fn, status="ok", compile_time=1.0
        ),
    ]
    with (
        patch.object(search, "benchmark_batch", return_value=results),
        patch.object(search, "_final_rebenchmark_top_k", return_value=8),
    ):
        search.benchmark_population([seed, first])

    assert first.config in search._pinned_finalist_configs
    assert (first.config in search._explicit_finalist_configs) is explicit


@pytest.mark.parametrize("collapse", [True, False])
def test_a_reverified_pinned_alias_takes_no_final_selection_entry(
    collapse: bool,
) -> None:
    """Two pinned seeds are one kernel.  A re-timing that reaches the alias
    itself records nothing under the alias's config: the final selection
    would screen the kernel twice."""
    search = _pinning_search(collapse=collapse)
    kernel = _member(10.0, 1)
    alias = _member(10.0, 2, "deduplicated")
    alias.fn = kernel.fn
    search._pinned_finalist_configs.update({kernel.config, alias.config})
    with patch.object(search, "_final_rebenchmark_top_k", return_value=8):
        search._record_benchmarked_member(kernel)
        alias.perfs.append(9.9)
        search._refresh_benchmarked_members_after_rebenchmark([alias])

    pinned = {config.num_warps for config in search._pinned_finalist_members}
    assert pinned == ({1} if collapse else {1, 2})


@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("pinned", [True, False])
def test_a_repaired_member_follows_the_alias_rules(
    pinned: bool, collapse: bool
) -> None:
    """A config fails (a timeout) and a later config with the same generated
    source is timed: the provider repairs the failed member with that
    reading, which makes it a source alias.  Where aliases are dropped it
    takes no entry in the final selection's history beside its kernel, and a
    pinned one (a seed) passes its pin to the config that was timed, as an
    alias of the batch does."""
    search = _pinning_search(collapse=collapse)
    search._compiler_seed_members = []
    failed = _member(float("inf"), 2, "timeout")
    search.population = [failed]
    if pinned:
        search._pinned_finalist_configs.add(failed.config)
    kernel = _member(None, 3)
    result = SimpleNamespace(
        config=kernel.config, perf=9.0, fn=kernel.fn, status="ok", compile_time=1.0
    )
    # The provider's repair of the failed config, once the batch measured
    # its generated source under ``kernel``'s config.
    repairs = {
        failed.config: SimpleNamespace(
            config=failed.config,
            perf=9.0,
            fn=kernel.fn,
            status="deduplicated",
            compile_time=None,
        )
    }
    search.benchmark_provider = _provider(  # type: ignore[assignment]
        take_effective_source_repairs=lambda: repairs
    )
    with (
        patch.object(search, "benchmark_batch", return_value=[result]),
        patch.object(search, "_final_rebenchmark_top_k", return_value=8),
    ):
        search.benchmark_population([kernel])

    # The failed member holds the kernel now, under its own config.
    assert (failed.perf, failed.status, failed.fn) == (9.0, "deduplicated", kernel.fn)
    history = {config.num_warps for config in search._benchmarked_members}
    assert history == ({3} if collapse else {2, 3})
    pins = {config.num_warps for config in search._pinned_finalist_members}
    if not pinned:
        assert pins == set()
    else:
        # One finalist entry for the kernel, under the config that was timed.
        assert pins == ({3} if collapse else {2})
        assert (kernel.config in search._pinned_finalist_configs) is collapse


@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("search_type", [PatternSearch, LFBOTreeSearch])
def test_generation_drops_new_source_aliases_from_the_population(
    search_type: type[PatternSearch], collapse: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One generation of one path: [incumbent, alias, new code].  The alias
    leaves the population before the rebenchmark; the surrogate still trains
    on it."""
    start = _member(10.0, 1)
    alias = _member(None, 2)
    slower = _member(None, 3)
    search = _holding_search(collapse=collapse, search_type=search_type)
    search.initial_population_strategy = InitialPopulationStrategy.FROM_RANDOM
    search.copies = 1
    # The path ends after its one generation; LFBO trains between generations.
    search.max_generations = 2
    search.similarity_penalty = 1.0  # type: ignore[attr-defined]
    search.compile_timeout_lower_bound = 0.0
    search.compile_timeout_quantile = 0.0
    search.log = Mock()
    search.log.autotune_tracing.return_value = nullcontext()
    search.kernel = Mock(env=SimpleNamespace(process_group_name=None))
    search.config_gen = Mock(encode_config=lambda flat: flat)
    search._autotune_metrics = AutotuneMetrics()
    path = iter([[start, alias, slower]])
    verified: list[list[PopulationMember]] = []
    stubs = {
        "_generate_initial_population_flat": Mock(return_value=[start.flat_values]),
        "make_unbenchmarked": Mock(return_value=start),
        "benchmark_initial_population": Mock(),
        "_random_fallback_population_target": Mock(return_value=None),
        "set_adaptive_compile_timeout": Mock(),
        "capture_compiler_seed_members": Mock(),
        "rebenchmark_population": Mock(
            side_effect=lambda members, desc="": verified.append(list(members))
        ),
        "_pattern_search_from": Mock(return_value=path),
        "_pruned_pattern_search_from": Mock(return_value=path),
        "_budgeted_range": lambda *args: iter(range(*args)),
        "set_generation": Mock(),
        "benchmark_population": _benchmark(
            {id(alias): (9.0, "deduplicated"), id(slower): (11.0, "ok")}
        ),
        "_finalize": Mock(return_value=start.config),
        # LFBO only:
        "_append_training_sample": Mock(),
        "_fit_surrogate": Mock(),
        "_run_flash_structural_qualification": Mock(return_value=0),
        "_autotune_budget_exceeded_across_ranks": Mock(return_value=False),
        "_select_starting_paths": Mock(return_value=[(start, ())]),
        "_path_exhausts_generation_budget": Mock(return_value=False),
        "_polish_descent": Mock(),
    }
    for name, stub in stubs.items():
        setattr(search, name, stub)
    monkeypatch.setattr(
        "helion.autotuner.surrogate_pattern_search.check_population_consistency", Mock()
    )

    search._autotune()

    kept = [start, slower] if collapse else [start, alias, slower]
    assert search.population == kept
    # verified[0] is the initial population; the generation's follows.
    assert verified[1] == kept
    if search_type is LFBOTreeSearch:
        trained = [
            call.kwargs["member"]
            for call in search._append_training_sample.call_args_list  # type: ignore[attr-defined]
        ]
        assert alias in trained


@pytest.mark.parametrize("collapse", [True, False])
def test_a_new_alias_takes_the_reading_its_kernel_has_now(collapse: bool) -> None:
    """The provider settles an alias with its record of the kernel's first
    reading: 16.4 us for kernels the search has since re-timed at 11.8, 12.0
    and 12.2 us.  The alias takes the reading of the member that holds its
    kernel, the config the search first timed it under, wherever that member
    is now: in the population, behind an earlier alias of the kernel that
    still carries an older reading, or in neither the population nor the
    final selection's history.  Only for a kernel the search never timed
    itself does the provider's record stand; the first alias of it then
    stands in for the kernel, and the next one takes its reading."""
    search = _pinning_search(collapse=collapse)
    kernels = [_member(None, index) for index in (1, 2, 3)]
    in_population, behind_an_alias, gone = kernels
    unseen = _member(0.0164, 4)  # never benchmarked as a member of this search

    def result(config: helion.Config, fn: object, status: str) -> SimpleNamespace:
        return SimpleNamespace(
            config=config, perf=0.0164, fn=fn, status=status, compile_time=None
        )

    def benchmark(members: list[PopulationMember], results: list[object]) -> None:
        with (
            patch.object(search, "benchmark_batch", return_value=results),
            patch.object(search, "_record_benchmarked_member"),
        ):
            search.benchmark_population(members)

    benchmark(kernels, [result(k.config, k.fn, "ok") for k in kernels])
    earlier_alias = _member(None, 7)
    benchmark(
        [earlier_alias],
        [result(earlier_alias.config, behind_an_alias.fn, "deduplicated")],
    )
    # Verifications since: each kernel was re-timed, the earlier alias was
    # not in the lists.
    for kernel, reading in zip(kernels, (0.0118, 0.0120, 0.0122), strict=True):
        kernel.perfs.append(reading)
    search.population = [in_population, earlier_alias, behind_an_alias]
    sources = (in_population, behind_an_alias, gone, unseen, unseen)
    aliases = [_member(None, 10 + index) for index in range(len(sources))]
    benchmark(
        aliases,
        [
            result(alias.config, kernel.fn, "deduplicated")
            for alias, kernel in zip(aliases, sources, strict=True)
        ],
    )

    assert [alias.perfs for alias in aliases] == (
        [[0.0118], [0.0120], [0.0122], [0.0164], [0.0164]]
        if collapse
        else [[0.0164]] * 5
    )
    if collapse:
        assert search._kernel_holder(aliases[2]) is gone
        assert search._kernel_holder(aliases[4]) is aliases[3]


def _retiming_search(
    *, collapse: bool
) -> tuple[PopulationBasedSearch, list[list[PopulationMember]]]:
    """A bare search whose ``rebenchmark`` halves the reading of every
    member it is given, with the lists it timed.  Like the real one it
    leaves a single member as it is: a re-timing compares members."""
    search = _pinning_search(collapse=collapse)
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 1.5)  # type: ignore[assignment]
    search.best_perf_so_far = 10.0
    timed: list[list[PopulationMember]] = []

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        if len(members) < 2:
            return
        timed.append(list(members))
        for member in members:
            member.perfs.append(member.perf * 0.5)
        # as ``rebenchmark`` does for the members it timed
        search._refresh_benchmarked_members_after_rebenchmark(members)

    search.rebenchmark = rebenchmark  # type: ignore[method-assign]
    search._final_rebenchmark_top_k = lambda: 8  # type: ignore[method-assign]
    return search, timed


def _kernel(
    search: PopulationBasedSearch, perf: float, num_warps: int
) -> PopulationMember:
    """A member that ``search`` timed under a config of its own, settled as
    ``benchmark_population`` settles it: it holds its kernel and has its
    entry in the final selection's history."""
    kernel = _member(perf, num_warps)
    search._settle_benchmarked_members([kernel], [kernel])
    return kernel


@pytest.mark.parametrize("collapse", [True, False])
def test_rebenchmark_times_a_kernel_once_and_its_aliases_follow(
    collapse: bool,
) -> None:
    """A population holds a kernel under two configs (an initial population
    keeps its aliases).  The verification re-times the kernel once and the
    alias takes that reading: no second timing of code already read."""
    search, timed = _retiming_search(collapse=collapse)
    kernel = _member(10.0, 1)
    alias = _alias(kernel, 2)
    other = _member(11.0, 3)
    failing = _member(12.0, 4)
    failing_alias = _alias(failing, 5)
    far = _member(20.0, 6)  # beyond the re-timing threshold

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        timed.append(list(members))
        for member in members:
            # A re-timing that fails keeps the member's readings as they are.
            if member is not failing:
                member.perfs.append(member.perf * 0.5)

    search.rebenchmark = rebenchmark  # type: ignore[method-assign]
    members = [kernel, alias, other, failing, failing_alias, far]
    search.rebenchmark_population(members, desc="verifying")

    assert kernel.perfs == alias.perfs == [10.0, 5.0]
    assert failing.perfs == [12.0]
    assert far.perfs == [20.0]
    if collapse:
        assert timed == [[kernel, other, failing]]
        # No new reading of the kernel, none for its alias.
        assert failing_alias.perfs == [12.0]
    else:
        # Every alias is a candidate of its own, with its own timing.
        assert timed == [[kernel, alias, other, failing, failing_alias]]
        assert failing_alias.perfs == [12.0, 6.0]


def test_members_that_share_a_function_without_an_alias_are_kernels() -> None:
    """Only a source alias stands behind another member: two members that
    hold one function for another reason (stand-ins, a failed compile's
    placeholder) are each re-timed."""
    search, timed = _retiming_search(collapse=True)
    first = _member(10.0, 1)
    second = _member(10.0, 2)
    second.fn = first.fn
    alias = _alias(first, 3)

    search.rebenchmark_population([first, second, alias])

    assert timed == [[first, second]]
    assert alias.perf == first.perf == 5.0


@pytest.mark.parametrize("collapse", [True, False])
def test_an_alias_ahead_of_its_kernel_does_not_stand_for_it(collapse: bool) -> None:
    """A population lists an alias before the member that holds its kernel
    (an initial population keeps its aliases, in the order it was built).
    The member that is no alias is the one timed: only a member that is
    timed refreshes its entry in the final selection's history, which holds
    the kernel under that member's config."""
    search, timed = _retiming_search(collapse=collapse)
    kernel = _member(10.0, 1)
    alias = _alias(kernel, 2)
    second_alias = _alias(kernel, 3)
    other = _member(11.0, 4)
    search._record_benchmarked_member(kernel)

    search.rebenchmark_population([alias, second_alias, kernel, other])

    assert kernel.perfs == alias.perfs == second_alias.perfs == [10.0, 5.0]
    entry = search._benchmarked_members[kernel.config]
    if collapse:
        assert timed == [[kernel, other]]
        # The history holds the kernel's new reading.
        assert entry.perfs == [10.0, 5.0]
    else:
        assert timed == [[alias, second_alias, kernel, other]]


def test_the_member_that_holds_a_kernel_is_timed_after_it_left_the_population() -> None:
    """The member that holds a kernel has left the population; two aliases of
    it remain (the best of an initial population can be one).  A
    verification still times that member for the kernel, once, which
    refreshes the kernel's entry in the final selection's history; the
    aliases follow it and take no entry of their own.  Where the search
    never timed the kernel under a config of its own, the first alias
    stands in and is the one timed."""
    search, timed = _retiming_search(collapse=True)
    kernel = _kernel(search, 10.0, 1)
    alias = _alias(kernel, 2)
    second_alias = _alias(kernel, 3)
    other = _kernel(search, 11.0, 7)
    search.population = [alias, second_alias, other]

    search.rebenchmark_population()

    assert timed == [[kernel, other]]
    assert kernel.perfs == alias.perfs == second_alias.perfs == [10.0, 5.0]
    entry = search._benchmarked_members[kernel.config]
    assert entry.perfs == [10.0, 5.0]

    unseen = _member(8.0, 4)
    first = _alias(unseen, 5)
    second = _alias(unseen, 6)
    search.population = [first, second, other]
    search.rebenchmark_population()
    assert timed[1:] == [[first, other]]
    assert first.perfs == second.perfs == [8.0, 4.0]
    assert {config.num_warps for config in search._benchmarked_members} == {1, 7}


def test_a_list_that_is_one_kernel_is_not_retimed() -> None:
    """A re-timing compares kernels, and the real ``rebenchmark`` leaves a
    single member as it is.  A list that holds one kernel under several
    configs is that case: it takes no timing, and its configs keep the one
    reading they share."""
    search = _holding_search(collapse=True)
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 1.5)  # type: ignore[assignment]
    search.best_perf_so_far = 10.0
    kernel = _kernel(search, 10.0, 1)
    alias = _alias(kernel, 2)
    search.population = [kernel, alias]
    timings = Mock()
    search._isolated_rebenchmark_results = timings  # type: ignore[method-assign]
    search._apply_rebenchmark_timings = timings  # type: ignore[method-assign]

    # (the real ``rebenchmark``, which returns before it times one member)
    search.rebenchmark_population([kernel, alias])

    timings.assert_not_called()
    assert kernel.perfs == alias.perfs == [10.0]


def test_an_alias_left_out_of_a_retiming_follows_its_kernel() -> None:
    """An initial population keeps an alias of the kernel a polish round
    then verifies without it (the round re-times its candidates only).  The
    alias takes the kernel's new reading all the same: no member of the
    population keeps a reading its kernel no longer has, so the best of the
    population is never a config of a kernel at a reading of the past."""
    search, timed = _retiming_search(collapse=True)
    kernel = _kernel(search, 10.0, 1)
    alias = _alias(kernel, 2)
    new = _member(10.2, 3)
    search.population = [alias, kernel]

    search.rebenchmark_population([kernel, new], desc="Polish round 1: verifying")

    assert timed == [[kernel, new]]
    assert alias.perfs == [10.0, 5.0]
    assert search.best.perf == kernel.perf == 5.0


@pytest.mark.parametrize("collapse", [True, False])
def test_compare_times_two_configs_of_one_kernel_once(collapse: bool) -> None:
    """``compare`` (the differential-evolution searches' replacement rule)
    re-times a pair near the best.  A child that is its parent's kernel
    under another config takes no timing where aliases are dropped: the two
    are equal, and the parent stays."""
    search = _holding_search(collapse=collapse)
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 1.5)  # type: ignore[assignment]
    search.best_perf_so_far = 10.0
    parent = _member(10.0, 1)
    child = _alias(parent, 2)
    other = _member(10.5, 3)
    timed: list[list[PopulationMember]] = []

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        if len(members) < 2:
            return
        timed.append(list(members))
        for index, member in enumerate(members):
            # noise: the second of a pair reads lower
            member.perfs.append(member.perf * (1.0 - 0.01 * index))

    with patch.object(search, "rebenchmark", side_effect=rebenchmark):
        same_kernel = search.compare(child, parent)
        different = search.compare(other, parent)

    assert different == 1
    if collapse:
        assert timed == [[other, parent]]
        assert same_kernel == 0
        assert child.perfs == [10.0]
    else:
        # every alias is a candidate of its own: timed against its parent
        assert timed == [[child, parent], [other, parent]]
        assert same_kernel == 1


def test_compare_of_one_kernel_is_equal_whatever_its_configs_read() -> None:
    """A differential-evolution population keeps its aliases, and ``compare``
    re-times only the pair it is given: the parent was re-timed against
    another member (12.0) while a child that repeats its code still carries
    the reading it was settled with (10.0).  The two are one kernel, so they
    are equal and the parent stays, in either order, and so are two aliases
    of one kernel whose holder is a third member."""
    search = _holding_search(collapse=True)
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 1.5)  # type: ignore[assignment]
    search.best_perf_so_far = 10.0
    search.rebenchmark = Mock()  # type: ignore[method-assign]
    parent = _member(10.0, 1)
    child = _alias(parent, 2)
    sibling = _alias(parent, 3)
    parent.perfs.append(12.0)
    sibling.perfs.append(11.0)
    assert child.perf < parent.perf

    assert search.compare(child, parent) == 0
    assert search.compare(parent, child) == 0
    search.population = [parent]
    assert search.compare(child, sibling) == 0
    search.rebenchmark.assert_not_called()


def test_compare_reads_a_pending_alias_as_its_kernel_reads_now() -> None:
    """A differential-evolution generation that benchmarks its candidates
    first and compares them afterwards (``immediate_update=False``) settles
    every candidate with the reading its kernel has then.  An earlier
    comparison of the batch re-times a kernel (10 -> 20); a later candidate
    that repeats that kernel's code is no member of the population yet, so
    the re-timing did not reach it and it still reads 10.  ``compare`` reads
    it as its kernel reads now: it does not replace a parent that reads 12
    for a reading its kernel no longer has."""
    search = _holding_search(collapse=True)
    # nothing is near enough to the best to be re-timed
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 0.9)  # type: ignore[assignment]
    search.best_perf_so_far = 10.0
    search.rebenchmark = Mock()  # type: ignore[method-assign]
    kernel = _kernel(search, 10.0, 1)
    candidate = _alias(kernel, 2)  # settled before its kernel was re-timed
    parent = _kernel(search, 12.0, 3)
    search.population = [kernel, parent]
    kernel.perfs.append(20.0)

    assert search.compare(candidate, parent) == 1
    assert candidate.perfs == [10.0, 20.0]
    # ... and in the other order
    stale = _alias(kernel, 4)
    stale.perfs[-1] = 10.0
    assert search.compare(parent, stale) == -1
    search.rebenchmark.assert_not_called()


@pytest.mark.parametrize("collapse", [True, False])
def test_one_member_per_kernel_keeps_the_config_that_holds_it(collapse: bool) -> None:
    kernel = _member(10.0, 1)
    ahead = _alias(kernel, 2)
    behind = _alias(kernel, 3)
    other = _member(10.5, 4)
    lone = _member(11.0, 5, "deduplicated")  # its kernel is in no collection
    lone_again = _alias(lone, 6)
    search = _holding_search(collapse=collapse)
    members = [ahead, kernel, behind, other, lone, lone_again]
    search.population = members

    kept = search._one_member_per_kernel(members)

    assert kept == ([kernel, other, lone] if collapse else members)


@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("search_type", [PatternSearch, LFBOTreeSearch])
def test_no_two_paths_start_from_one_kernel(
    search_type: type[PatternSearch], collapse: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seed and the default config differ in a setting the code does not
    depend on: after the verification the alias reads what its kernel reads
    and sorts beside it.  Each of the two copies starts from a kernel of its
    own: a path from the alias would generate the first path's neighborhood
    again, every neighbor a repeat."""
    default = _member(10.0, 1)
    seed = _alias(default, 2)
    third = _member(10.5, 3)
    search = _holding_search(collapse=collapse, search_type=search_type)
    search.initial_population_strategy = InitialPopulationStrategy.FROM_RANDOM
    search.copies = 2
    search.max_generations = 1
    search.similarity_penalty = 1.0  # type: ignore[attr-defined]
    search.compile_timeout_lower_bound = 0.0
    search.compile_timeout_quantile = 0.0
    search.log = Mock()
    search.log.autotune_tracing.return_value = nullcontext()
    search.kernel = Mock(env=SimpleNamespace(process_group_name=None))
    search.config_gen = Mock(encode_config=lambda flat: flat)
    search._autotune_metrics = AutotuneMetrics()
    members = {m.flat_values: m for m in (seed, default, third)}
    starts: list[PopulationMember] = []

    def path(*args: object, **kwargs: object) -> Iterator[list[PopulationMember]]:
        starts.append(next(arg for arg in args if isinstance(arg, PopulationMember)))
        return iter(())

    stubs = {
        "_generate_initial_population_flat": Mock(return_value=[*members]),
        "make_unbenchmarked": Mock(side_effect=members.get),
        "benchmark_initial_population": Mock(),
        "_random_fallback_population_target": Mock(return_value=None),
        "set_adaptive_compile_timeout": Mock(),
        "capture_compiler_seed_members": Mock(),
        "rebenchmark_population": Mock(),
        "_pattern_search_from": Mock(side_effect=path),
        "_pruned_pattern_search_from": Mock(side_effect=path),
        "_budgeted_range": lambda *args: iter(range(*args)),
        "_finalize": Mock(return_value=default.config),
        # LFBO only:
        "_append_training_sample": Mock(),
        "_fit_surrogate": Mock(),
        "_run_flash_structural_qualification": Mock(return_value=0),
        "_autotune_budget_exceeded_across_ranks": Mock(return_value=False),
        "_polish_descent": Mock(),
    }
    for name, stub in stubs.items():
        setattr(search, name, stub)
    monkeypatch.setattr(
        "helion.autotuner.surrogate_pattern_search.check_population_consistency", Mock()
    )

    search._autotune()

    assert starts == ([default, third] if collapse else [seed, default])


@pytest.mark.parametrize("collapse", [True, False])
def test_an_alias_trains_the_surrogate_with_its_kernels_reading(collapse: bool) -> None:
    """A generation drops its aliases from the population, so no re-timing
    reaches them, but the surrogate keeps their rows.  The row of an alias
    takes the reading of the member that holds its kernel: one kernel does
    not train the surrogate with a label of each verification."""
    search = cast(
        "LFBOTreeSearch", _holding_search(collapse=collapse, search_type=LFBOTreeSearch)
    )
    search._final_rebenchmark_top_k = lambda: 8  # type: ignore[method-assign]
    kernel = _kernel(search, 16.4, 1)
    alias = _alias(kernel, 2)
    search.train_configs = None
    search.train_y = [16.4, 16.4, 20.0]
    search._train_members = [kernel, alias, None]
    kernel.perfs.append(14.3)  # a verification since; the alias is no member

    search._sync_training_labels()

    assert search.train_y == [14.3, 14.3 if collapse else 16.4, 20.0]


@pytest.mark.parametrize("in_population", [True, False])
def test_a_repaired_failure_trains_the_surrogate_with_its_kernels_reading(
    in_population: bool,
) -> None:
    """A config fails (a timeout) and its row trains the surrogate as a
    failure.  A later config with the same generated source is timed, which
    repairs the failed config: its code works and reads what that kernel
    reads.  The row follows, also when the failed member left the population
    generations ago (the surrogate's rows are all that still hold it)."""
    search = cast(
        "LFBOTreeSearch", _pinning_search(collapse=True, search_type=LFBOTreeSearch)
    )
    search._compiler_seed_members = []
    search.train_configs = None
    failed = _member(float("inf"), 2, "timeout")
    search.population = [failed] if in_population else []
    search.train_y = [float("inf"), float("inf"), float("inf")]
    other_failure = _member(float("inf"), 4, "error")
    search._train_members = [failed, other_failure, None]
    kernel = _member(None, 3)
    result = SimpleNamespace(
        config=kernel.config, perf=9.0, fn=kernel.fn, status="ok", compile_time=1.0
    )
    repairs = {
        failed.config: SimpleNamespace(
            config=failed.config,
            perf=9.0,
            fn=kernel.fn,
            status="deduplicated",
            compile_time=None,
        )
    }
    search.benchmark_provider = _provider(  # type: ignore[assignment]
        take_effective_source_repairs=lambda: repairs
    )
    with (
        patch.object(search, "benchmark_batch", return_value=[result]),
        patch.object(search, "_final_rebenchmark_top_k", return_value=8),
    ):
        search.benchmark_population([kernel])
    kernel.perfs.append(8.0)  # a verification since

    search._sync_training_labels()

    assert (failed.status, failed.fn) == ("deduplicated", kernel.fn)
    # The repaired row has its kernel's reading; a config that failed and
    # was not repaired, and a seeded row without a member, stay as they are.
    assert search.train_y == [8.0, float("inf"), float("inf")]
    # The repaired config is an alias: no entry of its own in the history.
    assert {config.num_warps for config in search._benchmarked_members} == {3}


@pytest.mark.parametrize("traces", [False, True], ids=["events", "trace"])
@pytest.mark.parametrize("search_type", [PatternSearch, LFBOTreeSearch])
def test_a_search_keeps_one_holder_and_one_reading_per_kernel(
    search_type: type[PatternSearch], traces: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole search over a stand-in space, with the real generation loop,
    path generators, polish descent, settling and re-timing.  A config is
    ``(code, dead)`` and its generated code depends on ``code`` alone, so
    two thirds of the space repeat earlier code; every timing reads a
    kernel a little differently.  Whatever the search does:

    - a re-timing times a kernel at most once;
    - after every batch and every re-timing, each member of the population
      has the reading of the member that holds its kernel, and so has each
      row the surrogate trains on;
    - the final selection's history holds a kernel once;
    - no two paths start from one kernel.

    On the trace timer (kernels of 10-16 us, which CUDA events read 4.6 us
    longer; the surrogate also starts with rows an earlier stage read with
    events) the search settles on the trace after its initial population,
    and from then on nothing it compares is an event reading: no member of
    the population, no alias settled later with the provider's record of
    its kernel, no row the surrogate trains on.  That includes the fastest
    kernel of the space, which is in the initial population and whose
    traced windows give no reading there: it leaves the population instead
    of keeping its event reading, and the search times it on the trace when
    a path reaches its code again.
    """
    monkeypatch.delenv("HELION_AUTOTUNE_L2_FLUSH", raising=False)
    monkeypatch.delenv("HELION_BENCHMARK_CUDAGRAPH", raising=False)
    noise = random.Random(0)
    fns: dict[int, Callable[[], None]] = {}
    first_readings: dict[int, float] = {}
    members: dict[tuple[int, int], PopulationMember] = {}
    # the member each kernel was timed under: the one that holds it
    timed_under: dict[int, PopulationMember] = {}
    provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
    provider._benchmark_worker = Mock()
    provider.settles_source_aliases = lambda: True  # type: ignore[method-assign]
    provider.take_effective_source_repairs = list  # type: ignore[method-assign]
    # the provider's record of a kernel's reading settles its later aliases
    provider.refresh_source_reading = lambda fn, perf: first_readings.update(  # type: ignore[method-assign]
        {code_of(fn): perf}
    )

    def forget(fn: object) -> None:
        # (a config the search comes back to is a new member, as
        # ``make_unbenchmarked`` makes one)
        for flat in [flat for flat, member in members.items() if member.fn is fn]:
            del members[flat]
        code = code_of(fn)
        del fns[code], first_readings[code], timed_under[code]

    provider.forget_source_reading = forget  # type: ignore[method-assign]
    event_readings: set[float] = set()
    # The first member that holds the fastest kernel (code 6), in a search
    # that moves to the trace: its traced windows give no reading.
    unreadable: list[PopulationMember] = []

    def code_of(fn: object) -> int:
        return next(code for code, held in fns.items() if held is fn)

    def reading(fn: object) -> float:
        kernel_ms = (10.0 + abs(code_of(fn) - 6)) / 1000 * noise.uniform(0.97, 1.03)
        if provider.trace_search_candidates:
            return kernel_ms
        event_readings.add(kernel_ms + 0.0046)
        return kernel_ms + 0.0046

    def make(flat: tuple[int, int]) -> PopulationMember:
        if flat not in members:
            config = helion.Config(block_sizes=[flat[0]], num_warps=flat[1])
            members[flat] = PopulationMember(lambda: None, [], flat, config)
        return members[flat]

    def neighbors(base: tuple[int, int]) -> list[tuple[int, int]]:
        code, dead = base
        steps = [(code - 1, dead), (code + 1, dead), (code, dead - 1), (code, dead + 1)]
        return [(c, d) for c, d in steps if 0 <= c < 12 and 0 <= d < 3]

    def benchmark_batch(configs: list[helion.Config], **kwargs: object) -> list[object]:
        results = []
        for config in configs:
            code = config.block_sizes[0]
            alias = code in fns
            if not alias:
                fns[code] = lambda: None
                timed_under[code] = members[code, config.num_warps]
                if code == 6 and traces and not provider.trace_search_candidates:
                    unreadable.append(timed_under[code])
                first_readings[code] = reading(fns[code])
                search.best_perf_so_far = min(
                    search.best_perf_so_far, first_readings[code]
                )
            results.append(
                SimpleNamespace(
                    config=config,
                    perf=first_readings[code],
                    fn=fns[code],
                    status="deduplicated" if alias else "ok",
                    compile_time=None if alias else 1.0,
                )
            )
        return results

    search = cast(
        "PatternSearch", _holding_search(collapse=True, search_type=search_type)
    )

    # set once the search has chosen its timer and moved its readings
    settled: list[bool] = []

    def consistent() -> None:
        for member in search.population:
            if member.perfs:
                assert member.perf == timed_under[code_of(member.fn)].perf, member
                if search.traces_candidates and settled:
                    assert member.perf not in event_readings, member
        history = [*search._benchmarked_members.values()]
        assert len({id(member.fn) for member in history}) == len(history)

    def rebenchmark(timed: list[PopulationMember], **kwargs: object) -> None:
        # (as the real one: a single member is re-timed only on request)
        if len(timed) < (1 if kwargs.get("allow_single") else 2):
            return
        assert len({id(member.fn) for member in timed}) == len(timed)
        assert all(member is timed_under[code_of(member.fn)] for member in timed)
        for member in timed:
            if any(member is unread for unread in unreadable):
                continue
            member.perfs.append(reading(member.fn))
            search.best_perf_so_far = min(search.best_perf_so_far, member.perf)
        search._refresh_benchmarked_members_after_rebenchmark(timed)

    def checked(method: Callable[..., object]) -> Callable[..., object]:
        def run(*args: object, **kwargs: object) -> object:
            result = method(*args, **kwargs)
            consistent()
            return result

        return run

    starts: list[PopulationMember] = []

    def recording(method: Callable[..., object]) -> Callable[..., object]:
        def run(*args: object, **kwargs: object) -> object:
            starts.append(
                next(arg for arg in args if isinstance(arg, PopulationMember))
            )
            return method(*args, **kwargs)

        return run

    def fit_surrogate() -> None:
        search._sync_training_labels()  # type: ignore[attr-defined]
        rows = zip(search._train_members, search.train_y, strict=True)  # type: ignore[attr-defined]
        for member, label in rows:
            if member is not None:
                assert label == timed_under[code_of(member.fn)].perf
            if search.traces_candidates:
                assert label not in event_readings, member

    search.initial_population_strategy = InitialPopulationStrategy.FROM_RANDOM
    search.copies = 3
    search.max_generations = 4
    search.min_improvement_delta = 0.001
    search.compile_timeout_lower_bound = 0.0
    search.compile_timeout_quantile = 0.0
    search.settings = SimpleNamespace(  # type: ignore[assignment]
        get_rebenchmark_threshold=lambda: 1.5,
        autotune_budget_seconds=None,
        autotune_benchmark_fn=None,
    )
    search.short_kernel_below_us = 64.0 if traces else None
    search._kernel_timer_usable = lambda: True  # type: ignore[method-assign]
    search.best_perf_so_far = float("inf")
    search.log = Mock()
    search.log.autotune_tracing.return_value = nullcontext()
    search.kernel = Mock(env=SimpleNamespace(process_group_name=None))
    search.config_gen = Mock(
        encode_config=lambda flat: flat,
        flatten=lambda config: (
            config.block_sizes[0],
            config.num_warps,
        ),
    )
    search._autotune_metrics = AutotuneMetrics()
    search._benchmarking_initial_population = False
    search.benchmark_provider = provider
    # LFBO only:
    search.similarity_penalty = 1.0  # type: ignore[attr-defined]
    search.patience = 0  # type: ignore[attr-defined]
    search.frac_selected = 1.0  # type: ignore[attr-defined]
    search.polish_rounds = 4  # type: ignore[attr-defined]
    # (rows of an earlier stage, read with CUDA events: ``seed_training_data``)
    event_readings.update({0.0171, 0.0182})
    search.train_x = [(11, 0), (10, 0)]  # type: ignore[attr-defined]
    search.train_y = [0.0171, 0.0182]  # type: ignore[attr-defined]
    search._train_members = [None, None]  # type: ignore[attr-defined]
    search.train_configs = None  # type: ignore[attr-defined]
    stubs = {
        # the seed (2, 0), the default (2, 1) that repeats its code, others
        "_generate_initial_population_flat": lambda: [
            (2, 0),
            (2, 1),
            (9, 0),
            (2, 2),
            (6, 0),
        ],
        "make_unbenchmarked": make,
        "_generate_neighbors": lambda base, **kwargs: neighbors(base),
        "benchmark_batch": benchmark_batch,
        "benchmark_initial_population": lambda population, **kwargs: (
            search.benchmark_population(population),
            search._settle_candidate_timer(population, kwargs["visited"]),
            settled.append(True),
            consistent(),
        ),
        "benchmark_population": checked(search.benchmark_population),
        "rebenchmark": rebenchmark,
        "_rebenchmark_kernels": checked(search._rebenchmark_kernels),
        "_final_rebenchmark_top_k": lambda: 8,
        "_random_fallback_population_target": lambda: None,
        "set_adaptive_compile_timeout": Mock(),
        "capture_compiler_seed_members": Mock(),
        "_budgeted_range": lambda *args: iter(range(*args)),
        "set_generation": Mock(),
        "format_performance": lambda perf: f"{perf:.4f}",
        "_finalize": lambda: search.best.config,
        "_pattern_search_from": recording(search._pattern_search_from),
        # LFBO only:
        "_fit_surrogate": fit_surrogate,
        "_surrogate_select": lambda candidates, n: candidates,
        "_run_flash_structural_qualification": Mock(return_value=0),
        "_autotune_budget_exceeded_across_ranks": Mock(return_value=False),
        "_path_exhausts_generation_budget": Mock(return_value=False),
    }
    if search_type is LFBOTreeSearch:
        stubs["_pruned_pattern_search_from"] = recording(
            search._pruned_pattern_search_from  # type: ignore[attr-defined]
        )
    for name, stub in stubs.items():
        setattr(search, name, stub)
    # (the polish descent asks the class for the whole neighborhood)
    monkeypatch.setattr(
        PatternSearch, "_generate_neighbors", lambda self, base: neighbors(base)
    )
    monkeypatch.setattr(
        "helion.autotuner.surrogate_pattern_search.check_population_consistency", Mock()
    )

    search._autotune()

    # One path per kernel: the seed and the default are one kernel, and the
    # kernel the trace could not read starts none.
    assert sorted(start.flat_values for start in starts) == (
        [(2, 0), (9, 0)] if traces else [(2, 0), (6, 0), (9, 0)]
    )
    assert search.traces_candidates is traces
    if traces:
        # It left the population with its event reading and was timed again,
        # on the trace, under the config a path reached its code with.
        (unread,) = unreadable
        assert len(unread.perfs) == 1
        assert unread not in search.population
        assert timed_under[6] is not unread
        assert timed_under[6].perf not in event_readings
    if search_type is LFBOTreeSearch:
        seeded = search._train_members.count(None)  # type: ignore[attr-defined]
        assert seeded == (0 if traces else 2)
    # The search timed 12 kernels at most and met repeats of them.
    assert len(members) > len(fns) > 4


@pytest.mark.parametrize("collapse", [True, False])
def test_llm_guided_results_follow_the_alias_rules(collapse: bool) -> None:
    """The LLM-guided search builds its members from results itself.  They
    take the step every benchmarked member takes
    (``_settle_benchmarked_members``): an alias has its kernel's reading
    and no entry in the final selection's history, and a pinned one passes
    its pin on."""
    search = _holding_search(collapse=collapse, search_type=LLMGuidedSearch)
    search.config_gen = SimpleNamespace(flatten=lambda config: [config.num_warps])  # type: ignore[assignment]
    search.configs_per_round = 8
    search._latest_results_by_config_key = {}
    search._config_key = lambda config: repr(config)  # type: ignore[method-assign]
    search._final_rebenchmark_top_k = lambda: 8  # type: ignore[method-assign]
    kernel = _kernel(search, 10.0, 1)
    kernel.perfs.append(8.0)  # re-timed since the provider recorded it
    search.population = [kernel]
    seed = helion.Config(num_warps=2)
    search._pinned_finalist_configs.add(seed)
    results = [
        SimpleNamespace(
            config=seed,
            perf=10.0,
            fn=kernel.fn,
            status="deduplicated",
            compile_time=None,
        ),
        SimpleNamespace(
            config=helion.Config(num_warps=3),
            perf=9.0,
            fn=lambda: None,
            status="ok",
            compile_time=1.0,
        ),
    ]

    search._ingest_results(results)  # type: ignore[arg-type]

    alias, fresh = search.population[1:]
    assert fresh.perf == 9.0
    history = {config.num_warps for config in search._benchmarked_members}
    pins = {config.num_warps for config in search._pinned_finalist_members}
    if collapse:
        assert alias.perf == 8.0
        assert history == {1, 3}
        assert pins == {1} and kernel.config in search._pinned_finalist_configs
    else:
        assert alias.perf == 10.0
        assert history == {1, 2, 3}
        assert pins == {2}


@pytest.mark.parametrize("filtered", [False, True])
def test_finishing_round_takes_dead_resets_without_a_timing(filtered: bool) -> None:
    """``run_finishing_phase`` resets settings to their defaults one at a
    time, then all the resets that kept the performance at once.  A reset
    the generated code does not depend on is the incumbent's kernel again:
    the kernel is timed once in the round, such a reset takes its reading
    and counts as one that kept the performance, and the combined reset of
    two of them takes no timing either."""
    search = _holding_search(collapse=True)
    search.args = ()
    search.log = Mock()
    search._budgeted_range = lambda *args: iter(range(*args))  # type: ignore[method-assign]
    search._autotune_metrics = SimpleNamespace(num_generations=3)  # type: ignore[assignment]
    search.set_generation = Mock()  # type: ignore[method-assign]

    def config(flat: list[int]) -> helion.Config:
        return helion.Config(
            block_sizes=[flat[0]], num_warps=flat[1], num_stages=flat[2]
        )

    current = PopulationMember(
        lambda: None, [10.0], [2, 5, 7], config([2, 5, 7]), status="ok"
    )

    def make(flat: list[int]) -> PopulationMember:
        return PopulationMember(lambda: None, [], list(flat), config(flat))

    def benchmark(members: list[PopulationMember], desc: str = "") -> None:
        for member in members:
            if filtered and (
                member.flat_values[0] == 1 or member.flat_values == [2, 4, 6]
            ):
                # The filter can reject either a single or a combined reset.
                member.status = "filtered"
                member.perfs.append(float("inf"))
            elif member.flat_values[0] == 2:
                # num_warps and num_stages are dead: the incumbent's kernel
                member.perfs.append(current.perf)
                member.status = "deduplicated"
                member.fn = current.fn
            else:
                member.perfs.append(12.0)
                member.status = "ok"

    timed: list[list[list[int]]] = []

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        assert all(m.status != "filtered" for m in members)
        if len(members) < 2:
            return
        timed.append([list(member.flat_values) for member in members])
        for member in members:
            member.perfs.append(member.perf * 1.01)

    search.config_gen = SimpleNamespace(  # type: ignore[assignment]
        default_flat=lambda: [1, 4, 6],
        flatten=lambda config: [
            config.block_sizes[0],
            config.num_warps,
            config.num_stages,
        ],
    )
    search.make_unbenchmarked = make  # type: ignore[method-assign]
    search.benchmark_population = benchmark  # type: ignore[method-assign]
    search.rebenchmark = rebenchmark  # type: ignore[method-assign]
    with patch.object(helion.Config, "minimize", lambda self, spec: self):
        result = search.run_finishing_phase(current, 1)

    # one timing of the incumbent's kernel beside the reset that is other code
    if filtered:
        assert timed == []
        assert result.flat_values == [2, 4, 7]
        assert result.perf == 10.0
    else:
        assert timed == [[[2, 5, 7], [1, 5, 7]]]
        assert result.flat_values == [2, 4, 6]
        assert result.perfs == [10.0 * 1.01]


# --- The config a search that drops aliases returns --------------------------
#
# Such a search times a kernel under the first config that produced its
# source.  After the selection the backend may propose simpler configs of the
# same kernel (``Backend.simplified_selected_config``); the search takes one
# that passes its config filters and renders to the selection's source.


def _measured(perf: float, num_warps: int, source: str | None) -> PopulationMember:
    """The member a search measured: a kernel whose generated source the
    stand-in backends hash to ``source``."""
    member = _member(perf, num_warps)
    member.fn = SimpleNamespace(source_hash=source)  # type: ignore[assignment]
    return member


def _selection_search(
    *,
    collapse: bool = True,
    hashes: dict[int, str | None],
    simplified: helion.Config,
) -> tuple[PopulationBasedSearch, Mock]:
    """``_harness_selection_search`` for a test that hands the search its
    measured member itself (``_measured``) and watches the backend's hook,
    which proposes ``simplified`` for any selection; returns the search and
    the hook."""
    search, _compile_config = _harness_selection_search(
        None, proposals=[simplified], hashes=hashes, collapse=collapse
    )
    search.log = Mock(trace_enabled=False)
    search.config_gen = SimpleNamespace(flatten=lambda config: (config.num_warps,))  # type: ignore[assignment]
    return search, search.config_spec.backend.simplified_selected_config


def test_search_returns_a_simpler_config_of_the_selected_source() -> None:
    selected = _measured(5.0, 1, "a")
    selected.compile_time = 1.5
    simpler = helion.Config(num_warps=2)
    search, _hook = _selection_search(hashes={2: "a"}, simplified=simpler)
    search._selected_member = selected

    assert search._simplified_selected_config(selected.config) is simpler
    # One render: the proposal's.  The selection is the kernel that was
    # measured, not a second render of its config.
    assert search.kernel.compile_config.call_count == 1  # type: ignore[attr-defined]
    # The returned config is linked to the kernel that was measured: the
    # member is the selected one under the returned config.
    linked = search._selected_member
    assert linked is not selected
    assert linked == dataclasses.replace(selected, config=simpler, flat_values=(2,))
    assert linked.perfs is not selected.perfs

    # Without a selected member the benchmarked history gives the kernel.
    search, _hook = _selection_search(hashes={2: "a"}, simplified=simpler)
    search._benchmarked_members = SimpleNamespace(get=lambda config: selected)  # type: ignore[assignment]
    assert search._simplified_selected_config(selected.config) is simpler
    assert search._selected_member.fn is selected.fn

    # A selection the search holds no measured kernel for stays as it is.
    search, hook = _selection_search(hashes={2: "a"}, simplified=simpler)
    assert search._simplified_selected_config(selected.config) is selected.config
    hook.assert_not_called()


@pytest.mark.parametrize("other", ["b", None])
def test_search_keeps_the_selection_when_the_simpler_config_is_other_code(
    other: str | None,
) -> None:
    selected = _measured(5.0, 1, "a")
    search, hook = _selection_search(
        hashes={2: other}, simplified=helion.Config(num_warps=2)
    )
    search._selected_member = selected

    # Another source, or a render without a source hash, is not the kernel.
    assert search._simplified_selected_config(selected.config) is selected.config
    assert hook.call_count == 1
    assert search._selected_member is selected
    search.log.assert_not_called()  # type: ignore[attr-defined]

    # Nor can anything stand for a measured kernel without a source hash.
    search._selected_member = _measured(5.0, 1, None)
    assert search._simplified_selected_config(selected.config) is selected.config
    assert hook.call_count == 1


def test_final_selection_record_names_the_returned_and_the_measured_config() -> None:
    """The final selection's record is written before the selection is
    simplified.  ``selected_config_id`` names the config the search returns,
    as it does for a search that returns its selection, and
    ``measured_config_id`` the config the kernel was timed under, which is
    the one the record's rows are keyed by."""
    selected = _measured(5.0, 1, "a")
    simpler = helion.Config(num_warps=2)
    measured_id = canonical_config_id(selected.config)

    def record() -> dict[str, object]:
        return {"selected_config_id": measured_id, "rows": [{"config_id": measured_id}]}

    search, _hook = _selection_search(hashes={2: "a"}, simplified=simpler)
    search._selected_member = selected
    search._autotune_metrics.final_selection = record()
    assert search._simplified_selected_config(selected.config) is simpler
    assert search._autotune_metrics.final_selection == {
        **record(),
        "selected_config_id": canonical_config_id(simpler),
        "measured_config_id": measured_id,
    }

    # A selection that stays as it is leaves the record as it was.
    search, _hook = _selection_search(hashes={2: "b"}, simplified=simpler)
    search._selected_member = selected
    search._autotune_metrics.final_selection = record()
    assert search._simplified_selected_config(selected.config) is selected.config
    assert search._autotune_metrics.final_selection == record()


def test_a_run_without_a_final_selection_record_computes_no_config_ids() -> None:
    """A search without a final-selection record has no ids to update, so the
    step does not compute any: a config whose canonical id cannot be
    computed (a custom tunable whose value is a dict with tuple keys) is
    simplified like any other instead of failing a search that succeeded."""
    selected = _measured(5.0, 1, "a")
    selected.config.config["custom"] = {(1, 2): 3}
    simpler = helion.Config(num_warps=2)
    with pytest.raises(TypeError):
        canonical_config_id(selected.config)
    search, _hook = _selection_search(hashes={2: "a"}, simplified=simpler)
    search._selected_member = selected
    assert search._autotune_metrics.final_selection is None

    assert search._simplified_selected_config(selected.config) is simpler


@pytest.mark.parametrize("simplifies", [True, False, "minimized"])
def test_trace_selected_event_names_the_returned_and_the_measured_config(
    simplifies: bool | str, tmp_path: Path
) -> None:
    """The trace's trial rows are keyed by the configs that were timed.  Its
    "selected" event names the config the search returns; where that is a
    simpler config of the measured kernel, which no trial row carries, the
    event also names the measured config, so the event still joins a trial
    row.  The measured config is the one the search timed the kernel under,
    also where its selection is itself a config that was never timed (the
    finishing phase ends on a minimized config of the kernel)."""
    selected = helion.Config(num_warps=1)
    simpler = helion.Config(num_warps=2)
    minimized = helion.Config(num_warps=5)
    settings = Settings(
        autotune_log_level=logging.CRITICAL,
        autotune_log=str(tmp_path / "run"),
        autotune_log_details=True,
    )
    search, _compile_config = _harness_selection_search(
        selected,
        proposals=[simpler],
        hashes={1: "a", 2: "a" if simplifies else "b", 5: "a"},
    )
    search.log = AutotuningLogger(settings)
    search.benchmark_provider = Mock()
    timed = search._selected_member
    assert timed is not None
    if simplifies == "minimized":
        # The search timed the kernel under ``selected`` and ends on a
        # minimized config of it, which holds the same compiled function.
        search._kernels[id(timed.fn)] = timed
        search._selected_member = dataclasses.replace(timed, config=minimized)

    def run_search() -> helion.Config:
        config_id = search.log.register_config(selected)
        assert config_id is not None
        search.log.record_autotune_entry(
            AutotuneLogEntry(0, "ok", 1.0, None, config_id, selected)
        )
        return selected

    def run_and_end_on_the_minimized_config() -> helion.Config:
        run_search()
        return minimized

    with (
        patch.object(search, "_prepare"),
        patch.object(
            search,
            "_autotune",
            side_effect=(
                run_and_end_on_the_minimized_config
                if simplifies == "minimized"
                else run_search
            ),
        ),
        patch.object(search, "_finalize_autotune_metrics"),
    ):
        returned = search.autotune()

    rows = [
        json.loads(line)
        for line in (tmp_path / "run.trace.jsonl").read_text().splitlines()
    ]
    (trial,) = [row for row in rows if row["event"] == "trial"]
    (event,) = [row for row in rows if row["event"] == "selected"]
    assert trial["config_id"] == canonical_config_id(selected)
    if simplifies:
        assert returned is simpler
        assert event["config_id"] == canonical_config_id(simpler)
        assert event["measured_config_id"] == trial["config_id"]
    else:
        assert returned is selected
        assert event["config_id"] == trial["config_id"]
        assert "measured_config_id" not in event


def test_search_takes_only_a_config_it_was_asked_about() -> None:
    """The returned config is the measured kernel because the search
    rendered it.  A backend that answers with a config it did not ask about
    (one composed from accepted parts, say) gets the selection back."""
    selected = _measured(5.0, 1, "a")
    asked = helion.Config(num_warps=2)
    unasked = helion.Config(num_warps=3)
    search, hook = _selection_search(hashes={2: "a", 3: "a"}, simplified=asked)
    hook.side_effect = lambda config_spec, config, same_source: (
        unasked if same_source(asked) else config
    )
    search._selected_member = selected

    assert search._simplified_selected_config(selected.config) is selected.config
    assert search._selected_member is selected
    (warning,) = search.log.warning.call_args_list  # type: ignore[attr-defined]
    assert "without asking" in warning.args[0]


@pytest.mark.parametrize(
    "condition",
    ["no_collapse", "overrides", "multi_shape", "distributed", "handoff", "seed_stage"],
)
def test_search_does_not_simplify_outside_a_plain_collapsing_search(
    condition: str,
) -> None:
    """One render does not speak for every shape of a multi-shape search or
    for every rank of a distributed one: their providers report no aliases,
    so the search drops none and does not simplify what it returns.  Nor
    does a search inside ``find_handoff``: its session confirms the configs
    that were measured, and a returned config no measurement carries would
    be confirmed as one more finalist of the same kernel.  And a search
    whose config only seeds another search (the LLM stage of the LLM-seeded
    hybrid) spends no renders on a config the next stage times again."""
    selected = _measured(5.0, 1, "a")
    search, hook = _selection_search(
        collapse=condition != "no_collapse",
        hashes={2: "a"},
        simplified=helion.Config(num_warps=2),
    )
    search._selected_member = selected
    if condition == "overrides":
        search.settings.autotune_config_overrides = {"num_warps": 1}
    if condition == "seed_stage":
        search._simplifies_selected_config = False
    if condition == "multi_shape":
        search.benchmark_provider = MultiShapeBenchmarkProvider.__new__(
            MultiShapeBenchmarkProvider
        )
    if condition == "distributed":
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.config_spec = SimpleNamespace(  # type: ignore[assignment]
            backend=SimpleNamespace(
                should_deduplicate_generated_sources=lambda config_spec: True
            )
        )
        search.benchmark_provider = provider

    session = _active_handoff.set(
        cast("_HandoffSession", object()) if condition == "handoff" else None
    )
    try:
        with patch(
            "helion.autotuner.benchmark_provider.dist.is_initialized",
            return_value=condition == "distributed",
        ):
            returned = search._simplified_selected_config(selected.config)
    finally:
        _active_handoff.reset(session)
    assert returned is selected.config
    hook.assert_not_called()


def _harness_selection_search(
    selected: helion.Config | None,
    *,
    proposals: list[helion.Config] | None = None,
    hashes: dict[int, str | None] | Callable[[helion.Config], str],
    config_filter: Callable[[helion.Config], helion.Config | None] | None = None,
    viable: Callable[[helion.Config], bool] = lambda config: True,
    collapse: bool = True,
) -> tuple[PopulationBasedSearch, Mock]:
    """A search built on the stand-in kernel of the search harness whose
    backend drops source aliases and proposes ``proposals`` in order for any
    selection (the first that ``same_source`` accepts is returned), or, with
    no ``proposals``, what the CuTe backend proposes; its kernel renders a
    config to the given hash (by ``num_warps``, or as the function says), or
    raises where ``hashes`` has none.  The search holds the member it
    measured ``selected`` under, that config's kernel (with ``None`` the
    test hands it one itself).  The backend's hook is a ``Mock``.  Returns
    the search and the kernel's ``compile_config``, which has rendered
    nothing yet."""

    def render(config: helion.Config, allow_print: bool) -> SimpleNamespace:
        if callable(hashes):
            return SimpleNamespace(source_hash=hashes(config))
        if config.num_warps not in hashes:
            raise RuntimeError(f"cannot render num_warps={config.num_warps}")
        return SimpleNamespace(source_hash=hashes[config.num_warps])

    compile_config = Mock(side_effect=render)
    settings = Settings(
        autotune_log_level=logging.CRITICAL, autotune_config_filter=config_filter
    )
    kernel = mock_kernel(
        settings, compile_config=compile_config, get_cached_path=lambda config: None
    )
    backend = kernel.config_spec.backend
    backend.collapses_generated_source_aliases = lambda config_spec: collapse
    backend.autotune_config_is_viable = lambda config_spec, config: viable(config)
    backend.generated_source_hash = lambda fn: fn.source_hash
    if proposals is None:
        hook = functools.partial(CuteBackend.simplified_selected_config, CuteBackend())
    else:

        def hook(
            config_spec: object,
            config: helion.Config,
            same_source: Callable[[helion.Config], bool],
        ) -> helion.Config:
            return next(
                (proposal for proposal in proposals if same_source(proposal)), config
            )

    backend.simplified_selected_config = Mock(side_effect=hook)
    search = PopulationBasedSearch(cast("_AutotunableKernel", kernel), ())
    search._autotune_metrics = AutotuneMetrics()  # as ``autotune`` sets it
    search.benchmark_provider = _provider()  # type: ignore[assignment]
    search.config_gen = SimpleNamespace(flatten=lambda config: ())  # type: ignore[assignment]
    if selected is not None:
        search._selected_member = PopulationMember(
            render(selected, False), [5.0], (), selected, status="ok"
        )
    return search, compile_config


class _OpaqueList(list[object]):
    """A list subclass: a config value that copies of the config share."""


def _rendered(compile_config: Mock) -> list[int]:
    return [call.args[0].num_warps for call in compile_config.call_args_list]


def _rendered_policies(compile_config: Mock) -> list[list[str]]:
    return [
        call.args[0].config["load_eviction_policies"]
        for call in compile_config.call_args_list
    ]


def _live_slots(*slots: int) -> Callable[[helion.Config], str]:
    """A render whose code depends on the load-eviction policies of the
    given slots only."""
    return lambda config: repr(
        [config.config["load_eviction_policies"][slot] for slot in slots]
    )


@pytest.mark.parametrize(
    "case",
    [
        "passes",
        "rejected",
        "rewritten",
        "rewritten_in_place",
        "opaque_value_edited_in_place",
        "not_viable",
        "second_passes",
    ],
)
def test_a_proposed_config_passes_the_config_filters_before_it_is_compiled(
    case: str,
) -> None:
    """``autotune_config_filter`` runs on every candidate config before it is
    compiled, and the backend's viability check with it.  A config proposed
    in place of the selection is such a candidate: one the filter drops or
    rewrites (into another config, or by editing the one it is given, which
    is a copy: the proposal stays as the backend made it, but for an opaque
    value such as a list subclass, which the copy shares), or the backend
    rules out, is neither rendered nor returned, and the search goes on to
    the next proposal or keeps its selection."""
    opaque = case == "opaque_value_edited_in_place"
    selected = helion.Config(
        num_warps=1, **({"tag": _OpaqueList([1])} if opaque else {})
    )
    simpler = helion.Config(
        num_warps=2, **({"tag": _OpaqueList([1])} if opaque else {})
    )
    second = helion.Config(num_warps=3)
    seen: list[int] = []

    def config_filter(config: helion.Config) -> helion.Config | None:
        seen.append(config.num_warps)
        if config.num_warps == 2 and case in ("rejected", "second_passes"):
            return None
        if config.num_warps == 2 and case == "rewritten":
            return helion.Config(num_warps=4)
        if config.num_warps == 2 and case == "rewritten_in_place":
            config.config["num_warps"] = 4
        if config.num_warps == 2 and opaque:
            # The proposal's own list: the proposal is no longer the config
            # the backend proposed.
            config.config["tag"].append(2)
        return config

    search, compile_config = _harness_selection_search(
        selected,
        proposals=[simpler, second] if case == "second_passes" else [simpler],
        hashes={1: "a", 2: "a", 3: "a", 4: "a"},
        config_filter=config_filter,
        viable=lambda config: not (case == "not_viable" and config.num_warps == 2),
    )

    returned = search._simplified_selected_config(selected)

    assert returned is {"passes": simpler, "second_passes": second}.get(case, selected)
    assert simpler.num_warps == 2
    # The filter saw every proposal the search asked about ...
    assert seen == ([2, 3] if case == "second_passes" else [2])
    # ... and only one that passed it unchanged was compiled.
    assert _rendered(compile_config) == {
        "passes": [2],
        "second_passes": [3],
    }.get(case, [])


def test_a_dropped_proposal_takes_no_trial_row() -> None:
    """A candidate of the search that the config filters drop gets a
    ``"filtered"`` trial row in the trace.  A proposal is rendered after
    the search and is no candidate of it: dropped or taken, it adds no row,
    so the trace's rows stay the search's candidates."""
    selected = helion.Config(num_warps=1)
    dropped = helion.Config(num_warps=2)
    taken = helion.Config(num_warps=3)
    search, _compile_config = _harness_selection_search(
        selected,
        proposals=[dropped, taken],
        hashes={1: "a", 2: "a", 3: "a"},
        config_filter=lambda config: None if config.num_warps == 2 else config,
    )
    search.log = Mock(trace_enabled=True)

    assert search._simplified_selected_config(selected) is taken
    search.log.record_trace_entry.assert_not_called()
    # ... while a candidate of the search that the filter drops gets its row.
    search._apply_config_filter([dropped])
    (entry,), _kwargs = search.log.record_trace_entry.call_args
    assert entry.status == "filtered"


@pytest.mark.parametrize("rewrite", ["in_place", "copy"])
def test_a_filter_that_rewrites_a_proposal_does_not_change_what_is_returned(
    rewrite: str,
) -> None:
    """A config filter forces the first load policy to ``"last"``, by
    editing the config it is given or by returning another one.  The
    selection sets both policies and the code depends on both.  A proposal
    the filter rewrites is not the config that was proposed: it is not
    rendered in the proposal's name, so the search does not return
    ``["", "last"]``, a config that was never rendered and is other code."""

    def config_filter(config: helion.Config) -> helion.Config | None:
        policies = config.config["load_eviction_policies"]
        if rewrite == "copy":
            return helion.Config(load_eviction_policies=["last", *policies[1:]])
        policies[0] = "last"
        return config

    selected = helion.Config(load_eviction_policies=["last", "last"])
    search, compile_config = _harness_selection_search(
        selected, hashes=_live_slots(0, 1), config_filter=config_filter
    )

    returned = search._simplified_selected_config(selected)

    assert returned is selected
    # Rendered: the one proposal the filter left as it was, which is other
    # code.
    assert _rendered_policies(compile_config) == [["last", ""]]


def test_no_render_starts_once_the_budget_is_used_up() -> None:
    """Each render is compile work under ``autotune_budget_seconds``, checked
    before every one of them, as a search checks it before every candidate.
    Three policies of which the code depends on the first: the budget runs
    out after three renders, so the last reset is not tried, and the search
    returns the config it had verified until then."""
    selected = helion.Config(load_eviction_policies=["last", "last", "last"])
    search, compile_config = _harness_selection_search(selected, hashes=_live_slots(0))

    with patch.object(
        search,
        "_autotune_budget_exceeded",
        side_effect=lambda: compile_config.call_count >= 3,
    ) as exceeded:
        returned = search._simplified_selected_config(selected)

    assert _rendered_policies(compile_config) == [
        ["", "", ""],
        ["", "last", "last"],
        ["last", "", "last"],
    ]
    assert returned.config["load_eviction_policies"] == ["last", "", "last"]
    # One check before each render, and one that stopped the fourth.
    assert exceeded.call_count == 4

    # A budget that is used up when the search ends: no render at all.
    search, compile_config = _harness_selection_search(selected, hashes=_live_slots(0))
    with patch.object(search, "_autotune_budget_exceeded", return_value=True):
        assert search._simplified_selected_config(selected) is selected
    compile_config.assert_not_called()


@pytest.mark.parametrize("ignore_errors", [False, True])
def test_a_failed_render_is_no_kernel(ignore_errors: bool) -> None:
    """The proposals are rendered after the search has selected its config.
    One that fails to compile is not the selected kernel, as a search
    candidate that fails to compile is no candidate: that proposal is not
    taken and the next one is still tried.  The failure is logged as a
    candidate's is (a warning; nothing under ``autotune_ignore_errors``),
    and ``autotune`` completes."""
    selected = helion.Config(num_warps=1)
    simpler = helion.Config(num_warps=2)
    later = helion.Config(num_warps=3)
    search, compile_config = _harness_selection_search(
        selected, proposals=[simpler, later], hashes={1: "a", 3: "a"}
    )
    search.settings.autotune_ignore_errors = ignore_errors
    search.log = Mock(trace_enabled=False)

    returned = search._simplified_selected_config(selected)

    # The proposal after the failing one is still tried, and taken.
    assert returned is later
    assert _rendered(compile_config) == [2, 3]
    if ignore_errors:
        search.log.warning.assert_not_called()
        search.log.debug.assert_not_called()
    else:
        (warning,) = search.log.warning.call_args_list
        assert warning.args[0].startswith(
            f"Not taking {simpler} in place of the selected config"
        )
        assert warning.kwargs == {"exc_info": True}

    # The whole autotune: a render that raises does not abort it.
    search, compile_config = _harness_selection_search(
        selected, proposals=[simpler], hashes={1: "a"}
    )
    search.benchmark_provider = Mock()
    search._autotune_metrics = AutotuneMetrics()
    with (
        patch.object(search, "_prepare"),
        patch.object(search, "_autotune", return_value=selected),
        patch.object(search, "_finalize_autotune_metrics"),
    ):
        assert search.autotune() is selected
    assert _rendered(compile_config) == [2]


def test_backends_without_dead_settings_return_the_selected_config() -> None:
    selected = helion.Config(num_warps=1)
    refuse = Mock(side_effect=AssertionError("no render"))
    spec = SimpleNamespace(cute_flash_search_enabled=False)
    # The default hook, and CuTe for a config without a load policy.
    assert Backend.simplified_selected_config(
        CuteBackend(), spec, selected, refuse
    ) is (  # type: ignore[arg-type]
        selected
    )
    assert CuteBackend().simplified_selected_config(spec, selected, refuse) is selected  # type: ignore[arg-type]
    unset = helion.Config(load_eviction_policies=["", ""])
    assert CuteBackend().simplified_selected_config(spec, unset, refuse) is unset  # type: ignore[arg-type]


def _slot_by_slot(
    config: helion.Config, same_source: Callable[[helion.Config], bool]
) -> helion.Config:
    """What CuTe's hook returned before it reset policies in groups: every
    policy reset at once (with the form knobs dropped), else each set slot
    reset in turn, keeping the resets that leave the source as it is, then
    each form knob dropped where the source allows."""
    forms = CUTE_LOAD_HINT_FORM_KEYS
    policies = config.config["load_eviction_policies"]
    assert isinstance(policies, list)
    cleared = helion.Config.from_dict(
        {
            **{key: value for key, value in config.config.items() if key not in forms},
            "load_eviction_policies": [""] * len(policies),
        }
    )
    if same_source(cleared):
        return cleared
    has_forms = any(config.config.get(key) is True for key in forms)
    accepted, live = config, list(policies)
    for index, policy in enumerate(policies):
        trial = [*live]
        trial[index] = ""
        if policy == "" or not (has_forms or any(trial)):
            continue
        candidate = helion.Config.from_dict(
            {**config.config, "load_eviction_policies": trial}
        )
        if same_source(candidate):
            live, accepted = trial, candidate
    for key in forms:
        if accepted.config.get(key) is True:
            candidate = helion.Config.from_dict(
                {name: value for name, value in accepted.config.items() if name != key}
            )
            if same_source(candidate):
                accepted = candidate
    return accepted


def _code_of(live: set[int], form: bool) -> Callable[[helion.Config], str]:
    """A render whose code depends on the policies of the ``live`` slots
    only (each on its own), and with ``form`` on whether the scalar-hint
    form knob is set."""

    def render(config: helion.Config) -> str:
        policies = config.config["load_eviction_policies"]
        assert isinstance(policies, list)
        return repr(
            (
                [policies[slot] for slot in sorted(live)],
                form and config.config.get("cute_scalar_load_hints") is True,
            )
        )

    return render


# n set slots, the live ones among them, whether the selection sets a form
# knob and whether the code depends on it: a few live slots among many,
# dense and alternating live slots (one render per slot, as before), live
# slots that start late, and a selection whose policies are all dead under a
# live form knob.
@pytest.mark.parametrize(
    "n,live,forms,form_live",
    [
        (64, {5, 40}, False, False),
        (64, {0, 1, 2, 63}, True, False),
        (16, set(range(16)), False, False),
        (24, set(range(0, 24, 2)), False, False),
        (48, set(range(30, 48)), True, True),
        (32, set(), True, True),
        (40, set(random.Random(0).sample(range(40), 9)), False, False),
    ],
)
def test_group_resets_keep_what_slot_by_slot_resets_kept(
    n: int, live: set[int], forms: bool, form_live: bool
) -> None:
    """Where every slot acts on the code on its own, the group resets reach
    the config the slot-by-slot resets reached: every dead policy reset,
    every live one and every live form knob kept.  They take no more renders
    than one per slot (plus the cleared config) where live slots are as
    common as dead ones, and fewer where they are rare."""
    selected = helion.Config(
        load_eviction_policies=["last"] * n,
        **({"cute_scalar_load_hints": True} if forms else {}),
    )
    render = _code_of(live, form_live)
    selected_code = render(selected)
    asked: dict[str, int] = {"groups": 0, "slots": 0}

    def same_source(which: str) -> Callable[[helion.Config], bool]:
        def ask(candidate: helion.Config) -> bool:
            asked[which] += 1
            return render(candidate) == selected_code

        return ask

    spec = SimpleNamespace(cute_flash_search_enabled=False)
    grouped = CuteBackend().simplified_selected_config(
        spec,  # type: ignore[arg-type]
        selected,
        same_source("groups"),
    )
    reference = _slot_by_slot(selected, same_source("slots"))

    assert grouped.config == reference.config
    assert render(grouped) == selected_code
    kept = [i for i, p in enumerate(grouped.config["load_eviction_policies"]) if p]  # type: ignore[arg-type]
    assert kept == sorted(live) or (not live and kept == [])
    assert asked["groups"] <= asked["slots"]
    if 0 < len(live) <= n // 8:
        assert asked["groups"] < asked["slots"] // 2


def test_a_few_live_slots_among_many_take_about_k_log_n_over_k_renders() -> None:
    """Three live slots among 512: the search renders the cleared config and
    groups of slots, about k log2(n / k) renders where one per slot took
    513, and returns the selection with only the live policies set."""
    live = {7, 100, 300}
    selected = helion.Config(load_eviction_policies=["last"] * 512)
    search, compile_config = _harness_selection_search(
        selected, hashes=_live_slots(*sorted(live))
    )

    returned = search._simplified_selected_config(selected)

    policies = returned.config["load_eviction_policies"]
    assert [i for i, policy in enumerate(policies) if policy] == sorted(live)  # type: ignore[arg-type]
    # (36 renders: the group size grows from one slot as dead slots are
    # found, so the first live slot costs a few more than log2(n / k).)
    renders = compile_config.call_count
    assert renders <= 1 + 2 * len(live) * math.log2(512 / len(live))
    assert renders < 513 // 10
    # Each render is of a config whose policies the selection set or reset.
    for asked in _rendered_policies(compile_config):
        assert all(policy in ("last", "") for policy in asked)


def _cute_simplification(
    selected: helion.Config,
) -> Callable[[Callable[[helion.Config], bool]], helion.Config]:
    """CuTe's simplification of ``selected``, as a function of the answers
    it is given."""
    return functools.partial(
        CuteBackend().simplified_selected_config,
        SimpleNamespace(cute_flash_search_enabled=False),
        selected,
    )


def _agreeing_tensors(size: int, form: bool = False) -> Callable[[helion.Config], str]:
    """A render in which each run of ``size`` slots is one tensor whose
    policy counts while all of its slots agree, as a hinted 2-byte tensor
    keeps its packets' hint (``record_element_packet_policy``): resetting
    any one slot of a set tensor changes the code."""

    def render(config: helion.Config) -> str:
        policies = config.config["load_eviction_policies"]
        assert isinstance(policies, list)
        tensors = [
            policies[start] if len(set(policies[start : start + size])) == 1 else "?"
            for start in range(0, len(policies), size)
        ]
        return repr((tensors, form and config.config.get("cute_scalar_load_hints")))

    return render


def _gated_slots(pairs: list[tuple[int, int]]) -> Callable[[helion.Config], str]:
    """A render in which the policy of slot ``a`` of each pair counts only
    while slot ``b`` is set."""

    def render(config: helion.Config) -> str:
        policies = config.config["load_eviction_policies"]
        assert isinstance(policies, list)
        return repr(
            [(policies[a] if policies[b] else "", policies[b]) for a, b in pairs]
        )

    return render


def _asked_one_at_a_time(
    selected: helion.Config, render: Callable[[helion.Config], str]
) -> tuple[helion.Config, list[object]]:
    """What CuTe's simplification of ``selected`` returns and the configs it
    asks about, in order, where each answer is a render in turn."""
    code = render(selected)
    asked: list[object] = []

    def same_source(config: helion.Config) -> bool:
        asked.append(_config_key(config))
        return render(config) == code

    return _cute_simplification(selected)(same_source), asked


def _asked_in_waves(
    selected: helion.Config,
    render: Callable[[helion.Config], str],
    *,
    width: int,
    fails: Callable[[helion.Config], bool] = lambda config: False,
) -> tuple[helion.Config, list[object], dict[str, int]]:
    """``_asked_one_at_a_time`` through ``answer_in_waves``: workers render
    a wave at once (``None`` for a render that ``fails``, and for every
    render of a wave the procedure ended before), the questions the
    procedure asks in turn without a worker's answer are rendered here.
    Also returns the waves, the worker renders and the renders here."""
    code = render(selected)
    asked: list[object] = []
    counts = {"waves": 0, "workers": 0, "here": 0}

    def answer(config: helion.Config, rendered: bool | None) -> bool:
        asked.append(_config_key(config))
        if rendered is None:
            counts["here"] += 1
            return render(config) == code
        return rendered

    def render_wave(
        wave: list[helion.Config], meanwhile: Callable[[], bool]
    ) -> list[bool | None]:
        assert 0 < len(wave) <= width
        counts["waves"] += 1
        counts["workers"] += len(wave)
        if not meanwhile():
            return [None] * len(wave)
        return [None if fails(config) else render(config) == code for config in wave]

    returned = answer_in_waves(
        _cute_simplification(selected),
        selected,
        width=width,
        answer=answer,
        render=render_wave,
        rendering=lambda: True,
    )
    return returned, asked, counts


def test_waves_ask_what_one_question_at_a_time_asks() -> None:
    """Rendered in waves, CuTe's simplification asks about the same configs
    in the same order as it does one render at a time, and returns the same
    config: each answer it acts on comes from a render of that config asked
    in its turn.  Random selections (unset policies and the scalar-hint form
    knob among them), random wave widths and renders that fail (rendered
    here instead), for codes whose slots act on their own, act as tensors
    whose slots must agree, act only while another slot is set, or follow
    no rule at all."""
    rng = random.Random(0)
    families = ("independent", "tensors", "gated", "arbitrary")
    for trial in range(240):
        n = rng.randint(1, 24)
        policies = [
            rng.choice(["", "last", "first"]) if rng.random() < 0.3 else "last"
            for _ in range(n)
        ]
        policies[rng.randrange(n)] = "last"
        form = rng.random() < 0.3
        selected = helion.Config(
            load_eviction_policies=policies,
            **({"cute_scalar_load_hints": True} if form else {}),
        )
        family = families[trial % len(families)]
        if family == "independent":
            render = _code_of(
                {slot for slot in range(n) if rng.random() < 0.5}, rng.random() < 0.5
            )
        elif family == "tensors":
            render = _agreeing_tensors(rng.randint(1, 6), rng.random() < 0.5)
        elif family == "gated":
            render = _gated_slots(
                [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(1, 4))]
            )
        else:
            salt = rng.random()

            def render(config: helion.Config, salt: float = salt) -> str:
                return str(random.Random(f"{config}{salt}").randrange(3))

        failed = rng.random() < 0.3
        salt = rng.random()

        def fails(
            config: helion.Config, failed: bool = failed, salt: float = salt
        ) -> bool:
            return failed and random.Random(f"{config}{salt}").random() < 0.3

        returned, asked = _asked_one_at_a_time(selected, render)
        in_waves, asked_in_waves, _counts = _asked_in_waves(
            selected, render, width=rng.choice([1, 2, 3, 8]), fails=fails
        )
        assert in_waves.config == returned.config, (trial, family)
        assert asked_in_waves == asked, (trial, family)


# n = 64 set slots, waves of up to 8 workers plus a render here: the
# simplification asks 65 questions where every slot is live (9 a wave).
@pytest.mark.parametrize(
    "live,waves",
    [
        ("every slot", 8),
        ("tensors of 8", 8),
        ("no slot", 1),
        ("no slot, form knob", 5),
        ("alternate slots", 14),
        ("half at random", 13),
        ("6 slots", 12),
        ("gated", 12),
    ],
)
def test_waves_of_renders_by_the_slots_that_are_live(live: str, waves: int) -> None:
    """Every slot live, the simplification takes a ninth of the renders'
    turns: each wave's guesses (no) are right.  None live, the first wave
    ends it.  Where live and dead slots mix, a wave ends at its first wrong
    guess, but the renders after it tell the next waves which resets
    leave the code as it is."""
    n = 64
    renders = {
        "every slot": _code_of(set(range(n)), False),
        "tensors of 8": _agreeing_tensors(8),
        "no slot": _code_of(set(), False),
        "no slot, form knob": _code_of(set(), True),
        "alternate slots": _code_of(set(range(0, n, 2)), False),
        "half at random": _code_of(set(random.Random(1).sample(range(n), 32)), False),
        "6 slots": _code_of({3, 17, 18, 40, 41, 63}, False),
        "gated": _gated_slots([(i, (7 * i + 3) % n) for i in range(0, n, 3)]),
    }
    selected = helion.Config(
        load_eviction_policies=["last"] * n,
        **({"cute_scalar_load_hints": True} if "form" in live else {}),
    )

    returned, asked = _asked_one_at_a_time(selected, renders[live])
    in_waves, asked_in_waves, counts = _asked_in_waves(selected, renders[live], width=8)

    assert in_waves.config == returned.config
    assert asked_in_waves == asked
    assert counts["waves"] == waves
    # One render here a wave (its first question), the rest in workers.
    assert counts["here"] in (waves, waves + 1)
    if live in ("every slot", "tensors of 8"):
        assert len(asked) == 65
        assert counts["workers"] == 65 - waves
    elif live != "no slot":
        assert waves < len(asked)


def _harness_wave_search(
    selected: helion.Config,
    render: Callable[[helion.Config], str],
    *,
    workers: int,
    worker_render: Callable[[helion.Config], str | None] | None = None,
    moved: bool = False,
    config_filter: Callable[[helion.Config], helion.Config | None] | None = None,
    viable: Callable[[helion.Config], bool] = lambda config: True,
    started: bool = True,
) -> tuple[PopulationBasedSearch, Mock, list[list[helion.Config]]]:
    """``_harness_selection_search`` on a local provider whose candidates
    render in ``workers`` workers: a worker renders a config to
    ``worker_render(config)`` (by default ``render``; ``None`` for a render
    that fails, ``"timeout"`` for one past its deadline), whose hash is the
    source itself, when the config is taken.  The provider keeps its own
    account of failed workers (its log is a ``Mock``), and the search's
    batches ``started`` workers or not; its ``note_render`` is a ``Mock``.
    With ``moved`` each render here moves the kernel's shape state.  Also
    returns the waves."""
    search, compile_config = _harness_selection_search(
        selected, hashes=render, config_filter=config_filter, viable=viable
    )
    state = [0]
    if moved:
        renders_here = compile_config.side_effect

        def moving(config: helion.Config, allow_print: bool) -> SimpleNamespace:
            state[0] += 1
            return renders_here(config, allow_print)

        compile_config.side_effect = moving
    wave_configs: list[list[helion.Config]] = []

    @contextlib.contextmanager
    def render_for_comparison(
        configs: list[helion.Config],
    ) -> Iterator[SimpleNamespace]:
        assert len(configs) <= workers
        wave_configs.append(configs)
        forked = state[0]
        taken: list[RenderFuture] = []

        def take(index: int) -> RenderFuture:
            config = configs[index]
            code = (worker_render or render)(config)
            failed = code is None or code == "timeout"
            taken.append(
                RenderFuture(
                    config=config,
                    result_path="",
                    timeout=60.0,
                    status=("timeout" if code == "timeout" else "error")
                    if failed
                    else "ok",
                    code=None if failed else code,
                    forked_shape_state=forked,
                    error="RuntimeError: no render" if code is None else None,
                )
            )
            return taken[-1]

        try:
            yield SimpleNamespace(take=take)
        finally:
            provider._note_comparison_renders(taken)

    provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
    vars(provider).update(
        log=Mock(),
        settings=search.settings,
        settles_source_aliases=lambda: True,
        _render_pool_enabled=lambda: not provider._render_pool_unavailable,
        _render_jobs=lambda: workers,
        _render_workers_started=started,
        render_for_comparison=render_for_comparison,
        render_state=lambda: state[0],
        note_render=Mock(),
    )
    search.benchmark_provider = provider
    search.config_spec.backend.rendered_source_hash = lambda code: code
    return search, compile_config, wave_configs


def _record_filtered(search: PopulationBasedSearch, seen: list[object]) -> None:
    """Append each config ``search``'s filters see (``_apply_config_filter``:
    the user's filter, which keeps the waves from starting, and the
    backend's checks) to ``seen``."""
    apply = search._apply_config_filter

    def recording(
        configs: list[helion.Config], **kwargs: bool
    ) -> tuple[list[helion.Config], list[int]]:
        seen.extend(_config_key(config) for config in configs)
        return apply(configs, **kwargs)

    vars(search).update(_apply_config_filter=recording)


@pytest.mark.parametrize(
    "live", ["every slot", "no slot", "alternate slots", "no slot, form knob"]
)
def test_the_selection_is_simplified_in_waves_where_workers_render(live: str) -> None:
    """Where candidates render in workers, the search renders the
    simplification's next proposal here while workers render the ones
    after it: it returns the config it returns one render at a time, and
    the filters see the same proposals in the same order.  A config
    returned on a worker's answer is rendered here once more."""
    n = 24
    render = {
        "every slot": _code_of(set(range(n)), False),
        "no slot": _code_of(set(), False),
        "alternate slots": _code_of(set(range(0, n, 2)), False),
        "no slot, form knob": _code_of(set(), True),
    }[live]
    selected = helion.Config(
        load_eviction_policies=["last"] * n,
        **({"cute_scalar_load_hints": True} if "form" in live else {}),
    )
    seen: dict[str, list[object]] = {"here": [], "waves": []}
    search, one_at_a_time = _harness_selection_search(selected, hashes=render)
    _record_filtered(search, seen["here"])
    returned = search._simplified_selected_config(selected)
    worker_render = Mock(side_effect=render)
    search, compile_config, waves = _harness_wave_search(
        selected, render, workers=4, worker_render=worker_render
    )
    _record_filtered(search, seen["waves"])

    in_waves = search._simplified_selected_config(selected)

    assert in_waves.config == returned.config
    assert seen["waves"] == seen["here"]
    rendered_here = [_config_key(c.args[0]) for c in compile_config.call_args_list]
    # Every render here counts toward the longest render, which sets the
    # workers' deadline.
    note_render = search.benchmark_provider.note_render
    assert note_render.call_count == len(rendered_here)  # pyrefly: ignore[missing-attribute]
    if live == "every slot":
        assert in_waves is selected
        assert one_at_a_time.call_count == 25
        assert len(waves) == 5
        assert sum(map(len, waves)) == 20
        assert len(rendered_here) == 5
    elif live == "no slot":
        # The first proposal, every policy reset, rendered here: accepted,
        # which ends the simplification, so the wave is not waited for.
        assert len(waves) == 1
        assert rendered_here == [_config_key(in_waves)]
        assert worker_render.call_count == 0
    else:
        assert len(waves) < one_at_a_time.call_count
        # Each wave's first proposal is rendered here, and so is a returned
        # config that a worker's answer accepted, once more, last: the
        # returned config is always rendered here.
        assert _config_key(in_waves) in rendered_here
        assert len(rendered_here) - len(waves) in (0, 1)
        if live == "alternate slots":
            assert rendered_here[-1] == _config_key(in_waves)
            assert len(rendered_here) == len(waves) + 1


@pytest.mark.parametrize("why", ["failed", "moved", "no hash"])
def test_a_proposal_is_rendered_here_where_no_worker_answers_for_it(why: str) -> None:
    """A worker's answer stands for a render here only where the worker
    rendered the config, its source has a hash to compare, and the kernel's
    shape state is still the one the worker forked with (a render here can
    record a size that later renders read).  Otherwise the proposal is
    rendered here when its turn comes: the same config is returned, with
    every proposal rendered here."""
    n = 12
    render = _code_of(set(range(0, n, 3)), False)
    selected = helion.Config(load_eviction_policies=["last"] * n)
    search, one_at_a_time = _harness_selection_search(selected, hashes=render)
    returned = search._simplified_selected_config(selected)
    search, compile_config, waves = _harness_wave_search(
        selected,
        render,
        workers=4,
        worker_render=(lambda config: None) if why == "failed" else None,
        moved=why == "moved",
    )
    if why == "no hash":
        search.config_spec.backend.rendered_source_hash = lambda code: None

    in_waves = search._simplified_selected_config(selected)

    assert in_waves.config == returned.config
    assert waves
    assert _rendered_policies(compile_config) == _rendered_policies(one_at_a_time)


@pytest.mark.parametrize("ignore_errors", [False, True])
@pytest.mark.parametrize("why", ["failed", "timeout"])
def test_workers_that_render_nothing_for_three_waves_are_given_up(
    why: str, ignore_errors: bool
) -> None:
    """A worker that fails or runs past its deadline is logged at debug
    level, and its proposal is rendered here in its turn.  After three
    waves in a row in which workers failed and none rendered, no wave
    starts: the rest of the proposals are rendered here one at a time, and
    the same config is returned.  The give-up is a warning that quotes no
    worker's error, which can be the config's own (a debug line under
    ``autotune_ignore_errors``)."""
    n = 24
    render = _code_of(set(range(0, n, 3)), False)
    selected = helion.Config(load_eviction_policies=["last"] * n)
    search, one_at_a_time = _harness_selection_search(selected, hashes=render)
    returned = search._simplified_selected_config(selected)
    search, compile_config, waves = _harness_wave_search(
        selected,
        render,
        workers=4,
        worker_render=lambda config: None if why == "failed" else "timeout",
    )
    search.settings.autotune_ignore_errors = ignore_errors
    provider = search.benchmark_provider
    assert isinstance(provider, LocalBenchmarkProvider)

    in_waves = search._simplified_selected_config(selected)

    assert in_waves.config == returned.config
    assert _rendered_policies(compile_config) == _rendered_policies(one_at_a_time)
    assert len(waves) == 3
    assert provider.comparison_render_jobs() == 0
    logged = [
        call.args[0] if isinstance(call.args[0], str) else call.args[0]()
        for call in provider.log.debug.call_args_list  # pyrefly: ignore[missing-attribute]
    ]
    give_up = "Render workers rendered nothing in 3 batches in a row"
    if ignore_errors:
        provider.log.warning.assert_not_called()  # pyrefly: ignore[missing-attribute]
        *logged, last = logged
    else:
        ((last,), _kwargs) = provider.log.warning.call_args  # pyrefly: ignore[missing-attribute]
    assert last.startswith(give_up)
    assert "no render" not in last
    assert len(logged) == sum(map(len, waves))
    prefix = "Render worker failed" if why == "failed" else "Render worker exceeded 60s"
    assert all(line.startswith(prefix) for line in logged)


def test_a_wave_in_which_a_worker_rendered_starts_the_count_again() -> None:
    """The workers are given up after three batches in a row of configs to
    compare in which workers failed and none rendered.  A batch in which
    one rendered (its source taken, or not the one this process would
    render now) starts the count again; one in which no worker ran (the
    kernel had the configs compiled, the workers were stopped) leaves it as
    it is."""
    provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
    vars(provider).update(log=Mock(), settings=Settings(autotune_ignore_errors=False))

    def batch(*statuses: RenderStatus) -> None:
        provider._note_comparison_renders(
            [
                RenderFuture(
                    config=helion.Config(), result_path="", timeout=1.0, status=status
                )
                for status in statuses
            ]
        )

    for statuses in (
        ("error", "timeout"),
        ("ok", "error"),
        ("error",),
        ("cached", "cancelled"),
        ("timeout",),
        ("stale", "timeout"),
        ("error",),
        ("cached", "timeout"),
    ):
        batch(*statuses)
    assert provider._failed_comparison_batches == 2
    assert not provider._render_pool_unavailable
    batch("error", "cancelled")
    assert provider._render_pool_unavailable
    assert provider.log.debug.call_count == 9  # pyrefly: ignore[missing-attribute]
    provider.log.warning.assert_called_once()  # pyrefly: ignore[missing-attribute]


def test_a_proposal_the_backend_rules_out_gets_no_worker() -> None:
    """A proposal that the backend's viability check rules out, by its
    config alone, gets no worker: in its turn the filters drop it without a
    render, as they do one proposal at a time.  The filters see the same
    proposals in the same order, and the same config is returned."""
    n = 16
    render = _code_of({2, 11}, False)
    selected = helion.Config(load_eviction_policies=["last"] * n)
    seen: dict[str, list[object]] = {"here": [], "waves": []}

    def viable(config: helion.Config) -> bool:
        return config.config["load_eviction_policies"][5] != ""

    search, _one_at_a_time = _harness_selection_search(
        selected, hashes=render, viable=viable
    )
    _record_filtered(search, seen["here"])
    returned = search._simplified_selected_config(selected)
    search, _compile_config, waves = _harness_wave_search(
        selected, render, workers=4, viable=viable
    )
    _record_filtered(search, seen["waves"])

    in_waves = search._simplified_selected_config(selected)

    assert in_waves.config == returned.config
    assert returned.config["load_eviction_policies"][5] == "last"
    assert seen["waves"] == seen["here"]
    assert waves
    assert all(viable(config) for wave in waves for config in wave)


@pytest.mark.parametrize("why", ["user filter", "no worker in the batches"])
def test_proposals_render_here_one_at_a_time_without_waves(why: str) -> None:
    """No wave starts where the user's ``autotune_config_filter`` is set
    (it is asked about each proposal in its turn and may keep state, so a
    worker would render a proposal before the filter has seen it, one it
    rejects as well), nor where the search's batches started no render
    worker (each batch of one config, say): every proposal is rendered here
    in its turn, as without workers, after the filter has seen it."""
    n = 16
    render = _code_of({2, 11}, False)
    selected = helion.Config(load_eviction_policies=["last"] * n)
    seen: dict[str, list[object]] = {"here": [], "waves": []}

    def recording(
        which: str,
    ) -> Callable[[helion.Config], helion.Config | None] | None:
        if why != "user filter":
            return None

        def config_filter(config: helion.Config) -> helion.Config | None:
            seen[which].append(_config_key(config))
            # (it rejects every proposal that resets slot 0)
            policies = config.config["load_eviction_policies"]
            return None if policies[0] == "" else config

        return config_filter

    search, one_at_a_time = _harness_selection_search(
        selected, hashes=render, config_filter=recording("here")
    )
    returned = search._simplified_selected_config(selected)
    worker_render = Mock(side_effect=render)
    search, compile_config, waves = _harness_wave_search(
        selected,
        render,
        workers=4,
        worker_render=worker_render,
        config_filter=recording("waves"),
        started=why == "user filter",
    )

    in_waves = search._simplified_selected_config(selected)

    assert in_waves.config == returned.config
    assert waves == []
    assert worker_render.call_count == 0
    assert _rendered_policies(compile_config) == _rendered_policies(one_at_a_time)
    if why == "user filter":
        assert returned.config["load_eviction_policies"][0] == "last"
        assert seen["waves"] == seen["here"]


@pytest.mark.parametrize("ran_out_in", [0, 2, 3])
def test_no_wave_starts_once_the_budget_is_used_up(ran_out_in: int) -> None:
    """The budget is checked before each wave, before each render here, and
    before and after each wait for a worker: once it is used up, no wait
    starts, the answer of a wait it ran out in is not used, and a proposal
    without a worker's answer is not taken, as one at a time.  The first
    wave: every policy reset (rendered here, not taken), then slot 0
    (live) and slots 1 to 3 (dead) on the selection.  The budget runs out
    during that render here (0) or during the render of the ``ran_out_in``-th
    worker taken.  The answers that came in before stand: slot 0's no, and
    with 3 slot 1's yes, which the procedure takes; a config accepted on a
    worker's answer is rendered here before it is returned, and with the
    budget used up the selection is kept.  With 2 slot 1's yes came in
    after the budget ran out: it is not used."""
    selected = helion.Config(load_eviction_policies=["last"] * 8)
    render = _code_of({0}, False)
    worker_render = Mock(side_effect=render)
    search, compile_config, waves = _harness_wave_search(
        selected, render, workers=4, worker_render=worker_render
    )
    search.log = Mock(trace_enabled=False)

    with patch.object(
        search,
        "_autotune_budget_exceeded",
        side_effect=lambda: (
            compile_config.call_count >= 1 and worker_render.call_count >= ran_out_in
        ),
    ):
        returned = search._simplified_selected_config(selected)

    assert len(waves) == 1
    assert len(waves[0]) == 4
    assert worker_render.call_count == ran_out_in
    assert _rendered_policies(compile_config) == [[""] * 8]
    assert returned is selected
    kept = [
        call.args[0]
        for call in search.log.call_args_list
        if call.args[0].startswith("Keeping the selected config as it is")
    ]
    # Slot 1's reset, accepted on its worker's yes, not rendered here.
    assert len(kept) == (ran_out_in == 3)
    assert all("which a render worker rendered" in line for line in kept)


def test_a_wave_gets_no_worker_once_the_budget_is_used_up() -> None:
    """The budget is checked once more before a wave's workers are forked:
    used up after the procedure was run on to the wave, the wave gets no
    worker, and its first proposal is not rendered here either."""
    selected = helion.Config(load_eviction_policies=["last"] * 8)
    search, compile_config, waves = _harness_wave_search(
        selected, _code_of({0}, False), workers=4
    )
    # Not used up when the procedure asks for its first answer, used up
    # from then on.
    checks = iter([False])

    with patch.object(
        search, "_autotune_budget_exceeded", side_effect=lambda: next(checks, True)
    ):
        returned = search._simplified_selected_config(selected)

    assert waves == [[]]
    assert compile_config.call_count == 0
    assert returned is selected


def test_a_config_a_worker_accepted_is_returned_only_if_it_renders_so_here() -> None:
    """The returned config runs from this process's render of it: where
    that render does not have the selected code (a render that depends on
    what this process rendered before), the selection is kept."""
    n = 8
    render = _code_of({0, 1}, False)
    selected = helion.Config(load_eviction_policies=["last"] * n)
    search, compile_config, waves = _harness_wave_search(
        selected,
        lambda config: (
            "elsewhere"
            if config.config["load_eviction_policies"] == ["last", "last"] + [""] * 6
            else render(config)
        ),
        workers=4,
        worker_render=render,
    )

    returned = search._simplified_selected_config(selected)

    assert returned is selected
    assert _rendered_policies(compile_config)[-1] == ["last", "last"] + [""] * 6


def test_autotune_returns_the_simplified_selection() -> None:
    settings = Settings(autotune_log_level=logging.CRITICAL)
    search = object.__new__(PopulationBasedSearch)
    search.settings = settings
    search.log = AutotuningLogger(settings)
    search.kernel = Mock()
    search.kernel.format_kernel_decorator.return_value = "@helion.kernel(...)"
    search.kernel.get_cached_path.return_value = None
    search.args = ()
    search._autotune_metrics = AutotuneMetrics()
    search._search_space_tracker = None
    search.benchmark_provider = Mock()
    search._fallback_excluded_configs = set()  # type: ignore[assignment]
    selected = helion.Config(num_warps=4)
    simpler = helion.Config(num_warps=8)

    with (
        patch.object(search, "_prepare"),
        patch.object(search, "_autotune", return_value=selected),
        patch.object(
            search, "_simplified_selected_config", return_value=simpler
        ) as simplify,
        patch.object(search, "_finalize_autotune_metrics") as finalize,
    ):
        returned = search.autotune()

    # The search returns, records and caches the simpler config.
    assert returned is simpler
    simplify.assert_called_once_with(selected)
    finalize.assert_called_once_with(simpler)


# --- The alias drop composed with the search's timer -------------------------
#
# A search either reads its candidates with CUDA events and counts a step
# under ``min_improvement_delta`` (0.1% here) as a tie, or settled on the
# trace timer (``traces_candidates``) and counts a step within what those
# readings repeat to: here one and a half ticks of the trace's 32 ns clock,
# 1.5% of the 3.2 us incumbent the tests start from.

# One tick of the trace's clock in the search's unit (ms).
_TICK = KERNEL_TRACE_TICK_US / 1000.0


def _timed_polish_search(*, traces: bool, collapse: bool = True) -> LFBOTreeSearch:
    search = _polish_search(collapse=collapse)
    search.traces_candidates = traces
    return search


# Both timers on each side of both tolerances: two ticks (2%) and one tick
# (1%) below a 100-tick incumbent, one and two ticks above it.
@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
@pytest.mark.parametrize("ticks", [98, 99, 101, 102])
def test_polish_level_rule_follows_the_search_timer(ticks: int, traces: bool) -> None:
    """One definition of an improvement for the stop rule and the level
    move.  On the event timer a one-tick step is beyond the 0.1% delta: an
    improvement below the incumbent, no move above it.  On the trace timer
    it is a tie in either direction, logged as one, and the descent crosses
    it as a level move; two ticks are an improvement or no move on both."""
    search = _timed_polish_search(traces=traces)
    start = _member(100 * _TICK, 1)
    near = _member(None, 2)
    slower = _member(None, 3)
    beyond = _member(None, 4)

    incumbents, messages = _descend(
        search,
        start,
        [
            (start, [(slower, 110 * _TICK), (near, ticks * _TICK)]),
            (near, [(beyond, 50 * _TICK)]),
        ],
    )

    tie = traces and ticks in (99, 101)
    moves = ticks < 100 or tie
    assert incumbents == ([start, near, beyond] if moves else [start])
    round_1 = next(m for m in messages if m.startswith("Polish round 1"))
    assert round_1.endswith("(level with the incumbent: new code)") is tie
    # The stop rule logs the tie it found below the incumbent; the level
    # move then crosses it.
    assert any("is a tie" in message for message in messages) is (tie and ticks == 99)


@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
def test_level_rule_and_stop_rule_share_the_timers_tolerance(traces: bool) -> None:
    """New code reads level with the incumbent exactly where the stop rule
    counts the step to it as no improvement, on either timer: both read the
    tolerance at the incumbent's reading.  Checked every hundredth of a tick
    from three ticks below a 100-tick incumbent to three above it, across
    both tolerances."""
    search = _timed_polish_search(traces=traces)
    search.population = []
    current = _member(100 * _TICK, 1)
    for hundredths in range(9700, 10301):
        candidate = _member(hundredths / 100 * _TICK, 2)
        if candidate.perf != current.perf:
            assert search._reads_level(candidate.perf, current.perf) is (
                search._check_early_stopping(candidate, current)
            ), hundredths


@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
def test_level_move_reads_the_populations_spread_once_a_round(traces: bool) -> None:
    """The level move asks about every new kernel of a round against one
    reference, the incumbent's reading.  On the trace timer the tolerance
    at that reading takes the spread of the whole population's re-readings:
    it is computed once for the round, not once per neighbor.  On the event
    timer the tolerance is the fixed delta and the spread is never taken."""
    search = _timed_polish_search(traces=traces)
    current = _member(100 * _TICK, 1)
    new = [_member((100 + index % 3) * _TICK, 2 + index) for index in range(20)]
    search.population = [current, *new]
    with patch(
        "helion.autotuner.pattern_search.rereading_spread", return_value=0.0
    ) as spread:
        level = search._polish_level_step(new, current)
    assert level is new[0]
    assert spread.call_count == (1 if traces else 0)


@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
def test_polish_patience_counts_trace_ties_as_no_new_low(traces: bool) -> None:
    """Every round's new kernel reads one tick below its incumbent.  The
    event timer takes each as an improvement and a new lowest reading, so
    the descent runs on; the trace timer takes each as a tie, the descent
    crosses it as a level move, and three such rounds use up the patience:
    a tie alone ends nothing, the patience does."""
    search = _timed_polish_search(traces=traces)
    members, rounds = _chain([ticks * _TICK for ticks in (100, 99, 98, 97, 96, 95)])

    incumbents, messages = _descend(search, members[0], rounds)

    if traces:
        assert incumbents == members[:3]
        assert messages[-1] == "Polish stops: 3 rounds without a reading below 0.0031"
        assert sum("level with the incumbent" in m for m in messages) == 3
    else:
        assert incumbents == members
        assert messages[-1] == "Polish round 6: no unvisited neighbors"
        assert not any("level with the incumbent" in m for m in messages)


def test_polish_patience_restarts_beyond_the_trace_tolerance() -> None:
    """Two tied rounds, a step of two ticks (beyond the tolerance: a new
    lowest reading), then three more tied rounds."""
    search = _timed_polish_search(traces=True)
    members, rounds = _chain(
        [ticks * _TICK for ticks in (100, 99, 98, 96, 95, 94, 93, 92)]
    )

    incumbents, messages = _descend(search, members[0], rounds)

    assert incumbents == members[:6]
    # (the mark follows the incumbents' own readings down to 94 ticks)
    assert messages[-1] == "Polish stops: 3 rounds without a reading below 0.0030"
    round_3 = next(m for m in messages if m.startswith("Polish round 3"))
    assert "level with the incumbent" not in round_3


@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
def test_a_tie_ends_the_polish_only_where_aliases_stay(traces: bool) -> None:
    """Without the alias drop the stop rule owns the descent on either
    timer: a one-tick step ends a trace-timed polish at once (a tie) and
    moves an event-timed one, with no level move and no patience."""
    search = _timed_polish_search(traces=traces, collapse=False)
    search.polish_patience = 1
    members, rounds = _chain([ticks * _TICK for ticks in (100, 99, 98, 97)])

    incumbents, messages = _descend(search, members[0], rounds)

    assert incumbents == (members[:1] if traces else members)
    assert not any("level with the incumbent" in m for m in messages)
    assert not any(m.startswith("Polish stops") for m in messages)


@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
def test_tie_tolerance_counts_kernels_not_aliases(traces: bool) -> None:
    """The spread of a trace-timed search's re-readings is taken over its
    kernels: aliases that follow their kernels' re-readings neither supply
    the sixteen re-read members the spread needs nor repeat one kernel's
    step into it.  An event-timed search keeps the fixed delta."""
    search = _timed_polish_search(traces=traces)
    # Ten kernels re-read 0.8% apart, each with an alias that follows it.
    kernels = [_member(100 * _TICK, index) for index in range(10)]
    aliases = []
    for index, kernel in enumerate(kernels):
        kernel.perfs.append(kernel.perf * (1.0 + 0.008 * (index % 5 - 2)))
        alias = _member(100 * _TICK, 100 + index, "deduplicated")
        alias.fn = kernel.fn
        alias.perfs.append(kernel.perf)
        aliases.append(alias)
    search.population = [*kernels, *aliases]

    # Ten kernels are too few for a spread: the tick floor alone.
    expected = 1.5 / 100 if traces else 0.001
    assert search._reading_tolerance(100 * _TICK) == pytest.approx(expected)
    if traces:
        # Where aliases are kernels of their own, the twenty members count.
        search.config_spec = _spec(collapse=False)  # type: ignore[assignment]
        assert search._reading_tolerance(100 * _TICK) > 0.02


def test_settling_on_the_trace_times_each_initial_kernel_once() -> None:
    """The read of the initial population on the trace
    (``_read_on_settled_timer``) times one member per kernel, the member
    that is no alias wherever the aliases come: an alias the population
    keeps takes its kernel's trace reading, the final selection's history
    moves to the trace with the kernel, a member without a reading is left
    out, and no member that was read keeps its event reading (an alias
    holds a copy of its kernel's trace reading, which is no reading of its
    own)."""
    search = _pinning_search(collapse=True)
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 1.5)  # type: ignore[assignment]
    kernel = _member(0.0164, 1)
    alias = _member(0.0164, 2, "deduplicated")
    alias.fn = kernel.fn
    # (within the trace's reach of the best: 2.5 x 16.4 us)
    far = _member(0.0350, 3)
    failed = _member(float("inf"), 4, "error")
    search.best_perf_so_far = kernel.perf
    timed: list[tuple[list[PopulationMember], object]] = []

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        timed.append((list(members), kwargs.get("allow_single")))
        for member in members:
            member.perfs.append(member.perf - 0.0046)
        # as ``rebenchmark`` does for the members it timed
        search._refresh_benchmarked_members_after_rebenchmark(members)

    members = [alias, kernel, far, failed]
    with (
        patch.object(search, "rebenchmark", side_effect=rebenchmark),
        patch.object(search, "_final_rebenchmark_top_k", return_value=8),
    ):
        search._record_benchmarked_member(kernel)
        assert search._read_on_settled_timer(members) is True

    # one pass, which reads a single kernel too
    assert timed == [([kernel, far], True)]
    assert kernel.perfs == alias.perfs == [0.0164 - 0.0046]
    assert search.best_perf_so_far == kernel.perf
    assert far.perfs == [0.0350 - 0.0046]
    assert failed.perfs == [float("inf")]
    assert [member.timer_readings_from for member in members] == [1, 0, 0, 0]
    # The history is recorded again from the trace readings: one entry per
    # kernel that was read (the alias has none), each with its trace reading.
    history = {
        entry.config.num_warps: entry.perfs
        for entry in search._benchmarked_members.values()
    }
    assert history == {1: kernel.perfs, 3: far.perfs}


def test_an_alias_of_a_kernel_beyond_reach_keeps_its_reading_too() -> None:
    """Whether a member is within the trace's reach is asked of its kernel
    (``_settled_reach``): the alias of a kernel that the events read far
    beyond the best is not read either, and holds the event reading with
    its kernel. Neither pairs it with a reading it takes later, and the
    final selection's history keeps the kernel's entry as it was."""
    search = _pinning_search(collapse=True)
    search.settings = SimpleNamespace(get_rebenchmark_threshold=lambda: 1.5)  # type: ignore[assignment]
    search.log = Mock()  # type: ignore[assignment]
    best = _member(0.0164, 1)
    # (beyond one replay batch of kernel time, within which every member
    # is read)
    slow = _member(9.0, 2)
    alias = _member(9.0, 3, "deduplicated")
    alias.fn = slow.fn
    search.best_perf_so_far = best.perf
    timed: list[list[PopulationMember]] = []

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        timed.append(list(members))
        for member in members:
            member.perfs.append(member.perf - 0.0046)
        search._refresh_benchmarked_members_after_rebenchmark(members)

    members = [alias, best, slow]
    with (
        patch.object(search, "rebenchmark", side_effect=rebenchmark),
        patch.object(search, "_final_rebenchmark_top_k", return_value=8),
    ):
        search._record_benchmarked_member(best)
        search._record_benchmarked_member(slow)
        assert search._read_on_settled_timer(members) is True

    assert timed == [[best]]
    assert best.perfs == [0.0164 - 0.0046]
    assert slow.perfs == alias.perfs == [9.0]
    assert [member.timer_readings_from for member in members] == [1, 0, 1]
    assert members == [alias, best, slow]
    history = {
        entry.config.num_warps: entry.perfs
        for entry in search._benchmarked_members.values()
    }
    assert history == {1: [0.0164 - 0.0046], 2: [9.0]}


@pytest.mark.parametrize("traces", [True, False], ids=["trace", "events"])
def test_a_copied_reading_is_no_reading_of_the_members_own(traces: bool) -> None:
    """A search that keeps its aliases (flash) re-times them.  The reading an
    alias enters with is the provider's copy of its kernel's first reading,
    an event reading for a kernel of the initial population: in a search
    that settled on the trace it and the alias's first own reading are not
    two readings on one timer, so the alias's own readings start after it."""
    search = object.__new__(PopulationBasedSearch)
    search.config_spec = _spec(collapse=False)  # type: ignore[assignment]
    search.config_gen = SimpleNamespace(flatten=lambda config: [config.num_warps])  # type: ignore[assignment]
    search._benchmarking_initial_population = False
    search.benchmark_provider = SimpleNamespace(  # type: ignore[assignment]
        take_effective_source_repairs=list
    )
    search.traces_candidates = traces
    fresh = _member(None, 2)
    alias = _member(None, 3)
    results = [
        SimpleNamespace(
            config=fresh.config, perf=0.0118, fn=fresh.fn, status="ok", compile_time=1.0
        ),
        SimpleNamespace(
            config=alias.config,
            perf=0.0164,
            fn=fresh.fn,
            status="deduplicated",
            compile_time=None,
        ),
    ]
    with (
        patch.object(search, "benchmark_batch", return_value=results),
        patch.object(search, "_record_benchmarked_member"),
    ):
        search.benchmark_population([fresh, alias])

    assert fresh.timer_readings_from == 0
    assert alias.timer_readings_from == (1 if traces else 0)
