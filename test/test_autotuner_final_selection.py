from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import inspect
import json
import logging
import os
import statistics
import tempfile
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.backend import Backend
from helion._compiler.backend_registry import get_backend
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.backend_registry import list_backends
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_target
from helion._testing.metal import metal_gpu_cores
from helion._testing.search_harness import mock_kernel
from helion.autotuner import PatternSearch
from helion.autotuner import search_algorithms
import helion.autotuner.base_search as base_search_module
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.base_search import _InProcessFinalSelectionMeasurer
from helion.autotuner.base_search import _WorkerFinalSelectionMeasurer
from helion.autotuner.benchmark_job import BenchmarkJob
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import IsolatedBenchmarkFailure
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import _unset_fn
from helion.autotuner.benchmark_worker import BenchmarkSubprocessError
from helion.autotuner.benchmark_worker import BenchmarkTimeout
from helion.autotuner.benchmark_worker import BenchmarkWorkerDied
from helion.autotuner.benchmark_worker import BenchmarkWorkerUnkillable
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.de_surrogate_hybrid import DESurrogateHybrid
from helion.autotuner.differential_evolution import DifferentialEvolutionSearch
from helion.autotuner.effort_profile import FinalSelectionConfig
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.input_banks import InputBankMemoryError
from helion.autotuner.kernel_args import load_private_kernel_args
from helion.autotuner.kernel_args import release_private_kernel_args
from helion.autotuner.llm_search import LLMGuidedSearch
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.search_space_logger import canonical_config_id
import helion.language as hl
from helion.runtime.config_cache import ConfigCache
from helion.runtime.config_cache import ConfigSet
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from pathlib import Path
    from typing_extensions import Self

    from helion.autotuner.base_search import _AutotunableKernel


class _FakeMeasurer:
    """Replays a per-finalist reading model and records every window taken.

    ``model(member, window_number)`` returns the reading (ms) for the
    finalist ``member`` at the ``window_number``-th steady window of the whole
    phase, or an ``IsolatedBenchmarkFailure``. Windows are recorded as
    ``(kind, member, warmup_ms, rep_ms)``; a window taken in a named L2
    regime (the second column) is answered by ``second_model(member,
    window_number)`` and recorded in ``second_windows`` as ``(regime,
    member, warmup_ms, rep_ms)`` as well. ``regime_label`` names the regime
    the measurer stands for; unset, the selection labels the phase from the
    environment as it does for a measurer that does not say.
    """

    def __init__(
        self,
        model: Callable[[PopulationMember, int], object],
        second_model: Callable[[PopulationMember, int], object] | None = None,
        regime_label: str | None = None,
    ) -> None:
        self.model = model
        self.second_model = second_model
        if regime_label is not None:
            self.regime_label = regime_label
        self.second_windows: list[tuple[str, PopulationMember, int, int]] = []
        self.finalists: list[PopulationMember] = []
        self.policies: list[FinalSelectionConfig] = []
        self.windows: list[tuple[str, PopulationMember, int, int]] = []
        self.entered = 0
        self.exited = 0

    def __call__(
        self, finalists: list[PopulationMember], policy: FinalSelectionConfig
    ) -> Self:
        # stands in for ``PopulationBasedSearch._final_selection_measurer``
        self.finalists = list(finalists)
        self.policies.append(policy)
        return self

    def __enter__(self) -> Self:
        self.entered += 1
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.exited += 1

    def warm(self, index: int, duration_ms: int) -> float:
        self.windows.append(("warm", self.finalists[index], duration_ms, 0))
        return 1.0

    def measure(
        self,
        index: int,
        warmup_ms: int,
        rep_ms: int,
        l2_flush_mode: str | None = None,
    ) -> object:
        member = self.finalists[index]
        self.windows.append(("measure", member, warmup_ms, rep_ms))
        window_number = sum(1 for kind, *_ in self.windows if kind == "measure")
        if l2_flush_mode is not None:
            self.second_windows.append((l2_flush_mode, member, warmup_ms, rep_ms))
            assert self.second_model is not None, "no second column expected"
            return self.second_model(member, window_number)
        return self.model(member, window_number)

    def measured(self) -> list[PopulationMember]:
        return [window[1] for window in self.windows if window[0] == "measure"]


# A backend that leaves the final selection in the search's regime.
_BACKEND_WITHOUT_REGIME = SimpleNamespace(
    default_final_selection_regime=lambda: None, generated_source_hash=lambda fn: None
)


def _make_search(
    members: list[PopulationMember],
    *,
    policy: FinalSelectionConfig | None,
    pinned: list[PopulationMember] = (),  # type: ignore[assignment]
    budget_seconds: int | None = None,
    budget_elapsed: float = 0.0,
    process_group_name: str | None = None,
    cls: type[PopulationBasedSearch] = PopulationBasedSearch,
) -> PopulationBasedSearch:
    settings = Settings(
        autotune_log_level=logging.CRITICAL,
        autotune_budget_seconds=budget_seconds,
    )
    search = cls.__new__(cls)
    search.settings = settings
    search.log = AutotuningLogger(settings)
    search.args = ()
    search.kernel = SimpleNamespace(
        env=SimpleNamespace(
            process_group_name=process_group_name, device=torch.device("cuda")
        ),
        takes_other_tensor_objects=True,
    )
    search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
    # no family knobs: the family quota admits nothing (``_family_search``
    # names some)
    search.config_spec = SimpleNamespace(  # type: ignore[misc]
        final_selection_family_keys=(),
        backend=_BACKEND_WITHOUT_REGIME,
        compiler_default_config=None,
    )
    search._autotune_metrics = AutotuneMetrics()
    search._autotune_budget_start = (
        None if budget_seconds is None else time.perf_counter() - budget_elapsed
    )
    search.final_selection = policy
    search.best_perf_so_far = min(member.perf for member in members)
    search._benchmarked_members = {member.config: member for member in members}
    search._pinned_finalist_configs = {member.config for member in pinned}
    search._pinned_finalist_members = {member.config: member for member in pinned}
    search._fallback_excluded_configs = set()
    search.population = list(members)
    return search


# test/conftest.py keeps the suite's shortlist at two; the cold tie-break
# tests shortlist their three finalists
_SHORTLIST_ALL = {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "4"}


def _clear_regime_envs() -> None:
    """The default regimes (a per-call flushed search and selection, the
    ``auto`` target); call inside a ``patch.dict(os.environ, ...)``."""
    for name in (
        "HELION_AUTOTUNE_L2_FLUSH",
        "HELION_AUTOTUNE_FINAL_L2_FLUSH",
        "HELION_AUTOTUNE_TARGET_REGIME",
    ):
        os.environ.pop(name, None)


def _rows(search: PopulationBasedSearch) -> list[dict[str, object]]:
    metrics = search._autotune_metrics.final_selection
    assert metrics is not None
    return cast("list[dict[str, object]]", metrics["rows"])


def _shortlist_rows(search: PopulationBasedSearch) -> list[dict[str, object]]:
    """The finalists the selection was handed, survivors of the screen or not."""
    metrics = search._autotune_metrics.final_selection
    assert metrics is not None
    return cast("list[dict[str, object]]", metrics["shortlist_rows"])


def _member(block: int, perf: float) -> PopulationMember:
    return PopulationMember(
        lambda: None,
        [perf],
        (block,),
        helion.Config(block_sizes=[block]),
        status="ok",
    )


def _shared_source_spec(flash: bool, *members: PopulationMember) -> SimpleNamespace:
    functions = tuple(member.fn for member in members)
    return SimpleNamespace(
        cute_flash_search_enabled=flash,
        final_selection_family_keys=(),
        backend=SimpleNamespace(
            default_final_selection_regime=lambda: None,
            generated_source_hash=lambda fn: "shared" if fn in functions else None,
        ),
    )


def _mock_worker_provider(search: PopulationBasedSearch) -> Mock:
    provider = Mock(spec=LocalBenchmarkProvider)
    provider._subprocess_benchmark_uses_wall_clock.return_value = False
    provider._caller_snapshot = None
    search.benchmark_provider = provider
    return provider


def _private_worker_provider(search: PopulationBasedSearch) -> LocalBenchmarkProvider:
    provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
    provider._benchmark_worker = Mock()
    provider.log = Mock()
    provider._subprocess_benchmark_uses_wall_clock = lambda: False
    provider.release_private_argument_copies = Mock()
    provider.invalidate_effective_source_hash = Mock()
    search.benchmark_provider = provider
    return provider


def _window_stage(desc: str, rep_ms: int, policy: FinalSelectionConfig) -> str:
    if desc.endswith("warmup"):
        return "warmup"
    return "screen" if rep_ms == policy.screen_rep_ms else "round"


def _replay_sync(rank: int, broadcasts: list[object]) -> Callable[..., object]:
    def sync(value: object, process_group_name: str | None = None) -> object:
        assert process_group_name == "autotune"
        if rank == 0:
            broadcasts.append(copy.deepcopy(value))
            return value
        return broadcasts.pop(0)

    return sync


@contextlib.contextmanager
def _finalization_tail(
    search: PopulationBasedSearch, measurer_factory: Callable[..., object]
) -> Iterator[None]:
    """Run the real final-selection/fallback tail without generating new configs."""
    with (
        patch.object(
            search, "run_finishing_phase", side_effect=lambda member, _: member
        ),
        patch.object(
            search, "run_terminal_refinement", side_effect=lambda member: member
        ),
        patch.object(search, "_final_pick_supported", return_value=False),
        patch.object(search, "_final_selection_measurer", new=measurer_factory),
    ):
        yield


def _family_member(block: int, family: str, perf: float) -> PopulationMember:
    """A member whose config carries the family knob ``fam``."""
    return PopulationMember(
        lambda: None,
        [perf],
        (block,),
        helion.Config(block_sizes=[block], fam=family),
        status="ok",
    )


def _family_search(
    members: list[PopulationMember],
    *,
    policy: FinalSelectionConfig | None,
    pinned: list[PopulationMember] = (),  # type: ignore[assignment]
    keys: tuple[str, ...] = ("fam",),
    budget_seconds: int | None = None,
) -> PopulationBasedSearch:
    """A search whose config spec names ``keys`` as the family knobs."""
    search = _make_search(
        members, policy=policy, pinned=pinned, budget_seconds=budget_seconds
    )
    search.config_spec = SimpleNamespace(  # type: ignore[misc]
        final_selection_family_keys=keys,
        backend=_BACKEND_WITHOUT_REGIME,
        compiler_default_config=None,
    )
    return search


@pytest.mark.cpu_only
@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("best", ["kernel", "alias", "minimized", "minimized_ok"])
def test_final_selection_holds_each_kernel_once(collapse: bool, best: str) -> None:
    """A population can end with a source alias beside its kernel (an initial
    population keeps its aliases, as do the differential-evolution and
    LLM-guided searches).  Where the search counts an alias as its kernel
    (``Backend.collapses_generated_source_aliases``) the final selection
    times the kernel once.  The search's best stands for its kernel under
    its own config: a member of the population that is an alias, or the
    config the finishing phase ended on after it reset settings the code
    does not depend on (a member with the kernel's function that is in no
    collection, with the status of the member the phase started from:
    ``"deduplicated"`` or ``"ok"``), is the kernel's entry, and a win
    returns that config, not the one the kernel was first timed under."""
    kernel = _member(32, 1.0)
    rival = _member(64, 1.1)
    alias = _member(128, 1.0)
    alias.fn = kernel.fn
    alias.status = "deduplicated"
    minimized = _member(256, 1.0)
    minimized.fn = kernel.fn
    minimized.status = "ok" if best == "minimized_ok" else "deduplicated"
    policy = FinalSelectionConfig(
        top_k=4, rounds=2, screen_rep_ms=0, thermal_warmup_ms=0
    )
    search = _make_search([kernel, rival], policy=policy)
    search.config_spec.backend = SimpleNamespace(
        default_final_selection_regime=lambda: None,
        collapses_generated_source_aliases=lambda config_spec: collapse,
    )
    search.benchmark_provider.settles_source_aliases = lambda: True
    search._kernels = {}
    search.population = [alias, kernel, rival]
    incumbent = {"kernel": kernel, "alias": alias}.get(best, minimized)
    measurer = _FakeMeasurer(lambda member, _n: member.perf)
    with (
        patch.dict(os.environ, _SHORTLIST_ALL),
        patch.object(search, "_final_selection_measurer", new=measurer),
    ):
        selected = search.final_rebenchmark_best(incumbent)

    if collapse:
        assert sorted(measurer.finalists, key=id) == sorted([incumbent, rival], key=id)
        assert selected is incumbent
    else:
        assert sorted(measurer.finalists, key=id) == sorted(
            {id(m): m for m in (kernel, rival, alias, incumbent)}.values(), key=id
        )


@pytest.mark.cpu_only
def test_final_selection_holds_a_kernel_that_is_not_the_best_once() -> None:
    """The rule is per kernel, not only for the search's best: a population
    that still holds an alias of another kernel (a rival and a second config
    of its code) gives the final selection that kernel once, under the
    config that holds it."""
    kernel = _member(32, 1.0)
    rival = _member(64, 1.1)
    rival_alias = _member(128, 1.1)
    rival_alias.fn = rival.fn
    rival_alias.status = "deduplicated"
    policy = FinalSelectionConfig(
        top_k=4, rounds=2, screen_rep_ms=0, thermal_warmup_ms=0
    )
    search = _make_search([kernel, rival], policy=policy)
    search.config_spec.backend = SimpleNamespace(
        default_final_selection_regime=lambda: None,
        collapses_generated_source_aliases=lambda config_spec: True,
    )
    search.benchmark_provider.settles_source_aliases = lambda: True
    search._kernels = {}
    search.population = [rival_alias, kernel, rival]
    measurer = _FakeMeasurer(lambda member, _n: member.perf)
    with (
        patch.dict(os.environ, _SHORTLIST_ALL),
        patch.object(search, "_final_selection_measurer", new=measurer),
    ):
        selected = search.final_rebenchmark_best(kernel)

    assert sorted(measurer.finalists, key=id) == sorted([kernel, rival], key=id)
    assert selected is kernel


@pytest.mark.cpu_only
@pytest.mark.parametrize("best", ["kernel", "alias", "minimized"])
def test_a_pinned_kernel_keeps_its_pin_under_the_config_that_stands_for_it(
    best: str,
) -> None:
    """A pinned config (a compiler seed, the default) wins a tie within the
    pinned tolerance.  Where the search's best is another config of the
    pinned kernel and stands for it in the final selection, the pin passes
    to that config: the kernel reads 1.000 against a rival's 0.995 and wins
    under whichever of its configs is the entry, as it does under the
    pinned config itself."""
    kernel = _member(32, 1.0)
    rival = _member(64, 1.1)
    alias = _member(128, 1.0)
    alias.fn = kernel.fn
    alias.status = "deduplicated"
    minimized = _member(256, 1.0)
    minimized.fn = kernel.fn
    policy = FinalSelectionConfig(top_k=4, rounds=1, screen_rep_ms=0)
    search = _make_search([kernel, rival], policy=policy, pinned=[kernel])
    search.config_spec.backend = SimpleNamespace(
        default_final_selection_regime=lambda: None,
        collapses_generated_source_aliases=lambda config_spec: True,
    )
    search.benchmark_provider.settles_source_aliases = lambda: True
    search._kernels = {}
    search.population = [alias, kernel, rival]
    incumbent = {"kernel": kernel, "alias": alias, "minimized": minimized}[best]
    readings = {id(kernel.fn): 1.000, id(rival.fn): 0.995}
    measurer = _FakeMeasurer(lambda member, _n: readings[id(member.fn)])
    with (
        patch.object(search, "_final_selection_measurer", new=measurer),
        patch.dict(
            os.environ,
            {
                **_SHORTLIST_ALL,
                "HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE": "0.01",
            },
        ),
    ):
        selected = search.final_rebenchmark_best(incumbent)

    assert sorted(measurer.finalists, key=id) == sorted([incumbent, rival], key=id)
    assert selected is incumbent


@pytest.mark.cpu_only
@pytest.mark.parametrize("kernel_of", ["failed", "under_test"])
def test_abandoned_final_selection_excludes_every_config_of_a_failed_kernel(
    kernel_of: str,
) -> None:
    """When a worker that survives its kill ends the final selection, the
    finalists that failed stay out of the fallback of ``_finalize``: the one
    that failed its warmup and the one under test.  Where the search drops
    source aliases the population can hold another config of such a
    finalist's kernel (its compiled function, ``"deduplicated"``, the
    kernel's reading), which the selection does not time.  That alias has a
    better reading than the config that is left, and is not returned
    either."""
    failed, alias, under_test, safe = members = [
        _member(16, 0.5),
        _member(32, 1.0),
        _member(64, 2.0),
        _member(128, 3.0),
    ]
    kernel = failed if kernel_of == "failed" else under_test
    alias.fn = kernel.fn
    alias.status = "deduplicated"
    alias.perfs[:] = kernel.perfs
    policy = FinalSelectionConfig(
        top_k=2,
        rounds=2,
        thermal_warmup_ms=100,
        screen_rep_ms=20,
        rep_ms=50,
        tiebreak_rounds=0,
    )
    # the history the final selection draws from holds no alias
    search = _make_search([failed, under_test, safe], policy=policy)
    search.population = list(members)
    search.finishing_rounds = 0
    search.config_spec.backend = SimpleNamespace(
        default_final_selection_regime=lambda: None,
        collapses_generated_source_aliases=lambda config_spec: True,
        generated_source_hash=lambda fn: None,
    )
    provider = _mock_worker_provider(search)
    provider.settles_source_aliases.return_value = True
    search._kernels = {}
    timed: list[PopulationMember] = []
    error = BenchmarkWorkerUnkillable("worker survived SIGKILL")

    def benchmark(fns: list[Callable[..., object]], **kwargs: object) -> list[object]:
        (member,) = (m for m in (failed, under_test, safe) if m.fn is fns[0])
        timed.append(member)
        if str(kwargs["desc"]).endswith("warmup"):
            return [IsolatedBenchmarkFailure("error")]
        if member is under_test:
            raise error
        return [member.perf]

    provider.benchmark_isolated.side_effect = benchmark

    def measurer(
        finalists: list[PopulationMember], selected_policy: FinalSelectionConfig
    ) -> _WorkerFinalSelectionMeasurer:
        return _WorkerFinalSelectionMeasurer(
            provider,
            [member.fn for member in finalists],
            private_copies=False,
            timeout_s=1.0,
        )

    with (
        patch.dict(os.environ, _SHORTLIST_ALL),
        _finalization_tail(search, measurer),
    ):
        config = search._finalize()

    # the warmup of the best finalist, then the window the worker survives
    assert timed[0] is failed
    assert timed[-1] is under_test
    # An alias of the failed kernel also loses its earlier reading.
    assert alias.perfs == kernel.perfs
    assert config == safe.config
    assert search._fallback_excluded_configs == {
        failed.config,
        under_test.config,
        alias.config,
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("missing", [None, "timeout"])
def test_final_selection_retains_raw_missing_readings(
    tmp_path: Path, missing: Literal["timeout"] | None
) -> None:
    stale = _member(32, 0.5)
    steady = _member(64, 1.0)
    policy = FinalSelectionConfig(
        top_k=2, rounds=2, screen_rep_ms=0, thermal_warmup_ms=0
    )
    search = _make_search([stale, steady], policy=policy)
    log_path = tmp_path / "final-selection"
    search.log = AutotuningLogger(
        Settings(autotune_log=str(log_path), autotune_log_details=True)
    )
    absent = None if missing is None else IsolatedBenchmarkFailure(missing)
    with (
        patch.object(
            search,
            "_final_selection_measurer",
            new=_FakeMeasurer(lambda member, _n: absent if member is stale else 0.9),
        ),
        search.log.autotune_tracing("PatternSearch"),
    ):
        selected = search.final_rebenchmark_best(stale)
    assert selected is steady
    assert stale.perfs == [0.5]
    assert steady.perfs == [1.0, 0.9]
    rows = [
        json.loads(line)
        for line in log_path.with_suffix(".trace.jsonl").read_text().splitlines()
    ]
    stale_rows = [
        row
        for row in rows
        if row["event"] == "rebenchmark" and row["config"]["block_sizes"] == [32]
    ]
    assert [row["status"] for row in stale_rows] == (
        [] if missing is None else ["timeout"]
    )
    assert all(row["perf_ms"] is None for row in stale_rows)


# The shortlist of ``_defending_default_selection``: (screen, rounds) readings
# in ms by the block size that names a member. The promoted default's kernel
# screens fourth and is the fastest in the rounds; blocks 112, 128 and 18 are
# other configs of that kernel, with the kernel's readings.
_DEFAULT_BLOCK = 16
_ALIAS_BLOCK = 112
_THIRD_BLOCK = 128
_REWRITTEN_BLOCK = 18
_DEFAULT_KERNEL_BLOCKS = (_DEFAULT_BLOCK, _ALIAS_BLOCK, _THIRD_BLOCK, _REWRITTEN_BLOCK)
_DEFENDING_READINGS = {
    **dict.fromkeys(_DEFAULT_KERNEL_BLOCKS, (1.04, 0.98)),
    32: (1.02, 1.02),  # the other pinned seed
    48: (1.00, 1.00),
    64: (1.01, 1.01),
    80: (1.08, 1.08),
    96: (1.09, 1.09),
}
_DEFENDING_POLICY = FinalSelectionConfig(
    top_k=2,
    rounds=2,
    thermal_warmup_ms=0,
    screen_warmup_ms=50,
    screen_rep_ms=200,
    tiebreak_rounds=0,
)
# The routes of ``_defending_default_selection`` on which the search never
# compiles the default's config, and all of its routes.
_UNCOMPILED_ROUTES = ("filtered", "rewritten", "skipped", "uncompilable")
_DEFENDING_ROUTES = (
    "earlier",
    "repaired",
    "later",
    "best",
    "ended",
    "unread",
    "retimed",
    "unpinned",
    "third",
    "ahead",
    "behind",
    "dropped",
    "members",
    "unrepaired",
    "unshortlisted",
    *_UNCOMPILED_ROUTES,
)


def _benchmark_without_compiling_default(
    search: PopulationBasedSearch, members: list[PopulationMember], route: str
) -> None:
    """Benchmark ``members``, which hold the function and the reading a
    timing of their config gives, as a search does it
    (``benchmark_population``, with its filter), without ever compiling the
    default's config, by ``route`` (one of ``_UNCOMPILED_ROUTES``): the
    user's ``autotune_config_filter`` drops it or rewrites it into block 18,
    which has the default's function, or the provider answers that the
    budget skipped it or that its compile failed."""
    timed = {
        member.config.block_sizes[0]: (member.fn, member.perf) for member in members
    }
    timed[_REWRITTEN_BLOCK] = timed[_DEFAULT_BLOCK]
    for member in members:
        member.perfs = []

    def benchmark(
        configs: list[helion.Config], **kwargs: object
    ) -> list[BenchmarkResult]:
        results = []
        for config in configs:
            block = config.block_sizes[0]
            if block == _DEFAULT_BLOCK:
                status: Literal["skipped", "error"] = (
                    "skipped" if route == "skipped" else "error"
                )
                results.append(
                    BenchmarkResult(config, _unset_fn, float("inf"), status, None)
                )
            else:
                results.append(BenchmarkResult(config, *timed[block], "ok", 1.0))
        return results

    def config_filter(config: helion.Config) -> helion.Config | None:
        if config.block_sizes[0] != _DEFAULT_BLOCK:
            return config
        if route == "rewritten":
            return helion.Config(block_sizes=[_REWRITTEN_BLOCK])
        return None

    search.benchmark_provider.benchmark = benchmark
    search.benchmark_provider.take_effective_source_repairs = dict
    search.config_gen = SimpleNamespace(flatten=lambda config: (config.block_sizes[0],))
    search._search_space_tracker = None
    if route in ("filtered", "rewritten"):
        search.settings.autotune_config_filter = config_filter
    search.benchmark_population(members)


def _defending_default_selection(
    route: str,
    *,
    collapse: bool,
    defends: bool = True,
    collapses_at_selection: bool | None = None,
    fails: Literal["screen", "round"] | None = None,
    screens: dict[int, float] | None = None,
) -> tuple[int, float, list[int], PopulationBasedSearch]:
    """The final selection of a search whose promoted default (block 16)
    generates the code of another config (block 112, 128 or 18), by
    ``route``:

    - ``"earlier"``: the other config was timed first and holds the kernel
      (a user seed is timed ahead of the compiler seeds), so the default is
      a source alias;
    - ``"repaired"``: the default timed out, and the other config, timed
      later with its code, repaired it;
    - ``"later"``: the default holds the kernel and the other config, a
      later pinned seed, repeats it;
    - ``"best"``: the default holds the kernel and the search ended on the
      other config of it;
    - ``"ended"``: as ``"earlier"``, and the search ended on the default,
      the alias;
    - ``"unread"``: as ``"earlier"``, in a search that then moves to the
      trace timer (``_read_on_settled_timer``). The trace reads the
      default's kernel in neither pass, so both of its configs leave the
      search, and a path comes back to the default's own config, which is
      timed;
    - ``"retimed"``: as ``"unread"``, but the path comes back to the
      kernel's code under a new config (block 128), which is timed, and
      never to the default's;
    - ``"unpinned"``: as ``"earlier"``, in a search that pins no seed
      (differential evolution from a random population). The other config
      is cut from the history on its first reading and replaced in the
      population, the default stays a member, and a comparison re-times
      the kernel to a reading that shortlists it;
    - ``"third"``: as ``"unpinned"``, but the default is replaced as well,
      and a later candidate that repeats the kernel's code (block 128)
      stays a member;
    - ``"ahead"``, ``"behind"``: as ``"unpinned"``, and such a later
      candidate is a member as well, ahead of the default in the population
      or behind it;
    - ``"dropped"``: in a search that pins no seed the default timed out
      and its member was replaced, so no member is left to repair when a
      later candidate (block 128) times its code;
    - ``"members"``: as ``"earlier"``, and the search ends with both configs
      in its population (an initial population keeps its aliases, as do
      the populations of the differential-evolution and LLM-guided
      searches);
    - ``"unrepaired"``: the default timed out and no config with its code
      was timed, so the search has no reading of its kernel;
    - ``"unshortlisted"``: as ``"unpinned"``, without the comparison: the
      kernel keeps its first reading, the slowest of the search, and a
      search without pins does not shortlist it;
    - ``"filtered"``, ``"skipped"``, ``"uncompilable"``: as ``"earlier"``,
      but the search never compiles the default's config: the user's
      ``autotune_config_filter`` drops it, the budget runs out before it,
      or its compile fails;
    - ``"rewritten"``: the user's filter rewrites the default's config into
      another one with its code (block 18), which the search times in its
      place.

    The members are settled and re-timed as a search does it
    (``_settle_benchmarked_members``, ``_apply_effective_source_repairs``,
    ``_read_on_settled_timer``, ``_rebenchmark_kernels``; on the routes
    without a compiled default, ``benchmark_population`` and the search's
    filter) on a backend that reports the generated source of a compiled
    function and drops source aliases where ``collapse`` (from the final
    selection on: where ``collapses_at_selection``, if given), and the
    selection is screened: the two fastest, the best pinned seed and the
    search's best go on to the rounds, which the default's kernel reaches
    only by defending or as that best. With ``fails`` the kernel's finalist
    fails a window of the selection: its ``"screen"`` window, or its second
    ``"round"``. ``screens`` replaces the screen reading of a block (the
    configs of the default's kernel otherwise screen alike).
    ``search.kernel.compile_config`` stands for a render in
    the autotuning process. Returns the block of the selected config, its
    reading, the blocks that ran the rounds in their order, and the
    search."""
    policy = _DEFENDING_POLICY
    sources: dict[object, str] = {}

    def member(block: int, perf: float) -> PopulationMember:
        # A compiled function has a generated source, and the configs of
        # the default's kernel generate one.
        made = _member(block, perf)
        code = _DEFAULT_BLOCK if block in _DEFAULT_KERNEL_BLOCKS else block
        sources[made.fn] = f"source of block {code}"
        return made

    default = member(_DEFAULT_BLOCK, 2.0)
    other = member(_ALIAS_BLOCK, 2.0)
    seed = member(32, 1.9)
    rest = [member(48, 1.8), member(64, 1.7), member(80, 1.6)]
    best = member(96, 1.5)
    order = [default, seed, *rest, best]
    pinned = [default, seed]
    without_pins = ("unpinned", "third", "ahead", "behind", "unshortlisted")
    unpinned = route in (*without_pins, "dropped")
    on_trace = route in ("unread", "retimed")
    if route in ("earlier", "ended", "members", "unread", "retimed", *without_pins):
        default.fn, default.status = other.fn, "deduplicated"
        order.insert(0, other)
        pinned.insert(0, other)
        if route == "ended":
            default.perfs, other.perfs = [1.4], [1.4]
            best = default
    elif route == "repaired":
        default.perfs, default.status = [float("inf")], "timeout"
        order.insert(1, other)
        pinned.insert(1, other)
    elif route == "later":
        other.fn, other.status = default.fn, "deduplicated"
        order.insert(1, other)
        pinned.insert(1, other)
    elif route == "best":
        other.fn, other.status, other.perfs = default.fn, "deduplicated", [1.4]
        order.append(other)
        best = other
    elif route in ("dropped", "unrepaired"):
        default.perfs, default.status = [float("inf")], "timeout"
    elif route != "rewritten":
        assert route in _UNCOMPILED_ROUTES, route
        order.insert(0, other)
        pinned.insert(0, other)
    if unpinned:
        pinned.clear()

    search = _make_search([best], policy=policy)
    search._benchmarked_members = ConfigCache()
    search._pinned_finalist_members = ConfigCache()
    search._pinned_finalist_configs = ConfigSet()
    search._kernels = {}
    search._compiler_seed_members = []
    search._terminal_refinement_members = None
    collapsing = [collapse]
    search.config_spec.backend = SimpleNamespace(
        default_final_selection_regime=lambda: None,
        collapses_generated_source_aliases=lambda config_spec: collapsing[0],
        generated_source_hash=sources.get,
        autotune_config_is_viable=lambda config_spec, config: True,
    )
    search.benchmark_provider.settles_source_aliases = lambda: True
    search.benchmark_provider.invalidate_effective_source_hash = Mock()
    # what a render of the default's config in this process would return
    search.kernel.compile_config = Mock(return_value=default.fn)
    search.pin_finalist_configs([member.config for member in pinned])
    if defends:
        # what ``_prepare`` resolves on a backend that asks
        search._defending_default = default.config

    windows: dict[int, int] = {}

    def model(member: PopulationMember, window_number: int) -> object:
        # a finalist's first window is its screen window, the next ones
        # are its rounds
        block = member.config.block_sizes[0]
        screen, steady = _DEFENDING_READINGS[block]
        window = windows[block] = windows.get(block, -1) + 1
        failing = {"screen": 0, "round": 2}.get(fails or "")
        if block in _DEFAULT_KERNEL_BLOCKS and window == failing:
            return IsolatedBenchmarkFailure("error")
        return (screens or {}).get(block, screen) if window == 0 else steady

    def rebenchmark(members: list[PopulationMember], **kwargs: object) -> None:
        # The readings of a re-timing. On the trace, which reads 4 us below
        # the events and never reads the default's kernel. Otherwise that
        # kernel reads 1.55, below the first window of the config that
        # holds it, and the others read what they read before.
        for member in members:
            if member.fn is not other.fn:
                member.perfs.append(member.perf - 0.004 * on_trace)
            elif not on_trace:
                member.perfs.append(1.55)
        search._refresh_benchmarked_members_after_rebenchmark(members)

    def repair(failed: PopulationMember, by: PopulationMember) -> None:
        # what the provider reports once ``by`` has timed the code of
        # ``failed``, applied to the members the search still has
        repairs: ConfigCache[BenchmarkResult] = ConfigCache()
        repairs[failed.config] = BenchmarkResult(
            config=failed.config,
            fn=by.fn,
            perf=by.perf,
            status="deduplicated",
            compile_time=None,
        )
        search._apply_effective_source_repairs(repairs, [by])

    measurer = _FakeMeasurer(model)
    # the history holds every config, or the best five of a search without pins
    history = "5" if unpinned else "12"
    with (
        patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": history}),
        patch.object(search, "_final_selection_measurer", new=measurer),
        patch.object(search, "rebenchmark", side_effect=rebenchmark),
    ):
        search.population = list(order)
        if route in _UNCOMPILED_ROUTES:
            _benchmark_without_compiling_default(search, order, route)
        else:
            search._settle_benchmarked_members(order, order)
        # later generations replaced the initial population
        population = [best, rest[-1]]
        if route == "repaired":
            repair(default, other)
        elif on_trace:
            # two passes on the trace, neither of which reads the kernel
            assert search._read_on_settled_timer(order)
            assert other not in order
            assert default not in order
            # a path comes back to the kernel's code, under the default's
            # config or under a new one: a candidate of its own
            again = member(_DEFAULT_BLOCK if route == "unread" else _THIRD_BLOCK, 1.95)
            search._settle_benchmarked_members([again], [again])
        elif route == "dropped":
            # the default's child replaced it, and a later candidate times
            # its code to the second-best reading of the history's five
            search.population = [best, *rest]
            later = member(_THIRD_BLOCK, 1.55)
            search._settle_benchmarked_members([later], [later])
            repair(default, later)
            population = [best, later, rest[0], rest[1]]
        elif unpinned:
            # the first window of the config that holds the kernel read
            # the slowest of seven: no entry in a history of five
            assert other.config not in search._benchmarked_members
            if route != "unshortlisted":
                # the default is compared with its child
                search._rebenchmark_kernels([default, rest[0]])
            population = [best, default, rest[0], rest[1]]
            if route in ("third", "ahead", "behind"):
                third = member(_THIRD_BLOCK, other.perf)
                third.fn, third.status = other.fn, "deduplicated"
                search._settle_benchmarked_members([third], [third])
                if route == "third":
                    population[1] = third
                else:
                    population.insert(1 if route == "ahead" else 2, third)
        elif route == "members":
            population = [best, other, default, rest[-1]]
        elif route == "unrepaired":
            population = [best, default, rest[-1]]
        search.population = population
        if collapses_at_selection is not None:
            collapsing[0] = collapses_at_selection
        selected = search.final_rebenchmark_best(best)
    rounds = [
        window[1].config.block_sizes[0]
        for window in measurer.windows
        if window[2:] == (policy.warmup_ms, policy.rep_ms)
    ]
    return (
        selected.config.block_sizes[0],
        selected.perf,
        list(dict.fromkeys(rounds)),
        search,
    )


@pytest.mark.cpu_only
class TestFinalSelection(TestCase):
    def test_median_of_rounds_ignores_a_bimodal_flip(self) -> None:
        # The search's single reading favours B (a lucky 0.95 ms); the steady
        # windows say A is 3% faster, except for one bimodal +8% flip on A.
        fast = _member(32, 1.00)
        lucky = _member(64, 0.95)
        truth = {id(fast): 1.00, id(lucky): 1.03}
        policy = FinalSelectionConfig(
            top_k=4, rounds=3, screen_rep_ms=0, thermal_warmup_ms=1000
        )
        search = _make_search([lucky, fast], policy=policy)

        def model(member: PopulationMember, window_number: int) -> float:
            reading = truth[id(member)]
            if member is fast and window_number == 3:
                reading *= 1.08
            return reading

        measurer = _FakeMeasurer(model)
        with patch.object(search, "_final_selection_measurer", new=measurer):
            selected = search.final_rebenchmark_best(lucky)

        self.assertIs(selected, fast)
        self.assertEqual(selected.perf, 1.00)
        self.assertEqual(lucky.perf, 1.03)
        # The phase settled the clocks on the incumbent before any window.
        self.assertEqual(measurer.windows[0], ("warm", lucky, 1000, 0))
        rounds = [window for window in measurer.windows if window[0] == "measure"]
        self.assertEqual(len(rounds), 6)
        # finalists are ordered by the search's numbers; rounds alternate
        self.assertEqual(measurer.measured(), [lucky, fast, fast, lucky, lucky, fast])
        self.assertTrue(
            all(window[2:] == (policy.warmup_ms, policy.rep_ms) for window in rounds)
        )
        self.assertEqual(measurer.entered, 1)
        self.assertEqual(measurer.exited, 1)
        self.assertEqual(measurer.policies, [policy])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["finalists"], 2)
        rows = _rows(search)
        self.assertEqual(rows[0]["median_ms"], 1.00)
        self.assertEqual(rows[0]["rounds_ms"], [1.00, 1.08, 1.00])
        self.assertIsNone(rows[0]["disqualified"])

    def test_the_record_counts_a_preludes_steps_only_behind_one(self) -> None:
        """A search timed alone records what it always did; behind a prelude
        (``benchmark_prelude.timed_behind``) the record also counts the
        earlier kernel calls its windows ran behind."""

        def record(prelude: BenchmarkPrelude | None) -> dict[str, object]:
            fast, slow = _member(32, 1.00), _member(64, 1.10)
            policy = FinalSelectionConfig(
                top_k=4, rounds=3, screen_rep_ms=0, thermal_warmup_ms=1000
            )
            search = _make_search([fast, slow], policy=policy)
            search._benchmark_prelude = prelude
            readings = {id(fast): 1.00, id(slow): 1.10}
            measurer = _FakeMeasurer(lambda member, window: readings[id(member)])
            with patch.object(search, "_final_selection_measurer", new=measurer):
                self.assertIs(search.final_rebenchmark_best(fast), fast)
            metrics = search._autotune_metrics.final_selection
            assert metrics is not None
            return metrics

        alone = record(None)
        self.assertNotIn("prelude_steps", alone)
        step = PreludeStep(len, ((),))
        behind = record(BenchmarkPrelude((step, step), ()))
        self.assertEqual(behind["prelude_steps"], 2)
        self.assertEqual(behind.keys() - {"prelude_steps"}, alone.keys())

    def test_bank_cycle_ties_on_the_timer_grid_break_by_the_mean_of_rounds(
        self,
    ) -> None:
        # Windows of one captured cycle read on the event timer's grid: both
        # finalists' medians are the same step, and the first of them took
        # the next step in a round.
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=4,
            thermal_warmup_ms=0,
            screen_rep_ms=0,
            tiebreak_rounds=0,
        )
        gridded = ([2.0, 2.0, 3.0, 2.0], [2.0, 2.0, 2.0, 2.0])
        level = ([2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0])
        # (input banks, rounds, pinned finalists, the pick). Every compiler
        # seed is pinned, so the tie-break has to hold among pinned
        # finalists and against one: with rotating banks the lower mean wins
        # whichever of the two is pinned, and a pinned seed still wins a tie
        # the mean cannot break. Any other regime ranks by the median
        # alone: the first of the tied finalists, or the pinned one.
        for banks, rounds, pinned, winner in (
            (3, gridded, (), 1),
            (3, gridded, (0, 1), 1),
            (3, gridded, (0,), 1),
            (3, gridded, (1,), 1),
            (3, level, (1,), 1),
            (3, level, (), 0),
            (1, gridded, (), 0),
            (1, gridded, (0, 1), 0),
            (1, gridded, (1,), 1),
        ):
            members = [_member(32, 1.0), _member(64, 1.5)]
            readings = {
                id(member): values
                for member, values in zip(members, rounds, strict=True)
            }
            taken: dict[int, int] = {}

            def model(member: PopulationMember, window_number: int) -> float:
                index = taken.get(id(member), 0)  # noqa: B023
                taken[id(member)] = index + 1  # noqa: B023
                return readings[id(member)][index]  # noqa: B023

            search = _make_search(members, policy=policy)
            search._input_bank_count = banks
            measurer = _FakeMeasurer(model)
            with patch.object(search, "_final_selection_measurer", new=measurer):
                chosen = search._run_final_selection(
                    members,
                    {members[index].config for index in pinned},
                    members[0],
                    policy,
                )
            self.assertIs(chosen, members[winner], (banks, rounds, pinned))
            self.assertEqual([member.perf for member in members], [2.0, 2.0])

    def test_bank_cycle_ties_break_by_the_mean_of_rounds_where_the_second_column_selects(
        self,
    ) -> None:
        # Under an explicit target regime the second column selects, by the
        # same pick as the ranking column: with rotating banks the mean of
        # that column's rounds breaks its ties, through the fastest
        # finalist, the backend's preference and the pinned seed. (The
        # built-in benchmark provider refuses a second regime together with
        # rotating banks; the pick does not rely on that.)
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            screen_rep_ms=0,
            tiebreak_rounds=4,
        )
        gridded = ([2.0, 2.0, 3.0, 2.0], [2.0, 2.0, 2.0, 2.0])
        # (input banks, pinned finalists, the pick): as in the ranking
        # column, the lower mean wins whichever finalist is pinned, and
        # without banks the first of the tied finalists or the pinned one.
        for banks, pinned, winner in (
            (3, (), 1),
            (3, (0, 1), 1),
            (3, (0,), 1),
            (1, (), 0),
            (1, (0, 1), 0),
            (1, (1,), 1),
        ):
            members = [_member(32, 1.0), _member(64, 1.5)]
            readings = dict(zip(map(id, members), gridded, strict=True))
            taken: dict[int, int] = {}

            def second(member: PopulationMember, window_number: int) -> float:
                index = taken.get(id(member), 0)  # noqa: B023
                taken[id(member)] = index + 1  # noqa: B023
                return readings[id(member)][index]  # noqa: B023

            search = _make_search(members, policy=policy)
            search._input_bank_count = banks
            measurer = _FakeMeasurer(
                lambda member, window: 1.0, second_model=second, regime_label="replay"
            )
            with (
                patch.dict(os.environ),
                patch.object(search, "_final_selection_measurer", new=measurer),
            ):
                _clear_regime_envs()
                os.environ["HELION_AUTOTUNE_TARGET_REGIME"] = "off"
                chosen = search._run_final_selection(
                    members,
                    {members[index].config for index in pinned},
                    members[0],
                    policy,
                )
            self.assertEqual(
                [regime for regime, *_ in measurer.second_windows], ["off"] * 8
            )
            self.assertIs(chosen, members[winner], (banks, pinned))
            self.assertEqual([member.perf for member in members], [2.0, 2.0])

    def test_promoted_default_runs_the_rounds_where_the_backend_asks(self) -> None:
        # Six finalists, so the shortlist is screened: one window each, of
        # which the two fastest, the best pinned seed and the incumbent go on
        # to the rounds. The kernel's promoted default is a pinned seed that
        # screens fourth and is the fastest finalist in the rounds.
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            screen_warmup_ms=50,
            screen_rep_ms=200,
            tiebreak_rounds=0,
        )
        screens = [1.04, 1.02, 1.00, 1.01, 1.08, 1.09]
        steady = [0.98, 1.02, 1.00, 1.01, 1.08, 1.09]
        for defends in (False, True):
            members = [_member(16 * (i + 1), 2.0 - 0.1 * i) for i in range(6)]
            default, seed, incumbent = members[0], members[1], members[5]
            taken: dict[int, int] = {}

            def model(member: PopulationMember, window_number: int) -> float:
                index = members.index(member)  # noqa: B023
                first = id(member) not in taken  # noqa: B023
                taken[id(member)] = 1  # noqa: B023
                return (screens if first else steady)[index]

            search = _make_search(members, policy=policy, pinned=[default, seed])
            if defends:
                # what ``_prepare`` resolves on a backend that asks
                search._defending_default = default.config
            measurer = _FakeMeasurer(model)
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
            ):
                selected = search.final_rebenchmark_best(incumbent)
            rounds = [
                window[1]
                for window in measurer.windows
                if window[2:] == (policy.warmup_ms, policy.rep_ms)
            ]
            survivors = [members[2], members[3], seed, incumbent]
            if defends:
                # The default is timed in the same windows as the pick and
                # wins them.
                self.assertEqual(rounds[:5], [*survivors, default])
                self.assertIs(selected, default)
            else:
                # Cut at the screen behind the other pinned seed: never
                # compared with the config the selection returns.
                self.assertEqual(rounds[:4], survivors)
                self.assertNotIn(default, rounds)
                self.assertIs(selected, members[2])
        # The time estimate counts the defending finalist.
        self.assertEqual(policy.finalists(12), 6)
        self.assertEqual(policy.finalists(12, 1), 7)
        self.assertEqual(policy.finalists(5, 1), 5)
        self.assertGreater(
            policy.estimated_seconds(12, 1), policy.estimated_seconds(12)
        )
        search = _make_search(members, policy=policy)
        self.assertEqual(search._defending_finalists(), 0)
        search._defending_default = default.config
        self.assertEqual(search._defending_finalists(), 1)

    def test_a_search_starts_with_its_default_resolved_and_no_source_learned(
        self,
    ) -> None:
        # ``_prepare`` runs at the start of every ``autotune()`` of a search:
        # the defending default is the one the search resolves then, and
        # the source it knows that default's kernel by is learned from the
        # members that run settles, not kept from an earlier one.
        search = _make_search([_member(_DEFAULT_BLOCK, 1.0)], policy=None)
        search._terminal_refinement_members = ConfigCache()
        default = helion.Config(block_sizes=[_DEFAULT_BLOCK])
        search._defending_source = "what an earlier run of this search learned"
        with (
            patch.object(base_search_module.BaseSearch, "_prepare"),
            patch.object(search, "_resolve_defending_default", return_value=default),
        ):
            search._prepare()
        self.assertIs(search._defending_default, default)
        self.assertIsNone(search._defending_source)

    def test_defending_default_follows_its_kernel_to_an_earlier_config(self) -> None:
        # A backend that has its default defend also drops source aliases
        # (CuTe does both). A config timed before the default with the same
        # generated code holds the kernel, the default is its alias, and the
        # final selection knows the kernel under the earlier config alone.
        # The default's kernel still runs the rounds, under that config.
        selected, perf, rounds, search = _defending_default_selection(
            "earlier", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _ALIAS_BLOCK])
        self.assertEqual((selected, perf), (_ALIAS_BLOCK, 0.98))
        # The search knows the kernel by the source the default's config
        # generates, which the alias told it; the default is still the
        # default.
        self.assertEqual(search._defending_source, "source of block 16")
        assert search._defending_default is not None
        self.assertEqual(search._defending_default.block_sizes, [_DEFAULT_BLOCK])
        self.assertEqual(search._defending_finalists(), 1)
        # Without the rule the kernel is cut at the screen, behind the other
        # pinned seed, and a slower config is returned.
        selected, perf, rounds, _ = _defending_default_selection(
            "earlier", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96])
        self.assertEqual((selected, perf), (48, 1.00))
        # A search that keeps its aliases (several argument sets,
        # torch.distributed) times the default as a candidate of its own,
        # and it defends under its own config.
        for defends, expected in (
            (True, [48, 64, 32, 96, _DEFAULT_BLOCK]),
            (False, None),
        ):
            selected, perf, rounds, search = _defending_default_selection(
                "earlier", collapse=False, defends=defends
            )
            if expected is None:
                self.assertEqual(rounds, [48, 64, 32, 96])
                self.assertEqual((selected, perf), (48, 1.00))
            else:
                self.assertEqual(rounds, expected)
                self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))
                assert search._defending_default is not None
                self.assertEqual(
                    search._defending_default.block_sizes, [_DEFAULT_BLOCK]
                )
                # (such a search learns no source: a config is a kernel)
                self.assertIsNone(search._defending_source)

    def test_defending_default_follows_its_kernel_to_the_config_that_repaired_it(
        self,
    ) -> None:
        # The default failed (a timeout) and a later config with its code
        # was timed: the default is repaired as an alias of that config,
        # which holds the kernel and runs the rounds for it.
        selected, perf, rounds, search = _defending_default_selection(
            "repaired", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _ALIAS_BLOCK])
        self.assertEqual((selected, perf), (_ALIAS_BLOCK, 0.98))
        self.assertEqual(search._defending_source, "source of block 16")
        selected, perf, rounds, _ = _defending_default_selection(
            "repaired", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96])
        self.assertEqual((selected, perf), (48, 1.00))
        # Where aliases stay candidates, the repaired default is one.
        selected, perf, rounds, _ = _defending_default_selection(
            "repaired", collapse=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _DEFAULT_BLOCK])
        self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))

    def test_defending_default_that_holds_its_kernel_keeps_its_config(self) -> None:
        # The default was timed first; a later pinned seed that repeats its
        # code is the alias and passes its pin to the default, which defends
        # under its own config.
        selected, perf, rounds, search = _defending_default_selection(
            "later", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _DEFAULT_BLOCK])
        self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))
        assert search._defending_default is not None
        self.assertEqual(search._defending_default.block_sizes, [_DEFAULT_BLOCK])
        selected, perf, rounds, _ = _defending_default_selection(
            "later", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96])
        self.assertEqual((selected, perf), (48, 1.00))

    def test_default_kernel_runs_the_rounds_under_the_config_a_search_ended_on(
        self,
    ) -> None:
        # The search's best is another config of the default's kernel. It
        # stands for the kernel in the final selection, as the incumbent,
        # which runs the rounds whatever it screens: the default's kernel is
        # timed there with or without the rule, and a win returns the
        # config the search ended on.
        for defends in (True, False):
            selected, perf, rounds, _ = _defending_default_selection(
                "best", collapse=True, defends=defends
            )
            self.assertEqual(rounds, [48, 64, 32, _ALIAS_BLOCK])
            self.assertEqual((selected, perf), (_ALIAS_BLOCK, 0.98))

    def test_default_defends_under_its_own_config_once_the_trace_dropped_its_kernel(
        self,
    ) -> None:
        # A search of a short kernel moves to the trace timer after its
        # initial population. The config that held the default's kernel was
        # read in neither pass and left with the default; the search then
        # timed the default's own config, under which the kernel runs the
        # rounds. The source the search knows the kernel by outlives the
        # move.
        selected, perf, rounds, search = _defending_default_selection(
            "unread", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _DEFAULT_BLOCK])
        self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))
        self.assertEqual(search._defending_source, "source of block 16")
        self.assertEqual(search._defending_finalists(), 1)
        selected, perf, rounds, _ = _defending_default_selection(
            "unread", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96])
        self.assertEqual((selected, perf), (48, 1.00))
        # Where aliases stay candidates the default's own config defends.
        selected, perf, rounds, search = _defending_default_selection(
            "unread", collapse=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _DEFAULT_BLOCK])
        self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))
        self.assertIsNone(search._defending_source)

    def test_default_kernel_defends_under_the_config_that_timed_its_code_again(
        self,
    ) -> None:
        # As above, but the search comes back to the kernel's code under a
        # new config and never to the default's. The compiled function is a
        # new one and the config is neither the default's nor the one that
        # held the kernel: the generated source says it is the default's
        # kernel, which runs the rounds under the new config.
        selected, perf, rounds, search = _defending_default_selection(
            "retimed", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 32, 96, _THIRD_BLOCK])
        self.assertEqual((selected, perf), (_THIRD_BLOCK, 0.98))
        self.assertEqual(search._defending_source, "source of block 16")
        selected, perf, rounds, _ = _defending_default_selection(
            "retimed", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 32, 96])
        self.assertEqual((selected, perf), (48, 1.00))

    def test_default_defends_as_an_alias_once_the_holder_of_its_kernel_left(
        self,
    ) -> None:
        # Differential evolution from a random population pins no seed.
        # The config that holds the default's kernel left the history and
        # the population, where the default, its alias, stays: the kernel
        # is shortlisted under the default's own config and runs the rounds
        # under it.
        selected, perf, rounds, search = _defending_default_selection(
            "unpinned", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 96, _DEFAULT_BLOCK])
        self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))
        self.assertEqual(len(search._pinned_finalist_configs), 0)
        self.assertEqual(search._defending_finalists(), 1)
        selected, perf, rounds, _ = _defending_default_selection(
            "unpinned", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 96])
        self.assertEqual((selected, perf), (48, 1.00))
        selected, perf, rounds, _ = _defending_default_selection(
            "unpinned", collapse=False
        )
        self.assertEqual(rounds, [48, 64, 96, _DEFAULT_BLOCK])
        self.assertEqual((selected, perf), (_DEFAULT_BLOCK, 0.98))

    def test_default_kernel_defends_under_a_config_that_only_repeats_its_code(
        self,
    ) -> None:
        # In a search without pins both the default and the config that
        # holds its kernel left, and the kernel is shortlisted under a later
        # candidate that repeats its code: a config that is neither the
        # default's nor one the default was ever settled against. It has
        # the default's generated source, so the kernel runs the rounds
        # under it.
        selected, perf, rounds, search = _defending_default_selection(
            "third", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 96, _THIRD_BLOCK])
        self.assertEqual((selected, perf), (_THIRD_BLOCK, 0.98))
        self.assertEqual(len(search._pinned_finalist_configs), 0)
        # Without the rule the kernel is screened under that config and cut.
        third = canonical_config_id(helion.Config(block_sizes=[_THIRD_BLOCK]))
        selected, perf, rounds, search = _defending_default_selection(
            "third", collapse=True, defends=False
        )
        self.assertEqual(
            [
                (row["screen_ms"], row["survived"])
                for row in _shortlist_rows(search)
                if row["config_id"] == third
            ],
            [(1.04, False)],
        )
        self.assertEqual(rounds, [48, 64, 96])
        self.assertEqual((selected, perf), (48, 1.00))

    def test_default_kernel_defends_under_a_repeat_listed_ahead_of_the_default(
        self,
    ) -> None:
        # A search without pins whose population holds the default and a
        # later repeat of its code, the config that held the kernel gone
        # from history and population. The kernel's one entry in the final
        # selection is the first of the two in the population. Either
        # defends: the kernel runs the rounds once, under the config it is
        # listed under.
        for route, block, behind in (
            ("ahead", _THIRD_BLOCK, _DEFAULT_BLOCK),
            ("behind", _DEFAULT_BLOCK, _THIRD_BLOCK),
        ):
            selected, perf, rounds, search = _defending_default_selection(
                route, collapse=True
            )
            self.assertEqual(rounds, [48, 64, 96, block], route)
            self.assertEqual((selected, perf), (block, 0.98), route)
            self.assertEqual(len(search._pinned_finalist_configs), 0)
            # both configs are members, and the shortlist has the kernel once
            members = [member.config.block_sizes[0] for member in search.population]
            self.assertLess(members.index(block), members.index(behind), route)
            listed = [
                canonical_config_id(helion.Config(block_sizes=[kernel_block]))
                for kernel_block in _DEFAULT_KERNEL_BLOCKS
            ]
            self.assertEqual(
                sum(row["config_id"] in listed for row in _shortlist_rows(search)),
                1,
                route,
            )
            selected, perf, rounds, _ = _defending_default_selection(
                route, collapse=True, defends=False
            )
            self.assertEqual(rounds, [48, 64, 96], route)
            self.assertEqual((selected, perf), (48, 1.00), route)

    def test_default_kernel_defends_after_the_failed_default_left_the_search(
        self,
    ) -> None:
        # In a search without pins the default's timing failed and its
        # member was replaced before a later candidate timed its code, so
        # the search has no member under the default's config to repair.
        # The failed member's compiled function had told it the default's
        # source, and the later candidate defends.
        selected, perf, rounds, search = _defending_default_selection(
            "dropped", collapse=True
        )
        self.assertEqual(rounds, [48, 64, 96, _THIRD_BLOCK])
        self.assertEqual((selected, perf), (_THIRD_BLOCK, 0.98))
        self.assertEqual(search._defending_source, "source of block 16")
        selected, perf, rounds, _ = _defending_default_selection(
            "dropped", collapse=True, defends=False
        )
        self.assertEqual(rounds, [48, 64, 96])
        self.assertEqual((selected, perf), (48, 1.00))

    def test_a_default_the_search_never_compiled_defends_nothing(self) -> None:
        # What the rule does not cover. The search learns the default's
        # source from a member it compiled under the default's config and
        # renders nothing to learn it. Where the user's filter drops or
        # rewrites that config, the budget skips it or its compile fails,
        # the search does not know that another config (a user seed timed
        # first; the config the filter returned) has the default's code:
        # that kernel is screened like any finalist and cut, as it is
        # without the rule. (``"earlier"`` is the same search with the
        # default compiled: there the seed's config defends.)
        for route in _UNCOMPILED_ROUTES:
            block = _REWRITTEN_BLOCK if route == "rewritten" else _ALIAS_BLOCK
            listed = canonical_config_id(helion.Config(block_sizes=[block]))
            for defends in (True, False):
                selected, perf, rounds, search = _defending_default_selection(
                    route, collapse=True, defends=defends
                )
                self.assertEqual(
                    [
                        (row["screen_ms"], row["survived"])
                        for row in _shortlist_rows(search)
                        if row["config_id"] == listed
                    ],
                    [(1.04, False)],
                    route,
                )
                self.assertEqual(rounds, [48, 64, 32, 96], route)
                self.assertEqual((selected, perf), (48, 1.00), route)
                self.assertIsNone(search._defending_source, route)
                search.kernel.compile_config.assert_not_called()

    def test_a_finalist_of_the_default_kernel_that_fails_is_out_like_any_other(
        self,
    ) -> None:
        # The rule adds a live finalist to the rounds and changes nothing
        # else about it. A finalist of the default's kernel that fails its
        # screen window is not alive, and nothing defends. One that defends
        # and fails a round is disqualified like any finalist that misses
        # one, and the selection returns what it returns without the rule.
        for route, block, others in (
            ("earlier", _ALIAS_BLOCK, [48, 64, 32, 96]),
            ("third", _THIRD_BLOCK, [48, 64, 96]),
        ):
            listed = canonical_config_id(helion.Config(block_sizes=[block]))
            selected, perf, rounds, search = _defending_default_selection(
                route, collapse=True, fails="screen"
            )
            self.assertEqual(
                [
                    (row["screen_status"], row["survived"])
                    for row in _shortlist_rows(search)
                    if row["config_id"] == listed
                ],
                [("error", False)],
                route,
            )
            self.assertEqual(rounds, others, route)
            self.assertEqual((selected, perf), (48, 1.00), route)
            selected, perf, rounds, search = _defending_default_selection(
                route, collapse=True, fails="round"
            )
            self.assertEqual(rounds, [*others, block], route)
            self.assertEqual(
                [
                    (row["rounds_ms"], row["median_ms"], row["disqualified"])
                    for row in _rows(search)
                    if row["config_id"] == listed
                ],
                [([0.98], None, "error")],
                route,
            )
            self.assertEqual((selected, perf), (48, 1.00), route)

    def test_defending_defaults_finalist_is_flagged_in_the_table_and_its_rows(
        self,
    ) -> None:
        # The finalist that runs the rounds for the default's kernel says so
        # in its row and its line: in a search that pins no seed it is no
        # pinned seed, incumbent or family's, and nothing else told why it
        # ran. A search whose default does not defend has neither the flag
        # nor the mark.
        for route, block, defends in (
            ("earlier", _ALIAS_BLOCK, True),
            ("unpinned", _DEFAULT_BLOCK, True),
            ("earlier", _ALIAS_BLOCK, False),
        ):
            case = (route, defends)
            with patch.object(AutotuningLogger, "__call__", autospec=True) as said:
                *_, rounds, search = _defending_default_selection(
                    route, collapse=True, defends=defends
                )
            (table,) = [
                str(call.args[1])
                for call in said.call_args_list
                if str(call.args[1]).startswith("Final selection:")
            ]
            header, *lines = table.splitlines()
            defender = canonical_config_id(helion.Config(block_sizes=[block]))
            rows = {row["config_id"]: row for row in _rows(search)}
            shortlist = {row["config_id"]: row for row in _shortlist_rows(search)}
            legend = "(* selected, P pinned seed, F family quota"
            if not defends:
                self.assertNotIn(block, rounds, case)
                self.assertTrue(header.endswith(legend + "):"), case)
                for row in (*rows.values(), *shortlist.values()):
                    self.assertNotIn("defending_default", row, case)
                continue
            self.assertEqual(rounds[-1], block, case)
            self.assertTrue(header.endswith(legend + ", D defending default):"), case)
            for listed in (rows, shortlist):
                self.assertEqual(
                    [cid for cid, row in listed.items() if row["defending_default"]],
                    [defender],
                    case,
                )
            row = rows[defender]
            self.assertFalse(row["incumbent"] or row["family_quota"], case)
            self.assertEqual(row["pinned"], route == "earlier", case)
            # the fourth column of the marks, on that finalist's line alone
            (line,) = [line for line in lines if line.endswith(defender)]
            self.assertEqual(line[3:6], "P D" if row["pinned"] else "  D", case)
            self.assertEqual([other[5] for other in lines].count("D"), 1, case)

    def test_defending_default_adds_at_most_one_finalist_to_the_rounds(self) -> None:
        # The time estimate counts one defending finalist
        # (``_defending_finalists``): the rule takes the best-ranked finalist
        # that stands for the default's kernel. So on every route, in a
        # search that drops source aliases and in one that keeps them, the
        # rounds of a search with the rule are those of the same search
        # without it plus at most one finalist, of the default's kernel.
        #
        # The config that finalist is listed under where aliases are
        # dropped. None: the kernel runs the rounds anyway, as the search's
        # best (``"best"``, ``"ended"``), it is no finalist
        # (``"unrepaired"``, ``"unshortlisted"``), or the search never
        # compiled the default.
        under = {
            "earlier": _ALIAS_BLOCK,
            "repaired": _ALIAS_BLOCK,
            "later": _DEFAULT_BLOCK,
            "best": None,
            "ended": None,
            "unread": _DEFAULT_BLOCK,
            "retimed": _THIRD_BLOCK,
            "unpinned": _DEFAULT_BLOCK,
            "third": _THIRD_BLOCK,
            "ahead": _THIRD_BLOCK,
            "behind": _DEFAULT_BLOCK,
            "dropped": _THIRD_BLOCK,
            "members": _ALIAS_BLOCK,
            "unrepaired": None,
            "unshortlisted": None,
            **dict.fromkeys(_UNCOMPILED_ROUTES),
        }
        self.assertEqual(tuple(under), _DEFENDING_ROUTES)
        # Where aliases are kept only the default's own config defends: on
        # these routes such a search ends with a live finalist under it
        # that is not its best.
        own = {
            "earlier",
            "repaired",
            "later",
            "best",
            "unread",
            "unpinned",
            "ahead",
            "behind",
            "members",
        }
        # the most finalists the plan counts for the rounds (the spec of
        # these searches names no family knobs, so none is a family's)
        plan = dataclasses.replace(_DEFENDING_POLICY, family_finalists=0)
        kernel = {
            canonical_config_id(helion.Config(block_sizes=[block]))
            for block in _DEFAULT_KERNEL_BLOCKS
        }
        for route, block in under.items():
            for collapse in (True, False):
                case = (route, collapse)
                *_, without, plain = _defending_default_selection(
                    route, collapse=collapse, defends=False
                )
                *_, rounds, search = _defending_default_selection(
                    route, collapse=collapse
                )
                if collapse:
                    added = block
                else:
                    added = _DEFAULT_BLOCK if route in own else None
                self.assertEqual(
                    rounds, without if added is None else [*without, added], case
                )
                shortlist = [row["config_id"] for row in _shortlist_rows(search)]
                self.assertLessEqual(len(rounds), plan.finalists(len(shortlist), 1))
                if route in ("unrepaired", "unshortlisted"):
                    # (no finalist of the default's code to defend)
                    self.assertFalse(kernel.intersection(shortlist), case)
                self.assertEqual(search._defending_finalists(), 1, case)
                # a backend that does not ask: no finalist counted, no
                # source learned
                self.assertEqual(plain._defending_finalists(), 0, case)
                self.assertIsNone(plain._defending_source, case)
        # The worst case for the count, which no search path reaches: the
        # members were settled while the search dropped aliases, and it
        # keeps them by the time of the selection (torch.distributed
        # initialized in between), so both configs of the default's kernel
        # are finalists and both have its source. One defends.
        *_, rounds, search = _defending_default_selection(
            "members", collapse=True, collapses_at_selection=False
        )
        shortlist = [row["config_id"] for row in _shortlist_rows(search)]
        self.assertEqual(len(shortlist), 7)
        self.assertEqual(len(kernel.intersection(shortlist)), 2)
        self.assertEqual(rounds, [48, 64, 32, 96, _ALIAS_BLOCK])
        self.assertEqual(len(rounds), plan.finalists(len(shortlist), 1))
        # The one that defends is the better ranked of them, not the first
        # in the shortlist: the config that holds the kernel is listed
        # ahead of the default's, and where its screen window reads slower
        # than the default's, the default's own config runs the rounds.
        *_, rounds, search = _defending_default_selection(
            "members",
            collapse=True,
            collapses_at_selection=False,
            screens={_ALIAS_BLOCK: 1.06},
        )
        listed = [row["config_id"] for row in _shortlist_rows(search)]
        self.assertEqual(listed, shortlist)
        holder, own_config = (
            listed.index(canonical_config_id(helion.Config(block_sizes=[block])))
            for block in (_ALIAS_BLOCK, _DEFAULT_BLOCK)
        )
        self.assertLess(holder, own_config)
        self.assertEqual(rounds, [48, 64, 32, 96, _DEFAULT_BLOCK])

    def test_bank_budget_retry_discards_all_private_rounds(self) -> None:
        members = [_member(32, 1.0), _member(64, 2.0)]
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            screen_rep_ms=0,
            tiebreak_rounds=0,
        )
        search = _make_search(members, policy=policy)
        provider = _private_worker_provider(search)
        worker = provider._benchmark_worker
        samples = []
        fns = [member.fn for member in members]

        def benchmark(functions, **kwargs):
            index = fns.index(functions[0])
            slot = kwargs["args_slots"][0]
            samples.append((index, slot))
            if index == 1 and slot is not None:
                raise InputBankMemoryError("retained outputs exceed budget")
            return [100.0 if slot is not None else 2.0 - index]

        provider.benchmark_isolated = benchmark

        def measurer(finalists, selected_policy):
            return _WorkerFinalSelectionMeasurer(
                provider,
                fns,
                private_copies=not provider._private_argument_copies_disabled,
                timeout_s=1.0,
            )

        with patch.object(search, "_final_selection_measurer", new=measurer):
            chosen = search._run_final_selection(members, set(), members[0], policy)
        self.assertIs(chosen, members[1])
        self.assertEqual(
            samples, [(0, 0), (1, 1), (0, None), (1, None), (1, None), (0, None)]
        )
        worker.shutdown.assert_called_once_with()
        self.assertEqual(
            [row["rounds_ms"] for row in _rows(search)], [[1.0, 1.0], [2.0, 2.0]]
        )

    def test_screen_cuts_shortlist_and_alternates_round_order(self) -> None:
        # Twelve candidates whose search readings are inverted relative to the
        # truth, under a clock that slows 0.1% per window. The screen keeps
        # the best four plus the best pinned seed and the incumbent (the
        # search's best, which screens last); alternating round order keeps
        # the drift from mis-ranking near-tied finalists.
        members = [_member(16 * (i + 1), 1.5 - 0.02 * i) for i in range(12)]
        truth = {id(member): 1.00 + 0.01 * i for i, member in enumerate(members)}
        seed = members[6]  # true 1.06 ms: outside the top four
        incumbent = members[11]  # the search's best, true 1.11 ms: the worst
        policy = FinalSelectionConfig(
            top_k=4, rounds=3, screen_rep_ms=200, screen_warmup_ms=50
        )
        search = _make_search(members, policy=policy, pinned=[seed])

        def model(member: PopulationMember, window_number: int) -> float:
            return truth[id(member)] * (1.0 + 0.001 * window_number)

        measurer = _FakeMeasurer(model)
        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}),
            patch.object(search, "_final_selection_measurer", new=measurer),
        ):
            selected = search.final_rebenchmark_best(incumbent)

        self.assertIs(selected, members[0])
        # finalists are [pinned seed, *remaining sorted by the search's perf]
        self.assertEqual(measurer.finalists[0], seed)
        self.assertEqual(
            measurer.finalists[1:], [m for m in members[::-1] if m is not seed]
        )
        windows = measurer.windows
        self.assertEqual(windows[0], ("warm", incumbent, 5000, 0))
        screen = windows[1:13]
        self.assertEqual([w[1] for w in screen], measurer.finalists)
        self.assertTrue(all(w[2:] == (50, 200) for w in screen))
        rounds = windows[13:]
        self.assertEqual(len(rounds), 3 * 6)
        order_0 = [w[1] for w in rounds[0:6]]
        order_1 = [w[1] for w in rounds[6:12]]
        order_2 = [w[1] for w in rounds[12:18]]
        self.assertEqual(order_1, order_0[::-1])
        self.assertEqual(order_2, order_0)
        # the four best by the screen (in screen rank) plus the rescued seed
        # and the incumbent
        self.assertEqual(
            order_0,
            [members[0], members[1], members[2], members[3], seed, incumbent],
        )
        for member in order_0:
            self.assertEqual(len(member.perfs), 2)
        for member in members[4:11]:
            if member is not seed:
                self.assertEqual(len(member.perfs), 1)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["shortlisted"], 12)
        self.assertEqual(metrics["finalists"], 6)
        pinned_rows = [row for row in _rows(search) if row["pinned"]]
        self.assertEqual(len(pinned_rows), 1)
        shortlist_rows = metrics["shortlist_rows"]
        self.assertEqual(len(shortlist_rows), 12)
        for index, row in enumerate(shortlist_rows):
            member = measurer.finalists[index]
            self.assertEqual(row["index"], index)
            self.assertEqual(row["config_id"], canonical_config_id(member.config))
            self.assertEqual(row["search_ms"], member.perfs[0])
            self.assertEqual(row["screen_ms"], model(member, index + 1))
            self.assertEqual(row["rank_ms"], row["screen_ms"])
            self.assertEqual(row["screen_status"], "ok")
            self.assertEqual(row["survived"], member in order_0)
            self.assertEqual(row["pinned"], member is seed)
            self.assertEqual(row["incumbent"], member is incumbent)
            self.assertFalse(row["screen_family_quota"])

    def test_screen_keeps_a_releasing_twin_already_in_the_shortlist(self) -> None:
        # A followed kernel's releasing twin that the search had shortlisted
        # already (``_releasing_twins`` returns that finalist) ranks ninth at
        # the screen, outside the top four: it still runs the rounds, where the
        # preference band reads it; the tenth does not.
        members = [_member(16 * (i + 1), 1.0 + 0.01 * i) for i in range(12)]
        twin = members[8]
        truth = {id(member): 1.0 + 0.01 * i for i, member in enumerate(members)}
        policy = FinalSelectionConfig(
            top_k=4, rounds=2, screen_rep_ms=200, screen_warmup_ms=50
        )
        search = _make_search(members, policy=policy)
        measurer = _FakeMeasurer(lambda member, window: truth[id(member)])
        with patch.object(search, "_final_selection_measurer", new=measurer):
            search._run_final_selection(
                members, set(), members[0], policy, twins=[twin]
            )
        rounds = measurer.measured()[len(members) :]
        self.assertIn(twin, rounds)
        self.assertNotIn(members[9], rounds)

    def test_screen_records_preserve_dropped_readings_and_failure_stage(self) -> None:
        members = [_member(16 * (i + 1), 0.5 + i) for i in range(8)]
        policy = FinalSelectionConfig(
            top_k=1, rounds=2, thermal_warmup_ms=0, tiebreak_rounds=0
        )
        search = _make_search(members, policy=policy)
        search.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            final_selection_family_keys=(),
            backend=SimpleNamespace(
                default_final_selection_regime=lambda: None,
                generated_source_hash=lambda fn: (
                    "shared"
                    if fn in (members[0].fn, members[2].fn, members[7].fn)
                    else None
                ),
            ),
        )
        search.benchmark_provider.invalidate_effective_source_hash = Mock()
        screen = [
            1.0,
            2.0,
            3.0,
            IsolatedBenchmarkFailure("error"),
            IsolatedBenchmarkFailure("timeout"),
            None,
            float("nan"),
            4.0,
        ]

        def model(member: PopulationMember, window: int) -> object:
            if window <= len(members):
                return screen[members.index(member)]
            if member is members[0]:
                return IsolatedBenchmarkFailure("timeout")
            return 2.0

        with patch.object(
            search, "_final_selection_measurer", new=_FakeMeasurer(model)
        ):
            selected = search._run_final_selection(
                members, {members[7].config}, members[1], policy
            )
        self.assertIs(selected, members[1])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        rows = metrics["shortlist_rows"]
        self.assertEqual(
            [row["screen_ms"] for row in rows], [1, 2, 3, None, None, None, None, 4]
        )
        self.assertEqual(
            [row["screen_status"] for row in rows],
            ["ok", "ok", "ok", "error", "timeout", "incomplete", "incomplete", "ok"],
        )
        self.assertEqual(
            [row["survived"] for row in rows],
            [True, True, False, False, False, False, False, True],
        )
        # The winner of the screen failed later; its screen still succeeded.
        failed = next(
            row for row in _rows(search) if row["config_id"] == rows[0]["config_id"]
        )
        self.assertEqual(failed["disqualified"], "timeout")
        # The failed finalist quarantines both surviving and eliminated aliases.
        # Both diagnostics must retain the timings from before invalidation.
        self.assertEqual(members[0].perfs, [float("inf")])
        self.assertEqual(members[2].perfs, [float("inf")])
        self.assertEqual(members[7].perfs, [float("inf")])
        self.assertEqual(
            [row["search_ms"] for row in rows], [0.5 + i for i in range(8)]
        )
        self.assertEqual(failed["search_ms"], 0.5)
        self.assertEqual(
            [row["rank_ms"] for row in rows], [1, 2, 3, None, None, None, None, 4]
        )
        self.assertEqual(rows[2]["quarantined"], "timeout")
        alias = next(
            row for row in _rows(search) if row["config_id"] == rows[7]["config_id"]
        )
        self.assertEqual(alias["quarantined"], "timeout")
        self.assertEqual(alias["median_ms"], 2.0)
        self.assertIsNone(alias["disqualified"])

    def test_second_regime_cannot_select_a_quarantined_source_alias(self) -> None:
        for target in ("auto", "1"):
            with self.subTest(target=target):
                failed, alias, independent = members = [
                    _member(16, 1.02),
                    _member(32, 1.005),
                    _member(64, 1.0),
                ]
                policy = FinalSelectionConfig(
                    top_k=3,
                    rounds=2,
                    thermal_warmup_ms=0,
                    screen_rep_ms=0,
                    tiebreak_rounds=2,
                    tie_tolerance=0.01,
                )
                search = _make_search(members, policy=policy)
                search.config_spec = SimpleNamespace(
                    cute_flash_search_enabled=True,
                    final_selection_family_keys=(),
                    backend=SimpleNamespace(
                        default_final_selection_regime=lambda: None,
                        generated_source_hash=lambda fn, failed=failed, alias=alias: (
                            "shared" if fn in (failed.fn, alias.fn) else None
                        ),
                    ),
                )
                search.benchmark_provider.invalidate_effective_source_hash = Mock()
                measurer = _FakeMeasurer(
                    lambda member, _window, failed=failed: (
                        IsolatedBenchmarkFailure("timeout")
                        if member is failed
                        else member.perf
                    ),
                    second_model=lambda member, _window, alias=alias: (
                        0.5 if member is alias else 1.0
                    ),
                    regime_label="replay",
                )
                with (
                    patch.dict(os.environ),
                    patch.object(search, "_final_selection_measurer", new=measurer),
                ):
                    _clear_regime_envs()
                    os.environ["HELION_AUTOTUNE_TARGET_REGIME"] = target
                    selected = search._run_final_selection(
                        members, set(), independent, policy
                    )
                self.assertIs(selected, independent)
                self.assertEqual(alias.perfs, [float("inf")])
                row = next(
                    row
                    for row in _rows(search)
                    if row["config_id"] == canonical_config_id(alias.config)
                )
                self.assertEqual(row["quarantined"], "timeout")
                self.assertEqual(row["median_ms"], 1.005)
                self.assertNotIn("second_median_ms", row)
                self.assertFalse(any(w[1] is alias for w in measurer.second_windows))

    def test_worker_warmup_failure_skips_screen_and_applies_alias_policy(self) -> None:
        # Failed warmups cannot consume another window or win selection.
        # Errors quarantine source aliases. Flash also quarantines timeouts.
        for flash in (False, True):
            for status in ("error", "timeout"):
                with self.subTest(flash=flash, status=status):
                    quarantine = flash or status == "error"
                    failed, alias, best, other = members = [
                        _member(16, 0.5),
                        _member(32, 1.0),
                        _member(64, 2.0),
                        _member(128, 3.0),
                    ]
                    policy = FinalSelectionConfig(
                        top_k=1, rounds=2, thermal_warmup_ms=100, tiebreak_rounds=0
                    )
                    search = _make_search(members, policy=policy)
                    search.config_spec = _shared_source_spec(flash, failed, alias)
                    provider = _mock_worker_provider(search)
                    fns = [member.fn for member in members]
                    calls = []

                    def benchmark(
                        functions,
                        *,
                        status=status,
                        members=members,
                        fns=fns,
                        calls=calls,
                        **kwargs,
                    ):
                        index = fns.index(functions[0])
                        calls.append((index, kwargs["desc"]))
                        if kwargs["desc"].endswith("warmup"):
                            return [IsolatedBenchmarkFailure(status)]
                        return [members[index].perf]

                    provider.benchmark_isolated.side_effect = benchmark
                    measurer = _WorkerFinalSelectionMeasurer(
                        provider, fns, private_copies=False, timeout_s=1.0
                    )
                    with patch.object(
                        search, "_final_selection_measurer", return_value=measurer
                    ):
                        selected = search._run_final_selection(
                            members, {alias.config}, failed, policy
                        )
                    self.assertIs(selected, best if quarantine else alias)
                    metrics = search._autotune_metrics.final_selection
                    assert metrics is not None
                    rows = metrics["shortlist_rows"]
                    self.assertEqual(
                        [row["warmup_status"] for row in rows],
                        [status, "not_run", "not_run", "not_run"],
                    )
                    screened_indices = [2, 3] if quarantine else [1, 2, 3]
                    self.assertEqual(
                        [row["screen_status"] for row in rows],
                        ["not_run", "not_run" if quarantine else "ok", "ok", "ok"],
                    )
                    self.assertEqual(
                        [row["screen_ms"] for row in rows],
                        [None, None if quarantine else 1.0, 2.0, 3.0],
                    )
                    self.assertEqual(
                        calls,
                        [
                            (0, "Final selection warmup"),
                            *[(i, "Final selection") for i in screened_indices],
                            *[(2 if quarantine else 1, "Final selection")] * 2,
                        ],
                    )
                    if quarantine:
                        self.assertEqual(failed.perfs, [float("inf")])
                        self.assertEqual(alias.perfs, [float("inf")])
                        self.assertEqual(
                            [row["quarantined"] for row in rows],
                            [status, status, None, None],
                        )
                        provider.invalidate_effective_source_hash.assert_called_once_with(
                            "shared"
                        )
                    else:
                        self.assertEqual(
                            [row["quarantined"] for row in rows], [None] * 4
                        )
                        self.assertEqual(failed.status, "ok")
                        self.assertEqual(alias.status, "ok")
                        self.assertEqual(failed.perfs, [0.5])
                        provider.invalidate_effective_source_hash.assert_not_called()

    def test_worker_warmup_failure_is_discarded_on_private_copy_retry(self) -> None:
        failed, alias, other, last = members = [
            _member(16, 0.5),
            _member(32, 1.0),
            _member(64, 2.0),
            _member(128, 3.0),
        ]
        original = [list(member.perfs) for member in members]
        policy = FinalSelectionConfig(
            top_k=1, rounds=2, thermal_warmup_ms=100, tiebreak_rounds=0
        )
        search = _make_search(members, policy=policy)
        search.config_spec = _shared_source_spec(True, failed, alias)
        provider = _private_worker_provider(search)
        worker = provider._benchmark_worker
        fns = [member.fn for member in members]
        warm_slots = []

        def benchmark(functions, **kwargs):
            index = fns.index(functions[0])
            slot = kwargs["args_slots"][0]
            self.assertEqual([member.perfs for member in members], original)
            provider.invalidate_effective_source_hash.assert_not_called()
            if kwargs["desc"].endswith("warmup"):
                warm_slots.append(slot)
                return [
                    IsolatedBenchmarkFailure("timeout") if slot is not None else 1000.0
                ]
            if index == 3 and slot is not None:
                raise InputBankMemoryError("retained outputs exceed budget")
            return [members[index].perf]

        provider.benchmark_isolated = benchmark

        def measurer(finalists, selected_policy):
            return _WorkerFinalSelectionMeasurer(
                provider,
                fns,
                private_copies=not provider._private_argument_copies_disabled,
                timeout_s=1.0,
            )

        with patch.object(search, "_final_selection_measurer", new=measurer):
            selected = search._run_final_selection(
                members, {alias.config}, failed, policy
            )
        self.assertIs(selected, failed)
        self.assertEqual(warm_slots, [0, None])
        worker.shutdown.assert_called_once_with()
        self.assertIsNone(provider._benchmark_worker)
        provider.invalidate_effective_source_hash.assert_not_called()
        self.assertTrue(all(member.status == "ok" for member in members))
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["shortlist_rows"][0]["warmup_status"], "ok")
        self.assertEqual(metrics["shortlist_rows"][0]["screen_status"], "ok")
        self.assertEqual(_rows(search)[0]["rounds_ms"], [0.5, 0.5])
        self.assertEqual(failed.perfs, [0.5, 0.5])

    def test_finalize_excludes_failed_warmup_after_an_unkillable_worker(self) -> None:
        # Both abort stages must retain either failure kind, with alias
        # invalidation only under the existing flash policy (eight cases).
        for flash in (False, True):
            for status in ("error", "timeout"):
                for stage in ("screen", "round"):
                    with self.subTest(flash=flash, status=status, stage=stage):
                        failed, alias, unkillable, safe = members = [
                            _member(16, 0.5),
                            _member(32, 1.0),
                            _member(64, 2.0),
                            _member(128, 3.0),
                        ]
                        policy = FinalSelectionConfig(
                            top_k=2,
                            rounds=2,
                            thermal_warmup_ms=100,
                            screen_rep_ms=20,
                            rep_ms=50,
                            tiebreak_rounds=0,
                        )
                        search = _make_search(members, policy=policy)
                        search.finishing_rounds = 0
                        search.config_spec = _shared_source_spec(flash, failed, alias)
                        provider = _mock_worker_provider(search)
                        functions = [member.fn for member in members]
                        calls = []
                        error = BenchmarkWorkerUnkillable("worker survived SIGKILL")

                        def benchmark(
                            fns,
                            *,
                            members=members,
                            functions=functions,
                            calls=calls,
                            status=status,
                            stage=stage,
                            error=error,
                            policy=policy,
                            **kwargs,
                        ):
                            index = functions.index(fns[0])
                            current_stage = _window_stage(
                                kwargs["desc"], kwargs["rep"], policy
                            )
                            calls.append((index, current_stage))
                            if current_stage == "warmup":
                                self.assertEqual(index, 0)
                                return [IsolatedBenchmarkFailure(status)]
                            if index == 2 and current_stage == stage:
                                raise error
                            return [members[index].perf]

                        provider.benchmark_isolated.side_effect = benchmark
                        measurer = _WorkerFinalSelectionMeasurer(
                            provider,
                            functions,
                            private_copies=False,
                            timeout_s=1.0,
                        )
                        with (
                            patch.dict(os.environ, _SHORTLIST_ALL),
                            _finalization_tail(search, Mock(return_value=measurer)),
                        ):
                            config = search._finalize()
                        quarantine = flash or status == "error"
                        self.assertEqual(config, (safe if quarantine else alias).config)
                        self.assertEqual(calls[0], (0, "warmup"))
                        self.assertEqual(calls[-1], (2, stage))
                        self.assertEqual(sum(index == 0 for index, _ in calls), 1)
                        self.assertEqual(error.fn_index, 2)
                        self.assertEqual(
                            search._fallback_excluded_configs,
                            {failed.config, unkillable.config},
                        )
                        if quarantine:
                            self.assertEqual(failed.status, status)
                            self.assertEqual(alias.status, status)
                            self.assertEqual(failed.perfs, [float("inf")])
                            self.assertEqual(alias.perfs, [float("inf")])
                            self.assertFalse(any(index == 1 for index, _ in calls))
                            provider.invalidate_effective_source_hash.assert_called_once_with(
                                "shared"
                            )
                        else:
                            self.assertEqual(failed.status, "ok")
                            self.assertEqual(alias.status, "ok")
                            self.assertEqual(failed.perfs, [0.5])
                            self.assertEqual(alias.perfs, [1.0])
                            provider.invalidate_effective_source_hash.assert_not_called()

    def test_finalize_reraises_when_warmup_and_worker_leave_no_safe_config(
        self,
    ) -> None:
        for flash in (False, True):
            for status in ("error", "timeout"):
                with self.subTest(flash=flash, status=status):
                    failed, unkillable = members = [_member(16, 0.5), _member(32, 1.0)]
                    policy = FinalSelectionConfig(
                        top_k=1, rounds=2, thermal_warmup_ms=100, tiebreak_rounds=0
                    )
                    search = _make_search(members, policy=policy)
                    search.finishing_rounds = 0
                    search.config_spec = _shared_source_spec(flash, failed)
                    provider = _mock_worker_provider(search)
                    functions = [member.fn for member in members]
                    error = BenchmarkWorkerUnkillable("worker survived SIGKILL")
                    calls = []

                    def benchmark(
                        fns,
                        *,
                        functions=functions,
                        calls=calls,
                        status=status,
                        error=error,
                        **kwargs,
                    ):
                        index = functions.index(fns[0])
                        calls.append(index)
                        if kwargs["desc"].endswith("warmup"):
                            self.assertEqual(index, 0)
                            return [IsolatedBenchmarkFailure(status)]
                        self.assertEqual(index, 1)
                        raise error

                    provider.benchmark_isolated.side_effect = benchmark
                    measurer = _WorkerFinalSelectionMeasurer(
                        provider, functions, private_copies=False, timeout_s=1.0
                    )
                    with (
                        patch.dict(os.environ, _SHORTLIST_ALL),
                        _finalization_tail(search, Mock(return_value=measurer)),
                        self.assertRaises(BenchmarkWorkerUnkillable) as caught,
                    ):
                        search._finalize()
                    self.assertIs(caught.exception, error)
                    self.assertEqual(calls, [0, 1])
                    self.assertEqual(
                        search._fallback_excluded_configs,
                        {failed.config, unkillable.config},
                    )

    def test_finalize_preserves_local_failures_before_worker_abort(self) -> None:
        # The three ordered stage pairs distinguish an unfinished screen,
        # a completed screen and an unfinished primary round. Both failure
        # kinds and both alias policies are necessary (12 cases).
        for flash in (False, True):
            for status in ("error", "timeout"):
                for failure_stage, abort_stage in (
                    ("screen", "screen"),
                    ("screen", "round"),
                    ("round", "round"),
                ):
                    with self.subTest(
                        flash=flash,
                        status=status,
                        failure_stage=failure_stage,
                        abort_stage=abort_stage,
                    ):
                        failed, alias, unkillable, safe = members = [
                            _member(16, 0.5),
                            _member(32, 1.0),
                            _member(64, 2.0),
                            _member(128, 3.0),
                        ]
                        policy = FinalSelectionConfig(
                            top_k=2,
                            rounds=2,
                            thermal_warmup_ms=100,
                            screen_rep_ms=20,
                            rep_ms=50,
                            tiebreak_rounds=0,
                        )
                        search = _make_search(
                            members,
                            policy=policy,
                            pinned=[unkillable] if failure_stage == "round" else [],
                        )
                        search.finishing_rounds = 0
                        search.config_spec = _shared_source_spec(flash, failed, alias)
                        provider = _mock_worker_provider(search)
                        functions = [member.fn for member in members]
                        calls = []
                        emitted_finalists = []
                        error = BenchmarkWorkerUnkillable("worker survived SIGKILL")

                        def benchmark(
                            fns,
                            *,
                            functions=functions,
                            members=members,
                            calls=calls,
                            status=status,
                            failure_stage=failure_stage,
                            abort_stage=abort_stage,
                            policy=policy,
                            error=error,
                            **kwargs,
                        ):
                            index = functions.index(fns[0])
                            stage = _window_stage(kwargs["desc"], kwargs["rep"], policy)
                            calls.append((index, stage))
                            if stage == "warmup":
                                return [1.0]
                            if index == 0 and stage == failure_stage:
                                return [IsolatedBenchmarkFailure(status)]
                            if index == 2 and stage == abort_stage:
                                self.assertIn((0, failure_stage), calls)
                                raise error
                            return [members[index].perf]

                        def measurer(
                            finalists,
                            selected_policy,
                            *,
                            emitted_finalists=emitted_finalists,
                            provider=provider,
                        ):
                            emitted_finalists.extend(finalists)
                            return _WorkerFinalSelectionMeasurer(
                                provider,
                                [member.fn for member in finalists],
                                private_copies=False,
                                timeout_s=1.0,
                            )

                        provider.benchmark_isolated.side_effect = benchmark
                        with (
                            patch.dict(os.environ, _SHORTLIST_ALL),
                            _finalization_tail(search, measurer),
                            patch.object(
                                search,
                                "_apply_rebenchmark_timings",
                                wraps=search._apply_rebenchmark_timings,
                            ) as apply,
                        ):
                            config = search._finalize()
                        quarantine = flash or status == "error"
                        self.assertEqual(config, (safe if quarantine else alias).config)
                        self.assertEqual(calls[-1], (2, abort_stage))
                        self.assertEqual(calls.count((0, failure_stage)), 1)
                        self.assertEqual(
                            error.fn_index, emitted_finalists.index(unkillable)
                        )
                        self.assertEqual(
                            search._fallback_excluded_configs,
                            {failed.config, unkillable.config},
                        )
                        if quarantine:
                            self.assertEqual(failed.status, status)
                            self.assertEqual(alias.status, status)
                            self.assertEqual(failed.perfs, [float("inf")])
                            self.assertEqual(alias.perfs, [float("inf")])
                            committed = [
                                member
                                for member in emitted_finalists
                                if member is failed or (flash and member is unkillable)
                            ]
                            apply.assert_called_once_with(
                                committed,
                                [float("inf")] * len(committed),
                                failure_statuses=[
                                    status if member is failed else "timeout"
                                    for member in committed
                                ],
                                trace_results=[
                                    IsolatedBenchmarkFailure(
                                        status if member is failed else "timeout"
                                    )
                                    for member in committed
                                ],
                            )
                            provider.invalidate_effective_source_hash.assert_called_once_with(
                                "shared"
                            )
                        else:
                            self.assertEqual(failed.status, "ok")
                            self.assertEqual(alias.status, "ok")
                            self.assertEqual(failed.perfs, [0.5])
                            self.assertEqual(alias.perfs, [1.0])
                            apply.assert_not_called()
                            provider.invalidate_effective_source_hash.assert_not_called()

    def test_finalize_primary_failure_and_abort_leave_no_safe_fallback(self) -> None:
        for flash in (False, True):
            for status in ("error", "timeout"):
                with self.subTest(flash=flash, status=status):
                    failed, unkillable = members = [_member(16, 0.5), _member(32, 1.0)]
                    policy = FinalSelectionConfig(
                        top_k=2,
                        rounds=2,
                        thermal_warmup_ms=0,
                        screen_rep_ms=0,
                        tiebreak_rounds=0,
                    )
                    search = _make_search(members, policy=policy)
                    search.finishing_rounds = 0
                    search.config_spec = _shared_source_spec(flash, failed)
                    provider = _mock_worker_provider(search)
                    functions = [member.fn for member in members]
                    error = BenchmarkWorkerUnkillable("worker survived SIGKILL")
                    calls = []

                    def benchmark(
                        fns,
                        *,
                        functions=functions,
                        calls=calls,
                        status=status,
                        error=error,
                        **kwargs,
                    ):
                        index = functions.index(fns[0])
                        calls.append(index)
                        if index == 0:
                            return [IsolatedBenchmarkFailure(status)]
                        raise error

                    provider.benchmark_isolated.side_effect = benchmark
                    measurer = _WorkerFinalSelectionMeasurer(
                        provider, functions, private_copies=False, timeout_s=1.0
                    )
                    with (
                        patch.dict(os.environ, _SHORTLIST_ALL),
                        _finalization_tail(search, Mock(return_value=measurer)),
                        self.assertRaises(BenchmarkWorkerUnkillable) as caught,
                    ):
                        search._finalize()
                    self.assertIs(caught.exception, error)
                    self.assertEqual(calls, [0, 1])
                    self.assertEqual(
                        search._fallback_excluded_configs,
                        {failed.config, unkillable.config},
                    )

    def test_local_failure_evidence_is_discarded_on_private_copy_retry(self) -> None:
        for failure_stage in ("screen", "round"):
            with self.subTest(failure_stage=failure_stage):
                failed, alias, other, last = members = [
                    _member(16, 0.5),
                    _member(32, 1.0),
                    _member(64, 2.0),
                    _member(128, 3.0),
                ]
                original = [list(member.perfs) for member in members]
                policy = FinalSelectionConfig(
                    top_k=2 if failure_stage == "screen" else 3,
                    rounds=2,
                    thermal_warmup_ms=0,
                    screen_rep_ms=20,
                    rep_ms=50,
                    tiebreak_rounds=0,
                )
                search = _make_search(members, policy=policy)
                search.config_spec = _shared_source_spec(True, failed, alias)
                provider = _private_worker_provider(search)
                worker = provider._benchmark_worker
                functions = [member.fn for member in members]
                calls = []

                def benchmark(
                    fns,
                    *,
                    functions=functions,
                    members=members,
                    calls=calls,
                    search=search,
                    provider=provider,
                    original=original,
                    **kwargs,
                ):
                    index = functions.index(fns[0])
                    slot = kwargs["args_slots"][0]
                    calls.append((index, slot))
                    self.assertEqual([member.perfs for member in members], original)
                    self.assertEqual(search._fallback_excluded_configs, set())
                    provider.invalidate_effective_source_hash.assert_not_called()
                    if slot is not None:
                        if index == 0:
                            return [IsolatedBenchmarkFailure("timeout")]
                        if index == 2:
                            self.assertIn((0, 0), calls)
                            raise InputBankMemoryError("retained outputs exceed budget")
                    return [members[index].perf]

                provider.benchmark_isolated = benchmark

                def measurer(finalists, selected_policy, *, provider=provider):
                    return _WorkerFinalSelectionMeasurer(
                        provider,
                        [member.fn for member in finalists],
                        private_copies=not provider._private_argument_copies_disabled,
                        timeout_s=1.0,
                    )

                with patch.object(search, "_final_selection_measurer", new=measurer):
                    selected = search._run_final_selection(
                        members, set(), failed, policy
                    )
                self.assertIs(selected, failed)
                self.assertIn((0, 0), calls)
                self.assertIn((0, None), calls)
                self.assertEqual(search._fallback_excluded_configs, set())
                self.assertTrue(all(member.status == "ok" for member in members))
                provider.invalidate_effective_source_hash.assert_not_called()
                worker.shutdown.assert_called_once_with()
                self.assertIsNone(provider._benchmark_worker)

    def test_actual_measurer_gate_disables_workers_when_distributed_is_initialized(
        self,
    ) -> None:
        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                member = _member(16, 1.0)
                search = _make_search([member], policy=FinalSelectionConfig())
                search.settings.autotune_benchmark_subprocess = True
                search.kernel.supports_subprocess_benchmark = Mock(return_value=True)
                search.config_spec = SimpleNamespace(
                    backend=SimpleNamespace(
                        get_do_bench=lambda: None,
                        default_final_selection_regime=lambda: None,
                    )
                )
                provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
                provider.settings = search.settings
                provider.kernel = search.kernel
                provider.config_spec = search.config_spec
                provider._args_unpicklable = False
                provider._subprocess_wrapper_unloadable = False
                provider._private_argument_copies_disabled = True
                provider.mutated_arg_indices = []
                search.benchmark_provider = provider
                with (
                    patch.object(
                        torch.distributed, "is_initialized", return_value=initialized
                    ),
                    patch.object(provider, "register_isolated_candidates") as register,
                    patch.object(
                        provider,
                        "_subprocess_benchmark_uses_wall_clock",
                        return_value=False,
                    ),
                ):
                    measurer = search._final_selection_measurer(
                        [member], FinalSelectionConfig()
                    )
                self.assertIsInstance(
                    measurer,
                    _InProcessFinalSelectionMeasurer
                    if initialized
                    else _WorkerFinalSelectionMeasurer,
                )
                self.assertEqual(register.call_count, int(not initialized))

    def test_synthetic_distributed_abort_does_not_commit_partial_local_failures(
        self,
    ) -> None:
        failed, unkillable, safe = members = [
            _member(16, 0.5),
            _member(32, 1.0),
            _member(64, 2.0),
        ]
        policy = FinalSelectionConfig(
            top_k=1,
            rounds=2,
            thermal_warmup_ms=0,
            screen_rep_ms=20,
            tiebreak_rounds=0,
        )
        search = _make_search(members, policy=policy, process_group_name="autotune")
        search.config_spec = _shared_source_spec(True, failed)
        search.benchmark_provider.invalidate_effective_source_hash = Mock()
        error = BenchmarkWorkerUnkillable("synthetic distributed abort")
        error.fn_index = 1

        def model(member, window):
            if member is failed:
                return IsolatedBenchmarkFailure("timeout")
            raise error

        measurer = _FakeMeasurer(model)
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                base_search_module,
                "sync_object",
                side_effect=AssertionError("No new collective on incomplete screen"),
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertRaises(BenchmarkWorkerUnkillable) as caught,
        ):
            search._run_final_selection(members, set(), failed, policy)
        self.assertIs(caught.exception, error)
        self.assertEqual(search._fallback_excluded_configs, {unkillable.config})
        self.assertEqual(failed.status, "ok")
        self.assertEqual(failed.perfs, [0.5])
        search.benchmark_provider.invalidate_effective_source_hash.assert_not_called()

    def test_distributed_abort_retains_only_broadcast_screen_failures(self) -> None:
        # Both authority directions matter: rank 1 must retain rank 0's
        # failure and must not promote its own contrary local screen failure.
        for flash in (False, True):
            for rank0_failed in (False, True):
                with self.subTest(flash=flash, rank0_failed=rank0_failed):
                    broadcasts = []

                    def run(
                        rank,
                        *,
                        flash=flash,
                        rank0_failed=rank0_failed,
                        broadcasts=broadcasts,
                    ):
                        failed, alias, unkillable, safe = members = [
                            _member(16, 0.5),
                            _member(32, 1.0),
                            _member(64, 2.0),
                            _member(128, 3.0),
                        ]
                        policy = FinalSelectionConfig(
                            top_k=2,
                            rounds=2,
                            thermal_warmup_ms=0,
                            screen_rep_ms=20,
                            rep_ms=50,
                            tiebreak_rounds=0,
                        )
                        search = _make_search(
                            members,
                            policy=policy,
                            pinned=[unkillable],
                            process_group_name="autotune",
                        )
                        search.finishing_rounds = 0
                        search.config_spec = _shared_source_spec(flash, failed, alias)
                        invalidate = (
                            search.benchmark_provider.invalidate_effective_source_hash
                        ) = Mock()
                        local_failure = rank0_failed if rank == 0 else not rank0_failed
                        error = BenchmarkWorkerUnkillable("synthetic distributed abort")
                        measurer = _FakeMeasurer(lambda member, window: member.perf)

                        def model(member, window):
                            is_screen = measurer.windows[-1][3] == policy.screen_rep_ms
                            if is_screen:
                                if member is failed and local_failure:
                                    return IsolatedBenchmarkFailure("timeout")
                                return member.perf
                            if member is unkillable:
                                error.fn_index = measurer.finalists.index(member)
                                raise error
                            return member.perf

                        sync = _replay_sync(rank, broadcasts)

                        measurer.model = model
                        with (
                            patch.dict(os.environ, _SHORTLIST_ALL),
                            patch.object(
                                torch.distributed, "is_initialized", return_value=True
                            ),
                            patch.object(
                                base_search_module, "sync_object", side_effect=sync
                            ),
                            _finalization_tail(search, measurer),
                        ):
                            selected = search._finalize()
                        expected = (
                            safe
                            if rank0_failed and flash
                            else alias
                            if rank0_failed
                            else failed
                        )
                        self.assertEqual(selected, expected.config)
                        self.assertEqual(
                            search._fallback_excluded_configs,
                            {unkillable.config, failed.config}
                            if rank0_failed
                            else {unkillable.config},
                        )
                        self.assertIs(measurer.measured()[-1], unkillable)
                        if rank0_failed and flash:
                            self.assertEqual(failed.status, "timeout")
                            self.assertEqual(alias.status, "timeout")
                            self.assertEqual(failed.perfs, [float("inf")])
                            self.assertEqual(alias.perfs, [float("inf")])
                            invalidate.assert_called_once_with("shared")
                        else:
                            self.assertEqual(failed.status, "ok")
                            self.assertEqual(alias.status, "ok")
                            self.assertEqual(failed.perfs, [0.5])
                            self.assertEqual(alias.perfs, [1.0])
                            invalidate.assert_not_called()
                        return selected, [m.config for m in measurer.measured()]

                    result0 = run(0)
                    self.assertEqual(len(broadcasts), 4)
                    result1 = run(1)
                    self.assertEqual(result0, result1)
                    self.assertEqual(broadcasts, [])

    def test_fatal_worker_excludes_flash_alias_outside_shortlist(self) -> None:
        for flash in (False, True):
            for has_safe in (False, True):
                with self.subTest(flash=flash, has_safe=has_safe):
                    warm_failed, fatal, alias = members = [
                        _member(16, 0.25),
                        _member(32, 0.5),
                        _member(64, 1.0),
                    ]
                    safe = _member(128, 2.0)
                    if has_safe:
                        members.append(safe)
                    policy = FinalSelectionConfig(
                        top_k=2,
                        rounds=2,
                        thermal_warmup_ms=100,
                        screen_rep_ms=0,
                        tiebreak_rounds=0,
                    )
                    search = _make_search(members, policy=policy)
                    search.finishing_rounds = 0
                    search.config_spec = _shared_source_spec(flash, fatal, alias)
                    provider = _mock_worker_provider(search)
                    error = BenchmarkWorkerUnkillable("worker survived SIGKILL")
                    observed = []

                    def benchmark(
                        fns, *, observed=observed, fatal=fatal, error=error, **kwargs
                    ):
                        observed.extend(fns)
                        if kwargs["desc"].endswith("warmup"):
                            return [IsolatedBenchmarkFailure("error")]
                        self.assertIs(fns[0], fatal.fn)
                        raise error

                    provider.benchmark_isolated.side_effect = benchmark

                    def measurer(
                        finalists,
                        selected_policy,
                        *,
                        provider=provider,
                        warm_failed=warm_failed,
                        fatal=fatal,
                    ):
                        self.assertEqual(finalists, [warm_failed, fatal])
                        return _WorkerFinalSelectionMeasurer(
                            provider,
                            [m.fn for m in finalists],
                            private_copies=False,
                            timeout_s=1.0,
                        )

                    with (
                        patch.dict(
                            os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2"}
                        ),
                        _finalization_tail(search, measurer),
                    ):
                        if flash and not has_safe:
                            with self.assertRaises(BenchmarkWorkerUnkillable) as caught:
                                search._finalize()
                            self.assertIs(caught.exception, error)
                        else:
                            self.assertEqual(
                                search._finalize(), (safe if flash else alias).config
                            )
                    self.assertEqual(observed, [warm_failed.fn, fatal.fn])
                    self.assertEqual(
                        search._fallback_excluded_configs,
                        {warm_failed.config, fatal.config},
                    )
                    if flash:
                        self.assertEqual(alias.status, "timeout")
                        self.assertEqual(alias.perfs, [float("inf")])
                        provider.invalidate_effective_source_hash.assert_called_once_with(
                            "shared"
                        )
                    else:
                        self.assertEqual(alias.status, "ok")
                        self.assertEqual(alias.perfs, [1.0])
                        self.assertEqual(fatal.perfs, [0.5])
                        provider.invalidate_effective_source_hash.assert_not_called()

    def test_failed_round_survivor_falls_back_to_screen_passed_finalist(self) -> None:
        for flash in (False, True):
            for status in ("error", "timeout"):
                with self.subTest(flash=flash, status=status):
                    failed, screen_failed, eligible, *others = members = [
                        _member(16 * 2**i, 0.5 + i / 10) for i in range(6)
                    ]
                    policy = FinalSelectionConfig(
                        top_k=1,
                        rounds=2,
                        thermal_warmup_ms=0,
                        tiebreak_rounds=0,
                    )
                    search = _make_search(members, policy=policy)
                    search.config_spec = _shared_source_spec(flash, failed)
                    search.benchmark_provider.invalidate_effective_source_hash = Mock()
                    count = len(members)

                    def readings(
                        member,
                        window,
                        *,
                        screen_failed=screen_failed,
                        status=status,
                        count=count,
                    ):
                        if member is screen_failed or window > count:
                            return IsolatedBenchmarkFailure(status)
                        return member.perf

                    measurer = _FakeMeasurer(readings)
                    with patch.object(
                        search, "_final_selection_measurer", new=measurer
                    ):
                        selected = search._run_final_selection(
                            members, set(), failed, policy
                        )
                    self.assertIs(selected, eligible)
                    self.assertEqual(measurer.measured(), [*members, failed])
                    self.assertEqual(selected.perfs, [0.7])
                    self.assertTrue(all(member.status == "ok" for member in others))
                    metrics = search._autotune_metrics.final_selection
                    assert metrics is not None
                    self.assertEqual(
                        metrics["selected_config_id"],
                        canonical_config_id(eligible.config),
                    )
                    self.assertEqual(metrics["selected_by"], "search fallback")
                    self.assertEqual(
                        metrics["shortlist_rows"][1]["screen_status"], status
                    )
                    self.assertFalse(metrics["shortlist_rows"][2]["survived"])

    def test_incomplete_fallback_excludes_aliases_of_an_errored_finalist(
        self,
    ) -> None:
        for status, all_failed in (
            ("timeout", False),
            ("timeout", True),
            ("error", False),
            ("error", True),
        ):
            with self.subTest(status=status, all_failed=all_failed):
                failed, incomplete = members = [_member(16, 0.5), _member(32, 1.0)]
                policy = FinalSelectionConfig(
                    top_k=2,
                    rounds=2,
                    thermal_warmup_ms=0,
                    screen_rep_ms=0,
                    tiebreak_rounds=0,
                )
                search = _make_search(members, policy=policy)
                search.config_spec = _shared_source_spec(False, failed, incomplete)
                search.benchmark_provider.invalidate_effective_source_hash = Mock()
                measurer = _FakeMeasurer(
                    lambda member, _window, failed=failed, all_failed=all_failed, status=status: (
                        IsolatedBenchmarkFailure(status)
                        if member is failed or all_failed
                        else None
                    )
                )
                with patch.object(search, "_final_selection_measurer", new=measurer):
                    if all_failed or status == "error":
                        with self.assertRaises(helion.exc.NoConfigFound):
                            search._run_final_selection(members, set(), failed, policy)
                    else:
                        self.assertIs(
                            search._run_final_selection(members, set(), failed, policy),
                            incomplete,
                        )
                invalidate = search.benchmark_provider.invalidate_effective_source_hash
                if status == "error":
                    for member in members:
                        self.assertEqual(member.perfs, [float("inf")])
                        self.assertEqual(member.status, "error")
                    invalidate.assert_called_once_with("shared")
                else:
                    self.assertEqual(failed.perfs, [0.5])
                    self.assertEqual(incomplete.perfs, [1.0])
                    self.assertEqual(failed.status, "ok")
                    self.assertEqual(incomplete.status, "ok")
                    invalidate.assert_not_called()
                self.assertEqual(_rows(search)[0]["disqualified"], status)

    def test_warm_skip_indices_follow_rank_zero_source_partition(self) -> None:
        for rank0_alias in (False, True):
            with self.subTest(rank0_alias=rank0_alias):
                broadcasts = []

                def run(rank, *, rank0_alias=rank0_alias, broadcasts=broadcasts):
                    failed, alias, best, other = members = [
                        _member(16, 0.5),
                        _member(32, 2.0),
                        _member(64, 1.0),
                        _member(128, 3.0),
                    ]
                    policy = FinalSelectionConfig(
                        top_k=1, rounds=2, thermal_warmup_ms=100, tiebreak_rounds=0
                    )
                    search = _make_search(
                        members, policy=policy, process_group_name="autotune"
                    )
                    local_alias = rank0_alias if rank == 0 else not rank0_alias
                    search.config_spec = _shared_source_spec(
                        True, failed, *([alias] if local_alias else [])
                    )
                    search.benchmark_provider.invalidate_effective_source_hash = Mock()
                    measurer = _FakeMeasurer(lambda member, _window: member.perf)

                    sync = _replay_sync(rank, broadcasts)

                    with (
                        patch.object(search, "_final_selection_measurer", new=measurer),
                        patch.object(
                            measurer,
                            "warm",
                            return_value=IsolatedBenchmarkFailure("timeout"),
                        ),
                        patch.object(
                            base_search_module, "sync_object", side_effect=sync
                        ),
                    ):
                        selected = search._run_final_selection(
                            members, set(), failed, policy
                        )
                    self.assertIs(selected, best)
                    metrics = search._autotune_metrics.final_selection
                    self.assertIsNotNone(metrics)
                    rows = metrics["shortlist_rows"]
                    self.assertEqual(
                        rows[1]["screen_status"], "not_run" if rank0_alias else "ok"
                    )
                    return [
                        (m.config, warm, rep) for kind, m, warm, rep in measurer.windows
                    ]

                windows0 = run(0)
                windows1 = run(1)
                self.assertEqual(windows0, windows1)
                self.assertEqual(broadcasts, [])

    def test_worker_abort_preserves_the_separate_second_column_policy(self) -> None:
        failed, unkillable, safe = members = [
            _member(16, 1.0),
            _member(32, 1.0),
            _member(64, 1.0),
        ]
        policy = FinalSelectionConfig(
            top_k=3,
            rounds=2,
            thermal_warmup_ms=0,
            screen_rep_ms=0,
            tiebreak_rounds=2,
        )
        search = _make_search(members, policy=policy)
        search.config_spec = _shared_source_spec(True, failed)
        search.benchmark_provider.invalidate_effective_source_hash = Mock()
        error = BenchmarkWorkerUnkillable("worker survived SIGKILL")
        error.fn_index = 1

        def second(member, window):
            if member is failed:
                return IsolatedBenchmarkFailure("timeout")
            raise error

        measurer = _FakeMeasurer(
            lambda member, window: 1.0, second_model=second, regime_label="replay"
        )
        with (
            patch.dict(os.environ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertRaises(BenchmarkWorkerUnkillable) as caught,
        ):
            _clear_regime_envs()
            search._run_final_selection(members, set(), failed, policy)
        self.assertIs(caught.exception, error)
        self.assertEqual(
            [member for _, member, _, _ in measurer.second_windows],
            [failed, unkillable],
        )
        self.assertEqual(search._fallback_excluded_configs, {unkillable.config})
        self.assertEqual(failed.status, "ok")
        self.assertEqual(failed.perfs, [1.0])
        search.benchmark_provider.invalidate_effective_source_hash.assert_not_called()

    def test_screen_failure_excludes_source_alias_before_the_cut(self) -> None:
        failed, alias, best, incumbent = members = [
            _member(16, 0.9),
            _member(32, 1.0),
            _member(64, 1.1),
            _member(128, 1.2),
        ]
        policy = FinalSelectionConfig(
            top_k=1, rounds=2, thermal_warmup_ms=0, tiebreak_rounds=0
        )
        search = _make_search(members, policy=policy)
        search.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            final_selection_family_keys=(),
            backend=SimpleNamespace(
                default_final_selection_regime=lambda: None,
                generated_source_hash=lambda fn: (
                    "shared" if fn in (failed.fn, alias.fn) else None
                ),
            ),
        )
        invalidate = search.benchmark_provider.invalidate_effective_source_hash = Mock()
        measurer = _FakeMeasurer(
            lambda member, _window: (
                IsolatedBenchmarkFailure("timeout") if member is failed else member.perf
            )
        )
        with patch.object(search, "_final_selection_measurer", new=measurer):
            selected = search._run_final_selection(
                members, {alias.config}, incumbent, policy
            )
        self.assertIs(selected, best)
        self.assertEqual(
            measurer.measured()[len(members) :], [best, incumbent, incumbent, best]
        )
        self.assertEqual(failed.perfs, [float("inf")])
        self.assertEqual(alias.perfs, [float("inf")])
        invalidate.assert_called_with("shared")
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        rows = metrics["shortlist_rows"]
        self.assertEqual(rows[0]["screen_status"], "timeout")
        self.assertEqual(rows[1]["screen_status"], "ok")
        self.assertEqual(rows[1]["quarantined"], "timeout")
        self.assertFalse(rows[1]["survived"])

    def test_second_group_uses_eligible_anchor_and_retry_discards_observations(
        self,
    ) -> None:
        # The alias is 1% faster than A, putting B outside its tie group.
        # After the source fails, A and B are tied and B wins the second regime.
        # A private-copy retry must not commit the first attempt's observations.
        for retry in (False, True):
            with self.subTest(retry=retry):
                failed, alias, a, b = members = [
                    _member(16, 0.98),
                    _member(32, 1.0),
                    _member(64, 1.009),
                    _member(128, 1.015),
                ]
                original = [list(member.perfs) for member in members]
                policy = FinalSelectionConfig(
                    top_k=4,
                    rounds=2,
                    thermal_warmup_ms=0,
                    screen_rep_ms=0,
                    tiebreak_rounds=2,
                    tie_tolerance=0.01,
                )
                search = _make_search(members, policy=policy)
                search.config_spec = SimpleNamespace(
                    cute_flash_search_enabled=True,
                    final_selection_family_keys=(),
                    backend=SimpleNamespace(
                        default_final_selection_regime=lambda: None,
                        generated_source_hash=lambda fn, failed=failed, alias=alias: (
                            "shared" if fn in (failed.fn, alias.fn) else None
                        ),
                    ),
                )
                invalidate = (
                    search.benchmark_provider.invalidate_effective_source_hash
                ) = Mock()
                measurer = _FakeMeasurer(
                    lambda member, _window, failed=failed: (
                        IsolatedBenchmarkFailure("timeout")
                        if member is failed
                        else member.perf
                    ),
                    regime_label="replay",
                )

                def second_model(
                    member: PopulationMember,
                    _window: int,
                    *,
                    measurer: _FakeMeasurer = measurer,
                    members: list[PopulationMember] = members,
                    original: list[list[float]] = original,
                    invalidate: Mock = invalidate,
                    retry: bool = retry,
                    b: PopulationMember = b,
                ) -> float:
                    if retry and measurer.entered == 1:
                        self.assertEqual([member.perfs for member in members], original)
                        invalidate.assert_not_called()
                        raise base_search_module._RetryWithoutPrivateCopies
                    return 0.5 if member is b else 1.0

                measurer.second_model = second_model
                with (
                    patch.dict(os.environ),
                    patch.object(search, "_final_selection_measurer", new=measurer),
                ):
                    _clear_regime_envs()
                    selected = search._run_final_selection(members, set(), a, policy)
                self.assertIs(selected, b)
                self.assertEqual(
                    {id(w[1]) for w in measurer.second_windows}, {id(a), id(b)}
                )
                self.assertEqual(measurer.entered, 2 if retry else 1)
                self.assertEqual(a.perfs, [1.009, 1.009])
                self.assertEqual(b.perfs, [1.015, 1.015])
                self.assertEqual(alias.perfs, [float("inf")])

    def test_all_quarantined_records_failure_before_raising(self) -> None:
        for phase in ("warmup", "screen", "rounds"):
            with self.subTest(phase=phase):
                screened = phase != "rounds"
                members = [_member(16 * (index + 1), 1.0 + index) for index in range(4)]
                failed = members[0]
                policy = FinalSelectionConfig(
                    top_k=1 if screened else 4,
                    rounds=2,
                    thermal_warmup_ms=100 if phase == "warmup" else 0,
                    tiebreak_rounds=0,
                )
                search = _make_search(members, policy=policy)
                search.config_spec = SimpleNamespace(
                    cute_flash_search_enabled=True,
                    final_selection_family_keys=(),
                    backend=SimpleNamespace(
                        default_final_selection_regime=lambda: None,
                        generated_source_hash=lambda _fn: "shared",
                    ),
                )
                search.benchmark_provider.invalidate_effective_source_hash = Mock()
                measurer = _FakeMeasurer(
                    lambda member, _window, failed=failed: (
                        IsolatedBenchmarkFailure("error")
                        if member is failed
                        else member.perf
                    )
                )
                with (
                    patch.object(search, "_final_selection_measurer", new=measurer),
                    patch.object(
                        measurer,
                        "warm",
                        return_value=IsolatedBenchmarkFailure("error")
                        if phase == "warmup"
                        else 1.0,
                    ),
                    self.assertRaises(helion.exc.NoConfigFound),
                ):
                    search._run_final_selection(members, set(), failed, policy)
                metrics = search._autotune_metrics.final_selection
                assert metrics is not None
                self.assertIsNone(metrics["selected_config_id"])
                self.assertIsNone(metrics["selected_by"])
                rows = metrics["shortlist_rows"]
                self.assertEqual([row["search_ms"] for row in rows], [1, 2, 3, 4])
                self.assertEqual([row["quarantined"] for row in rows], ["error"] * 4)
                self.assertEqual([row["survived"] for row in rows], [not screened] * 4)
                self.assertEqual(len(metrics["rows"]), 0 if screened else 4)
                self.assertEqual(
                    [member.perfs for member in members], [[float("inf")]] * 4
                )
                if phase == "warmup":
                    self.assertEqual(measurer.measured(), [])
                    self.assertEqual(
                        [row["screen_status"] for row in rows], ["not_run"] * 4
                    )
                    self.assertEqual(
                        [row["warmup_status"] for row in rows],
                        ["error", "not_run", "not_run", "not_run"],
                    )

    def test_unscreened_records_explain_history_ranking(self) -> None:
        for verified in (False, True):
            with self.subTest(verified=verified):
                incumbent = _member(16, 1.0)
                lucky = _member(32, 0.9)
                lucky.perfs.append(1.2)
                members = [incumbent, lucky, _member(64, 1.1)]
                policy = FinalSelectionConfig(
                    top_k=1,
                    rounds=1,
                    thermal_warmup_ms=0,
                    screen_rep_ms=0,
                    tiebreak_rounds=0,
                )
                search = _make_search(members, policy=policy)
                search.config_spec.cute_flash_search_enabled = verified
                with patch.object(
                    search,
                    "_final_selection_measurer",
                    new=_FakeMeasurer(lambda member, _window: member.perf),
                ):
                    search._run_final_selection(members, set(), incumbent, policy)
                metrics = search._autotune_metrics.final_selection
                assert metrics is not None
                row = metrics["shortlist_rows"][1]
                self.assertEqual(row["search_ms"], 0.9)
                self.assertEqual(row["rank_ms"], 1.2 if verified else 0.9)
                self.assertEqual(row["screen_status"], "not_run")
                self.assertEqual(row["survived"], not verified)

    def test_screen_runs_only_when_the_shortlist_exceeds_the_finalists(
        self,
    ) -> None:
        # The run and the budget estimate agree: a shortlist of top_k + 1
        # (the finalists the rounds take at the least) is not screened, and
        # the estimate counts up to top_k + 2 finalists (the best pinned seed
        # and the incumbent both survive outside the top_k).
        # explicit windows tell the screen's windows apart from the rounds'
        policy = FinalSelectionConfig(
            top_k=4,
            rounds=2,
            thermal_warmup_ms=0,
            warmup_ms=100,
            rep_ms=500,
            screen_warmup_ms=50,
            screen_rep_ms=200,
        )
        self.assertFalse(policy.screens(5))
        self.assertTrue(policy.screens(6))
        self.assertEqual(policy.finalists(5), 5)
        self.assertEqual(policy.finalists(6), 6)
        # plus the family quota's representatives (two by default)
        self.assertEqual(policy.finalists(7), 7)
        self.assertEqual(policy.finalists(9), 8)
        no_quota = dataclasses.replace(policy, family_finalists=0)
        self.assertEqual(no_quota.finalists(7), 6)
        self.assertEqual(policy.finalists(3), 3)
        # Without a screen the search's numbers rank the shortlist; the best
        # top_k go on, plus the best pinned seed when it is not among them.
        for count, screened, pinned_last in (
            (5, False, False),
            (5, False, True),
            (6, True, True),
        ):
            members = [_member(16 * (i + 1), 1.0 + 0.1 * i) for i in range(count)]
            pinned = [members[-1]] if pinned_last else []
            search = _make_search(members, policy=policy, pinned=pinned)
            measurer = _FakeMeasurer(lambda member, _n: member.perf)
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
            ):
                search.final_rebenchmark_best(members[0])
            screen_windows = [
                w
                for w in measurer.windows
                if w[2:] == (policy.screen_warmup_ms, policy.screen_rep_ms)
            ]
            self.assertEqual(len(screen_windows), count if screened else 0)
            round_windows = [
                w
                for w in measurer.windows
                if w[2:] == (policy.warmup_ms, policy.rep_ms)
            ]
            self.assertEqual(len(round_windows), 2 * (5 if pinned_last else 4))
            survivors = {w[1].config for w in round_windows}
            self.assertEqual(survivors, {m.config for m in (*members[:4], *pinned)})
            metrics = search._autotune_metrics.final_selection
            assert metrics is not None
            self.assertEqual(
                {row["screen_status"] for row in metrics["shortlist_rows"]},
                {"ok" if screened else "not_run"},
            )

    def test_even_rounds_cancel_linear_drift(self) -> None:
        # Under a 0.1%/window slowdown the median of three alternating rounds
        # samples position k at window 2n-1-k: the last finalist is measured
        # earliest and a 0.6%-slower config wins. With four rounds the two
        # middle samples of every position sum to the same window, so the
        # true best wins. The default is therefore even.
        self.assertEqual(FinalSelectionConfig().rounds % 2, 0)
        count = 9
        members = [_member(16 * (i + 1), 1.0 + 0.01 * i) for i in range(count)]
        truth = {id(member): 1.01 for member in members}
        truth[id(members[0])] = 1.000  # the true best, first by the search
        truth[id(members[-1])] = 1.006  # 0.6% slower, last by the search

        def run(rounds: int) -> PopulationMember:
            policy = FinalSelectionConfig(
                top_k=count, rounds=rounds, screen_rep_ms=0, thermal_warmup_ms=0
            )
            fresh = [copy.deepcopy(member) for member in members]
            fresh_truth = {
                id(new): truth[id(old)] for new, old in zip(fresh, members, strict=True)
            }
            search = _make_search(fresh, policy=policy)
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}
                ),
                patch.object(
                    search,
                    "_final_selection_measurer",
                    new=_FakeMeasurer(
                        lambda member, n: fresh_truth[id(member)] * (1.0 + 0.001 * n)
                    ),
                ),
            ):
                return search.final_rebenchmark_best(fresh[0])

        self.assertEqual(run(3).config, members[-1].config)
        self.assertEqual(run(4).config, members[0].config)

    def test_pinned_seed_within_tolerance_wins_the_tie(self) -> None:
        seed = _member(32, 1.2)
        rival = _member(64, 1.0)
        policy = FinalSelectionConfig(top_k=4, rounds=1, screen_rep_ms=0)
        search = _make_search([rival, seed], policy=policy, pinned=[seed])
        readings = {id(seed): 1.000, id(rival): 0.999}
        with (
            patch.object(
                search,
                "_final_selection_measurer",
                new=_FakeMeasurer(lambda member, _n: readings[id(member)]),
            ),
            patch.dict(
                os.environ,
                {"HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE": "0.01"},
            ),
        ):
            self.assertIs(search.final_rebenchmark_best(rival), seed)

    def test_finalist_without_readings_cannot_win(self) -> None:
        stale = _member(32, 0.5)  # search reading nobody could reproduce
        steady = _member(64, 1.0)
        policy = FinalSelectionConfig(top_k=4, rounds=2, screen_rep_ms=0)
        search = _make_search([stale, steady], policy=policy)

        def model(member: PopulationMember, _window_number: int) -> object:
            if member is stale:
                return IsolatedBenchmarkFailure("timeout")
            return 1.0

        with patch.object(
            search, "_final_selection_measurer", new=_FakeMeasurer(model)
        ):
            selected = search.final_rebenchmark_best(stale)

        self.assertIs(selected, steady)
        failed = [row for row in _rows(search) if row["disqualified"] is not None]
        self.assertEqual([row["disqualified"] for row in failed], ["timeout"])
        self.assertIsNone(failed[0]["median_ms"])

    def test_a_failed_or_missing_round_disqualifies_the_finalist(self) -> None:
        # One lucky reading must not win: a finalist that timed out in later
        # rounds, or produced no reading in one, is out even though the
        # readings it has are the lowest.
        lucky = _member(32, 0.6)
        flaky = _member(48, 0.7)
        steady = _member(64, 1.0)
        policy = FinalSelectionConfig(top_k=4, rounds=3, screen_rep_ms=0)
        search = _make_search([lucky, flaky, steady], policy=policy)
        seen: dict[int, int] = {}

        def model(member: PopulationMember, _window_number: int) -> object:
            seen[id(member)] = seen.get(id(member), 0) + 1
            if member is lucky:
                return (
                    0.5
                    if seen[id(member)] == 1
                    else IsolatedBenchmarkFailure("timeout")
                )
            if member is flaky:
                return None if seen[id(member)] == 2 else 0.4
            return 1.0

        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}),
            patch.object(search, "_final_selection_measurer", new=_FakeMeasurer(model)),
        ):
            selected = search.final_rebenchmark_best(lucky)

        self.assertIs(selected, steady)
        rows = {row["search_ms"]: row for row in _rows(search)}
        self.assertEqual(set(rows), {0.6, 0.7, 1.0})
        self.assertEqual(rows[0.6]["disqualified"], "timeout")
        self.assertEqual(rows[0.6]["rounds_ms"], [0.5])
        self.assertEqual(rows[0.7]["disqualified"], "incomplete")
        self.assertEqual(rows[0.7]["rounds_ms"], [0.4])
        self.assertIsNone(rows[0.7]["median_ms"])
        self.assertEqual(rows[1.0]["median_ms"], 1.0)
        self.assertEqual(rows[1.0]["rounds_ms"], [1.0] * 3)

    def test_disqualified_finalists_are_not_timed_again(self) -> None:
        # A finalist that timed out, errored or missed a reading cannot
        # compete any more, so the later rounds skip it (a hung finalist
        # would otherwise cost each of them a timeout); its rivals keep
        # their full rounds and the verdicts are unchanged.
        hung = _member(32, 0.6)
        flaky = _member(48, 0.7)
        steady = _member(64, 1.0)
        policy = FinalSelectionConfig(top_k=4, rounds=4, screen_rep_ms=0)
        search = _make_search([hung, flaky, steady], policy=policy)
        windows: dict[int, int] = {}

        def model(member: PopulationMember, _window_number: int) -> object:
            windows[id(member)] = windows.get(id(member), 0) + 1
            if member is hung:
                return IsolatedBenchmarkFailure("timeout")
            if member is flaky:
                return None if windows[id(member)] == 2 else 0.4
            return 1.0

        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}),
            patch.object(search, "_final_selection_measurer", new=_FakeMeasurer(model)),
        ):
            selected = search.final_rebenchmark_best(hung)

        self.assertIs(selected, steady)
        self.assertEqual(
            (windows[id(hung)], windows[id(flaky)], windows[id(steady)]), (1, 2, 4)
        )
        rows = {row["search_ms"]: row for row in _rows(search)}
        self.assertEqual(rows[0.6]["disqualified"], "timeout")
        self.assertEqual(rows[0.6]["rounds_ms"], [])
        self.assertEqual(rows[0.7]["disqualified"], "incomplete")
        self.assertEqual(rows[0.7]["rounds_ms"], [0.4])
        self.assertIsNone(rows[1.0]["disqualified"])
        self.assertEqual(rows[1.0]["rounds_ms"], [1.0] * 4)

    def test_finalists_without_readings_are_reported(self) -> None:
        # A benchmark worker whose device filled up fails every finalist but
        # the pinned default (the smallest kernel, it still loads): picking
        # the default, ~8x slower than the search's best, must not go
        # unremarked.
        default = _member(16, 120.0)
        fast = [_member(32, 15.0), _member(64, 15.5), _member(128, 16.0)]
        policy = FinalSelectionConfig(top_k=4, rounds=2, screen_rep_ms=0)
        search = _make_search([*fast, default], policy=policy, pinned=[default])
        search.log = Mock()

        def model(member: PopulationMember, _window_number: int) -> object:
            return 120.0 if member is default else None

        with (
            patch.dict(os.environ, _SHORTLIST_ALL),
            patch.object(search, "_final_selection_measurer", new=_FakeMeasurer(model)),
        ):
            selected = search.final_rebenchmark_best(fast[0])

        self.assertIs(selected, default)
        self.assertEqual(
            [row["disqualified"] for row in _rows(search)],
            [None, "incomplete", "incomplete", "incomplete"],
        )
        self.assertIn(
            "Final selection took no eligible complete steady-window readings for "
            "3 of 4 finalists; selecting among the rest.",
            [str(call.args[0]) for call in search.log.warning.call_args_list],
        )

    def test_no_readings_at_all_keeps_the_search_best(self) -> None:
        best = _member(32, 0.9)
        other = _member(64, 1.0)
        policy = FinalSelectionConfig(top_k=4, rounds=2, screen_rep_ms=0)
        search = _make_search([best, other], policy=policy)
        with patch.object(
            search,
            "_final_selection_measurer",
            new=_FakeMeasurer(lambda _member, _n: None),
        ):
            self.assertIs(search.final_rebenchmark_best(best), best)

    def test_incumbent_is_always_a_finalist(self) -> None:
        # A later phase re-timed the incumbent above the shortlist's search
        # numbers; it still defends its title in the shootout: shortlisted,
        # timed in every round whether the shortlist is screened (and it
        # screens last) or ranked by those numbers, and it wins when the
        # steady windows side with it.
        incumbent = _member(16, 2.0)
        cases = [
            # the default policy: eight shortlisted plus the incumbent is not
            # more than top_k + 1, so there is no screen
            (
                FinalSelectionConfig(),
                "8",
                [_member(32 * (i + 1), 1.0 + 0.01 * i) for i in range(8)],
                False,
            ),
            (
                FinalSelectionConfig(top_k=1, rounds=2, screen_rep_ms=0),
                "2",
                [_member(32, 1.0), _member(64, 1.1), _member(96, 1.2)],
                False,
            ),
            (
                # a screen window shorter than the rounds' so the count below
                # sees the rounds alone
                FinalSelectionConfig(top_k=1, rounds=2, screen_rep_ms=200),
                "2",
                [_member(32, 1.0), _member(64, 1.1), _member(96, 1.2)],
                True,
            ),
        ]
        for policy, top_k, others, screened in cases:
            search = _make_search([*others, incumbent], policy=policy)
            measurer = _FakeMeasurer(
                lambda member, _n: 0.5 if member is incumbent else 1.0
            )
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": top_k}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
            ):
                selected = search.final_rebenchmark_best(incumbent)
            shortlist = [*others[: int(top_k)], incumbent]
            self.assertEqual(measurer.finalists, shortlist)
            self.assertEqual(policy.screens(len(shortlist)), screened, policy)
            rounds_of_incumbent = [
                window
                for window in measurer.windows
                if window[0] == "measure"
                and window[1] is incumbent
                and window[3] == policy.rep_ms
            ]
            self.assertEqual(len(rounds_of_incumbent), policy.rounds, policy)
            self.assertIs(selected, incumbent, policy)
            self.assertEqual(incumbent.perf, 0.5)
            incumbent.perfs[:] = [2.0]

    def test_distributed_ranks_follow_rank_zero(self) -> None:
        # Measurements are rank-local; rank 0's screen and survivors (with the
        # incumbent, ``members[0]``), their order, each round's skip list and
        # the final timings are broadcast so every rank takes the same
        # windows together and applies the same numbers.
        count = 6
        members = [_member(16 * (i + 1), 1.0 + 0.1 * i) for i in range(count)]
        rank0_truth = {id(m): 1.0 + 0.1 * i for i, m in enumerate(members)}
        rank0_truth[id(members[4])] = 0.90
        rank0_truth[id(members[5])] = 0.91
        rank1_truth = {id(m): 1.0 + 0.1 * i for i, m in enumerate(members)}
        rank1_truth[id(members[0])] = 0.80
        rank1_truth[id(members[1])] = 0.81
        # explicit windows so the round windows below are told apart from
        # the screen's
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=1000,
            warmup_ms=100,
            rep_ms=500,
            screen_warmup_ms=50,
            screen_rep_ms=200,
        )
        broadcasts: list[object] = []

        rank0_sync = _replay_sync(0, broadcasts)
        rank1_sync = _replay_sync(1, broadcasts)

        diagnostics = []

        def run(
            truth: dict[int, float], sync: Callable[..., object]
        ) -> tuple[PopulationMember, _FakeMeasurer, list[PopulationMember]]:
            fresh = [copy.deepcopy(member) for member in members]
            fresh_truth = {
                id(new): truth[id(old)] for new, old in zip(fresh, members, strict=True)
            }
            search = _make_search(fresh, policy=policy, process_group_name="autotune")

            def model(member: PopulationMember, window: int) -> object:
                # This rank-local failure must not overwrite rank 0's successful
                # screen in either the survivor decision or its diagnostics.
                if sync is rank1_sync and member is fresh[4] and window <= count:
                    return IsolatedBenchmarkFailure("timeout")
                return fresh_truth[id(member)]

            measurer = _FakeMeasurer(model)
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "12"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
                patch.object(
                    measurer,
                    "warm",
                    return_value=1.0
                    if sync is rank0_sync
                    else IsolatedBenchmarkFailure("error"),
                ),
                patch.object(base_search_module, "sync_object", side_effect=sync),
            ):
                selected = search.final_rebenchmark_best(fresh[0])
            diagnostics.append(search._autotune_metrics.final_selection)
            return selected, measurer, fresh

        selected0, measurer0, fresh0 = run(rank0_truth, rank0_sync)
        # Plan, warmup evidence, shortlist evidence, survivors, each round's
        # skip list, and results with their authoritative raw samples.
        self.assertEqual(len(broadcasts), 5 + policy.rounds)
        selected1, measurer1, fresh1 = run(rank1_truth, rank1_sync)
        self.assertEqual(broadcasts, [])
        self.assertEqual(diagnostics[0]["shortlist_rows"][0]["warmup_status"], "ok")
        self.assertEqual(diagnostics[1]["shortlist_rows"][0]["warmup_status"], "ok")

        self.assertEqual(selected0.config, members[4].config)
        self.assertEqual(selected1.config, selected0.config)
        rounds0 = [w[1].config for w in measurer0.windows if w[2:] == (100, 500)]
        rounds1 = [w[1].config for w in measurer1.windows if w[2:] == (100, 500)]
        self.assertEqual(
            rounds0,
            [
                members[4].config,
                members[5].config,
                members[0].config,
                members[0].config,
                members[5].config,
                members[4].config,
            ],
        )
        self.assertEqual(rounds1, rounds0)
        # rank 1 applies rank 0's medians to its own members
        self.assertEqual(fresh1[4].perf, fresh0[4].perf)
        self.assertEqual(fresh1[5].perf, fresh0[5].perf)
        self.assertEqual(fresh1[4].perf, 0.90)
        self.assertEqual(
            diagnostics[0]["shortlist_rows"], diagnostics[1]["shortlist_rows"]
        )
        self.assertEqual(diagnostics[0]["rows"], diagnostics[1]["rows"])
        for row in diagnostics[1]["shortlist_rows"]:
            member = next(
                m for m in members if canonical_config_id(m.config) == row["config_id"]
            )
            self.assertEqual(row["screen_ms"], rank0_truth[id(member)])
            self.assertEqual(row["rank_ms"], rank0_truth[id(member)])
            self.assertEqual(row["screen_status"], "ok")

    def test_flash_warmup_eligibility_follows_rank_zero(self) -> None:
        # Exercise both directions: ignore rank 1's local failure when rank 0
        # succeeds, and propagate rank 0's failure to a successful rank 1.
        for rank0_failed in (False, True):
            with self.subTest(rank0_failed=rank0_failed):
                policy = FinalSelectionConfig(
                    top_k=1, rounds=2, thermal_warmup_ms=100, tiebreak_rounds=0
                )
                broadcasts: list[object] = []

                def run(
                    rank: int,
                    *,
                    policy=policy,
                    broadcasts=broadcasts,
                    rank0_failed=rank0_failed,
                ):
                    members = [_member(16 * (i + 1), 0.5 + i) for i in range(4)]
                    incumbent, alias, best, _other = members
                    search = _make_search(
                        members, policy=policy, process_group_name="autotune"
                    )
                    search.benchmark_provider.invalidate_effective_source_hash = Mock()
                    search.config_spec = _shared_source_spec(True, incumbent, alias)
                    measurer = _FakeMeasurer(lambda member, _window: member.perf)

                    sync = _replay_sync(rank, broadcasts)

                    local_failure = rank0_failed if rank == 0 else not rank0_failed
                    with (
                        patch.object(search, "_final_selection_measurer", new=measurer),
                        patch.object(
                            measurer,
                            "warm",
                            return_value=IsolatedBenchmarkFailure("timeout")
                            if local_failure
                            else 1.0,
                        ),
                        patch.object(
                            base_search_module, "sync_object", side_effect=sync
                        ),
                    ):
                        selected = search._run_final_selection(
                            members, {alias.config}, incumbent, policy
                        )
                    self.assertIs(selected, best if rank0_failed else incumbent)
                    if rank0_failed:
                        self.assertEqual(incumbent.perfs, [float("inf")])
                        self.assertEqual(alias.perfs, [float("inf")])
                        self.assertNotIn(incumbent, measurer.measured())
                        self.assertNotIn(alias, measurer.measured())
                        search.benchmark_provider.invalidate_effective_source_hash.assert_called_once_with(
                            "shared"
                        )
                    else:
                        self.assertEqual(incumbent.status, "ok")
                        self.assertEqual(alias.status, "ok")
                        self.assertIn(incumbent, measurer.measured())
                        self.assertIn(alias, measurer.measured())
                        search.benchmark_provider.invalidate_effective_source_hash.assert_not_called()
                    metrics = search._autotune_metrics.final_selection
                    assert metrics is not None
                    rows = metrics["shortlist_rows"]
                    self.assertEqual(
                        rows[0]["warmup_status"], "timeout" if rank0_failed else "ok"
                    )
                    self.assertEqual(
                        [row["screen_status"] for row in rows[:2]],
                        ["not_run"] * 2 if rank0_failed else ["ok"] * 2,
                    )
                    return (
                        selected.config,
                        [m.config for m in measurer.measured()],
                        rows,
                    )

                result0 = run(0)
                self.assertTrue(broadcasts)
                result1 = run(1)
                self.assertEqual(broadcasts, [])
                self.assertEqual(result0, result1)

    def test_budget_sizes_the_phase_then_skips_it(self) -> None:
        noisy = _member(32, 0.9)
        stable = _member(64, 1.0)
        readings = {id(noisy): 1.05, id(stable): 1.00}
        policy = FinalSelectionConfig(top_k=4)

        # 15 s left of a 100 s budget: no room for four rounds with a thermal
        # warmup, so the plan shrinks to two rounds without one.
        search = _make_search(
            [noisy, stable], policy=policy, budget_seconds=100, budget_elapsed=85.0
        )
        measurer = _FakeMeasurer(lambda member, _n: readings[id(member)])
        with patch.object(search, "_final_selection_measurer", new=measurer):
            self.assertIs(search.final_rebenchmark_best(noisy), stable)
        self.assertEqual(
            measurer.policies,
            [
                dataclasses.replace(
                    policy,
                    rounds=2,
                    top_k=2,
                    thermal_warmup_ms=0,
                    screen_rep_ms=0,
                    tiebreak_rounds=0,
                    family_finalists=0,
                )
            ],
        )
        self.assertEqual([w[0] for w in measurer.windows], ["measure"] * 4)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(cast("dict[str, object]", metrics["policy"])["rounds"], 2)

        # The budget is spent: not even the smallest plan fits, so the phase
        # is skipped and the search's best is returned untouched.
        search = _make_search(
            [noisy, stable], policy=policy, budget_seconds=1, budget_elapsed=2.0
        )
        measurer = _FakeMeasurer(lambda member, _n: readings[id(member)])
        perfs_before = list(noisy.perfs)
        with patch.object(search, "_final_selection_measurer", new=measurer):
            self.assertIs(search.final_rebenchmark_best(noisy), noisy)
        self.assertEqual(measurer.windows, [])
        self.assertIsNone(search._autotune_metrics.final_selection)
        self.assertEqual(noisy.perfs, perfs_before)

        # Without a budget the profile's policy runs as is.
        search = _make_search([noisy, stable], policy=policy)
        measurer = _FakeMeasurer(lambda member, _n: readings[id(member)])
        with patch.object(search, "_final_selection_measurer", new=measurer):
            search.final_rebenchmark_best(noisy)
        self.assertEqual(measurer.policies, [policy])

        legacy = _make_search(
            [noisy, stable], policy=None, budget_seconds=1, budget_elapsed=2.0
        )
        with patch.object(legacy, "rebenchmark") as rebenchmark:
            self.assertIs(legacy.final_rebenchmark_best(noisy), noisy)
        rebenchmark.assert_not_called()

    def test_budget_counts_the_second_column_only_where_it_can_run(self) -> None:
        """A per-call flushed selection (the default) takes no second
        column, so the reserve the search keeps for the phase and the plan
        the phase is sized to leave the column out; a warm selection
        (HELION_AUTOTUNE_L2_FLUSH=replay) or an explicit target regime
        reserves it for every finalist, its upper bound. The cache policy
        keeps the profile's fields in either regime."""
        members = [_member(32, 1.0), _member(64, 1.1)]
        # the spec of these searches names no family knob: the sizing
        # policy drops the family quota as well (see
        # ``test_budget_counts_the_family_quota_only_with_family_keys``)
        policy = FinalSelectionConfig(family_finalists=0)
        one_column = dataclasses.replace(policy, tiebreak_rounds=0)
        self.assertGreater(policy.estimated_seconds(4), one_column.estimated_seconds(4))
        search = _make_search(
            members, policy=policy, pinned=members[:1], budget_seconds=1000
        )
        with patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2"}):
            _clear_regime_envs()
            self.assertEqual(search._final_selection_sizing_policy(), one_column)
            self.assertAlmostEqual(
                search._budget_reserve_seconds(), one_column.estimated_seconds(4)
            )
            # the smallest plan (4 finalists x 2 rounds) has no column in
            # either regime
            self.assertEqual(search._minimum_final_selection_seconds(), 17.0)
            default_key = search._final_rebenchmark_cache_policy()
            for env in (
                {"HELION_AUTOTUNE_L2_FLUSH": "replay"},
                {"HELION_AUTOTUNE_L2_FLUSH": "0"},
                {"HELION_AUTOTUNE_FINAL_L2_FLUSH": "replay"},
                {"HELION_AUTOTUNE_TARGET_REGIME": "replay"},
            ):
                with patch.dict(os.environ, env):
                    self.assertEqual(search._final_selection_sizing_policy(), policy)
                    self.assertAlmostEqual(
                        search._budget_reserve_seconds(), policy.estimated_seconds(4)
                    )
                    self.assertEqual(search._minimum_final_selection_seconds(), 17.0)
                    self.assertEqual(
                        search._final_rebenchmark_cache_policy(), default_key
                    )
            with patch.dict(
                os.environ,
                {
                    "HELION_AUTOTUNE_L2_FLUSH": "replay",
                    "HELION_AUTOTUNE_TARGET_REGIME": "replay",
                },
            ):
                # the target is the ranking regime already: one column
                self.assertEqual(search._final_selection_sizing_policy(), one_column)
            # a ``kernel`` target reserves its column without asking whether
            # the worker traces (an upper bound); where it cannot, the
            # selection times it as ``call``, the ranking regime again, and
            # takes one column
            with (
                patch.dict(os.environ, {"HELION_AUTOTUNE_TARGET_REGIME": "kernel"}),
                patch.object(
                    search, "_kernel_timer_usable", return_value=False
                ) as usable,
            ):
                self.assertEqual(search._final_selection_sizing_policy(), policy)
                usable.assert_not_called()
                self.assertIsNone(search._final_selection_second_regime("call"))

        # The phase is sized to the time left by the same policy: with room
        # for the rounds but not the column, the default regime runs the
        # profile's policy as is (its column cannot run) where a replay
        # selection sheds the column.
        noisy = _member(32, 0.9)
        stable = _member(64, 1.0)
        readings = {id(noisy): 1.05, id(stable): 1.00}
        policy = FinalSelectionConfig(top_k=4, family_finalists=0)
        fits_one_column = dataclasses.replace(
            policy, screen_rep_ms=0, tiebreak_rounds=0
        )
        remaining = (
            fits_one_column.estimated_seconds(2) + policy.estimated_seconds(2)
        ) / 2
        for regime, expected, sized in (
            ("call", policy, False),
            ("replay", fits_one_column, True),
        ):
            search = _make_search(
                [noisy, stable],
                policy=policy,
                budget_seconds=1000,
                budget_elapsed=1000.0 - remaining,
            )
            measurer = _FakeMeasurer(
                lambda member, _n: readings[id(member)],
                lambda member, _n: readings[id(member)],
                regime_label=regime,
            )
            with (
                patch.dict(
                    os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": regime}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
                self.assertLogs(search.log._logger, level=logging.INFO) as logs,
            ):
                os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
                os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
                search.log.level = logging.INFO
                self.assertIs(search.final_rebenchmark_best(noisy), stable, regime)
            self.assertEqual(measurer.policies, [expected], regime)
            sizing_lines = [
                line for line in logs.output if "Final selection sized to" in line
            ]
            self.assertEqual(len(sizing_lines), 1 if sized else 0, regime)
            if sized:
                self.assertIn("one regime", sizing_lines[0])
            self.assertEqual(measurer.second_windows, [], regime)

    def test_fit_to_seconds_sheds_cost_in_order(self) -> None:
        policy = FinalSelectionConfig()
        ladder = policy.budget_ladder()
        self.assertEqual(ladder[0], policy)
        self.assertEqual(ladder[1], dataclasses.replace(policy, screen_rep_ms=0))
        self.assertEqual(
            ladder[2],
            dataclasses.replace(policy, screen_rep_ms=0, tiebreak_rounds=0),
        )
        self.assertEqual(
            ladder[3],
            dataclasses.replace(
                policy, screen_rep_ms=0, tiebreak_rounds=0, family_finalists=0
            ),
        )
        self.assertEqual(
            ladder[4],
            dataclasses.replace(
                policy,
                screen_rep_ms=0,
                tiebreak_rounds=0,
                family_finalists=0,
                rounds=2,
            ),
        )
        self.assertEqual(
            ladder[-1],
            dataclasses.replace(
                policy,
                screen_rep_ms=0,
                tiebreak_rounds=0,
                family_finalists=0,
                rounds=2,
                top_k=2,
                thermal_warmup_ms=0,
            ),
        )
        estimates = [plan.estimated_seconds(33) for plan in ladder]
        self.assertEqual(estimates, sorted(estimates, reverse=True))
        self.assertTrue(all(plan.rounds % 2 == 0 for plan in ladder))
        self.assertIs(policy.fit_to_seconds(1e9, 33), policy)
        self.assertEqual(policy.fit_to_seconds(estimates[1], 33), ladder[1])
        self.assertEqual(policy.fit_to_seconds(estimates[-1], 33), ladder[-1])
        self.assertIsNone(policy.fit_to_seconds(estimates[-1] - 0.01, 33))
        # an odd override keeps its round count rather than dropping to one
        odd = FinalSelectionConfig(rounds=3)
        self.assertEqual({plan.rounds for plan in odd.budget_ladder()}, {3})

    def test_search_phase_reserves_budget_for_the_final_selection(self) -> None:
        members = [_member(32, 1.0), _member(64, 1.1)]
        policy = FinalSelectionConfig()
        search = _make_search(
            members, policy=policy, pinned=members[:1], budget_seconds=100
        )
        # test/conftest.py shrinks the retained shortlist to 2; the default
        # shortlist of 8 + 1 pinned seed + the incumbent (10 finalists x 4
        # rounds) estimates ~86 s with the screen (71 s without) in the
        # default per-call flushed regime, capped at a quarter of the budget.
        one_column = dataclasses.replace(policy, tiebreak_rounds=0)
        with patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "8"}):
            _clear_regime_envs()
            self.assertEqual(search._final_selection_shortlist_estimate(), 10)
            self.assertEqual(search._budget_reserve_seconds(), 25.0)
            self.assertGreater(one_column.estimated_seconds(10), 25.0)
            # A quarter of 60 s is less than the smallest plan takes: no
            # selection would run in it.
            short = _make_search(
                members, policy=policy, pinned=members[:1], budget_seconds=60
            )
            self.assertGreater(short._minimum_final_selection_seconds(), 15.0)
            for pool, kept in ((False, 0.0), (True, 15.0)):
                short.benchmark_provider = Mock(
                    spec=LocalBenchmarkProvider, compiles_ahead=pool
                )
                self.assertEqual(short._budget_reserve_seconds(), kept)
        with patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2"}):
            _clear_regime_envs()
            # 2 + 1 pinned + the incumbent shortlisted: the estimate (~35 s)
            # is below the cap of a 200 s budget
            self.assertEqual(search._final_selection_shortlist_estimate(), 4)
            roomy = _make_search(
                members, policy=policy, pinned=members[:1], budget_seconds=200
            )
            self.assertAlmostEqual(
                roomy._budget_reserve_seconds(), one_column.estimated_seconds(4)
            )
            self.assertLess(roomy._budget_reserve_seconds(), 50.0)
        search._budget_reserve_seconds = lambda: 25.0  # type: ignore[method-assign]

        search._autotune_budget_start = time.perf_counter() - 70.0
        self.assertFalse(search._autotune_budget_exceeded())
        search._autotune_budget_start = time.perf_counter() - 80.0
        self.assertTrue(search._autotune_budget_exceeded())
        # Once the search hands over, the final selection may use the reserve.
        search._budget_reserve_released = True
        self.assertFalse(search._autotune_budget_exceeded())
        search._autotune_budget_start = time.perf_counter() - 101.0
        self.assertTrue(search._autotune_budget_exceeded())

        legacy = _make_search(members, policy=None, budget_seconds=100)
        self.assertEqual(legacy._budget_reserve_seconds(), 0.0)
        legacy._autotune_budget_start = time.perf_counter() - 80.0
        self.assertFalse(legacy._autotune_budget_exceeded())

    def test_search_phase_also_reserves_the_generation_in_flight(self) -> None:
        # A budget check only stops new compiles; the generation in flight
        # finishes its benchmark pass. The search phase therefore stops one
        # generation's wall time (the longest seen between two of its
        # generation-boundary checks) before the final selection's reserve.
        members = [_member(32, 1.0), _member(64, 1.1)]
        search = _make_search(
            members, policy=FinalSelectionConfig(), budget_seconds=200
        )
        search.log = Mock()
        search._budget_reserve_seconds = lambda: 25.0  # type: ignore[method-assign]
        search.config_spec = SimpleNamespace(
            cute_flash_search_enabled=False,
            final_selection_family_keys=(),
            backend=_BACKEND_WITHOUT_REGIME,
        )
        self.assertEqual(search._longest_generation_seconds, 0.0)

        generations: list[int] = []
        for generation in search._budgeted_range(3):
            generations.append(generation)
            time.sleep(0.02)
        self.assertEqual(generations, [0, 1, 2])
        self.assertGreaterEqual(search._longest_generation_seconds, 0.02)
        # a shorter generation does not shrink the allowance
        search._longest_generation_seconds = 1.0
        self.assertFalse(search._autotune_budget_exceeded_across_ranks())
        self.assertEqual(search._longest_generation_seconds, 1.0)

        search._longest_generation_seconds = 20.0
        search._autotune_budget_start = time.perf_counter() - 150.0
        self.assertFalse(search._autotune_budget_exceeded())
        search._autotune_budget_start = time.perf_counter() - 156.0
        self.assertTrue(search._autotune_budget_exceeded())
        message = str(search.log.call_args_list[-1].args[0])
        self.assertIn("25s reserved for the final selection", message)
        self.assertIn("20s for the generation in flight", message)
        # the final selection itself is not held back by it, and its checks
        # are not generations
        search._budget_reserve_released = True
        search._autotune_budget_start = time.perf_counter() - 199.0
        self.assertFalse(search._autotune_budget_exceeded_across_ranks())
        self.assertEqual(search._longest_generation_seconds, 20.0)
        # nor is a search without a final selection
        legacy = _make_search(members, policy=None, budget_seconds=100)
        legacy._longest_generation_seconds = 30.0
        legacy._autotune_budget_start = time.perf_counter() - 80.0
        self.assertFalse(legacy._autotune_budget_exceeded())

    def test_in_flight_hold_back_shares_the_reserve_cap(self) -> None:
        # The reserve and the hold-back for the generation in flight together
        # take at most the reserve's quarter of the budget: an 1800 s budget
        # with 400 s generations and a 52 s reserve stops the search at
        # 1800 - 52 - 398 = 1350 s rather than 1348 s, and the selection sizes
        # itself to what is left (a 400 s generation leaves it 52 s at the
        # least, well above its 14 s smallest plan, so the cap binds).
        members = [_member(32, 1.0), _member(64, 1.1)]
        with patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2"}):
            search = _make_search(
                members, policy=FinalSelectionConfig(), budget_seconds=1800
            )
            search.log = Mock()
            self.assertEqual(search._minimum_final_selection_seconds(), 14.0)
            search._budget_reserve_seconds = lambda: 52.0  # type: ignore[method-assign]
            search._longest_generation_seconds = 400.0
            self.assertEqual(search._in_flight_hold_back_seconds(1800, 52.0), 398.0)
            search._autotune_budget_start = time.perf_counter() - 1349.0
            self.assertFalse(search._autotune_budget_exceeded())
            search._autotune_budget_start = time.perf_counter() - 1351.0
            self.assertTrue(search._autotune_budget_exceeded())
            message = str(search.log.call_args_list[-1].args[0])
            self.assertIn("52s reserved for the final selection", message)
            self.assertIn("398s for the generation in flight", message)
            # a reserve at the cap leaves the hold-back nothing when the
            # generation in flight cannot run the selection out of its
            # smallest plan
            search._budget_reserve_seconds = lambda: 450.0  # type: ignore[method-assign]
            search._longest_generation_seconds = 118.0
            self.assertEqual(search._in_flight_hold_back_seconds(1800, 450.0), 0.0)
            search._autotune_budget_start = time.perf_counter() - 1349.0
            self.assertFalse(search._autotune_budget_exceeded())
            search._autotune_budget_start = time.perf_counter() - 1351.0
            # The cutoff line is logged once per phase; a new scenario here
            # stands for a new search.
            search._budget_exceeded_logged = ()
            self.assertTrue(search._autotune_budget_exceeded())
            self.assertIn(
                "0s for the generation in flight",
                str(search.log.call_args_list[-1].args[0]),
            )
            # a generation that fits under the cap is held back in full
            search._budget_reserve_seconds = lambda: 52.0  # type: ignore[method-assign]
            self.assertEqual(search._in_flight_hold_back_seconds(1800, 52.0), 118.0)
            search._autotune_budget_start = time.perf_counter() - 1629.0
            self.assertFalse(search._autotune_budget_exceeded())
            search._autotune_budget_start = time.perf_counter() - 1631.0
            self.assertTrue(search._autotune_budget_exceeded())

    def test_hold_back_keeps_the_smallest_plan_on_a_short_budget(self) -> None:
        # A 300 s budget with 118 s generations: the cap leaves the hold-back
        # 9 s next to a 66 s reserve and nothing next to a 75 s reserve at
        # the cap, so the generation in flight would run the selection out
        # of time (or the run past the budget). The hold-back then grows so
        # the generation ends with the selection's smallest plan (14 s here)
        # still reserved: the search stops at 300 - 118 - 14 = 168 s with
        # either reserve.
        members = [_member(32, 1.0), _member(64, 1.1)]
        with patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2"}):
            search = _make_search(
                members, policy=FinalSelectionConfig(), budget_seconds=300
            )
            search.log = Mock()
            self.assertEqual(search._minimum_final_selection_seconds(), 14.0)
            search._longest_generation_seconds = 118.0
            for reserve, hold_back in ((66.0, 66.0), (75.0, 57.0)):
                search._budget_reserve_seconds = (  # type: ignore[method-assign]
                    lambda reserve=reserve: reserve
                )
                self.assertEqual(
                    search._in_flight_hold_back_seconds(300, reserve), hold_back
                )
                search._autotune_budget_start = time.perf_counter() - 167.0
                self.assertFalse(search._autotune_budget_exceeded())
                search._autotune_budget_start = time.perf_counter() - 169.0
                # The cutoff line is logged once per phase; each scenario
                # stands for a new search.
                search._budget_exceeded_logged = ()
                self.assertTrue(search._autotune_budget_exceeded())
                message = str(search.log.call_args_list[-1].args[0])
                self.assertIn(
                    f"{reserve:.0f}s reserved for the final selection", message
                )
                self.assertIn(f"{hold_back:.0f}s for the generation in flight", message)
            # a generation the reserve absorbs with the smallest plan to spare
            # is held back only within the cap: 60 s generations next to the
            # 66 s reserve stop the search at 300 - 66 - 9 = 225 s
            search._budget_reserve_seconds = lambda: 66.0  # type: ignore[method-assign]
            search._longest_generation_seconds = 60.0
            self.assertEqual(search._in_flight_hold_back_seconds(300, 66.0), 9.0)
            search._autotune_budget_start = time.perf_counter() - 224.0
            self.assertFalse(search._autotune_budget_exceeded())
            search._autotune_budget_start = time.perf_counter() - 226.0
            self.assertTrue(search._autotune_budget_exceeded())
            # without a final selection nothing is held back
            legacy = _make_search(members, policy=None, budget_seconds=300)
            self.assertEqual(legacy._minimum_final_selection_seconds(), 0.0)
            legacy._longest_generation_seconds = 118.0
            legacy._autotune_budget_start = time.perf_counter() - 299.0
            self.assertFalse(legacy._autotune_budget_exceeded())

    def test_reserve_is_zero_without_a_budget_or_with_a_custom_timer(self) -> None:
        members = [_member(32, 1.0), _member(64, 1.1)]
        search = _make_search(members, policy=FinalSelectionConfig())
        self.assertEqual(search._budget_reserve_seconds(), 0.0)
        search = _make_search(
            members, policy=FinalSelectionConfig(), budget_seconds=100
        )
        search.settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_budget_seconds=100,
            autotune_benchmark_fn=lambda fns, repeat: [1.0] * len(fns),
        )
        self.assertFalse(search._final_selection_enabled())
        self.assertEqual(search._budget_reserve_seconds(), 0.0)

    def test_effort_profiles_enable_the_selection_for_full_only(self) -> None:
        self.assertIsNotNone(get_effort_profile("full").final_selection)
        self.assertIsNone(get_effort_profile("quick").final_selection)
        self.assertIsNone(get_effort_profile("none").final_selection)
        full = get_effort_profile("full")
        rounds_env = "HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS"
        with patch.dict(os.environ, {rounds_env: ""}):
            os.environ.pop(rounds_env)
            policy = PopulationBasedSearch._final_selection_from_profile(full)
            self.assertEqual(policy, FinalSelectionConfig())
            for effort, expected in (
                ("full", FinalSelectionConfig()),
                ("quick", None),
                ("none", None),
            ):
                settings = Settings(
                    autotune_log_level=logging.CRITICAL, autotune_effort=effort
                )
                self.assertEqual(
                    PopulationBasedSearch._final_selection_from_settings(settings),
                    expected,
                    effort,
                )
            os.environ[rounds_env] = "6"
            policy = PopulationBasedSearch._final_selection_from_profile(full)
            self.assertEqual(policy, FinalSelectionConfig(rounds=6))
            os.environ[rounds_env] = "0"
            self.assertIsNone(PopulationBasedSearch._final_selection_from_profile(full))
        # the policy is not a constructor kwarg the profile has to forward
        kwargs = PopulationBasedSearch.get_kwargs_from_profile(
            full, Settings(autotune_log_level=logging.CRITICAL)
        )
        self.assertNotIn("final_selection", kwargs)

    def test_policy_is_resolved_from_settings_not_the_constructor(self) -> None:
        # A benchmarking policy, not a search-algorithm knob: no registered
        # search names it in its signature (so ``_algorithm_cache_policy`` does
        # not classify it; ``_final_rebenchmark_cache_policy`` carries it) and
        # every population search resolves it from ``autotune_effort``.
        for cls in search_algorithms.values():
            self.assertNotIn(
                "final_selection",
                inspect.signature(cls.__init__).parameters,
                cls.__name__,
            )
        for effort, expected in (("full", FinalSelectionConfig()), ("quick", None)):
            settings = Settings(
                autotune_log_level=logging.CRITICAL, autotune_effort=effort
            )
            with patch.dict(os.environ):
                # test/conftest.py keeps the suite on the single-pass path
                os.environ.pop("HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS", None)
                search = DifferentialEvolutionSearch(mock_kernel(settings), ())
            self.assertEqual(search.final_selection, expected, effort)
            self.assertEqual(
                search._final_rebenchmark_cache_policy()["final_selection"],
                None if expected is None else dataclasses.asdict(expected),
            )
            self.assertNotIn("final_selection", search._algorithm_cache_policy())

    def test_single_pass_knobs_warn_once_when_the_selection_runs(self) -> None:
        members = [_member(32, 1.0), _member(64, 1.1)]
        policy = FinalSelectionConfig(top_k=4, rounds=1, screen_rep_ms=0)
        env = {
            "HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS": "5000",
            "HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED": "1",
        }

        def run_once() -> list[str]:
            search = _make_search(members, policy=policy)
            search.log = Mock()
            with (
                patch.dict(os.environ, env),
                patch.object(
                    search,
                    "_final_selection_measurer",
                    new=_FakeMeasurer(lambda member, _n: member.perf),
                ),
            ):
                search.final_rebenchmark_best(members[0])
            return [str(call.args[0]) for call in search.log.warning.call_args_list]

        base_search_module._final_selection_ignored_envs_warned = False
        try:
            first = run_once()
            self.assertEqual(len(first), 1)
            self.assertIn("HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS", first[0])
            self.assertIn("HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED", first[0])
            self.assertIn("HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0", first[0])
            # said once per process
            self.assertEqual(run_once(), [])
        finally:
            base_search_module._final_selection_ignored_envs_warned = False

    def test_final_selection_runs_after_the_finishing_and_terminal_phases(
        self,
    ) -> None:
        # The later phases compare with the search's short windows; their picks
        # join the shootout instead of replacing its winner, and they spend
        # the search phase's budget share: the reserve opens for the
        # selection only.
        members = [_member(32, 1.0), _member(64, 1.1)]
        refined = _member(96, 0.95)
        verified = _member(128, 0.9)
        order: list[str] = []
        released: list[bool] = []

        def finishing(best: PopulationMember, rounds: int) -> PopulationMember:
            order.append("finishing")
            released.append(search._budget_reserve_released)
            return best

        def terminal(best: PopulationMember) -> PopulationMember:
            order.append("terminal")
            released.append(search._budget_reserve_released)
            return refined

        def compiler(best: PopulationMember) -> PopulationMember:
            order.append("compiler")
            released.append(search._budget_reserve_released)
            return best

        def final(best: PopulationMember) -> PopulationMember:
            order.append("final")
            released.append(search._budget_reserve_released)
            return verified

        for policy, expected_order, expected, expected_released in (
            (
                FinalSelectionConfig(),
                ["finishing", "terminal", "compiler", "final"],
                verified,
                [False, False, False, True],
            ),
            (None, ["final", "finishing", "terminal"], refined, [True, True, True]),
        ):
            search = _make_search(members, policy=policy)
            search.finishing_rounds = 0
            order.clear()
            released.clear()
            with (
                patch.object(search, "run_finishing_phase", side_effect=finishing),
                patch.object(search, "run_terminal_refinement", side_effect=terminal),
                patch.object(search, "run_compiler_refinement", side_effect=compiler),
                patch.object(search, "final_rebenchmark_best", side_effect=final),
                patch.object(search, "_final_pick_supported", return_value=False),
            ):
                config = search._finalize()
            self.assertEqual(order, expected_order)
            self.assertEqual(released, expected_released)
            self.assertEqual(config, expected.config)
            self.assertIs(search.best, expected)
            if policy is not None:
                self.assertIs(search._selected_member, verified)

    def test_every_search_ends_in_the_shared_tail(self) -> None:
        # Differential evolution, its surrogate hybrid and the LLM-guided
        # search ran the finishing phase after the selection; every search
        # now ends in ``_finalize``, so the selection is last and the
        # reserve opens for it alone.
        members = [_member(32, 1.0), _member(64, 1.1)]
        verified = _member(128, 0.9)

        def run(search: PopulationBasedSearch) -> helion.Config:
            if isinstance(search, LLMGuidedSearch):
                search.max_rounds = 1
                with (
                    patch.object(search, "_initialize_prompt_state"),
                    patch.object(search, "_run_initial_round"),
                ):
                    return search._autotune_inner()
            search.min_improvement_delta = None
            search.patience = None
            search.initial_population_strategy = SimpleNamespace(name="random")
            search.population_size = 2
            search.max_generations = 2
            search.crossover_rate = 0.8
            search.compile_timeout_lower_bound = 0.0
            search.compile_timeout_quantile = 0.0
            if isinstance(search, DESurrogateHybrid):
                search.surrogate_threshold = 10
                search.candidate_ratio = 2
                search.all_observations = []
            with (
                patch.object(search, "initial_two_generations"),
                patch.object(search, "set_adaptive_compile_timeout"),
                patch.object(search, "rebenchmark_population"),
            ):
                return search._autotune()

        def phases(
            search: PopulationBasedSearch, order: list[tuple[str, bool]]
        ) -> tuple[Callable[..., PopulationMember], ...]:
            def finishing(best: PopulationMember, rounds: int) -> PopulationMember:
                order.append(("finishing", search._budget_reserve_released))
                return best

            def terminal(best: PopulationMember) -> PopulationMember:
                order.append(("terminal", search._budget_reserve_released))
                return best

            def final(best: PopulationMember) -> PopulationMember:
                order.append(("final", search._budget_reserve_released))
                return verified

            return finishing, terminal, final

        for cls in (DifferentialEvolutionSearch, DESurrogateHybrid, LLMGuidedSearch):
            search = _make_search(members, policy=FinalSelectionConfig(), cls=cls)
            search.finishing_rounds = 1
            order: list[tuple[str, bool]] = []
            finishing, terminal, final = phases(search, order)
            with (
                patch.object(search, "_budgeted_range", return_value=iter(())),
                patch.object(search, "run_finishing_phase", side_effect=finishing),
                patch.object(search, "run_terminal_refinement", side_effect=terminal),
                patch.object(search, "final_rebenchmark_best", side_effect=final),
                patch.object(search, "_final_pick_supported", return_value=False),
            ):
                config = run(search)
            self.assertEqual(
                order,
                [("finishing", False), ("terminal", False), ("final", True)],
                cls.__name__,
            )
            self.assertEqual(config, verified.config, cls.__name__)
            self.assertIs(search.best, verified, cls.__name__)
            self.assertIs(search._selected_member, verified, cls.__name__)

    def test_estimated_seconds_scales_with_windows(self) -> None:
        policy = FinalSelectionConfig(
            top_k=8,
            rounds=4,
            warmup_ms=100,
            rep_ms=500,
            thermal_warmup_ms=5000,
            screen_warmup_ms=50,
            screen_rep_ms=200,
            tiebreak_rounds=0,
            family_finalists=0,
        )
        # 0.2 s of worker/loader overhead per window; up to ten finalists
        # (top_k, the best pinned seed and the incumbent)
        expected = 1.25 * (5.0 + 40 * 0.45 + 10 * 4 * 0.8) + 5.0
        self.assertAlmostEqual(policy.estimated_seconds(40), expected)
        # the family quota's representatives are counted too (its upper
        # bound: every one of them admitted)
        self.assertAlmostEqual(
            dataclasses.replace(policy, family_finalists=2).estimated_seconds(40),
            1.25 * (5.0 + 40 * 0.45 + 12 * 4 * 0.8) + 5.0,
        )
        # no screen when the shortlist is the finalists already
        self.assertAlmostEqual(
            policy.estimated_seconds(9), 1.25 * (5.0 + 9 * 4 * 0.8) + 5.0
        )
        self.assertAlmostEqual(
            policy.estimated_seconds(10),
            1.25 * (5.0 + 10 * 0.45 + 10 * 4 * 0.8) + 5.0,
        )
        self.assertAlmostEqual(
            policy.estimated_seconds(11),
            1.25 * (5.0 + 11 * 0.45 + 10 * 4 * 0.8) + 5.0,
        )
        # the second regime's column is counted for every finalist (its
        # upper bound: all of them tied, or an explicit target regime)
        self.assertAlmostEqual(
            dataclasses.replace(policy, tiebreak_rounds=2).estimated_seconds(9),
            1.25 * (5.0 + 9 * 4 * 0.8 + 9 * 2 * 0.8) + 5.0,
        )

    def test_metrics_report_the_phase(self) -> None:
        metrics = AutotuneMetrics()
        self.assertNotIn("final_selection", metrics.to_dict())
        metrics.final_selection = {"finalists": 2}
        self.assertEqual(metrics.to_dict()["final_selection"], {"finalists": 2})

    def test_finalists_are_timed_in_the_final_selection_regime(self) -> None:
        """A resident search (HELION_AUTOTUNE_L2_FLUSH=0) ranks its finalists
        in the replay regime, where configs that tie L2-resident separate;
        the default per-call flush search keeps its regime. Both measurers
        carry the regime to their timer; a backend's own steady bench does
        not know the regimes and is called as before."""
        member = _member(32, 1.0)
        policy = FinalSelectionConfig(top_k=2, rounds=2, screen_rep_ms=0)
        search = _make_search([member], policy=policy)
        provider = Mock(spec=LocalBenchmarkProvider)
        provider.mutated_arg_indices = []
        provider._caller_snapshot = None
        provider.private_argument_copies_affordable.return_value = False
        provider.steady_window_benchmark_available.return_value = True
        provider._subprocess_benchmark_uses_wall_clock.return_value = False
        provider.benchmark_isolated.return_value = [1.0]
        search.benchmark_provider = provider
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                get_do_bench=lambda: None, default_final_selection_regime=lambda: None
            )
        )
        for env, regime in [
            ({"HELION_AUTOTUNE_L2_FLUSH": "0"}, "replay"),
            ({}, "call"),
            (
                {
                    "HELION_AUTOTUNE_L2_FLUSH": "0",
                    "HELION_AUTOTUNE_FINAL_L2_FLUSH": "0",
                },
                "off",
            ),
        ]:
            with patch.dict(os.environ, env, clear=False):
                for name in (
                    "HELION_AUTOTUNE_L2_FLUSH",
                    "HELION_AUTOTUNE_FINAL_L2_FLUSH",
                ):
                    if name not in env:
                        os.environ.pop(name, None)
                provider.benchmark_isolated.reset_mock()
                with search._final_selection_measurer([member], policy) as measurer:
                    self.assertIsInstance(measurer, _WorkerFinalSelectionMeasurer)
                    self.assertEqual(measurer.regime_label, regime)
                    self.assertEqual(measurer.measure(0, 3, 4), 1.0)
                kwargs = provider.benchmark_isolated.call_args.kwargs
                self.assertEqual(kwargs["l2_flush_mode"], regime)
                self.assertEqual((kwargs["warmup"], kwargs["rep"]), (3, 4))
        # a backend's regime (CuTe: the trace kernel timer) replaces the
        # default per-call flush, not an explicit one
        search.config_spec.backend.default_final_selection_regime = lambda: "kernel"
        for env, available, regime in [
            ({}, True, "kernel"),
            ({"HELION_AUTOTUNE_L2_FLUSH": "1"}, True, "call"),
            # a worker that cannot trace times with CUDA events, labelled so
            ({}, False, "call"),
        ]:
            provider.worker_kernel_timer_available.return_value = available
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(
                    base_search_module, "kernel_timer_available", return_value=True
                ),
            ):
                for name in (
                    "HELION_AUTOTUNE_L2_FLUSH",
                    "HELION_AUTOTUNE_FINAL_L2_FLUSH",
                ):
                    if name not in env:
                        os.environ.pop(name, None)
                provider.benchmark_isolated.reset_mock()
                with search._final_selection_measurer([member], policy) as measurer:
                    self.assertEqual(measurer.regime_label, regime)
                    self.assertEqual(measurer.measure(0, 3, 4), 1.0)
                kwargs = provider.benchmark_isolated.call_args.kwargs
                self.assertEqual(kwargs["l2_flush_mode"], regime)
        search.config_spec.backend.default_final_selection_regime = lambda: None
        # a wall-clock worker always flushes, whatever the regime says
        provider._subprocess_benchmark_uses_wall_clock.return_value = True
        with patch.dict(os.environ, {"HELION_AUTOTUNE_L2_FLUSH": "0"}):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            with search._final_selection_measurer([member], policy) as measurer:
                self.assertEqual(
                    measurer.regime_label, "call (wall clock, always flushed)"
                )
        provider._subprocess_benchmark_uses_wall_clock.return_value = False

        provider.steady_window_benchmark_available.return_value = False
        seen: list[dict[str, object]] = []

        def fake_do_bench(fn: Callable[[], object], **kwargs: object) -> float:
            seen.append(kwargs)
            return 2.0

        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_L2_FLUSH": "0"}),
            patch.object(base_search_module, "do_bench", new=fake_do_bench),
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            with search._final_selection_measurer([member], policy) as measurer:
                self.assertIsInstance(measurer, _InProcessFinalSelectionMeasurer)
                self.assertEqual(measurer.regime_label, "replay")
                self.assertEqual(measurer.measure(0, 3, 4), 2.0)
            self.assertEqual(seen[-1]["l2_flush_mode"], "replay")
            self.assertEqual((seen[-1]["warmup"], seen[-1]["rep"]), (3, 4))
            # a backend's own steady bench is called without the regime and
            # the selection says so
            search.config_spec.backend.get_do_bench = lambda: fake_do_bench
            with (
                patch.object(base_search_module, "do_bench", new=lambda: None),
                search._final_selection_measurer([member], policy) as measurer,
            ):
                self.assertEqual(measurer.regime_label, "backend bench")
                self.assertEqual(measurer.measure(0, 3, 4), 2.0)
            self.assertNotIn("l2_flush_mode", seen[-1])
            # the wall-clock bench takes the regime but always flushes
            with (
                patch.object(base_search_module, "do_bench", new=lambda: None),
                patch.object(base_search_module, "do_bench_generic", new=fake_do_bench),
                search._final_selection_measurer([member], policy) as measurer,
            ):
                self.assertEqual(
                    measurer.regime_label, "call (wall clock, always flushed)"
                )
                self.assertEqual(measurer.measure(0, 3, 4), 2.0)
            self.assertEqual(seen[-1]["l2_flush_mode"], "replay")

    def test_per_call_flushed_finalists_share_one_argument_set(self) -> None:
        """A selection that flushes L2 before every timed call times its
        finalists on the arguments they share, and every window first
        displaces the lines earlier ones pinned: a private copy per
        finalist would rank finalists by where their copies sit. A warm
        regime, in the ranking column or the second one, a wall-clock
        worker, a backend's own steady bench and a ROCm build's device keep
        the copies; a device that is no CUDA device (XPU) has no copies to
        keep and shares its arguments without the release, as it did."""
        members = [_member(32, 1.0), _member(64, 2.0)]
        policy = FinalSelectionConfig(top_k=2, rounds=2, screen_rep_ms=0)
        search = _make_search(members, policy=policy)
        provider = Mock(spec=LocalBenchmarkProvider)
        provider.mutated_arg_indices = []
        provider._caller_snapshot = None
        provider.private_argument_copies_affordable.return_value = True
        provider.steady_window_benchmark_available.return_value = True
        provider._subprocess_benchmark_uses_wall_clock.return_value = False
        provider.worker_kernel_timer_available.return_value = True
        provider.benchmark_isolated.return_value = [1.0]
        search.benchmark_provider = provider
        backend = SimpleNamespace(
            get_do_bench=lambda: None, default_final_selection_regime=lambda: None
        )
        search.config_spec = SimpleNamespace(backend=backend)

        # (an NVIDIA build wherever the test runs; the ROCm case names its own)
        nvidia = {"hip": None}

        def window(env: dict[str, str], selected: FinalSelectionConfig = policy):
            """The keywords of finalist 1's window under ``env``."""
            with (
                patch.dict(os.environ, env),
                patch.object(
                    base_search_module, "kernel_timer_available", return_value=True
                ),
                patch.object(torch.version, "hip", nvidia["hip"], create=True),
            ):
                _clear_regime_envs()
                os.environ.update(env)
                provider.benchmark_isolated.reset_mock()
                provider.private_argument_copies_affordable.reset_mock()
                provider.release_private_argument_copies.reset_mock()
                with search._final_selection_measurer(members, selected) as measurer:
                    self.assertIsInstance(measurer, _WorkerFinalSelectionMeasurer)
                    self.assertEqual(measurer.measure(1, 3, 4), 1.0)
                return provider.benchmark_isolated.call_args.kwargs

        def shared(kwargs: dict[str, object]) -> bool:
            if kwargs["args_slots"] == [None]:
                self.assertIs(kwargs["release_l2_pins"], True)
                # (the copies are not even sized)
                provider.private_argument_copies_affordable.assert_not_called()
                provider.release_private_argument_copies.assert_not_called()
                return True
            self.assertEqual(kwargs["args_slots"], [1])
            self.assertNotIn("release_l2_pins", kwargs)
            return False

        resident = {"HELION_AUTOTUNE_L2_FLUSH": "0"}
        self.assertTrue(shared(window({})))
        self.assertTrue(shared(window({"HELION_AUTOTUNE_L2_FLUSH": "1"})))
        backend.default_final_selection_regime = lambda: "kernel"
        self.assertTrue(shared(window({})))
        # a worker that cannot trace times the backend's column per call
        provider.worker_kernel_timer_available.return_value = False
        self.assertEqual(window({})["l2_flush_mode"], "call")
        self.assertTrue(shared(window({})))
        provider.worker_kernel_timer_available.return_value = True
        # a warm ranking regime: a rival's lines would be hits
        self.assertFalse(shared(window(resident)))
        self.assertFalse(
            shared(window({**resident, "HELION_AUTOTUNE_FINAL_L2_FLUSH": "0"}))
        )
        # ... with or without its per-call flushed second column
        self.assertFalse(
            shared(window(resident, dataclasses.replace(policy, tiebreak_rounds=0)))
        )
        # a warm second column under a per-call flushed ranking, which a
        # selection without that column does not time
        target = {"HELION_AUTOTUNE_TARGET_REGIME": "replay"}
        self.assertFalse(shared(window(target)))
        self.assertTrue(
            shared(window(target, dataclasses.replace(policy, tiebreak_rounds=0)))
        )
        self.assertTrue(shared(window({"HELION_AUTOTUNE_TARGET_REGIME": "call"})))
        backend.default_final_selection_regime = lambda: None
        # the wall-clock timer does not know the pins
        provider._subprocess_benchmark_uses_wall_clock.return_value = True
        self.assertFalse(shared(window({})))
        provider._subprocess_benchmark_uses_wall_clock.return_value = False
        # the pins, and the measurement behind the rule, are an NVIDIA L2's
        nvidia["hip"] = "7.2"
        self.assertFalse(shared(window({})))
        nvidia["hip"] = None
        # a custom baseline left alone an argument that the kernel writes:
        # only what the baseline wrote is cloned and put back, so on shared
        # arguments a finalist would be timed on what its rivals left there
        provider._caller_snapshot = object()
        self.assertFalse(shared(window({})))
        provider._caller_snapshot = None
        # ... and a device that is no CUDA device was never given copies
        # (the provider refuses them for its tensors): its finalists share
        # their arguments as before, without the release
        cuda = search.kernel.env.device
        search.kernel.env.device = torch.device("xpu")
        provider.private_argument_copies_affordable.return_value = False
        self.assertEqual(window({})["args_slots"], [None])
        self.assertNotIn("release_l2_pins", window({}))
        provider.private_argument_copies_affordable.return_value = True
        search.kernel.env.device = cuda
        self.assertTrue(shared(window({})))
        # copies that do not fit were never the rule's to grant
        provider.private_argument_copies_affordable.return_value = False
        self.assertEqual(window(resident)["args_slots"], [None])
        self.assertNotIn("release_l2_pins", window(resident))
        provider.private_argument_copies_affordable.return_value = True

        # in this process: the event timer releases, a backend's bench cannot
        provider.steady_window_benchmark_available.return_value = False
        seen: list[dict[str, object]] = []

        def fake_do_bench(fn: Callable[[], object], **kwargs: object) -> float:
            seen.append(kwargs)
            return 2.0

        private = base_search_module._PrivateBenchmarkArgs(("spare",), [("a",), ("b",)])
        with (
            patch.dict(os.environ, {}),
            patch.object(base_search_module, "do_bench", new=fake_do_bench),
            patch.object(
                search, "_private_benchmark_args", return_value=private
            ) as copies,
            patch.object(torch.version, "hip", None, create=True),
        ):
            _clear_regime_envs()
            with search._final_selection_measurer(members, policy) as measurer:
                self.assertIsInstance(measurer, _InProcessFinalSelectionMeasurer)
                self.assertEqual(measurer.measure(1, 3, 4), 2.0)
                self.assertIs(measurer.args_by_fn[0], measurer.args_by_fn[1])
            copies.assert_not_called()
            self.assertIs(seen[-1]["release_l2_pins"], True)
            os.environ["HELION_AUTOTUNE_L2_FLUSH"] = "0"
            with search._final_selection_measurer(members, policy) as measurer:
                self.assertEqual(measurer.measure(1, 3, 4), 2.0)
                self.assertEqual(measurer.args_by_fn, [("a",), ("b",)])
            self.assertNotIn("release_l2_pins", seen[-1])
            _clear_regime_envs()
            backend.get_do_bench = lambda: fake_do_bench
            with (
                patch.object(base_search_module, "do_bench", new=lambda: None),
                search._final_selection_measurer(members, policy) as measurer,
            ):
                self.assertEqual(measurer.measure(1, 3, 4), 2.0)
                self.assertEqual(measurer.args_by_fn, [("a",), ("b",)])
            self.assertNotIn("release_l2_pins", seen[-1])

    def test_shared_in_process_finalists_start_each_window_on_the_callers_values(
        self,
    ) -> None:
        """In this process the finalists of a per-call flushed selection run
        on one clone of the arguments the kernel writes. Every window starts
        on the caller's values, copied into that clone: a finalist is not
        timed on what its rivals' windows left there, and the clone keeps
        its address. The copy goes through the clone's storage, so it also
        restores an argument that requires grad and one whose alias is an
        expanded view."""
        policy = FinalSelectionConfig(top_k=2, rounds=2, screen_rep_ms=0)

        def window_starts(
            written: torch.Tensor, read: torch.Tensor
        ) -> tuple[list[list[float]], Sequence[object]]:
            """What the first and second call of three windows found in the
            written argument, and the arguments the finalists shared."""
            starts: list[list[float]] = []

            def writes(out: torch.Tensor, x: torch.Tensor) -> None:
                starts.append(out.tolist())
                with torch.no_grad():
                    out.add_(x)

            members = [
                PopulationMember(
                    writes,
                    [perf],
                    (block,),
                    helion.Config(block_sizes=[block]),
                    status="ok",
                )
                for block, perf in ((32, 1.0), (64, 2.0))
            ]
            search = _make_search(members, policy=policy)
            search.args = (written, read)
            provider = Mock(spec=LocalBenchmarkProvider)
            provider.mutated_arg_indices = [0]
            provider._caller_snapshot = None
            provider.private_argument_copies_affordable.return_value = True
            provider.steady_window_benchmark_available.return_value = False
            provider._subprocess_benchmark_uses_wall_clock.return_value = False
            search.benchmark_provider = provider
            backend = SimpleNamespace(
                get_do_bench=lambda: None, default_final_selection_regime=lambda: None
            )
            search.config_spec = SimpleNamespace(backend=backend)

            def two_calls(fn: Callable[[], object], **kwargs: object) -> float:
                fn()
                fn()
                return 2.0

            with (
                patch.dict(os.environ, {}),
                patch.object(base_search_module, "do_bench", new=two_calls),
                patch.object(torch.version, "hip", None, create=True),
            ):
                _clear_regime_envs()
                with search._final_selection_measurer(members, policy) as measurer:
                    self.assertIsInstance(measurer, _InProcessFinalSelectionMeasurer)
                    shared = measurer.args_by_fn[0]
                    self.assertIs(measurer.args_by_fn[1], shared)
                    self.assertIsNot(shared[0], written)
                    address = shared[0].data_ptr()
                    for index in (0, 1, 0):
                        self.assertEqual(measurer.measure(index, 3, 4), 2.0)
                    self.assertEqual(shared[0].data_ptr(), address)
            provider.private_argument_copies_affordable.assert_not_called()
            return starts, shared

        def check(written: torch.Tensor, read: torch.Tensor) -> Sequence[object]:
            """Each window's first call reads the caller's values, its second
            what the first left."""
            first = written.detach().tolist()
            second = (written.detach() + read).tolist()
            starts, shared = window_starts(written, read)
            self.assertEqual(starts, [first, second] * 3)
            self.assertEqual(written.detach().tolist(), first)
            return shared

        read = torch.ones(4)
        self.assertIs(check(torch.arange(4.0), read)[1], read)
        # an argument that requires grad (a parameter a kernel updates)
        check(torch.nn.Parameter(torch.arange(4.0)), read)
        # a read-only alias of the written argument is cloned with it; as
        # an expanded view it overlaps itself, and no copy into it works
        base = torch.arange(5.0)
        shared = check(base[:4], base[4:].expand(4))
        self.assertEqual(base.tolist(), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(
            cast("torch.Tensor", shared[0]).untyped_storage()._cdata,
            cast("torch.Tensor", shared[1]).untyped_storage()._cdata,
        )
        # an argument PyTorch reads negated or conjugated: its storage holds
        # other bytes than its clone's, alone and beside an alias
        negated = torch._neg_view(torch.arange(1.0, 5.0))
        self.assertTrue(negated.is_neg())
        self.assertEqual(negated.tolist(), [-1.0, -2.0, -3.0, -4.0])
        check(negated, read)
        base = torch.arange(1.0, 6.0)
        check(torch._neg_view(base[:4]), base[4:].expand(4))
        conjugated = torch.complex(torch.zeros(4), torch.arange(1.0, 5.0)).conj()
        self.assertTrue(conjugated.is_conj())
        check(conjugated, torch.ones(4, dtype=torch.complex64))

    def test_shared_in_process_finalists_run_on_tensor_objects_of_their_window(
        self,
    ) -> None:
        """A finalist whose host code changes an argument's layout
        (``out.t_()``) leaves the next window the caller's: each window runs
        on tensor objects of its own on the shared clone's memory. A kernel
        that takes the caller's tensor objects alone keeps the private
        copies."""
        policy = FinalSelectionConfig(top_k=2, rounds=2, screen_rep_ms=0)
        written = torch.arange(4.0).reshape(2, 2)
        starts: list[list[list[float]]] = []

        def transposes(out: torch.Tensor) -> None:
            starts.append(out.tolist())
            out.t_()

        members = [
            PopulationMember(
                transposes,
                [perf],
                (block,),
                helion.Config(block_sizes=[block]),
                status="ok",
            )
            for block, perf in ((32, 1.0), (64, 2.0))
        ]
        search = _make_search(members, policy=policy)
        search.args = (written,)
        provider = Mock(spec=LocalBenchmarkProvider)
        provider.mutated_arg_indices = [0]
        provider._caller_snapshot = None
        provider.private_argument_copies_affordable.return_value = False
        provider.steady_window_benchmark_available.return_value = False
        provider._subprocess_benchmark_uses_wall_clock.return_value = False
        search.benchmark_provider = provider
        backend = SimpleNamespace(
            get_do_bench=lambda: None, default_final_selection_regime=lambda: None
        )
        search.config_spec = SimpleNamespace(backend=backend)

        def one_call(fn: Callable[[], object], **kwargs: object) -> float:
            fn()
            return 2.0

        with (
            patch.dict(os.environ, {}),
            patch.object(base_search_module, "do_bench", new=one_call),
            patch.object(torch.version, "hip", None, create=True),
        ):
            _clear_regime_envs()
            with search._final_selection_measurer(members, policy) as measurer:
                for index in (0, 1, 0):
                    self.assertEqual(measurer.measure(index, 3, 4), 2.0)
            self.assertEqual(starts, [written.tolist()] * 3)
            self.assertEqual(written.shape, (2, 2))
            provider.private_argument_copies_affordable.assert_not_called()
            search.kernel.takes_other_tensor_objects = False
            with search._final_selection_measurer(members, policy) as measurer:
                self.assertEqual(measurer.restored, [])
            provider.private_argument_copies_affordable.assert_called_once()

    def test_final_selection_logs_and_reports_its_regime(self) -> None:
        fast = _member(32, 1.00)
        slow = _member(64, 0.95)
        policy = FinalSelectionConfig(top_k=4, rounds=2, screen_rep_ms=0)
        search = _make_search([slow, fast], policy=policy)
        truth = {id(fast): 1.00, id(slow): 1.05}
        measurer = _FakeMeasurer(lambda member, window: truth[id(member)])
        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_L2_FLUSH": "0"}),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(slow), fast)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["l2_flush_mode"], "replay")
        self.assertTrue(any("(L2 replay)" in line for line in logs.output))
        # a measurer that times in another regime labels the phase itself
        search = _make_search([slow, fast], policy=policy)
        measurer = _FakeMeasurer(lambda member, window: truth[id(member)])
        measurer.regime_label = "backend bench"  # type: ignore[attr-defined]
        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_L2_FLUSH": "0"}),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(slow), fast)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["l2_flush_mode"], "backend bench")
        self.assertTrue(any("(L2 backend bench)" in line for line in logs.output))

    def _tied_warm_search(
        self,
        *,
        cold: dict[str, float],
        warm: dict[str, float] | None = None,
        tiebreak_rounds: int = 2,
    ) -> tuple[PopulationBasedSearch, _FakeMeasurer, dict[str, PopulationMember]]:
        """Three finalists: ``a`` and ``b`` tie in the warm (replay) regime
        at 3.055 ms, ``c`` trails by 10%; ``cold`` gives their per-call
        flushed readings by name."""
        members: dict[str, PopulationMember] = {
            name: _member(32 * (i + 1), 3.2) for i, name in enumerate("abc")
        }
        warm = warm or {"a": 3.055, "b": 3.0551, "c": 3.36}
        names = {id(member): name for name, member in members.items()}
        policy = FinalSelectionConfig(
            top_k=4, rounds=2, screen_rep_ms=0, tiebreak_rounds=tiebreak_rounds
        )
        search = _make_search(list(members.values()), policy=policy)
        measurer = _FakeMeasurer(
            lambda member, _n: warm[names[id(member)]],
            lambda member, _n: cold[names[id(member)]],
            regime_label="replay",
        )
        return search, measurer, members

    def test_cold_column_breaks_a_warm_tie(self) -> None:
        """Finalists tied in the replay regime (one flush, then a burst of
        back-to-back calls) are timed again per call flushed, and the cold
        medians break the tie: the pick carries the knob the burst cannot
        see (the recurrent-step state load's L2 eviction hint read 3.90 vs
        5.41 us cold behind a 3.055 us tie). Only the tied group pays for
        the cold rounds, and the finalists keep their replay medians."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 5.41, "b": 3.90, "c": 3.80}
        )
        with (
            patch.dict(
                os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["b"])
        # two cold rounds over the tied pair only, alternating order
        self.assertEqual(
            [(w[0], w[1]) for w in measurer.second_windows],
            [
                ("call", members["a"]),
                ("call", members["b"]),
                ("call", members["b"]),
                ("call", members["a"]),
            ],
        )
        self.assertEqual(measurer.second_windows[0][2:], (500, 500))
        # the ranking regime's medians stay the finalists' perf
        self.assertAlmostEqual(members["b"].perf, 3.0551)
        self.assertAlmostEqual(members["a"].perf, 3.055)
        rows = {cast("str", row["config_id"]): row for row in _rows(search)}
        by_name = {
            name: rows[canonical_config_id(member.config)]
            for name, member in members.items()
        }
        self.assertEqual(by_name["b"]["second_median_ms"], 3.90)
        self.assertEqual(by_name["b"]["second_rounds_ms"], [3.90, 3.90])
        self.assertEqual(by_name["a"]["second_median_ms"], 5.41)
        self.assertNotIn("second_median_ms", by_name["c"])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["l2_flush_mode"], "replay")
        self.assertEqual(metrics["second_l2_flush_mode"], "call")
        self.assertEqual(metrics["selected_by"], "replay")
        self.assertEqual(metrics["target_regime"], "auto")
        self.assertEqual(
            metrics["selected_config_id"], canonical_config_id(members["b"].config)
        )
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn("(L2 replay)", line)
        self.assertIn("the tie within 1.0% broken by 2 rounds of L2 call", line)
        self.assertIn("call=3.9[3.9 3.9]", line)
        self.assertIn("call=5.41[5.41 5.41]", line)

    def test_explicit_regime_does_not_probe_the_trace(self) -> None:
        """A regime named in the environment that is not ``kernel`` leaves
        the trace alone: no profiling session or flush buffer in the
        parent for a backend whose default would trace."""
        search = _make_search([_member(32, 1.0)], policy=FinalSelectionConfig())
        search.config_spec = SimpleNamespace(  # type: ignore[misc]
            final_selection_family_keys=(),
            backend=SimpleNamespace(default_final_selection_regime=lambda: "kernel"),
        )
        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_L2_FLUSH": "call"}),
            patch.object(search, "_kernel_timer_usable") as probe,
        ):
            os.environ.pop("HELION_AUTOTUNE_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            self.assertEqual(search._final_selection_regime(), "call")
            self.assertIsNone(search._final_selection_second_regime("call"))
        probe.assert_not_called()
        # sizing the phase under a budget never asks the worker: a ``kernel``
        # selection reserves no second column, and an explicit ``call``
        # target on it does (an upper bound whether or not it traces)
        assert search.final_selection is not None
        for target, rounds in (
            (None, 0),
            ("call", search.final_selection.tiebreak_rounds),
        ):
            with (
                patch.dict(os.environ, {}),
                patch.object(search, "_kernel_timer_usable") as probe,
            ):
                for name in (
                    "HELION_AUTOTUNE_FINAL_L2_FLUSH",
                    "HELION_AUTOTUNE_L2_FLUSH",
                    "HELION_AUTOTUNE_TARGET_REGIME",
                ):
                    os.environ.pop(name, None)
                if target is not None:
                    os.environ["HELION_AUTOTUNE_TARGET_REGIME"] = target
                sized = search._final_selection_sizing_policy()
            probe.assert_not_called()
            self.assertEqual(sized.tiebreak_rounds, rounds)

    @staticmethod
    def _trace_backend_search(
        *, events_resolve: bool
    ) -> tuple[PopulationBasedSearch, PopulationMember]:
        """A search of a backend that names the trace for its finalists
        (CuTe), which kept the event timer for its candidates because its
        kernel is long against an event step (``events_resolve``) or timed
        them from the trace."""
        member = _member(32, 0.3)
        search = _make_search([member], policy=FinalSelectionConfig())
        search.config_spec = SimpleNamespace(  # type: ignore[misc]
            final_selection_family_keys=(),
            backend=SimpleNamespace(
                get_do_bench=lambda: None,
                default_final_selection_regime=lambda: "kernel",
            ),
        )
        search.events_resolve_candidates = events_resolve
        return search, member

    def test_events_rank_the_finalists_of_a_search_they_resolve(self) -> None:
        """A backend names the trace for kernels an event step cannot tell
        apart. A search that kept the event timer because its kernel is
        long against a step ranks its finalists per call between CUDA
        events as well, read by their central mean, and never asks the
        worker for a profiling session (the activity API stays attached to
        a process and changes what its later calls read); one that timed
        its candidates from the trace keeps the trace and its medians. A
        regime that the environment names stands either way: that selection
        runs as it did, in the backend's regime where the names leave one
        open."""
        search, _member_ = self._trace_backend_search(events_resolve=True)
        with (
            patch.dict(os.environ, {}),
            patch.object(search, "_kernel_timer_usable") as probe,
        ):
            _clear_regime_envs()
            self.assertTrue(search._events_rank_finalists())
            self.assertEqual(search._final_selection_regime(), "call")
            self.assertIsNone(search._final_selection_second_regime("call"))
            self.assertTrue(search._final_selection_reads_central_mean("call"))
            self.assertFalse(search._final_selection_reads_central_mean("replay"))
            # sized as it is measured: one column
            self.assertEqual(search._final_selection_sizing_policy().tiebreak_rounds, 0)
        probe.assert_not_called()
        # The selection's own regime, the search's and the target's, each
        # named alone: (regime, second regime) as for a search that timed
        # its candidates from the trace, windows read by their medians.
        for name, value, regime, second in (
            ("HELION_AUTOTUNE_FINAL_L2_FLUSH", "kernel", "kernel", None),
            ("HELION_AUTOTUNE_FINAL_L2_FLUSH", "call", "call", None),
            # a warm selection's cold column stays the backend's trace
            ("HELION_AUTOTUNE_FINAL_L2_FLUSH", "replay", "replay", "kernel"),
            ("HELION_AUTOTUNE_L2_FLUSH", "call", "call", None),
            ("HELION_AUTOTUNE_TARGET_REGIME", "kernel", "kernel", None),
            ("HELION_AUTOTUNE_TARGET_REGIME", "call", "kernel", "call"),
        ):
            regimes = []
            for events_resolve in (True, False):
                named, _member_ = self._trace_backend_search(
                    events_resolve=events_resolve
                )
                with (
                    patch.dict(os.environ, {}),
                    patch.object(named, "_kernel_timer_usable", return_value=True),
                ):
                    _clear_regime_envs()
                    os.environ[name] = value
                    self.assertFalse(named._events_rank_finalists(), (name, value))
                    selected = named._final_selection_regime()
                    regimes.append(
                        (selected, named._final_selection_second_regime(selected))
                    )
                    self.assertFalse(
                        named._final_selection_reads_central_mean(selected),
                        (name, value),
                    )
                    sized = named._final_selection_sizing_policy()
                    self.assertEqual(
                        sized.tiebreak_rounds > 0, second is not None, (name, value)
                    )
            self.assertEqual(regimes, [(regime, second)] * 2, (name, value))
        search, _member_ = self._trace_backend_search(events_resolve=False)
        with (
            patch.dict(os.environ, {}),
            patch.object(search, "_kernel_timer_usable", return_value=True),
        ):
            _clear_regime_envs()
            self.assertFalse(search._events_rank_finalists())
            self.assertEqual(search._final_selection_regime(), "kernel")
            self.assertIsNone(search._final_selection_second_regime("kernel"))
            self.assertFalse(search._final_selection_reads_central_mean("call"))
        # A search that kept the events because its initial population read
        # at or above the backend's bound, and whose best reading has come
        # under it since, has a kernel the events cannot tell apart after
        # all: its finalists are ranked from the trace, by their medians.
        search, _member_ = self._trace_backend_search(events_resolve=True)
        search._events_resolve_above_us = 64.0
        search.log = Mock()  # type: ignore[method-assign]
        with (
            patch.dict(os.environ, {}),
            patch.object(search, "_kernel_timer_usable", return_value=True),
        ):
            _clear_regime_envs()
            search.best_perf_so_far = 0.0843
            search._events_still_resolve()
            self.assertTrue(search._events_rank_finalists())
            search.best_perf_so_far = 0.0249
            search._events_still_resolve()
            self.assertFalse(search._events_rank_finalists())
            self.assertEqual(search._final_selection_regime(), "kernel")
            self.assertFalse(search._final_selection_reads_central_mean("call"))
        # a backend that names no timer keeps its medians, whatever the
        # search's kernel reads
        search = _make_search([_member(32, 0.3)], policy=FinalSelectionConfig())
        search.events_resolve_candidates = True
        with patch.dict(os.environ, {}):
            _clear_regime_envs()
            self.assertFalse(search._events_rank_finalists())
            self.assertEqual(search._final_selection_regime(), "call")
            self.assertFalse(search._final_selection_reads_central_mean("call"))

    def test_event_ranked_finalists_are_read_by_their_central_mean(self) -> None:
        """Both measurers of a selection that takes the events in place of
        the trace ask their timer for the central mean of a ``call``
        window: the worker's job by name, the in-process timer by reading
        every sample. A selection that ranks by its medians calls both as
        it always did."""
        for events_resolve in (True, False):
            search, member = self._trace_backend_search(events_resolve=events_resolve)
            provider = Mock(spec=LocalBenchmarkProvider)
            provider.mutated_arg_indices = []
            provider._caller_snapshot = None
            provider.private_argument_copies_affordable.return_value = False
            provider.steady_window_benchmark_available.return_value = True
            provider._subprocess_benchmark_uses_wall_clock.return_value = False
            provider.worker_kernel_timer_available.return_value = True
            provider.benchmark_isolated.return_value = [0.3]
            search.benchmark_provider = provider
            policy = FinalSelectionConfig(top_k=2, rounds=2, screen_rep_ms=0)
            with (
                patch.dict(os.environ, {}),
                patch.object(
                    base_search_module, "kernel_timer_available", return_value=True
                ),
            ):
                _clear_regime_envs()
                with search._final_selection_measurer([member], policy) as measurer:
                    self.assertIsInstance(measurer, _WorkerFinalSelectionMeasurer)
                    self.assertEqual(
                        measurer.regime_label, "call" if events_resolve else "kernel"
                    )
                    self.assertEqual(measurer.measure(0, 3, 4), 0.3)
            kwargs = provider.benchmark_isolated.call_args.kwargs
            if events_resolve:
                self.assertIs(kwargs["central_mean"], True)
                self.assertEqual(kwargs["l2_flush_mode"], "call")
                provider.worker_kernel_timer_available.assert_not_called()
            else:
                self.assertNotIn("central_mean", kwargs)
                self.assertEqual(kwargs["l2_flush_mode"], "kernel")
        # in this process: the samples of a window sit on two steps of the
        # event clock, three quarters of them on the lower one
        samples = [0.0815] * 30 + [0.0824] * 10
        seen: list[dict[str, object]] = []

        def bench(fn: Callable[[], object], **kwargs: object) -> object:
            seen.append(kwargs)
            return list(samples) if kwargs["return_mode"] == "all" else 0.0815

        fn = lambda: None  # noqa: E731
        with patch.object(base_search_module, "do_bench", new=bench):
            for central_mean, regime, expected in (
                (True, "call", statistics.fmean(sorted(samples)[4:-4])),
                (True, "replay", 0.0815),
                (False, "call", 0.0815),
            ):
                with _InProcessFinalSelectionMeasurer(
                    [fn],
                    (),
                    bench,
                    process_group_name=None,
                    log=search.log,
                    l2_flush_mode=regime,
                    central_mean=central_mean,
                ) as measurer:
                    self.assertAlmostEqual(measurer.measure(0, 3, 4), expected)
        self.assertEqual(
            [kwargs["return_mode"] for kwargs in seen], ["all", "median", "median"]
        )
        # a backend's own steady bench knows no samples
        measurer = _InProcessFinalSelectionMeasurer(
            [fn],
            (),
            lambda fn, **kwargs: 0.5,
            process_group_name=None,
            log=search.log,
            l2_flush_mode="call",
            central_mean=True,
        )
        self.assertFalse(measurer.central_mean)
        # ... and a window that is read from the batched graph replays a
        # search settled on is read as that search's candidates were, by
        # its median, whatever was asked
        replays = {
            "default_cudagraph": True,
            "replay_batch_us": 1024.0,
            "replay_batch_only": True,
        }
        with patch.object(base_search_module, "do_bench", new=bench):
            measurer = _InProcessFinalSelectionMeasurer(
                [fn],
                (),
                bench,
                process_group_name=None,
                log=search.log,
                l2_flush_mode="call",
                timer_kwargs=replays,
                central_mean=True,
            )
            self.assertFalse(measurer.central_mean)
            self.assertEqual(measurer.measure(0, 3, 4), 0.0815)
        self.assertEqual(seen[-1]["return_mode"], "median")
        self.assertEqual({key: seen[-1][key] for key in replays}, replays)

    def test_event_ranked_selection_logs_and_reports_its_statistic(self) -> None:
        """The finalists of a search whose events resolve its configs: the
        one with the lowest central mean of its ``call`` windows wins, and
        the log and the metrics name the statistic."""
        fast = _member(32, 0.0824)
        slow = _member(64, 0.0815)
        policy = FinalSelectionConfig(top_k=4, rounds=2, screen_rep_ms=0)
        search = _make_search([slow, fast], policy=policy)
        search.config_spec = SimpleNamespace(  # type: ignore[misc]
            final_selection_family_keys=(),
            backend=SimpleNamespace(default_final_selection_regime=lambda: "kernel"),
            compiler_default_config=None,
        )
        search.events_resolve_candidates = True
        truth = {id(fast): 0.0817, id(slow): 0.0821}
        measurer = _FakeMeasurer(lambda member, window: truth[id(member)])
        with (
            patch.dict(os.environ, {}),
            patch.object(search, "_final_selection_measurer", new=measurer),
            patch.object(search, "_kernel_timer_usable") as probe,
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            _clear_regime_envs()
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(slow), fast)
        probe.assert_not_called()
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["l2_flush_mode"], "call")
        self.assertEqual(metrics["window_statistic"], "central_mean")
        self.assertIsNone(metrics["second_l2_flush_mode"])
        self.assertTrue(
            any(
                "(L2 call, central mean of the event times)" in line
                for line in logs.output
            )
        )
        self.assertEqual(measurer.second_windows, [])

    def test_cold_column_takes_the_backend_kernel_timer(self) -> None:
        """A warm CuTe selection's cold column times per call flushed from
        the trace (the backend's ``kernel`` regime) where the benchmark worker
        times the finalists and can trace, and with CUDA events (``call``)
        where it cannot or the finalists run in this process (no profiling
        session in the user's process)."""
        for available, in_worker, cold_regime in (
            (True, True, "kernel"),
            (False, True, "call"),
            (True, False, "call"),
        ):
            search, measurer, members = self._tied_warm_search(
                cold={"a": 5.41, "b": 3.90, "c": 3.80}
            )
            search.config_spec = SimpleNamespace(  # type: ignore[misc]
                final_selection_family_keys=(),
                backend=SimpleNamespace(
                    default_final_selection_regime=lambda: "kernel"
                ),
            )
            with (
                patch.dict(
                    os.environ,
                    {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"},
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
                patch.object(
                    search,
                    "benchmark_provider",
                    new=Mock(
                        spec=LocalBenchmarkProvider,
                        steady_window_benchmark_available=Mock(return_value=in_worker),
                        worker_kernel_timer_available=Mock(return_value=available),
                        _subprocess_benchmark_uses_wall_clock=Mock(return_value=False),
                    ),
                ),
                patch.object(
                    base_search_module, "kernel_timer_available", return_value=True
                ),
            ):
                os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
                os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
                self.assertIs(search.final_rebenchmark_best(members["a"]), members["b"])
            self.assertEqual(
                {window[0] for window in measurer.second_windows}, {cold_regime}
            )
            metrics = search._autotune_metrics.final_selection
            assert metrics is not None
            self.assertEqual(metrics["second_l2_flush_mode"], cold_regime)

    def test_cold_column_keeps_the_warm_pick_when_cold_ties_too(self) -> None:
        """The replay ranking stands unless a tied rival is faster cold by
        more than the tolerance; without a second column (tiebreak_rounds 0)
        nothing is timed cold and the ranking regime decides alone."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 3.90, "b": 3.905, "c": 3.80}
        )
        with (
            patch.dict(
                os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        self.assertEqual(len(measurer.second_windows), 4)

        search, measurer, members = self._tied_warm_search(
            cold={"a": 5.41, "b": 3.90, "c": 3.80}, tiebreak_rounds=0
        )
        with (
            patch.dict(
                os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        self.assertEqual(measurer.second_windows, [])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertIsNone(metrics["second_l2_flush_mode"])

    def test_no_tie_means_no_cold_column(self) -> None:
        """Finalists more than the tolerance apart in the ranking regime are
        not timed again, and the default per-call flushed selection never
        takes a second column (a cold reading carries the steady state)."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 5.41, "b": 3.90, "c": 3.80},
            warm={"a": 3.055, "b": 3.20, "c": 3.36},
        )
        with (
            patch.dict(
                os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        self.assertEqual(measurer.second_windows, [])
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn("no tie within 1.0% for L2 call windows to break", line)

        search, measurer, members = self._tied_warm_search(
            cold={"a": 5.41, "b": 3.90, "c": 3.80}
        )
        measurer.regime_label = "call"
        with patch.dict(os.environ, _SHORTLIST_ALL):
            for name in (
                "HELION_AUTOTUNE_L2_FLUSH",
                "HELION_AUTOTUNE_FINAL_L2_FLUSH",
                "HELION_AUTOTUNE_TARGET_REGIME",
            ):
                os.environ.pop(name, None)
            with patch.object(search, "_final_selection_measurer", new=measurer):
                self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        self.assertEqual(measurer.second_windows, [])

    def test_target_regime_selects_by_its_column(self) -> None:
        """HELION_AUTOTUNE_TARGET_REGIME names the regime the kernel is
        scored in: every complete finalist is timed in it as well and that
        column selects outright, even against the ranking regime (dh: 10.4
        vs 15.5 us cold behind a warm ranking the other way); the finalists'
        perf becomes the target regime's median."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 15.5, "b": 10.4, "c": 12.0},
            warm={"a": 8.0, "b": 9.0, "c": 9.5},
        )
        with (
            patch.dict(
                os.environ,
                {
                    **_SHORTLIST_ALL,
                    "HELION_AUTOTUNE_L2_FLUSH": "replay",
                    "HELION_AUTOTUNE_TARGET_REGIME": "call",
                },
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["b"])
        self.assertEqual(
            sorted({id(w[1]) for w in measurer.second_windows}),
            sorted(id(member) for member in members.values()),
        )
        self.assertEqual(len(measurer.second_windows), 6)
        self.assertEqual(members["b"].perf, 10.4)
        self.assertEqual(members["a"].perf, 15.5)
        self.assertEqual(members["b"].perfs, [3.2, 9.0, 10.4])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["selected_by"], "call")
        self.assertEqual(metrics["target_regime"], "call")
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn("selected 10.4", line)
        self.assertIn("by 2 rounds of L2 call windows", line)
        # the table is ordered by the selecting column
        table = line.split("\n")[1:]
        self.assertIn(canonical_config_id(members["b"].config), table[0])
        self.assertIn(canonical_config_id(members["a"].config), table[-1])

        # a target that is the ranking regime already adds nothing; the
        # per-call default search can be told to select by the burst
        search, measurer, members = self._tied_warm_search(
            cold={"a": 15.5, "b": 10.4, "c": 12.0},
            warm={"a": 8.0, "b": 9.0, "c": 9.5},
        )
        with (
            patch.dict(
                os.environ,
                {
                    **_SHORTLIST_ALL,
                    "HELION_AUTOTUNE_L2_FLUSH": "replay",
                    "HELION_AUTOTUNE_TARGET_REGIME": "replay",
                },
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        self.assertEqual(measurer.second_windows, [])
        search, measurer, members = self._tied_warm_search(
            cold={"a": 15.5, "b": 10.4, "c": 12.0},
            warm={"a": 8.0, "b": 9.0, "c": 9.5},
        )
        measurer.regime_label = "call"
        with (
            patch.dict(
                os.environ,
                {**_SHORTLIST_ALL, "HELION_AUTOTUNE_TARGET_REGIME": "replay"},
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
        ):
            for name in ("HELION_AUTOTUNE_L2_FLUSH", "HELION_AUTOTUNE_FINAL_L2_FLUSH"):
                os.environ.pop(name, None)
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["b"])
        self.assertEqual({w[0] for w in measurer.second_windows}, {"replay"})

    def test_second_regime_follows_the_target(self) -> None:
        from helion.autotuner.benchmarking import final_selection_second_regime
        from helion.autotuner.benchmarking import final_selection_target_regime

        cases = [
            # (target env, ranking regime) -> (target, second regime)
            (None, "replay", "auto", "call"),
            (None, "off", "auto", "call"),
            (None, "call", "auto", None),
            ("auto", "replay", "auto", "call"),
            ("call", "replay", "call", "call"),
            ("call", "call", "call", None),
            ("replay", "call", "replay", "replay"),
            ("replay", "replay", "replay", None),
            ("0", "replay", "off", "off"),
            # timers that cannot honour a regime take no second column
            (None, "backend bench", "auto", None),
            ("call", "call (wall clock, always flushed)", "call", None),
        ]
        for target, regime, expected_target, expected in cases:
            with patch.dict(os.environ, {}):
                os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
                if target is not None:
                    os.environ["HELION_AUTOTUNE_TARGET_REGIME"] = target
                self.assertEqual(
                    final_selection_second_regime(regime), expected, (target, regime)
                )
                self.assertEqual(final_selection_target_regime(), expected_target)

    def test_error_in_cold_window_invalidates_warm_winner_and_alias(self) -> None:
        search, measurer, members = self._tied_warm_search(cold={})
        failed, alias, safe = members.values()
        search.config_spec = _shared_source_spec(False, failed, alias)
        search.benchmark_provider.invalidate_effective_source_hash = Mock()
        measurer.second_model = lambda member, _n: (
            IsolatedBenchmarkFailure("error") if member is failed else 1.0
        )
        with (
            patch.dict(os.environ, _SHORTLIST_ALL),
            patch.object(search, "_final_selection_measurer", new=measurer),
        ):
            _clear_regime_envs()
            os.environ["HELION_AUTOTUNE_L2_FLUSH"] = "replay"
            self.assertIs(search.final_rebenchmark_best(failed), safe)
        self.assertEqual(failed.perfs, [float("inf")])
        self.assertEqual(alias.perfs, [float("inf")])
        self.assertEqual(search.best_perf_so_far, min(safe.perfs))

    def test_cold_failure_keeps_the_warm_ranking(self) -> None:
        """A finalist that fails only in the cold column keeps its replay
        median and is not timed cold again; the tie-break runs on the rest,
        and the pinned preference reaches into the cold column."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 5.41, "b": 3.90, "c": 3.80}
        )
        failing = members["a"]
        measurer.second_model = lambda member, _n: (
            IsolatedBenchmarkFailure("timeout")
            if member is failing
            else {"b": 3.90, "c": 3.80}[
                next(name for name, m in members.items() if m is member)
            ]
        )
        with (
            patch.dict(
                os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            # a's cold column failed: no cold evidence against a, so the
            # replay pick stands
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        self.assertEqual(
            [w[1] for w in measurer.second_windows],
            [members["a"], members["b"], members["b"]],
        )
        self.assertAlmostEqual(members["a"].perf, 3.055)
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn("unresolved: no eligible complete comparison", line)
        self.assertNotIn("broken by", line)
        rows = {cast("str", row["config_id"]): row for row in _rows(search)}
        self.assertEqual(
            rows[canonical_config_id(members["a"].config)]["second_disqualified"],
            "timeout",
        )

        # The pinned preference reaches into the cold column: with every
        # finalist tied warm, the cold-best is c, and the pinned b within
        # the pinned tolerance of it cold keeps the preference; without a
        # tolerance c wins.
        for tolerance, winner in (("0.02", "b"), (None, "c")):
            search, measurer, members = self._tied_warm_search(
                cold={"a": 5.41, "b": 3.95, "c": 3.90},
                warm={"a": 3.055, "b": 3.0551, "c": 3.056},
            )
            search._pinned_finalist_configs = {members["b"].config}
            search._pinned_finalist_members = {members["b"].config: members["b"]}
            env = {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            if tolerance is not None:
                env["HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE"] = tolerance
            with (
                patch.dict(os.environ, env),
                patch.object(search, "_final_selection_measurer", new=measurer),
            ):
                if tolerance is None:
                    os.environ.pop(
                        "HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE", None
                    )
                os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
                os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
                self.assertIs(
                    search.final_rebenchmark_best(members["a"]),
                    members[winner],
                    tolerance,
                )
            self.assertEqual(len(measurer.second_windows), 6)

    def test_target_column_without_readings_falls_back_to_the_ranking(self) -> None:
        """An explicit target regime whose column takes no complete reading
        (every finalist failed or missed a round there) leaves the ranking
        regime's pick, and the report says which column selected."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 15.5, "b": 10.4, "c": 12.0},
            warm={"a": 8.0, "b": 9.0, "c": 9.5},
        )
        measurer.second_model = lambda member, _n: IsolatedBenchmarkFailure("timeout")
        with (
            patch.dict(
                os.environ,
                {
                    **_SHORTLIST_ALL,
                    "HELION_AUTOTUNE_L2_FLUSH": "replay",
                    "HELION_AUTOTUNE_TARGET_REGIME": "call",
                },
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        # every finalist was tried cold once and not again after failing
        self.assertEqual(len(measurer.second_windows), 3)
        self.assertEqual(members["a"].perf, 8.0)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["selected_by"], "replay")
        self.assertEqual(metrics["second_l2_flush_mode"], "call")
        self.assertEqual(metrics["target_regime"], "call")
        self.assertTrue(
            any(
                "no eligible complete readings in the L2 call regime" in message
                for message in logs.output
            )
        )
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn("selected 8", line)
        self.assertIn(
            "by the L2 replay column (no eligible complete reading in 2 rounds of L2 call "
            "windows)",
            line,
        )
        # the table is ordered by the column that selected
        table = line.split("\n")[1:]
        self.assertIn(canonical_config_id(members["a"].config), table[0])
        self.assertIn(canonical_config_id(members["c"].config), table[-1])
        rows = {cast("str", row["config_id"]): row for row in _rows(search)}
        self.assertEqual(
            {cast("str", row["second_disqualified"]) for row in rows.values()},
            {"timeout"},
        )

    def test_tied_group_without_cold_readings_is_reported_as_timed(self) -> None:
        """When every member of the tied group produced no cold reading
        (the windows returned nothing, no failure), the windows were still
        spent: the rows carry the empty column and the header does not
        claim there was no tie to break; the replay pick stands."""
        search, measurer, members = self._tied_warm_search(
            cold={"a": 5.41, "b": 3.90, "c": 3.80}
        )
        measurer.second_model = lambda member, _n: None
        with (
            patch.dict(
                os.environ, {**_SHORTLIST_ALL, "HELION_AUTOTUNE_L2_FLUSH": "replay"}
            ),
            patch.object(search, "_final_selection_measurer", new=measurer),
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            os.environ.pop("HELION_AUTOTUNE_FINAL_L2_FLUSH", None)
            os.environ.pop("HELION_AUTOTUNE_TARGET_REGIME", None)
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(members["a"]), members["a"])
        # a and b were tried once each; a finalist without a reading in a
        # round is not timed again
        self.assertEqual(
            sorted(id(w[1]) for w in measurer.second_windows),
            sorted(id(members[name]) for name in "ab"),
        )
        rows = {cast("str", row["config_id"]): row for row in _rows(search)}
        by_name = {
            name: rows[canonical_config_id(member.config)]
            for name, member in members.items()
        }
        self.assertEqual(by_name["a"]["second_disqualified"], "incomplete")
        self.assertEqual(by_name["a"]["second_rounds_ms"], [])
        self.assertNotIn("second_disqualified", by_name["c"])
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn(
            "the tie within 1.0% unresolved: no complete reading in 2 rounds of "
            "L2 call windows",
            line,
        )
        self.assertIn("call=incomplete[]", line)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["selected_by"], "replay")

    def test_family_quota_admits_the_other_family_at_the_screen(self) -> None:
        # Six configs of family A and one of family B, shortlisted whole.
        # The screen (the search's clock regime) ranks A's best 1% ahead of
        # B and B below the top_k cut; the rounds (the sustained regime)
        # read B 3% faster. With the quota B runs the rounds and wins; with
        # the quota off, or without family knobs, A wins and B is never
        # timed past the screen.
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            warmup_ms=100,
            rep_ms=500,
            screen_warmup_ms=50,
            screen_rep_ms=200,
            tiebreak_rounds=0,
        )

        def run(
            search_policy: FinalSelectionConfig, *, keys: bool
        ) -> tuple[PopulationBasedSearch, _FakeMeasurer, PopulationMember]:
            a = [_family_member(16 * (i + 1), "a", 1.00 + 0.002 * i) for i in range(6)]
            b = _family_member(256, "b", 1.03)
            members = [*a, b]
            screen = {id(member): member.perf for member in a}
            screen[id(b)] = 1.01
            rounds = {id(member): member.perf for member in a}
            rounds[id(b)] = 0.97
            measurer = _FakeMeasurer(lambda member, _n: 0.0)

            def model(member: PopulationMember, _n: int) -> float:
                window = measurer.windows[-1]
                if window[2:] == (policy.screen_warmup_ms, policy.screen_rep_ms):
                    return screen[id(member)]
                return rounds[id(member)]

            measurer.model = model
            search = (
                _family_search(members, policy=search_policy)
                if keys
                else _make_search(members, policy=search_policy)
            )
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "8"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
                self.assertLogs(search.log._logger, level=logging.INFO) as logs,
            ):
                search.log.level = logging.INFO
                selected = search.final_rebenchmark_best(a[0])
            search._quota_logs = [  # type: ignore[attr-defined]
                line for line in logs.output if "Final selection family quota" in line
            ]
            return search, measurer, selected

        search, measurer, selected = run(policy, keys=True)
        self.assertEqual(selected.config["fam"], "b")
        round_windows = [
            w for w in measurer.windows if w[2:] == (policy.warmup_ms, policy.rep_ms)
        ]
        # the two best of A by the screen, plus B (the incumbent A0 is among them)
        self.assertEqual(len(round_windows), 2 * 3)
        self.assertEqual({w[1].config["fam"] for w in round_windows}, {"a", "b"})
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["shortlisted"], 7)
        self.assertEqual(metrics["finalists"], 3)
        self.assertEqual(metrics["family_keys"], ["fam"])
        rows = {row["family"]: row for row in _rows(search)}
        self.assertEqual(set(rows), {"a", "b"})
        self.assertTrue(rows["b"]["family_quota"])
        self.assertFalse(rows["a"]["family_quota"])
        shortlist = {row["config_id"]: row for row in metrics["shortlist_rows"]}
        self.assertEqual({row["family"] for row in shortlist.values()}, {"a", "b"})
        self.assertTrue(
            shortlist[canonical_config_id(selected.config)]["screen_family_quota"]
        )
        quota_logs = search._quota_logs  # type: ignore[attr-defined]
        self.assertEqual(len(quota_logs), 1)
        self.assertIn("family quota (screen)", quota_logs[0])
        self.assertIn("(fam) within 1.25x", quota_logs[0])
        self.assertIn("b at", quota_logs[0])

        for search_policy, keys in (
            (dataclasses.replace(policy, family_finalists=0), True),
            (policy, False),
        ):
            search, measurer, selected = run(search_policy, keys=keys)
            self.assertEqual(selected.config["fam"], "a")
            self.assertEqual(selected.perf, 1.00)
            round_windows = [
                w
                for w in measurer.windows
                if w[2:] == (policy.warmup_ms, policy.rep_ms)
            ]
            self.assertEqual(len(round_windows), 2 * 2)
            self.assertEqual({w[1].config["fam"] for w in round_windows}, {"a"})
            self.assertEqual(search._quota_logs, [])  # type: ignore[attr-defined]
            metrics = search._autotune_metrics.final_selection
            assert metrics is not None
            self.assertEqual(metrics["family_keys"], ["fam"] if keys else [])
            for row in _rows(search):
                self.assertEqual("family" in row, keys)

    def test_family_quota_counts_the_seed_and_the_incumbent_as_represented(
        self,
    ) -> None:
        # At the screen cut the best pinned seed and the incumbent survive
        # outside the top_k on their own right; the quota is computed after
        # them, so its (single) slot goes to a family neither of them
        # belongs to (C), not to a second config of their family (B).
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            family_finalists=1,
            thermal_warmup_ms=0,
            warmup_ms=100,
            rep_ms=500,
            screen_warmup_ms=50,
            screen_rep_ms=200,
            tiebreak_rounds=0,
        )

        def check(role: str) -> None:
            a = [_family_member(16 * (i + 1), "a", 1.00 + 0.002 * i) for i in range(3)]
            b = [_family_member(128 + 16 * i, "b", 1.05 + 0.01 * i) for i in range(2)]
            c = _family_member(512, "c", 1.08)
            members = [*a, *b, c]
            rounds = {id(member): member.perf for member in members}
            rounds[id(c)] = 0.97
            measurer = _FakeMeasurer(lambda member, _n: 0.0)

            def model(member: PopulationMember, _n: int) -> float:
                window = measurer.windows[-1]
                if window[2:] == (policy.screen_warmup_ms, policy.screen_rep_ms):
                    return member.perf
                return rounds[id(member)]

            measurer.model = model
            search = _family_search(
                members, policy=policy, pinned=[b[1]] if role == "pinned" else []
            )
            incumbent = b[1] if role == "incumbent" else a[0]
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "8"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
                self.assertLogs(search.log._logger, level=logging.INFO) as logs,
            ):
                search.log.level = logging.INFO
                selected = search.final_rebenchmark_best(incumbent)
            self.assertIs(selected, c, role)
            round_members = {
                id(w[1])
                for w in measurer.windows
                if w[2:] == (policy.warmup_ms, policy.rep_ms)
            }
            # the top_k of A, B's representative (the seed / the incumbent,
            # not its better-screened sibling) and the quota's C
            self.assertEqual(
                round_members, {id(m) for m in (a[0], a[1], b[1], c)}, role
            )
            rows = {row["family"]: row for row in _rows(search)}
            self.assertEqual(set(rows), {"a", "b", "c"}, role)
            self.assertTrue(rows["c"]["family_quota"], role)
            self.assertFalse(rows["b"]["family_quota"], role)
            quota_logs = [
                line for line in logs.output if "Final selection family quota" in line
            ]
            self.assertEqual(len(quota_logs), 1, role)
            self.assertIn("1 more family (fam)", quota_logs[0])
            self.assertIn("c at", quota_logs[0])

        check("incumbent")
        check("pinned")

    def test_family_quota_reaches_the_shortlist(self) -> None:
        # The shortlist is cut by the search's own readings
        # (HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K); B's best, ranked below
        # the cut, is shortlisted by the quota and screened like the rest,
        # while a family beyond the spread (C at 1.4x) is not.
        a = [_family_member(16 * (i + 1), "a", 1.00 + 0.01 * i) for i in range(3)]
        b = [_family_member(128 + 16 * i, "b", 1.05 + 0.01 * i) for i in range(2)]
        c = _family_member(512, "c", 1.40)
        members = [*a, *b, c]
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            screen_warmup_ms=50,
            screen_rep_ms=200,
            tiebreak_rounds=0,
        )
        for search_policy, expected in (
            (policy, [a[0], a[1], b[0]]),
            (dataclasses.replace(policy, family_finalists=0), [a[0], a[1]]),
        ):
            search = _family_search(members, policy=search_policy)
            measurer = _FakeMeasurer(lambda member, _n: member.perf)
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
                self.assertLogs(search.log._logger, level=logging.INFO) as logs,
            ):
                search.log.level = logging.INFO
                self.assertIs(search.final_rebenchmark_best(a[0]), a[0])
            self.assertEqual(measurer.finalists, expected)
            quota_logs = [
                line for line in logs.output if "Final selection family quota" in line
            ]
            if search_policy.family_finalists:
                # admitted at the shortlist cut, then again at the rounds'
                # cut (three shortlisted: no screen, the search's readings
                # rank them and B is third)
                self.assertEqual(len(quota_logs), 2)
                self.assertIn("family quota (shortlist)", quota_logs[0])
                self.assertIn("family quota (rounds)", quota_logs[1])
                for line in quota_logs:
                    self.assertIn("b at", line)
                    self.assertNotIn("c at", line)
            else:
                self.assertEqual(quota_logs, [])
            metrics = search._autotune_metrics.final_selection
            assert metrics is not None
            self.assertEqual(metrics["shortlisted"], len(expected))

    def test_family_quota_is_capped_and_bounded(self) -> None:
        # Without a screen the search's readings rank the shortlist; of the
        # families behind the cut the closest ``family_finalists`` within
        # the spread join the rounds, one config each, and a family beyond
        # the spread never does.
        a = [_family_member(16, "a", 1.00), _family_member(32, "a", 1.005)]
        b, c, d = (
            _family_member(64, "b", 1.01),
            _family_member(80, "c", 1.02),
            _family_member(96, "d", 1.03),
        )
        e = _family_member(112, "e", 1.30)
        members = [*a, b, c, d, e]
        base = FinalSelectionConfig(
            top_k=1, rounds=2, thermal_warmup_ms=0, screen_rep_ms=0, tiebreak_rounds=0
        )
        for policy, expected in (
            (base, [a[0], b, c]),
            (dataclasses.replace(base, family_finalists=3), [a[0], b, c, d]),
            (
                dataclasses.replace(base, family_finalists=3, family_spread=1.015),
                [a[0], b],
            ),
            (dataclasses.replace(base, family_finalists=0), [a[0]]),
        ):
            search = _family_search(members, policy=policy)
            measurer = _FakeMeasurer(lambda member, _n: member.perf)
            with (
                patch.dict(
                    os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "8"}
                ),
                patch.object(search, "_final_selection_measurer", new=measurer),
            ):
                self.assertIs(search.final_rebenchmark_best(a[0]), a[0])
            timed = []
            for window in measurer.windows:
                if window[0] == "measure" and window[1] not in timed:
                    timed.append(window[1])
            self.assertEqual(timed, expected, policy)
            metrics = search._autotune_metrics.final_selection
            assert metrics is not None
            self.assertEqual(
                [row["family_quota"] for row in _rows(search)],
                [member is not a[0] for member in expected],
            )

    def test_budget_counts_the_family_quota_only_with_family_keys(self) -> None:
        # The quota's representatives are reserved for (and counted in the
        # shortlist estimate) only where the spec names family knobs; the
        # ladder sheds them right after the second regime's column.
        members = [_member(32, 1.0), _member(64, 1.1)]
        policy = FinalSelectionConfig()
        one_column = dataclasses.replace(policy, tiebreak_rounds=0)
        self.assertEqual(policy.budget_ladder()[3].family_finalists, 0)
        self.assertEqual(policy.budget_ladder()[3].rounds, policy.rounds)
        with patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "8"}):
            _clear_regime_envs()
            plain = _make_search(
                members, policy=policy, pinned=members[:1], budget_seconds=1000
            )
            self.assertEqual(
                plain._final_selection_sizing_policy(),
                dataclasses.replace(one_column, family_finalists=0),
            )
            self.assertEqual(plain._final_selection_shortlist_estimate(), 10)
            self.assertAlmostEqual(
                plain._budget_reserve_seconds(),
                dataclasses.replace(one_column, family_finalists=0).estimated_seconds(
                    10
                ),
            )
            family = _family_search(
                members, policy=policy, pinned=members[:1], budget_seconds=1000
            )
            self.assertEqual(family._final_selection_sizing_policy(), one_column)
            self.assertEqual(family._final_selection_shortlist_estimate(), 12)
            self.assertAlmostEqual(
                family._budget_reserve_seconds(), one_column.estimated_seconds(12)
            )
            self.assertGreater(
                family._budget_reserve_seconds(), plain._budget_reserve_seconds()
            )
            # the cache key keeps the profile's fields either way
            self.assertEqual(
                family._final_rebenchmark_cache_policy(),
                plain._final_rebenchmark_cache_policy(),
            )

    def test_bank_cycle_rested_burst_breaks_sustained_tie(self) -> None:
        # Rotating-bank search in L2-off mode with TARGET_REGIME=0 (no second
        # L2 regime): finalists tied within tie_tolerance at sustained whose
        # short search readings diverge run alternating rested burst windows
        # (sleep 0.25 s, warmup=0, rep=5, l2_flush_mode=None), and the burst
        # winner breaks the tie while keeping its sustained median as perf.
        a = _member(32, 0.0732)
        b = _member(64, 0.0702)
        c = _member(128, 0.0750)
        sustained = {id(a): 0.08008, id(b): 0.08050, id(c): 0.08500}
        burst = {id(a): 0.0704, id(b): 0.0684, id(c): 0.0650}
        policy = FinalSelectionConfig(
            top_k=4,
            rounds=2,
            thermal_warmup_ms=0,
            screen_rep_ms=0,
            warmup_ms=500,
            rep_ms=500,
            tiebreak_rounds=2,
            tie_tolerance=0.01,
        )
        search = _make_search([a, b, c], policy=policy)
        search._input_bank_count = 4
        measurer = _FakeMeasurer(lambda member, _n: 0.0, regime_label="off")

        def model(member: PopulationMember, _window: int) -> float:
            _, _, warmup_ms, rep_ms = measurer.windows[-1]
            if (warmup_ms, rep_ms) == (0, 5):
                return burst[id(member)]
            return sustained[id(member)]

        measurer.model = model
        env = {
            **_SHORTLIST_ALL,
            "HELION_AUTOTUNE_L2_FLUSH": "0",
            "HELION_AUTOTUNE_FINAL_L2_FLUSH": "0",
            "HELION_AUTOTUNE_TARGET_REGIME": "0",
        }
        with (
            patch.dict(os.environ, env),
            patch.object(search, "_final_selection_measurer", new=measurer),
            patch.object(base_search_module.time, "sleep") as sleep,
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            chosen = search.final_rebenchmark_best(a)
        self.assertIs(chosen, b)
        self.assertAlmostEqual(b.perf, 0.08050)
        # No second L2 flush mode was passed (keeps bank-cycle l2_flush_mode="off")
        self.assertEqual(measurer.second_windows, [])
        burst_windows = [
            w for w in measurer.windows if w[0] == "measure" and w[2:] == (0, 5)
        ]
        # Alternating order across 2 rounds over the tied pair (b, a); c excluded
        # (b precedes a in survivors because its search perf 0.0702 < 0.0732).
        self.assertEqual([w[1] for w in burst_windows], [b, a, a, b])
        self.assertEqual(sleep.call_count, 4)
        self.assertTrue(all(call.args == (0.25,) for call in sleep.call_args_list))
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["l2_flush_mode"], "off")
        self.assertIsNone(metrics["second_l2_flush_mode"])
        self.assertTrue(metrics["burst_tiebreak"])
        self.assertEqual(metrics["selected_config_id"], canonical_config_id(b.config))
        by_id = {cast("str", row["config_id"]): row for row in _rows(search)}
        self.assertAlmostEqual(
            cast("float", by_id[canonical_config_id(b.config)]["second_median_ms"]),
            0.0684,
        )
        self.assertAlmostEqual(
            cast("float", by_id[canonical_config_id(a.config)]["second_median_ms"]),
            0.0704,
        )
        self.assertNotIn("second_median_ms", by_id[canonical_config_id(c.config)])
        line = next(line for line in logs.output if "Final selection:" in line)
        self.assertIn(
            "the tie within 1.0% broken by 2 rounds of rested burst windows", line
        )
        self.assertIn("burst=0.0684[0.0684 0.0684]", line)
        self.assertIn("burst=0.0704[0.0704 0.0704]", line)

    def test_bank_cycle_rested_burst_gates_and_fallbacks(self) -> None:
        cases: tuple[
            tuple[
                str,
                int,
                int,
                tuple[int, int],
                tuple[float, float],
                tuple[float, float],
                tuple[object, object],
                int,
                int,
                bool,
            ],
            ...,
        ] = (
            # (label, banks, tiebreak_rounds, (warmup_ms, rep_ms), search_ab,
            #  sus_ab, burst_ab, expected_burst_windows, expected_winner_idx,
            #  expect_burst_flag)
            (
                "untied_sustained",
                4,
                2,
                (500, 500),
                (0.073, 0.070),
                (0.080, 0.082),
                (0.070, 0.068),
                0,
                0,
                False,
            ),
            (
                "agreeing_search",
                4,
                2,
                (500, 500),
                (0.0702, 0.0706),
                (0.08008, 0.08050),
                (0.070, 0.068),
                0,
                0,
                False,
            ),
            (
                "single_bank",
                1,
                2,
                (500, 500),
                (0.073, 0.070),
                (0.08008, 0.08050),
                (0.070, 0.068),
                0,
                0,
                False,
            ),
            (
                "tiebreak_disabled",
                4,
                0,
                (500, 500),
                (0.073, 0.070),
                (0.08008, 0.08050),
                (0.070, 0.068),
                0,
                0,
                False,
            ),
            (
                "already_burst_policy",
                4,
                2,
                (0, 5),
                (0.073, 0.070),
                (0.08008, 0.08050),
                (0.070, 0.068),
                0,
                0,
                False,
            ),
            (
                "burst_ties_keeps_sustained",
                4,
                2,
                (500, 500),
                (0.073, 0.070),
                (0.08008, 0.08050),
                (0.0688, 0.0684),
                4,
                0,
                True,
            ),
            (
                "burst_failure_keeps_sustained",
                4,
                2,
                (500, 500),
                (0.073, 0.070),
                (0.08008, 0.08050),
                (IsolatedBenchmarkFailure("timeout"), 0.0684),
                3,
                0,
                True,
            ),
        )
        env = {
            **_SHORTLIST_ALL,
            "HELION_AUTOTUNE_L2_FLUSH": "0",
            "HELION_AUTOTUNE_FINAL_L2_FLUSH": "0",
            "HELION_AUTOTUNE_TARGET_REGIME": "0",
        }
        for (
            label,
            banks,
            tb_rounds,
            (warmup_ms, rep_ms),
            search_ab,
            sus_ab,
            burst_ab,
            exp_burst_windows,
            exp_winner,
            exp_flag,
        ) in cases:
            with self.subTest(label=label):
                a = _member(32, search_ab[0])
                b = _member(64, search_ab[1])
                members = [a, b]
                sus = {id(a): sus_ab[0], id(b): sus_ab[1]}
                bst = {id(a): burst_ab[0], id(b): burst_ab[1]}
                policy = FinalSelectionConfig(
                    top_k=2,
                    rounds=2,
                    thermal_warmup_ms=0,
                    screen_rep_ms=0,
                    warmup_ms=warmup_ms,
                    rep_ms=rep_ms,
                    tiebreak_rounds=tb_rounds,
                    tie_tolerance=0.01,
                )
                search = _make_search(members, policy=policy)
                search._input_bank_count = banks
                measurer = _FakeMeasurer(lambda member, _n: 0.0, regime_label="off")
                primary_windows = 2 * len(members)

                def model(
                    member: PopulationMember,
                    window: int,
                    *,
                    pw: int = primary_windows,
                    s_map: dict[int, float] = sus,
                    b_map: dict[int, object] = bst,
                ) -> object:
                    if window > pw:
                        return b_map[id(member)]
                    return s_map[id(member)]

                measurer.model = model
                with (
                    patch.dict(os.environ, env),
                    patch.object(search, "_final_selection_measurer", new=measurer),
                    patch.object(base_search_module.time, "sleep") as sleep,
                ):
                    chosen = search.final_rebenchmark_best(a)
                self.assertIs(chosen, members[exp_winner])
                extra_windows = [w for w in measurer.windows if w[0] == "measure"][
                    primary_windows:
                ]
                self.assertEqual(len(extra_windows), exp_burst_windows)
                self.assertEqual(sleep.call_count, exp_burst_windows)
                metrics = search._autotune_metrics.final_selection
                assert metrics is not None
                self.assertIsNone(metrics["second_l2_flush_mode"])
                self.assertIs(metrics["burst_tiebreak"], exp_flag)

    def test_bank_cycle_rested_burst_uses_settled_history_and_respects_budget(
        self,
    ) -> None:
        env = {
            **_SHORTLIST_ALL,
            "HELION_AUTOTUNE_L2_FLUSH": "0",
            "HELION_AUTOTUNE_FINAL_L2_FLUSH": "0",
            "HELION_AUTOTUNE_TARGET_REGIME": "0",
        }
        # 1a. Noisy high first search sample (0.0732) settled downward by
        #     bank-cycle retiming to latest member.perf=0.0703 agrees with
        #     rival's 0.0702 -> skips burst tiebreak.
        a = _member(32, 0.0732)
        a.perfs.extend([0.0702, 0.0703])
        b = _member(64, 0.0702)
        b.perfs.extend([0.0702, 0.0702])
        policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            screen_rep_ms=0,
            warmup_ms=500,
            rep_ms=500,
            tiebreak_rounds=2,
            tie_tolerance=0.01,
        )
        search = _make_search([a, b], policy=policy)
        search._input_bank_count = 4
        sus = {id(a): 0.08008, id(b): 0.08050}
        measurer = _FakeMeasurer(lambda member, _n: sus[id(member)], regime_label="off")
        with (
            patch.dict(os.environ, env),
            patch.object(search, "_final_selection_measurer", new=measurer),
            patch.object(base_search_module.time, "sleep") as sleep,
        ):
            chosen = search.final_rebenchmark_best(a)
        self.assertIs(chosen, a)
        self.assertEqual(sleep.call_count, 0)
        self.assertIs(search._autotune_metrics.final_selection["burst_tiebreak"], False)  # type: ignore[index]

        # 1b. Optimistic low first sample (0.0684) that settled upward to
        #     member.perf=0.0704 diverges from rival's 0.0684 by 2.9% (even
        #     though min(perfs) is 0.0684 for both) -> triggers burst tiebreak
        #     and selects the faster burst rival b.
        a_up = _member(32, 0.0684)
        a_up.perfs.append(0.0704)
        b_up = _member(64, 0.0684)
        b_up.perfs.append(0.0684)
        search_up = _make_search([a_up, b_up], policy=policy)
        search_up._input_bank_count = 4
        sus_up = {id(a_up): 0.08008, id(b_up): 0.08050}
        bst_up = {id(a_up): 0.0704, id(b_up): 0.0684}
        measurer_up = _FakeMeasurer(lambda member, _n: 0.0, regime_label="off")

        def model_up(member: PopulationMember, _window: int) -> float:
            _, _, w_ms, r_ms = measurer_up.windows[-1]
            if (w_ms, r_ms) == (0, 5):
                return bst_up[id(member)]
            return sus_up[id(member)]

        measurer_up.model = model_up
        with (
            patch.dict(os.environ, env),
            patch.object(search_up, "_final_selection_measurer", new=measurer_up),
            patch.object(base_search_module.time, "sleep") as sleep_up,
        ):
            chosen_up = search_up.final_rebenchmark_best(a_up)
        self.assertIs(chosen_up, b_up)
        self.assertEqual(sleep_up.call_count, 4)
        self.assertIs(
            search_up._autotune_metrics.final_selection["burst_tiebreak"],
            True,  # type: ignore[index]
        )

        # 2. Budget sizing counts burst windows (including idle sleep): a 12 s
        #    remaining budget with tiebreak_rounds=100 sheds the burst column
        #    instead of running 200 unbudgeted burst windows.
        a2 = _member(32, 0.0732)
        b2 = _member(64, 0.0702)
        heavy_tb = dataclasses.replace(policy, tiebreak_rounds=100)
        budgeted = _make_search(
            [a2, b2],
            policy=heavy_tb,
            budget_seconds=1000,
            budget_elapsed=988.0,
        )
        budgeted._input_bank_count = 4
        sus2 = {id(a2): 0.08008, id(b2): 0.08050}
        measurer2 = _FakeMeasurer(
            lambda member, _n: sus2[id(member)], regime_label="off"
        )
        with (
            patch.dict(os.environ, env),
            patch.object(budgeted, "_final_selection_measurer", new=measurer2),
            patch.object(base_search_module.time, "sleep") as sleep2,
            self.assertLogs(budgeted.log._logger, level=logging.INFO) as logs2,
        ):
            budgeted.log.level = logging.INFO
            self.assertEqual(
                budgeted._final_selection_sizing_policy().tiebreak_rounds, 100
            )
            chosen2 = budgeted.final_rebenchmark_best(a2)
        self.assertIs(chosen2, a2)
        self.assertEqual(sleep2.call_count, 0)
        self.assertEqual(len(measurer2.measured()), 4)
        self.assertTrue(
            any(
                "Final selection sized to" in line and "no burst tiebreak" in line
                for line in logs2.output
            )
        )

        # 3. Medium budget sheds the expensive screen first while preserving
        #    the cheaper rested burst tie-break.
        members3 = [
            _member(32, 0.0732),
            _member(64, 0.0702),
            _member(96, 0.0790),
            _member(128, 0.0820),
            _member(160, 0.0850),
        ]
        screened_policy = FinalSelectionConfig(
            top_k=2,
            rounds=2,
            thermal_warmup_ms=0,
            screen_warmup_ms=500,
            screen_rep_ms=500,
            warmup_ms=500,
            rep_ms=500,
            tiebreak_rounds=2,
            tie_tolerance=0.01,
        )
        probe = _make_search(members3, policy=screened_policy)
        probe._input_bank_count = 4
        with patch.dict(os.environ, env):
            sizing = probe._final_selection_sizing_policy()
            tb_win = probe._final_selection_tiebreak_window_s(sizing)
            assert tb_win is not None
            with_screen = sizing.estimated_seconds(5, tiebreak_window_s=tb_win)
            no_screen = dataclasses.replace(sizing, screen_rep_ms=0).estimated_seconds(
                5, tiebreak_window_s=tb_win
            )
        self.assertLess(no_screen, with_screen)
        mid_remaining = (no_screen + with_screen) / 2.0
        mid_search = _make_search(
            members3,
            policy=screened_policy,
            budget_seconds=1000,
            budget_elapsed=1000.0 - mid_remaining,
        )
        mid_search._input_bank_count = 4
        sus3 = {
            id(members3[0]): 0.08008,
            id(members3[1]): 0.08050,
            id(members3[2]): 0.08800,
            id(members3[3]): 0.09000,
            id(members3[4]): 0.09200,
        }
        bst3 = {id(members3[0]): 0.0704, id(members3[1]): 0.0684}
        measurer3 = _FakeMeasurer(lambda member, _n: 0.0, regime_label="off")

        def model3(member: PopulationMember, _window: int) -> float:
            _, _, w_ms, r_ms = measurer3.windows[-1]
            if (w_ms, r_ms) == (0, 5):
                return bst3[id(member)]
            return sus3[id(member)]

        measurer3.model = model3
        with (
            patch.dict(os.environ, env),
            patch.object(mid_search, "_final_selection_measurer", new=measurer3),
            patch.object(base_search_module.time, "sleep") as sleep3,
            self.assertLogs(mid_search.log._logger, level=logging.INFO) as logs3,
        ):
            mid_search.log.level = logging.INFO
            chosen3 = mid_search.final_rebenchmark_best(members3[0])
        self.assertIs(chosen3, members3[1])
        self.assertEqual(sleep3.call_count, 4)
        sized_line = next(
            line for line in logs3.output if "Final selection sized to" in line
        )
        self.assertIn("no screen", sized_line)
        self.assertNotIn("no burst tiebreak", sized_line)


@contextlib.contextmanager
def _seed_spread(
    search: PopulationBasedSearch,
    spread: float | None,
    *,
    top_k: int,
    explicit: list[PopulationMember] = (),  # type: ignore[assignment]
    model: Callable[[PopulationMember, int], object] | None = None,
) -> Iterator[_FakeMeasurer]:
    """Run ``search``'s final selection as on a backend whose
    ``final_selection_seed_spread`` is ``spread``, with ``explicit`` pinned
    by name and a shortlist of ``top_k`` ranked configs; the measurer's
    steady windows repeat the search's readings unless ``model`` says
    otherwise."""
    search._explicit_finalist_configs = {member.config for member in explicit}
    measurer = _FakeMeasurer(model or (lambda member, _n: member.perfs[0]))
    with (
        patch.dict(os.environ, {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": str(top_k)}),
        patch.object(search, "_final_selection_measurer", new=measurer),
        patch.object(search, "_final_selection_seed_spread", return_value=spread),
    ):
        yield measurer


@pytest.mark.cpu_only
class TestFinalSelectionSeedCut(TestCase):
    """A backend's cut of the pinned compiler seeds the final selection
    shortlists (``Backend.final_selection_seed_spread``)."""

    def test_a_backends_spread_leaves_far_seeds_out_of_the_shortlist(self) -> None:
        # Eight pinned seeds, read at these multiples of the search's best
        # (a config the search found): the four within 1.25x keep their
        # screen window, the four beyond it get none.
        best, rival = _member(8, 1.00), _member(16, 1.02)
        readings = [1.10, 1.01, 1.60, 1.24, 2.00, 1.20, 3.00, 1.40]
        seeds = [_member(32 * (i + 1), perf) for i, perf in enumerate(readings)]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
        with (
            _seed_spread(search, 1.25, top_k=2) as measurer,
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(best), best)
        # the pinned seeds keep their order, ahead of the ranked configs
        kept = [seeds[0], seeds[1], seeds[3], seeds[5]]
        self.assertEqual(measurer.finalists, [*kept, best, rival])
        cut = {id(seed) for seed in seeds} - {id(seed) for seed in kept}
        self.assertFalse(any(id(member) in cut for member in measurer.measured()))
        # one screen window each for the six shortlisted, in their order
        self.assertEqual(measurer.measured()[:6], [*kept, best, rival])
        (line,) = [line for line in logs.output if "pinned compiler seeds" in line]
        self.assertIn("4 of 8 pinned compiler seeds read beyond 1.25x", line)
        self.assertIn("and are left out", line)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 4)
        self.assertEqual(metrics["seed_spread"], 1.25)
        self.assertEqual(metrics["shortlisted"], 6)

    def test_the_cut_is_recorded_when_no_finalist_is_left(self) -> None:
        # Every window of every finalist fails: the selection has nothing to
        # return, and the record it leaves of the phase still says how its
        # shortlist was cut.
        best, rival = _member(8, 1.00), _member(16, 1.02)
        seeds = [_member(32 * (i + 1), 1.5 + i) for i in range(6)]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
        with (
            _seed_spread(
                search,
                1.25,
                top_k=2,
                model=lambda _member, _n: IsolatedBenchmarkFailure("error"),
            ),
            self.assertRaises(helion.exc.NoConfigFound),
        ):
            search.final_rebenchmark_best(best)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertIsNone(metrics["selected_config_id"])
        self.assertEqual(metrics["shortlisted"], 6)
        self.assertEqual(metrics["seeds_cut"], 2)
        self.assertEqual(metrics["seed_spread"], 1.25)

    def test_without_a_spread_every_pinned_seed_is_shortlisted(self) -> None:
        # The backends that name no spread (every one but CuTe) shortlist as
        # before: each pinned seed, whatever the search read for it, and the
        # record of the phase has no entry for a cut.
        best, rival = _member(8, 1.00), _member(16, 1.02)
        seeds = [_member(32 * (i + 1), 1.5 + i) for i in range(8)]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
        with (
            _seed_spread(search, None, top_k=2) as measurer,
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(best), best)
        self.assertEqual(measurer.finalists, [*seeds, best, rival])
        self.assertFalse(any("pinned compiler seeds" in line for line in logs.output))
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertNotIn("seeds_cut", metrics)
        self.assertNotIn("seed_spread", metrics)
        # (and a search without a config spec's backend asks no backend)
        bare = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
        self.assertIsNone(bare._final_selection_seed_spread())

    def test_the_best_seeds_stay_whatever_they_read(self) -> None:
        # Every seed reads far behind a config the search found: the best
        # four are shortlisted all the same, so the screen still has seeds to
        # pick the best pinned one from, and that one reaches the rounds.
        best, rival = _member(8, 1.00), _member(16, 1.01)
        seeds = [_member(32 * (i + 1), 2.0 + 0.1 * i) for i in range(7)]
        policy = FinalSelectionConfig(top_k=1, rounds=2)
        search = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
        with _seed_spread(search, 1.25, top_k=2) as measurer:
            self.assertIs(search.final_rebenchmark_best(best), best)
        self.assertEqual(
            base_search_module._FINAL_SELECTION_SEED_FLOOR, 4, "the floor the cut keeps"
        )
        self.assertEqual(measurer.finalists, [*seeds[:4], best, rival])
        rounds = [w[1] for w in measurer.windows if w[3] == policy.rep_ms][6:]
        self.assertIn(seeds[0], rounds)
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 3)

    def test_configs_pinned_by_name_keep_their_window(self) -> None:
        # The user's seed configs, a caller's best-available seeds and the
        # autotuning reference config were asked for by name: the cut is of
        # the compiler's seeds, and neither takes one of the places it keeps.
        best, rival = _member(8, 1.00), _member(16, 1.02)
        default, user = _member(24, 2.5), _member(28, 4.0)
        seeds = [_member(32 * (i + 1), 1.5 + 0.1 * i) for i in range(6)]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search(
            [best, rival, default, user, *seeds],
            policy=policy,
            pinned=[default, *seeds, user],
        )
        with _seed_spread(search, 1.25, top_k=2, explicit=[default, user]) as measurer:
            self.assertIs(search.final_rebenchmark_best(best), best)
        self.assertEqual(measurer.finalists, [default, *seeds[:4], user, best, rival])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 2)

    def test_a_seed_the_cut_left_out_still_defends_its_title(self) -> None:
        # The search ended on a seed that a later phase re-timed beyond the
        # spread: it is the incumbent, shortlisted like any incumbent, with
        # its pin (a pinned seed within the tolerance wins the tie).
        rival, other = _member(8, 1.00), _member(16, 1.01)
        seeds = [_member(32 * (i + 1), 1.05 + 0.01 * i) for i in range(5)]
        incumbent = _member(256, 1.40)
        policy = FinalSelectionConfig(top_k=1, rounds=2)
        search = _make_search(
            [rival, other, *seeds, incumbent],
            policy=policy,
            pinned=[*seeds, incumbent],
        )
        steady = {id(incumbent): 0.90}
        with (
            _seed_spread(
                search,
                1.25,
                top_k=2,
                model=lambda member, _n: steady.get(id(member), member.perfs[0]),
            ) as measurer,
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            selected = search.final_rebenchmark_best(incumbent)
        self.assertEqual(measurer.finalists, [*seeds, rival, other, incumbent])
        self.assertIs(selected, incumbent)
        # The record counts the seeds the shortlist ended up without: this
        # one is in it, so none is counted and no cut is logged.
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 0)
        self.assertEqual(metrics["shortlisted"], 8)
        self.assertFalse(any("pinned compiler seeds" in line for line in logs.output))
        (row,) = [row for row in _rows(search) if row["incumbent"]]
        self.assertTrue(row["pinned"])

    def test_the_seed_of_a_defending_default_keeps_its_place(self) -> None:
        # The code a kernel runs without autotuning defends its title in the
        # rounds where the backend asks, which it can only as a finalist: the
        # cut leaves the seed that stands for it in the shortlist, here the
        # seed the search read furthest behind, outside the best four.
        best, rival = _member(8, 1.00), _member(16, 1.01)
        seeds = [_member(32 * (i + 1), 2.0 + 0.1 * i) for i in range(7)]
        default = seeds[6]
        # (a screen window of another length than a round's, to tell the two)
        policy = FinalSelectionConfig(top_k=1, rounds=2, screen_rep_ms=200)
        self.assertNotEqual(policy.screen_rep_ms, policy.rep_ms)

        def selection(defends: bool) -> tuple[_FakeMeasurer, PopulationBasedSearch]:
            search = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
            if defends:
                # what ``_prepare`` resolves on a backend that asks
                search._defending_default = default.config
            with _seed_spread(search, 1.25, top_k=2) as measurer:
                self.assertIs(search.final_rebenchmark_best(best), best)
            return measurer, search

        measurer, search = selection(defends=True)
        self.assertEqual(measurer.finalists, [*seeds[:4], default, best, rival])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 2)
        # ... and runs the rounds as the defender, whatever its screen reading
        rounds = [w[1] for w in measurer.windows if w[3] == policy.rep_ms]
        self.assertIn(default, rounds)
        (row,) = [row for row in _rows(search) if row.get("defending_default")]
        self.assertEqual(row["config_id"], canonical_config_id(default.config))
        # Without a default that defends, the same seed is cut like any other.
        measurer, search = selection(defends=False)
        self.assertEqual(measurer.finalists, [*seeds[:4], best, rival])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 3)

    def test_a_seed_on_an_event_reading_keeps_its_place(self) -> None:
        # The search moved to another timer, and two seeds of the initial
        # population beyond that timer's reach kept their CUDA-event
        # readings, which hold the launch's time on the host: 400 and 900
        # beside a best of 1.00 on the search's timer. The cut compares
        # readings of one timer, so both keep their place and take their
        # first reading there in the screen window, where the one whose
        # launch is all host time reads 0.90 and wins. The seeds that the
        # search's timer read beyond the spread are left out as before.
        best, rival = _member(8, 1.00), _member(16, 1.02)
        readings = [1.10, 1.01, 1.60, 1.24, 400.0, 1.20, 900.0, 1.40]
        seeds = [_member(32 * (i + 1), perf) for i, perf in enumerate(readings)]
        host_bound, slow = seeds[4], seeds[6]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search([best, rival, *seeds], policy=policy, pinned=seeds)
        for seed in (host_bound, slow):
            seed.event_readings_kept = len(seed.perfs)
        self.assertTrue(search._reads_by_events_alone(host_bound))
        self.assertFalse(search._reads_by_events_alone(seeds[2]))
        steady = {id(host_bound): 0.90}
        with (
            _seed_spread(
                search,
                1.25,
                top_k=2,
                model=lambda member, _n: steady.get(id(member), member.perfs[0]),
            ) as measurer,
            self.assertLogs(search.log._logger, level=logging.INFO) as logs,
        ):
            search.log.level = logging.INFO
            self.assertIs(search.final_rebenchmark_best(best), host_bound)
        kept = [seeds[0], seeds[1], seeds[3], host_bound, seeds[5], slow]
        self.assertEqual(measurer.finalists, [*kept, best, rival])
        lines = [line for line in logs.output if "pinned compiler seeds" in line]
        self.assertEqual(len(lines), 2)
        self.assertIn("2 of 8 pinned compiler seeds read beyond 1.25x", lines[0])
        self.assertIn(
            "2 of 8 pinned compiler seeds kept a CUDA-event reading", lines[1]
        )
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 2)
        self.assertEqual(metrics["shortlisted"], 8)

    def test_a_seed_read_on_the_searchs_timer_since_is_cut_by_that_reading(
        self,
    ) -> None:
        # A member that kept its event readings and has since taken a
        # reading on the search's timer is compared by it like any seed. A
        # re-timing that failed (an infinite reading) is no such reading.
        readings = [1.10, 1.01, 1.20, 1.24, 400.0, 500.0]
        seeds = [_member(32 * (i + 1), perf) for i, perf in enumerate(readings)]
        read_since, failed_since = seeds[4], seeds[5]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search(seeds, policy=policy, pinned=seeds)
        for seed in (read_since, failed_since):
            seed.event_readings_kept = len(seed.perfs)
        read_since.perfs.append(1.60)
        failed_since.perfs.append(float("inf"))
        self.assertFalse(search._reads_by_events_alone(read_since))
        self.assertTrue(search._reads_by_events_alone(failed_since))
        search._explicit_finalist_configs = set()
        with patch.object(search, "_final_selection_seed_spread", return_value=1.25):
            pinned, cut, count = search._shortlisted_pinned(seeds, 1.00)
        self.assertEqual(cut, [read_since])
        self.assertEqual(pinned, [*seeds[:4], failed_since])
        self.assertEqual(count, 6)

    def test_another_member_with_such_a_seeds_config_is_cut_by_its_own_reading(
        self,
    ) -> None:
        # The mark belongs to a member, not to its config. A new member
        # shares the config of a seed that kept its event reading and holds
        # one reading of its own, on the search's timer: the mark is the
        # kept member's, and a snapshot of that member carries it, so the
        # new member is compared by its reading like any seed.
        readings = [1.10, 1.01, 1.20, 1.24, 400.0]
        seeds = [_member(32 * (i + 1), perf) for i, perf in enumerate(readings)]
        kept = seeds[4]
        kept.event_readings_kept = len(kept.perfs)
        again = _member(32 * 5, 1.60)
        self.assertEqual(again.config, kept.config)
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search(seeds, policy=policy, pinned=seeds)
        snapshots: dict[helion.Config, PopulationMember] = {}
        search._record_best_member_for_config(snapshots, kept.config, kept)
        (snapshot,) = snapshots.values()
        self.assertIsNot(snapshot, kept)
        self.assertTrue(search._reads_by_events_alone(snapshot))
        self.assertTrue(search._reads_by_events_alone(kept))
        self.assertFalse(search._reads_by_events_alone(again))
        search._explicit_finalist_configs = set()
        with patch.object(search, "_final_selection_seed_spread", return_value=1.25):
            pinned, cut, count = search._shortlisted_pinned([*seeds[:4], again], 1.00)
        self.assertEqual(cut, [again])
        self.assertEqual(pinned, seeds[:4])
        self.assertEqual(count, 5)

    def test_a_shortlist_too_short_to_screen_reads_such_a_seed_in_its_rounds(
        self,
    ) -> None:
        # Three configs are shortlisted where the ranking keeps two: too few
        # for a screen, so the ranking is by the search's readings, in which
        # the seed still on its event reading (400: a launch that is all
        # host time) stands last and is not the best pinned seed. That
        # reading is none the ranking can use, so the rounds take the seed
        # as well: they read it at 0.90 beside the others and it wins.
        # A plan whose screen a budget shed keeps to its ranking, as its
        # finalists are all the budget has.
        for screen_rep_ms, expected in ((500, "seed"), (0, "best")):
            with self.subTest(screen_rep_ms=screen_rep_ms):
                best = _member(8, 1.00)
                ahead, host_bound = _member(32, 1.01), _member(64, 400.0)
                host_bound.event_readings_kept = len(host_bound.perfs)
                policy = FinalSelectionConfig(
                    top_k=2, rounds=2, screen_rep_ms=screen_rep_ms
                )
                search = _make_search(
                    [best, ahead, host_bound],
                    policy=policy,
                    pinned=[ahead, host_bound],
                )
                with (
                    _seed_spread(
                        search,
                        1.25,
                        top_k=2,
                        model=lambda member, _n: (
                            0.90 if member.event_readings_kept else member.perfs[0]
                        ),
                    ) as measurer,
                    self.assertLogs(search.log._logger, level=logging.INFO) as logs,
                ):
                    search.log.level = logging.INFO
                    selected = search.final_rebenchmark_best(best)
                self.assertEqual(len(measurer.finalists), 3)
                self.assertFalse(policy.screens(len(measurer.finalists)))
                (line,) = [
                    line for line in logs.output if "kept a CUDA-event reading" in line
                ]
                if expected == "seed":
                    self.assertIs(selected, host_bound)
                    self.assertIn(host_bound, measurer.measured())
                    self.assertIn(
                        "a shortlist this short is not screened, and the rounds "
                        "read them.",
                        line,
                    )
                else:
                    self.assertIs(selected, best)
                    self.assertNotIn(host_bound, measurer.measured())
                    self.assertIn("this selection runs without a screen", line)

    def test_a_short_shortlist_reads_any_finalist_on_an_event_reading(self) -> None:
        # The rule of the rounds is not the seeds' alone: every ranked
        # finalist that still holds a CUDA-event reading runs the rounds of
        # a shortlist that is too short to screen, pinned or not, on a
        # backend that cuts its seeds and on one that does not. Here the
        # search's own ranking shortlists a member of the initial population
        # that kept its event reading (400: the second of the two configs
        # the search holds beside its pinned seed). The ranking of the
        # rounds puts it last, behind the best config and the seed, and the
        # rounds take it all the same, one config more than the ranking
        # gave them: they read it at 0.90 and it wins.
        for spread in (1.25, None):
            with self.subTest(spread=spread):
                best = _member(8, 1.00)
                seed, host_bound = _member(32, 1.01), _member(64, 400.0)
                host_bound.event_readings_kept = len(host_bound.perfs)
                policy = FinalSelectionConfig(top_k=2, rounds=2)
                search = _make_search(
                    [best, seed, host_bound], policy=policy, pinned=[seed]
                )
                with _seed_spread(
                    search,
                    spread,
                    top_k=2,
                    model=lambda member, _n: (
                        0.90 if member.event_readings_kept else member.perfs[0]
                    ),
                ) as measurer:
                    selected = search.final_rebenchmark_best(best)
                self.assertEqual(measurer.finalists, [seed, best, host_bound])
                self.assertFalse(policy.screens(len(measurer.finalists)))
                self.assertIn(host_bound, measurer.measured())
                self.assertIs(selected, host_bound)

    def test_a_seed_the_cut_left_out_can_stand_for_its_family(self) -> None:
        # The family quota keeps the best config of a body the cuts dropped,
        # within its own spread of the best reading: a seed the backend's
        # cut left out is such a config, like one ranked below the top k.
        best = _family_member(8, "a", 1.00)
        rival = _family_member(16, "a", 1.02)
        seeds = [_family_member(32 * (i + 1), "a", 1.03 + 0.01 * i) for i in range(4)]
        other_body = _family_member(512, "b", 1.20)
        far_body = _family_member(1024, "c", 1.60)
        policy = FinalSelectionConfig(top_k=2, rounds=2, family_spread=1.25)
        search = _family_search(
            [best, rival, *seeds, other_body, far_body],
            policy=policy,
            pinned=[*seeds, other_body, far_body],
        )
        with _seed_spread(search, 1.1, top_k=2) as measurer:
            self.assertIs(search.final_rebenchmark_best(best), best)
        # ``other_body`` reads beyond the backend's 1.1x and within the
        # quota's 1.25x; ``far_body`` beyond both, and it alone is counted
        # as left out. (With CuTe's spread, which equals the quota's, no
        # seed beyond the one is within the other.)
        self.assertEqual(measurer.finalists, [*seeds, best, rival, other_body])
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None
        self.assertEqual(metrics["seeds_cut"], 1)

    def test_a_pin_that_passes_to_the_selected_config_keeps_what_it_was(self) -> None:
        # The search's best is another config of a pinned kernel and stands
        # for it in the final selection: the pin it takes over is the
        # compiler's where the pinned config was the compiler's seed, and by
        # name where that one was asked for by name.
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                kernel, rival = _member(32, 1.0), _member(64, 1.1)
                minimized = _member(256, 1.0)
                minimized.fn = kernel.fn
                policy = FinalSelectionConfig(top_k=4, rounds=1, screen_rep_ms=0)
                search = _make_search([kernel, rival], policy=policy, pinned=[kernel])
                search.config_spec.backend = SimpleNamespace(
                    default_final_selection_regime=lambda: None,
                    collapses_generated_source_aliases=lambda config_spec: True,
                )
                search.benchmark_provider.settles_source_aliases = lambda: True
                search._kernels = {}
                with _seed_spread(
                    search, None, top_k=4, explicit=[kernel] if explicit else []
                ):
                    search.final_rebenchmark_best(minimized)
                self.assertIn(minimized.config, search._pinned_finalist_configs)
                self.assertEqual(
                    minimized.config in search._explicit_finalist_configs, explicit
                )

    def test_only_the_cute_backend_names_a_spread(self) -> None:
        # Triton and the other backends shortlist every pinned seed, as they
        # did: only CuTe, whose heuristics plant 50 to 170 seeds for a
        # tcgen05 kernel, overrides the hook.
        default = Backend.final_selection_seed_spread
        for name in list_backends():
            hook = get_backend_class(name).final_selection_seed_spread
            self.assertEqual(hook is not default, name == "cute", name)
        self.assertIsNone(get_backend("triton").final_selection_seed_spread())
        self.assertEqual(get_backend("cute").final_selection_seed_spread(), 1.25)

    def test_the_cache_key_names_the_cut(self) -> None:
        # The cut decides which finalists are timed, so the key of a cached
        # search result carries the spread and the floor where the backend
        # names a spread, and is what it was on every other backend.
        members = [_member(8, 1.00), _member(16, 1.02)]
        policy = FinalSelectionConfig(top_k=2, rounds=2)
        search = _make_search(members, policy=policy, pinned=members[:1])
        with patch.object(search, "_final_selection_seed_spread", return_value=None):
            plain = search._final_rebenchmark_cache_policy()
        with patch.object(search, "_final_selection_seed_spread", return_value=1.25):
            cut = search._final_rebenchmark_cache_policy()
        self.assertNotIn("seed_cut", plain)
        self.assertEqual(cut, {**plain, "seed_cut": {"spread": 1.25, "floor": 4}})

    def test_a_pin_says_whether_it_was_made_for_a_compiler_seed(self) -> None:
        # The populations pin the user's seed configs and the autotuning
        # reference config by name and the compiler's seeds as the
        # compiler's, also where a compiler seed names the config a user
        # seed or the reference does.
        values = ("a", "b", "c", "d", "e")
        for strategy in InitialPopulationStrategy:
            with (
                self.subTest(strategy=strategy),
                cpu_target(),
                metal_gpu_cores(_get_backend()),
            ):
                backend = get_backend(_get_backend())
                spec = ConfigSpec(
                    backend=backend,
                    target_device_capability=(10, 0),
                    user_defined_tunables={"selected": EnumFragment(values)},
                )
                spec.compiler_seed_configs = [
                    helion.Config(selected=value) for value in ("b", "c", "d", "a")
                ]
                settings = helion.Settings(
                    backend=backend.name,
                    autotune_log_level=0,
                    autotune_log_details=False,
                    autotune_log_search_space=False,
                    autotune_seed_configs=[helion.Config(selected="d")],
                )
                kernel = SimpleNamespace(
                    settings=settings,
                    config_spec=spec,
                    env=SimpleNamespace(process_group_name=None),
                )
                search = PatternSearch(
                    cast("_AutotunableKernel", kernel),
                    (),
                    initial_population=4,
                    copies=1,
                    initial_population_strategy=strategy,
                )
                search._find_similar_cached_configs = (  # type: ignore[method-assign]
                    lambda *args, **kwargs: []
                )
                search._generate_initial_population_flat()

                def selected(configs: object) -> list[str]:
                    return sorted(config["selected"] for config in configs)  # type: ignore[attr-defined]

                self.assertEqual(
                    selected(search._pinned_finalist_configs), ["a", "b", "c", "d"]
                )
                self.assertEqual(
                    selected(search._explicit_finalist_configs), ["a", "d"]
                )
                # A pin whose caller does not say what it is for holds the
                # config whatever the search reads for it, as every pin did;
                # one made for a compiler seed adds nothing to that.
                search.pin_finalist_config(helion.Config(selected="e"))
                search.pin_finalist_config(
                    helion.Config(selected="b"), compiler_seed=True
                )
                self.assertEqual(
                    selected(search._explicit_finalist_configs), ["a", "d", "e"]
                )

    def test_an_override_without_the_keyword_takes_the_pins_made_by_name(self) -> None:
        # ``pin_finalist_config`` gained the keyword. A subclass that
        # overrides the method as it was takes the pins made by name without
        # it; only a pin made for a compiler seed names the keyword.
        pinned: list[helion.Config] = []

        class Older(PopulationBasedSearch):
            def pin_finalist_config(self, config: helion.Config) -> None:  # type: ignore[override]
                pinned.append(config)

        search = object.__new__(Older)
        configs = [helion.Config(num_warps=2), helion.Config(num_warps=4)]
        search.pin_finalist_configs(configs)
        self.assertEqual(pinned, configs)
        with self.assertRaises(TypeError):
            search.pin_finalist_configs(configs, compiler_seed=True)

    def test_a_callers_seed_that_does_not_transfer_is_left_out(self) -> None:
        # A caller's best-available seed that does not transfer (two block
        # sizes for a kernel of one) is logged and left out, as it always
        # was, and leaves no pin; the one beside it is pinned by name.
        with cpu_target():
            backend = get_backend(_get_backend())
            spec = ConfigSpec(backend=backend, target_device_capability=(10, 0))
            spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=128))
            settings = helion.Settings(
                backend=backend.name,
                autotune_log_level=0,
                autotune_log_details=False,
                autotune_log_search_space=False,
            )
            kernel = SimpleNamespace(
                settings=settings,
                config_spec=spec,
                env=SimpleNamespace(process_group_name=None),
            )
            search = PatternSearch(
                cast("_AutotunableKernel", kernel),
                (),
                initial_population=4,
                copies=1,
                initial_population_strategy=(
                    InitialPopulationStrategy.FROM_BEST_AVAILABLE
                ),
            )
            search._find_similar_cached_configs = (  # type: ignore[method-assign]
                lambda *args, **kwargs: []
            )
            rejected = helion.Config(block_sizes=[8, 8])
            with self.assertRaises(AssertionError):
                search.config_gen.flatten(rejected)
            search.set_best_available_seed_configs(
                [rejected, helion.Config(block_sizes=[16])]
            )
            population = search._generate_initial_population_flat()
            sizes = [
                search.config_gen.unflatten(flat).block_sizes[0] for flat in population
            ]
            self.assertIn(16, sizes)
            default = search.config_gen.unflatten(search.config_gen.default_flat())
            self.assertEqual(
                sorted(
                    config.block_sizes for config in search._explicit_finalist_configs
                ),
                sorted([[16], default.block_sizes]),
            )


class TestPrivateKernelArgs(TestCase):
    def test_private_slots_own_distinct_storage_and_keep_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "args.pt")
            base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            view = base[:, 1:3]
            torch.save((base, view, 7, "x"), path)
            slot0 = load_private_kernel_args(path, 0)
            slot1 = load_private_kernel_args(path, 1)
            self.assertIs(load_private_kernel_args(path, 0), slot0)
            base0, view0, seven, text = slot0
            base1, view1, _, _ = slot1
            assert isinstance(base0, torch.Tensor)
            assert isinstance(view0, torch.Tensor)
            assert isinstance(base1, torch.Tensor)
            assert isinstance(view1, torch.Tensor)
            self.assertEqual(seven, 7)
            self.assertEqual(text, "x")
            torch.testing.assert_close(base0, base)
            torch.testing.assert_close(base1, base)
            self.assertNotEqual(base0.data_ptr(), base1.data_ptr())
            self.assertNotEqual(base0.data_ptr(), base.data_ptr())
            # the view still aliases its base inside the slot
            self.assertEqual(
                view0.untyped_storage().data_ptr(), base0.untyped_storage().data_ptr()
            )
            self.assertEqual(view0.stride(), view.stride())
            self.assertEqual(view0.storage_offset(), view.storage_offset())
            base0.fill_(1.0)
            self.assertTrue(bool((view0 == 1.0).all()))
            self.assertFalse(bool((base1 == 1.0).all()))
            release_private_kernel_args()

    def test_release_empties_the_private_slot_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "args.pt")
            torch.save((torch.zeros(4),), path)
            release_private_kernel_args()
            slot0 = load_private_kernel_args(path, 0)
            load_private_kernel_args(path, 1)
            self.assertEqual(load_private_kernel_args.cache_info().currsize, 2)
            release_private_kernel_args()
            self.assertEqual(load_private_kernel_args.cache_info().currsize, 0)
            self.assertIsNot(load_private_kernel_args(path, 0), slot0)
            release_private_kernel_args()

    def test_worker_measurer_releases_private_copies_on_exit(self) -> None:
        provider = Mock()
        with _WorkerFinalSelectionMeasurer(
            provider, [lambda: None], private_copies=True, timeout_s=1.0
        ) as measurer:
            self.assertEqual(measurer.slots, [0])
        provider.release_private_argument_copies.assert_called_once_with()

        provider = Mock()
        with _WorkerFinalSelectionMeasurer(
            provider, [lambda: None], private_copies=False, timeout_s=1.0
        ) as measurer:
            self.assertEqual(measurer.slots, [None])
        provider.release_private_argument_copies.assert_not_called()

        # a worker that raised on the way out is not asked to release
        provider = Mock()
        with (
            self.assertRaises(BenchmarkWorkerUnkillable),
            _WorkerFinalSelectionMeasurer(
                provider, [lambda: None], private_copies=True, timeout_s=1.0
            ),
        ):
            raise BenchmarkWorkerUnkillable("worker remained alive")
        provider.release_private_argument_copies.assert_not_called()

    def test_provider_release_runs_the_job_in_a_live_worker(self) -> None:
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = Settings(autotune_benchmark_timeout=30)
        provider._benchmark_worker = None
        provider.release_private_argument_copies()
        worker = Mock()
        worker.alive.return_value = False
        provider._benchmark_worker = worker
        provider.release_private_argument_copies()
        worker.run.assert_not_called()
        worker.alive.return_value = True
        provider.release_private_argument_copies()
        worker.run.assert_called_once_with(release_private_kernel_args, timeout=30.0)
        # Best-effort: the selection is complete, so a worker that times out
        # or dies on the release (its copies die with it), or a release job
        # that raises in the worker (a sticky CUDA error from a finalist,
        # surfaced by the cache release), is logged rather than failing the
        # autotune; an unkillable worker still raises.
        provider.log = Mock()
        errors = (
            BenchmarkTimeout("benchmark timeout after 30.0s"),
            BenchmarkWorkerDied("worker pipe closed before sending result"),
            BenchmarkSubprocessError("worker raised unpickleable error"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            torch.AcceleratorError("CUDA error: unspecified launch failure"),
        )
        for error in errors:
            worker.run.side_effect = error
            provider.release_private_argument_copies()
            self.assertIn(str(error), str(provider.log.warning.call_args.args[0]))
        self.assertEqual(provider.log.warning.call_count, len(errors))
        worker.run.side_effect = BenchmarkWorkerUnkillable("worker remained alive")
        with self.assertRaises(BenchmarkWorkerUnkillable):
            provider.release_private_argument_copies()
        # a programming error in the job is not a release failure
        worker.run.side_effect = TypeError("release_private_kernel_args() takes")
        with self.assertRaises(TypeError):
            provider.release_private_argument_copies()
        self.assertEqual(provider.log.warning.call_count, len(errors))

    def test_benchmark_job_slot_is_a_trailing_optional_field(self) -> None:
        job = BenchmarkJob(object(), "args.pt", 2, 3, True, 7, False)  # type: ignore[arg-type]
        self.assertIsNone(job.args_slot)
        self.assertEqual(job.fixed_repetitions, 7)
        job = BenchmarkJob(object(), "args.pt", args_slot=3)  # type: ignore[arg-type]
        self.assertEqual(job.args_slot, 3)

    def test_worker_measurer_names_the_regime_of_every_window(self) -> None:
        provider = Mock()
        provider.benchmark_isolated.return_value = [0.5]
        fn = lambda: None  # noqa: E731
        with _WorkerFinalSelectionMeasurer(
            provider, [fn], private_copies=False, timeout_s=1.0, l2_flush_mode="replay"
        ) as measurer:
            self.assertEqual(measurer.warm(0, 100), 0.5)
            self.assertEqual(measurer.measure(0, 3, 4), 0.5)
        calls = provider.benchmark_isolated.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1].kwargs,
            {
                "warmup": 3,
                "rep": 4,
                "desc": "Final selection",
                "args_slots": [None],
                "timeout": 1.0,
                "l2_flush_mode": "replay",
            },
        )
        self.assertEqual(calls[0].kwargs["l2_flush_mode"], "replay")

    @pytest.mark.cpu_only
    def test_worker_measurer_asks_every_shared_window_to_release_the_pins(
        self,
    ) -> None:
        provider = Mock()
        provider.benchmark_isolated.return_value = [0.5]
        fn = lambda: None  # noqa: E731
        with _WorkerFinalSelectionMeasurer(
            provider,
            [fn, fn],
            private_copies=False,
            timeout_s=1.0,
            l2_flush_mode="kernel",
            release_l2_pins=True,
        ) as measurer:
            self.assertEqual(measurer.warm(1, 100), 0.5)
            self.assertEqual(measurer.measure(1, 3, 4), 0.5)
            self.assertEqual(measurer.measure(0, 3, 4, l2_flush_mode="call"), 0.5)
        for call_ in provider.benchmark_isolated.call_args_list:
            self.assertEqual(call_.kwargs["args_slots"], [None])
            self.assertIs(call_.kwargs["release_l2_pins"], True)
        provider.release_private_argument_copies.assert_not_called()
        # a finalist's own copy holds no rival's lines
        with self.assertRaises(AssertionError):
            _WorkerFinalSelectionMeasurer(
                provider, [fn], private_copies=True, timeout_s=1.0, release_l2_pins=True
            )

    @pytest.mark.cpu_only
    def test_benchmark_job_releases_the_pins_where_its_timer_can(self) -> None:
        """A job asked to release the pinned lines names that to the event
        and trace timer; the wall-clock timer, which does not know them, and
        a job that is not asked are called as before."""
        seen: list[tuple[str, dict[str, object]]] = []

        def fake(name: str) -> Callable[..., float]:
            def bench(fn: Callable[[], object], **kwargs: object) -> float:
                seen.append((name, kwargs))
                return 1.5

            return bench

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn_for_worker",
                return_value=lambda *args: args,
            ),
            patch("helion.autotuner.benchmark_job._unload_compiled_fn"),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=("shared",),
            ),
            patch("helion.autotuner.benchmark_job.do_bench", side_effect=fake("event")),
            patch(
                "helion.autotuner.benchmark_job.do_bench_generic",
                side_effect=fake("wall"),
            ),
            patch(
                "helion.autotuner.benchmark_job.kernel_timer_unready_reason",
                return_value=None,
            ),
        ):
            job = functools.partial(BenchmarkJob, object(), "args.pt")  # type: ignore[arg-type]
            for kwargs in (
                {"l2_flush_mode": "call", "release_l2_pins": True},
                {"l2_flush_mode": "kernel", "release_l2_pins": True},
                {"use_wall_clock": True, "release_l2_pins": True},
                {"l2_flush_mode": "call"},
            ):
                self.assertEqual(job(**kwargs)(), 1.5, kwargs)
        self.assertEqual(
            [name for name, _ in seen], ["event", "event", "wall", "event"]
        )
        self.assertEqual(
            [kwargs.get("release_l2_pins") for _, kwargs in seen],
            [True, True, None, None],
        )

    @pytest.mark.cpu_only
    def test_provider_names_the_release_to_the_job_only_where_asked(self) -> None:
        captured: list[BenchmarkJob] = []
        provider = object.__new__(LocalBenchmarkProvider)
        provider._input_bank_count = 1
        provider._precompile_args_path = "unused"
        provider._subprocess_wrapper_unloadable = False
        provider._isolated_timings_budgeted = False
        provider._benchmark_worker = None
        provider._prelude_path = None
        provider.trace_search_candidates = False
        provider.worker_profiled = False
        provider.mutated_arg_indices = []
        provider.settings = Settings()
        provider._subprocess_benchmark_enabled = lambda: True
        provider._subprocess_benchmark_uses_wall_clock = lambda: False
        provider._probe_long_kernel = lambda: False
        provider._worker_compile_timeout = lambda: 30
        provider._get_benchmark_worker = lambda: SimpleNamespace(
            run=lambda job, **kwargs: captured.append(job) or 4.0
        )
        fn = lambda: None  # noqa: E731
        with patch(
            "helion.autotuner.benchmark_provider._serialize_compiled_fn",
            return_value=None,
        ):
            for asked in ({"release_l2_pins": True}, {}):
                self.assertEqual(
                    provider.benchmark_isolated(
                        [fn], warmup=1, rep=50, l2_flush_mode="kernel", **asked
                    ),
                    [4.0],
                )
        self.assertEqual([job.release_l2_pins for job in captured], [True, False])
        self.assertEqual([job.args_slot for job in captured], [None, None])

    def test_benchmark_job_times_in_the_regime_it_names(self) -> None:
        seen: list[dict[str, object]] = []

        def fake_bench(fn: Callable[[], object], **kwargs: object) -> float:
            seen.append(kwargs)
            return 1.5

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn_for_worker",
                return_value=lambda *args: args,
            ),
            patch("helion.autotuner.benchmark_job._unload_compiled_fn"),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=("shared",),
            ),
            patch("helion.autotuner.benchmark_job.do_bench", side_effect=fake_bench),
        ):
            self.assertEqual(BenchmarkJob(object(), "args.pt")(), 1.5)  # type: ignore[arg-type]
            self.assertEqual(
                BenchmarkJob(object(), "args.pt", l2_flush_mode="replay")(),  # type: ignore[arg-type]
                1.5,
            )
        # the search's jobs keep the worker's HELION_AUTOTUNE_L2_FLUSH regime
        self.assertIsNone(seen[0]["l2_flush_mode"])
        self.assertEqual(seen[1]["l2_flush_mode"], "replay")

    @pytest.mark.cpu_only
    def test_benchmark_job_reads_a_call_window_by_its_central_mean(self) -> None:
        """A job asked for the central mean reads every sample of a per-call
        flushed, event-timed window; a window in another regime, a traced
        one and a wall-clock one keep their median, as does every job that
        is not asked."""
        samples = [0.0815] * 30 + [0.0824] * 10 + [0.5, -0.01]
        seen: list[dict[str, object]] = []

        def fake_bench(fn: Callable[[], object], **kwargs: object) -> object:
            seen.append(kwargs)
            return list(samples) if kwargs["return_mode"] == "all" else 1.5

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn_for_worker",
                return_value=lambda *args: args,
            ),
            patch("helion.autotuner.benchmark_job._unload_compiled_fn"),
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=("shared",),
            ),
            patch("helion.autotuner.benchmark_job.do_bench", side_effect=fake_bench),
            patch(
                "helion.autotuner.benchmark_job.do_bench_generic",
                side_effect=fake_bench,
            ),
            patch(
                "helion.autotuner.benchmark_job.kernel_timer_unready_reason",
                return_value=None,
            ),
            patch.dict(os.environ, {}),
        ):
            _clear_regime_envs()
            job = functools.partial(BenchmarkJob, object(), "args.pt")  # type: ignore[arg-type]
            # the swamped sample (-0.01) and the stalled one (0.5) are left
            # out, then a tenth of the samples at each end
            central = statistics.fmean(sorted(samples[:40])[4:-4])
            self.assertAlmostEqual(
                job(l2_flush_mode="call", central_mean=True)(), central
            )
            # (a job that names no regime runs in the worker's, per call)
            self.assertAlmostEqual(job(central_mean=True)(), central)
            for kwargs in (
                {"l2_flush_mode": "call"},
                {"l2_flush_mode": "replay", "central_mean": True},
                {"l2_flush_mode": "kernel", "central_mean": True},
                {"use_wall_clock": True, "central_mean": True},
                {"trace_kernel_durations": True, "central_mean": True},
            ):
                self.assertEqual(job(**kwargs)(), 1.5, kwargs)
        self.assertEqual(
            [kwargs["return_mode"] for kwargs in seen], ["all"] * 2 + ["median"] * 5
        )

    def test_benchmark_job_reads_the_private_slot(self) -> None:
        seen: dict[str, object] = {}

        def fake_bench(fn: Callable[[], object], **kwargs: object) -> float:
            seen["args"] = fn()
            return 1.5

        with (
            patch(
                "helion.autotuner.benchmark_job._load_compiled_fn_for_worker",
                return_value=lambda *args: args,
            ),
            patch("helion.autotuner.benchmark_job._unload_compiled_fn"),
            patch(
                "helion.autotuner.benchmark_job.load_private_kernel_args",
                return_value=("private", 2),
            ) as private,
            patch(
                "helion.autotuner.benchmark_job.load_trusted_kernel_args",
                return_value=("shared",),
            ) as shared,
            patch("helion.autotuner.benchmark_job.do_bench", side_effect=fake_bench),
        ):
            job = BenchmarkJob(object(), "args.pt", args_slot=2)  # type: ignore[arg-type]
            self.assertEqual(job(), 1.5)
        private.assert_called_once_with("args.pt", 2)
        shared.assert_not_called()
        self.assertEqual(seen["args"], ("private", 2))


if __name__ == "__main__":
    unittest.main()


@helion.kernel(autotune_effort="full", static_shapes=True)
def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(a)
    for tile in hl.tile(out.size()):
        out[tile] = a[tile] + b[tile]
    return out


@onlyOn(["cuda", "rocm", "xpu"])
@onlyBackends(["triton"])
class TestFinalSelectionOnDevice(TestCase):
    """test/conftest.py keeps every other test on the single-pass verification
    (``HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0``); this smoke test runs the
    real full-effort selection on the device, in the benchmark worker.

    Triton only: a directly constructed search over a CuTe kernel fails in the
    fork precompile path before any config is timed (``_prepare_precompiler_for_fork``
    hands the CuTe host function a launcher stub that ends up as the logger:
    ``'function' object has no attribute 'debug'``), on this branch and on dev
    alike; the selection itself is backend independent and the CPU tests cover
    it."""

    @pytest.mark.slow
    @skipIfRefEager("compiles and times configs on the device")
    def test_full_effort_selection_runs(self) -> None:
        args = (
            torch.randn([64, 64], device=DEVICE),
            torch.randn([64, 64], device=DEVICE),
        )
        bound = _add.bind(args)
        env = {
            "HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS": "2",
            "HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "2",
        }
        with patch.dict(os.environ, env):
            search = PatternSearch(
                bound, args, initial_population=3, max_generations=1, copies=1
            )
            policy = search.final_selection
            assert policy is not None
            self.assertEqual(policy.rounds, 2)
            best = search.autotune()
        metrics = search._autotune_metrics.final_selection
        assert metrics is not None, "the final selection did not run"
        self.assertEqual(cast("dict[str, object]", metrics["policy"])["rounds"], 2)
        self.assertGreaterEqual(cast("int", metrics["finalists"]), 2)
        self.assertEqual(metrics["selected_config_id"], canonical_config_id(best))
        rows = cast("list[dict[str, object]]", metrics["rows"])
        selected = [
            row for row in rows if row["config_id"] == metrics["selected_config_id"]
        ]
        self.assertEqual(len(selected), 1)
        self.assertIsNone(selected[0]["disqualified"])
        self.assertEqual(len(cast("list[float]", selected[0]["rounds_ms"])), 2)
        # ``search.best`` ranks the population by its search-window timings,
        # which may still favour a member the harness-grade selection re-ranked
        # below the pick; the selection's member is what autotune returned.
        selected_member = search._selected_member
        assert selected_member is not None
        self.assertEqual(selected_member.config, best)
        fn = bound.compile_config(best)
        torch.testing.assert_close(fn(*args), args[0] + args[1])
