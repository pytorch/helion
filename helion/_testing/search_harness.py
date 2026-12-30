"""What the autotuner tests build, prepare and feed searches with, without a
compile: a stand-in kernel, a search prepared without its accuracy baseline,
the configs an LLM-guided search parses from a reply, and an LLM-guided
search that runs on scripted replies and readings."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import Mock
from unittest.mock import patch

from ..autotuner.base_search import BaseSearch
from ..autotuner.base_search import BenchmarkResult
from ..autotuner.benchmark_provider import LocalBenchmarkProvider
from ..autotuner.llm.configs import parse_response_configs
from ..autotuner.llm_search import LLMGuidedSearch
from ..autotuner.search_surface import BackendSearchSurface
from ..runtime.config import Config
from . import DEVICE

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterator
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from ..autotuner.base_search import PopulationMember
    from ..autotuner.base_search import _AutotunableKernel
    from ..autotuner.config_spec import ConfigSpec
    from ..autotuner.logger import AutotuningLogger
    from ..runtime.settings import Settings


def mock_kernel(settings: Settings, **attrs: object) -> SimpleNamespace:
    """A stand-in for a bound kernel with what building a search and its
    benchmark provider reads: a config spec whose default config is
    ``block_sizes=[1]``, without a promoted compiler default, on a backend
    that precompiles and finds every config viable, and an environment on
    ``DEVICE`` outside any process group.
    ``attrs`` adds or replaces kernel attributes, such as the
    ``compile_config`` of a search that compiles configs."""
    config_spec = SimpleNamespace(
        default_config=lambda: Config(block_sizes=[1]),
        search_surface=BackendSearchSurface(),
        cute_flash_search_enabled=False,
        compiler_seed_timeout_retry_repetitions=None,
        compiler_default_config=None,
        autotuner_lead_seeds=[],
        create_config_generation=lambda **kwargs: SimpleNamespace(
            invalid_config_count=0
        ),
        backend=SimpleNamespace(
            supports_precompile=lambda: True,
            autotune_config_is_viable=lambda config_spec, config: True,
            should_deduplicate_generated_sources=lambda config_spec: False,
            collapses_generated_source_aliases=lambda config_spec: False,
            generated_source_hash=lambda compiled_fn: None,
            get_do_bench=lambda: None,
            get_interleaved_bench=lambda: None,
            default_final_selection_regime=lambda: None,
            default_defends_final_selection=lambda: False,
            classify_autotune_exception=lambda error: None,
            probe_long_autotune_kernels=lambda config_spec: False,
            autotune_short_kernel_below_us=lambda config_spec: None,
        ),
    )
    kernel = SimpleNamespace(
        settings=settings,
        config_spec=config_spec,
        env=SimpleNamespace(
            process_group_name=None, device=DEVICE, backend_name="triton"
        ),
        format_kernel_decorator=lambda config, settings: "decorator",
        to_triton_code=lambda config: "code",
        maybe_log_repro=lambda log_func, args, config=None: None,
        supports_subprocess_benchmark=lambda: False,
        takes_launcher=True,
        reaches_past_its_arguments=False,
    )
    vars(kernel).update(attrs)
    return kernel


def skip_accuracy_baseline() -> AbstractContextManager[object]:
    """Within it, a search prepares without the accuracy baseline, which
    would compile and run the kernel's default config."""
    return patch.object(
        LocalBenchmarkProvider, "_compute_baseline", return_value=(None, [], None)
    )


def prepare_search(search: BaseSearch) -> None:
    """``search._prepare()`` without the accuracy baseline
    (:func:`skip_accuracy_baseline`)."""
    with skip_accuracy_baseline():
        search._prepare()


def mock_search(
    settings: Settings, args: Sequence[object] = (), **kernel_attrs: object
) -> BaseSearch:
    """A prepared ``BaseSearch`` on ``args`` of ``mock_kernel(settings,
    **kernel_attrs)``. It is built through ``__init__``, rather than by
    setting a search's attributes by hand, so attributes a later ``__init__``
    adds need no change here."""
    kernel = mock_kernel(settings, **kernel_attrs)
    search = BaseSearch(cast("_AutotunableKernel", kernel), args)
    prepare_search(search)
    return search


def llm_reply_configs(config_spec: ConfigSpec, reply: str) -> list[Config]:
    """The configs an LLM-guided search of ``config_spec`` parses from
    ``reply``: each merged over the reference config and normalized, ahead
    of what the search then does to a proposal
    (``LLMGuidedSearch._parse_configs``). The parser's log lines are
    dropped."""
    return parse_response_configs(
        reply,
        config_spec=config_spec,
        default_config_dict=dict(config_spec.autotune_reference_config()),
        log=cast("AutotuningLogger", Mock()),
    )


class LogLines(logging.Handler):
    """Keeps the messages of the search log it is added to
    (``search.log.add_handler``)."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@dataclasses.dataclass
class ScriptedSearch:
    """What an ``LLMGuidedSearch`` did under :func:`scripted_llm_search`."""

    # The messages of each LLM request, in order; how many were round 0's,
    # sent while the seeds are benchmarked, and how many a refinement round's.
    requests: list[list[dict[str, str]]] = dataclasses.field(default_factory=list)
    async_requests: int = 0
    sync_requests: int = 0
    # The batches it benchmarked, as each batch's description and configs,
    # and the configs of the batches that failed to compile.
    batches: list[tuple[str, list[Config]]] = dataclasses.field(default_factory=list)
    failed: list[Config] = dataclasses.field(default_factory=list)
    # The description of each batch, failing or not, whose compile failures
    # it allowed for (``raise_if_no_viable_config=False``).
    may_fail: list[str] = dataclasses.field(default_factory=list)
    # The description of each rebenchmark.
    rebenchmarks: list[str] = dataclasses.field(default_factory=list)


@contextlib.contextmanager
def scripted_llm_search(
    replies: Sequence[Sequence[dict[str, object]]],
    perf_of: Callable[[Config], float],
    *,
    reread: Callable[[Config], float] | None = None,
    failing: Collection[str] = (),
) -> Iterator[ScriptedSearch]:
    """Within it, an ``LLMGuidedSearch`` runs on ``replies`` (the configs of
    one reply per round) in place of a provider and on ``perf_of(config)`` in
    place of a benchmark: nothing is compiled. A rebenchmark adds the reading
    ``reread(config)`` to each member it re-times; without ``reread`` no
    reading changes. A batch whose description is in ``failing`` fails to
    compile, config by config, which the search has to have allowed for
    (``raise_if_no_viable_config=False``). Yields what the search did."""
    pending = iter([json.dumps({"configs": list(configs)}) for configs in replies])
    run = ScriptedSearch()

    def call_llm_async(
        self: LLMGuidedSearch, messages: list[dict[str, str]]
    ) -> concurrent.futures.Future[str]:
        run.async_requests += 1
        run.requests.append([dict(message) for message in messages])
        future: concurrent.futures.Future[str] = concurrent.futures.Future()
        future.set_result(next(pending))
        return future

    def call_llm(self: LLMGuidedSearch, messages: list[dict[str, str]]) -> str:
        run.sync_requests += 1
        run.requests.append([dict(message) for message in messages])
        return next(pending)

    def failed_to_compile(*args: object, **kwargs: object) -> None:
        raise AssertionError("A config that failed to compile must not execute")

    def benchmark_batch(
        self: LLMGuidedSearch,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        if not raise_if_no_viable_config:
            run.may_fail.append(desc)
        if desc in failing:
            assert not raise_if_no_viable_config
            run.failed.extend(configs)
            self._autotune_metrics.num_configs_tested += len(configs)
            self._autotune_metrics.num_compile_failures += len(configs)
            return [
                BenchmarkResult(
                    config=config,
                    fn=failed_to_compile,
                    perf=float("inf"),
                    status="error",
                    compile_time=0.01,
                )
                for config in configs
            ]
        run.batches.append((desc, list(configs)))
        results: list[BenchmarkResult] = []
        for config in configs:
            perf = perf_of(config)
            self.best_perf_so_far = min(self.best_perf_so_far, perf)
            self._autotune_metrics.num_configs_tested += 1
            results.append(
                BenchmarkResult(
                    config=config,
                    # (a kernel of its own: the search tells kernels apart
                    # by their compiled function)
                    fn=lambda *args, **kwargs: None,
                    perf=perf,
                    status="ok",
                    compile_time=0.01,
                )
            )
        return results

    def rebenchmark(
        self: LLMGuidedSearch,
        members: list[PopulationMember],
        *,
        desc: str = "Rebenchmarking",
        **kwargs: object,
    ) -> None:
        run.rebenchmarks.append(desc)
        if reread is not None:
            for member in members:
                member.perfs.append(reread(member.config))

    def rebenchmark_population(
        self: LLMGuidedSearch,
        members: list[PopulationMember] | None = None,
        *,
        desc: str = "Rebenchmarking",
    ) -> None:
        rebenchmark(self, self.population if members is None else members, desc=desc)

    stand_ins = {
        "_call_llm_async": call_llm_async,
        "_call_llm": call_llm,
        "benchmark_batch": benchmark_batch,
        "rebenchmark_population": rebenchmark_population,
        "rebenchmark": rebenchmark,
    }
    with contextlib.ExitStack() as patches:
        # ``autospec`` holds each call to the signature of the method that
        # is replaced.
        for name, stand_in in stand_ins.items():
            patches.enter_context(
                patch.object(LLMGuidedSearch, name, autospec=True, side_effect=stand_in)
            )
        patches.enter_context(skip_accuracy_baseline())
        yield run
