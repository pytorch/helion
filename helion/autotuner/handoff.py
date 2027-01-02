"""Choose where configuration search should hand off to source optimization."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import copy
import dataclasses
import hashlib
import math
import statistics
import time
from typing import TYPE_CHECKING
from typing import Literal

from .. import exc
from ..runtime.config_cache import ConfigCache
from ..runtime.config_cache import ConfigSet
from ..runtime.config_cache import _stored_config
from helion._dist_utils import all_gather_object
from helion._dist_utils import sync_object

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import MutableMapping
    from collections.abc import Sequence

    from ..runtime.config import Config
    from .base_cache import AutotuneCacheBase
    from .base_search import BaseSearch
    from .base_search import PopulationMember
    from .benchmark_provider import BenchmarkResult
    from .benchmark_provider import _FaultedKernels


@dataclasses.dataclass(frozen=True)
class HandoffPolicy:
    """Stop at the first enabled trigger, or when the search completes.

    Trial/time limits are checked after complete benchmark batches, so they
    may be exceeded by one batch. Final confirmation happens after stopping
    and can extend the total run time beyond the limit.
    """

    # Stop after this many search trials, including rejected candidates.
    # None disables this limit.
    after_trials: int | None = None
    # Stop after this many elapsed search seconds.
    # None disables this limit.
    after_seconds: float | None = None
    # Optional predicate on batch progress; return True to request handoff.
    callback: Callable[[HandoffProgress], bool] | None = None
    # Top candidates to remeasure, deduplicated by source when available.
    # The returned config may add one extra candidate.
    finalists: int = 5
    # Fresh confirmation passes per finalist (at least 3); rank by their median.
    repetitions: int = 3

    def __post_init__(self) -> None:
        for name, value in (
            ("after_trials", self.after_trials),
            ("finalists", self.finalists),
        ):
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if self.after_seconds is not None and (
            not math.isfinite(self.after_seconds) or self.after_seconds <= 0
        ):
            raise ValueError("after_seconds must be finite and positive")
        if not isinstance(self.repetitions, int) or self.repetitions < 3:
            raise ValueError("repetitions must be at least 3")


@dataclasses.dataclass(frozen=True)
class HandoffProgress:
    """Search progress; confirmation measurements do not count as trials."""

    trials: int
    unique_sources: int
    elapsed_seconds: float
    best_perf: float | None


@dataclasses.dataclass(frozen=True)
class HandoffMeasurement:
    """An observation with snapshotted config containers and opaque leaf identity."""

    phase: Literal["search", "confirmation"]
    algorithm: str
    config: Config
    perf: float | None
    status: str
    source_hash: str | None
    elapsed_seconds: float
    per_shape: tuple[float, ...] = ()
    per_shape_statuses: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class HandoffCandidate:
    """A finalist that passed every confirmation; performance is the median.

    ``noise`` is the median absolute deviation of the repeated measurements,
    in the same objective units as ``perf`` (not a confidence interval).
    """

    config: Config
    source_hash: str | None
    samples: tuple[float, ...]
    perf: float
    noise: float


@dataclasses.dataclass(frozen=True)
class HandoffPoint:
    """Selected starting kernel and the evidence for a later source optimizer.

    ``fn`` is the anchor kernel callable for multi-shape searches; measurements
    cover every shape and retain the search's aggregate objective.
    """

    reason: str
    config: Config
    fn: Callable[..., object]
    progress: HandoffProgress
    finalists: tuple[HandoffCandidate, ...]
    measurements: tuple[HandoffMeasurement, ...]
    objective_unit: str
    reference_latencies: tuple[float, ...] | None


class _HandoffStop(BaseException):
    # Search implementations may recover from Exception. This control-flow
    # signal must unwind all nested stages, including their provider cleanup.
    pass


_active_handoff: ContextVar[_HandoffSession | None] = ContextVar(
    "helion_autotune_handoff", default=None
)


def _observe_handoff(search: BaseSearch, results: list[BenchmarkResult]) -> None:
    session = _active_handoff.get()
    if session is not None:
        session.observe(search, results)


def _refresh_handoff(
    members: Sequence[PopulationMember], invalidated: Sequence[PopulationMember]
) -> None:
    session = _active_handoff.get()
    if session is not None:
        session.refresh(members, invalidated)


class _HandoffSession:
    def __init__(self, search: BaseSearch, policy: HandoffPolicy) -> None:
        self.search = search
        self.policy = policy
        self.start = time.perf_counter()
        self.trials = 0
        self.sources: set[str] = set()
        self._failed_sources: set[str] = set()
        self._failed_configs = ConfigSet()
        # External kernels may expose neither source nor a source hash.
        # Retain their callables so identity survives until confirmation.
        self._unkeyed_functions: MutableMapping[Config, object] = ConfigCache()
        self._failed_functions: dict[int, object] = {}
        self.fault_cleanup = contextlib.ExitStack()
        self.measurements: list[HandoffMeasurement] = []
        self.candidates: MutableMapping[Config, HandoffMeasurement] = ConfigCache()
        self.reason: str | None = None
        self.callback_error: str | None = None

    def progress(self) -> HandoffProgress:
        values = [m.perf for m in self.candidates.values() if m.perf is not None]
        return HandoffProgress(
            self.trials,
            len(self.sources),
            time.perf_counter() - self.start,
            min(values, default=None),
        )

    def _measurement(
        self,
        search: BaseSearch,
        result: BenchmarkResult,
        phase: Literal["search", "confirmation"],
    ) -> HandoffMeasurement:
        from .benchmark_provider import _benchmark_result_has_reading
        from .benchmark_provider import _materialize_multi_shape_config
        from .benchmark_provider import _MultiShapeAutotuneArgs

        valid = _benchmark_result_has_reading(result)
        config = result.config
        cases = [search.kernel]
        if isinstance(search.args, _MultiShapeAutotuneArgs):
            cases = [kernel for kernel, _ in search.args.cases]
            # Identify each shape's source using the materialized config.
            with contextlib.suppress(exc.InvalidConfig):
                config = _materialize_multi_shape_config(
                    search.config_spec, config, search.args
                )
        source_hash = None
        if valid:
            hashes = []
            for kernel in cases:
                fn = (
                    result.fn
                    if kernel is search.kernel
                    else kernel.bench_compile_config(config, allow_print=False)
                )
                key = kernel.config_spec.backend.generated_source_hash(fn)
                if key is None:
                    source = kernel.to_code(config)
                    if source is None:
                        break
                    key = hashlib.sha256(source.encode()).hexdigest()
                hashes.append(key)
            else:
                source_hash = hashlib.sha256(repr(hashes).encode()).hexdigest()
        measurement = HandoffMeasurement(
            phase,
            type(search).__name__,
            _stored_config(result.config.config),
            result.perf if valid else None,
            result.status,
            source_hash,
            (
                result.completed_at
                if result.completed_at is not None
                else time.perf_counter()
            )
            - self.start,
            result.per_shape,
            result.per_shape_statuses,
        )
        self.measurements.append(measurement)
        if phase == "confirmation":
            self.search.log.record_handoff_measurement(
                measurement,
                search.performance_unit,
                completed_at=result.completed_at,
            )
        return measurement

    def refresh(
        self,
        members: Sequence[PopulationMember],
        invalidated: Sequence[PopulationMember] = (),
    ) -> None:
        # Handoff has its own source keys, including for backends without
        # source hashes. An alias may already have left the population.
        if invalidated:
            from .benchmark_provider import _unset_fn

            self._failed_configs.update(member.config for member in invalidated)
            self._failed_functions.update(
                (id(member.fn), member.fn)
                for member in invalidated
                if member.fn is not _unset_fn
            )
            for measurement in self.measurements:
                if (
                    measurement.config in self._failed_configs
                    and measurement.source_hash is not None
                ):
                    self._failed_sources.add(measurement.source_hash)
            for config, candidate in list(self.candidates.items()):
                if (
                    config in self._failed_configs
                    or candidate.source_hash in self._failed_sources
                    or (
                        config in self._unkeyed_functions
                        and id(self._unkeyed_functions[config])
                        in self._failed_functions
                    )
                ):
                    self._failed_configs.add(config)
                    self.candidates.pop(config)
                    self._unkeyed_functions.pop(config, None)
        # Update ranking without rewriting observations or counting new trials.
        for member in members:
            if not math.isfinite(member.perf) or member.perf <= 0:
                self.candidates.pop(member.config, None)
                self._unkeyed_functions.pop(member.config, None)
            elif (previous := self.candidates.get(member.config)) is not None:
                self.candidates[previous.config] = dataclasses.replace(
                    previous, perf=member.perf
                )

    def observe(self, search: BaseSearch, results: list[BenchmarkResult]) -> None:
        for result in results:
            measurement = self._measurement(search, result, "search")
            self.trials += 1
            self._unkeyed_functions.pop(measurement.config, None)
            if (
                measurement.source_hash in self._failed_sources
                or id(result.fn) in self._failed_functions
            ):
                self._failed_configs.add(measurement.config)
            if (
                measurement.perf is not None
                and measurement.config not in self._failed_configs
            ):
                self.candidates[measurement.config] = measurement
                if measurement.source_hash is not None:
                    self.sources.add(measurement.source_hash)
                else:
                    self._unkeyed_functions[measurement.config] = result.fn
            else:
                self.candidates.pop(result.config, None)

        # Agree on callbacks and time limits only after the whole batch has
        # completed its collectives. Propagate callback errors to every rank.
        reason = None
        error = None
        try:
            progress = self.progress()
            policy = self.policy
            if (
                policy.after_trials is not None
                and progress.trials >= policy.after_trials
            ):
                reason = "trials"
            elif (
                policy.after_seconds is not None
                and progress.elapsed_seconds >= policy.after_seconds
            ):
                reason = "time"
            elif policy.callback is not None and policy.callback(progress):
                reason = "callback"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        group = search.kernel.env.process_group_name
        errors = all_gather_object(error, group)
        if any(errors):
            self.callback_error = f"Handoff callback failed: {errors}"
            raise _HandoffStop
        reason = sync_object(reason, group)
        if reason is not None:
            self.reason = reason
            raise _HandoffStop

    def confirm(
        self,
        extra: Config | None = None,
        *,
        trial_faults: _FaultedKernels | None = None,
    ) -> tuple[HandoffCandidate, ...]:
        from .benchmark_provider import MultiShapeBenchmarkProvider
        from .benchmark_provider import _baseline_faults
        from .benchmark_provider import _MultiShapeAutotuneArgs
        from .metrics import AutotuneMetrics

        search = self.search
        faults = search._faulted if trial_faults is None else trial_faults
        ranked = sorted(
            self.candidates.values(),
            key=lambda m: m.perf if m.perf is not None else math.inf,
        )
        configs: list[Config] = []
        seen_sources: set[str] = set()
        seen_configs = ConfigSet()
        for measurement in ranked:
            key = measurement.source_hash
            if (
                key not in seen_sources
                if key is not None
                else measurement.config not in seen_configs
            ):
                if key is not None:
                    seen_sources.add(key)
                seen_configs.add(measurement.config)
                configs.append(measurement.config)
            if len(configs) == self.policy.finalists:
                break
        # Include the returned config even if its search timing did not place
        # it in the top K.
        if (
            extra is not None
            and extra not in seen_configs
            and extra not in self._failed_configs
        ):
            configs.append(_stored_config(extra.config))
        configs = sync_object(configs, search.kernel.env.process_group_name)
        if not configs:
            self.candidates.clear()
            return ()
        samples: MutableMapping[Config, list[HandoffMeasurement]] = ConfigCache(
            (c, []) for c in configs
        )
        settings = copy.copy(search.settings)
        settings.autotune_accuracy_check = True
        confirmation_log = copy.copy(search.log)
        # Keep text diagnostics, but record these as confirmation events instead
        # of adding more trials to the config search's CSV/dataset/trace.
        confirmation_log._log_sink = None
        confirmation_log._trace_sink = None
        provider_cls = (
            MultiShapeBenchmarkProvider
            if isinstance(search.args, _MultiShapeAutotuneArgs)
            else search._benchmark_provider_cls
        )
        for repetition in range(self.policy.repetitions):
            # Fresh providers avoid reusing deduplicated search timings. Rotate
            # order across passes without perturbing the search's random state.
            offset = repetition % len(configs)
            ordered = configs[offset:] + configs[:offset]
            with _baseline_faults(search.kernel, faults):
                provider = provider_cls(
                    kernel=search.kernel,
                    settings=settings,
                    config_spec=search.config_spec,
                    args=search.args,
                    log=confirmation_log,
                    autotune_metrics=AutotuneMetrics(),
                )
            if isinstance(provider, MultiShapeBenchmarkProvider):
                for child in provider.children:
                    child.settings = copy.copy(child.settings)
                    child.settings.autotune_accuracy_check = True
            try:
                provider.setup()
                for result in provider.benchmark(ordered, desc="Confirming handoff"):
                    measurement = self._measurement(search, result, "confirmation")
                    samples[result.config].append(measurement)
            finally:
                provider.cleanup()
        confirmed: dict[int, HandoffCandidate] = {}
        invalid_indices: set[int] = set()
        for index, config in enumerate(configs):
            measurements = samples[config]
            values = tuple(m.perf for m in measurements if m.perf is not None)
            if len(values) != self.policy.repetitions:
                invalid_indices.add(index)
                continue
            perf = statistics.median(values)
            candidate = HandoffCandidate(
                _stored_config(config.config),
                measurements[-1].source_hash,
                values,
                perf,
                statistics.median(abs(value - perf) for value in values),
            )
            confirmed[index] = candidate
        # A finalist must succeed on every rank. Share one ranking so every
        # rank selects the same kernel, even with noisy timers.
        # Configs were broadcast before benchmarking. Their stable positions,
        # unlike opaque object identities inside them, survive rank transport.
        group = search.kernel.env.process_group_name
        for invalid in all_gather_object(invalid_indices, group):
            invalid_indices.update(invalid)
        order = sync_object(
            tuple(
                sorted(
                    (index for index in confirmed if index not in invalid_indices),
                    key=lambda index: confirmed[index].perf,
                )
            ),
            group,
        )
        # Confirmation is terminal for find_handoff. Replace the search pool
        # rather than keep stale opaque identities from before the broadcast;
        # the original observations remain in self.measurements.
        self.candidates.clear()
        for index in order:
            candidate = confirmed[index]
            self.candidates[candidate.config] = dataclasses.replace(
                samples[configs[index]][-1], perf=candidate.perf
            )
        return tuple(confirmed[index] for index in order)


def find_handoff(
    autotuner: BaseSearch | AutotuneCacheBase,
    policy: HandoffPolicy | None = None,
    *,
    skip_cache: bool = False,
) -> HandoffPoint:
    """Run any search (or cache-wrapped search) up to a source handoff point.

    This opt-in API selects and remeasures a starting kernel; it does not launch
    an agent or install source edits. Ordinary ``autotune()`` is unchanged.
    Cache hits are revalidated. Normal cache behavior is preserved when a search
    completes; early handoff unwinds before the cache write.
    An internal stop unwinds nested hybrid/best-of-K searches at batch boundaries.

    If ``autotune_baseline_fn`` triggers autotuning of another Helion kernel,
    those trials share this handoff session and can interfere with selection.
    """
    from .base_cache import AutotuneCacheBase
    from .benchmark_provider import _MultiShapeAutotuneArgs

    search = (
        autotuner.autotuner if isinstance(autotuner, AutotuneCacheBase) else autotuner
    )
    session = _HandoffSession(search, policy or HandoffPolicy())
    token = _active_handoff.set(session)
    try:
        with session.fault_cleanup, search.log.autotune_tracing("find_handoff"):
            # Best-of-K restores the original, unrun search on both
            # completion and early stop. Only consult a record created
            # by this invocation, never an older one on a cache hit.
            cache = autotuner if isinstance(autotuner, AutotuneCacheBase) else None
            previous = cache._trial_faults if cache is not None else None
            returned = None
            with contextlib.suppress(_HandoffStop):
                returned = autotuner.autotune(skip_cache=skip_cache)
            if session.callback_error is not None:
                raise RuntimeError(session.callback_error)
            reason = session.reason or "completed"
            trials = cache._trial_faults if cache is not None else None
            finalists = session.confirm(
                returned, trial_faults=trials if trials is not previous else None
            )
            if not finalists:
                raise exc.NoConfigFound
            best = finalists[0]
            point = HandoffPoint(
                reason,
                _stored_config(best.config.config),
                search.kernel.compile_config(best.config, allow_print=False),
                session.progress(),
                finalists,
                tuple(session.measurements),
                search.performance_unit,
                search.args.reference_latencies
                if isinstance(search.args, _MultiShapeAutotuneArgs)
                else None,
            )
            search.log.record_handoff(point)
            return point
    finally:
        _active_handoff.reset(token)
