from __future__ import annotations

import abc
import contextlib
import contextvars
import dataclasses
import functools
import gc
import hashlib
import logging
import math
import os
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Hashable

import torch
from torch._inductor.codecache import build_code_hash
from torch._inductor.codecache import torch_key

from .. import exc
from .._process_state import own_settings
from .._process_state import settings_here
from .._utils import counters
from ..runtime.structural_policy import StructuralConfig
from .base_search import BaseAutotuner
from .base_search import BaseSearch
from .benchmark_prelude import replaced_prelude
from .benchmark_prelude import timed_behind
from .benchmark_provider import _SEARCHED_CASES
from .benchmark_provider import LocalBenchmarkProvider
from .benchmark_provider import _FaultedKernels
from .benchmark_provider import _format_selected_multi_shape_measurement
from .benchmark_provider import _has_valid_multi_shape_measurement
from .benchmark_provider import _installing_shared_winner
from .benchmark_provider import _materialize_multi_shape_config
from .benchmark_provider import _MultiShapeAutotuneArgs
from .benchmarking import l2_flush_sweep
from .block_id_sequence import flattened_entries

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel

log: logging.Logger = logging.getLogger(__name__)


def should_skip_cache() -> bool:
    """Return True when the user has requested that cache reads be skipped."""
    return os.environ.get("HELION_SKIP_CACHE", "").strip().lower() not in {
        "",
        "0",
        "false",
    }


is_search_off: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "helion_autotune_search_off", default=False
)


@contextlib.contextmanager
def without_a_search() -> Iterator[None]:
    """A kernel that is tuned inside takes a config of its autotune cache, or raises
    ``NoConfigFound``: nothing is launched (``Backend.autotune``)."""
    token = is_search_off.set(True)
    try:
        yield
    finally:
        is_search_off.reset(token)


def _requires_uncached_tuning(kernel: object, args: object = None) -> bool:
    # Import after runtime.kernel initialization; that module imports autotuners.
    from ..runtime.kernel import BoundKernel

    return isinstance(kernel, BoundKernel) and (
        kernel.env.requires_fresh_binding
        or (
            isinstance(args, _MultiShapeAutotuneArgs)
            and any(bound.env.requires_fresh_binding for bound, _ in args.cases)
        )
    )


class AutotuneCacheMeta(abc.ABCMeta):
    """Metaclass that enables the Cache[Search] syntax for autotuner cache classes."""

    # Defined by AutotuneCache on the class object received as cls.
    _supports_fresh_bindings: bool

    def __getitem__(
        cls, search_cls: type[BaseSearch]
    ) -> Callable[[BoundKernel, Sequence[Any]], BaseAutotuner]:
        """Enable Cache[Search] syntax to create a factory function.

        Args:
            search_cls: The search class to use with this cache

        Returns:
            A factory function that creates cache instances with the specified search
        """

        def factory(kernel: BoundKernel, args: Sequence[Any]) -> BaseAutotuner:
            def autotuner_factory() -> BaseSearch:
                return search_cls(kernel, args)

            fresh = _requires_uncached_tuning(kernel, args)
            if fresh and not cls._supports_fresh_bindings:
                return _UncachedAutotuneCache(
                    autotuner_factory(), autotuner_factory=autotuner_factory
                )
            if not fresh and not kernel.is_cacheable():
                raise TypeError(
                    f"Autotune caches require a cacheable kernel "
                    f"(e.g. BoundKernel); got {type(kernel).__name__}. "
                    f"External kernels are not cacheable."
                )

            return cls(autotuner_factory(), autotuner_factory=autotuner_factory)  # type: ignore[misc]

        # Graph capture must recognize an AOT cache selected this way even
        # when Settings.autotune_cache names a different cache.
        vars(factory)["_helion_cache_cls"] = cls
        return factory


@functools.cache
def helion_key() -> str:
    here = os.path.abspath(__file__)
    helion_path = os.path.dirname(os.path.dirname(here))

    combined_hash = hashlib.sha256()
    build_code_hash([helion_path], "", combined_hash)
    return combined_hash.hexdigest()


@functools.cache
def torch_key_wrapper() -> str:
    return torch_key().hex()


@functools.cache
def triton_key_wrapper() -> str:
    from torch._inductor.runtime.triton_compat import triton_key

    full_key = triton_key()
    return hashlib.sha256(full_key.encode("utf-8")).hexdigest()


def _field_text(value: object) -> str:
    """The str of a cache key's field as a cache writes it beside its entry
    and compares it with what another process wrote: as ``stable_hash``
    reads the field (``_persistent_key_text``)."""
    from ..runtime.kernel import _persistent_key_text

    return _persistent_key_text(str(value), value)


class CacheKeyBase:
    """
    Base class to provide utility functions to all cache key dataclasses
    """

    def stable_hash(self) -> str:
        """SHA-256 of the key's repr, with each object that prints its
        address but that another process has as well (the code object of a
        function argument) printed by what the two share
        (``_persistent_key_text``), so the key hashes alike in every
        process. A key without such an object hashes its repr as it is."""
        from ..runtime.kernel import _persistent_key_text

        text = _persistent_key_text(repr(self), self)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def field_text(self, name: str) -> str:
        """The str of field ``name`` as a cache writes it beside its entry
        (``_field_text``)."""
        return _field_text(getattr(self, name))


@dataclasses.dataclass(frozen=True)
class BoundKernelInMemoryCacheKey(CacheKeyBase):
    """
    Default in memory cache key.

    This key includes:

    specialization_key: Information about all kernel inputs.
                        For tensors this means their device, shape, size etc.
    extra_results: Information regarding `hl.specialize` decisions
    compiler_seed_results: The compiler facts (SM counts, the exact metadata
                           of the inputs) that the seeds or the code of a
                           binding of this signature depend on.
    """

    specialization_key: tuple[Hashable, ...]
    extra_results: tuple[Hashable, ...]
    compiler_seed_results: tuple[Hashable, ...] = dataclasses.field(
        default=(),
        repr=False,
        kw_only=True,
    )

    def _repr_body(self) -> str:
        auto_fields = [field for field in dataclasses.fields(self) if field.repr]
        body = ", ".join(
            f"{field.name}={getattr(self, field.name)!r}" for field in auto_fields
        )
        if self.compiler_seed_results:
            body = f"{body}, compiler_seed_results={self.compiler_seed_results!r}"
        return body

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._repr_body()})"


@dataclasses.dataclass(frozen=True)
class LooseAutotuneCacheKey(BoundKernelInMemoryCacheKey):
    """
    Autotune Cache key to use for most use cases.

    This key includes (in addition to BoundKernelInMemoryCacheKey):

    kernel_source_hash: Hash of source code of input Helion kernel
    hardware: Hardware of the input device
    runtime_name: Version of the cuda/rocm arch
    backend: Kernel backend (e.g. triton, pallas)
    config_spec_hash: Hash of the config spec's persistent-cache identity
        (available knobs and their ranges, plus any compiler-owned default and
        ordered seed configs)
    extra_cache_key: Optional extra cache key from the kernel (e.g. fusion context hash)
    best_of_k: Number of autotune trials run with different random seeds; the
        winning config across trials is the one cached. Default ``1`` (the
        historical single-trial path) is hidden from ``repr`` so K=1 cache
        hashes stay byte-identical to entries written before this field existed.
    search_policy_hash: Hash of the input-cloning, accuracy, search and timing
        policy. Current searches include the clone version on every backend,
        including ordinary one-bank searches, explicit accuracy tolerances,
        whether accuracy is checked, enabled AccuracyCheck policy, and the
        identities of candidate filters and benchmark functions.
        The empty default remains readable for historical keys, but those keys
        do not match newly constructed searches.
    """

    kernel_source_hash: str
    hardware: str
    runtime_name: str
    backend: str
    config_spec_hash: str = ""
    extra_cache_key: str = ""
    # ``repr=False`` keeps the field out of the dataclass-generated ``repr``;
    # ``__repr__`` below adds it only when it deviates from the default so the
    # K=1 hash matches historical bytes exactly.
    best_of_k: int = dataclasses.field(default=1, repr=False)
    search_policy_hash: str = dataclasses.field(default="", repr=False)

    def __repr__(self) -> str:
        # Append ``best_of_k`` only when it is non-default. ``_repr_body`` does
        # the same for compiler seed results, preserving historical hashes when
        # both extensions have their defaults.
        body = self._repr_body()
        if self.best_of_k != 1:
            body = f"{body}, best_of_k={self.best_of_k!r}"
        if self.search_policy_hash:
            body = f"{body}, search_policy_hash={self.search_policy_hash!r}"
        return f"{type(self).__name__}({body})"


@dataclasses.dataclass(frozen=True, repr=False)
class StrictAutotuneCacheKey(LooseAutotuneCacheKey):
    """
    Autotune Cache key to use for utmost strictness in terms of re-autotuning
    when library source code changes.

    ``repr=False`` deliberately inherits the conditional loose-key repr. This
    keeps the historical K=1 bytes while ensuring strict keys no longer ignore
    non-default ``best_of_k`` or CuTe-flash search policies.

    This key includes (in addition to StrictAutotuneCacheKey):

    helion_key: Hash of source code of Helion
    torch_key: Hash of source code of PyTorch
    triton_key: Hash of source code of Triton
    """

    helion_key: str = dataclasses.field(default_factory=helion_key)
    torch_key: str = dataclasses.field(default_factory=torch_key_wrapper)
    triton_key: str = dataclasses.field(default_factory=triton_key_wrapper)


class AutotuneCacheBase(BaseAutotuner, abc.ABC, metaclass=AutotuneCacheMeta):
    """

    Abstract base class that all autotune caches need to implement.
    Any user defined cache will need to extend this class, and
    provide implementations for get and put methods.
    """

    _supports_fresh_bindings = False
    # A finer timer chosen by a trial also ranks the trial winners.
    # Keep the same scale across a fresh CuTe flash retry.
    _best_of_k_trials_read_replays: bool = False
    _best_of_k_trials_traced: bool = False
    _best_of_k_rebench_traced: bool = False
    _trial_faults: _FaultedKernels | None = None
    # Whether a hit is the winner of a search that the cache stored and that
    # a new search replaces: ``BoundKernel.autotune`` tunes such a hit again
    # where the kernel's code generation refuses it.
    _hits_are_search_results: bool = True

    def __init__(
        self,
        autotuner: BaseSearch,
        *,
        autotuner_factory: Callable[[], BaseSearch] | None = None,
    ) -> None:
        """Initialize the cache.

        ``autotuner_factory`` is an optional zero-argument callable that
        returns a fresh inner ``BaseSearch`` instance. It is required for
        ``autotune_best_of_k > 1`` (used by :meth:`_run_autotune_trials`
        to construct one ``BaseSearch`` per trial). When ``None``,
        ``autotune_best_of_k`` must equal 1; otherwise
        :meth:`_run_autotune_trials` raises ``RuntimeError``.
        """
        self.autotuner = autotuner
        self._autotuner_factory = autotuner_factory
        kernel = self.autotuner.kernel
        fresh = _requires_uncached_tuning(kernel, autotuner.args)
        if fresh:
            if not self._supports_fresh_bindings:
                raise TypeError(
                    "This binding requires a fresh trace and cannot use an explicit "
                    "cache constructor; use Cache[Search] or the default autotuner "
                    "to preserve search without persistent cache I/O."
                )
        elif not kernel.is_cacheable():
            raise TypeError(
                f"Autotune caches require a cacheable kernel "
                f"(e.g. BoundKernel); got {type(kernel).__name__}. "
                f"External kernels are not cacheable."
            )
        self.kernel: BoundKernel = kernel  # type: ignore[assignment]
        self.args = self.autotuner.args
        if isinstance(self.args, _MultiShapeAutotuneArgs):
            self.args.defer_selected_log = True

    def _format_performance(self, value: float) -> str:
        suffix = (
            "x"
            if isinstance(self.args, _MultiShapeAutotuneArgs)
            and self.args.relative_to is not None
            else "ms"
        )
        return f"{value:.4f}{suffix}"

    def _log_selected_multi_shape(self, summary: str) -> None:
        if self.autotuner.settings.autotune_log:
            # The inner search's structured-log context is closed by the time
            # the cache layer selects its final winner.
            with self.autotuner.log.autotune_logging():
                self.autotuner.log(summary)
        else:
            self.autotuner.log(summary)

    @abc.abstractmethod
    def get(self) -> Config | None:
        raise NotImplementedError

    def _can_reuse(self, config: Config) -> bool:
        """A saved search result may depend on host compiler capabilities.

        Asked about the entry as stored, ahead of the backend's hook for
        unsearched configs (``autotune``): an entry that is unusable on this
        host is not offered to the hook."""
        spec = self.autotuner.config_spec
        # A cache of the application's own may hand back a policy envelope:
        # the backend answers for its options here, and the envelope for its
        # policy where the kernel reads the entry (``autotune``).
        options = config.config if isinstance(config, StructuralConfig) else config
        return spec.backend.can_reuse_autotune_result(spec, options)

    def _refused(self, config: Config) -> bool:
        """Whether the backend refuses the entry as stored
        (``Backend.refuses_cached_config``): one that an earlier version
        saved, of options that changed since."""
        spec = self.autotuner.config_spec
        options = config.config if isinstance(config, StructuralConfig) else config
        return spec.backend.refuses_cached_config(spec, options)

    def _get_usable_config(self) -> Config | None:
        config = self.get()
        if config is not None and not self._can_reuse(config):
            log.info("Ignoring a cached schedule that is unusable on this host")
            return None
        if config is not None and self._refused(config):
            log.info("Ignoring a cached schedule that the backend refuses")
            return None
        return config

    @abc.abstractmethod
    def put(self, config: Config) -> None:
        raise NotImplementedError

    def _get_cache_info_message(self) -> str:
        """Return a message describing where the cache is and how to clear it."""
        return ""

    def _should_report_cache_hit(self) -> bool:
        """Whether cache hits should be printed to stderr/autotune logs."""
        return True

    def _search_policy_allows_cache_io(self) -> bool:
        """Whether this wrapper may reuse a cached search result."""
        return getattr(self.autotuner, "_search_policy_cacheable", True)

    def _search_policy_allows_cache_write(self) -> bool:
        """Whether this wrapper may persist the newly tuned result."""
        return self._search_policy_allows_cache_io()

    @abc.abstractmethod
    def _get_cache_key(self) -> CacheKeyBase:
        """Return the cache key for this cache instance."""
        raise NotImplementedError

    @abc.abstractmethod
    def _list_cache_entries(self) -> Sequence[tuple[str, CacheKeyBase]]:
        """Return a sequence of (description, key) tuples for all cache entries."""
        raise NotImplementedError

    def autotune(self, *, skip_cache: bool = False) -> Config:
        """Run autotuning, consulting and updating the on-disk cache.

        ``skip_cache`` (set by HELION_FORCE_AUTOTUNE) skips reading but
        still writes back.  HELION_SKIP_CACHE skips both reading and writing.
        """
        if (searched := _SEARCHED_CASES.get()) is None:
            return self._autotune_or_read(skip_cache=skip_cache)
        with searched.asked_by(self):
            return self._autotune_or_read(skip_cache=skip_cache)

    def _autotune_or_read(self, *, skip_cache: bool) -> Config:
        skip_cache_env = should_skip_cache()
        search_policy_cacheable = self._search_policy_allows_cache_io()
        skip_read = skip_cache or skip_cache_env or not search_policy_cacheable
        if (
            not search_policy_cacheable
            and not skip_cache
            and not skip_cache_env
            and os.environ.get("HELION_ASSERT_CACHE_HIT") == "1"
        ):
            # There is intentionally no persistent key to print or enumerate.
            log.error(
                "Search policy for %s cannot read an autotune cache",
                self.kernel.kernel.name,
            )
            raise exc.CacheAssertionError(self.kernel.kernel.name)

        if not skip_read:
            if (config := self._get_usable_config()) is not None:
                counters["autotune"]["cache_hit"] += 1
                log.debug("cache hit: %s", str(config))
                # No search under the kernel's overrides need have written
                # the entry, and a backend may hold every config the kernel
                # selects to some of them: this autotuner returns what the
                # kernel compiles, on a hit as on a miss. ``get`` returns
                # the entry as stored, and so does a hit for
                # ``Kernel.autotune_multi``, which asks the hook of each of
                # its bindings itself.
                selected = config
                if not isinstance(self.args, _MultiShapeAutotuneArgs):
                    selected = self.autotuner.config_spec.unsearched_config(
                        config, self.autotuner.settings.autotune_config_overrides
                    )
                if selected is not config:
                    # ``set_config`` would have read the entry, where a
                    # policy envelope answers for its policy; the
                    # replacement carries none
                    # (``BoundKernel._unsearched_config``).
                    self.kernel._normalize_config(config)
                if self._should_report_cache_hit():
                    kernel_decorator = self.kernel.format_kernel_decorator(
                        selected, self.autotuner.settings
                    )
                    changed = (
                        ""
                        if selected is config
                        else ", as autotune_config_overrides change it"
                    )
                    print(
                        f"Using cached config{changed}:\n\t{kernel_decorator}",
                        file=sys.stderr,
                    )
                    cache_info = self._get_cache_info_message()
                    self.autotuner.log(
                        f"Found cached config for {self.kernel.kernel.name}, skipping autotuning.\n{cache_info}"
                    )
                self._save_for_replaced_search(config)
                if self._hits_are_search_results:
                    self.kernel._selected_from_cache = selected
                return selected

        counters["autotune"]["cache_miss"] += 1
        log.debug("cache miss")

        if not skip_read and os.environ.get("HELION_ASSERT_CACHE_HIT") == "1":
            current_key = self._get_cache_key()
            print("\n" + "=" * 80, file=sys.stderr)
            print("HELION_ASSERT_CACHE_HIT: Cache miss detected!", file=sys.stderr)
            print("=" * 80, file=sys.stderr)
            print(f"\nKernel: {self.kernel.kernel.name}", file=sys.stderr)
            print(f"\nCurrent cache key:\n{current_key}", file=sys.stderr)

            cache_entries = self._list_cache_entries()
            if cache_entries:
                print(
                    f"\n{len(cache_entries)} other cache entries exist (but don't match):",
                    file=sys.stderr,
                )
                for i, (desc, cached_key) in enumerate(cache_entries, 1):
                    print(f"\n[Entry {i}] {desc}", file=sys.stderr)
                    print("  Key differences:", file=sys.stderr)
                    has_diff = False
                    for field_name, value in vars(current_key).items():
                        current_val = _field_text(value)
                        cached_val = str(getattr(cached_key, field_name, "<missing>"))
                        if current_val != cached_val:
                            has_diff = True
                            print(f"    {field_name}:", file=sys.stderr)
                            print(f"      Current:  {current_val}", file=sys.stderr)
                            print(f"      Cached:   {cached_val}", file=sys.stderr)
                    if not has_diff:
                        print(
                            "    (no key differences; the stored result may be unusable on this host)",
                            file=sys.stderr,
                        )
            else:
                print("\nNo existing cache entries found.", file=sys.stderr)

            print("=" * 80 + "\n", file=sys.stderr)
            raise exc.CacheAssertionError(self.kernel.kernel.name)

        if is_search_off.get():
            raise exc.NoConfigFound(": the autotune cache holds none")
        self.autotuner.log("Starting autotuning process, this may take a while...")

        config = self._run_autotune_trials(skip_cache=skip_read)
        if isinstance(self.args, _MultiShapeAutotuneArgs):
            if self.args.search_started and not self.args.found_valid_config:
                raise exc.NoConfigFound
            config = _materialize_multi_shape_config(
                self.autotuner.config_spec, config, self.args
            )
            if self.args.search_started and not _has_valid_multi_shape_measurement(
                self.args,
                self.autotuner.config_spec,
                config,
            ):
                raise exc.NoConfigFound
            summary = _format_selected_multi_shape_measurement(self.args, config)
            if summary is not None:
                self._log_selected_multi_shape(summary)

        if not skip_cache_env and self._search_policy_allows_cache_write():
            self.put(config)
            counters["autotune"]["cache_put"] += 1
            log.debug("cache put: %s", str(config))
        self._save_for_replaced_search(config)

        return config

    def _save_for_replaced_search(self, config: Config) -> None:
        """Save ``config``, which this cache's search found alone, also under
        the key of the search behind a prelude that it stands in for
        (``alone_in_place_of``), if any. That search found nothing, and a
        later process looks for its config first: without the entry it would
        repeat the failing search, or stop there under
        ``HELION_ASSERT_CACHE_HIT=1``, with this config in the cache. (An
        entry holds a config and no reading, so none is taken for one behind
        the prelude.)"""
        prelude = replaced_prelude()
        if prelude is None or should_skip_cache():
            return
        assert self._autotuner_factory is not None
        with timed_behind(prelude):
            behind = type(self)(
                self._autotuner_factory(), autotuner_factory=self._autotuner_factory
            )
        if (
            behind._search_policy_allows_cache_write()
            # (an AOT artifact's key does not name the prelude)
            and behind._get_cache_key() != self._get_cache_key()
        ):
            behind.put(config)

    def _save_for_left_search(self, config: Config) -> None:
        """Save ``config``, the winner of a search that followed this one at another
        binding, under the key of this one as well.  A later process asks for this key
        first: no code has told the two bindings apart there."""
        if should_skip_cache() or not self._search_policy_allows_cache_write():
            return
        # (The other binding can have a search space of its own.)
        with contextlib.suppress(exc.InvalidConfig), _installing_shared_winner():
            here = _materialize_multi_shape_config(self.autotuner.config_spec, config)
            if isinstance(self.args, _MultiShapeAutotuneArgs):
                # Neither normalizing at this anchor nor fitting to the
                # earlier workload on a hit may resize a measured block.
                sizes = flattened_entries(
                    config.get("block_sizes", config.get("block_size"))
                )
                if (sizes and sizes != here.block_sizes) or not self.args.admits_blocks(
                    here
                ):
                    return
            self._put_unlaunched(here, original=config)

    def _put_unlaunched(self, config: Config, *, original: Config) -> None:
        """``put`` without a launch: the code of this binding does not serve the
        arguments. ``original`` is the winner before normalization here. Nothing
        here, as the ``put`` of another cache can run the config."""

    def _release_trial_state(self) -> None:
        """Reclaim CUDA allocator state between best-of-K trials.

        ``LocalBenchmarkProvider.cleanup`` (called from
        ``BaseSearch.autotune``'s exit stack and from
        ``_run_rebench_round``) breaks the search-provider-budget-hook
        reference cycle and drops the baseline tensors, so refcounting
        can free the provider's GPU memory deterministically. This
        helper then runs a Python ``gc.collect`` pass to catch any other
        cycles, plus ``torch.cuda.empty_cache`` so the caching allocator
        returns the freed blocks to the driver pool before the next
        trial / the post-autotune steady-state measurement allocates.
        """
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _run_search(self, *, skip_cache: bool) -> Config:
        """Run the search of the active trial."""
        return self.autotuner.autotune(skip_cache=skip_cache)

    def _run_one_trial(
        self,
        i: int,
        k: int,
        trial_seed: int,
        *,
        skip_cache: bool,
    ) -> tuple[Config, float]:
        """Construct a fresh trial autotuner, run it, return its results.

        The trial autotuner is scoped to this helper's local frame so it
        becomes unreachable as soon as we return. The caller then runs
        ``_release_trial_state`` to release the provider's CUDA memory
        before the next trial / rebench / ``_bench_steady`` step.
        Returns ``(trial_config, trial_low_water_perf)``; any exception
        from the inner ``autotune()`` propagates to the caller (whose
        ``try``/``finally`` still runs ``_release_trial_state``).
        """
        assert self._autotuner_factory is not None
        trial_autotuner = self._autotuner_factory()
        if self._trial_faults is not None and isinstance(trial_autotuner, BaseSearch):
            trial_autotuner._faulted = self._trial_faults.next_stage()
        # Swap so logging/error-reporting reflects the active trial.
        self.autotuner = trial_autotuner
        self.autotuner.log(f"Best-of-K trial {i + 1}/{k} starting (seed={trial_seed})")
        trial_config = self._run_search(skip_cache=skip_cache)
        trial_low_water_perf = trial_autotuner.best_perf_so_far
        if isinstance(trial_autotuner, BaseSearch):
            if trial_autotuner.ranks_by_graph_replays:
                self._best_of_k_trials_read_replays = True
            if trial_autotuner._ranks_by_trace:
                self._best_of_k_trials_traced = True
        self.autotuner.log(
            f"Best-of-K trial {i + 1}/{k} complete: "
            f"low-water perf={self._format_performance(trial_low_water_perf)} "
            f"config={trial_config}"
        )
        return trial_config, trial_low_water_perf

    def _run_autotune_trials(self, *, skip_cache: bool = False) -> Config:
        """Run the configured number of autotune trials and return the best config.

        When ``settings.autotune_best_of_k == 1`` (the default) this falls
        through to a single ``self.autotuner.autotune()`` call. ``skip_cache``
        carries the outer cache's effective read-bypass policy into every
        search trial.

        When ``settings.autotune_best_of_k > 1`` this runs K independent
        autotune trials with deterministic per-trial seeds
        (``seed = base + i for i in range(K)``). Each trial uses a fresh
        ``BaseSearch`` built via ``self._autotuner_factory`` so per-trial
        state (population, surrogate, training data, benchmark provider,
        budget timer) is isolated by construction. After all K trials
        complete, each trial's *returned* config is re-benchmarked once
        in a single fresh-provider round to pick the final winner fairly
        — using each trial's own ``best_perf_so_far`` would bias toward
        trials that happened to hit an optimistic outlier timing during
        their search.

        Cost: K full autotune wall-times + one extra K-config benchmark
        round at the end.

        After each trial and after the final rebench round, the trial's
        local autotuner is dropped and ``_release_trial_state`` runs a
        Python GC pass + ``torch.cuda.empty_cache`` to return the
        provider's freed CUDA blocks to the driver pool before the next
        allocation wave (the next trial or the post-autotune
        ``_bench_steady`` measurement). Without this, the caching
        allocator stays fragmented across the autotune and the
        post-autotune steady-state measurement sees a per-launch
        overhead that is proportionally large for fast-launch kernels.
        """
        settings = self.autotuner.settings
        k = settings.autotune_best_of_k
        if k <= 1:
            return self._run_search(skip_cache=skip_cache)
        if self._autotuner_factory is None:
            raise RuntimeError(
                "autotune_best_of_k > 1 requires a registered _autotuner_factory; "
                "the public Cache(autotuner) constructor does not support best-of-K. "
                "Use default_autotuner_fn or wire your custom autotuner_fn to attach "
                "the factory via Cache(autotuner, autotuner_factory=...)."
            )

        # Only a sticky worker error outlives a trial. A new best-of-K
        # invocation starts clean, even if it uses this cache again.
        self._trial_faults = _FaultedKernels()
        try:
            with own_settings(settings):
                return self._run_best_of_k(k, skip_cache=skip_cache)
        finally:
            self._trial_faults.release_opaque_functions()

    def _run_best_of_k(self, k: int, *, skip_cache: bool) -> Config:
        assert self._trial_faults is not None
        settings = settings_here(self.autotuner.settings)
        base_seed = settings.autotune_random_seed
        # Each trial starts from the compile timeout trial 1 saw.
        # BaseSearch.autotune puts back the timeout set_adaptive_compile_timeout
        # narrowed; this reset remains for custom ``autotuner_fn`` searches
        # that are not BaseSearch subclasses, whose narrowing would otherwise
        # leak into later trials.
        base_compile_timeout = settings.autotune_compile_timeout
        original_autotuner = self.autotuner

        self.autotuner.log(
            f"Best-of-K autotune: running {k} trials with seeds "
            f"[{base_seed}, {base_seed + k - 1}]"
        )

        trial_results: list[tuple[int, Config, float]] = []
        self._best_of_k_trials_read_replays = False
        self._best_of_k_trials_traced = False
        self._best_of_k_rebench_traced = False
        is_multi_shape = isinstance(self.args, _MultiShapeAutotuneArgs)
        cute_flash_search = bool(
            getattr(
                getattr(original_autotuner, "config_spec", None),
                "cute_flash_search_enabled",
                False,
            )
        )
        tolerate_transient_trial_failure = is_multi_shape or cute_flash_search
        try:
            for i in range(k):
                trial_seed = base_seed + i
                try:
                    settings.autotune_random_seed = trial_seed
                    settings.autotune_compile_timeout = base_compile_timeout
                    try:
                        trial_config, trial_low_water_perf = self._run_one_trial(
                            i,
                            k,
                            trial_seed,
                            skip_cache=skip_cache,
                        )
                    except exc.NoConfigFound:
                        if not tolerate_transient_trial_failure:
                            raise
                        self.autotuner.log(
                            f"Best-of-K trial {i + 1}/{k} found no valid config"
                        )
                        continue
                    if tolerate_transient_trial_failure and not math.isfinite(
                        trial_low_water_perf
                    ):
                        self.autotuner.log(
                            f"Best-of-K trial {i + 1}/{k} returned no finite timing"
                        )
                        continue
                    trial_results.append((i, trial_config, trial_low_water_perf))
                finally:
                    settings.autotune_random_seed = base_seed
                    settings.autotune_compile_timeout = base_compile_timeout
                    # Restore the cache wrapper's original autotuner so the
                    # finished trial's autotuner has no remaining strong
                    # refs once ``_run_one_trial``'s local scope unwinds.
                    # The provider's ``cleanup`` (run inside ``autotune``'s
                    # exit stack) breaks the search-provider-budget-hook
                    # cycle and drops the baseline tensors;
                    # ``_release_trial_state`` then returns the freed
                    # CUDA blocks to the driver pool before the next
                    # trial / the post-autotune ``_bench_steady`` runs.
                    self.autotuner = original_autotuner
                    self._release_trial_state()
        finally:
            self.autotuner = original_autotuner

        trial_results = [
            trial
            for trial in trial_results
            if trial[1] not in self._trial_faults.configs
        ]
        if not trial_results:
            raise exc.NoConfigFound

        # Final rebench: time each trial's returned config in a single fresh
        # benchmark round so we pick by an apples-to-apples measurement
        # rather than each trial's optimistic low-water mark.
        rebench_perfs = self._rebench_trial_configs(
            [config for (_, config, _) in trial_results]
        )
        if cute_flash_search and any(not math.isfinite(perf) for perf in rebench_perfs):
            failed_count = sum(not math.isfinite(perf) for perf in rebench_perfs)
            self.autotuner.log(
                f"{failed_count} CuTe-flash best-of-K finalist(s) failed the final "
                "rebenchmark; retrying once in a fresh round"
            )
            retry_perfs = self._rebench_trial_configs(
                [config for (_, config, _) in trial_results]
            )
            rebench_perfs = [
                retry if math.isfinite(retry) else original
                for original, retry in zip(rebench_perfs, retry_perfs, strict=True)
            ]
        if (is_multi_shape or cute_flash_search) and not any(
            math.isfinite(perf) for perf in rebench_perfs
        ):
            raise exc.NoConfigFound

        # The fresh provider may have just recognized an earlier
        # winner as a source alias. Even the all-inf fallback must skip it.
        eligible = [
            j
            for j, (_, config, _) in enumerate(trial_results)
            if config not in self._trial_faults.configs
        ]
        if not eligible:
            raise exc.NoConfigFound
        best_idx = min(
            eligible,
            key=lambda j: (
                rebench_perfs[j] if math.isfinite(rebench_perfs[j]) else math.inf
            ),
        )
        best_trial_idx, best_config, _ = trial_results[best_idx]
        best_perf = rebench_perfs[best_idx]

        low_water_summary = ", ".join(
            self._format_performance(perf) for _, _, perf in trial_results
        )
        rebench_summary = ", ".join(
            self._format_performance(perf) for perf in rebench_perfs
        )
        self.autotuner.log(
            f"Best-of-K complete: picked trial {best_trial_idx + 1}/{k} "
            f"(rebench perf={self._format_performance(best_perf)}); "
            f"per-trial low-water objectives: [{low_water_summary}]; "
            f"per-trial rebench objectives: [{rebench_summary}]"
        )
        return best_config

    def _rebench_trial_configs(self, configs: list[Config]) -> list[float]:
        """Benchmark K candidate configs in a single fresh autotuner round.

        Returns one scalar objective per input config, in input order. Used to pick
        the best-of-K winner without trusting each trial's own optimistic
        ``best_perf_so_far`` low-water mark, which can be inflated by a
        single fast outlier timing during the search.

        The rebench autotuner is scoped to a private helper so it becomes
        unreachable as soon as we return; ``_release_trial_state`` then
        releases CUDA memory before the caller proceeds to the
        post-autotune ``_bench_steady`` measurement.
        """
        perfs = self._run_rebench_round(configs)
        self._release_trial_state()
        return perfs

    def _run_rebench_round(self, configs: list[Config]) -> list[float]:
        """Build the rebench autotuner, time the configs, return their perfs.

        Scoped to its own frame so the rebench autotuner becomes
        unreachable when this returns and the caller's
        ``_release_trial_state`` pass can return its CUDA blocks to the
        driver pool. Note that ``benchmark_provider.cleanup`` (called in
        the ``finally`` below) is what actually drops the provider's
        baseline tensors and breaks the search-provider-budget-hook
        reference cycle; this helper just controls scope so the released
        memory is reclaimed before the caller's ``empty_cache`` runs.
        """
        assert self._autotuner_factory is not None
        rebench_autotuner = self._autotuner_factory()
        if self._trial_faults is not None and isinstance(rebench_autotuner, BaseSearch):
            rebench_autotuner._faulted = self._trial_faults.next_stage()
        # ``_prepare`` constructs the ``benchmark_provider``; ``setup`` /
        # ``cleanup`` bracket the provider's lifetime. Mirror the lifecycle
        # ``BaseSearch.autotune`` runs internally, its timers' L2 flush
        # sweep included (``autotune_l2_flush_sweep``).
        with l2_flush_sweep(rebench_autotuner.settings.autotune_l2_flush_sweep):
            try:
                rebench_autotuner._prepare()
                provider = rebench_autotuner.benchmark_provider
                provider.setup()
                try:
                    # Prefer the finer timer even if only one trial crossed
                    # the timing threshold.
                    if isinstance(provider, LocalBenchmarkProvider):
                        if self._best_of_k_trials_read_replays:
                            # benchmark_batch gives each finalist the same
                            # fallback as a candidate's first reading. A failed
                            # launch capture uses events and a failed batch uses
                            # single replays. Both include launch overhead.
                            # Other finalists keep their batched readings.
                            provider.replay_search_candidates = True
                        elif (
                            isinstance(rebench_autotuner, BaseSearch)
                            and self._best_of_k_trials_traced
                        ):
                            # Probe after setup. A failed initial probe leaves
                            # the profiler attached, so restart the worker and
                            # time the whole round with events.
                            if rebench_autotuner._kernel_timer_usable():
                                provider.trace_search_candidates = True
                                self._best_of_k_rebench_traced = True
                            elif self._best_of_k_rebench_traced:
                                # The retry can only replace readings on
                                # the same scale as the first pass.
                                return [math.inf] * len(configs)
                            else:
                                provider.restart_profiled_benchmark_worker()
                                self._best_of_k_trials_traced = False
                    results = rebench_autotuner.benchmark_batch(
                        configs, desc="Best-of-K rebench"
                    )
                finally:
                    provider.cleanup()
            finally:
                # (``_prepare`` seeded the global RNG; also when the setup or
                # the cleanup raised)
                rebench_autotuner._restore_caller_random_state()
        return [r.perf for r in results]


class _UncachedAutotuneCache(AutotuneCacheBase):
    """Keep trial orchestration for bindings that cannot persist tuning results."""

    _supports_fresh_bindings = True

    def _search_policy_allows_cache_io(self) -> bool:
        return False

    def get(self) -> Config | None:
        raise AssertionError("uncached tuning must not read a cache")

    def put(self, config: Config) -> None:
        raise AssertionError("uncached tuning must not write a cache")

    def _get_cache_key(self) -> CacheKeyBase:
        raise AssertionError("uncached tuning must not construct a cache key")

    def _list_cache_entries(self) -> Sequence[tuple[str, CacheKeyBase]]:
        raise AssertionError("uncached tuning must not list cache entries")
