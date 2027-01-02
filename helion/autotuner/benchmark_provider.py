from __future__ import annotations

import abc
import ast
from collections import Counter
from collections import OrderedDict
import contextlib
import contextvars
import copy
import dataclasses
import datetime
import functools
import gc
import hashlib
import itertools
from itertools import count
import json
import logging
import math
from math import inf
import os
import pickle
import sys
import tempfile
import time
from types import FunctionType
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import NoReturn
from typing import TypeVar
from typing import cast
import uuid
import weakref

import sympy
import torch
import torch.distributed as dist
from torch.utils._pytree import keystr
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_flatten_with_path
from torch.utils._pytree import tree_leaves
from torch.utils._pytree import tree_map_only
from torch.utils._pytree import tree_unflatten

from .. import exc
from .._compat import is_hip
from .._process_state import outside_of_searches
from ..runtime.config import Config
from ..runtime.config import _config_key
from ..runtime.config import _ConfigObjectIdentity
from ..runtime.config import _copy_config_structure
from ..runtime.config_cache import ConfigCache
from ..runtime.config_cache import ConfigSet
from ..runtime.config_cache import _stored_config
from ..runtime.precompile_shim import already_compiled
from ..runtime.precompile_shim import already_compiled_fail
from ..runtime.precompile_shim import cached_compile_failure_error
from ..runtime.precompile_shim import make_precompiler
from ..runtime.settings import _env_get_bool
from ..runtime.triton.launcher import HIP_DISPATCH_REFUSED
from .accuracy import DEFAULT_TOL
from .accuracy import AccuracyCheck
from .accuracy import Range
from .accuracy import RoundoffLimits
from .accuracy import TimeLimit
from .accuracy import assert_close as _assert_close
from .accuracy import effective_fp8_accuracy
from .accuracy import entirely_nan
from .accuracy import float_distance
from .accuracy import fp4_bytes
from .accuracy import has_fractions
from .accuracy import in_float64
from .accuracy import is_fp8_dtype
from .accuracy import poison_cached_device_memory
from .accuracy import relative_l2_disagreement
from .accuracy import roundoff_limits
from .accuracy import same_values
from .accuracy import shake
from .accuracy import step_toward_zero
from .accuracy import tensor_dtypes
from .accuracy import unlisted_allocator_backend
from .accuracy import widened
from .benchmark_job import AccuracyCheckJob
from .benchmark_job import AccuracyCheckResult
from .benchmark_job import BenchmarkJob
from .benchmark_job import CompiledFunctionLoadError
from .benchmark_job import KernelTimerProbeJob
from .benchmark_job import ShapeMatchedBaselineJob
from .benchmark_job import ShapeMatchedBaselineResult
from .benchmark_job import _cuda_device_of
from .benchmark_job import _load_uncached_baseline_output
from .benchmark_job import merge_shape_matched_baseline
from .benchmark_job import (
    release_phase_benchmark_cache as _worker_release_phase_benchmark_cache,
)
from .benchmark_job import strip_primary_baseline_leaves
from .benchmark_prelude import BenchmarkPrelude
from .benchmark_prelude import PreludeFailed
from .benchmark_prelude import PreludeRefused
from .benchmark_prelude import PreludeUnsupported
from .benchmark_prelude import active_prelude
from .benchmark_worker import PHASE_COMPILED
from .benchmark_worker import BenchmarkCompileTimeout
from .benchmark_worker import BenchmarkSubprocessError
from .benchmark_worker import BenchmarkTimeout
from .benchmark_worker import BenchmarkWorker
from .benchmark_worker import BenchmarkWorkerUnkillable
from .benchmark_worker import job_phase
from .benchmarking import _BATCH_MEMORY_FRACTION
from .benchmarking import _BENCHMARK_CUDAGRAPH_ENV
from .benchmarking import PRELUDE_REGIMES
from .benchmarking import SEARCH_REPLAY_BATCH_US
from .benchmarking import KernelTraceUnreadable
from .benchmarking import ReplayTimerArgs
from .benchmarking import _cudagraph_unavailable_reason
from .benchmarking import _resolve_l2_flush_mode
from .benchmarking import clear_jit_fast_path_caches
from .benchmarking import do_bench
from .benchmarking import do_bench_generic
from .benchmarking import final_selection_l2_flush_mode
from .benchmarking import final_selection_second_regime
from .benchmarking import interleaved_bench
from .benchmarking import l2_flush_sweep_enabled
from .benchmarking import synchronize_device
from .handoff import _active_handoff
from .input_banks import InputBankError
from .input_banks import InputBankMemoryError
from .input_banks import _tensor_operands
from .input_banks import check_input_bank_mode
from .input_banks import tensor_storage_bytes
from .kernel_args import ArgsSnapshot
from .kernel_args import _clone_args
from .kernel_args import _input_tree_leaves
from .kernel_args import _leaf_paths
from .kernel_args import _make_portable_args
from .kernel_args import _nodes_with_paths
from .kernel_args import _NotPortable
from .kernel_args import path_order
from .kernel_args import release_private_kernel_args
from .kernel_args import signal_pad_places
from .kernel_args import symmetric_tensors
from .kernel_args import without_signal_pads
from .logger import SUPPRESSED_TRITON_CODE_MSG
from .logger import AutotuneLogEntry
from .logger import capture_output
from .logger import classify_triton_exception
from .logger import format_triton_compile_failure
from .logger import log_candidate_compile_failure
from .logger import log_generated_triton_code_debug
from .logger import match_device_out_of_memory
from .logger import match_unrecoverable_runtime_error
from .logger import maybe_dump_triton_failure
from .logger import restored_from_worker
from .logger import runtime_error_message
from .precompile_future import PrecompileContext
from .precompile_future import PrecompileFuture
from .precompile_future import _detach_error
from .precompile_future import _ExtractedLaunchArgs
from .precompile_future import _PrecompileWorkerUnkillable
from .precompile_future import _serialize_compiled_fn
from .progress_bar import iter_with_progress
from .render_pool import DEFAULT_MAX_JOBS as _RENDER_POOL_DEFAULT_MAX_JOBS
from .render_pool import CudaDeviceFacts
from .render_pool import RenderAhead
from .render_pool import shape_env_state
from .tensor_serialization import save_tensor_tree
from helion._dist_utils import all_gather_object
from helion._dist_utils import all_ranks_agree
from helion._dist_utils import is_symm_mem_tensor
from helion._dist_utils import sync_object

_Key = TypeVar("_Key")

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import MutableMapping
    from collections.abc import MutableSet
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    # Changes some of the arguments ahead of a run.
    _Move = Callable[[Sequence[torch.Tensor]], None]
    # Takes some tensors from the output and the arguments that a run left.
    _Pick = Callable[[object, Sequence[object]], Mapping[_Key, object]]

    from .._compiler.backend import Backend
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import CompiledConfig
    from ..runtime.kernel import Kernel
    from ..runtime.settings import Settings
    from . import ConfigSpec
    from .base_cache import AutotuneCacheBase
    from .base_search import BaseAutotuner
    from .base_search import _AutotunableKernel
    from .logger import AutotuningLogger
    from .metrics import AutotuneMetrics
    from .precompile_future import SerializedCompiledFunction
    from .render_pool import RenderFuture


# True while the autotuner compiles configs to measure them (a search's
# reference baseline and candidates, a best-of-K rebench, AOT measurement).  A
# BoundKernel keys the specializations a compiled config's code needs (the
# hint-sized CuTe reduction extents) only outside it, so configs that are
# measured but not picked add no cache-key facts.
_SEARCHING_CANDIDATES: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_SEARCHING_CANDIDATES", default=False
)


def _bools_and_integers(tensors: Mapping[_Key, object]) -> dict[_Key, torch.Tensor]:
    return {
        key: t
        for key, t in tensors.items()
        if isinstance(t, torch.Tensor) and not has_fractions(t)
    }


def _an_integer_shares_memory(tensors: Sequence[torch.Tensor]) -> bool:
    names = Counter(t.untyped_storage()._cdata for t in tensors)
    shared = (t for t in tensors if names[t.untyped_storage()._cdata] > 1)
    return any(not has_fractions(t) for t in shared)


@contextlib.contextmanager
def _searching_candidates() -> Iterator[None]:
    token = _SEARCHING_CANDIDATES.set(True)
    try:
        yield
    finally:
        _SEARCHING_CANDIDATES.reset(token)


# True while ``Kernel.autotune_multi`` installs its shared winner on every
# case's binding: a config the search produced, which a case's shape may
# normalize differently from the anchor's, so normalization gives it none of
# the warnings a provided config gets.
_INSTALLING_SHARED_WINNER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_INSTALLING_SHARED_WINNER", default=False
)


@contextlib.contextmanager
def _installing_shared_winner() -> Iterator[None]:
    token = _INSTALLING_SHARED_WINNER.set(True)
    try:
        yield
    finally:
        _INSTALLING_SHARED_WINNER.reset(token)


class _SearchedCases:
    """The bindings of ``kernel`` that a search tunes, each with its arguments, for the
    callers that can go on at others (``BoundKernel.autotune``, ``Kernel.autotune_multi``)."""

    def __init__(
        self,
        kernel: Kernel[Any],
        cases: Sequence[tuple[BoundKernel[Any], tuple[object, ...]]],
        generation: int,
        stays: bool = False,
    ) -> None:
        """``generation``: the kernel's when the arguments were bound and keyed.
        ``stays``: the caller takes a config for these bindings, whatever code shows."""
        self.kernel = kernel
        self.stays = stays
        self.cases = list(cases)
        self._searched = [bound for bound, _ in cases]
        self._generation = generation
        # That of the autotuner which the backend has selected, for the winner of the
        # search that follows (``AutotuneCacheBase._save_for_left_search``).
        self.cache: AutotuneCacheBase | None = None
        # Whether an autotuner of another kind runs the search, which can hand it on to
        # caches of its own.
        self.takes_a_cache = False

    def run_by(self, autotuner: BaseAutotuner) -> None:
        """The backend has selected ``autotuner`` for this search."""
        # Not at module level: these imports are circular.
        from .base_cache import AutotuneCacheBase
        from .base_search import BaseSearch

        cached = isinstance(autotuner, AutotuneCacheBase)
        self.cache = autotuner if cached else None
        self.takes_a_cache = not cached and not isinstance(autotuner, BaseSearch)

    @contextlib.contextmanager
    def asked_by(self, cache: AutotuneCacheBase) -> Iterator[None]:
        """While ``cache`` tunes its kernel, in this search or in another one inside of it.
        That one is not left where the arguments of this one are moved."""
        if self.takes_a_cache and self.tunes(cache.kernel):
            self.cache, self.takes_a_cache = cache, False
            try:
                yield
            finally:
                self.takes_a_cache = True
        elif self.cache is cache:
            yield
        else:
            with _outside_of_the_search():
                yield

    def tunes(self, kernel: _AutotunableKernel) -> bool:
        """Whether this is a search of ``kernel``, not one around it."""
        return any(kernel is bound for bound in self._searched)

    def rebind(self) -> list[BoundKernel[Any]]:
        """The bindings that the arguments have by now.  (One that the kernel does not
        cache stays.)"""
        for index, (bound, args) in enumerate(self.cases):
            if bound._cache_managed:
                self.cases[index] = (self.kernel.bind(args), args)
        return [bound for bound, _ in self.cases]

    def stay(self) -> bool:
        """Whether the arguments still have the bindings that the search tunes.  Only a new
        key can change that.  (While torch.compile runs, every bind makes a binding.)"""
        generation = self.kernel._specialization_generation
        if (
            self.stays
            or generation == self._generation
            or torch.compiler.is_compiling()
        ):
            return True
        if self.rebind() != self._searched:
            return False
        # (Not before: a bind can raise, and the next config asks again then.)
        self._generation = generation
        return True

    def keyed_anew(self) -> bool:
        """Whether code published a key since, so that the autotune cache has the winner
        for these arguments under another key now, whatever bindings they have."""
        generation = self.kernel._specialization_generation
        return generation != self._generation and (
            self.stays or not torch.compiler.is_compiling()
        )


_SEARCHED_CASES: contextvars.ContextVar[_SearchedCases | None] = contextvars.ContextVar(
    "_SEARCHED_CASES", default=None
)


class _ArgumentsLeftBinding(BaseException):
    """A key that a render of the search published gives its arguments another binding.
    With dynamic shapes, two calls of

        for tile in hl.tile(x.size(0)):
            out[tile, :] = x[tile, :]

    share one until a config stores by box, whose code is right only where ``out`` has as
    many rows as ``x``.  Unwinds the search as ``_RetryMultiShapeOnEvents`` does.

    Also for a config of the autotune cache that published a key and was refused then: its
    arguments have another entry there, and maybe the same bindings."""

    def __init__(self, cache: AutotuneCacheBase | None) -> None:
        super().__init__()
        self.cache = cache


@contextlib.contextmanager
def _searching_for(cases: _SearchedCases | None) -> Iterator[None]:
    token = _SEARCHED_CASES.set(cases)
    try:
        yield
    finally:
        _SEARCHED_CASES.reset(token)


def _require_arguments_stay(kernel: _AutotunableKernel) -> None:
    """Leave the search whose arguments the code that was just compiled for ``kernel``
    does not serve: called ahead of its launch."""
    cases = _SEARCHED_CASES.get()
    if cases is not None and cases.tunes(kernel) and not cases.stay():
        raise _ArgumentsLeftBinding(cases.cache)


class _LeftSearch(NamedTuple):
    """A search that left its binding, for the one that goes on at another
    (``Kernel._search_on``): the cache that gets that one's winner as well, and when the
    budget of both began."""

    cache: AutotuneCacheBase | None
    budget_start: float | None


# When the search that was left started, for the budget of the one that follows it.
_BUDGET_START: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "_BUDGET_START", default=None
)


@contextlib.contextmanager
def _budget_since(start: float | None) -> Iterator[None]:
    token = _BUDGET_START.set(start)
    try:
        yield
    finally:
        _BUDGET_START.reset(token)


@contextlib.contextmanager
def _outside_of_the_search() -> Iterator[None]:
    """For the application's functions, such as ``autotune_baseline_fn``, which can call or
    tune other kernels.  Theirs are searches of their own, and the configs that they get are
    no candidates of this one.

    It keeps the temporary directory, the settings and the generator of the search, which
    ``outside_of_searches`` takes off.  ``autotune_benchmark_fn`` needs them, as it launches
    the candidates, and ``autotuner_fn``, which makes the search."""
    token = _SEARCHING_CANDIDATES.set(False)
    try:
        with _searching_for(None), _budget_since(None):
            yield
    finally:
        _SEARCHING_CANDIDATES.reset(token)


def _take_budget_start() -> float:
    """When the budget of a search starts, for the first search that asks (each trial of
    best-of-K has a budget of its own)."""
    start = _BUDGET_START.get()
    _BUDGET_START.set(None)
    return time.perf_counter() if start is None else start


MultiShapeAggregation = Literal["geomean", "max"]
MultiShapeReference = Literal["default", "baseline"] | None
_SUCCESSFUL_BENCHMARK_STATUSES = frozenset(("ok", "deduplicated"))
_COMPILER_SEED_TIMEOUT_RETRY_LIMIT = 1
# Measured launches of the one retry a timed-out default config gets when
# the kernel's ConfigSpec sets no compiler-seed retry count of its own.
_DEFAULT_CONFIG_TIMEOUT_RETRY_REPETITIONS = 3
_COMPILE_CONFIG_FAILURE_SOURCE_DOMAIN = b"helion.compile_config_failure.v1\0"
# An allocator backend whose accuracy-judged runs get no poison is named
# once per process (``LocalBenchmarkProvider._warn_unpoisoned_allocator``).
_unpoisoned_allocator_warned = False
# How many configs the accuracy baseline may try, counting the autotuning
# reference config itself, before giving up (see _compute_reference_baseline).
_MAX_REFERENCE_BASELINE_ATTEMPTS = 4
# Configs sampled from the search space and tried for the accuracy baseline
# when the compiler refuses the autotuning reference config (and every shrink
# of it): a kernel whose conservative lowering a backend declines can still
# have configs that run.  A sampled config the backend refuses in code
# generation (``_refused_in_codegen``) reaches no compiler and does not count.
_MAX_SAMPLED_BASELINE_ATTEMPTS = 8
# How many configs the accuracy baseline samples in all, refused ones
# included: a refusal costs one code generation and no compile, and a count,
# unlike a time, is reached by every rank of a distributed search together
# (``_run_reference_or_sampled_baseline``).
_MAX_SAMPLED_BASELINE_DRAWS = 64
# The relative L2 difference the execution default's outputs (and the
# arguments it mutates) may show against the autotuning reference config's
# before the search is refused (``_compute_reference_baseline``): two correct
# lowerings differ in accumulation order and bf16 roundings (1e-3 or so), a
# lowering that lost or misread a term by about 1.
BASELINE_CONSISTENCY_MAX_RELATIVE_L2 = 0.05
# An output on which the two disagree further is nothing but rounding errors if it is at
# most this many times what a rounding step of the inputs changes in it, and at most this
# squared times what an eager run gives (a sum of 65,536 numbers one after the other has
# up to 3 times the errors of ``torch.sum``), and at least this squared times what it is
# in float64.  So many steps are tried (``LocalBenchmarkProvider._differ_by_rounding``).
_ROUNDING_MARGIN = 4
_ROUNDING_RUNS = 4
# How long each run of the kernel's own Python may take for it.
_EAGER_SECONDS = 5.0


def _benchmark_status_succeeded(status: str) -> bool:
    return status in _SUCCESSFUL_BENCHMARK_STATUSES


def _benchmark_result_has_reading(result: BenchmarkResult) -> bool:
    """Whether a result of ``benchmark`` holds a reading: a status that
    succeeded and a finite, positive time. A joint result has a reading
    only where every shape's result holds one, and an abandoned batch hands
    on a result without one as a failure (``_abandoned_batch_reading``)."""
    return (
        _benchmark_status_succeeded(result.status)
        and math.isfinite(result.perf)
        and result.perf > 0
    )


def _abandoned_batch_reading(result: BenchmarkResult) -> IsolatedBenchmarkTiming:
    """A result of ``benchmark`` in the form of
    ``BenchmarkWorkerUnkillable.batch_results``: its reading, or the failure
    of a config without one (a timeout, else an error, as a joint result
    counts a shape's)."""
    if result.status == "timeout":
        return IsolatedBenchmarkFailure("timeout")
    if _benchmark_result_has_reading(result):
        return result.perf
    return IsolatedBenchmarkFailure("error")


class _SharedCopyFailure(Exception):
    """All ranks have agreed to skip the candidate. Only the failing
    rank has an error to report.
    """

    def __init__(self, local: Exception | None) -> None:
        super().__init__(local)
        self.local = local


class _NotRestored(exc.AutotuneError):
    """A search leaves the caller's arguments with what its candidates wrote."""


def _versions(tensors: Sequence[torch.Tensor]) -> list[tuple[int, int]]:
    """The ids of the tensors of an argument and their version counters, which
    PyTorch's in-place ops advance, also where they write the values that a tensor
    holds. (An inference tensor has none.)"""
    return [
        (id(tensor), 0 if tensor.is_inference() else tensor._version)
        for tensor in tensors
    ]


def _leaf_versions(args: Sequence[object]) -> list[list[tuple[int, int]]]:
    return [_versions(_tensor_operands((leaf,))) for leaf in tree_flatten(args)[0]]


def _values_changed(
    old: object,
    new: object,
    equal: Callable[[torch.Tensor, torch.Tensor], bool] = lambda new, old: torch.equal(
        fp4_bytes(new), fp4_bytes(old)
    ),
) -> bool:
    """Whether a run changed a tensor of an argument, ``new`` being the copy of
    ``old`` that it ran on."""
    for old_leaf, new_leaf in zip(
        _input_tree_leaves(old), _input_tree_leaves(new), strict=True
    ):
        if not (
            isinstance(old_leaf, torch.Tensor) and isinstance(new_leaf, torch.Tensor)
        ):
            continue
        try:
            # torch.equal finds a tensor holding a NaN different from itself, so
            # such an input counts as written and the accuracy check compares it
            # (a NaN matches a NaN).
            unchanged = equal(new_leaf, old_leaf)
        except RuntimeError as error:
            # Without memory for the comparison, or on a device in a bad state,
            # nothing is known.
            if _baseline_failure_is_oom(error) or _baseline_failure_is_unrecoverable(
                error
            ):
                raise
            # Keep the existing device-specific equality fallback.
            unchanged = True
        if not unchanged:
            return True
    return False


def _baseline_failure_is_unrecoverable(error: BaseException) -> bool:
    """Whether a baseline attempt left a spawned worker unaccounted for
    or failed with an unrecoverable runtime error. The device may
    be in a bad state, so the search stops instead of trying another
    config.  ``_run_baseline_config`` reports such an error as
    ``exc.InvalidConfig`` *from* it; every other ``exc.InvalidConfig`` -- a
    config the compiler refuses (the cute backend declines a config at
    compile time for a resident-storage or vector-width rule, as the
    candidate path skips it) -- is a failure the next config recovers from."""
    if isinstance(
        error, _PrecompileWorkerUnkillable
    ) or match_unrecoverable_runtime_error(error):
        return True
    cause = error.__cause__
    return isinstance(cause, BaseException) and match_unrecoverable_runtime_error(cause)


def _baseline_failure_is_oom(error: BaseException) -> bool:
    """Whether a baseline attempt failed due to transient device OOM (including
    an ``exc.InvalidConfig`` wrapper raised *from* an OOM error)."""
    if match_device_out_of_memory(error):
        return True
    cause = error.__cause__
    return isinstance(cause, BaseException) and match_device_out_of_memory(cause)


# Cap on in-process shape-matched baselines retained in GPU memory (primary
# baseline excluded from eviction; subprocess checks run in the benchmark
# worker or serialize to disk and release any in-memory copy immediately).
_MAX_CACHED_SHAPE_MATCHED_BASELINES = 8
# Maximum number of transient-OOM retries per shape key before permanently
# marking the key failed so a persistently OOMing shape does not recompile
# templates on every candidate.
_MAX_SHAPE_MATCHED_OOM_RETRIES = 2


def _free_failed_attempt(error: BaseException) -> None:
    """Free the clones a failed baseline attempt ran on, once the handler of
    its error has ended (until Python 3.11 a handler keeps the traceback of
    the exception it handles): drop the tracebacks that hold them
    (``_detach_error``) and collect, since arguments with a cycle of
    their own (a record and a callback that returns it) leave a clone that
    only the collector frees."""
    _detach_error(error, sys.exc_info()[1])
    gc.collect()


def _launch_has_too_many_programs(error: BaseException) -> bool:
    """Whether a baseline attempt was refused for the size of its grid (the
    launcher's ``HIP_DISPATCH_REFUSED``).  A smaller block size only adds
    programs, so the reference config does not shrink for it; the sampled
    configs, larger blocks among them, are tried instead."""
    return HIP_DISPATCH_REFUSED in runtime_error_message(error)


def _raised_by_host_code(error: Exception, compiled: object) -> bool:
    """Whether ``error``, from a run of a config's ``compiled`` function, is
    the kernel's own for the call's arguments rather than the config's: the
    host code raised it outside every launch, and it is none of the errors a
    config or the device is expected to fail with
    (``classify_triton_exception``: out of memory or resources, an
    unrecoverable runtime error, the guard of a config laid out for a smaller
    power-of-2 bucket, ``logger.HINT_BUCKET_REFUSAL``).  A failed ``assert``
    of the kernel and a host statement whose call refuses its arguments
    raise so, as they do in a call that does not autotune.

    A launch is a call of the host function's ``_launcher``, by the host
    function or by a helper that it hands the launcher to: a frame below
    the host function's in the traceback that runs the launcher's code.  A
    function without a ``_launcher`` function to tell a launch by (an
    external kernel's) may launch in any call it makes, so only an error
    that its own frame raises counts."""
    if not isinstance(compiled, FunctionType):
        return False
    traceback = error.__traceback__
    while traceback is not None and traceback.tb_frame.f_code is not compiled.__code__:
        traceback = traceback.tb_next
    if traceback is None:
        return False
    called = traceback.tb_next
    if called is not None:
        launcher = traceback.tb_frame.f_locals.get("_launcher")
        if not isinstance(launcher, FunctionType):
            return False
        while called is not None:
            if called.tb_frame.f_code is launcher.__code__:
                return False
            called = called.tb_next
    return classify_triton_exception(error) == "raise"


class _BaselineAttemptError(Exception):
    """A baseline attempt that failed before or in its run. An earlier worker
    retired this config or its compiled kernel, or its precompile
    subprocess did not live to report -- killed past
    ``autotune_compile_timeout`` (``timed_out``) rather than compiled
    in-process without a deadline, or dead from a signal or failed without
    a result (a crash in the backend compiler) rather than repeated
    in-process, where it would end the autotune -- or it reported a failure
    this process could not read, or, in a distributed search, a compile error
    where a peer rank's finished, or a peer rank failed the attempt
    (``_shared_baseline_failure``).  ``back_off``: a smaller config may avoid
    it (``_can_back_off_baseline``); when every attempt of the autotuning
    reference config timed out, the baseline tries no sampled configs
    (``_run_reference_or_sampled_baseline``)."""

    def __init__(
        self, reason: str, *, back_off: bool = True, timed_out: bool = False
    ) -> None:
        super().__init__(reason)
        self.back_off = back_off
        self.timed_out = timed_out


class _BaselineAttemptFailure(NamedTuple):
    """How a baseline attempt failed on one rank, before or in its run, as the
    ranks of a distributed search share it (``_shared_baseline_failure``)."""

    reason: str
    # Whether a smaller config may avoid it (``_can_back_off_baseline``), by
    # the rank's own classification of the error.
    back_off: bool
    # A precompile killed past the deadline.
    timed_out: bool = False
    # The compile error a precompile reported.
    reported: bool = False
    # A spawned precompile may still hold the device. No rank can retry.
    unconfirmed_worker: bool = False

    @staticmethod
    def of(
        error: Exception, back_off: bool, reported: bool = False
    ) -> _BaselineAttemptFailure:
        own = isinstance(error, _BaselineAttemptError)
        return _BaselineAttemptFailure(
            reason=str(error)
            if own
            else f"{type(error).__name__}: {runtime_error_message(error)}",
            back_off=back_off,
            timed_out=own and error.timed_out,
            reported=reported,
            unconfirmed_worker=isinstance(error, _PrecompileWorkerUnkillable),
        )

    def on_a_peer(self, back_off: bool) -> _BaselineAttemptError:
        """The attempt's failure on a rank whose peer failed it so, backing
        off as the ranks decided (``back_off``)."""
        return _BaselineAttemptError(
            f"on a peer rank, {self.reason}",
            back_off=back_off,
            timed_out=self.timed_out,
        )


def _refused_in_codegen(error: Exception) -> bool:
    """Whether ``error``, which this process's ``compile_config`` raised for a
    baseline attempt (``_compile_baseline_config``), is the backend refusing
    the config in code generation, before any compiler ran:
    ``exc.BackendUnsupported`` (the cute backend declines a lane loop whose
    barrier it cannot place) or ``exc.InvalidConfig`` (a config rule).  It
    goes by the error's type and by where the error arose:
    ``classify_autotune_exception`` does not tell a refusal from a bug (the
    cute backend warns on both, Triton's classification raises on
    ``exc.BackendUnsupported``), and the same types raised by an attempt's
    run (at a launch, which can follow its compile) are not code
    generation's."""
    return isinstance(error, (exc.BackendUnsupported, exc.InvalidConfig))


def _leaf_names(tree: object, prefix: str) -> list[str]:
    """A name for each leaf of the flattened ``tree``: ``prefix`` and the
    leaf's path in it (``output[1]``), or its index among the leaves
    (``output leaf 1``) where a pytree node type registered without keys
    gives no paths (``tree_flatten_with_path`` raises for it)."""
    try:
        return [
            f"{prefix}{keystr(path)}" for path, _leaf in tree_flatten_with_path(tree)[0]
        ]
    except ValueError:
        return [f"{prefix} leaf {index}" for index in range(len(tree_flatten(tree)[0]))]


def _compile_config_failure_source_hash(config: Config) -> str:
    """Return a stable ledger identity when compilation produced no callable."""
    canonical = json.dumps(config.config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(
        _COMPILE_CONFIG_FAILURE_SOURCE_DOMAIN + canonical.encode("utf-8")
    ).hexdigest()


@dataclasses.dataclass
class _MultiShapeAutotuneArgs:
    """Private carrier that keeps existing autotuners anchored to one args tuple."""

    cases: tuple[tuple[BoundKernel, tuple[object, ...]], ...]
    aggregation: MultiShapeAggregation
    relative_to: MultiShapeReference
    cache_tag: str | None
    workload_key: tuple[object, ...]
    reference_latencies: tuple[float, ...] | None = None
    measurements: dict[object, tuple[tuple[float, ...], float, tuple[str, ...]]] = (
        dataclasses.field(default_factory=dict)
    )
    defer_selected_log: bool = False
    search_started: bool = False
    found_valid_config: bool = False
    allow_resident_timing: bool = False
    # A later search stage reuses both the shape's reference and its clock.
    batched_reference_cases: tuple[int, ...] = ()
    # The numbers of the cases in the caller's ``arg_sets``, where one was left out.
    arg_set_indices: tuple[int, ...] = ()
    # Only the slots whose registered ranges differ between bindings.
    block_bounds: tuple[tuple[int, int, int], ...] = ()
    forced_fields: frozenset[str] = frozenset()

    def fit_seed(self, spec: ConfigSpec, seed: Config) -> Config | None:
        if not self.block_bounds:
            return seed
        try:
            return _materialize_multi_shape_config(spec, seed, self)
        except exc.InvalidConfig:
            # A failed proposal has no role in the shortlist.
            return None

    def admits_blocks(self, config: Config) -> bool:
        return all(
            low <= config.block_sizes[index] <= high
            for index, low, high in self.block_bounds
        )

    def name(self, case_index: int) -> str:
        """The case in messages, as the caller of ``Kernel.autotune_multi`` counts."""
        if self.arg_set_indices:
            case_index = self.arg_set_indices[case_index]
        return f"arg_sets[{case_index}]"

    def __len__(self) -> int:
        return len(self.cases[0][1])

    def __getitem__(self, index: int | slice) -> object:
        return self.cases[0][1][index]


class _RetryMultiShapeOnEvents(BaseException):
    """A valid candidate could not use the shape's clock. Unwind the search
    without candidate-error suppression or writing a provisional winner."""


def _resident_baseline_graphs(
    settings: Settings, device: torch.device, backend: Backend | None
) -> bool:
    """Whether a short multi-input baseline can use resident, in-process CUDA replays."""
    return (
        settings.autotune_benchmark_subprocess is False
        and device.type == "cuda"
        # A capture miss can restart the search. Keep budgeted searches on
        # their ordinary timer, including backends' implicit cheaper efforts.
        and settings.autotune_effort == "full"
        and settings.autotune_budget_seconds is None
        and not settings.autotune_handoff
        and not settings.autotune_l2_flush_sweep
        and _resolve_l2_flush_mode(None) == "off"
        # Respect an explicit choice of ordinary events or global graph timing.
        and _BENCHMARK_CUDAGRAPH_ENV not in os.environ
        and (backend is None or backend.get_do_bench() in (None, do_bench))
        and _active_handoff.get() is None
        # NVIDIA only: HIP graphs are captured as well
        # (``_cudagraph_unavailable_reason``), but this clock's batches and its
        # restart on a capture miss have not run on ROCm.
        and torch.version.hip is None
        and _cudagraph_unavailable_reason() is None
    )


def _aggregate_values(
    values: Sequence[float], aggregation: MultiShapeAggregation
) -> float:
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        return inf
    if aggregation == "max":
        return max(values)
    return math.exp(math.fsum(math.log(value) for value in values) / len(values))


def _aggregate_multi_shape_timings(
    timings: Sequence[float],
    *,
    aggregation: MultiShapeAggregation,
    references: Sequence[float] | None,
) -> float:
    """Reduce per-shape timings to the scalar objective used by searches."""
    raw = _aggregate_values(timings, aggregation)
    if references is None or not math.isfinite(raw):
        return raw
    if len(timings) != len(references) or not math.isfinite(
        _aggregate_values(references, aggregation)
    ):
        return inf
    ratios = [
        timing / reference
        for timing, reference in zip(timings, references, strict=True)
    ]
    return _aggregate_values(ratios, aggregation)


def _format_multi_shape_measurement(
    args: _MultiShapeAutotuneArgs,
    config: Config,
    timings: Sequence[float],
    aggregate: float,
    *,
    selected: bool,
    statuses: Sequence[str] | None = None,
) -> str:
    """Format one joint result with enough detail to explain its objective."""
    references = args.reference_latencies
    rows = []
    for index, ((_, case_args), timing) in enumerate(
        zip(args.cases, timings, strict=True)
    ):
        leaves, _ = tree_flatten(case_args)
        tensor_shapes = [
            tuple(value.shape) for value in leaves if torch.is_tensor(value)
        ]
        shape_text = f" tensor_shapes={tensor_shapes}" if tensor_shapes else ""
        status = statuses[index] if statuses is not None else "ok"
        succeeded = _benchmark_status_succeeded(status)
        if not succeeded or not math.isfinite(timing) or timing <= 0:
            row = f"{args.name(index)}{shape_text}: status={status}"
            if math.isfinite(timing):
                row += f", latency={timing:.6f} ms"
        else:
            row = f"{args.name(index)}{shape_text}: latency={timing:.6f} ms"
            if status != "ok":
                row += f", status={status}"
        if (
            references is not None
            and succeeded
            and math.isfinite(timing)
            and timing > 0
        ):
            reference = references[index]
            row += (
                f", {args.relative_to} reference={reference:.6f} ms"
                f", ratio={timing / reference:.6f}x"
            )
        rows.append(row)

    if not math.isfinite(aggregate):
        objective = "rejected"
    elif references is None:
        objective = f"{args.aggregation}(latencies)={aggregate:.6f} ms"
    else:
        objective = (
            f"{args.aggregation}(latency ratios vs {args.relative_to})={aggregate:.6f}x"
        )
    if selected:
        details = "\n  ".join([*rows, f"objective: {objective}"])
        return f"Selected multi-shape config {config}:\n  {details}"
    return f"Multi-shape candidate {config}: {'; '.join([*rows, f'objective: {objective}'])}"


def _format_selected_multi_shape_measurement(
    args: _MultiShapeAutotuneArgs, config: Config
) -> str | None:
    measurement = args.measurements.get(_config_key(config))
    if measurement is None:
        return None
    timings, aggregate, statuses = measurement
    return _format_multi_shape_measurement(
        args,
        config,
        timings,
        aggregate,
        selected=True,
        statuses=statuses,
    )


def _joint_block_bounds(
    specs: Sequence[ConfigSpec],
) -> tuple[tuple[int, int, int], ...]:
    """Intersect registrations, leaving ordinary shape hints alone.

    The structural check already established the same slot layout.
    A dimension's extent is a search hint, not a user-specified ceiling.
    """
    if len(specs) < 2:
        return ()
    bounds = []
    for index, blocks in enumerate(
        zip(*(spec.block_sizes for spec in specs), strict=True)
    ):
        # Matmul tiles can exceed a registered search range. Hardware
        # alignment can also raise a binding's effective ceiling.
        registrations = [
            None
            if block.registered_bounds is None
            or any(
                block.block_id in (fact.m_block_id, fact.n_block_id, fact.k_block_id)
                for fact in spec.matmul_facts
            )
            else block.registered_bounds
            for block, spec in zip(blocks, specs, strict=True)
        ]
        ceilings = [
            max(bounds[1], block.min_size)
            for block, bounds in zip(blocks, registrations, strict=True)
            if bounds is not None
        ]
        # Equal registrations can have different hardware floors, caps
        # or pins. Only skip the intersection for identical constraints
        # or when no binding has a non-matmul registration.
        if not ceilings:
            continue
        constraints = {
            (registration, block.min_size, block.cap_size, block.structural_pin)
            for block, registration in zip(blocks, registrations, strict=True)
        }
        if len(constraints) == 1:
            continue
        low = max(block.min_size for block in blocks)
        high = min(ceilings)
        for block in blocks:
            if block.cap_size is not None:
                high = min(high, block.cap_size)
            if block.structural_pin is not None:
                low = max(low, block.structural_pin)
                high = min(high, block.structural_pin)
        if low > high:
            raise exc.InvalidAPIUsage(
                f"autotune_multi has no common registered range for block_sizes[{index}]"
            )
        bounds.append((index, low, high))
    return tuple(bounds)


def _materialize_multi_shape_config(
    config_spec: ConfigSpec,
    config: Config,
    args: _MultiShapeAutotuneArgs | None = None,
) -> Config:
    """Normalize a detached proposal, respecting every registered range."""
    result = copy.deepcopy(config)
    config_spec.normalize(result)
    if args is not None and args.block_bounds:
        changed = {}
        for index, low, high in args.block_bounds:
            size = result.block_sizes[index]
            if not low <= size <= high:
                result.block_sizes[index] = min(max(size, low), high)
                changed[config_spec.block_sizes[index].block_id] = (
                    size,
                    result.block_sizes[index],
                )
        if changed:
            config_spec.refit_changed_blocks(
                result.config, changed, forced_fields=args.forced_fields
            )
            config_spec.normalize(result)
        if not args.admits_blocks(result):
            raise exc.InvalidConfig(
                "The normalized blocks are outside their common range"
            )
    return result


def _has_valid_multi_shape_measurement(
    args: _MultiShapeAutotuneArgs,
    config_spec: ConfigSpec,
    config: Config,
) -> bool:
    materialized = _materialize_multi_shape_config(config_spec, config, args)
    measurement = args.measurements.get(_config_key(materialized))
    return measurement is not None and math.isfinite(measurement[1])


def _estimate_tree_bytes(obj: object) -> int:
    """Estimate the memory usage of a pytree of objects, counting shared storage only once."""
    total = 0
    seen_ptrs: set[int] = set()

    def _accumulate(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal total
        size = tensor.element_size() * tensor.numel()
        try:
            storage = tensor.untyped_storage()
        except RuntimeError:
            pass
        else:
            ptr = storage.data_ptr()
            if ptr in seen_ptrs:
                return tensor
            seen_ptrs.add(ptr)
            size = storage.nbytes()
        total += size
        return tensor

    tree_map_only(torch.Tensor, _accumulate, obj)
    return total


def _triton_compile(
    fn: CompiledConfig,
    args: Sequence[object],
    config: Config,
    kernel: _AutotunableKernel,
) -> Exception | None:
    """Trigger Triton JIT compilation without running the kernel.

    Extracts the Triton kernel and its launch arguments from fn, then
    invokes the precompiler so the compiled binary is cached before the
    actual benchmark run.  Returns None once the kernel is compiled (now or
    by an earlier call), else the error that kept it from compiling: any
    error, from finding the launch to loading the binary, so that a
    distributed caller always reaches the collective that follows.

    The function requires the availability of CUDA.
    """

    def extract_launcher(
        triton_kernel: object,
        grid: tuple[int, ...],
        *launch_args: object,
        **launch_kwargs: object,
    ) -> NoReturn:
        raise _ExtractedLaunchArgs(triton_kernel, grid, launch_args, launch_kwargs)

    try:
        try:
            fn(*args, _launcher=extract_launcher)
        except _ExtractedLaunchArgs as extracted:
            precompiler = make_precompiler(
                cast("Any", extracted.kernel),
                config,
                cast("BoundKernel", kernel),
            )(*extracted.args, **extracted.kwargs)
        else:
            raise RuntimeError("Expected _ExtractedLaunchArgs to be raised")
        if precompiler is already_compiled_fail:
            raise cached_compile_failure_error()
        if precompiler is not already_compiled:
            precompiler(False)  # pyrefly: ignore[bad-argument-count]
    except Exception as e:
        return e
    return None


class UnmeasuredConfigValue(NamedTuple):
    """A categorical config value no measured candidate carried: every
    attempted config with ``key=value`` failed to compile (``count`` of them,
    ``first_error`` the first failure's ``Type: message``)."""

    key: str
    value: object
    count: int
    first_error: str


def _categorical_config_values(config: Config) -> list[tuple[str, object]]:
    """The ``(key, value)`` pairs of a config's categorical knobs: booleans and
    strings, with list-valued knobs expanded per position (``key[i]``). The
    numeric knobs (block sizes, stage counts) are left out: a size that fails
    for resource reasons is not a lowering the search could not reach."""
    pairs: list[tuple[str, object]] = []
    if not isinstance(config, Config):
        return pairs
    for key, value in config.config.items():
        if isinstance(value, (bool, str)):
            pairs.append((key, value))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                if isinstance(item, (bool, str)):
                    pairs.append((f"{key}[{index}]", item))
    return pairs


def _first_line(error: BaseException, limit: int = 240) -> str:
    text = (
        f"{type(error).__name__}: {runtime_error_message(error)}".strip().splitlines()
    )
    first = text[0] if text else type(error).__name__
    return first if len(first) <= limit else first[: limit - 3] + "..."


def _unmeasured_config_values(
    measured: set[tuple[str, object]],
    failures: Mapping[tuple[str, object], tuple[int, str]],
) -> list[UnmeasuredConfigValue]:
    """The compile-failure pairs no measured candidate carried, most frequent
    first (see :meth:`BenchmarkProvider.unmeasured_config_values`)."""
    facts = [
        UnmeasuredConfigValue(key, value, count, first)
        for (key, value), (count, first) in failures.items()
        if (key, value) not in measured
    ]
    facts.sort(key=lambda fact: (-fact.count, fact.key, repr(fact.value)))
    return facts


class BenchmarkResult(NamedTuple):
    """Result of benchmarking a single configuration."""

    config: Config
    fn: Callable[..., object]
    perf: float
    # "skipped": the autotune budget ran out before this config was compiled
    # (or, with a precompile pool, timed); it was never attempted.
    status: Literal[
        "ok",
        "error",
        "timeout",
        "peer_compilation_fail",
        "filtered",
        "deduplicated",
        "accuracy_error",
        "source_rejected",
        "skipped",
    ]
    compile_time: float | None
    # Monotonic completion time, captured before later trials in the batch.
    # Optional for compatibility with custom benchmark providers.
    completed_at: float | None = None
    # Per-result evidence survives later measurements of normalized aliases.
    per_shape: tuple[float, ...] = ()
    per_shape_statuses: tuple[str, ...] = ()


# Private per-finalist argument copies are only taken when they leave most of
# the device memory untouched (the worker holds the originals as well).
_PRIVATE_ARGUMENT_COPIES_MEMORY_FRACTION = 0.5


class IsolatedBenchmarkFailure(NamedTuple):
    """A conclusive failure while rechecking an already-validated function.

    ``None`` remains the provider's backward-compatible signal that isolated
    timing was unavailable and the caller should retain its prior timing.
    An explicit error or execution timeout instead makes the candidate ineligible
    for primary final-selection fallback. Its old samples can remain in the
    diagnostic history without making it eligible to win.
    """

    status: Literal["error", "timeout"]


IsolatedBenchmarkTiming = float | None | IsolatedBenchmarkFailure


def _failures_before_unavailable(
    results: Sequence[IsolatedBenchmarkTiming], count: int
) -> list[IsolatedBenchmarkTiming] | None:
    """Discard partial timings if the worker becomes unavailable. Usually
    the caller can retry the whole batch in-process. After a runtime error
    keep only the failures so that fallback cannot launch a faulted kernel.
    """
    if not any(
        isinstance(result, IsolatedBenchmarkFailure) and result.status == "error"
        for result in results
    ):
        return None
    failures: list[IsolatedBenchmarkTiming] = [
        result if isinstance(result, IsolatedBenchmarkFailure) else None
        for result in results
    ]
    failures.extend([None] * (count - len(results)))
    return failures


# The window of a candidate's reading: about this many milliseconds of timed
# calls after one of warm-up, in the benchmark worker or in process. A search
# that times bank cycles re-times in the same window
# (``PopulationBasedSearch._bank_cycle_retimings``), and a multi-shape search
# with ``relative_to="baseline"`` times in it the baseline its candidates'
# readings are divided by (``MultiShapeBenchmarkProvider._measure_reference``).
CANDIDATE_WINDOW_MS = 50


_RESIDENT_BATCH: ReplayTimerArgs = {
    "default_cudagraph": True,
    "replay_batch_us": SEARCH_REPLAY_BATCH_US,
    "replay_batch_only": True,
}


@dataclasses.dataclass(frozen=True)
class _PendingEffectiveSourceFailure:
    config: Config
    config_id: str | None
    compile_time: float | None


def _unset_fn(*args: object) -> NoReturn:
    raise RuntimeError("Uninitialized function")


def _never_exceeded() -> bool:
    return False


# Once the budget hook says stop, a batch still attempts at most this many
# further candidates (compiles, and with a precompile pool timings) while the
# search has no successful measurement, so a budget that runs out before the
# first measurement returns a config when one of them works instead of
# ``NoConfigFound``, and overruns the budget by a bounded amount otherwise.
_BUDGET_EXEMPT_CANDIDATES = 3

# Render workers that fail where the parent's own render of the same config
# succeeds (code generation that reads tensor data, say) are given up after
# this many in a row: they would only add fork overhead to the serial path.
_RENDER_POOL_MAX_FORK_ONLY_FAILURES = 3
# They are given up as well after this many batches in a row of configs
# rendered for comparison (``LocalBenchmarkProvider.render_for_comparison``)
# in which workers failed and none rendered: each such batch waits for its
# workers until their deadline and its configs are rendered in the parent
# after all.
_RENDER_POOL_MAX_FAILED_COMPARISON_BATCHES = 3
# Distinct errors of candidates' benchmark jobs a search warns about, each in
# full once (``LocalBenchmarkProvider._report_worker_exception``). Errors of
# re-timings have no limit.
_WORKER_EXCEPTION_WARNINGS = 8


def _local_rank_count() -> int:
    """Autotuning processes sharing this host's CPUs (1 outside a process group)."""
    local_world_size = os.environ.get("LOCAL_WORLD_SIZE")
    if local_world_size:
        return max(1, int(local_world_size))
    if dist.is_initialized():
        return max(1, dist.get_world_size())
    return 1


def _available_cpus() -> int:
    """CPUs this process may run on (its affinity mask where there is one)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _keeps_loaded_kernels(backend: Backend) -> bool:
    """Whether the kernel loaded from a render worker's source is the one
    that runs, as one rendered in this process would. It is where no render
    has to follow the load (``Backend.render_registers_specializations``:
    the built-in Triton backend); CuTe renders the selected config again.

    The render pool's policy follows from it (``_needs_render_worker``,
    ``_render_ahead``): such a pool takes only the source this process
    would render now.
    """
    return not backend.render_registers_specializations()


class BenchmarkProvider(abc.ABC):
    """Abstract interface for benchmarking kernel configurations.

    Search algorithms access this via ``self.benchmark_provider``.
    Subclass this to provide alternative benchmarking strategies
    (e.g. cross-node precompilation, overlapped precompile+benchmark).

    Lifecycle::

        provider = LocalBenchmarkProvider(...)
        provider.setup()
        try:
            provider.benchmark(configs)
        finally:
            provider.cleanup()

    ``BaseSearch`` manages this lifecycle automatically.

    ``budget_exceeded_fn`` is the local wall-clock budget check that
    ``BaseSearch._prepare`` installs via ``set_budget_exceeded_fn``.
    Subclasses should not call this hook directly inside loops that
    participate in distributed collectives; use a sync wrapper that
    agrees the cutoff across the process group so peers do not deadlock
    on an unmatched collective. Default no-op so providers built before
    the search installs the hook stay unchanged.
    """

    mutated_arg_indices: Sequence[int]
    # Those of the search. It sets them again if it runs a second time.
    settings: Settings
    # ``staticmethod`` prevents Python from binding the class-level
    # default to ``self`` when an instance reads it before any caller
    # has installed a real hook via ``set_budget_exceeded_fn``.
    budget_exceeded_fn: Callable[[], bool] = staticmethod(_never_exceeded)
    # The first compile error of the batch in progress (``None`` when every
    # config compiled); kept for the search's batch summary and surfaced as
    # the no-viable-config error when a budget cut ends the batch early.
    batch_first_compile_error: Exception | None = None
    # The configs of the last batch that the backend declined when it
    # generated their code (``exc.InvalidConfig``, ``exc.BackendUnsupported``):
    # the compiler never saw them and nothing was timed, so a search that
    # counts its trials need not count them. Empty for a provider that does
    # not tell them from other failures, and for a kernel of a process
    # group, whose ranks must count alike and need not decline alike.
    batch_declined_configs: Sequence[Config] = ()
    # The configs of the batch in progress that are attempted, once each, when the
    # hook above has said that the budget is spent and they still wait for a turn
    # because others compiled sooner.
    last_attempts: Sequence[Config] = ()
    # Whether a batch of one config renders in a worker, as a longer one does.  A
    # render in this process can change the code of the configs timed before it
    # (``LocalBenchmarkProvider._render_ahead``).
    renders_one_in_worker: bool = False

    @abc.abstractmethod
    def __init__(
        self,
        kernel: _AutotunableKernel,
        settings: Settings,
        config_spec: ConfigSpec,
        args: Sequence[object],
        log: AutotuningLogger,
        autotune_metrics: AutotuneMetrics,
    ) -> None:
        """Initialize the provider with kernel context and benchmarking state."""
        ...

    def set_budget_exceeded_fn(self, fn: Callable[[], bool]) -> None:
        """Install the search's budget-check hook on this provider."""
        self.budget_exceeded_fn = fn

    def set_compiler_seed_configs(self, configs: Sequence[Config]) -> None:
        """Register normalized compiler-owned seeds, if the provider needs them."""
        return None

    def set_config_roles(self, roles: Mapping[Config, str]) -> None:
        """Register the configs the search benchmarks for a reason of their own.

        ``roles`` maps each such config, in the normalized form the search
        hands to :meth:`benchmark`, to the name of its role ("default config",
        "compiler seed", ...): a benchmark timeout of one of them is a search
        fact (the search goes on from random configs) and is reported by role.
        """
        return None

    def has_measured_source_hash(self, source_hash: str) -> bool:
        """Return whether a successful measurement produced ``source_hash``."""
        return False

    def settles_source_aliases(self) -> bool:
        """Whether a config whose generated source an earlier config of the
        run produced comes back from :meth:`benchmark` as a source alias: the
        status ``"deduplicated"``, the earlier config's compiled function and
        its reading, without a timing.

        A search treats aliases as the kernels they repeat only where its
        provider reports them (``PopulationBasedSearch._collapses_source_aliases``).
        ``False`` by default, for a provider whose every result is a timing of
        its own.
        """
        return False

    @contextlib.contextmanager
    def fresh_source_timings(self) -> Iterator[None]:
        """Take new readings for each batch, ignoring previous source timings.

        Providers that collapse aliases may share a successful reading
        within the batch. The default times every config.
        """
        yield

    def take_effective_source_repairs(self) -> MutableMapping[Config, BenchmarkResult]:
        """Return and clear source-equivalent repairs discovered since last read."""
        return ConfigCache()

    def take_no_viable_config_error(self) -> Exception | None:
        """Return and clear the compile error deferred by the last batch.

        A ``raise_if_no_viable_config=False`` batch that would otherwise have
        re-raised its compile error keeps it here (see :meth:`benchmark`).
        """
        return None

    def unmeasured_config_values(self) -> list[UnmeasuredConfigValue]:
        """Categorical config values the search could never measure (see
        :class:`UnmeasuredConfigValue`), most frequent first; empty when the
        provider does not track them."""
        return []

    def compile_deadline_cascade(self) -> str | None:
        """Why a search found no config when every candidate it tested was
        dropped by the benchmark worker's compile deadline (the detail of
        its ``NoConfigFound``); None when that is not what happened."""
        return None

    def prelude_failure_cascade(self) -> str | None:
        """Why a search behind a benchmark prelude found no config when the
        prelude took readings from it (the detail of its
        ``PreludeSearchFailed``); None when it took none."""
        return None

    def invalidate_effective_source_hash(self, source_hash: str) -> None:
        """Prevent a failed rebenchmark source from being reused as an alias."""
        return None

    @abc.abstractmethod
    def benchmark(
        self,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        """Compile, precompile, validate, and time a batch of configs.

        Handles the full benchmark flow: compilation, optional subprocess
        precompilation, accuracy validation, timing, error classification,
        and progress reporting.

        When nothing has been measured yet and every config in the batch
        fails to compile, the compile error is re-raised so a broken kernel
        surfaces its real cause instead of ``NoConfigFound`` (not where the
        benchmark prelude took a reading of another config: that one may run
        alone, ``prelude_failure_cascade``). Callers that
        hold a fallback population (a seed-only initial batch) pass
        ``raise_if_no_viable_config=False`` to receive ``perf=inf`` rows
        instead; the error is kept for :meth:`take_no_viable_config_error` so
        the caller can still raise it when its fallback turns out empty.

        Returns one ``BenchmarkResult`` per input config, in the same order.
        """
        ...

    def benchmark_isolated(
        self,
        fns: list[Callable[..., object]],
        *,
        warmup: int,
        rep: int,
        desc: str = "Benchmarking",
        fresh_process: bool = False,
        l2_flush_mode: str | None = None,
    ) -> list[IsolatedBenchmarkTiming] | None:
        """Benchmark already-validated functions in an isolated subprocess.

        With ``fresh_process``, discard earlier worker state and use one new
        process per function. This isolates cached arguments and allocations
        during final selection while retaining worker reuse during search.
        ``l2_flush_mode`` names the L2 regime of the timed calls (the final
        selection's); ``None`` keeps the search regime.

        Return ``None`` when the provider cannot support the isolated path or
        per-function ``None`` when a timing could not be confirmed and callers
        should keep the prior timing for that function. A returned
        :class:`IsolatedBenchmarkFailure` is conclusive and lets search policy
        decide whether that candidate must be invalidated.
        """
        return None

    @abc.abstractmethod
    def setup(self) -> None:
        """Prepare resources needed before benchmarking begins (e.g. tmpdir)."""
        ...

    @abc.abstractmethod
    def cleanup(self) -> None:
        """Release resources (tmpdir, subprocesses, etc.)."""
        ...


def benchmark_prelude_unsupported(
    settings: Settings, config_spec: ConfigSpec, kernel: _AutotunableKernel
) -> str | None:
    """Why a search of ``kernel`` (with its ``settings`` and ``config_spec``)
    cannot time its candidates behind a benchmark prelude, None when it can.
    Such a search takes every reading in the benchmark worker: in the default
    regime between an L2 flush and a CUDA event pair or trace marker, in the
    ``cycle`` regime in captured cycles of the work and the candidate
    (``benchmark_prelude``), so the setups that time elsewhere, or whose
    search regime does not flush before every call, cannot. The provider refuses a prelude with this reason
    (``LocalBenchmarkProvider._check_benchmark_prelude``), so a caller can
    ask first and tune such a kernel alone instead."""
    backend = config_spec.backend
    if (
        settings.autotune_benchmark_input_banks > 1
        or not settings.autotune_benchmark_subprocess
        or settings.autotune_benchmark_fn is not None
        or settings.autotune_handoff
        # (a wall-clock benchmark worker is a backend's own do_bench too)
        or backend.get_do_bench() is not None
        or dist.is_initialized()
        or kernel.env.device.type != "cuda"
        or torch.version.hip is not None
        or not kernel.supports_subprocess_benchmark()
        # (its terminal refinement times in this process)
        or config_spec.cute_flash_search_enabled
    ):
        return (
            "a benchmark prelude requires the built-in benchmark worker with "
            "its CUDA event and trace timers on an NVIDIA device: no rotating "
            "input banks, custom benchmark callbacks, handoff, distributed "
            "kernels, wall-clock timing or in-process refinement"
        )
    if _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, default=False):
        # A replay runs a candidate on the arguments of its capture, not on
        # the ones the prelude's work has just made.
        return (
            "a benchmark prelude cannot be timed through CUDA graph replays "
            f"({_BENCHMARK_CUDAGRAPH_ENV})"
        )
    backend_regime = backend.default_final_selection_regime()
    final_regime = final_selection_l2_flush_mode(backend_regime)
    regimes = {
        "HELION_AUTOTUNE_L2_FLUSH": _resolve_l2_flush_mode(None),
        "HELION_AUTOTUNE_FINAL_L2_FLUSH": final_regime,
        "HELION_AUTOTUNE_TARGET_REGIME": final_selection_second_regime(
            final_regime, backend_regime
        ),
    }
    for variable, regime in regimes.items():
        if regime is not None and regime not in PRELUDE_REGIMES:
            return (
                "a benchmark prelude runs between the L2 flush and every timed "
                "call, so the search, its final selection and the regime it "
                f"selects by must flush per call {PRELUDE_REGIMES}; {variable} "
                f"resolves to {regime!r}"
            )
    return None


@dataclasses.dataclass
class _FaultedKernels:
    """Identities of kernels that errored in this search's benchmark worker.

    A batched search may already have timed a duplicate which it has
    yet to compare. Keep functions alive so their ids cannot be reused.
    """

    configs: ConfigSet = dataclasses.field(default_factory=ConfigSet)
    functions: dict[int, object] = dataclasses.field(default_factory=dict)
    sources: set[str] = dataclasses.field(default_factory=set)
    # Trials must release their callables and device allocations. Share
    # functions weakly except when neither a weakref nor a source exists.
    shared_functions: weakref.WeakValueDictionary[int, object] = dataclasses.field(
        default_factory=weakref.WeakValueDictionary
    )
    _opaque_functions: dict[int, object] = dataclasses.field(default_factory=dict)
    _is_stage: bool = False

    def next_stage(self) -> _FaultedKernels:
        """Share fault identities with a trial or a nested search stage."""
        return _FaultedKernels(
            configs=self.configs,
            sources=self.sources,
            shared_functions=self.shared_functions,
            _opaque_functions=self._opaque_functions,
            _is_stage=True,
        )

    def release_opaque_functions(self) -> None:
        """Only the outer search can release identities needed by later stages."""
        if self._is_stage or not self._opaque_functions:
            return
        # Handoff confirmation runs fresh providers even after an early stop.
        if (session := _active_handoff.get()) is not None:
            session.fault_cleanup.callback(self._opaque_functions.clear)
        else:
            self._opaque_functions.clear()

    def remember(self, fn: object, backend: Backend) -> None:
        key = id(fn)
        source = backend.generated_source_hash(fn)
        if source is not None:
            self.sources.add(source)
        try:
            self.shared_functions[key] = fn
        except TypeError:
            if source is None:
                # An id alone can be reused. Keep this reference only in
                # the shared table so one clear releases it for every stage.
                self._opaque_functions[key] = fn
                return
        self.functions[key] = fn

    def matches(self, config: Config, fn: object, backend: Backend) -> bool:
        """Check an identity and remember any newly recognized config alias."""
        if config in self.configs:
            return True
        key = id(fn)
        if (
            key in self.functions
            or key in self._opaque_functions
            or (fn is not None and self.shared_functions.get(key) is fn)
            or (self.sources and backend.generated_source_hash(fn) in self.sources)
        ):
            # This alias can also appear in a later config-only fallback.
            self.configs.add(config)
            return True
        return False


# Provider factories need not accept internal search arguments. A local
# provider needs the current search's faults before its constructor runs
# a baseline, even when a custom factory builds it.
_BASELINE_FAULTS: contextvars.ContextVar[tuple[object, _FaultedKernels] | None] = (
    contextvars.ContextVar("_BASELINE_FAULTS", default=None)
)


@contextlib.contextmanager
def _baseline_faults(kernel: object, faults: _FaultedKernels | None) -> Iterator[None]:
    token = _BASELINE_FAULTS.set(None if faults is None else (kernel, faults))
    try:
        yield
    finally:
        _BASELINE_FAULTS.reset(token)


class LocalBenchmarkProvider(BenchmarkProvider):
    """Local single-machine benchmark provider.

    Compiles kernels locally, optionally precompiles in subprocesses
    (fork/spawn), and benchmarks on the local GPU.  This is the default
    provider created by ``BaseSearch._prepare()``.
    """

    # Class-level default: tests construct partially-initialized providers, so
    # the picklability flag must resolve even before setup()/__init__ set it.
    _args_unpicklable: bool = False
    _last_baseline_config: Config | None = None
    # The arguments that only the baseline of another rank wrote.
    _written_by_other_ranks: AbstractSet[int] = frozenset()
    _copies_symmetric_memory = False
    # The arguments that the host code wrote in the last run for a baseline: a version
    # counter tells, as for ``out.copy_(result)``, also where the values stay.
    _host_writes: AbstractSet[int] = frozenset()
    # Where the arguments hold a number that points to the signal pads of a tensor.
    _signal_pad_places: AbstractSet[tuple[object, ...]] = frozenset()
    # The arguments that are compared though the baseline left their values: an input
    # that holds a NaN.
    _unchanged_arg_indices: AbstractSet[int] = frozenset()
    # Whether a baseline attempt ran out of memory (``_kernel_baseline``).
    _baseline_out_of_memory: bool = False
    # What ``cleanup`` puts back (``_compute_baseline``).
    _caller_snapshot: ArgsSnapshot | None = None
    _roundoff = RoundoffLimits()
    # The config whose runs tell the ranges of bool and integer outputs, until a
    # candidate fails the accuracy check (``_allow_ranges``).
    _ranges_from: Config | None = None
    _faulted: _FaultedKernels | None = None
    _subprocess_wrapper_unloadable: bool = False
    # While ``_kernel_baseline`` computes the baseline: the errors of its
    # attempts that are the kernel's own (``_raised_by_host_code``).
    _kernel_errors: list[Exception] | None = None
    # Search facts (see ``unmeasured_config_values``): the categorical
    # (key, value) pairs some measured candidate carried, per pair of a
    # candidate that failed to compile its failure count and first error, and
    # the configs the search registered by role (``set_config_roles``, for
    # ``_timed_out_config_role``). Created on first use so a provider built
    # without ``__init__`` keeps working.
    _input_bank_count: int = 1
    _output_shape_block_indices: tuple[int, ...] = ()
    # The prelude the search's candidates are timed behind
    # (``benchmark_prelude.timed_behind``; None: alone, as always outside
    # such a block) and its file for the benchmark worker (``setup``).
    _benchmark_prelude: BenchmarkPrelude | None = None
    _prelude_path: str | None = None
    _private_argument_copies_disabled: bool = False
    _benchmark_worker: BenchmarkWorker | None = None
    _phase_cache_id: str | None = None
    _phase_fn_slots: dict[int, int] | None = None
    _phase_fn_specs: dict[int, SerializedCompiledFunction] | None = None
    _phase_worker_touched: bool = False
    _measured_config_values: set[tuple[str, object]] | None = None
    _compile_failure_values: dict[tuple[str, object], tuple[int, str]] | None = None
    _config_roles: Mapping[Config, str] = MappingProxyType({})
    _compiler_seed_configs: MutableSet[Config] | frozenset[Config] = frozenset()
    # The configs behind the functions of the isolated batch in progress,
    # by ``id(fn)`` (``register_isolated_candidates``), so a failed
    # re-timing can name its candidate.
    _isolated_candidate_configs: Mapping[int, Config] = MappingProxyType({})
    # Candidates the worker's compile deadline dropped, and the longest start
    # of a worker whose first job was one of them (``compile_deadline_cascade``).
    _compile_deadline_failures: int = 0
    _longest_cold_start_seconds: float = 0.0
    # Render workers (see ``_render_ahead``): the CUDA facts they serve,
    # captured once; whether they were given up (a fork failed, or they
    # kept failing where the parent renders fine, or rendered nothing for
    # comparison); whether a batch started one; the fork-only failure
    # streak; the streak of comparison batches whose workers failed; the
    # pool of the open comparison batch; and whether a worker timeout was
    # already warned about. Class defaults, as the facts above: a batch
    # with a precompile pool asks for render workers too, on a provider
    # built without ``__init__`` as well.
    _cuda_facts: CudaDeviceFacts | None = None
    _render_pool_unavailable: bool = False
    _render_workers_started: bool = False
    _render_fork_only_failures: int = 0
    _failed_comparison_batches: int = 0
    _comparison_renders: RenderAhead | None = None
    _render_timeout_warned: bool = False
    _invalid_timing_warned: bool = False
    # The longest render of the kernel seen so far, a worker's or one in
    # this process (a candidate's compile that loaded no worker's source, or
    # an accuracy baseline's): a worker still running when its config comes
    # up is waited for until twice that where it is later than
    # ``autotune_compile_timeout`` after the worker's start (``RenderAhead``).
    _longest_render_seconds: float = 0.0
    # Candidates that had no reading because of the prelude
    # (``prelude_failure_cascade``).
    _prelude_failures: int = 0
    # Benchmark jobs that raised, per error text warned about: candidates'
    # jobs, the candidates' jobs whose text came after the limit, and
    # re-timings (``_report_worker_exception``). The dicts are created on
    # first use, as the search facts above.
    _candidate_exception_counts: dict[str, int] | None = None
    _unlisted_candidate_exceptions: int = 0
    _retiming_exception_counts: dict[str, int] | None = None
    # A verification batch cannot reuse readings from earlier batches.
    _fresh_source_timings: bool = False
    # Set inside ``isolated_timings_within_budget``: ``benchmark_isolated``
    # asks the budget hook before each function and times none once the
    # budget is used up.
    _isolated_timings_budgeted: bool = False
    # Whether the benchmark worker times the search's candidates and
    # re-timings (the jobs that name no regime) from the CUDA activity trace
    # (``BenchmarkJob.trace_kernel_durations``). The search sets it once,
    # after its initial population
    # (``PopulationBasedSearch._settle_candidate_timer``), so every later
    # reading of the search is on one scale. False: CUDA events time them.
    trace_search_candidates: bool = False
    # Whether the in-process timer reads the search's candidates from batched
    # CUDA graph replays (``do_bench``'s ``default_cudagraph`` with batches
    # of ``SEARCH_REPLAY_BATCH_US``): a search whose candidates are timed in
    # this process sets it once, after its initial population
    # (``PopulationBasedSearch._settle_candidate_timer``). An event pair
    # around one launch also holds the launch's time on the host, which a
    # replay leaves out. A search on ROCm, whose benchmark worker cannot
    # trace, sets it as well, and the worker's jobs then read the same
    # batches (``_worker_replay_batch_us``). False: CUDA events time them.
    replay_search_candidates: bool = False
    # This shape's multi-input baseline was measured in a resident graph.
    # Its candidates must all give comparable readings.
    resident_baseline: bool = False
    # Whether the benchmark worker was asked for a profiling session (the
    # trace probe, a traced window, a ``kernel`` window) since
    # ``restart_profiled_benchmark_worker`` last gave it a new process. A
    # session leaves the activity API attached to its process, where CUDA
    # events read every later launch longer. (An upper bound: a job that ran
    # into the timeout since replaced the process as well.)
    worker_profiled: bool = False

    def __init__(
        self,
        kernel: _AutotunableKernel,
        settings: Settings,
        config_spec: ConfigSpec,
        args: Sequence[object],
        log: AutotuningLogger,
        autotune_metrics: AutotuneMetrics,
    ) -> None:
        if isinstance(args, _MultiShapeAutotuneArgs):
            raise TypeError(
                "LocalBenchmarkProvider cannot benchmark multi-shape args directly"
            )
        inherited = _BASELINE_FAULTS.get()
        if inherited is not None and inherited[0] is kernel:
            self._faulted = inherited[1]
        self.kernel = kernel
        self.settings = settings
        self.config_spec = config_spec
        self.args = args
        self.log = log
        self._autotune_metrics = autotune_metrics
        self._input_bank_count = settings.autotune_benchmark_input_banks
        if settings.autotune_benchmark_input_banks > 1:
            if (
                not settings.autotune_benchmark_subprocess
                or settings.autotune_benchmark_fn is not None
                or settings.autotune_handoff
                or self._subprocess_benchmark_uses_wall_clock()
                or config_spec.backend.get_do_bench() is not None
            ):
                raise exc.InvalidAPIUsage(
                    "rotating input banks require the built-in isolated CUDA benchmark "
                    "provider without custom benchmark callbacks or handoff"
                )
            check_input_bank_mode(settings.autotune_benchmark_input_banks)
            final_regime = final_selection_l2_flush_mode()
            check_input_bank_mode(
                settings.autotune_benchmark_input_banks, l2_flush_mode=final_regime
            )
            if final_selection_second_regime(final_regime) is not None:
                raise exc.InvalidAPIUsage(
                    "rotating input banks require HELION_AUTOTUNE_TARGET_REGIME "
                    "to match the final L2 regime (replay or off)"
                )
            if (
                dist.is_initialized()
                or kernel.env.device.type == "mtia"
                or not kernel.supports_subprocess_benchmark()
            ):
                raise exc.InvalidAPIUsage(
                    "rotating input banks require an isolated benchmark worker; "
                    "distributed, MTIA, and unsupported worker contexts are not supported"
                )
        if (
            dist.is_initialized()
            and not self._compiles_ahead_of_launches()
            and (
                kernel.env.process_group_name is not None
                or kernel.reaches_past_its_arguments
            )
        ):
            # Ahead of the baseline below, which launches the kernel.  Each launch of
            #     tensors[tile] += x[tile][None, :]
            # adds to the caller's memory, where ``tensors`` is an
            # ``hl.stacktensor_like``, and in ``hl.remote_barrier`` each rank would wait
            # for the others, which do not search in step with it.
            raise exc.NoConfigFound(
                f": the '{config_spec.backend.name}' backend cannot compile a config on "
                "all ranks before it launches the config. After "
                "torch.distributed.init_process_group, the search needs that for a "
                "kernel with a process group, and for one that waits for other ranks "
                "or writes through device pointers. Pass a config to @helion.kernel."
            )
        self._benchmark_prelude = active_prelude()
        self._prelude_path = None
        if self._benchmark_prelude is not None:
            self._check_benchmark_prelude()
        self._accuracy_failure_config_ids: list[int] = []
        self._compile_failure_config_ids: list[int] = []
        self._worker_failure_config_ids: list[int] = []
        self._precompile_tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._precompile_args_path: str | None = None
        # The baseline's spawned-precompile arguments file, False when it
        # could not be written (``_baseline_precompile_args_path``).
        self._baseline_precompile_args: str | Literal[False] | None = None
        self._args_unpicklable: bool = False
        self._subprocess_wrapper_unloadable: bool = False
        self._precompile_baseline_path: str | None = None
        self._precompile_baseline_post_args_path: str | None = None
        self._output_shape_block_indices: tuple[int, ...] = (
            self._compute_output_shape_block_indices()
        )
        self._primary_baseline_shape_key: tuple[int, ...] | None = None
        self._shape_matched_baselines: OrderedDict[
            tuple[int, ...], tuple[object, Sequence[object] | None]
        ] = OrderedDict()
        self._shape_matched_baseline_paths: dict[
            tuple[int, ...], tuple[str, str | None]
        ] = {}
        self._shape_matched_baseline_failures: set[tuple[int, ...]] = set()
        self._shape_matched_baseline_oom_retries: dict[tuple[int, ...], int] = {}
        self._precompile_result_counter: count[int] = count()
        self._benchmark_worker: BenchmarkWorker | None = None
        # ``worker_kernel_timer_available``'s answer, once asked.
        self._worker_kernel_timer: bool | None = None
        self._last_benchmark_failure_status: Literal["error", "timeout"] | None = None
        self._no_viable_config_error: Exception | None = None
        # Configs of the batch in progress whose compile has started; read by
        # the budget hook ``PopulationBasedSearch._initial_population_budget``
        # installs to price the initial population.
        self.batch_configs_started: int = 0
        # Of those, how many lead the batch with none before them left out: the
        # configs start in the order in which their render workers finish.
        self.batch_leading_configs_started: int = 0
        # With a pool, whether a config of the batch in progress has compiled
        # on every rank, as its budget steps learn it (``_budget_step_synced``).
        self._batch_compiled_on_every_rank: bool = False
        self._effective_source_hashes: set[str] = set()
        self._effective_source_results: dict[str, BenchmarkResult] = {}
        self._invalid_effective_source_hashes: set[str] = set()
        self._pending_effective_source_failures: dict[
            str, list[_PendingEffectiveSourceFailure]
        ] = {}
        self._effective_source_repairs: MutableMapping[Config, BenchmarkResult] = (
            ConfigCache()
        )
        self._compiler_seed_configs: MutableSet[Config] = ConfigSet()
        self._compiler_seed_source_hashes: set[str] = set()
        self._compiler_seed_timeout_retry_claims: set[tuple[str, object]] = set()
        # budget_exceeded_fn inherits the class-level _never_exceeded default
        # until BaseSearch._prepare installs the search's real hook.

        # TODO(hinriksnaer): baseline computation is expensive (compiles and runs
        # the kernel). Currently safe because the provider is only constructed
        # from _prepare() during active autotuning, but ideally __init__ should
        # be cheap and expensive work deferred to setup().
        # Compute baseline and derived state
        try:
            (
                self._baseline_output,
                self.mutated_arg_indices,
                self._baseline_post_args,
            ) = self._compute_baseline()
        except BaseException:
            # No caller cleans up a provider whose construction raised:
            # remove the precompile directory the baseline's attempts made.
            if self._precompile_tmpdir is not None:
                self._precompile_tmpdir.cleanup()
                self._precompile_tmpdir = None
            raise
        finally:
            self._drop_baseline_precompile_args()
        # The arguments as the baseline left them serve the accuracy check of
        # the ones it wrote.  For a kernel that writes none they are the
        # baseline's whole clone, which nothing reads: do not keep it for
        # the search.
        if not self.mutated_arg_indices:
            self._baseline_post_args = None
            if self._baseline_args_may_cycle:
                gc.collect()
        if (
            self._output_shape_block_indices
            and self._last_baseline_config is not None
            and self.settings.autotune_baseline_fn is None
        ):
            primary_key = self._output_shape_key(self._last_baseline_config)
            self._primary_baseline_shape_key = primary_key
            if primary_key is not None:
                self._shape_matched_baselines[primary_key] = (
                    self._baseline_output,
                    self._baseline_post_args,
                )
        # The baseline runs -- two configs, each on its own copy of the
        # arguments, and the comparison of their outputs in fp32 -- leave this
        # process's caching allocator holding several times the arguments'
        # size, freed but reserved.  The benchmark worker is another process
        # and cannot use that memory: at welford's (262144, 8192) bf16 it was
        # over 40 GiB of an 80 GB H100, leaving the worker too little to run
        # some configs.  Give it back to the device before the search starts.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._effective_atol, self._effective_rtol = (
            self._compute_effective_tolerances()
        )
        # Scale the atol floor per tensor only when the user did not pin an
        # explicit absolute tolerance (see accuracy.assert_close).
        self._scale_atol = self.settings.autotune_baseline_atol is None
        self._jobs = self._decide_num_jobs()

    @property
    def _fp8_accuracy(self) -> str:
        """How fp8 leaves are compared: the ``autotune_fp8_accuracy`` setting,
        or ``"bitwise"`` when explicit zero tolerances ask for exact bytes."""
        return effective_fp8_accuracy(self.settings)

    def _record_accuracy_failure(self, config: Config) -> None:
        self._autotune_metrics.num_accuracy_failures += 1
        self._accuracy_failure_config_ids.append(id(config))

    def has_measured_source_hash(self, source_hash: str) -> bool:
        result = self._effective_source_results.get(source_hash)
        return result is not None and _benchmark_result_has_reading(result)

    def settles_source_aliases(self) -> bool:
        return self._effective_source_dedup_enabled()

    @contextlib.contextmanager
    def fresh_source_timings(self) -> Iterator[None]:
        """Retime this input without reading or updating the search's source records."""
        previous = self._fresh_source_timings
        self._fresh_source_timings = True
        try:
            yield
        finally:
            self._fresh_source_timings = previous

    @contextlib.contextmanager
    def isolated_timings_within_budget(self) -> Iterator[None]:
        """Inside this block :meth:`benchmark_isolated` asks the budget hook
        (``budget_exceeded_fn``) before each function and times no further
        one once the budget is used up.  A function it did not get to comes
        back as ``None``, a timing that could not be taken, so the caller
        keeps the reading it has.

        Re-timings are not cut otherwise: a verification finishes the
        generation in flight, whose members within the re-timing threshold
        of the best it reads again.  A pass over a whole population
        (``PopulationBasedSearch._read_on_settled_timer``) is timing work
        of the size of a batch of candidates, which the budget covers as it
        covers theirs.  The hook is asked as it is, without agreeing the
        cutoff across a process group: only a search that reads its
        candidates from the CUDA activity trace, or from graph replays in
        the worker on ROCm, runs such a pass, and none in a process group
        does.  Without ``autotune_budget_seconds`` the
        hook never says stop and every function is timed.
        """
        previous = self._isolated_timings_budgeted
        self._isolated_timings_budgeted = True
        try:
            yield
        finally:
            self._isolated_timings_budgeted = previous

    def refresh_source_reading(self, fn: object, perf: float) -> None:
        """Replace the recorded reading of ``fn``'s generated source with
        ``perf``.

        A later config with the same source is settled with this record
        instead of a timing.  A search that moves its readings to another
        timer (``PopulationBasedSearch._read_on_settled_timer``) moves the
        records of the kernels it read again with them, so a config settled
        from here on does not carry a reading of the timer the search left.
        """
        source_hash = self.config_spec.backend.generated_source_hash(fn)
        if source_hash is None:
            return
        result = self._effective_source_results.get(source_hash)
        if result is not None:
            self._effective_source_results[source_hash] = result._replace(perf=perf)

    def forget_source_reading(self, fn: object) -> None:
        """Drop the recorded reading of ``fn``'s generated source, so the
        next config with that source is timed instead of settled with it.

        For a kernel the search could not read on the timer it moved to
        (``PopulationBasedSearch._read_on_settled_timer``): the record holds
        a reading of the timer the search left.  The source stays valid,
        unlike one that ``invalidate_effective_source_hash`` rejects.
        """
        source_hash = self.config_spec.backend.generated_source_hash(fn)
        if source_hash is not None:
            self._effective_source_results.pop(source_hash, None)

    def take_effective_source_repairs(self) -> MutableMapping[Config, BenchmarkResult]:
        repairs = self._effective_source_repairs
        self._effective_source_repairs = ConfigCache()
        return repairs

    def take_no_viable_config_error(self) -> Exception | None:
        error = self._no_viable_config_error
        self._no_viable_config_error = None
        return error

    def invalidate_effective_source_hash(self, source_hash: str) -> None:
        self._invalid_effective_source_hashes.add(source_hash)
        self._effective_source_results.pop(source_hash, None)
        self._pending_effective_source_failures.pop(source_hash, None)
        backend = self.config_spec.backend
        for config, repair in list(self._effective_source_repairs.items()):
            if backend.generated_source_hash(repair.fn) == source_hash:
                del self._effective_source_repairs[config]

    def _remember_effective_source_failure(
        self,
        source_hash: str,
        config: Config,
        config_id: str | None,
        compile_time: float | None,
    ) -> None:
        stored_config = _stored_config(config.config)
        self._pending_effective_source_failures.setdefault(source_hash, []).append(
            _PendingEffectiveSourceFailure(
                config=stored_config,
                config_id=config_id,
                compile_time=compile_time,
            )
        )

    def _resolve_effective_source_failures(
        self,
        source_hash: str,
        source_result: BenchmarkResult,
    ) -> MutableMapping[Config, BenchmarkResult]:
        repaired: MutableMapping[Config, BenchmarkResult] = ConfigCache()
        for pending in self._pending_effective_source_failures.pop(source_hash, []):
            repair = BenchmarkResult(
                config=pending.config,
                fn=source_result.fn,
                perf=source_result.perf,
                status="deduplicated",
                compile_time=None,
                completed_at=source_result.completed_at,
            )
            repaired[pending.config] = repair
            self._effective_source_repairs[pending.config] = repair
            self._autotune_metrics.num_source_deduplications += 1
            if pending.config_id is not None:
                self.log.record_autotune_entry(
                    AutotuneLogEntry(
                        # The original failure already has its own terminal row.
                        # Attribute this repair to the generation whose successful
                        # alias proved the source, including across benchmark batches.
                        generation=self._autotune_metrics.num_generations,
                        status="deduplicated",
                        perf_ms=source_result.perf,
                        compile_time=None,
                        config_id=pending.config_id,
                        config=pending.config,
                        source_hash=source_hash,
                        completed_at=repair.completed_at,
                    )
                )
        return repaired

    def set_compiler_seed_configs(self, configs: Sequence[Config]) -> None:
        self._compiler_seed_source_hashes = set()
        self._compiler_seed_timeout_retry_claims = set()
        if self._compiler_seed_timeout_retry_repetitions() is None:
            self._compiler_seed_configs = ConfigSet()
            return
        self._compiler_seed_configs = ConfigSet(configs)

    def _compiler_seed_timeout_retry_repetitions(self) -> int | None:
        repetitions = self.config_spec.compiler_seed_timeout_retry_repetitions
        return repetitions if type(repetitions) is int and repetitions > 0 else None

    def _is_compiler_seed_config(self, config: Config) -> bool:
        return (
            self._compiler_seed_timeout_retry_repetitions() is not None
            and config in self._compiler_seed_configs
        )

    def _timeout_retry_repetitions(
        self, config: Config, effective_source_hash: str | None
    ) -> int | None:
        """Measured launches for the one retry a timed-out candidate gets, or
        None for a candidate that is not retried.

        A compiler seed (or a source alias of one) is retried with the count
        its ConfigSpec sets; the search's default config is retried with that
        count too, or with ``_DEFAULT_CONFIG_TIMEOUT_RETRY_REPETITIONS`` when
        the spec sets none: the default anchors the search (the finishing
        phase moves toward it, and it is a pinned finalist), so one coarse
        measurement beats dropping it on a transient timeout.
        """
        repetitions = self._compiler_seed_timeout_retry_repetitions()
        if repetitions is not None and (
            config in self._compiler_seed_configs
            or (
                effective_source_hash is not None
                and effective_source_hash in self._compiler_seed_source_hashes
            )
        ):
            return repetitions
        if self._config_roles.get(config) == "default config":
            return (
                repetitions
                if repetitions is not None
                else _DEFAULT_CONFIG_TIMEOUT_RETRY_REPETITIONS
            )
        return None

    def _claim_compiler_seed_timeout_retry(
        self,
        config: Config,
        effective_source_hash: str | None,
    ) -> bool:
        """Claim one budget-gated retry for this distinct seed source."""
        key: tuple[str, object] = (
            ("source", effective_source_hash)
            if effective_source_hash is not None
            else ("config", config)
        )
        if key in self._compiler_seed_timeout_retry_claims:
            return False
        if self.budget_exceeded_fn():
            return False
        self._compiler_seed_timeout_retry_claims.add(key)
        return True

    def _record_compile_failure(
        self, config: Config, error: BaseException | None = None
    ) -> None:
        self._autotune_metrics.num_compile_failures += 1
        self._compile_failure_config_ids.append(id(config))
        if error is None:
            return
        pairs = _categorical_config_values(config)
        if not pairs:
            return
        if self._compile_failure_values is None:
            self._compile_failure_values = {}
        message = _first_line(error)
        for pair in pairs:
            count, first = self._compile_failure_values.get(pair, (0, message))
            self._compile_failure_values[pair] = (count + 1, first)

    def _record_measured_configs(self, results: Sequence[BenchmarkResult]) -> None:
        """Note the categorical values of a batch's measured candidates: a
        timed result, a source alias of one, or a failure a later alias
        repaired -- every result the batch ends with a finite reading."""
        for result in results:
            if not math.isfinite(result.perf):
                continue
            pairs = _categorical_config_values(result.config)
            if not pairs:
                continue
            if self._measured_config_values is None:
                self._measured_config_values = set()
            self._measured_config_values.update(pairs)

    def unmeasured_config_values(self) -> list[UnmeasuredConfigValue]:
        return _unmeasured_config_values(
            self._measured_config_values or set(),
            self._compile_failure_values or {},
        )

    def set_config_roles(self, roles: Mapping[Config, str]) -> None:
        self._config_roles = ConfigCache(roles)

    def _timed_out_config_role(self, config: Config) -> str | None:
        """How a config that timed out in the benchmark worker mattered to the
        search: the role the search registered for it (``set_config_roles``:
        its default config, a compiler or user seed), a compiler seed kept for
        the timeout retry, or None for an ordinary candidate."""
        role = self._config_roles.get(config)
        if role is not None:
            return role
        if config in self._compiler_seed_configs:
            return "compiler seed"
        return None

    def _record_worker_failure(
        self,
        config: Config,
        status: Literal["error", "timeout"],
    ) -> None:
        self._last_benchmark_failure_status = status
        self._autotune_metrics.num_worker_failures += 1
        self._worker_failure_config_ids.append(id(config))

    def _warn_timed_out_role(
        self,
        config: Config,
        error: BenchmarkTimeout | BenchmarkCompileTimeout,
        *,
        retried_repetitions: int | None = None,
    ) -> None:
        """Name the search role of a config a worker deadline dropped.

        The default config or a compiler seed timing out is a search fact,
        not one slow candidate among many: the search then starts from random
        configs (and ends in ``NoConfigFound`` when none of them runs), which
        the generic per-config warning does not explain. A compile deadline
        names its own knob: the candidate was never timed.
        """
        role = self._timed_out_config_role(config)
        if role is None:
            return
        if isinstance(error, BenchmarkCompileTimeout):
            self.log.warning(
                f"The {role} did not finish compiling in the benchmark worker "
                f"({error}; HELION_AUTOTUNE_COMPILE_TIMEOUT), so the search "
                "continues without it from the other seeds or random configs. "
                "Raise the compile timeout, or provide another seed, if the "
                "search ends with no config found."
            )
            return
        retried = (
            f", also with {retried_repetitions} fixed measured repetitions"
            if retried_repetitions is not None
            else ""
        )
        self.log.warning(
            f"The {role} timed out in the benchmark worker ({error}; "
            f"HELION_AUTOTUNE_BENCHMARK_TIMEOUT{retried}): its per-launch time "
            "is too long for the measurement window, so the search continues "
            "without it from the other seeds or random configs. Raise the "
            "timeout, or provide a faster seed, if the search ends with no "
            "config found."
        )

    def _record_compile_timeout(
        self, config: Config, error: BenchmarkCompileTimeout
    ) -> None:
        """A candidate whose compile (and first call) outran the worker's
        compile deadline: a compile failure with the deadline as its reason
        (it never produced a kernel the search could time), not a slow
        kernel. The line names the config so the pathological candidate can
        be reproduced without the DEBUG log."""
        self.log(
            f"Compile of {config!r} exceeded the benchmark worker's compile "
            f"deadline ({error}; HELION_AUTOTUNE_COMPILE_TIMEOUT); recorded as "
            "a compile failure"
        )
        self._warn_timed_out_role(config, error)
        self._last_benchmark_failure_status = "timeout"
        self._compile_deadline_failures += 1
        if error.cold_start_seconds is not None:
            self._longest_cold_start_seconds = max(
                self._longest_cold_start_seconds, error.cold_start_seconds
            )
        self._record_compile_failure(config, error)

    def prelude_failure_cascade(self) -> str | None:
        if self._prelude_failures == 0:
            return None
        return (
            f"{self._prelude_failures} of the "
            f"{self._autotune_metrics.num_configs_tested} tested configs had no "
            "reading because of the benchmark prelude they were timed behind"
        )

    def compile_deadline_cascade(self) -> str | None:
        tested = self._autotune_metrics.num_configs_tested
        if tested == 0 or self._compile_deadline_failures != tested:
            return None
        message = (
            f"all {tested} tested configs exceeded the benchmark worker's "
            f"compile deadline of {self._worker_compile_timeout():.0f}s "
            "(HELION_AUTOTUNE_COMPILE_TIMEOUT)"
        )
        if self._longest_cold_start_seconds:
            message += (
                "; a fresh worker took up to "
                f"{self._longest_cold_start_seconds:.1f}s to start, and its "
                "first job also loads the arguments and the backend's runtime"
            )
        return message

    def register_isolated_candidates(
        self, fns: Sequence[Callable[..., object]], configs: Sequence[Config]
    ) -> None:
        """Name the configs behind the functions of the next isolated batch
        (``benchmark_isolated`` logs them when a re-timing fails)."""
        self._isolated_candidate_configs = {
            id(fn): config for fn, config in zip(fns, configs, strict=True)
        }

    def _report_worker_exception(
        self,
        job: str,
        config: Config | None,
        error: Exception,
        *,
        retiming: bool = False,
    ) -> None:
        """Count and log a benchmark job that raised: a candidate's timing
        job once its candidate had compiled and run, or its accuracy check,
        either of which drops the candidate, or a re-timing (``retiming``),
        which gives no reading.

        What comes here is a job's exception that the parent restored and
        that is no sticky CUDA error, or, for an accuracy check or a
        re-timing, one this process raised before the job reached the
        worker. (A sticky CUDA error, a timeout, a worker that died and an
        exception the parent could not restore are reported on their own.)
        The worker lives on past such an error, so nothing else shows it,
        with one exception: ``BenchmarkWorker.run`` replaces the worker
        before it raises a device out-of-memory error, and warns about that
        error only where it first ran the job again in the new worker. The
        error's text is the one it had in the worker
        (``runtime_error_message``). The first job that raises an error
        logs it in full at WARNING.
        Later jobs with the same text log at DEBUG, and at WARNING their
        number, with the text's first line, each time it doubles. The texts
        of candidates and of re-timings are told apart: candidates whose
        jobs fail with more than ``_WORKER_EXCEPTION_WARNINGS`` different
        texts (errors that quote their config) say so once and log the
        further texts at DEBUG, while every new text of a re-timing is
        warned about, however many the candidates produced: each stands for
        a reading the search lost. The search's summary names the totals
        (``AutotuneMetrics``).

        Under ``autotune_ignore_errors`` the job is counted and nothing is
        warned about: every job's error is a DEBUG line, as the in-process
        path logs nothing for a candidate that raises there under the
        setting.

        Not for a candidate's timing job that raises in its compile and
        first call (``_skip_subprocess_candidate``).
        """
        self._autotune_metrics.num_worker_job_exceptions += 1
        if retiming:
            self._autotune_metrics.num_isolated_rebenchmark_exceptions += 1
        name = type(error).__name__
        error_text = runtime_error_message(error)
        text = f"{name}: {error_text}"
        message = (
            f"{job} subprocess raised"
            + (f" for {config!r}" if config is not None else "")
            + f": {text}"
        )
        if self.settings.autotune_ignore_errors:
            self.log.debug(message)
            return
        if retiming:
            counts = self._retiming_exception_counts
            if counts is None:
                counts = self._retiming_exception_counts = {}
            jobs = "re-timings"
        else:
            counts = self._candidate_exception_counts
            if counts is None:
                counts = self._candidate_exception_counts = {}
            jobs = "candidate jobs"
            if text not in counts and len(counts) >= _WORKER_EXCEPTION_WARNINGS:
                self._unlisted_candidate_exceptions += 1
                if self._unlisted_candidate_exceptions > 1:
                    self.log.debug(message)
                    return
                self.log.warning(
                    f"{message}\nCandidate jobs of this search have raised more "
                    f"than {_WORKER_EXCEPTION_WARNINGS} different errors; "
                    "further new ones of candidates are logged at DEBUG."
                )
                return
        seen = counts[text] = counts.get(text, 0) + 1
        if seen == 1:
            self.log.warning(message)
            return
        self.log.debug(message)
        if seen & (seen - 1) == 0:
            # (the first line that says something: a text can open with a
            # blank one)
            first_line = next(
                (line.strip() for line in error_text.splitlines() if line.strip()), ""
            )
            self.log.warning(
                f"{job} subprocess raised an error again, {seen} {jobs} so "
                f"far: {name}: {first_line}"
            )

    def _isolated_failure_subject(self, fn: Callable[..., object], desc: str) -> str:
        config = self._isolated_candidate_configs.get(id(fn))
        return f"{desc} subprocess failed" + (
            f" for {config!r}" if config is not None else ""
        )

    @functools.cached_property
    def _baseline_args_may_cycle(self) -> bool:
        """A registered pytree node can create a cycle in its unflatten
        function even if its only leaf is a tensor. Only skip collection
        for plain built-in containers and leaves. Do not run user flatten
        hooks just to decide whether to collect.
        """
        pending: list[object] = [self.args]
        seen: set[int] = set()
        while pending:
            value = pending.pop()
            if type(value) is tuple or type(value) is list or type(value) is dict:
                if id(value) in seen:
                    return True
                seen.add(id(value))
                pending.extend(value.values() if type(value) is dict else value)
            elif type(value) not in (
                torch.Tensor,
                torch.nn.Parameter,
                torch.device,
                torch.dtype,
                int,
                float,
                bool,
                str,
                bytes,
                type(None),
            ):
                return True
        return False

    def _compute_baseline(
        self,
    ) -> tuple[object, Sequence[int], Sequence[object] | None]:
        """
        Compute baseline output for accuracy validation during autotuning.
        Also detect if the kernel mutates any of its input arguments.

        The baseline is computed in one of two ways:
        - If settings.autotune_baseline_fn is provided, use that custom function
        - Otherwise, run the kernel with its execution default, backing off to
          the conservative autotuning reference (see _compute_reference_baseline)
        """
        if self.settings.autotune_accuracy_check:
            # Before the first run the check judges, and outside the output
            # captures the later ones run in.
            self._warn_unpoisoned_allocator()
        process_group_name = self.kernel.env.process_group_name
        self._agree_on_copies()
        self._signal_pad_places = signal_pad_places(self.args, process_group_name)
        # Use custom baseline function if provided
        if self.settings.autotune_baseline_fn is not None:
            with outside_of_searches():
                baseline_output, new_args, leaves, written = self._custom_baseline()
        else:
            baseline_output, new_args = self._kernel_baseline()
            leaves = tree_flatten(new_args)[0]
            written = self.kernel.written_arg_indices(self.args) | self._host_writes

        mutated_arg_idxs = self._with_symmetric_memory_of_other_ranks(
            self._baseline_mutations(leaves, written)
        )
        del leaves
        # (Only the values are read. Of a tensor that this rank's baseline put in another
        # one's place, the other ranks have none.)
        baseline_post_args = _clone_args(
            new_args,
            process_group_name,
            idx_to_clone=mutated_arg_idxs,
            in_ordinary_memory=True,
        )
        if self._baseline_args_may_cycle and mutated_arg_idxs:
            # The mutation check's frame is gone, and the new snapshot
            # now owns the copies it needs. Release any old cycles before
            # the next device allocation.
            new_args = ()
            gc.collect()
        if (
            self.settings.autotune_accuracy_check
            and self.settings.autotune_baseline_accuracy_check_fn is None
        ):
            self._warn_about_nan_baseline(
                baseline_output, mutated_arg_idxs, baseline_post_args
            )
            if (
                self.settings.autotune_baseline_fn is None
                and self.settings.autotune_baseline_atol is None
                and self.settings.autotune_baseline_rtol is None
            ):
                new_args = ()
                if not mutated_arg_idxs:
                    baseline_post_args = ()  # Release the first clone before repeating.

                def limits(out: object = None, args: object = None) -> RoundoffLimits:
                    return RoundoffLimits(
                        roundoff_limits(baseline_output, out),
                        roundoff_limits(baseline_post_args, args, mutated_arg_idxs),
                    )

                self._roundoff = limits()
                config = self._last_baseline_config
                host = getattr(self.kernel, "host_function", None)
                if (
                    self.kernel.env.process_group_name is not None
                    or host is None
                    or host.rng_seed_slot_count
                    # A config of another output shape is judged by a baseline
                    # of its own, whose variation no run of this one measures.
                    or self._output_shape_block_indices
                ):
                    config = None
                self._ranges_from = config
                if config is not None and any(self._roundoff):
                    if self._baseline_args_may_cycle:
                        gc.collect()  # The first clone, before the next one.
                    repeat = failed = None
                    # One fresh run measures unordered additions on the same inputs.
                    try:
                        repeat = self._run_baseline_config(
                            config, "Repeat", shrink=False
                        )
                        calibrated = limits(*repeat)
                        if calibrated != self._roundoff:
                            self.log.debug(
                                f"Baseline variation raised roundoff limits to {calibrated}"
                            )
                            self._roundoff = calibrated
                    except Exception as error:
                        if not _baseline_failure_is_oom(error):
                            raise
                        failed = error
                    repeat = None
                    if failed is not None:
                        _free_failed_attempt(failed)
                    elif self._baseline_args_may_cycle:
                        gc.collect()
        if self.settings.autotune_baseline_fn is not None and (
            shared := self.kernel.possibly_written_arg_indices(self.args)
            - {*mutated_arg_idxs}
        ):
            # A function that returns the kernel's result may leave arguments alone
            # that the kernel writes. Every candidate that runs in this process
            # writes the caller's memory there.
            self._caller_snapshot = ArgsSnapshot(self.args, shared)
            if self.kernel.takes_other_tensor_objects:
                self.args = self._caller_snapshot.args
        return baseline_output, mutated_arg_idxs, baseline_post_args

    @contextlib.contextmanager
    def _execution_args(
        self, *, baseline: bool, skip_failed_candidate: bool = False
    ) -> Iterator[Sequence[object]]:
        """Prepare the run's arguments together on all ranks.

        A baseline copies every tensor. Candidates copy only the mutations.
        Those can differ by rank for ordinary tensors, so only the shared
        set of symmetric mutations tells us that every rank will copy.
        """
        group = self.kernel.env.process_group_name
        collective = group is not None and (baseline or self._copies_symmetric_memory)
        checking = False

        def check_peers(failure: str | None = None) -> None:
            nonlocal checking
            checking = True
            for error in all_gather_object(failure, process_group_name=group):
                if failure is None and error is not None:
                    if skip_failed_candidate:
                        raise _SharedCopyFailure(None)
                    raise exc.AutotuneError(f"on a peer rank, {error}")
            checking = False

        clone = _clone_args
        if collective:
            clone = functools.partial(clone, before_rendezvous=check_peers)
        try:
            if baseline:
                # The baseline reads version counters to detect mutations.
                # Inference tensors have none.
                with torch.inference_mode(False):
                    args = clone(self.args, group)
            else:
                args = clone(self.args, group, idx_to_clone=self.mutated_arg_indices)
            yield args
        except Exception as error:
            # Match the peers' next check, unless it already saw the
            # failure, the check itself failed, or the device is unusable.
            if collective and not checking:
                message = runtime_error_message(error)
                if not match_unrecoverable_runtime_error(message):
                    check_peers(f"{type(error).__name__}: {message}")
                    if skip_failed_candidate:
                        raise _SharedCopyFailure(error) from error
            raise
        # Ordinary copies and rebuilding the tree can still fail after
        # the last symmetric tensor. No rank may launch alone.
        if collective:
            check_peers()

    def _custom_baseline(
        self,
    ) -> tuple[object, Sequence[object], Sequence[object], set[int]]:
        """Run ``autotune_baseline_fn``. Returns its output, the arguments that it left,
        their leaves by the positions from before the run, and the positions of those
        that it wrote or replaced. (Not what the kernel's code writes: the function may
        leave such an argument alone.)"""
        baseline_fn = self.settings.autotune_baseline_fn
        assert baseline_fn is not None
        process_group_name = self.kernel.env.process_group_name
        with self._execution_args(baseline=True) as new_args:
            before, structure = tree_flatten(new_args)
            paths = _leaf_paths(new_args)
            # (Held until the comparison: an id serves again once its tensor is freed.)
            held = [_tensor_operands((leaf,)) for leaf in before]
            versions = [_versions(tensors) for tensors in held]
        try:
            with _outside_of_the_search():
                baseline_output = baseline_fn(*new_args)
                synchronize_device()
        except Exception as e:
            raise exc.AutotuneError(
                "Custom baseline function failed while computing baseline.\n"
                f"Baseline function: {baseline_fn}\n"
            ) from e
        leaves, structure_after = tree_flatten(new_args)
        now = [_tensor_operands((leaf,)) for leaf in leaves]
        written = {
            index
            for index, (tensors, version) in enumerate(zip(held, versions, strict=True))
            if _versions(tensors) != version
        }
        custom_check = self.settings.autotune_baseline_accuracy_check_fn is not None
        moved = set[int]()
        if structure_after == structure:
            written.update(
                index
                for index, (old, new) in enumerate(zip(held, now, strict=True))
                if new and [*map(id, new)] != [*map(id, old)]
            )
        else:
            # The function added or dropped an entry of a list or a dict, which no
            # candidate does. The tensors from before count, if the arguments still hold
            # them in the same order or each in its place. Otherwise it is not known what
            # it computed for which place: insert(0, x) moves the others.
            if [id(t) for ts in now for t in ts] != [id(t) for ts in held for t in ts]:
                places = {path: node for path, node, _ in _nodes_with_paths(new_args)}
                moved = {
                    index
                    for index, path in enumerate(paths)
                    if held[index]
                    and places.get(path, before[index]) is not before[index]
                }
                written |= moved
            leaves = before
            if not custom_check:  # (which gets what the function left)
                new_args = tree_unflatten(before, structure)
        compared = (
            self.settings.autotune_accuracy_check
            and not custom_check
            and os.getenv("CHECK_INPUT_ACCURACY", "1") == "1"
        )
        if not all_ranks_agree(not (moved and compared), process_group_name):
            raise exc.AutotuneError(
                "Custom baseline function added or dropped entries of its arguments and "
                "moved or replaced others, so no config can be compared with it. Write "
                f"to the tensors in place.\nBaseline function: {baseline_fn}\n"
            )
        return baseline_output, new_args, leaves, written

    def _agree_on_copies(self) -> None:
        """Raise on every rank if copies of the arguments would not take the same tensors
        in symmetric memory in the same order. Each such copy is a collective, and a rank
        would wait in it alone."""
        name = self.kernel.env.process_group_name
        if name is None:
            return
        # (A tensor that is in several places is copied once.)
        first: dict[int, int] = {}
        plan = [
            (
                path_order(path),
                first.setdefault(id(tensor), len(first)),
                (tuple(tensor.shape), str(tensor.dtype), tensor.is_contiguous()),
            )
            for path, tensor in symmetric_tensors(self.args, name)
        ]
        if any(other != plan for other in all_gather_object(plan, name)):
            raise exc.AutotuneError(
                "The arguments in symmetric memory are not alike on all ranks (their "
                "places, sizes, dtypes and layouts, and which are one tensor), so the "
                "ranks cannot copy them together."
            )

    def _with_symmetric_memory_of_other_ranks(
        self, indices: Sequence[int]
    ) -> list[int]:
        """``indices`` and those of the arguments in symmetric memory that another rank's
        baseline wrote. Copying one is a collective, in which every rank takes part."""
        name = self.kernel.env.process_group_name
        if name is None or not dist.is_initialized():
            return [*indices]
        # By their paths: a rank may have the entries of a dict in another order.
        places = [path_order(path) for path in _leaf_paths(self.args)]
        leaves = tree_flatten(self.args)[0]
        own = [
            places[index]
            for index in indices
            if any(
                is_symm_mem_tensor(tensor, name)
                for tensor in _tensor_operands((leaves[index],))
            )
        ]
        written = {place for rank in all_gather_object(own, name) for place in rank}
        # A rank can write ordinary arguments alone. Only the shared
        # mutation set tells every rank to expect collective copies.
        self._copies_symmetric_memory = bool(written)
        self._written_by_other_ranks = {
            index for index, place in enumerate(places) if place in written
        } - {*indices}
        return sorted({*indices, *self._written_by_other_ranks})

    @property
    def _compared_arg_indices(self) -> list[int]:
        """The arguments that this rank's baseline wrote. If there are any, the accuracy
        check compares every argument."""
        return [
            index
            for index in self.mutated_arg_indices
            if index not in self._written_by_other_ranks
        ]

    def _baseline_mutations(
        self, leaves: Sequence[object], written: AbstractSet[int]
    ) -> list[int]:
        """The arguments that the baseline's run wrote, by their positions in
        ``leaves``, the flattened copies that it ran on: those in ``written``, and
        any other whose values changed.

        The values alone miss an output buffer that held the baseline's result
        before the run: one that an earlier call filled, or that the allocator
        made of a freed result, as for a graph compiled again and called on the
        same inputs. No candidate's output would then be compared, and a config
        that writes wrong values could win."""
        # The original pytree positions, which every candidate-copy path uses:
        # an opaque dataclass or callback has one, also with several fields,
        # closure cells or defaults that contain tensors.
        pairs = [*zip(tree_flatten(self.args)[0], leaves, strict=False)]
        mutated = [
            index
            for index, (old, new) in enumerate(pairs)
            if index in written or _values_changed(old, new)
        ]
        self._unchanged_arg_indices = {
            index
            for index in mutated
            if index not in written
            and not _values_changed(*pairs[index], equal=same_values)
        }
        return mutated

    def _warn_unpoisoned_allocator(self) -> None:
        """Say once per process that the runs this process checks get no
        poison under its allocator backend, which lists no blocks
        (``unlisted_allocator_backend``): they may pass on values an earlier
        run left in the memory they recycle. The backend is a process's own:
        one chosen in ``PYTORCH_ALLOC_CONF`` is the benchmark worker's too,
        an allocator installed with
        ``torch.cuda.memory.change_current_allocator`` is not, and the
        candidates that worker checks are then poisoned as usual."""
        global _unpoisoned_allocator_warned
        if _unpoisoned_allocator_warned:
            return
        backend = unlisted_allocator_backend(self.kernel.env.device)
        if backend is None:
            return
        _unpoisoned_allocator_warned = True
        self.log.warning(
            "Freed-memory poisoning before the accuracy-checked runs of this "
            f"process is skipped: its CUDA allocator backend {backend!r} "
            "lists no blocks."
        )

    def _warn_about_nan_baseline(
        self,
        output: object,
        mutated_arg_idxs: Sequence[int],
        post_args: Sequence[object],
    ) -> None:
        """Warn about baseline tensors that hold NaNs only.

        The accuracy check counts a NaN that matches a NaN as accurate, so a
        baseline config that overflows, say, passes every candidate as broken
        as itself.  ``mutated_arg_idxs`` index the flattened arguments; the
        warning names the argument each one belongs to.
        """
        output_flat, _ = tree_flatten(output)
        post_args_flat, _ = tree_flatten(post_args)
        outputs = [
            index
            for index, leaf in enumerate(output_flat)
            if isinstance(leaf, torch.Tensor) and entirely_nan(leaf)
        ]
        arguments = [
            index
            for index in mutated_arg_idxs
            if isinstance(post_args_flat[index], torch.Tensor)
            and entirely_nan(post_args_flat[index])
        ]
        if not (outputs or arguments):
            return
        output_names = _leaf_names(output, "output")
        argument_names = self._flattened_argument_names()
        names = [output_names[index] for index in outputs]
        names += [argument_names[index] for index in arguments]
        self.log.warning(
            f"Every element of the accuracy baseline's {' and '.join(names)} "
            "is NaN. A NaN that matches a NaN counts as accurate, so every "
            "config that also produces only NaNs there passes the accuracy "
            "check; if the kernel should produce numbers for these inputs, "
            "the baseline is wrong (an overflow, say)."
        )

    def _flattened_argument_names(self) -> list[str]:
        """A name for each leaf of the flattened arguments: the position of
        its argument and its path there (``argument 2[1]``), as outputs are
        named by theirs (``_leaf_names``)."""
        return [
            name
            for position, arg in enumerate(self.args)
            for name in _leaf_names(arg, f"argument {position}")
        ]

    def _kernel_baseline(self) -> tuple[object, Sequence[object]]:
        """The kernel's own baseline run (``_compute_reference_baseline``).
        When no config runs and an attempt failed with the kernel's own
        error for the call's arguments (``_raised_by_host_code``), the first
        such error is raised as it is, as a call that does not autotune
        raises it, not ``exc.InvalidConfig`` for a config that failed.  The
        attempts are those of every failure: the fallbacks do not look at
        whose error it is.  An unrecoverable runtime error keeps its report:
        the device may be in a bad state.  Behind a prelude, a search that is
        left without a baseline after an attempt ran out of memory refuses the
        prelude (``PreludeRefused``), as its arguments take memory too: alone,
        the kernel may be tuned.  The error of the baseline can hide such an
        attempt: it is that of the reference config, and the configs sampled
        in its place may have run out of memory.  (Two configs that disagree,
        an ``exc.AutotuneError``, did run.)"""
        errors: list[Exception] = []
        self._kernel_errors = errors
        self._baseline_out_of_memory = False
        try:
            return self._compute_reference_baseline()
        except Exception as failed:
            if _baseline_failure_is_unrecoverable(failed):
                raise
            none_ran = isinstance(failed, exc.InvalidConfig)
            if self._benchmark_prelude is not None and (
                _baseline_failure_is_oom(failed)
                or (none_ran and self._baseline_out_of_memory)
            ):
                raise PreludeRefused(
                    "the accuracy baseline ran out of GPU memory beside the "
                    "arguments of the benchmark prelude"
                ) from failed
            if not errors or not none_ran:
                raise
        finally:
            self._kernel_errors = None
        raise errors[0]

    def _compute_reference_baseline(self) -> tuple[object, Sequence[object]]:
        """Run a config to produce the accuracy baseline output.

        Returns the output and the (cloned) arguments it ran on.

        The execution default goes first when it differs from the autotuning
        reference config: a compiler heuristic that promotes it (a tensor-core
        lowering) gives the fast candidates its arithmetic -- the accumulation
        order of an MMA -- which the conservative reference's SIMT code does
        not share, and a kernel whose bf16 intermediates amplify that
        difference would otherwise fail every promoted candidate against the
        reference.  The reference config backs the default off; hardware
        limits Helion cannot model -- Intel per-thread scratch space, shared
        memory, register pressure -- can reject it on a kernel whose smaller
        configs are fine, so such failures back off to smaller block sizes
        instead of aborting the search, as does a compile that outruns the
        candidates' ``autotune_compile_timeout`` or crashes in the precompile
        subprocess (``_compile_baseline_config``).  Failures a smaller config
        cannot fix are raised right away (see _can_back_off_baseline).  Each
        attempt re-clones the arguments so a kernel that mutates its inputs
        before failing cannot poison the baseline.

        A promoted default that runs is checked against the reference: both
        run, and their outputs and mutated arguments must agree to
        ``BASELINE_CONSISTENCY_MAX_RELATIVE_L2`` in relative L2, but for outputs
        that are rounding errors (``_differ_by_rounding``), or the
        search is refused (``exc.AutotuneError``) -- the two are lowerings
        of one kernel over one input, so a difference beyond accumulation
        order means that one of them is wrong, or that the kernel picks one
        of several nearly equal values (an argmax), which the two round
        differently, and the accuracy check cannot tell which.
        """
        reference = self.config_spec.autotune_reference_config()
        execution = self.config_spec.default_config()
        if _config_key(execution) == _config_key(reference):
            return self._run_reference_or_sampled_baseline(reference)
        promoted: tuple[object, Sequence[object]] | None = None
        failed: Exception | None = None
        try:
            promoted = self._run_baseline_config(
                execution, "Execution default", shrink=False
            )
        except Exception as e:
            if _baseline_failure_is_unrecoverable(e):
                # The device may be in a bad state.
                raise
            failed = e
        if promoted is None:
            assert failed is not None
            # The execution default failed -- a config the compiler refused
            # (``exc.InvalidConfig``) or one the device rejected: the
            # reference config exists for exactly this.  The traceback holds
            # this attempt's cloned args and outputs; drop it so they are
            # freed before the next attempt, which starts here, after the
            # handler.
            _free_failed_attempt(failed)
            self.log.warning(
                f"The execution default {execution} failed to compute the "
                f"accuracy baseline ({failed}); retrying with the autotuning "
                "reference config"
            )
            return self._run_reference_or_sampled_baseline(reference, (execution,))
        # (Of the run of the default. That of the reference config writes them again.)
        host_writes = self._host_writes
        # The default's output is the baseline, once the reference agrees
        # with it: the accuracy check judges every candidate against the
        # baseline, so a default whose lowering is wrong would reject the
        # right candidates and keep the wrong ones (full_gla's dqkg at
        # 9534981b9: the promoted tcgen05 default dropped dk's intra-chunk
        # dot, 58 correct warp configs were rejected and a tcgen05 winner
        # shipped a 0.997 relative error).  A reference config the device
        # rejects where the default ran is reported and skips the check, as
        # it never ran before.
        # When output tensor shapes depend on a tuned block size (e.g.
        # ``hl.register_block_size``), match the reference config's output-shape
        # block sizes to ``execution`` and disable shrinking so the consistency
        # check always compares identical shapes elementwise (or logs and skips
        # on any recoverable refusal, never crashing with a false shape mismatch
        # or escaping ``BackendUnsupported``).
        consistency_ref = reference
        has_var_out = bool(self._output_shape_block_indices)
        consistency_shrink = not has_var_out
        skip_consistency = False
        if has_var_out:
            exec_key = self._output_shape_key(execution)
            if exec_key is not None and exec_key != self._output_shape_key(reference):
                matched_ref = self._config_with_output_block_sizes(reference, execution)
                if matched_ref is not None:
                    consistency_ref = matched_ref
                else:
                    skip_consistency = True
                    self.log.warning(
                        "The autotuning reference config cannot match the execution "
                        "default's config-dependent output shape; the execution "
                        "default's output is the accuracy baseline unchecked"
                    )
        if not skip_consistency:
            conservative = None
            failed = None
            try:
                conservative = self._run_baseline_config(
                    consistency_ref,
                    "Autotuning reference config",
                    shrink=consistency_shrink,
                )
            except Exception as e:
                if (
                    not has_var_out and not isinstance(e, exc.InvalidConfig)
                ) or _baseline_failure_is_unrecoverable(e):
                    raise
                self.log.warning(
                    "The autotuning reference config failed to run; the execution "
                    f"default's output is the accuracy baseline unchecked ({e})"
                )
                failed = e
            if conservative is None:
                assert failed is not None
                _free_failed_attempt(failed)
                self._last_baseline_config = execution
                self._host_writes = host_writes
                return promoted
            reason = relative_l2_disagreement(
                promoted, conservative, BASELINE_CONSISTENCY_MAX_RELATIVE_L2
            )
            # The config that ran: with smaller block sizes where the
            # reference config backed off to them.
            compared = self._last_baseline_config
            assert compared is not None
            if reason is not None and not self._differ_by_rounding(
                (execution, promoted), (compared, conservative)
            ):
                self.kernel.maybe_log_repro(self.log.error, self.args, execution)
                raise exc.AutotuneError(
                    "The execution default and the autotuning reference config "
                    f"disagree on the kernel's outputs ({reason}), so neither "
                    "output can be the accuracy baseline the candidates are judged "
                    "against.\n"
                    "Execution default: "
                    f"{self.kernel.format_kernel_decorator(execution, self.settings)}\n"
                    "Autotuning reference config: "
                    f"{self.kernel.format_kernel_decorator(compared, self.settings)}\n"
                    "Pass `autotune_baseline_fn=...` to `@helion.kernel` to provide "
                    "the baseline (e.g. a PyTorch eager implementation of your "
                    "kernel)."
                )
            # Only the promoted result is used by the accuracy check.
            if self._baseline_args_may_cycle:
                del conservative
                gc.collect()
        self._last_baseline_config = execution
        self._host_writes = host_writes
        return promoted

    def _differ_by_rounding(
        self, first: tuple[Config, object], second: tuple[Config, object]
    ) -> bool:
        """Whether two configs disagree on nothing but outputs that are rounding errors::

            d = x - x.mean(-1, True)
            out = d.sum(-1)  # about 1e-7, and other numbers for each order of the adds

        Such an output is almost zero where the kernel's own Python computes in float64
        (``_run_eagerly``), and one with a value has it there as well.

        A wrong config has larger errors, though.  So both also run on inputs of which
        about half moved by one rounding step (``step_toward_zero``).  That changes
        rounding errors by about their own size, and the larger output may be a few times
        the smaller change (``_ROUNDING_MARGIN``).  Both can be wrong: it may not be many
        times what an eager run in fp32 gives either.  An error can be small by chance,
        above all that of a single number, so the most of several moves counts.

        In each comparison the norm and the largest element have to pass: the one tells a
        small error in all rows, the other a large one in a single row.

        The check of the candidates has to let the difference pass, too, and each config
        has to give the same output twice.  Where no input moves, no output counts as
        rounding errors.  The ranks of a distributed search would have to agree on these
        runs, which it does not have.

        A bool or an integer has no rounding errors.  It may differ where inputs that
        hardly differ change it (``_integer_ranges``)."""
        settings = self.settings
        if (
            self.kernel.env.process_group_name is not None
            or settings.autotune_baseline_accuracy_check_fn is not None
            # Another structure, or a NaN on one side.
            or relative_l2_disagreement(first[1], second[1], inf, integers=False)
        ):
            return False
        outputs = [_tensor_operands((result,)) for _, result in (first, second)]
        apart = [
            index
            for index, (a, b) in enumerate(zip(*outputs, strict=True))
            if relative_l2_disagreement(a, b, BASELINE_CONSISTENCY_MAX_RELATIVE_L2)
        ]
        assert apart
        integers = [i for i in apart if not has_fractions(outputs[0][i])]
        apart = [i for i in apart if i not in integers]
        atol, rtol = settings.autotune_baseline_atol, settings.autotune_baseline_rtol
        try:
            for index in apart:
                _assert_close(
                    outputs[1][index],
                    outputs[0][index],
                    atol=DEFAULT_TOL if atol is None else atol,
                    rtol=DEFAULT_TOL if rtol is None else rtol,
                    scale_atol_by_expected_rms=atol is None,
                )
        except AssertionError:
            return False

        def distances(*results: Sequence[torch.Tensor]) -> torch.Tensor:
            """The norm and the largest element of each output that differs, or of what
            separates it from that of another run."""
            rows = [float_distance(*(result[i] for result in results)) for i in apart]
            return torch.tensor(rows, dtype=torch.float64)

        def rerun(config: Config, move: _Move | None = None) -> list[torch.Tensor]:
            role = "Baseline config" + (" on inputs that moved" if move else "")
            run = self._run_baseline_config(config, role, shrink=False, move=move)
            return _tensor_operands((run,))

        def exceed(amounts: torch.Tensor, limits: torch.Tensor) -> bool:
            return not (limits.isfinite() & (amounts <= limits)).all()

        configs = [first[0], second[0]]
        moves = [
            functools.partial(step_toward_zero, seed=seed)
            for seed in range(_ROUNDING_RUNS)
        ]
        run_eagerly = functools.partial(self._run_eagerly, configs[0])

        def pick(*run: object) -> dict[int, torch.Tensor]:
            tensors = _tensor_operands((run,))
            return {i: tensors[i] for i in integers}

        try:
            if integers:
                recorded, others = ({i: t[i] for i in integers} for t in outputs)
                ranges = self._integer_ranges(configs[0], recorded, pick)
                if any(
                    i not in ranges or not ranges[i].allows(t).all()
                    for i, t in others.items()
                ):
                    return False
                again = self._rerun(configs[1], pick)
                if any(not torch.equal(again[i], t) for i, t in others.items()):
                    return False
            if not apart:
                return True
            low, high = torch.stack([*map(distances, outputs)]).sort(0).values
            exact = distances(run_eagerly(wide=True))
            if exceed(_ROUNDING_MARGIN**2 * exact, low):
                return False
            for config, output in zip(configs, outputs, strict=True):
                if distances(output, rerun(config)).any():
                    return False
                changes = [distances(output, rerun(config, move)) for move in moves]
                if exceed(high, _ROUNDING_MARGIN * torch.stack(changes).amax(0)):
                    return False
            eager = [distances(run_eagerly(move)) for move in moves]
            return not exceed(high, _ROUNDING_MARGIN**2 * torch.stack(eager).amax(0))
        except Exception as error:
            if _baseline_failure_is_unrecoverable(error):
                raise
            failed = error
        _free_failed_attempt(failed)
        return False

    def _rerun(
        self, config: Config, pick: _Pick[_Key], move: _Move | None = None
    ) -> dict[_Key, torch.Tensor]:
        """The bool and integer tensors that ``pick`` takes from the output and the
        arguments of one more run of ``config``, a baseline."""
        if self._baseline_args_may_cycle:
            gc.collect()  # The last clone, before the next one.
        # As ``_run_baseline_config``, which compiled it.
        with _searching_candidates():
            compiled = self.kernel.compile_config(config, allow_print=False)
        with self._execution_args(baseline=True) as args:
            if move is not None:
                move(_tensor_operands(args))
        poison_cached_device_memory(self.kernel.env.device)
        output = compiled(*args)
        synchronize_device()
        return _bools_and_integers(pick(output, args))

    def _integer_ranges(
        self, config: Config, recorded: dict[_Key, torch.Tensor], pick: _Pick[_Key]
    ) -> dict[_Key, Range]:
        """The ranges of the bool and integer tensors that ``pick`` takes from a run of
        ``config``, which gave ``recorded`` as a baseline.

        It runs once more on the inputs: what changes by itself has no range.  Then it
        runs six times on inputs that moved by 1/128 (``shake``).  Half of the numbers
        move up and half down, then the other way round, so a sum that is almost at its
        limit crosses it in one of the two.  By chance a sum hardly moves: with a single
        half that was so for 1 of 270 that right configs had on both sides of a limit.

        Nothing has a range in a kernel in which floats decide more than values, or where
        an integer argument shares its memory: it may show the bits of a float that moves,
        or what the kernel writes by another name."""
        if (
            not recorded
            or _an_integer_shares_memory(_tensor_operands((self.args,)))
            or not self.kernel.takes_other_floats
        ):
            return {}
        try:
            again = self._rerun(config, pick)
            ranges = {
                key: Range.of(t)
                for key, t in again.items()
                if torch.equal(t, recorded[key].to(t.device))
            }
            for seed, flip in itertools.product(range(3), (False, True)):
                if ranges:
                    move = functools.partial(shake, seed=seed, flip=flip)
                    moved = self._rerun(config, pick, move)
                    for key, seen in ranges.items():
                        seen.add(moved[key])
            limits = {key: seen.limit() for key, seen in ranges.items()}
            return {key: limit for key, limit in limits.items() if limit is not None}
        except Exception as error:
            if _baseline_failure_is_unrecoverable(error):
                raise
            failed = error
        _free_failed_attempt(failed)
        return {}

    def _allow_ranges(self) -> bool:
        """Look for the ranges of the bool and integer outputs, once, as a candidate
        failed the accuracy check.  Whether there are any: it may pass with them."""
        config, self._ranges_from = self._ranges_from, None
        if config is None:
            return False

        def pick(
            output: object, args: Sequence[object]
        ) -> dict[tuple[int, int], object]:
            leaves = tree_leaves(output), tree_leaves(args)
            slots = [(0, i) for i in range(len(leaves[0]))]
            slots += [(1, i) for i in self.mutated_arg_indices]
            return {(side, i): leaves[side][i] for side, i in slots}

        post_args = self._baseline_post_args
        if post_args is None and self.mutated_arg_indices:
            # (Only the worker's file has them, which takes the memory of the GPU.)
            path = self._precompile_baseline_post_args_path
            assert path is not None
            saved = _load_uncached_baseline_output(path, "cpu")
            post_args = cast("Sequence[object]", saved)
        recorded = _bools_and_integers(pick(self._baseline_output, post_args or ()))
        del post_args
        ranges = self._integer_ranges(config, recorded, pick)
        # The worker runs the next config.
        torch.cuda.empty_cache()
        self._roundoff = RoundoffLimits(
            *(
                {**(old or {}), **{i: r for (at, i), r in ranges.items() if at == side}}
                for side, old in enumerate(self._roundoff)
            )
        )
        return bool(ranges)

    def _run_eagerly(
        self, config: Config, move: _Move | None = None, *, wide: bool = False
    ) -> list[torch.Tensor]:
        """The outputs of the kernel's own Python and the arguments that it leaves, as
        ``_tensor_operands`` has those of ``_run_baseline_config``.  ``wide``: computed
        ``in_float64``."""
        # (an inference tensor takes no write elsewhere)
        with torch.inference_mode(False):
            args = _clone_args(self.args, None)
            if move is not None:
                move(_tensor_operands(args))
        with TimeLimit(_EAGER_SECONDS):
            if wide:
                args = widened(args)
            with in_float64() if wide else contextlib.nullcontext():
                output = self.kernel.run_ref_beside_config(args, config)
        synchronize_device()
        return _tensor_operands(((output, args),))

    def _run_reference_or_sampled_baseline(
        self, reference: Config, tried: Sequence[Config] = ()
    ) -> tuple[object, Sequence[object]]:
        """The autotuning reference config's baseline run, or, when the
        compiler refuses it and every shrink of it, the first that runs of the
        compiler's seeds and then configs sampled from the search space
        (``_sampled_baseline_configs``).

        A backend can decline a kernel's conservative lowering for a reason no
        block size fixes (the cute backend refuses an ``hl.split`` exchange
        its lane-loop proof cannot settle under the default layouts) while
        other points of the search space compile and run; without a baseline
        the search never starts.  Any config that runs is as good an oracle
        as the reference was: both are lowerings of the kernel over its
        input.  Up to ``_MAX_SAMPLED_BASELINE_ATTEMPTS`` sampled configs
        reach the compiler; one the backend refuses in code generation
        (``_refused_in_codegen``) does not count, up to
        ``_MAX_SAMPLED_BASELINE_DRAWS`` configs in all, as the search space
        of such a kernel can be mostly refusals.  The ranks of a distributed
        search draw the same samples and decide each alike: a sample is the
        baseline where it ran on every rank, and counts unless every rank
        refused it.  An unrecoverable runtime error, or a failure the backend
        classifies as a bug rather than a config's (``_can_back_off_baseline``),
        still stops the search right away, as does a reference whose every
        attempt compiled past ``autotune_compile_timeout``: a sampled config
        is no likelier to compile in time than a smaller block size of the
        reference, and each of the ``_MAX_SAMPLED_BASELINE_ATTEMPTS`` would
        wait out the deadline and the kill's grace period again.  ``tried``
        holds a config that already failed (the execution default), which
        the seeds among the sampled configs skip, as they skip ``reference``
        and the smaller block sizes that were tried for it; a random draw
        is compared with none of them.  The reference config and the
        execution default are the kernel's own and compile as they are; the
        sampled configs are a search's candidates, under its overrides and
        through its filter."""
        failures: list[Exception] = []
        # The reference config and the smaller block sizes tried for it.
        attempted: list[Config] = []
        try:
            return self._run_baseline_config(
                reference,
                "Autotuning reference config",
                failures=failures,
                attempted=attempted,
            )
        except exc.InvalidConfig as error:
            cause = error.__cause__
            if _baseline_failure_is_unrecoverable(error) or (
                isinstance(cause, Exception) and not self._can_back_off_baseline(cause)
            ):
                # The device is in a bad state, or a bug no config avoids.
                raise
            if failures and all(
                isinstance(failure, _BaselineAttemptError) and failure.timed_out
                for failure in failures
            ):
                raise
            reference_error = error
        # After the handler, as after each sampled config's below: the next
        # attempt clones the arguments once the failed one's are freed.
        _free_failed_attempt(reference_error)
        attempts = 0
        for config in self._sampled_baseline_configs(
            _MAX_SAMPLED_BASELINE_DRAWS, (*attempted, *tried)
        ):
            refused: list[Exception] = []
            result: tuple[object, Sequence[object]] | None = None
            failed: Exception | None = None
            try:
                result = self._run_baseline_config(
                    config, "Sampled baseline config", shrink=False, refused=refused
                )
            except Exception as e:
                if _baseline_failure_is_unrecoverable(e):
                    raise
                failed = e
            if failed is not None:
                if refused:
                    # Code generation refused the config, so the attempt
                    # cloned no arguments (``_run_baseline_config``): only
                    # the traceback goes.  Such refusals can be most of the
                    # draws, and a collection takes longer than one of them.
                    _detach_error(failed, sys.exc_info()[1])
                else:
                    _free_failed_attempt(failed)
                self.log.warning(f"Sampled baseline config {config} failed ({failed})")
            # The ranks decide each sample alike, in one collective: a rank that
            # decided alone could stop drawing where its peers go on, and each
            # draw syncs a seed between them (``random_config``).  A rank whose
            # run hit an unrecoverable error stopped above, without a collective.
            outcomes = all_gather_object(
                (result is not None, bool(refused)),
                process_group_name=self.kernel.env.process_group_name,
            )
            if all(ran for ran, _ in outcomes):
                assert result is not None
                cause = reference_error.__cause__ or reference_error
                self.log.warning(
                    f"Using the sampled config {config} for the accuracy baseline; "
                    f"the autotuning reference config {reference} failed to run "
                    f"({cause})"
                )
                return result
            if result is not None:
                self.log.warning(
                    f"Sampled baseline config {config} failed on a peer rank"
                )
                # This rank's run of it goes as a failed attempt does: its
                # output and clones are freed before the next sample's.
                result = None
                gc.collect()
            if not all(was_refused for _, was_refused in outcomes):
                attempts += 1
                if attempts == _MAX_SAMPLED_BASELINE_ATTEMPTS:
                    break
        raise reference_error

    def _sampled_baseline_configs(
        self, count: int, tried: Sequence[Config]
    ) -> Iterator[Config]:
        """Up to ``count`` configs of the search space to try for the
        baseline, drawn as they are tried: the compiler's seeds but those
        ``tried`` already, then random configs; none when the spec cannot
        generate them.  The seeds come first: they are the backend's picks
        of configs that lower the kernel well, where a random point of a
        search space most of which a backend refuses (lane-loop and tile
        limits) seldom runs, and a random draw that fails (no valid point
        found) ends the configs without dropping the seeds.

        They are candidates of the search and come as its candidates do:
        from the generation a search builds (``PopulationBasedSearch``:
        under ``autotune_config_overrides``, with the advanced-controls
        files of ``autotune_search_acf``, and with the compiler's coverage
        choices frozen where ``disable_autotuner_heuristics`` freezes them),
        and through the user's ``autotune_config_filter`` and the backend's
        screen (``_baseline_candidate``).  They are built under the
        overrides; the user's filter may then rewrite or drop each, and the
        backend's screen rules out what the filter returns, as for the
        search's candidates (``BaseSearch._apply_config_filter``).  Two
        seeds the filter rewrites into one config are one candidate, and so
        are a seed and a config ``tried`` that the spec normalizes alike
        (``_baseline_config_key``).

        A seed that the filter or the screen drops, or that repeats a
        config, is none of the ``count``: the seeds are a list that ends.
        A random draw is one of the ``count`` also where the filter or the
        screen drops it, so a filter that takes no config ends the draws.
        The caller decides each config in one collective of the ranks of a
        distributed search (``_run_reference_or_sampled_baseline``), which
        are handed the same configs in the same order: the seeds, the
        filter and the screen do not depend on the rank, the ranks that
        fall back tried the same configs for the reference, and each draw
        syncs a seed (``random_config``)."""
        try:
            generation = self.config_spec.create_config_generation(
                overrides=self.settings.autotune_config_overrides or None,
                advanced_controls_files=self.settings.autotune_search_acf or None,
                process_group_name=self.kernel.env.process_group_name,
                compiler_coverage_enabled=(
                    not self.settings.disable_autotuner_heuristics
                ),
            )
        except Exception as e:
            self.log.warning(f"No sampled baseline configs: {e}")
            return
        # The seed transfer skips seeds the spec can't hold itself; an error
        # past it is a bug, which surfaces.
        known = {self._baseline_config_key(config) for config in tried}
        seeds = 0
        for _, seed in generation.seed_flat_config_pairs():
            if seeds >= count:
                return
            config = self._baseline_candidate(seed)
            if config is None:
                continue
            key = self._baseline_config_key(config)
            if key in known:
                continue
            known.add(key)
            seeds += 1
            yield config
        for _ in range(count - seeds):
            try:
                config = generation.random_config()
            except exc.InvalidConfig as e:
                self.log.warning(f"No more sampled baseline configs: {e}")
                return
            candidate = self._baseline_candidate(config)
            if candidate is not None:
                yield candidate

    def _baseline_config_key(self, config: Config) -> object:
        """What tells two baseline configs apart: the key of ``config`` as
        the spec normalizes it (``ConfigSpec.normalized_config``), which is
        the copy that ``BoundKernel.compile_config`` takes before any
        render of it.  A key that the compile drops, one that a filter
        added, say, makes no second config of one that was tried.  A config
        whose render rolled (``BoundKernel.render_rolled_fallback``) is
        keyed by the form it had before, not by the rolled form that
        compiled: a seed equal to the rolled form is compiled again, and
        takes an attempt where it fails past code generation.  A config
        that the spec cannot normalize, or that cannot be keyed, is
        compared as it is: by its own key, or, where a value of it has none
        (a set, say), by identity, as a candidate of its own.  The spec's
        error may be of any type, since a filter can write any value, also
        one that the spec computes with: on a target that takes
        ``maxnreg``, a ``num_warps`` of zero beside a ``maxnreg`` is a
        division by zero.  No such error may end the baseline here, outside
        any attempt: the compile runs the same normalization and raises the
        same error in the config's attempt, where the fallback judges it
        like every other error of a config."""
        try:
            return _config_key(self.config_spec.normalized_config(config))
        except Exception:
            pass
        try:
            return _config_key(config)
        except TypeError:
            return _ConfigObjectIdentity(config)

    def _baseline_candidate(self, config: Config) -> Config | None:
        """A sampled baseline ``config`` as the search would try it, or None
        where the search would not: what the user's
        ``autotune_config_filter`` makes of it (the filter may rewrite a
        config or drop it), unless the backend's screen rules that out
        (``Backend.autotune_config_is_viable``).  The search passes every
        candidate through both before it compiles it
        (``BaseSearch._apply_config_filter``)."""
        candidate: Config | None = config
        if (config_filter := self.settings.autotune_config_filter) is not None:
            with outside_of_searches(), _outside_of_the_search():
                candidate = config_filter(config)
        if candidate is None or not self.config_spec.backend.autotune_config_is_viable(
            self.config_spec, candidate
        ):
            self.log.debug(lambda: f"Sampled baseline config {config} is filtered out")
            return None
        return candidate

    def _run_baseline_config(
        self,
        config: Config,
        role: str,
        *,
        shrink: bool = True,
        failures: list[Exception] | None = None,
        refused: list[Exception] | None = None,
        attempted: list[Config] | None = None,
        move: _Move | None = None,
    ) -> tuple[object, Sequence[object]]:
        """Compile and run ``config`` on cloned arguments for the accuracy
        baseline: ``(output, args)``, the arguments as the run left them.
        ``move`` changes the tensors among the clones ahead of the run.
        With ``shrink`` (the reference config) a failure a smaller config
        might avoid backs off the block sizes up to
        ``_MAX_REFERENCE_BASELINE_ATTEMPTS`` times; a failure nothing fixes
        is raised as ``exc.InvalidConfig`` naming ``role``.  Without it
        (the execution default) every failure but an unrecoverable runtime
        error is raised as is -- a compile-time ``exc.InvalidConfig``
        included -- for the caller to fall back; the unrecoverable error is
        raised as ``exc.InvalidConfig`` *from* it
        (``_baseline_failure_is_unrecoverable``).  A config whose compile
        outruns the candidates' deadline or crashes the precompile subprocess
        fails the same way, before it runs here (``_compile_baseline_config``).
        ``failures`` collects the error of each failed attempt, ``refused``
        that of each attempt this process's code generation refused
        (``_compile_baseline_config``), ``attempted`` every config that was
        tried (``config`` and its smaller block sizes), and ``_kernel_errors``
        those that are the kernel's own."""
        if failures is None:
            failures = []
        failure: tuple[Exception, Config, str] | None = None
        shrinks = 0
        outer = sys.exc_info()[1]
        while True:
            if attempted is not None:
                attempted.append(config)
            compiled = self._compile_baseline_config(config, refused=refused)
            # A config that did not compile clones no arguments: after an
            # unrecoverable error the device may be in a bad state.
            new_args: Sequence[object] = ()
            counters: list[list[tuple[int, int]]] = []
            if not isinstance(compiled, Exception):
                try:
                    with self._execution_args(baseline=True) as new_args:
                        if move is not None:
                            with torch.inference_mode(False):
                                move(_tensor_operands(new_args))
                        counters = _leaf_versions(new_args)
                except Exception as e:
                    self._baseline_out_of_memory |= _baseline_failure_is_oom(e)
                    # _execution_args already shares a local copy
                    # failure before any peer can launch the baseline.
                    raise
            shared = False
            try:
                if isinstance(compiled, Exception):
                    raise compiled
                # The baseline's fresh outputs must not inherit a previous
                # run's values either (see poison_cached_device_memory).
                if self.settings.autotune_accuracy_check:
                    poison_cached_device_memory(self.kernel.env.device)
                baseline_output = compiled(*new_args)
                synchronize_device()
                self._host_writes = frozenset(
                    index
                    for index, (before, after) in enumerate(
                        zip(counters, _leaf_versions(new_args), strict=False)
                    )
                    if before != after
                )
                shared = True
                if (peer := self._peer_run_failure(None)) is not None:
                    raise peer
            except Exception as e:
                self._baseline_out_of_memory |= _baseline_failure_is_oom(e)
                # Read from the traceback, which the fallbacks drop.
                if self._kernel_errors is not None and _raised_by_host_code(
                    e, compiled
                ):
                    self._kernel_errors.append(e)
                if (
                    e is not compiled
                    and not shared
                    and (peer := self._peer_run_failure(e)) is not None
                ):
                    # Every rank goes on with the same failure.
                    _detach_error(e, outer)
                    e = peer
                failures.append(e)
                if not shrink and not match_unrecoverable_runtime_error(e):
                    raise e
                if not self._can_back_off_baseline(e):
                    # A smaller config cannot fix this; report it as is, with
                    # its traceback.
                    failure = (e, config, role)
                    break
                # The traceback holds this attempt's cloned args and outputs,
                # as does this frame (a run whose synchronization failed
                # returned its output): drop them so they are freed before
                # the next attempt.
                _detach_error(e, outer)
                new_args = ()
                baseline_output = None
                if failure is None:
                    failure = (e, config, role)
                shrinks += 1
                if (
                    shrinks >= _MAX_REFERENCE_BASELINE_ATTEMPTS
                    or _launch_has_too_many_programs(e)
                ):
                    break
                smaller = self._smaller_baseline_config(config, e)
                if smaller is None:
                    break
                self.log.warning(
                    f"Autotuning reference config {config} failed ({e}); retrying "
                    f"the baseline with block sizes {smaller.config.get('block_sizes')}"
                )
                config = smaller
            else:
                if failure is not None:
                    self.log.warning(
                        f"Using block sizes {config.config.get('block_sizes')} for the "
                        "accuracy baseline; the autotuning reference config "
                        f"{failure[1]} failed to run"
                    )
                self._last_baseline_config = config
                return baseline_output, new_args
            # Python 3.10 also holds the traceback until the handler ends.
            # A precompile or run can leave cycles. Avoid a collection
            # on plain tensor inputs and on refusals without a pool.
            if (
                not isinstance(compiled, Exception) or self._precompile_pool_enabled()
            ) and self._baseline_args_may_cycle:
                gc.collect()

        assert failure is not None
        error, baseline_config, role = failure
        decorator = self.kernel.format_kernel_decorator(baseline_config, self.settings)
        log_generated_triton_code_debug(
            self.log,
            self.kernel,
            baseline_config,
            prefix=f"Generated Triton code for {decorator}:",
        )
        self.kernel.maybe_log_repro(self.log.error, self.args, baseline_config)
        timed_out = ""
        if any(isinstance(e, _BaselineAttemptError) and e.timed_out for e in failures):
            timed_out = (
                "A compile past autotune_compile_timeout="
                f"{self.settings.autotune_compile_timeout}s was killed: set "
                "HELION_AUTOTUNE_COMPILE_TIMEOUT higher if the kernel's compile "
                "needs longer.\n"
            )
        raise exc.InvalidConfig(
            f"{role} failed while computing baseline.\n"
            f"{role}: {decorator}\n"
            f"{SUPPRESSED_TRITON_CODE_MSG}\n"
            f"{timed_out}"
            "To work around this error, you could set `@helion.kernel(autotune_baseline_fn=...)` "
            "to provide a custom baseline function (e.g. PyTorch eager implementation of your kernel)."
        ) from error

    def _compile_baseline_config(
        self, config: Config, *, refused: list[Exception] | None = None
    ) -> CompiledConfig | Exception:
        """Compile a baseline attempt's ``config``: the compiled function, or
        the error the attempt fails with (code generation's, say).
        ``refused`` collects the error with which this process's code
        generation refused the config (``_refused_in_codegen``): what this
        returns can be a peer rank's failure instead
        (``_shared_baseline_failure``).

        A config or compiled alias retired in an earlier stage is a failed
        attempt before either precompiling or launching the kernel.

        With a precompile pool the backend compile first runs as a
        candidate's does, in an ``autotune_precompile`` subprocess held to
        ``autotune_compile_timeout``, whose binary the attempt's run then
        loads from the backend's on-disk cache.  The baseline used to compile
        only in-process, where no deadline reaches the backend compiler:
        ptxas ran for over two hours on the 8.7 MB PTX of an ``hl.rand``
        kernel's default config (block size 32) and hung a cold autotune
        before its search began.  A precompile killed at the deadline, dead
        from a signal (a crash the in-process compile would repeat here),
        failed without a result, or failed with a result this process could
        not read (either may hide such a crash) fails the attempt with
        ``_BaselineAttemptError``; one that finished, failed with an error
        it reported (the attempt's run reports the failure as it always has)
        or could not start leaves the attempt as without a pool
        (``autotune_precompile`` off, or a backend such as CuTe without one).

        The ranks of a distributed search fail an attempt alike, so all back
        off, fall back or stop alike (``_shared_baseline_failure``).  They
        share how code generation went before any rank copies the arguments
        for precompilation or execution. Each symmetric-memory rendezvous
        is a collective a rank that gave the attempt up would not join.
        They share how the precompile went before the run: killed, raising
        (an out-of-memory error on its copy of the arguments, say) or
        reporting a compile error where a peer's finished -- a rank whose
        compile fails would give the run up while its peers launch it.  An
        unrecoverable runtime error from the host code a fork precompile runs
        to find the launch fails the attempt at once, without a further
        collective: this process's device may be in a bad state.  One a
        spawned precompile reports came from the child's device context, so
        the ranks share it, and every rank stops.
        """
        pool = self._precompile_pool_enabled()
        # Without a pool, code generation still has to succeed on every
        # rank before the execution copy's first rendezvous.
        share_codegen = pool or self.kernel.env.process_group_name is not None
        compiled: CompiledConfig | Exception
        compile_started = time.perf_counter()
        try:
            if self._faulted is not None and config in self._faulted.configs:
                raise _BaselineAttemptError(
                    "Baseline config faulted in an earlier worker"
                )
            with _searching_candidates():
                compiled = self.kernel.compile_config(config, allow_print=False)
            if self._faulted is not None and self._faulted.matches(
                config, compiled, self.config_spec.backend
            ):
                raise _BaselineAttemptError(
                    "Baseline kernel faulted in an earlier worker"
                )
        except Exception as e:
            if refused is not None and _refused_in_codegen(e):
                refused.append(e)
            if not share_codegen or match_unrecoverable_runtime_error(e):
                # No collective: the device may be in a bad state.
                return e
            compiled = e
        finally:
            # A render in this process: the longest sets the render workers'
            # deadline in the batches that follow (``RenderAhead``).
            self._longest_render_seconds = max(
                self._longest_render_seconds, time.perf_counter() - compile_started
            )
        if not isinstance(compiled, Exception):
            _require_arguments_stay(self.kernel)
        # A repeat of the last successful baseline already has its binary.
        if not share_codegen or (
            config is self._last_baseline_config
            and self.kernel.env.process_group_name is None
        ):
            return compiled
        shared = self._shared_baseline_failure(
            compiled if isinstance(compiled, Exception) else None
        )
        if shared is not None:
            return shared
        assert not isinstance(compiled, Exception)
        if not pool:
            return compiled

        # A rank whose allocation or copy fails joins this same agreement
        # from the exception path below. Baselines copy all arguments, even
        # before we know which symmetric tensors a candidate will write.
        checking = False

        def check_peers() -> None:
            nonlocal checking
            checking = True
            failure = self._shared_baseline_failure(None)
            if failure is not None:
                raise failure
            checking = False

        try:
            failed, reported = self._run_baseline_precompile(
                config, compiled, before_rendezvous=check_peers
            )
            if (
                self.settings.autotune_precompile == "fork"
                and self._baseline_args_may_cycle
            ):
                # The precompile future is gone. Free its private copy
                # before the launch makes another one.
                gc.collect()
        except Exception as e:
            if checking:
                # The peer's failure is already shared. A failure of the
                # collective itself propagates as in the other agreements.
                if isinstance(e, _BaselineAttemptError):
                    return e
                raise
            if match_unrecoverable_runtime_error(e):
                return e
            failed, reported = e, None
        if failed is not None:
            shared = self._shared_baseline_failure(failed)
        else:
            shared = self._shared_baseline_failure(reported, reported=True)
        return compiled if shared is None else shared

    def _peer_run_failure(self, error: Exception | None) -> Exception | None:
        """Share a distributed baseline's launch failure (``_shared_baseline_failure``).
        ``error`` is this rank's own, or None. The result is None if no rank failed, or
        if this rank goes on with its own error.

        Even without a precompile pool, a rank retrying alone would gather
        its next code generation result while peers gather what the baseline
        wrote (``_with_symmetric_memory_of_other_ranks``). As for a compile,
        an unrecoverable error leaves the device unable to participate."""
        if self.kernel.env.process_group_name is None or (
            error is not None and match_unrecoverable_runtime_error(error)
        ):
            return None
        if error is not None:
            # Said now, as another rank can keep this one waiting.
            self.log.warning(
                f"A baseline config failed on this rank ({runtime_error_message(error)})"
            )
        shared = self._shared_baseline_failure(error)
        return None if shared is error else shared

    def _shared_baseline_failure(
        self, error: Exception | None, *, reported: bool = False
    ) -> Exception | None:
        """The failure the ranks of a distributed search fail a baseline
        attempt with, given this rank's ``error`` (None for none): this
        rank's ``error`` or a peer's (``_BaselineAttemptFailure.on_a_peer``),
        a failure no config avoids if a rank hit one, else the first failing
        rank's; None when no rank failed.  A ``reported`` error is the
        compile error a precompile reported: where every rank's precompile
        reported one and the ranks classify their errors alike, the attempt
        is left to its runs, which repeat the compile and report the error,
        as without a precompile (and as for a single process), and decide
        alike; where they classify them apart, every rank takes the most
        severe decision, rather than one backing off into the next attempt's
        collectives while another stops.  Where a peer's precompile
        finished, the ranks back off, since a compile failing on some ranks
        only is no fault of the config."""
        failure = (
            _BaselineAttemptFailure.of(
                error, self._can_back_off_baseline(error), reported
            )
            if error is not None
            else None
        )
        entries = all_gather_object(
            failure, process_group_name=self.kernel.env.process_group_name
        )
        failed = [entry for entry in entries if entry is not None]
        for entry in failed:
            if entry.unconfirmed_worker:
                # Stop together before any fallback to another reference
                # or execution config, including under ignore_errors.
                if isinstance(error, _PrecompileWorkerUnkillable):
                    raise error
                raise _PrecompileWorkerUnkillable(f"on a peer rank, {entry.reason}")
        every_rank_reported = len(failed) == len(entries) and all(
            entry.reported for entry in failed
        )
        if not failed or (
            every_rank_reported and len({entry.back_off for entry in failed}) == 1
        ):
            return None

        def backs_off(entry: _BaselineAttemptFailure) -> bool:
            return entry.back_off or (entry.reported and not every_rank_reported)

        shared = next((entry for entry in failed if not backs_off(entry)), failed[0])
        if shared != failure:
            return shared.on_a_peer(backs_off(shared))
        if reported:
            assert error is not None
            failed_here = _BaselineAttemptError(
                shared.reason, back_off=backs_off(shared)
            )
            failed_here.__cause__ = error
            return failed_here
        return error

    def _run_baseline_precompile(
        self,
        config: Config,
        fn: CompiledConfig,
        *,
        before_rendezvous: Callable[[], None] | None = None,
    ) -> tuple[Exception | None, Exception | None]:
        """Precompile ``fn`` for the baseline on arguments laid out as the
        attempt's run clones them, so the subprocess compiles the
        specialization the run then loads from the cache
        (``_create_precompile_future``).  Returns ``(failed, reported)``:
        the attempt's failure when the subprocess did not live to report --
        killed at the deadline, with the compilers it started, dead from a
        signal, or failed without a result -- when it failed and its result
        could not be read here, or when it reported an unrecoverable runtime
        error (a spawned child runs the kernel, on its own device context);
        and the error a precompile that failed reported, both None when it
        finished or could not start.  The precompile reports no failure itself
        (``report_failures``): the attempt's run that follows reports it,
        once.  An unrecoverable runtime error from the host code a fork
        precompile runs in this process is raised, as for a candidate."""
        future = self._create_precompile_future(
            config, fn, baseline=True, before_rendezvous=before_rendezvous
        )
        try:
            future()
        except OSError as e:
            if not future.start_refused:
                raise
            # The system refused the process (a fork without memory or
            # process slots): the attempt compiles without the deadline.
            self.log.debug(
                f"The accuracy baseline's precompile of {config!r} could not "
                f"start ({e}); compiling it in-process"
            )
            return None, None
        if future.failure_reason == "timeout":
            return _BaselineAttemptError(
                f"{future.failure_error()}, killed after {future.elapsed:.1f}s",
                timed_out=True,
            ), None
        if future.exit_signal is not None or future.died_without_result:
            return _BaselineAttemptError(str(future.failure_error())), None
        if future.result_unreadable and not future.ok:
            # What the failed child reported is lost; it may have been an
            # error this process must not repeat, so the attempt fails too.
            return _BaselineAttemptError(
                "the precompile subprocess's result could not be read: "
                f"{future.failure_error()}"
            ), None
        error = future.failure_error()
        if error is not None and match_unrecoverable_runtime_error(error):
            # The child's: this process's device is fine, so the attempt
            # fails with it on every rank (``_shared_baseline_failure``).
            return error, None
        return None, error

    def _baseline_precompile_args_path(
        self, *, before_rendezvous: Callable[[], None] | None = None
    ) -> str | None:
        """The arguments file of the baseline's spawned precompiles: the
        arguments as each attempt clones them (``_clone_args`` gives a lone
        contiguous view a storage of its own, and on some devices another
        alignment, which a kernel can be compiled for; the candidates' file
        keeps the view's whole storage).  Written once, and removed once the
        baseline is computed
        (``_drop_baseline_precompile_args``). If the copy or write fails,
        later attempts of this baseline skip the file. A peer that wrote
        its file would not join another copy's rendezvous."""
        if self._baseline_precompile_args is None:
            self._baseline_precompile_args = False
            path = os.path.join(self._precompile_dir(), "baseline_args.pt")
            error = self._save_kernel_args(
                _clone_args(
                    self.args,
                    self.kernel.env.process_group_name,
                    before_rendezvous=before_rendezvous,
                ),
                path,
            )
            if error is not None:
                _detach_error(error, sys.exc_info()[1])
            if self._baseline_args_may_cycle:
                gc.collect()
            # The copy is freed, but this process's caching allocator keeps
            # its memory reserved, while each spawned child loads its own copy
            # onto the device: give it back first.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Not the error: its traceback would keep the copy alive.
            self._baseline_precompile_args = path if error is None else False
        return self._baseline_precompile_args or None

    def _drop_baseline_precompile_args(self) -> None:
        """Remove the baseline's spawned-precompile arguments file: a full
        copy of the arguments (in host memory where /tmp is a tmpfs) that
        only the baseline's attempts read."""
        path = self._baseline_precompile_args
        if path is False and self.kernel.env.process_group_name is None:
            return
        # A peer that wrote its file will copy again for the next
        # shape-matched baseline. Even a rank whose write failed must join.
        self._baseline_precompile_args = None
        if path:
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)

    def _smaller_baseline_config(
        self, config: Config, error: Exception
    ) -> Config | None:
        """The config to try after ``config`` failed with ``error``: its largest
        block size halved, or None where every block size is at its minimum.

        A compile past the deadline costs the whole deadline, and how long one takes
        depends on how many elements the tile has. So after such a compile every block
        size is halved: a start at [32, 32] goes on with [16, 16], [8, 8] and [4, 4]
        instead of [16, 32], [16, 16] and [8, 16]."""
        smaller = None
        if isinstance(error, _BaselineAttemptError) and error.timed_out:
            smaller = self.config_spec.halve_block_sizes(config)
        return smaller or self.config_spec.shrink_block_sizes_once(config)

    def _can_back_off_baseline(self, error: Exception) -> bool:
        """Whether a smaller config might avoid *error* from a baseline attempt.

        Uses the same classification as benchmarking a candidate: failures it
        skips as config-specific (e.g. out of resources) may go away with
        smaller block sizes, while unrecoverable runtime errors and errors it
        raises (bugs) will not.  A compile past the deadline or one that
        crashed its precompile subprocess backs off too: a smaller block
        gives the compiler less code (``hl.rand``'s Philox rounds grow with
        it).  So does a precompile that failed on some ranks of a
        distributed search only (``_shared_baseline_failure``).  A precompile
        child's error, a stand-in of its class (``RemoteError.to_exception``),
        is classified as the child classified the real error, which type rules
        (``OutOfResources``) match.
        """
        if isinstance(error, _BaselineAttemptError):
            return error.back_off
        if match_unrecoverable_runtime_error(error):
            return False
        action = (
            getattr(error, "remote_classification", None)
            or self.config_spec.backend.classify_autotune_exception(error)
            or classify_triton_exception(error)
        )
        return action != "raise"

    def _compute_effective_tolerances(self) -> tuple[float, float]:
        """
        Compute effective tolerances based on the dtypes in the baseline output.

        For low-precision dtypes (fp8), we need stricter tolerances to ensure
        bitwise comparison works correctly. This method automatically detects
        such dtypes and adjusts tolerances accordingly.

        Returns:
            A tuple of (atol, rtol) to use for accuracy validation.
        """
        # Get user-specified or default tolerances
        atol = self.settings.autotune_baseline_atol
        rtol = self.settings.autotune_baseline_rtol

        # Collect the dtypes of the baseline's output and of the args that it wrote (not
        # of an input that is compared because it holds a NaN)
        dtypes = tensor_dtypes(self._baseline_output)
        if (
            self._compared_arg_indices
            and self._baseline_post_args is not None
            and self.settings.autotune_baseline_accuracy_check_fn is None
        ):
            post_args = tree_flatten(self._baseline_post_args)[0]
            for index in self._compared_arg_indices:
                if index not in self._unchanged_arg_indices:
                    dtypes.update(tensor_dtypes(post_args[index]))

        # Only apply strict tolerances if ALL dtypes are fp8
        # Mixed dtypes (fp8 + fp32) would be too strict with atol=0.0, rtol=0.0
        all_dtypes_are_fp8 = dtypes and all(is_fp8_dtype(dtype) for dtype in dtypes)

        if all_dtypes_are_fp8:
            if self._fp8_accuracy == "bitwise":
                # All dtypes are fp8 - use bitwise comparison unless the user
                # explicitly set either tolerance value (i.e., not None); an
                # explicit 0/0 selected this mode and is returned below.
                if atol is None and rtol is None:
                    self.log(
                        f"Detected fp8 dtype(s) in output: {dtypes}. "
                        "Using bitwise comparison (atol=0.0, rtol=0.0) for autotuning accuracy check."
                    )
                    return 0.0, 0.0
            else:
                # The dequantized comparison admits one fp8 ulp on top of the
                # ordinary tolerances (see accuracy._assert_close_fp8_ulp).
                self.log(
                    f"Detected fp8 dtype(s) in output: {dtypes}. "
                    "Comparing dequantized values within one fp8 ulp plus the "
                    "tolerances for the autotuning accuracy check "
                    "(autotune_fp8_accuracy='ulp')."
                )

        # Use user-specified values or defaults
        return (
            atol if atol is not None else DEFAULT_TOL,
            rtol if rtol is not None else DEFAULT_TOL,
        )

    def _decide_num_jobs(self) -> int:
        if not self.settings.autotune_precompile:
            return 1

        jobs = self.settings.autotune_precompile_jobs
        if not jobs:
            jobs = os.cpu_count() or 1

        if self.settings.autotune_precompile != "spawn":
            return jobs

        memory_per_job = _estimate_tree_bytes(self.args) + _estimate_tree_bytes(
            self._baseline_output
        )
        memory_per_job *= 2  # safety factor
        if memory_per_job <= 0:
            return jobs

        device = self.kernel.env.device
        if device.type != "cuda":
            # TODO(jansel): support non-cuda devices
            return jobs

        available_memory, _ = torch.cuda.mem_get_info(device)
        jobs_by_memory = available_memory // memory_per_job
        if jobs_by_memory < jobs:
            gib_per_job = memory_per_job / (1024**3)
            available_gib = available_memory / (1024**3)
            if jobs_by_memory > 0:
                self.log.warning(
                    f"Reducing autotune precompile spawn jobs from {jobs} to {jobs_by_memory} "
                    f"due to limited GPU memory (estimated {gib_per_job:.2f} GiB per job, "
                    f"{available_gib:.2f} GiB free). "
                    f"Set HELION_AUTOTUNE_PRECOMPILE_JOBS={jobs_by_memory} "
                    "to make this lower cap persistent, "
                    'set HELION_AUTOTUNE_PRECOMPILE="fork" to disable spawning, or reduce GPU memory usage.'
                )
            else:
                raise exc.AutotuneError(
                    "Autotune precompile spawn mode requires at least one job, but estimated "
                    "memory usage exceeds available GPU memory."
                    f"Estimated {gib_per_job:.2f} GiB per job, but only "
                    f"{available_gib:.2f} GiB free. "
                    'Set HELION_AUTOTUNE_PRECOMPILE="fork" to disable spawning, or reduce GPU memory usage.'
                )
            jobs = jobs_by_memory

        return jobs

    def _precompile_context(
        self, *, jobs: int | None = None, report_failures: bool = True
    ) -> PrecompileContext:
        """Build the narrow context that PrecompileFuture needs: ``jobs``
        concurrent precompiles (by default the search's, decided after the
        accuracy baseline) and whether a failure is reported."""
        return PrecompileContext(
            settings=self.settings,
            log=self.log,
            kernel=self.kernel,
            args=self.args,
            jobs=self._jobs if jobs is None else jobs,
            report_failures=report_failures,
        )

    def _precompile_dir(self) -> str:
        """The precompile tmpdir, created on first use."""
        if self._precompile_tmpdir is None:
            self._precompile_tmpdir = tempfile.TemporaryDirectory()
        return self._precompile_tmpdir.name

    def _check_benchmark_prelude(self) -> None:
        """A search behind a prelude takes every reading in the benchmark
        worker, between an L2 flush and a CUDA event pair or trace marker
        (``benchmark_prelude``): refuse the setups that time elsewhere or
        without a flush before every call, as rotating input banks refuse
        theirs."""
        assert self._benchmark_prelude is not None
        mismatch = self._benchmark_prelude.mismatch(self.args)
        if mismatch is not None:
            # The worker runs every candidate on the prelude's arguments:
            # they must be the ones this search specialized and checked its
            # candidates on (a block that covers another kernel's search, or
            # arguments not given as the compiled function takes them).
            raise PreludeRefused(
                f"the benchmark prelude is not of this search's call: {mismatch}"
            )
        reason = benchmark_prelude_unsupported(
            self.settings, self.config_spec, self.kernel
        )
        if reason is not None:
            raise PreludeRefused(reason)
        if (
            not self._benchmark_prelude.steps
            and self.settings.autotune_prelude_regime == "cycle"
        ):
            # The cycle timer captures the prelude's work, which here is no
            # call: an empty graph, and a reading of back-to-back calls that
            # is no flushed one.
            raise PreludeRefused(
                "a benchmark prelude without a step (the only kernel of a "
                "sequence that runs from a CUDA graph) is not timed in the "
                "cycle regime (autotune_prelude_regime)"
            )

    def setup(self) -> None:
        """Prepare precompile tmpdir and args for spawn mode."""
        tmpdir = self._precompile_dir()
        if (
            self.settings.autotune_precompile == "spawn"
            or self._subprocess_benchmark_enabled()
        ):
            args_path = os.path.join(tmpdir, "args.pt")
            error = self._save_kernel_args(self.args, args_path)
            if error is None:
                self._precompile_args_path = args_path
            else:
                # Spawn-mode precompile keeps its hard error since it cannot
                # run at all without the args file.
                if self.settings.autotune_precompile == "spawn":
                    raise error
                self._benchmark_in_process(error)
        if self._subprocess_accuracy_check_enabled():
            baseline_path = os.path.join(tmpdir, "baseline.pt")
            save_tensor_tree(self._baseline_output, baseline_path)
            self._precompile_baseline_path = baseline_path
            if len(self.mutated_arg_indices) > 0:
                # The worker compares a candidate's post-call mutated
                # arguments against the baseline's, as the in-process path
                # does with ``self._baseline_post_args``.  They are the
                # whole argument tree with the mutated tensors cloned, so a
                # callable argument is in them too and takes the same
                # serialization (and the same fallback) as the arguments.
                post_args_path = os.path.join(tmpdir, "baseline_post_args.pt")
                assert self._baseline_post_args is not None
                error = self._save_kernel_args(self._baseline_post_args, post_args_path)
                if error is None:
                    self._precompile_baseline_post_args_path = post_args_path
                    # For kernel(x, y, out) -> None the snapshot holds all
                    # three tensors, including the inputs (a wrong write
                    # to one must fail the check). The worker reads its
                    # own copy from the file. Return this one's storage
                    # to the device before the worker loads the arguments.
                    # Shape-matched baselines share this tree. Keep custom
                    # objects too: a local check may need their originals.
                    if (
                        self.kernel.env.device.type == "cuda"
                        and not self._output_shape_block_indices
                        and not self._baseline_args_may_cycle
                    ):
                        self._baseline_post_args = None
                        torch.cuda.empty_cache()
                else:
                    self._benchmark_in_process(error)
        if self._benchmark_prelude is not None:
            # (the checks above left the worker on: its arguments crossed)
            prelude_path = os.path.join(tmpdir, "prelude.pt")
            try:
                self._benchmark_prelude.save(prelude_path)
            except PreludeUnsupported as error:
                raise PreludeRefused(str(error)) from error
            self._prelude_path = prelude_path
            self.log(
                f"Timing every candidate behind a prelude of "
                f"{len(self._benchmark_prelude.steps)} earlier kernel call(s), "
                + (
                    "in back-to-back cycles of the prelude's work and the "
                    "candidate over rotating argument copies"
                    if self.settings.autotune_prelude_regime == "cycle"
                    else "run between the L2 flush and each timed call"
                )
            )

    def _benchmark_in_process(self, error: Exception) -> None:
        """Keep the benchmark and accuracy check in this process (the
        arguments cannot cross the spawn boundary) instead of failing the
        whole autotune."""
        if self._input_bank_count > 1:
            raise InputBankError(
                "rotating input banks require arguments that can cross the "
                f"benchmark subprocess boundary: {error}"
            ) from error
        if self._benchmark_prelude is not None:
            raise PreludeRefused(
                "a benchmark prelude requires arguments that can cross the "
                f"benchmark subprocess boundary: {error}"
            ) from error
        self._args_unpicklable = True
        self.log.warning(
            f"Autotune args cannot cross the benchmark subprocess boundary ({error}); "
            "benchmarking in-process instead of in a killable subprocess."
        )

    def _save_kernel_args(self, args: Sequence[object], path: str) -> Exception | None:
        """Write subprocess arguments; return an expected transport error.

        Callbacks are serialized by code before ordinary pickling, including
        module-level functions: pickling those by name would discard the
        parent's defaults and captures in favor of the worker module's state.
        The worker restores their registered globals namespace and public
        module metadata separately. Arguments without callbacks keep the
        ordinary tensor-tree save path.

        Only unsupported callback graphs or other unpicklable arguments use
        the caller's in-process fallback. Keeping supported callbacks in the
        worker avoids the persistent CUDA-graph slowdown caused by in-process
        graph benchmarking (measured on B200).
        """
        try:
            portable = _make_portable_args(args)
        except _NotPortable as error:
            return error
        try:
            save_tensor_tree(args if portable is None else portable, path)
        except (pickle.PicklingError, AttributeError, TypeError) as error:
            return error
        if portable is not None:
            self.log.debug(
                "Serialized autotune callbacks by code for the benchmark subprocess."
            )
        return None

    def _next_precompile_result_path(self) -> str:
        """Return a fresh path for a precompile result file."""
        return os.path.join(
            self._precompile_dir(),
            f"result_{next(self._precompile_result_counter)}.pkl",
        )

    def cleanup(self) -> None:
        """Undo what the candidates wrote to the caller's tensors
        (``_caller_snapshot``), and release what the search holds. If a tensor cannot
        be restored, this raises, also after a search that failed: its caller may go on
        after a ``NoConfigFound``. (Last, since the caller of a search keeps the config
        after the error of a worker that cannot be stopped.)"""
        snapshot, self._caller_snapshot = self._caller_snapshot, None
        try:
            self._release()
        finally:
            if snapshot is not None:
                try:
                    snapshot.restore()
                except Exception as error:
                    raise _NotRestored(
                        "The search wrote arguments of the call that autotune_baseline_fn "
                        f"leaves alone, and cannot restore them: {error}"
                    ) from error

    def _release(self) -> None:
        """Release precompile tmpdir, baseline tensors, and the budget hook.

        The budget hook installed by ``BaseSearch._prepare`` is a bound
        method that holds a reference to the search; without resetting it
        the search ``->`` provider ``->`` bound-method ``->`` search
        reference cycle keeps both alive until the next cyclic GC pass.
        Dropping the baseline tensors here lets refcount reclaim the
        cloned-arg GPU memory deterministically as soon as the provider
        loses its last external reference.
        """
        if self._benchmark_worker is not None:
            self._benchmark_worker.shutdown()
            self._benchmark_worker = None
        if self._precompile_tmpdir is not None:
            self._precompile_tmpdir.cleanup()
            self._precompile_tmpdir = None
        self._precompile_args_path = None
        self._baseline_precompile_args = None
        self._precompile_baseline_path = None
        self._precompile_baseline_post_args_path = None
        self._last_baseline_config = None
        self._primary_baseline_shape_key = None
        self._shape_matched_baselines.clear()
        self._shape_matched_baseline_paths.clear()
        self._shape_matched_baseline_failures.clear()
        self._shape_matched_baseline_oom_retries.clear()
        self._precompile_result_counter = count()
        self._cuda_facts = None
        self._effective_source_hashes.clear()
        self._effective_source_results.clear()
        self._invalid_effective_source_hashes.clear()
        self._pending_effective_source_failures.clear()
        self._effective_source_repairs.clear()
        self._compiler_seed_source_hashes.clear()
        self._compiler_seed_timeout_retry_claims.clear()
        self._longest_render_seconds = 0.0
        # Drop the baseline tensors (GPU memory) so refcount frees them
        # the moment the provider loses its last external reference.
        self._baseline_output = None
        self._baseline_post_args = None
        # Restore the class-level no-op default so the provider no longer
        # holds a bound-method reference back to the search. Without this
        # the search-provider-budget-hook cycle (search -> provider ->
        # bound-method -> search) survives until cyclic GC runs.
        self.budget_exceeded_fn = _never_exceeded

    def _subprocess_benchmark_uses_wall_clock(self) -> bool:
        # Always False for the stock cute backend since it inherits the
        # default (event-timed) get_do_bench; this hook remains for a backend
        # that opts into wall-clock timing while still supporting the simple
        # subprocess benchmark job shape.
        backend = getattr(self.config_spec, "backend", None)
        if backend is None:
            return False
        custom_bench = backend.get_do_bench()
        return backend.prefers_wall_clock_bench() and custom_bench is do_bench_generic

    def _probe_long_kernel(self) -> bool:
        """Whether timing should stop its estimate after one long launch."""
        if self.config_spec.cute_flash_search_enabled:
            return True
        return self.config_spec.backend.probe_long_autotune_kernels(self.config_spec)

    def _effective_source_dedup_enabled(self) -> bool:
        """Whether to use source readings from across the search."""
        return not self._fresh_source_timings and self._can_share_source_timings()

    def _can_share_source_timings(self) -> bool:
        # Rank-specialized code can have different aliases on each rank.
        # All ranks must issue the same benchmark collectives.
        return (
            self.config_spec.backend.should_deduplicate_generated_sources(
                self.config_spec
            )
            and not dist.is_initialized()
        )

    def _subprocess_benchmark_enabled(self) -> bool:
        """Whether candidates are timed in the killable benchmark worker.

        Enabled by default (``autotune_benchmark_subprocess``); skipped for
        distributed kernels, where the worker's simple job shape doesn't fit,
        and when the arguments or the generated wrapper cannot cross the
        process boundary. A kernel that writes into its inputs runs there
        too: the job clones the mutated arguments per candidate, as the
        in-process path does (``BenchmarkJob.mutated_arg_indices``). In the
        worker a candidate's device-side fault (an illegal instruction, an
        illegal address) kills only the worker; in-process it poisons the
        autotuning process's CUDA context and ends the whole search.
        """
        if not self.settings.autotune_benchmark_subprocess:
            return False
        if self._args_unpicklable:
            return False
        if self._subprocess_wrapper_unloadable:
            return False
        if dist.is_initialized():
            return False
        if getattr(getattr(self.kernel.env, "device", None), "type", None) == "mtia":
            # The MTIA runtime reserves the whole device for its first client,
            # so a spawned worker cannot open it while this process holds it.
            return False
        if not self.kernel.supports_subprocess_benchmark():
            return False
        backend = getattr(self.config_spec, "backend", None)
        if backend is None or backend.get_do_bench() is None:
            return True
        return self._subprocess_benchmark_uses_wall_clock()

    def _in_process_benchmark_reason(self) -> str:
        """Why candidates run in this process instead of the killable
        benchmark worker (for the message of a fatal device-side fault)."""
        if not self.settings.autotune_benchmark_subprocess:
            return "autotune_benchmark_subprocess is off (HELION_AUTOTUNE_BENCHMARK_SUBPROCESS=0)"
        if self._args_unpicklable:
            return "the kernel arguments are not picklable"
        if self._subprocess_wrapper_unloadable:
            return "the generated wrapper could not be loaded in the worker"
        if dist.is_initialized():
            return "distributed kernels run in-process"
        if getattr(getattr(self.kernel.env, "device", None), "type", None) == "mtia":
            return "the MTIA runtime admits one process per device"
        if not self.kernel.supports_subprocess_benchmark():
            return "this kernel does not support the benchmark worker"
        if not self._subprocess_benchmark_enabled():
            return "the backend's timing function runs in-process"
        if self.settings.autotune_baseline_accuracy_check_fn is not None:
            return "a custom autotune_baseline_accuracy_check_fn validates in-process"
        return "the candidate's benchmark job could not be sent to the worker"

    def _subprocess_accuracy_check_enabled(self) -> bool:
        """Default accuracy checks can run in the same killable worker.

        Custom accuracy callbacks can close over arbitrary process-local
        state, so those remain on the in-process path. A kernel's mutated
        arguments are checked in the worker against the baseline run's
        (``AccuracyCheckJob.baseline_post_args_path``).
        """
        return (
            self.settings.autotune_accuracy_check
            and self.settings.autotune_baseline_accuracy_check_fn is None
            and self._subprocess_benchmark_enabled()
        )

    def _compute_output_shape_block_indices(self) -> tuple[int, ...]:
        """Indices into ``config.block_sizes`` whose tuned block size
        determines a returned tensor's shape (e.g. a per-tile partial reduction
        output ``torch.empty([m, helion.cdiv(n, block_n)])`` backed by
        ``hl.register_block_size``).

        Combines exact ``BlockSizeOrigin`` / ``env.block_sizes`` symbol
        provenance with host-level variable taint propagation across statements
        such as ``n_tiles = helion.cdiv(n, block_n)`` (whose traced result is a
        fresh unbacked ``SymInt``) while verifying that the returned tensor
        actually carries a non-input symbolic shape dimension, so unrelated
        unbacked host symbols such as ``Tensor.item()`` and fixed-shape tensors
        whose *values* depend on a block size are never matched."""
        from .._compiler.ast_extension import ExtendedAST
        from .._compiler.variable_origin import BlockSizeOrigin
        from ..runtime.kernel import BoundKernel

        kernel = self.kernel
        if not isinstance(kernel, BoundKernel):
            return ()
        hf = kernel.host_function
        if hf is None:
            return ()
        env = kernel.env
        block_id_to_spec_idx: dict[int, int] = {}
        sym_to_spec_idx: dict[sympy.Symbol, int] = {}
        for spec_idx, bs_spec in enumerate(kernel.config_spec.block_sizes):
            if bs_spec.block_id < 0 or bs_spec.block_id >= len(env.block_sizes):
                continue
            block_id_to_spec_idx[bs_spec.block_id] = spec_idx
            info = env.block_sizes[bs_spec.block_id]
            if isinstance(info.var, torch.SymInt):
                for sym in info.var.node.expr.free_symbols:
                    if isinstance(sym, sympy.Symbol):
                        sym_to_spec_idx[sym] = spec_idx
        if not block_id_to_spec_idx:
            return ()

        input_syms: set[object] = set()
        for arg in tree_flatten(hf.params.arguments)[0]:
            if isinstance(arg, torch.Tensor):
                for sz in arg.shape:
                    if isinstance(sz, torch.SymInt):
                        input_syms.update(sz.node.expr.free_symbols)
            elif isinstance(arg, torch.SymInt):
                input_syms.update(arg.node.expr.free_symbols)

        tainted: dict[str, set[int]] = {}

        def _expr_block_indices(expr: ast.AST | None) -> set[int]:
            if expr is None:
                return set()
            found: set[int] = set()
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name) and sub.id in tainted:
                    found.update(tainted[sub.id])
                if isinstance(sub, ExtendedAST) and sub._type_info is not None:
                    origin = sub._type_info.origin
                    if isinstance(origin, BlockSizeOrigin):
                        idx = block_id_to_spec_idx.get(origin.block_id)
                        if idx is not None:
                            found.add(idx)
                    try:
                        proxy = sub._type_info.proxy()
                    except NotImplementedError:
                        proxy = None
                    if isinstance(proxy, torch.SymInt):
                        for sym in proxy.node.expr.free_symbols:
                            if isinstance(sym, sympy.Symbol):
                                idx = sym_to_spec_idx.get(sym)
                                if idx is not None:
                                    found.add(idx)
            return found

        def _has_non_input_symbolic_shape(expr: ast.AST | None) -> bool:
            if not isinstance(expr, ExtendedAST) or expr._type_info is None:
                return False
            try:
                proxy = expr._type_info.proxy()
            except NotImplementedError:
                return False
            for leaf in tree_flatten(proxy)[0]:
                if isinstance(leaf, torch.Tensor):
                    for sz in leaf.shape:
                        if isinstance(sz, torch.SymInt) and any(
                            sym not in input_syms for sym in sz.node.expr.free_symbols
                        ):
                            return True
            return False

        matched: set[int] = set()

        def _taint_target(
            tgt: ast.AST, rhs_ids: set[int], *, additive: bool = False
        ) -> None:
            if isinstance(tgt, ast.Name):
                if additive:
                    if rhs_ids:
                        tainted.setdefault(tgt.id, set()).update(rhs_ids)
                elif rhs_ids:
                    tainted[tgt.id] = set(rhs_ids)
                else:
                    tainted.pop(tgt.id, None)
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                for elt in tgt.elts:
                    _taint_target(elt, rhs_ids, additive=additive)

        def _visit_stmts(stmts: Sequence[ast.stmt]) -> None:
            nonlocal tainted
            for stmt in stmts:
                if isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For)
                ):
                    continue
                if isinstance(stmt, ast.Assign):
                    if isinstance(stmt.value, (ast.Tuple, ast.List)):
                        for tgt in stmt.targets:
                            if isinstance(tgt, (ast.Tuple, ast.List)) and len(
                                tgt.elts
                            ) == len(stmt.value.elts):
                                for t_elt, v_elt in zip(
                                    tgt.elts, stmt.value.elts, strict=True
                                ):
                                    _taint_target(t_elt, _expr_block_indices(v_elt))
                            else:
                                _taint_target(tgt, _expr_block_indices(stmt.value))
                    else:
                        rhs_ids = _expr_block_indices(stmt.value)
                        for tgt in stmt.targets:
                            _taint_target(tgt, rhs_ids)
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    _taint_target(stmt.target, _expr_block_indices(stmt.value))
                elif isinstance(stmt, ast.AugAssign):
                    _taint_target(
                        stmt.target, _expr_block_indices(stmt.value), additive=True
                    )
                elif isinstance(stmt, ast.Return) and stmt.value is not None:
                    ret_elts = (
                        list(stmt.value.elts)
                        if isinstance(stmt.value, (ast.Tuple, ast.List))
                        else [stmt.value]
                    )
                    for elt in ret_elts:
                        if _has_non_input_symbolic_shape(elt):
                            matched.update(_expr_block_indices(elt))
                elif isinstance(stmt, ast.If):
                    before = {k: set(v) for k, v in tainted.items()}
                    _visit_stmts(stmt.body)
                    after_body = tainted
                    tainted = before
                    _visit_stmts(stmt.orelse)
                    merged: dict[str, set[int]] = {}
                    for name in set(after_body) | set(tainted):
                        ids = after_body.get(name, set()) | tainted.get(name, set())
                        if ids:
                            merged[name] = ids
                    tainted = merged
                elif isinstance(stmt, ast.With):
                    _visit_stmts(stmt.body)

        _visit_stmts(hf.body)
        return tuple(sorted(matched))

    def _output_shape_config(
        self, config: Config
    ) -> tuple[Config, tuple[int, ...], dict[str, object]] | None:
        """The normalized config, physical widths that size its outputs and
        the settings projecting search blocks onto those widths."""
        try:
            norm = self.config_spec.normalized_config(config)
        except Exception:
            norm = config
        indices = self._output_shape_block_indices
        bs = norm.block_sizes
        for i in indices:
            if i >= len(bs) or not isinstance(bs[i], int) or isinstance(bs[i], bool):
                return None
        try:
            physical, settings = self.config_spec.backend.output_block_sizes(
                self.config_spec, norm, indices
            )
        except exc.InvalidConfig:
            return None
        return norm, tuple(physical[i] for i in indices), settings

    def _output_shape_key(self, config: Config) -> tuple[int, ...] | None:
        """Physical widths sizing returned tensors, or None for unresolved blocks."""
        shape = self._output_shape_config(config)
        return shape[1] if shape is not None else None

    def _config_with_output_block_sizes(
        self, base: Config, target: Config
    ) -> Config | None:
        """Clone ``base`` with ``target``'s output-shape-determining block sizes
        substituted and normalized, returning ``None`` if normalization cannot
        preserve those block sizes."""
        target_shape = self._output_shape_config(target)
        base_shape = self._output_shape_config(base)
        if target_shape is None or base_shape is None:
            return None
        target_norm, target_key, settings = target_shape
        base_norm, _, old_settings = base_shape
        cfg_dict: dict[str, Any] = {
            k: _copy_config_structure(v)
            for k, v in base_norm.config.items()
            if k not in old_settings
        }
        # Normalization takes search blocks, not the projected widths in
        # target_key. Substitute both the carriers and their projection.
        cfg_dict.update(settings)
        bs = list(base_norm.block_sizes)
        for i in self._output_shape_block_indices:
            bs[i] = target_norm.block_sizes[i]
        cfg_dict["block_sizes"] = bs
        try:
            self.config_spec.normalize(cfg_dict, _fix_invalid=True)
        except exc.InvalidConfig:
            return None
        candidate = Config.from_dict(cfg_dict)
        if self._output_shape_key(candidate) != target_key:
            return None
        return candidate

    def _shape_matched_baseline_templates(self, config: Config) -> list[Config]:
        """Deduplicated, normalized baseline templates for ``config``'s output
        shape, preferring the primary baseline's template (preserving promoted
        execution-default arithmetic) over ``autotune_reference_config()``.
        If neither can take the requested widths, let the backend release
        the reference's tile constraints before retrying it."""
        raw_templates: list[Config] = []
        if self._last_baseline_config is not None:
            raw_templates.append(self._last_baseline_config)
        reference = self.config_spec.autotune_reference_config()
        raw_templates.append(reference)

        def resized(templates: Sequence[Config]) -> list[Config]:
            found: dict[object, Config] = {}
            for template in templates:
                ref_cfg = self._config_with_output_block_sizes(template, config)
                if ref_cfg is not None:
                    found.setdefault(self._baseline_config_key(ref_cfg), ref_cfg)
            return list(found.values())

        return resized(raw_templates) or resized(
            self.config_spec.backend.unpin_reference_tiles(self.config_spec, reference)
        )

    def _record_shape_matched_baseline_failure(
        self, key: tuple[int, ...], *, saw_oom: bool
    ) -> None:
        if saw_oom:
            retries = self._shape_matched_baseline_oom_retries.get(key, 0) + 1
            self._shape_matched_baseline_oom_retries[key] = retries
            if retries <= _MAX_SHAPE_MATCHED_OOM_RETRIES:
                return
        self._shape_matched_baseline_failures.add(key)

    def _raise_unrecoverable_shape_matched_baseline(
        self, ref_cfg: Config, error: BaseException
    ) -> NoReturn:
        cause = error.__cause__ if isinstance(error.__cause__, BaseException) else error
        message = runtime_error_message(cause)
        self.kernel.maybe_log_repro(self.log.error, self.args, ref_cfg)
        raise exc.TritonUnrecoverableRuntimeError(
            reason=message,
            decorator=self.kernel.format_kernel_decorator(ref_cfg, self.settings),
            error=f"{type(cause).__qualname__}: {message}",
            isolation="a shape-matched accuracy baseline ran in the parent process",
        ) from error

    def _compute_shape_matched_baseline(
        self, config: Config, key: tuple[int, ...]
    ) -> tuple[bool, object]:
        """Compute one shape-matched baseline output in-process for ``key``.

        Prefers the primary baseline's config template (preserving promoted
        execution-default arithmetic) and falls back to the autotuning
        reference template if normalizing, running, or cross-checking the first
        template fails recoverably. Unrecoverable runtime errors raise
        ``exc.TritonUnrecoverableRuntimeError`` (skipping ``empty_cache()`` so
        a sticky CUDA error during cleanup cannot mask the fatal error). In a
        distributed search, every rank decides each template's outcome in one
        collective so ranks stay aligned on template attempts, retries, and
        failure state (including recoverable errors during cross-check).
        """
        candidates = self._shape_matched_baseline_templates(config)
        pg = self.kernel.env.process_group_name
        saw_oom = False
        unrecoverable = False
        saved_last = self._last_baseline_config
        try:
            for ref_cfg in candidates:
                merged_out: object | None = None
                rank_ok = False
                rank_oom = False
                out: object = None
                post_args: Sequence[object] = ()
                failed: Exception | None = None
                try:
                    out, post_args = self._run_baseline_config(
                        ref_cfg, f"Shape-matched accuracy baseline {key}", shrink=False
                    )
                    merged_out, disagreement = merge_shape_matched_baseline(
                        self._baseline_output,
                        out,
                        self._baseline_post_args,
                        post_args,
                        self.mutated_arg_indices,
                        BASELINE_CONSISTENCY_MAX_RELATIVE_L2,
                    )
                    out = None
                    post_args = ()
                    if disagreement is not None:
                        self.log.warning(
                            f"Rejected shape-matched accuracy baseline for block sizes "
                            f"{key} with {ref_cfg!r}: {disagreement}"
                        )
                        merged_out = None
                    else:
                        rank_ok = True
                except _PrecompileWorkerUnkillable:
                    # Keep the worker failure fatal even for a multi-shape
                    # search. It says nothing about this process's device.
                    unrecoverable = True
                    raise
                except Exception as e:
                    out = None
                    post_args = ()
                    merged_out = None
                    if _baseline_failure_is_unrecoverable(e):
                        unrecoverable = True
                        self._raise_unrecoverable_shape_matched_baseline(ref_cfg, e)
                    failed = e
                    rank_oom = _baseline_failure_is_oom(e)
                    self.log.warning(
                        f"Failed to compute shape-matched accuracy baseline for "
                        f"block sizes {key} with {ref_cfg!r}: {e}"
                    )

                if failed is not None:
                    _detach_error(failed, sys.exc_info()[1])
                if self._baseline_args_may_cycle:
                    gc.collect()
                outcomes = all_gather_object((rank_ok, rank_oom), process_group_name=pg)
                if all(ok for ok, _ in outcomes):
                    return True, merged_out
                if rank_ok:
                    self.log.warning(
                        f"Shape-matched accuracy baseline for block sizes {key} "
                        f"with {ref_cfg!r} failed on a peer rank"
                    )
                    merged_out = None
                    gc.collect()
                if any(oom for _, oom in outcomes):
                    saw_oom = True
        finally:
            self._last_baseline_config = saved_last
            self._drop_baseline_precompile_args()
            if not unrecoverable and torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._record_shape_matched_baseline_failure(key, saw_oom=saw_oom)
        return False, self._baseline_output

    def _compute_shape_matched_baseline_in_worker(
        self, config: Config, key: tuple[int, ...], baseline_path: str
    ) -> bool | None:
        """Compile and run shape-matched baseline templates inside the killable
        ``BenchmarkWorker`` (using ``compile_timeout`` for JIT+first call and
        ``autotune_benchmark_timeout`` for cross-check+save), writing a compact
        overlay file directly to ``baseline_path``.

        Returns ``True`` on success, ``False`` when every template failed, or
        ``None`` when the wrapper cannot be serialized/loaded in the worker and
        the caller should fall back to in-process execution.
        """
        if (
            self._precompile_args_path is None
            or self._precompile_baseline_path is None
            or not self._subprocess_benchmark_enabled()
        ):
            return None
        if (
            len(self.mutated_arg_indices) > 0
            and self._precompile_baseline_post_args_path is None
        ):
            return None

        candidates = self._shape_matched_baseline_templates(config)
        saw_oom = False
        try:
            for ref_cfg in candidates:
                compiled = self._compile_baseline_config(ref_cfg)
                if isinstance(compiled, Exception):
                    if _baseline_failure_is_unrecoverable(compiled):
                        self._raise_unrecoverable_shape_matched_baseline(
                            ref_cfg, compiled
                        )
                    if _baseline_failure_is_oom(compiled):
                        saw_oom = True
                    _detach_error(compiled, sys.exc_info()[1])
                    if self._baseline_args_may_cycle:
                        gc.collect()
                    self.log.warning(
                        f"Failed to compile shape-matched accuracy baseline for "
                        f"block sizes {key} with {ref_cfg!r}: {compiled}"
                    )
                    continue
                try:
                    fn_spec = _serialize_compiled_fn(compiled)
                except RuntimeError:
                    if self._input_bank_count > 1:
                        self.log.warning(
                            f"Could not serialize shape-matched accuracy baseline for "
                            f"block sizes {key} with {ref_cfg!r}"
                        )
                        continue
                    return None
                worker = self._get_benchmark_worker()
                job = ShapeMatchedBaselineJob(
                    fn_spec=fn_spec,
                    args_path=self._precompile_args_path,
                    primary_baseline_path=self._precompile_baseline_path,
                    out_path=baseline_path,
                    max_relative_l2=BASELINE_CONSISTENCY_MAX_RELATIVE_L2,
                    mutated_arg_indices=tuple(self.mutated_arg_indices),
                    primary_post_args_path=self._precompile_baseline_post_args_path,
                )
                try:
                    try:
                        res = cast(
                            "ShapeMatchedBaselineResult",
                            worker.run(
                                job,
                                timeout=float(self.settings.autotune_benchmark_timeout),
                                compile_timeout=self._worker_compile_timeout(),
                            ),
                        )
                    except BenchmarkCompileTimeout as error:
                        if (
                            error.cold_start_seconds is None
                            or self.budget_exceeded_fn()
                        ):
                            raise
                        self.log(
                            f"Retrying shape-matched baseline {key} once: it "
                            f"exceeded the benchmark worker's compile deadline "
                            f"({error}) as the first job of a fresh worker "
                            f"that took {error.cold_start_seconds:.1f}s to start"
                        )
                        res = cast(
                            "ShapeMatchedBaselineResult",
                            worker.run(
                                job,
                                timeout=float(self.settings.autotune_benchmark_timeout),
                                compile_timeout=self._worker_compile_timeout(),
                            ),
                        )
                except BenchmarkWorkerUnkillable:
                    raise
                except CompiledFunctionLoadError as error:
                    if (
                        self._input_bank_count > 1
                        or self._benchmark_prelude is not None
                    ):
                        self.log.warning(
                            f"Failed to load shape-matched accuracy baseline for "
                            f"block sizes {key} with {ref_cfg!r}: "
                            f"{runtime_error_message(error)}"
                        )
                        continue
                    self._disable_unloadable_benchmark_worker(error)
                    return None
                except (BenchmarkSubprocessError, Exception) as e:
                    if _baseline_failure_is_oom(e):
                        saw_oom = True
                    self.log.warning(
                        f"Shape-matched accuracy baseline subprocess failed for "
                        f"block sizes {key} with {ref_cfg!r}: "
                        f"{runtime_error_message(e)}"
                    )
                    continue
                if res.ok:
                    return True
                self.log.warning(
                    f"Rejected shape-matched accuracy baseline for block sizes "
                    f"{key} with {ref_cfg!r}: {res.message}"
                )
        finally:
            self._drop_baseline_precompile_args()

        self._record_shape_matched_baseline_failure(key, saw_oom=saw_oom)
        return False

    def _baseline_for_config(
        self, config: Config
    ) -> tuple[object, Sequence[object] | None]:
        """Return ``(baseline_output, baseline_post_args)`` matching
        ``config``'s output shape, computing and caching a shape-matched
        baseline on demand (with bounded LRU retention) when return tensor
        shapes depend on a tuned block size."""
        if (
            not self._output_shape_block_indices
            or self.settings.autotune_baseline_fn is not None
        ):
            return self._baseline_output, self._baseline_post_args
        key = self._output_shape_key(config)
        if key is None or key == self._primary_baseline_shape_key:
            return self._baseline_output, self._baseline_post_args
        cached = self._shape_matched_baselines.get(key)
        if cached is not None:
            self._shape_matched_baselines.move_to_end(key)
            return cached
        if key in self._shape_matched_baseline_failures:
            return self._baseline_output, self._baseline_post_args

        ok, merged_out = self._compute_shape_matched_baseline(config, key)
        if not ok:
            return self._baseline_output, self._baseline_post_args

        entry: tuple[object, Sequence[object] | None] = (
            merged_out,
            self._baseline_post_args,
        )
        self._shape_matched_baselines[key] = entry
        evicted = False
        while len(self._shape_matched_baselines) > _MAX_CACHED_SHAPE_MATCHED_BASELINES:
            evict_key = next(
                (
                    k
                    for k in self._shape_matched_baselines
                    if k != self._primary_baseline_shape_key
                ),
                None,
            )
            if evict_key is None:
                break
            del self._shape_matched_baselines[evict_key]
            evicted = True
        if evicted and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return entry

    def _subprocess_baseline_paths_for_config(
        self, config: Config
    ) -> tuple[str | None, str | None]:
        """Return ``(baseline_path, baseline_post_args_path)`` for subprocess
        accuracy checking.

        When the benchmark worker is active, computes and writes a compact
        overlay file inside the killable worker using the same phased deadlines
        as candidate runs (``_worker_compile_timeout()`` for JIT+first call and
        ``autotune_benchmark_timeout`` for cross-check+save; parent-side
        ``_compile_baseline_config`` still runs precompilation as for the
        primary baseline). Otherwise serializes an in-process baseline overlay
        to disk and drops its parent references before ``empty_cache()``.
        """
        primary_paths = (
            self._precompile_baseline_path,
            self._precompile_baseline_post_args_path,
        )
        if (
            not self._output_shape_block_indices
            or self.settings.autotune_baseline_fn is not None
        ):
            return primary_paths
        key = self._output_shape_key(config)
        if key is None or key == self._primary_baseline_shape_key:
            return primary_paths
        cached_paths = self._shape_matched_baseline_paths.get(key)
        if cached_paths is not None:
            return cached_paths
        if key in self._shape_matched_baseline_failures:
            return primary_paths

        tmpdir = self._precompile_dir()
        tag = "_".join(str(v) for v in key)
        baseline_path = os.path.join(tmpdir, f"baseline_shape_{tag}.pt")

        existing = self._shape_matched_baselines.pop(key, None)
        if existing is not None:
            out: object = existing[0]
            del existing
            overlay: object = None
            try:
                overlay = (
                    strip_primary_baseline_leaves(self._baseline_output, out)
                    if self._precompile_baseline_path is not None
                    else out
                )
                save_tensor_tree(overlay, baseline_path)
            finally:
                out = None
                overlay = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            worker_status = self._compute_shape_matched_baseline_in_worker(
                config, key, baseline_path
            )
            if worker_status is False:
                return primary_paths
            if worker_status is None:
                ok, out = self._compute_shape_matched_baseline(config, key)
                if not ok:
                    return primary_paths
                overlay = None
                try:
                    overlay = (
                        strip_primary_baseline_leaves(self._baseline_output, out)
                        if self._precompile_baseline_path is not None
                        else out
                    )
                    save_tensor_tree(overlay, baseline_path)
                finally:
                    out = None
                    overlay = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        paths = (baseline_path, self._precompile_baseline_post_args_path)
        self._shape_matched_baseline_paths[key] = paths
        return paths

    def _validate_against_baseline(
        self, config: Config, output: object, args: Sequence[object]
    ) -> bool:
        baseline = self._baseline_for_config(config)
        # ``autotune_baseline_accuracy_check_fn`` can compile kernels.
        with outside_of_searches():
            return self._agrees_with_baseline(config, output, args, *baseline)

    def _agrees_with_baseline(
        self,
        config: Config,
        output: object,
        args: Sequence[object],
        baseline_output: object,
        baseline_post_args: Sequence[object] | None,
    ) -> bool:
        try:
            custom_check = self.settings.autotune_baseline_accuracy_check_fn
            if custom_check is not None:
                with _outside_of_the_search():
                    custom_check(output, baseline_output)
                if self._compared_arg_indices:
                    if type(custom_check) is AccuracyCheck:
                        # (As below. Another function gets the numbers. The baseline's
                        # point to the pads of the copy that it ran on, and its tensors
                        # are copies in ordinary memory.)
                        places = self._signal_pad_places
                        args = without_signal_pads(args, places)
                        assert baseline_post_args is not None
                        baseline_post_args = without_signal_pads(
                            baseline_post_args, places
                        )
                    with _outside_of_the_search():
                        custom_check(args, baseline_post_args)
            else:
                _assert_close(
                    output,
                    baseline_output,
                    atol=self._effective_atol,
                    rtol=self._effective_rtol,
                    scale_atol_by_expected_rms=self._scale_atol,
                    roundoff=self._roundoff.outputs,
                    fp8_accuracy=self._fp8_accuracy,
                )
                if os.getenv("CHECK_INPUT_ACCURACY", "1") == "1":
                    if self._compared_arg_indices:
                        # For distributed kernel, group_name may also be a argument.
                        # torch.testing.assert_close does not handle str argument.
                        # Filter needed.
                        if baseline_post_args is None:
                            # A wrapper that cannot run in the worker falls
                            # back here. Restore once, owned by this provider:
                            # a process-wide cache outlives cleanup().
                            path = self._precompile_baseline_post_args_path
                            assert path is not None
                            baseline_post_args = cast(
                                "Sequence[object]", _load_uncached_baseline_output(path)
                            )
                            self._baseline_post_args = baseline_post_args
                        # (Each copy has signal pads of its own.)
                        places = self._signal_pad_places
                        _assert_close(
                            without_signal_pads(args, places),
                            without_signal_pads(baseline_post_args, places),
                            atol=self._effective_atol,
                            rtol=self._effective_rtol,
                            scale_atol_by_expected_rms=self._scale_atol,
                            roundoff=self._roundoff.args,
                            fp8_accuracy=self._fp8_accuracy,
                        )
        except AssertionError as e:
            if self._allow_ranges():
                return self._validate_against_baseline(config, output, args)
            if not self.settings.autotune_ignore_errors:
                self.log.warning(
                    f"Skipping config with accuracy mismatch: {config!r}\n{e!s}\nUse HELION_AUTOTUNE_ACCURACY_CHECK=0 to disable this check.\n"
                )
            return False
        return True

    def _create_precompile_future(
        self,
        config: Config,
        fn: CompiledConfig,
        *,
        baseline: bool = False,
        before_rendezvous: Callable[[], None] | None = None,
    ) -> PrecompileFuture:
        """Create a subprocess to precompile the kernel and detect hangs.

        With ``baseline``, an accuracy-baseline attempt's precompile
        (``_run_baseline_precompile``): one job, reporting no failure, and on
        the arguments as the attempt's run clones them.  A fork precompile
        runs the host code up to the launch it intercepts, and host code may
        write its arguments, so it gets a copy, freed before the attempt
        clones its own; a spawned one loads such a copy from its own file
        (``_baseline_precompile_args_path``), and is skipped when that file
        cannot be written (``setup`` raises the error, as it did before the
        baseline had a precompile)."""
        ctx = self._precompile_context(
            jobs=1 if baseline else None, report_failures=not baseline
        )
        if not self.settings.autotune_precompile:
            return PrecompileFuture.skip(ctx, config, True)
        mode = self.settings.autotune_precompile
        if mode not in {"fork", "spawn"}:
            raise exc.InvalidAPIUsage("autotune_precompile must be 'fork' or 'spawn'")
        process_group_name = self.kernel.env.process_group_name
        args_path = self._precompile_args_path
        if baseline and mode == "spawn":
            args = self.args
            args_path = self._baseline_precompile_args_path(
                before_rendezvous=before_rendezvous
            )
            if args_path is None:
                return PrecompileFuture.skip(ctx, config, True)
        elif baseline:
            args = _clone_args(
                self.args, process_group_name, before_rendezvous=before_rendezvous
            )
        elif len(self.mutated_arg_indices) > 0:
            args = _clone_args(
                self.args,
                process_group_name,
                before_rendezvous=before_rendezvous,
                idx_to_clone=self.mutated_arg_indices,
            )
        else:
            args = self.args
        return PrecompileFuture.create(
            ctx=ctx,
            config=config,
            fn=fn,
            args=args,
            result_path=self._next_precompile_result_path(),
            args_path=args_path,
        )

    def _precompile_candidates(
        self,
        configs: Sequence[Config],
        fns: Sequence[CompiledConfig],
        desc: str | None,
    ) -> tuple[list[PrecompileFuture], list[bool]]:
        """Keep the ranks together if preparing or draining the queue raises.

        A config rejected by the queue has a False result and still goes
        through the timing loop's per-config agreement. An exception ends
        the batch before that loop on every rank.
        """
        group = self.kernel.env.process_group_name

        checking = False

        def check_peers(error: Exception | None = None) -> None:
            nonlocal checking
            if group is None:
                return
            checking = True
            if all_ranks_agree(error is None, group):
                checking = False
                return
            # Only a failed batch needs a second collective. An unaccounted
            # spawn takes precedence even on a rank with its own error.
            confirmed = not isinstance(error, _PrecompileWorkerUnkillable)
            if not all_ranks_agree(confirmed, group) and confirmed:
                raise _PrecompileWorkerUnkillable(
                    "A peer rank could not confirm its spawned precompile worker exited."
                ) from error
            if error is None:
                raise exc.AutotuneError("Precompilation failed on a peer rank.")

        # Agree after each local allocation and copy, immediately before
        # the collective. A rank that failed earlier joins this same
        # check from the exception path. A failed agreement already
        # includes all ranks and must not be repeated on unwinding.
        create = self._create_precompile_future
        if self._copies_symmetric_memory:
            create = functools.partial(create, before_rendezvous=check_peers)
        futures = []
        for config, fn in zip(configs, fns, strict=True):
            try:
                futures.append(create(config, fn))
            except Exception as error:
                # As for a baseline, host code in fork preparation can
                # poison this process's device. No collective is safe then.
                if not checking and not match_unrecoverable_runtime_error(error):
                    check_peers(error)
                raise
            if self._copies_symmetric_memory and len(futures) < len(configs):
                # The next copy of a symmetric-memory argument may itself
                # rendezvous. No rank may abandon it to report an error.
                check_peers(None)
        try:
            working = PrecompileFuture.wait_for_all(futures, desc=desc)
        except Exception as error:
            check_peers(error)
            raise
        check_peers(None)
        return futures, working

    def _budget_step_synced(
        self, *, protected: bool, compiled_last: bool | None = None
    ) -> tuple[bool, bool]:
        """Ask the budget hook before a compile or benchmark step.

        Returns ``(exceeded, stop)``. ``exceeded`` is whether any rank's hook
        reports the budget exhausted; ``stop`` is whether this step stops for
        it. A ``protected`` step runs past an exhausted budget: it is an attempt at
        one of ``last_attempts``, or one of
        the few attempts the batch still makes while the search has no
        successful measurement (see :meth:`benchmark`), so a budget that runs
        out inside the first batch still yields a measured config instead of
        ``NoConfigFound``. The compile and benchmark loops take part in
        distributed collectives, so the decision is agreed across the process
        group (one rank breaking early while its peers keep entering
        collectives would deadlock the group); a protected step still asks
        the hook (a hook that counts or logs sees every step) and still takes
        part in the collective so every rank runs the same number of them.
        ``protected`` is this rank's reading, of its own measurements, which
        a failure on one rank only makes differ: the step is protected on
        every rank when it is on one. ``compiled_last``, for a compile with
        a pool, is whether this rank compiled the config the batch attempted
        before this one: that compile is protected only while no config of
        the batch has compiled on every rank, which is what the batch goes
        on to time (``compile_unit``).
        Single-process autotune skips the all-gather because
        ``all_gather_object`` returns ``[obj]`` when distributed is not
        initialized.
        """
        steps = all_gather_object(
            (self.budget_exceeded_fn(), protected, compiled_last),
            process_group_name=self.kernel.env.process_group_name,
        )
        exceeded = any(step[0] for step in steps)
        protected = any(step[1] for step in steps)
        if compiled_last is not None:
            if all(step[2] for step in steps):
                self._batch_compiled_on_every_rank = True
            protected = protected and not self._batch_compiled_on_every_rank
        return exceeded, exceeded and not protected

    def _precompile_pool_enabled(self) -> bool:
        """Whether batches precompile in a Triton-style subprocess pool."""
        return bool(
            self.settings.autotune_precompile
            and self.config_spec.backend.supports_precompile()
        )

    @property
    def compiles_ahead(self) -> bool:
        """Whether a batch is compiled in full before any config is timed.

        True with a precompile pool; the streaming path (no pool, with or
        without render workers) compiles and times one config at a time.
        """
        return self._precompile_pool_enabled()

    def _render_pool_enabled(self) -> bool:
        """Whether candidates render in forked workers (``render_pool``).

        Fork mode on a backend whose code generation is fork-safe
        (``supports_parallel_render``), with or without a precompile pool,
        for a real bound kernel on an NVIDIA GPU (the device a forked child
        can answer for), until a fork fails.
        """
        if self.settings.autotune_precompile != "fork" or self._render_pool_unavailable:
            return False
        from ..runtime.kernel import BoundKernel

        return (
            isinstance(self.kernel, BoundKernel)
            and self.config_spec.backend.supports_parallel_render()
            # A forked child can only answer for ``CudaDeviceFacts``. ROCm
            # also reports "cuda" and was not measured.
            and self.kernel.env.device.type == "cuda"
            and not is_hip()
        )

    def _render_jobs(self) -> int:
        """Render workers alive at once (but for workers given up after
        their kill: ``RenderFuture._warn_of``).

        The precompile job setting when given; otherwise the CPUs this
        process may run on, shared between the autotuning processes of the
        host when there is a process group, capped at
        ``render_pool.DEFAULT_MAX_JOBS``.
        """
        jobs = self.settings.autotune_precompile_jobs
        if jobs:
            return max(1, jobs)
        jobs = _available_cpus() // _local_rank_count()
        return max(1, min(jobs, _RENDER_POOL_DEFAULT_MAX_JOBS))

    @staticmethod
    def _needs_render_worker(kernel: BoundKernel[Any], config: Config) -> bool:
        """Whether ``config`` gets a render worker.

        Asked for the whole batch before its first compile. The worker is
        handed the config as the batch has it, and its source is cached
        under that config: the worker, the cache and the parent's compile
        then each normalize it once, from the same config, and reach one
        key. (A normalized config is not handed on: normalizing it again
        need not give it back.)

        No worker for

        - a config that leaves out a user-defined tunable, on a backend
          whose pool takes only the source the parent would render (Triton;
          ``_render_ahead``): the parent's compile resolves the default,
          after the batch's budget check, as it does without workers, and
          renders the config: that pool's sources are the parent's renders
          in turn anyway. On a backend that renders the selected config
          again (CuTe) a render in the parent would move its state under
          the sources already timed, so there such a config gets a worker
          as above;
        - a config the kernel has compiled;
        - a config this cannot answer for, whatever the error (a rejected
          knob, a malformed value): a worker would fail on it in the same
          way. This runs for the whole batch before its first config is
          compiled, so the error is left to the parent's compile of that
          config, which reports it as that config's failure. (Where the
          failure handler itself cannot take the config, the batch still
          ends, as it did: a value JSON cannot encode on a backend that
          deduplicates sources, or a float that is not finite where the
          failure message is formatted with a CuTe structural policy.)
        """
        if _keeps_loaded_kernels(kernel.env.backend) and any(
            key not in config.config
            for key in kernel.env.config_spec.user_defined_tunables
        ):
            return False
        try:
            # The key ``compile_config`` looks up.
            return kernel._normalized_config_copy(config) not in kernel._compile_cache
        except Exception:
            return False

    def _render_ahead(self, configs: list[Config]) -> RenderAhead | None:
        """Start rendering ``configs`` in forked workers, or None for inline.

        Inline for a single config, unless the search asks for a worker
        (``renders_one_in_worker``). Inline for a single worker too, where
        the state check below is on: one worker renders nothing concurrently
        (the parent waits for each config in turn), and with the check its
        sources are those of the parent's renders in turn, so it would only
        add a fork and a result file per config. Without the check (CuTe) a
        single worker stays: its renders leave the parent's state alone,
        which a batch rendered in the parent would move, so the sources
        timed must not depend on the number of workers.
        """
        fewest = 1 if self.renders_one_in_worker else 2
        if len(configs) < fewest or not self._render_pool_enabled():
            return None
        # Where the kernel loaded from a worker's source is the one that
        # runs, only the source the parent would render now is taken. Where
        # the selected config is rendered again instead (CuTe), the check
        # stays off: the parent's render of every stale config would move
        # its state under the sources already timed (render_pool).
        keeps_loaded_kernels = _keeps_loaded_kernels(self.config_spec.backend)
        if keeps_loaded_kernels and self._render_jobs() < 2:
            return None
        from ..runtime.kernel import BoundKernel

        kernel = self.kernel
        assert isinstance(kernel, BoundKernel)
        if self._cuda_facts is None:
            self._cuda_facts = CudaDeviceFacts.capture(kernel.env.device)
        searched = _SEARCHED_CASES.get()
        return RenderAhead(
            kernel,
            configs,
            jobs=self._render_jobs(),
            timeout=self.settings.autotune_compile_timeout,
            facts=self._cuda_facts,
            result_path=self._next_precompile_result_path,
            log=self.log,
            needs_worker=[
                self._needs_render_worker(kernel, config) for config in configs
            ],
            shape_state=shape_env_state if keeps_loaded_kernels else None,
            longest_render=self._longest_render_seconds,
            launch_args=self.args,
            search_args=[
                args
                for bound, args in (
                    searched.cases
                    if searched is not None and not searched.stays
                    else ()
                )
                if bound is kernel
            ],
        )

    def comparison_render_jobs(self) -> int:
        """How many configs :meth:`render_for_comparison` renders at once:
        the render workers (``_render_jobs``) where candidates render in
        workers and a batch of the search started one, else 0 (also once the
        workers were given up). A search whose batches forked no render
        worker (each of one config, say) forks none to compare either."""
        if not (self._render_pool_enabled() and self._render_workers_started):
            return 0
        return self._render_jobs()

    @contextlib.contextmanager
    def render_for_comparison(self, configs: list[Config]) -> Iterator[RenderAhead]:
        """Render ``configs`` in forked workers, all at once (up to
        :meth:`comparison_render_jobs`), for a caller that compares their
        sources with a source it knows instead of loading them (the
        simplification of a selection,
        ``PopulationBasedSearch._simplified_selected_config``).

        Yields the pool with its workers started, so the caller can render
        another config itself meanwhile, then ``take`` each config in turn;
        closes it on exit. The workers wait as long as the batches' do
        (``RenderAhead``), and their renders count toward the longest one,
        as do the caller's renders meanwhile (:meth:`note_render`).
        A config the kernel has compiled gets no worker (``"cached"``), and
        a worker's source is handed out only where its render left the
        kernel's shape state as it was at the fork and the parent's state
        is still that one at the take (``shape_env_state``, which the
        caller compares with :meth:`render_state` again before it acts on
        the source later): the source this process would render then,
        whose render would leave nothing that later renders read.

        A worker that fails or runs past its deadline is logged at debug
        level: the caller renders that config itself where it needs the
        answer. After ``_RENDER_POOL_MAX_FAILED_COMPARISON_BATCHES`` batches
        in a row in which workers failed and none rendered, the workers are
        given up (:meth:`comparison_render_jobs` is 0 from then on).
        """
        from ..runtime.kernel import BoundKernel

        kernel = self.kernel
        assert isinstance(kernel, BoundKernel)
        if self._cuda_facts is None:
            self._cuda_facts = CudaDeviceFacts.capture(kernel.env.device)
        renders = RenderAhead(
            kernel,
            configs,
            jobs=self._render_jobs(),
            timeout=self.settings.autotune_compile_timeout,
            facts=self._cuda_facts,
            result_path=self._next_precompile_result_path,
            log=self.log,
            needs_worker=[
                self._needs_render_worker(kernel, config) for config in configs
            ],
            shape_state=shape_env_state,
            longest_render=self._longest_render_seconds,
        )
        try:
            self._comparison_renders = renders
            renders.start()
            yield renders
        finally:
            self._comparison_renders = None
            renders.close()
            if renders.unavailable:
                self._render_pool_unavailable = True
            self._longest_render_seconds = max(
                self._longest_render_seconds, renders.longest_render
            )
            self._note_comparison_renders(renders.futures)

    def note_render(self, seconds: float) -> None:
        """A render of the kernel in this process took ``seconds`` (one the
        caller of :meth:`render_for_comparison` made): the longest render
        sets the render workers' deadline, of the open comparison batch's
        workers too, as a batch's own renders do."""
        self._longest_render_seconds = max(self._longest_render_seconds, seconds)
        if self._comparison_renders is not None:
            self._comparison_renders.note_render(seconds)

    def _note_comparison_renders(self, futures: Sequence[RenderFuture]) -> None:
        """Log the workers of a :meth:`render_for_comparison` batch that
        failed or ran past their deadline, and give the workers up after
        ``_RENDER_POOL_MAX_FAILED_COMPARISON_BATCHES`` batches in a row in
        which workers failed and none rendered (a ``"stale"`` worker
        rendered, though its source is not taken)."""
        failures = [
            future for future in futures if future.status in ("error", "timeout")
        ]
        for future in failures:
            if future.status == "timeout":
                self.log.debug(
                    lambda future=future: (
                        f"Render worker exceeded {future.timeout:.0f}s for "
                        f"{future.config!r}; it is rendered in-process where "
                        "its comparison is needed."
                    )
                )
            else:
                self.log.debug(
                    lambda future=future: (
                        f"Render worker failed for {future.config!r}; it is "
                        "rendered in-process where its comparison is needed:\n"
                        f"{future.error}"
                    )
                )
        if any(future.status in ("ok", "stale") for future in futures):
            self._failed_comparison_batches = 0
            return
        if not failures:
            return
        self._failed_comparison_batches += 1
        if self._failed_comparison_batches < _RENDER_POOL_MAX_FAILED_COMPARISON_BATCHES:
            return
        self._render_pool_unavailable = True
        # Their errors are logged above, at debug level, and none here: such
        # an error can be the config's own, which its render in-process
        # raises again and logs by its classification, and not at all under
        # ``autotune_ignore_errors``.
        message = (
            f"Render workers rendered nothing in {self._failed_comparison_batches} "
            "batches in a row of configs to compare; rendering them in-process."
        )
        if self.settings.autotune_ignore_errors:
            self.log.debug(message)
        else:
            self.log.warning(message)

    def _units_as_workers_finish(
        self, renders: RenderAhead, last: Collection[int]
    ) -> Iterator[list[int]]:
        """The batch's configs, one at a time, as the workers of ``renders`` are done
        with them; those of ``last`` next once the budget is spent."""
        for index in renders.completion_order(lambda: self.budget_exceeded_fn(), last):
            yield [index]
            # What this process rendered meanwhile, the config or an accuracy
            # baseline, moves the workers' deadline before the next one is picked.
            renders.note_render(self._longest_render_seconds)

    def render_state(self) -> object:
        """The kernel's shape state now (``render_pool.shape_env_state``): a
        source :meth:`render_for_comparison` handed out is the one this
        process would render while this equals its future's
        ``forked_shape_state``."""
        return shape_env_state(cast("BoundKernel[Any]", self.kernel))

    def benchmark(
        self,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        """Compile, precompile, validate, and time a batch of configs.

        With a precompile pool (``autotune_precompile`` set on a backend that
        supports it) the whole batch is generated first, precompiled in
        parallel, then timed. Without one (CuTe, or precompile disabled)
        the configs are compiled and timed one at a time ("streaming"):
        results exist as soon as the first
        config finishes, and a budget that runs out mid-batch leaves at most
        one config untimed that this process has compiled or loaded. A backend whose code generation is
        fork-safe (``supports_parallel_render``: CuTe, Triton) renders the
        configs in forked workers ahead of their turn in fork mode (see
        :mod:`helion.autotuner.render_pool`); the parent then only loads the
        source (and, streaming, times it, in the order in which the workers
        finish outside a process group; a CuTe worker has also compiled it,
        and what it could not is compiled at the first call here). With a
        pool the batch's precompiles start once every source is loaded.
        Whatever a worker's outcome (source, error, timeout past its
        deadline, no worker at all) the parent compiles the config
        in-process, loading the worker's source when there is one and
        generating it otherwise,
        so a worker never fails a config and the per-config control flow,
        including the distributed collectives, is the same on every rank.
        Workers that keep failing where the parent renders fine are given
        up for the rest of the search. A worker's deadline is
        ``autotune_compile_timeout`` after its start, or twice the longest
        render of the kernel seen so far where that is later
        (``RenderAhead``).

        The budget hook (``budget_exceeded_fn``) is asked before each
        config's compile and, with a pool, before each config's timing; a
        streamed config is timed right after its compile without a second
        check. Once the hook says stop, no further config is compiled or
        timed, and the configs the batch never got to come back as
        ``perf=inf, status="skipped"`` in positional order, so the caller
        still receives one ``BenchmarkResult`` per input config. There are two
        exceptions. Each of ``last_attempts`` that still waits because others
        compiled sooner is attempted, whatever has been measured. And while the search has no successful measurement, the
        batch still attempts up to ``_BUDGET_EXEMPT_CANDIDATES`` more
        candidates (compiles; with a pool also that many timings of already
        compiled configs, and no further compile once something in the batch
        is compiled, on every rank of a process group) so a budget that runs
        out early returns a config when one of those works instead of
        ``NoConfigFound``; a runtime failure or a compile failure uses one of
        those attempts. The cutoff and the exemption are synchronized across
        the process group via ``_budget_step_synced``: a rank goes on while
        a peer has nothing measured.
        Without a pool a compiler seed's source is known only once the seed
        itself is compiled: a representative of that source timed earlier
        is not treated as a seed (no timeout retry), the seed is when its
        turn comes.

        The no-viable-config error (see :meth:`BenchmarkProvider.benchmark`)
        is raised, or kept, when the batch ends: a rank of a process group on
        which no config compiled first takes part in every collective of the
        batch, as its peers do. A peer drops the configs that failed on that
        rank (``peer_compilation_fail``), and the ranks share the error: a
        rank with no such error of its own raises, or keeps, an
        ``AutotuneError`` naming a peer's, so the ranks end the search
        together. (Not ``NoConfigFound``, after which some callers go on: a
        best-of-K trial, a stage of the LLM-seeded hybrid.)

        The precompile-phase wait (``PrecompileFuture.wait_for_all``)
        drains the queue even after the budget expires. Concurrent
        workers share the waits for compilation and timeout cleanup.
        A rank whose queue raises shares the failure before any rank
        enters the timing loop.

        ``compile_time`` is the precompile future's wall time with a pool;
        when streaming it is the in-process ``compile_config`` wall time
        (code generation and module load, not a later JIT at first call).

        A benchmark worker that survives its kill ends the batch with
        ``BenchmarkWorkerUnkillable``. The error names the position of the
        config that worker was timing (``fn_index``) and carries what the
        batch knows of each of its configs by then (``batch_results``): the
        reading or the failure of a config it has settled, the failure of a
        config whose precompile failed, and ``None`` for every other config.
        With a pool the batch compiles ahead, so a config after the one
        under test can be among those that failed.
        """
        self._no_viable_config_error = None
        self.batch_configs_started = 0
        self.batch_leading_configs_started = 0
        started: set[int] = set()
        self._batch_compiled_on_every_rank = False
        self.batch_first_compile_error = None
        declined: list[Config] = []
        self.batch_declined_configs = declined
        all_configs = configs
        compiled: dict[int, Callable[..., object]] = {}
        inline_compile_times: dict[int, float] = {}
        metrics = self._autotune_metrics
        # Candidates attempted past the budget hook's stop (see
        # ``_BUDGET_EXEMPT_CANDIDATES``) and the batch's first compile error,
        # updated from the nested loops below.
        exemptions = {"compile": 0, "timing": 0}
        first_error: dict[str, Exception | None] = {"value": None}

        # Initialize results before source deduplication so source aliases and
        # unhandled budget-tail entries can be filled positionally.
        results: list[BenchmarkResult] = [
            BenchmarkResult(
                config=c, fn=_unset_fn, perf=inf, status="error", compile_time=None
            )
            for c in all_configs
        ]

        # This batch belongs to a single shape. Two configurations can
        # produce identical code here and different code on the next shape.
        # Keep this cache separate from the search's readings and repairs.
        share_fresh = (
            self._fresh_source_timings
            and self._can_share_source_timings()
            and self.config_spec.backend.collapses_generated_source_aliases(
                self.config_spec
            )
        )
        fresh_readings: dict[str, BenchmarkResult] = {}
        deduplicate_sources = self._effective_source_dedup_enabled()
        backend = self.config_spec.backend if deduplicate_sources else None
        source_hashes: dict[int, str] = {}
        seen_sources = self._effective_source_hashes
        deduplicated_indices: set[int] = set()
        recorded_deduplicated_indices: set[int] = set()
        batch_repairs: MutableMapping[Config, BenchmarkResult] = ConfigCache()
        cached_source_results = self._effective_source_results
        invalid_sources = self._invalid_effective_source_hashes

        streaming = not self._precompile_pool_enabled()
        units: Iterable[list[int]] = (
            [[i] for i in range(len(all_configs))]
            if streaming
            else [list(range(len(all_configs)))]
        )
        # Forked workers render the configs ahead of their compile.
        renders = self._render_ahead(all_configs)
        # The ``last_attempts`` that have not started, by index, the first of each.
        last: set[int] = set()
        if streaming and renders is not None and not dist.is_initialized():
            # Each config is timed when its worker is done with it: a slow compile
            # does not hold up the ones behind it.  (The ranks of a process group
            # pair their collectives config by config, in one order.)
            waiting = ConfigSet(self.last_attempts)
            for i, config in enumerate(all_configs):
                if config in waiting:
                    waiting.discard(config)
                    last.add(i)
            units = self._units_as_workers_finish(renders, last)

        def record_final_result(
            index: int,
            config_id: str | None,
            compile_time: float | None,
        ) -> None:
            if config_id is None:
                return
            result = results[index]
            self.log.record_autotune_entry(
                AutotuneLogEntry(
                    generation=metrics.num_generations,
                    status=result.status,
                    perf_ms=result.perf if math.isfinite(result.perf) else None,
                    compile_time=(
                        None if result.status == "deduplicated" else compile_time
                    ),
                    config_id=config_id,
                    config=all_configs[index],
                    source_hash=source_hashes.get(index),
                    completed_at=result.completed_at,
                )
            )

        def record_started_result(
            index: int,
            config_id: str | None,
            compile_time: float | None,
        ) -> None:
            if config_id is None:
                return
            self.log.record_autotune_entry(
                AutotuneLogEntry(
                    generation=metrics.num_generations,
                    status="started",
                    perf_ms=None,
                    compile_time=compile_time,
                    config_id=config_id,
                    config=all_configs[index],
                    source_hash=source_hashes.get(index),
                )
            )

        def record_compile_failure_row(index: int) -> None:
            """Source ledger and trace rows for a config that never compiled."""
            config = all_configs[index]
            source_hash = None
            if deduplicate_sources:
                # No callable exists to carry generated-source identity, but
                # strict source ledgers still need an auditable terminal row.
                source_hash = _compile_config_failure_source_hash(config)
                if source_hash not in seen_sources:
                    seen_sources.add(source_hash)
                    metrics.num_unique_sources += 1
            config_id = (
                self.log.register_config(config)
                if deduplicate_sources or self.log.trace_enabled
                else None
            )
            if config_id is not None:
                self.log.record_autotune_entry(
                    AutotuneLogEntry(
                        generation=metrics.num_generations,
                        status="error",
                        perf_ms=None,
                        compile_time=None,
                        config_id=config_id,
                        config=config,
                        source_hash=source_hash,
                        completed_at=results[index].completed_at,
                    )
                )

        def note_parent_render(rendered: RenderFuture | None, seconds: float) -> None:
            """A compile that took ``seconds`` here rendered the config unless
            it loaded a worker's source (``"ok"``): the longest render sets
            the render workers' deadline. A config given no worker
            (``"cached"``) is rendered here where the kernel does not hold
            it (one that leaves out a user tunable, say); one the kernel
            holds takes milliseconds, which leaves the longest as it was.
            The pool learns of it at its next take, below."""
            if rendered is not None and rendered.status == "ok":
                return
            self._longest_render_seconds = max(self._longest_render_seconds, seconds)

        def compile_unit(unit: list[int]) -> None:
            """Compile (code generation, or the load of a worker's render) one
            unit's configs in this process, then drop the configs whose code
            generation failed on another rank (``peer_compilation_fail``), so
            every rank times the same configs and the timing loop's per-config
            collectives pair them."""
            attempted: list[int] = []

            def compile_one(i: int) -> bool:
                """Generate config ``i``'s code; False once the budget stops
                the batch."""
                # Past the budget, a few more candidates still compile while
                # the search has no successful measurement (streaming times
                # each at once; with a pool, only while nothing in the batch
                # has compiled on every rank yet, since compiled configs are
                # timed first). And so do ``last_attempts``, whatever was measured.
                protected = i in last or (
                    metrics.num_successful_candidate_measurements == 0
                    and exemptions["compile"] < _BUDGET_EXEMPT_CANDIDATES
                )
                exceeded, stop = self._budget_step_synced(
                    protected=protected,
                    compiled_last=None
                    if streaming
                    else bool(attempted) and attempted[-1] in compiled,
                )
                if stop:
                    return False
                if exceeded and i not in last:
                    exemptions["compile"] += 1
                last.discard(i)
                attempted.append(i)
                self.batch_configs_started += 1
                started.add(i)
                while self.batch_leading_configs_started in started:
                    self.batch_leading_configs_started += 1
                config = all_configs[i]
                # Whatever the worker's outcome, the config is compiled here
                # (its source loaded when the worker produced one, generated
                # otherwise), so the per-config control flow and the
                # collectives below never depend on worker outcomes.
                if renders is not None:
                    # Every render in this process so far, the batch's and
                    # an accuracy baseline's compiled while it streams,
                    # sets the deadline of the worker taken now.
                    renders.note_render(self._longest_render_seconds)
                rendered = renders.take(i) if renders is not None else None
                if (
                    rendered is not None
                    and rendered.status == "ok"
                    and not rendered.serves
                ):
                    # (A render here publishes the key that says so.)
                    rendered.status, rendered.code = "stale", None
                worker_failed = rendered is not None and rendered.status in (
                    "error",
                    "timeout",
                )
                if rendered is not None and rendered.status == "ok":
                    assert renders is not None and rendered.code is not None
                    renders.kernel.prime_rendered_code(
                        config, rendered.code, rendered.record
                    )
                    # The kernel has the source now; the batch's futures live
                    # until it is timed and need not hold every source too.
                    rendered.code = None
                    self._render_fork_only_failures = 0
                elif rendered is not None and rendered.status == "timeout":
                    # Rendering in-process now costs the same render again; a
                    # timeout alone never fails the config.
                    deadline = (
                        "autotune_compile_timeout"
                        if rendered.timeout <= self.settings.autotune_compile_timeout
                        else "twice the longest render so far"
                    )
                    self.log(
                        f"Render worker exceeded {rendered.timeout:.0f}s "
                        f"({deadline}) for {config!r}; rendering in-process.",
                        level=logging.WARNING
                        if not self._render_timeout_warned
                        else logging.DEBUG,
                    )
                    self._render_timeout_warned = True
                elif rendered is not None and rendered.status == "stale":
                    # The worker rendered; only its source is not the one
                    # this process would render now. Not a failure in a row.
                    self._render_fork_only_failures = 0
                    self.log.debug(
                        lambda config=config: (
                            f"Render worker's source for {config!r} is not "
                            "the one this process would render now, or does not "
                            "serve the arguments of the search; rendering in-process."
                        )
                    )
                elif rendered is not None and rendered.status == "error":
                    # The parent's render raises the real error, if any.
                    self.log.debug(
                        lambda config=config, rendered=rendered: (
                            f"Render worker failed for {config!r}; rendering "
                            f"in-process:\n{rendered.error}"
                        )
                    )
                # Defensive: if `capture_output().__enter__` itself raises, the
                # except handler below still needs `captured` bound.
                captured: list[str] = [""]
                compile_started = time.perf_counter()
                try:
                    with capture_output() as captured, _searching_candidates():
                        compiled[i] = self.kernel.compile_config(
                            config, allow_print=False
                        )
                    if rendered is not None and rendered.status == "ok":
                        assert rendered.elapsed is not None
                        inline_compile_times[i] = rendered.elapsed
                    else:
                        inline_compile_times[i] = time.perf_counter() - compile_started
                        note_parent_render(rendered, inline_compile_times[i])
                    if worker_failed and renders is not None:
                        # The worker failed where the parent did not: a
                        # fork-only failure (code generation reading tensor
                        # data, say). After a few in a row the workers only
                        # cost fork overhead; render in-process from here on.
                        assert rendered is not None
                        self._render_fork_only_failures += 1
                        if (
                            self._render_fork_only_failures
                            >= _RENDER_POOL_MAX_FORK_ONLY_FAILURES
                        ):
                            self._render_pool_unavailable = True
                            renders.close()
                            lines = (rendered.error or "").strip().splitlines()
                            reason = lines[-1] if lines else rendered.status
                            self.log.warning(
                                "Render workers fail for this kernel where the "
                                f"parent renders fine ({self._render_fork_only_failures}"
                                f" in a row, last: {reason}); rendering autotune "
                                "candidates in-process."
                            )
                except Exception as e:
                    note_parent_render(rendered, time.perf_counter() - compile_started)
                    if worker_failed or (
                        rendered is not None and rendered.status == "cached"
                    ):
                        # The parent fails too: a real failure of the config.
                        # So is that of a config that was given no worker:
                        # one the provider could not answer for, whose
                        # worker would have failed, or one that leaves out a
                        # user tunable on a backend that renders it in the
                        # parent (a compiled config does not fail here).
                        self._render_fork_only_failures = 0
                    results[i] = results[i]._replace(completed_at=time.perf_counter())
                    no_viable_config = (
                        not compiled
                        and self.batch_configs_started == len(all_configs)
                        and metrics.num_successful_candidate_measurements == 0
                    )
                    self._record_compile_failure(config, e)
                    record_compile_failure_row(i)
                    if (
                        isinstance(e, (exc.InvalidConfig, exc.BackendUnsupported))
                        and self.kernel.env.process_group_name is None
                    ):
                        declined.append(config)
                    maybe_dump_triton_failure(
                        self.kernel, config, e, captured_output=captured[0] or None
                    )
                    log_candidate_compile_failure(
                        self.log,
                        self.settings,
                        self.config_spec.backend,
                        e,
                        "Skipping config that failed to compile: "
                        f"{self.kernel.format_kernel_decorator(config, self.settings)}",
                    )
                    if first_error["value"] is None:
                        first_error["value"] = e
                    if no_viable_config:
                        # Kept, or raised at the end of the batch: a rank
                        # that raised here would leave its peers waiting in
                        # the collectives between here and there. (The end
                        # of the batch finds the error without this, but
                        # takes the batch's first one.)
                        self._no_viable_config_error = e
                else:
                    _require_arguments_stay(self.kernel)
                return True

            # With a pool the whole batch's code is generated here before the
            # first precompile starts, in render workers when the backend has
            # them and serially otherwise: a second or more per config for a
            # megakernel, so the batch gets a bar of its own. A streamed unit
            # is one config, which the per-unit bar already reports.
            with contextlib.closing(
                iter_with_progress(
                    unit,
                    total=len(unit),
                    description=f"{desc} generating code",
                    enabled=self.settings.autotune_progress_bar and not streaming,
                )
            ) as codegen_progress:
                for i in codegen_progress:
                    # A budget stop or an error closes the bar where it is.
                    if not compile_one(i):
                        break

            # Every rank attempted the same configs (the budget's stop is
            # agreed); code generation can still fail on one rank only (its
            # device's resources, say).
            failed = [i for i in attempted if i not in compiled]
            gathered = all_gather_object(
                failed, process_group_name=self.kernel.env.process_group_name
            )
            for i in sorted({i for peer in gathered for i in peer} - set(failed)):
                del compiled[i]
                compile_time = inline_compile_times.get(i)
                results[i] = results[i]._replace(
                    status="peer_compilation_fail",
                    compile_time=compile_time,
                    completed_at=time.perf_counter(),
                )
                record_final_result(
                    i, self.log.register_config(all_configs[i]), compile_time
                )

        def deduplicate_unit(unit: list[int]) -> dict[int, Callable[..., object]]:
            """Split one unit's compiled configs into unique sources and aliases."""
            unique_compiled: dict[int, Callable[..., object]] = {}
            for index in unit:
                fn = compiled.get(index)
                if fn is None:
                    continue
                source_hash = (
                    backend.generated_source_hash(fn)
                    if deduplicate_sources and backend is not None
                    else None
                )
                if source_hash is not None:
                    source_hashes[index] = source_hash
                    if self._is_compiler_seed_config(all_configs[index]):
                        self._compiler_seed_source_hashes.add(source_hash)
                    if source_hash not in seen_sources:
                        seen_sources.add(source_hash)
                        metrics.num_unique_sources += 1
                # A new config can compile to the very same callable,
                # including on backends without generated-source hashes.
                # Reject it before precompilation or any in-process fallback.
                if self._faulted is not None and self._faulted.matches(
                    all_configs[index], fn, self.config_spec.backend
                ):
                    compile_time = inline_compile_times.get(index)
                    results[index] = BenchmarkResult(
                        config=all_configs[index],
                        fn=fn,
                        perf=inf,
                        status="source_rejected",
                        compile_time=compile_time,
                        completed_at=time.perf_counter(),
                    )
                    metrics.num_source_deduplications += 1
                    record_final_result(
                        index,
                        self.log.register_config(all_configs[index]),
                        compile_time,
                    )
                    continue
                if source_hash is None:
                    unique_compiled[index] = fn
                    continue
                cached_result = cached_source_results.get(source_hash)
                if cached_result is not None:
                    results[index] = BenchmarkResult(
                        config=all_configs[index],
                        fn=cached_result.fn,
                        perf=cached_result.perf,
                        status="deduplicated",
                        compile_time=None,
                        completed_at=time.perf_counter(),
                    )
                    deduplicated_indices.add(index)
                    metrics.num_source_deduplications += 1
                    continue
                unique_compiled[index] = fn
            return unique_compiled

        def benchmark_unit(unique_compiled: dict[int, Callable[..., object]]) -> None:
            """Precompile (with a pool) and time one unit's unique configs."""
            fns = list(unique_compiled.values())
            valid_indices = list(unique_compiled.keys())
            unit_configs = [all_configs[i] for i in valid_indices]
            futures: list[PrecompileFuture] | None = None

            # Precompile phase
            if self._precompile_pool_enabled():
                precompile_desc = (
                    f"{desc} precompiling"
                    if self.settings.autotune_progress_bar
                    else None
                )
                futures, is_workings = self._precompile_candidates(
                    unit_configs, fns, precompile_desc
                )
                precompile_status: list[Literal["ok", "error", "timeout"]] = []
                for future, ok in zip(futures, is_workings, strict=True):
                    reason = future.failure_reason
                    if ok:
                        precompile_status.append("ok")
                    elif reason == "timeout":
                        precompile_status.append("timeout")
                    else:
                        precompile_status.append("error")
            else:
                is_workings = [True] * len(unit_configs)
                precompile_status = ["ok"] * len(unit_configs)

            def unit_compile_time(index: int) -> float | None:
                if futures is None:
                    return inline_compile_times.get(valid_indices[index])
                future = futures[index]
                # Only a future whose child ran has a compile time.
                return future.elapsed if future.ran_child else None

            def record_untimed_result(
                index: int, is_working: bool, reason: str
            ) -> None:
                """Settle unit config ``index`` without timing it: by its
                source when that is settled (an accuracy-rejected source, or one
                already measured), else as a compile that failed on this rank
                (``reason``, counted as a compile failure) or only on a peer
                (``is_working``: "peer_compilation_fail")."""
                config = unit_configs[index]
                result_index = valid_indices[index]
                compile_time = unit_compile_time(index)
                # config_id is None when no log sink is active; source aliases
                # that reuse a completed result get a standalone deduplicated
                # row.
                config_id = self.log.register_config(config)
                source_hash = source_hashes.get(result_index)
                source_result = (
                    cached_source_results.get(source_hash)
                    if source_hash is not None
                    else None
                )
                if source_hash is not None and source_hash in invalid_sources:
                    results[result_index] = BenchmarkResult(
                        config=config,
                        fn=fns[index],
                        perf=inf,
                        status="source_rejected",
                        compile_time=compile_time,
                        completed_at=time.perf_counter(),
                    )
                    metrics.num_source_deduplications += 1
                    record_final_result(result_index, config_id, compile_time)
                    return
                if source_result is not None:
                    results[result_index] = BenchmarkResult(
                        config=config,
                        fn=source_result.fn,
                        perf=source_result.perf,
                        status="deduplicated",
                        compile_time=None,
                        completed_at=time.perf_counter(),
                    )
                    deduplicated_indices.add(result_index)
                    metrics.num_source_deduplications += 1
                    self.log.debug(
                        lambda config=config, source_hash=source_hash: (
                            f"Reusing effective generated source {source_hash} "
                            f"for {config!r}"
                        )
                    )
                    record_final_result(result_index, config_id, compile_time)
                    recorded_deduplicated_indices.add(result_index)
                    return
                status: Literal["error", "timeout", "peer_compilation_fail"] = (
                    "timeout" if reason == "timeout" else "error"
                )
                if is_working:
                    status = "peer_compilation_fail"
                elif futures is not None:
                    # A config the precompile phase rejected is not compiled
                    # again here; count it as the benchmark path counts the
                    # configs it cannot compile or run, a compile past the
                    # deadline included (``_record_compile_timeout``).
                    self._record_compile_failure(config, futures[index].failure_error())
                results[result_index] = BenchmarkResult(
                    config=config,
                    fn=fns[index],
                    perf=inf,
                    status=status,
                    compile_time=compile_time,
                    completed_at=time.perf_counter(),
                )
                record_final_result(result_index, config_id, compile_time)
                if source_hash is not None:
                    self._remember_effective_source_failure(
                        source_hash, config, config_id, compile_time
                    )

            # Benchmark loop with progress reporting (per config with a pool;
            # the streaming path reports per unit instead).
            iterator = iter_with_progress(
                enumerate(zip(fns, is_workings, precompile_status, strict=True)),
                total=len(unit_configs),
                description=f"{desc} exploring neighbors",
                enabled=self.settings.autotune_progress_bar and not streaming,
            )
            for index, (fn, is_working, reason) in iterator:
                # A streamed config was compiled moments ago under this unit's
                # budget check; its timing is the cheap half of the unit, so
                # the budget is rechecked at the next unit instead. With a
                # pool, a few already compiled configs are still timed past
                # the budget while the search has no successful measurement.
                if not streaming:
                    protected = (
                        metrics.num_successful_candidate_measurements == 0
                        and exemptions["timing"] < _BUDGET_EXEMPT_CANDIDATES
                    )
                    exceeded, stop = self._budget_step_synced(protected=protected)
                    if stop:
                        break
                    if exceeded:
                        exemptions["timing"] += 1
                config = unit_configs[index]
                result_index = valid_indices[index]
                source_hash = source_hashes.get(result_index)
                # A config whose source is settled is not timed; nor is one that
                # failed to compile on some rank, which the ranks agree on (the
                # gather runs exactly where no rank settles the config by its
                # source).
                if (
                    source_hash is not None
                    and (
                        source_hash in invalid_sources
                        or source_hash in cached_source_results
                    )
                ) or not all(
                    all_gather_object(
                        is_working,
                        process_group_name=self.kernel.env.process_group_name,
                    )
                ):
                    record_untimed_result(index, is_working, reason)
                    continue
                compile_time = unit_compile_time(index)
                status: Literal["ok", "error", "timeout", "accuracy_error"]
                # config_id is None when no log sink is active. A started row
                # is emitted only for an actual benchmark attempt.
                config_id = self.log.register_config(config)
                fresh_key = (
                    self.config_spec.backend.generated_source_hash(fn)
                    if share_fresh
                    else None
                )
                if fresh_key is not None and fresh_key in fresh_readings:
                    results[result_index] = fresh_readings[fresh_key]._replace(
                        config=config,
                        status="deduplicated",
                        compile_time=None,
                        completed_at=time.perf_counter(),
                    )
                    metrics.num_source_deduplications += 1
                    record_final_result(result_index, config_id, None)
                    continue
                record_started_result(result_index, config_id, compile_time)
                self._last_benchmark_failure_status = None
                accuracy_failure_count = len(self._accuracy_failure_config_ids)
                compiler_seed_source = self._is_compiler_seed_config(config) or (
                    source_hash is not None
                    and source_hash in self._compiler_seed_source_hashes
                )
                try:
                    if compiler_seed_source and source_hash is not None:
                        perf = self._benchmark_function(
                            config,
                            fn,
                            effective_source_hash=source_hash,
                        )
                    else:
                        perf = self._benchmark_function(config, fn)
                except BenchmarkWorkerUnkillable as error:
                    # the worker that could not be reaped ran this config;
                    # the batch returns nothing, so what it knows goes
                    # along: every result it has settled, and the failed
                    # precompile of a config it has not reached (the loop
                    # times none of those). With a pool both can be of a
                    # config after this one.
                    error.fn_index = result_index
                    known = [
                        None
                        if result.completed_at is None
                        else _abandoned_batch_reading(result)
                        for result in results
                    ]
                    for later in range(index + 1, len(valid_indices)):
                        if not is_workings[later]:
                            known[valid_indices[later]] = IsolatedBenchmarkFailure(
                                "timeout"
                                if precompile_status[later] == "timeout"
                                else "error"
                            )
                    error.batch_results = tuple(known)
                    raise
                # Positive infinity already represents a failed measurement.
                if perf <= 0 or math.isnan(perf):
                    if not self._invalid_timing_warned:
                        self._invalid_timing_warned = True
                        self.log.warning(
                            f"Ignoring invalid benchmark time {perf!r} ms. "
                            "Expected a positive, finite time."
                        )
                    perf = inf
                current_accuracy_failure = (
                    deduplicate_sources
                    and len(self._accuracy_failure_config_ids) > accuracy_failure_count
                )
                status = (
                    "ok"
                    if math.isfinite(perf)
                    else (
                        "accuracy_error"
                        if current_accuracy_failure
                        else self._last_benchmark_failure_status or "error"
                    )
                )
                results[result_index] = BenchmarkResult(
                    config=config,
                    fn=fn,
                    perf=perf,
                    status=status,
                    compile_time=compile_time,
                    completed_at=time.perf_counter(),
                )
                # Keep the actual terminal outcome even when a later source
                # alias repairs this candidate. The repair is logged as a
                # separate deduplication event below.
                record_final_result(result_index, config_id, compile_time)
                result = results[result_index]
                if _benchmark_result_has_reading(result):
                    metrics.num_successful_candidate_measurements += 1
                    if fresh_key is not None:
                        fresh_readings[fresh_key] = result
                    if source_hash is not None:
                        cached_source_results[source_hash] = result
                        batch_repairs.update(
                            self._resolve_effective_source_failures(source_hash, result)
                        )
                if source_hash is not None and current_accuracy_failure:
                    invalid_sources.add(source_hash)
                    cached_source_results.pop(source_hash, None)
                    self._pending_effective_source_failures.pop(source_hash, None)
                elif source_hash is not None and result.status in ("error", "timeout"):
                    self._remember_effective_source_failure(
                        source_hash, config, config_id, compile_time
                    )
            # A budget cut leaves the loop early; end the bar here.
            iterator.close()
            if futures is None:
                return
            # Past a budget cut, a config whose precompile failed on some rank
            # is still settled as the loop settles one (a compile failure where
            # it failed, "peer_compilation_fail" elsewhere), not left as never
            # attempted ("skipped"), which a search would try again; the ranks
            # must agree, or their populations diverge.  Every rank stops at
            # the same step (the cut is ``_budget_step_synced``) of the same
            # configs (``compile_unit`` drops one whose code generation failed
            # on any rank), so one gather covers the rest of the unit.
            pending = {
                result_index: is_workings[index]
                for index, result_index in enumerate(valid_indices)
                if results[result_index].completed_at is None
            }
            gathered = all_gather_object(
                pending, process_group_name=self.kernel.env.process_group_name
            )
            for index, result_index in enumerate(valid_indices):
                if result_index in pending and not all(
                    peer[result_index] for peer in gathered
                ):
                    record_untimed_result(
                        index, is_workings[index], precompile_status[index]
                    )

        # Streaming reports progress per unit (the pool path per config inside
        # ``benchmark_unit``); the bar is closed below whichever way the loop
        # ends.
        unit_progress = iter_with_progress(
            units,
            total=len(all_configs) if streaming else 1,
            description=f"{desc} exploring neighbors",
            enabled=self.settings.autotune_progress_bar and streaming,
        )
        try:
            for unit in unit_progress:
                compile_unit(unit)
                if renders is not None and not streaming:
                    # Stop renders the batch no longer needs (a budget cut).
                    renders.close()
                benchmark_unit(deduplicate_unit(unit))
                if streaming and not any(results[i].completed_at is None for i in unit):
                    continue
                if last:
                    # The budget ended as this config was picked; those come next.
                    continue
                # The budget stopped this unit short (nothing is compiled
                # ahead when streaming, so the rest of the batch is skipped
                # too); with a pool there is only one unit.
                break
        finally:
            unit_progress.close()
            if renders is not None:
                # Renders still in flight are for configs this batch will not
                # compile (budget cut or an error); their workers go.
                renders.close()
                if renders.unavailable:
                    self._render_pool_unavailable = True
                if any(future.start_time is not None for future in renders.futures):
                    # (``comparison_render_jobs``)
                    self._render_workers_started = True
                self._longest_render_seconds = max(
                    self._longest_render_seconds, renders.longest_render
                )

        # A budget cut can end the batch before its last config, where the
        # compile error of an all-failing batch would have surfaced; the first
        # error still does, as the no-viable-config error and in summaries.
        self.batch_first_compile_error = first_error["value"]
        if (
            first_error["value"] is not None
            and not compiled
            and metrics.num_successful_candidate_measurements == 0
            and self._no_viable_config_error is None
        ):
            self._no_viable_config_error = first_error["value"]
        if self.batch_configs_started and not compiled:
            # No config of the batch compiled on every rank, which the ranks
            # of a process group agree on (``compile_unit``). They share the
            # no-viable-config error too: a rank with none of its own has a
            # peer's, so the ranks end the search together, where a rank
            # that went on waited in collectives the others never join. An
            # ``AutotuneError`` ends a search as a compile error does; after
            # ``NoConfigFound`` some callers go on to another trial or stage.
            own = self._no_viable_config_error
            reasons = all_gather_object(
                None if own is None else _first_line(own),
                process_group_name=self.kernel.env.process_group_name,
            )
            on_a_peer = next((reason for reason in reasons if reason is not None), None)
            if own is None and on_a_peer is not None:
                self._no_viable_config_error = exc.AutotuneError(
                    "No config compiled on every rank of the process group; "
                    f"on a peer rank: {on_a_peer}"
                )
        # The one place the no-viable-config error leaves the batch, past
        # every collective of it: a rank on which nothing compiled has paired
        # each of them with its peers, as a rank that keeps the error does.
        no_viable_config_error = self._no_viable_config_error
        if raise_if_no_viable_config and no_viable_config_error is not None:
            self._no_viable_config_error = None
            if self.prelude_failure_cascade() is not None:
                raise exc.NoConfigFound from no_viable_config_error
            raise no_viable_config_error

        # Repairs discovered in this batch update its positional results. The
        # provider also retains them for the search to apply to members and
        # surrogate targets produced by earlier benchmark batches.
        for index, result in enumerate(results):
            repair = batch_repairs.get(result.config)
            if repair is not None and not math.isfinite(result.perf):
                results[index] = repair
        self._record_measured_configs(results)

        for index in deduplicated_indices - recorded_deduplicated_indices:
            result = results[index]
            config = all_configs[index]
            source_hash = source_hashes[index]
            if result.status == "deduplicated":
                self.log.debug(
                    lambda config=config, source_hash=source_hash: (
                        f"Reusing effective generated source {source_hash} "
                        f"for {config!r}"
                    )
                )
            config_id = self.log.register_config(config)
            if config_id is not None:
                self.log.record_autotune_entry(
                    AutotuneLogEntry(
                        generation=metrics.num_generations,
                        status=result.status,
                        perf_ms=result.perf if math.isfinite(result.perf) else None,
                        compile_time=None,
                        config_id=config_id,
                        config=config,
                        source_hash=source_hash,
                        completed_at=result.completed_at,
                    )
                )
        # Configs the budget cutoff never got to (never compiled, or compiled
        # but not timed) become terminal "skipped" rows when the batch ends.
        completed_at = time.perf_counter()
        return [
            result
            if result.completed_at is not None
            else result._replace(status="skipped", completed_at=completed_at)
            for result in results
        ]

    def _clear_jit_fast_path_caches(self, fn: CompiledConfig) -> None:
        """Clear Triton JIT fast-path caches for this generated wrapper.

        Without this, tensors passed to the companion Triton JIT function can
        remain pinned in GPU memory by its _last_call cache across config
        benchmarks.
        """
        clear_jit_fast_path_caches(fn, self.log)

    def _benchmark_function(
        self,
        config: Config,
        fn: CompiledConfig,
        *,
        effective_source_hash: str | None = None,
    ) -> float:
        """Benchmark a single compiled function.  Returns time in ms or inf."""
        self._autotune_metrics.num_configs_tested += 1
        self.log.debug(lambda: f"Running benchmark for {config!r}")

        if self._subprocess_benchmark_enabled():
            if effective_source_hash is not None:
                result = self._benchmark_function_subprocess(
                    config,
                    fn,
                    effective_source_hash=effective_source_hash,
                )
            else:
                result = self._benchmark_function_subprocess(config, fn)
            if result is not None:
                return result
            # None means the subprocess path could not handle this config
            # (e.g., serialization failed); fall through to in-process.

        if self.trace_search_candidates:
            # The search reads its candidates from the CUDA activity trace in
            # the benchmark worker. A candidate the worker cannot take has no
            # reading, as one whose traced window cannot be read
            # (``KernelTraceUnreadable``): the in-process timer reads with
            # CUDA events, on another scale than the readings it would be
            # compared with.
            self.log.warning(
                f"No reading of {config!r}: the benchmark worker cannot time "
                "it, and this search reads its candidates from the CUDA "
                "activity trace"
            )
            self._record_worker_failure(config, "error")
            return inf

        if self._benchmark_prelude is not None:
            # Likewise behind a prelude: the in-process timer would time the
            # candidate alone, in another L2 state than the readings it
            # would be compared with.
            self.log.warning(
                f"No reading of {config!r}: the benchmark worker cannot time "
                "it, and this search times its candidates behind a prelude"
            )
            self._record_worker_failure(config, "error")
            self._prelude_failures += 1
            return inf

        if self._input_bank_count > 1:
            raise exc.InvalidAPIUsage(
                "rotating input banks cannot fall back to in-process benchmarking"
            )

        # A rank specialization can exceed device limits on just one
        # rank. Only the in-process JIT can check those limits, and
        # no rank can launch until every rank is ready.
        if dist.is_initialized() and self._compiles_ahead_of_launches():
            # Trigger Triton JIT compilation before running the kernel. This runs the
            # host code up to the launch, on other copies than those of the launch: with
            # the same ones
            #     x.add_(1)
            # would add two.
            compile_args, error = self._copies_to_run_on()
            if error is None:
                error = _triton_compile(fn, compile_args, config, self.kernel)
            del compile_args
            ready = self._ready_on_all_ranks(config, error)
            if self.mutated_arg_indices and self._baseline_args_may_cycle:
                # Free the step's copies before the launch, or the next config, makes
                # its own.
                gc.collect()
            if not ready:
                return inf

        working_args, error = self._copies_to_run_on()
        if not self._ready_on_all_ranks(config, error):
            return inf

        # Defensive: if `capture_output().__enter__` itself raises, the except
        # handler below still needs `_captured_output` bound.
        _captured_output: list[str] = [""]
        try:
            # TODO(jansel): early exit with fewer trials if early runs are slow
            self.log.debug(lambda: f"Running {config} at {datetime.datetime.now()}")
            t0 = time.perf_counter()

            # Narrow capture: only the kernel compile+launch sites (which can
            # emit Triton C-level MLIR diagnostics). Leave the accuracy check
            # and Python-level logging outside so warnings still reach stderr.
            with capture_output() as _captured_output:
                synchronize_device()
                if self.settings.autotune_accuracy_check:
                    # The run the accuracy check judges must not find a
                    # previous run's output in its recycled buffers.
                    poison_cached_device_memory(self.kernel.env.device)
                output = fn(*working_args)  # make sure the kernel is compiled
                synchronize_device()

            pass_accuracy_check = (
                not self.settings.autotune_accuracy_check
                or self._validate_against_baseline(config, output, working_args)
            )
            if not pass_accuracy_check:
                self._record_accuracy_failure(config)
            if not all(
                all_gather_object(
                    pass_accuracy_check,
                    process_group_name=self.kernel.env.process_group_name,
                )
            ):
                # for distributed kernels like matmul-reduce-scatter, different ranks compute
                # a different chunk. It's possible that some ranks pass the accuracy check while
                # others don't. Skip the config if any rank fails the accuracy check.
                # Without this synchronization, some ranks go on to call the benchmark function
                # while other ranks return immediately, this will cause stuck jobs!
                return inf

            with capture_output() as _captured_output:
                with _searching_candidates():
                    benchmark_function = self.kernel.bench_compile_config(
                        config, allow_print=False
                    )
                benchmark_function(*working_args)  # warmup benchmark kernel

                t1 = time.perf_counter()
                _backend = getattr(getattr(self, "config_spec", None), "backend", None)
                benchmark_runner = (
                    _backend.get_do_bench() if _backend is not None else None
                ) or do_bench
                benchmark_callable = functools.partial(
                    benchmark_function, *working_args
                )
                if self.resident_baseline:
                    res = self.resident_batch_latency(benchmark_function)
                    if not 0 < res < inf:
                        raise _RetryMultiShapeOnEvents
                elif benchmark_runner in (do_bench, do_bench_generic):
                    # The exact callable ran immediately above.
                    res = benchmark_runner(
                        benchmark_callable,
                        return_mode="median",
                        warmup=1,
                        rep=CANDIDATE_WINDOW_MS,
                        process_group_name=self.kernel.env.process_group_name,
                        probe_long_kernel=self._probe_long_kernel(),
                        pre_warmed=True,
                        **self.replay_timer_kwargs(benchmark_runner, candidate=True),
                    )
                else:
                    res = benchmark_runner(
                        benchmark_callable,
                        return_mode="median",
                        warmup=1,
                        rep=CANDIDATE_WINDOW_MS,
                        process_group_name=self.kernel.env.process_group_name,
                    )
            res = sync_object(
                res, process_group_name=self.kernel.env.process_group_name
            )
            t2 = time.perf_counter()
            assert isinstance(res, float)

            self.log.debug(
                lambda: f"result: {res:.4f}ms (took {t1 - t0:.1f}s + {t2 - t1:.1f}s)",
            )
            return res
        except (exc.TritonUnrecoverableRuntimeError, _PrecompileWorkerUnkillable):
            raise
        except Exception as e:
            # e.__traceback__ holds references to all local variables in the call stack frames.
            # When a Triton kernel fails, the output tensors allocated by the Helion kernel function
            # were being held by the traceback, preventing them from being freed.
            e.__traceback__ = None
            maybe_dump_triton_failure(
                self.kernel,
                config,
                e,
                captured_output=_captured_output[0] or None,
            )
            message = runtime_error_message(e)
            if match_unrecoverable_runtime_error(message):
                self.kernel.maybe_log_repro(self.log.error, self.args, config)
                raise exc.TritonUnrecoverableRuntimeError(
                    reason=message,
                    decorator=self.kernel.format_kernel_decorator(
                        config, self.settings
                    ),
                    error=f"{type(e).__qualname__}: {message}",
                    isolation=self._in_process_benchmark_reason(),
                ) from e
            _backend = getattr(getattr(self, "config_spec", None), "backend", None)
            action = (
                _backend.classify_autotune_exception(e)
                if _backend is not None
                else None
            ) or classify_triton_exception(e)
            if (
                action == "raise"
                and dist.is_initialized()
                and not self.kernel.takes_launcher
            ):
                # A callable given to ``helion.autotuner.autotune`` may raise any error
                # for a config that it cannot run. The benchmark worker, which does not
                # run with torch.distributed, skips the config then.
                action = "warn"
            if self.settings.autotune_ignore_errors:
                pass
            elif action == "raise":
                decorator = self.kernel.format_kernel_decorator(config, self.settings)
                log_generated_triton_code_debug(
                    self.log,
                    self.kernel,
                    config,
                    prefix=f"Generated Triton code for {decorator}:",
                )
                self.kernel.maybe_log_repro(self.log.error, self.args, config)
                raise exc.TritonError(
                    error=f"{type(e).__qualname__}: {message}",
                    decorator=decorator,
                    code=SUPPRESSED_TRITON_CODE_MSG,
                ) from e
            elif action == "warn":
                # Compile-related failures (e.g., PTXASError, PassManager
                # failed). Message is debug to keep autotune output quiet;
                # repro is warning so HELION_PRINT_REPRO=1 stays visible.
                decorator = self.kernel.format_kernel_decorator(config, self.settings)
                log_generated_triton_code_debug(
                    self.log,
                    self.kernel,
                    config,
                    prefix=f"Generated Triton code for {decorator}:",
                )
                self.log.debug(format_triton_compile_failure(config, e, self.kernel))
                self.kernel.maybe_log_repro(self.log.warning, self.args, config)
            else:  # action == "debug" (CUDA OOM, expected runtime failures)
                decorator = self.kernel.format_kernel_decorator(config, self.settings)
                log_generated_triton_code_debug(
                    self.log,
                    self.kernel,
                    config,
                    prefix=f"Generated Triton code for {decorator}:",
                )
                self.log.debug(f"Benchmarking failed: {type(e).__name__}: {message}")
                self.kernel.maybe_log_repro(self.log.debug, self.args, config)

            self._record_compile_failure(config, e)
            return inf
        finally:
            self._clear_jit_fast_path_caches(fn)

    def _benchmark_function_subprocess(
        self,
        config: Config,
        fn: CompiledConfig,
        *,
        effective_source_hash: str | None = None,
    ) -> float | None:
        """Benchmark ``fn`` in a long-lived spawn subprocess with a per-call
        timeout. Returns the measured latency in ms, ``inf`` for a failure
        we classified and handled, or ``None`` if the subprocess path cannot
        handle this config and the caller should fall back to in-process. An
        eligible timed-out compiler seed, or the search's default config, gets
        one budget-gated retry with a fixed repetition count
        (``_timeout_retry_repetitions``). A candidate past the worker's
        compile deadline is a compile failure, retried only when it was a
        fresh worker's first job (``_run_candidate_benchmark_job``).
        """
        retry_repetitions = self._timeout_retry_repetitions(
            config, effective_source_hash
        )
        retried_repetitions: int | None = None
        try:
            try:
                latency = self._run_candidate_benchmark_job(config, fn)
            except BenchmarkTimeout:
                if (
                    retry_repetitions is None
                    or not self._claim_compiler_seed_timeout_retry(
                        config, effective_source_hash
                    )
                ):
                    raise
                retried_repetitions = retry_repetitions
                self.log.debug(
                    lambda: (
                        "Retrying timed-out "
                        f"{self._timed_out_config_role(config) or 'candidate'} "
                        f"with {retry_repetitions} measured "
                        f"repetitions: {config!r}"
                    )
                )
                latency = self._run_subprocess_benchmark_job(
                    fn,
                    warmup=1,
                    rep=CANDIDATE_WINDOW_MS,
                    fixed_repetitions=retry_repetitions,
                    candidate=True,
                )
            if latency is None:
                return None
        except (BenchmarkWorkerUnkillable, _PrecompileWorkerUnkillable):
            raise
        except InputBankMemoryError as error:
            self.log.warning(
                f"Input-bank memory budget exceeded for {config!r}: {error}"
            )
            self._record_worker_failure(config, "error")
            return inf
        except InputBankError:
            raise
        except BenchmarkCompileTimeout as e:
            self._record_compile_timeout(config, e)
            return inf
        except BenchmarkSubprocessError as e:
            # Timeout or unexpected worker exit; skip config and continue.
            self.log.warning(
                f"Benchmark subprocess failed for {config!r}: {runtime_error_message(e)}"
            )
            # (an error that this process cannot restore, as CuTe's of the driver)
            self._count_out_of_memory(e)
            if isinstance(e, BenchmarkTimeout):
                self._warn_timed_out_role(
                    config, e, retried_repetitions=retried_repetitions
                )
            self._record_worker_failure(
                config,
                "timeout" if isinstance(e, BenchmarkTimeout) else "error",
            )
            return inf
        except KernelTraceUnreadable as e:
            # The search reads its candidates from the trace and this window
            # gave no reading there: the candidate has none, as one whose
            # job failed in the worker (an event reading would sit on
            # another scale than the readings it is compared with).
            self.log.warning(f"No reading of {config!r}: {runtime_error_message(e)}")
            self._record_worker_failure(config, "error")
            return inf
        except PreludeFailed as e:
            # The prelude's failure, not the candidate's: no reading, and
            # no compile failure charged to the config's values.
            self.log.warning(f"No reading of {config!r}: {runtime_error_message(e)}")
            self._record_worker_failure(config, "error")
            self._prelude_failures += 1
            return inf
        except Exception as e:
            return self._skip_subprocess_candidate(config, e, "benchmark")

        if self.settings.autotune_accuracy_check:
            try:
                accuracy_result = self._run_subprocess_accuracy_check_job(
                    fn, config=config
                )
            except (BenchmarkWorkerUnkillable, _PrecompileWorkerUnkillable):
                raise
            except exc.TritonUnrecoverableRuntimeError as e:
                # Raised in this process, it poisoned this CUDA context. A
                # worker job's poisoned the worker's, and the worker was
                # retired: only the candidate is lost, as for the worker's
                # other sticky errors.
                if not restored_from_worker(e):
                    raise
                return self._skip_subprocess_candidate(config, e, "accuracy check")
            except BenchmarkSubprocessError as e:
                self.log.warning(
                    f"Accuracy check subprocess failed for {config!r}: {runtime_error_message(e)}"
                )
                self._count_out_of_memory(e)
                self._record_worker_failure(
                    config,
                    "timeout" if isinstance(e, BenchmarkTimeout) else "error",
                )
                return inf
            except Exception as e:
                return self._skip_subprocess_candidate(config, e, "accuracy check")

            if accuracy_result is not None:
                if not accuracy_result.ok:
                    if not self.settings.autotune_ignore_errors:
                        self.log.warning(
                            f"Skipping config with accuracy mismatch: {config!r}\n"
                            f"{accuracy_result.message}\n"
                            "Use HELION_AUTOTUNE_ACCURACY_CHECK=0 to disable this check.\n"
                        )
                    self._record_accuracy_failure(config)
                    return inf
                return float(latency)

            # None means a custom check fn or uncommon kernel can't run in the
            # worker; validate in-process instead, on fresh copies of the
            # arguments the kernel writes into.
            working_args = self.args
            if len(self.mutated_arg_indices) > 0:
                try:
                    working_args = _clone_args(
                        self.args,
                        self.kernel.env.process_group_name,
                        idx_to_clone=self.mutated_arg_indices,
                    )
                except RuntimeError as error:
                    # (No candidate of a search alone has the memory either.)
                    if not self._count_out_of_memory(error):
                        raise
                    self._record_compile_failure(config)
                    return inf
            try:
                with capture_output():
                    # As before every run the accuracy check judges, where
                    # the poison's claims are exact (the allocator's default
                    # configuration). Elsewhere this run is judged without
                    # the poison, as it always was, rather than made to
                    # reserve memory on every call (KNOWN_GAPS.md,
                    # poison-claims-under-configured-allocator).
                    poison_cached_device_memory(self.kernel.env.device, only_exact=True)
                    output = fn(*working_args)
                    synchronize_device()
                if not self._validate_against_baseline(config, output, working_args):
                    self._record_accuracy_failure(config)
                    return inf
            except (exc.TritonUnrecoverableRuntimeError, _PrecompileWorkerUnkillable):
                raise
            except Exception as e:
                e.__traceback__ = None
                message = runtime_error_message(e)
                if match_unrecoverable_runtime_error(message):
                    # This ran in the parent process, so the IMA poisoned
                    # the parent CUDA context; the search cannot continue.
                    self.kernel.maybe_log_repro(self.log.error, self.args, config)
                    raise exc.TritonUnrecoverableRuntimeError(
                        reason=message,
                        decorator=self.kernel.format_kernel_decorator(
                            config, self.settings
                        ),
                        error=f"{type(e).__qualname__}: {message}",
                        isolation=self._in_process_benchmark_reason(),
                    ) from e
                self.log.debug(
                    f"Accuracy check raised for {config!r}: {type(e).__name__}: {message}"
                )
                self._record_compile_failure(
                    config, None if self._count_out_of_memory(e) else e
                )
                return inf
            finally:
                # Same as the in-process path: drop JIT fast-path caches so
                # this fn's tensors aren't pinned in GPU memory across configs.
                self._clear_jit_fast_path_caches(fn)

        return float(latency)

    def _skip_subprocess_candidate(
        self, config: Config, error: Exception, phase: str
    ) -> float:
        error.__traceback__ = None
        message = runtime_error_message(error)
        if match_unrecoverable_runtime_error(message):
            # The worker was retired; the parent's context can continue.
            decorator = self.kernel.format_kernel_decorator(config, self.settings)
            self.log.warning(
                f"Skipping config that triggered an unrecoverable runtime error in the "
                f"{phase} subprocess: {type(error).__qualname__}: {message}\n  Config: {decorator}"
            )
            self.kernel.maybe_log_repro(self.log.warning, self.args, config)
        elif phase == "benchmark" and job_phase(error) != PHASE_COMPILED:
            # The timing job's compile and first call, which a backend that
            # does not precompile runs in the worker: an invalid config is
            # expected to fail there, and the summary counts it ("configs
            # failed to compile or run"). An error raised before the job ran
            # (a wrapper that cannot be serialized under input banks) has no
            # phase either. An accuracy check that raises is always reported.
            self.log.debug(
                f"{phase.capitalize()} subprocess raised for {config!r}: "
                f"{type(error).__name__}: {message}"
            )
        else:
            self._report_worker_exception(phase.capitalize(), config, error)
        self._record_compile_failure(
            config, None if self._count_out_of_memory(error) else error
        )
        return inf

    def _count_out_of_memory(self, error: BaseException) -> bool:
        """Count a candidate that failed with ``error`` as one whose reading the
        prelude took (``prelude_failure_cascade``) where that ran out of memory: the
        copies of the prelude's arguments take some, and alone it may fit. Returns
        whether it counts. (The failure then says nothing about the values of the
        config.)"""
        if self._benchmark_prelude is None or not match_device_out_of_memory(error):
            return False
        self._prelude_failures += 1
        return True

    def _run_candidate_benchmark_job(
        self, config: Config, fn: CompiledConfig
    ) -> float | None:
        """The candidate's benchmark job, run once more (budget permitting)
        when its compile deadline passed on the first job of a fresh worker.

        The worker's start is not charged to that job, but the first job also
        loads the arguments and the backend's runtime, which a host loaded
        enough to stretch the start stretches too; so a deadline hit there is
        a verdict on the candidate only once a second worker's first job
        confirms it.
        """
        try:
            return self._run_subprocess_benchmark_job(
                fn, warmup=1, rep=CANDIDATE_WINDOW_MS, candidate=True
            )
        except BenchmarkCompileTimeout as error:
            if error.cold_start_seconds is None or self.budget_exceeded_fn():
                raise
            self.log(
                f"Retrying {config!r} once: it exceeded the benchmark worker's "
                f"compile deadline ({error}) as the first job of a fresh worker "
                f"that took {error.cold_start_seconds:.1f}s to start"
            )
        return self._run_subprocess_benchmark_job(
            fn, warmup=1, rep=CANDIDATE_WINDOW_MS, candidate=True
        )

    def _run_subprocess_accuracy_check_job(
        self, fn: CompiledConfig, *, config: Config | None = None
    ) -> AccuracyCheckResult | None:
        if not self._subprocess_accuracy_check_enabled():
            return None
        if config is not None:
            baseline_path, baseline_post_args_path = (
                self._subprocess_baseline_paths_for_config(config)
            )
        else:
            baseline_path = self._precompile_baseline_path
            baseline_post_args_path = self._precompile_baseline_post_args_path
        if self._precompile_args_path is None or baseline_path is None:
            return None
        try:
            fn_spec = _serialize_compiled_fn(fn)
        except RuntimeError:
            if self._input_bank_count > 1:
                raise
            return None

        worker = self._get_benchmark_worker()

        if len(self.mutated_arg_indices) > 0 and baseline_post_args_path is None:
            return None
        job = AccuracyCheckJob(
            fn_spec=fn_spec,
            args_path=self._precompile_args_path,
            baseline_path=baseline_path,
            atol=self._effective_atol,
            rtol=self._effective_rtol,
            scale_atol=self._scale_atol,
            fp8_accuracy=self._fp8_accuracy,
            mutated_arg_indices=tuple(self.mutated_arg_indices),
            baseline_post_args_path=baseline_post_args_path,
            check_input_accuracy=os.getenv("CHECK_INPUT_ACCURACY", "1") == "1",
            primary_baseline_path=self._precompile_baseline_path,
            roundoff=self._roundoff,
        )
        run = functools.partial(
            worker.run, job, timeout=float(self.settings.autotune_benchmark_timeout)
        )
        try:
            result = cast("AccuracyCheckResult", run())
            if not result.ok and self._allow_ranges():
                job.roundoff = self._roundoff
                result = cast("AccuracyCheckResult", run())
            return result
        except CompiledFunctionLoadError as error:
            if self._input_bank_count > 1 or self._benchmark_prelude is not None:
                # Rotating banks and a search behind a prelude cannot fall
                # back in-process. Reject only this candidate, keeping the
                # worker available for later wrappers.
                raise
            self._disable_unloadable_benchmark_worker(error)
            return None

    def _run_subprocess_benchmark_job(
        self,
        fn: CompiledConfig,
        *,
        warmup: int,
        rep: int,
        fixed_repetitions: int | None = None,
        args_slot: int | None = None,
        timeout: float | None = None,
        l2_flush_mode: str | None = None,
        candidate: bool = False,
        central_mean: bool = False,
        release_l2_pins: bool = False,
    ) -> float | None:
        """Time ``fn`` in the benchmark worker; ``None`` when the worker
        cannot take it (the caller falls back in-process, or a re-timing has
        no reading). A ``candidate``'s first reading is the one that may fall
        back to the CUDA events in a search that reads graph replays
        (``replay_timer_kwargs``); any other window of such a search that the
        replays do not read, which the worker's timer returns as ``inf``, is
        no reading."""
        if self._precompile_args_path is None or self._subprocess_wrapper_unloadable:
            return None
        phase_cache_key: tuple[str, int] | None = None
        if (
            self._phase_cache_id is not None
            and self._phase_fn_slots is not None
            and (fn_slot := self._phase_fn_slots.get(id(fn))) is not None
        ):
            phase_cache_key = (self._phase_cache_id, fn_slot)
        fn_spec: SerializedCompiledFunction | None = None
        if phase_cache_key is not None and self._phase_fn_specs is not None:
            fn_spec = self._phase_fn_specs.get(phase_cache_key[1])
        if fn_spec is None:
            try:
                fn_spec = _serialize_compiled_fn(fn)
            except RuntimeError:
                if self._input_bank_count > 1:
                    raise
                return None
            if phase_cache_key is not None and self._phase_fn_specs is not None:
                self._phase_fn_specs[phase_cache_key[1]] = fn_spec

        worker = self._get_benchmark_worker()
        if phase_cache_key is not None:
            self._phase_worker_touched = True
        # a search that reads graph replays in the worker reads them in its
        # candidates', re-timings' and per-call flushed final windows, as
        # the in-process timers do (``replay_timer_kwargs``)
        replay_batch_us = self._worker_replay_batch_us(l2_flush_mode)

        job = BenchmarkJob(
            fn_spec=fn_spec,
            args_path=self._precompile_args_path,
            warmup=warmup,
            rep=rep,
            use_wall_clock=self._subprocess_benchmark_uses_wall_clock(),
            probe_long_kernel=self._probe_long_kernel(),
            fixed_repetitions=fixed_repetitions,
            args_slot=args_slot,
            mutated_arg_indices=tuple(self.mutated_arg_indices),
            l2_flush_mode=l2_flush_mode,
            input_banks=self._input_bank_count,
            prelude_path=self._prelude_path,
            prelude_regime=self.settings.autotune_prelude_regime,
            # (the search's ``autotune_l2_flush_sweep`` block)
            l2_flush_sweep=l2_flush_sweep_enabled(),
            # the final selection names its windows' regime; the search's
            # candidates and re-timings (no regime named) follow its timer
            trace_kernel_durations=(
                self.trace_search_candidates and l2_flush_mode is None
            ),
            phase_cache_key=phase_cache_key,
            replay_batch_us=replay_batch_us,
            replay_batch_only=replay_batch_us is not None and not candidate,
            central_mean=central_mean,
            release_l2_pins=release_l2_pins,
        )
        if timeout is None:
            timeout = float(self.settings.autotune_benchmark_timeout)
        if not job.use_wall_clock and (
            job.trace_kernel_durations or job.l2_flush_mode == "kernel"
        ):
            # the window runs a profiling session in the worker
            self.worker_profiled = True
        try:
            timing = float(
                worker.run(
                    job,
                    timeout=timeout,
                    compile_timeout=self._worker_compile_timeout(),
                )
            )
        except CompiledFunctionLoadError as error:
            if self._input_bank_count > 1 or self._benchmark_prelude is not None:
                # Rotating banks and a search behind a prelude cannot fall
                # back in-process. Reject only this candidate, keeping the
                # worker available for later wrappers.
                raise
            self._disable_unloadable_benchmark_worker(error)
            return None
        if job.replay_batch_only and not math.isfinite(timing):
            # (a launch or a batch that could not be captured, samples the
            # flushes left nothing of: the member keeps the reading it has)
            return None
        return timing

    def _worker_replay_batch_us(self, l2_flush_mode: str | None) -> float | None:
        """The kernel time of a batched graph replay that a benchmark job in
        the window of ``l2_flush_mode`` reads (``BenchmarkJob.replay_batch_us``)
        in a search that settled on graph replays in the worker
        (``replay_search_candidates``; the in-process timers take
        ``replay_timer_kwargs``): the search's own windows (no regime named)
        and the final selection's per-call flushed ones. ``None`` for other
        regimes, other searches and a wall-clock worker."""
        if (
            not self.replay_search_candidates
            or l2_flush_mode not in (None, "call")
            or self._subprocess_benchmark_uses_wall_clock()
        ):
            return None
        return SEARCH_REPLAY_BATCH_US

    def worker_graph_replay_window(
        self, fn: CompiledConfig
    ) -> IsolatedBenchmarkTiming | None:
        """One re-timing window of ``fn`` in the benchmark worker on the
        batched graph replays of a search that settles on them there
        (``_worker_replay_batch_us``): whether the worker reads ``fn`` from
        them. A reading says it does. ``None`` says it does not: a launch
        or a batch that cannot be captured (one that synchronizes with the
        host), a job the worker cannot take or that fails, a worker that
        cannot time at all. An ``IsolatedBenchmarkFailure`` is a window
        that timed out or left a sticky device error (``benchmark_isolated``).
        ``graph_replay_reads`` asks this process the same; asking the worker
        keeps the probe's graph capture out of the autotuning process, whose
        cooperative launches side-stream launches can slow on ROCm
        (``benchmarking._capture_stream``)."""
        previous = self.replay_search_candidates
        self.replay_search_candidates = True
        try:
            timings = self.benchmark_isolated(
                [fn],
                warmup=1,
                rep=CANDIDATE_WINDOW_MS,
                desc="Graph replay probe",
            )
        finally:
            self.replay_search_candidates = previous
        return None if timings is None else timings[0]

    def _get_benchmark_worker(self) -> BenchmarkWorker:
        if self._benchmark_worker is None:
            self._benchmark_worker = BenchmarkWorker(
                device=None,
                start_timeout=self._worker_start_timeout(),
                log=self.log,
                log_warning=self.log.warning,
            )
        return self._benchmark_worker

    def _worker_compile_timeout(self) -> float:
        """Deadline for a candidate's compile and first call in the benchmark
        worker: the current ``autotune_compile_timeout`` (read live, so the
        adaptive timeout ``set_adaptive_compile_timeout`` fits to the
        precompile times lowers it too), never below the benchmark timeout
        (before the phases were separated the whole job had that long). It is
        armed once the worker is ready, so a fresh worker's spawn, imports and
        device initialization are not the candidate's."""
        return max(
            float(self.settings.autotune_compile_timeout),
            float(self.settings.autotune_benchmark_timeout),
        )

    def _worker_start_timeout(self) -> float:
        """How long a fresh benchmark worker may take to report ready:
        ``autotune_worker_start_timeout``, or twice the worker's compile
        deadline and at least 120 s (a loaded host stretches the spawn and
        imports as much as the compiles)."""
        configured = self.settings.autotune_worker_start_timeout
        if configured is not None:
            return float(configured)
        return max(120.0, 2 * self._worker_compile_timeout())

    def _disable_unloadable_benchmark_worker(
        self, error: CompiledFunctionLoadError
    ) -> None:
        # A generated wrapper can depend on a source module that exists only in
        # the parent process (for example a module loaded under a synthetic
        # namespace). This says nothing about whether the config itself is valid,
        # so let callers use their existing in-process fallback and stop sending
        # later candidates through the incompatible worker.
        self._subprocess_wrapper_unloadable = True
        if self._benchmark_worker is not None:
            self._benchmark_worker.shutdown()
            self._benchmark_worker = None
        self.log.debug(
            f"Benchmark worker could not load the generated wrapper; "
            f"falling back in-process: {error}"
        )

    def _compiles_ahead_of_launches(self) -> bool:
        """Whether ``_triton_compile`` compiles this kernel's configs. A CuTe kernel, or
        a callable given to ``helion.autotuner.autotune``, compiles in its launch only."""
        return (
            self.kernel.takes_launcher
            and self.config_spec.backend.supports_precompile()
        )

    def _copies_to_run_on(self) -> tuple[Sequence[object], Exception | None]:
        """``fresh_benchmark_args``, or the error with which a copy failed on a rank of a
        process group, which has to tell the others (``_ready_on_all_ranks``).  An error
        that leaves the device unusable is raised, as any is without a group."""
        if self._copies_symmetric_memory:
            # Every rank participates. Only a completed agreement can
            # skip a config. A failed collective must propagate without
            # attempting another one in _ready_on_all_ranks.
            try:
                with self._execution_args(
                    baseline=False, skip_failed_candidate=True
                ) as args:
                    return args, None
            except _SharedCopyFailure as failure:
                # Release the partial copies. The local error keeps its
                # traceback until the failing rank has logged it.
                return (), failure.with_traceback(None)
        try:
            return self.fresh_benchmark_args(), None
        except Exception as e:
            if (
                self.kernel.env.process_group_name is None
                or match_unrecoverable_runtime_error(e)
            ):
                raise
            return (), e

    def _ready_on_all_ranks(self, config: Config, error: Exception | None) -> bool:
        """Whether no rank failed to get ready for the launch of ``config``, this one with
        ``error``.  A rank that launched alone could wait for the others on the device."""
        if isinstance(error, _SharedCopyFailure):
            error = error.local
        elif all(
            all_gather_object(
                error is None, process_group_name=self.kernel.env.process_group_name
            )
        ):
            return True
        if error is not None:
            # Counted and dumped by the rank whose compile failed (a
            # peer reports its own), as a config the precompile pool
            # rejects is.  The autotune log writes on rank 0 only, so
            # a failure on another rank shows there as a peer's.
            self._record_compile_failure(config, error)
            maybe_dump_triton_failure(self.kernel, config, error)
            self.log.debug(
                lambda: f"Compiling {config!r} failed on this rank", exc_info=error
            )
            # Its frames hold the copies, which the next config needs the memory of.
            _detach_error(error, sys.exc_info()[1])
        else:
            self.log.debug(lambda: f"Compiling {config!r} failed on a peer rank")
        return False

    def fresh_benchmark_args(self) -> Sequence[object]:
        if not self.mutated_arg_indices:
            return self.args
        with self._execution_args(baseline=False) as args:
            return args

    def resident_batch_latency(self, fn: Callable[..., object]) -> float:
        """Try an independent resident batch, preserving the ordinary timer's inputs."""
        try:
            value = do_bench(
                functools.partial(fn, *self.fresh_benchmark_args()),
                return_mode="median",
                warmup=1,
                rep=CANDIDATE_WINDOW_MS,
                probe_long_kernel=self._probe_long_kernel(),
                **_RESIDENT_BATCH,
            )
        except torch.OutOfMemoryError:
            return inf
        return float(value[0] if isinstance(value, tuple) else value)

    def replay_timer_kwargs(
        self, timer: object, *, candidate: bool = False
    ) -> ReplayTimerArgs:
        """What ``do_bench`` or ``interleaved_bench`` (``timer``) takes to
        read a call from the batched graph replays of a search that settled
        on them (``replay_search_candidates``); nothing for another timer or
        search.

        A reading that the search compares with others it holds (a
        re-timing, a final-selection window) comes from such a batch or is
        none, ``inf``: ``replay_batch_only`` of ``do_bench``, and what
        ``interleaved_bench`` does with ``replay_batch_us``. The first
        reading of a ``candidate`` is the exception. One whose launch
        cannot be captured is read with CUDA events (``do_bench``,
        ``_maybe_cudagraph_replay``), above the replays by the launch's
        host time, and one whose batch cannot be captured from single
        replays, above them by a graph launch, never below: the candidate
        has a reading and ranks behind where its kernel would. One whose
        first flushed replay outlasts the timer's windows, where the
        backend probes for long kernels (``_probe_long_kernel``), is read
        from that replay, with its flush and its graph launch: above a
        launch of 50 ms or more by what one flush takes (about 0.04 ms on
        a GB300, under a thousandth of the launch), which no batch of a
        short kernel comes near."""
        if not self.replay_search_candidates or timer not in (
            do_bench,
            interleaved_bench,
        ):
            return {}
        kwargs: ReplayTimerArgs = {
            "default_cudagraph": True,
            "replay_batch_us": SEARCH_REPLAY_BATCH_US,
        }
        if timer is do_bench and not candidate:
            kwargs["replay_batch_only"] = True
        return kwargs

    def benchmark_worker_started(self) -> bool:
        """Whether this provider runs its jobs in a benchmark worker: one
        was started (for a candidate, an accuracy check or a probe) and was
        not dropped or disabled since.  Its process may be down: a job that
        timed out or left a sticky device error killed it, or the provider
        replaced it after a profiling session
        (``restart_profiled_benchmark_worker``), and the next job respawns
        it.  So the answer does not depend on what the last candidate was (a
        source alias runs no job and respawns nothing)."""
        return self._benchmark_worker is not None

    def steady_window_benchmark_available(self) -> bool:
        """Whether finalists can be timed in the killable benchmark worker."""
        return (
            self._subprocess_benchmark_enabled()
            and self.settings.autotune_benchmark_fn is None
        )

    def worker_kernel_timer_available(self) -> bool:
        """Whether the benchmark worker times ``kernel`` windows from the
        CUDA activity trace on the arguments' device (``KernelTimerProbeJob``),
        asked once: the profiling session runs in the worker, never in this
        process."""
        if self._worker_kernel_timer is None:
            available = False
            if self.steady_window_benchmark_available():
                device = _cuda_device_of(self.args)
                # the probe runs a profiling session in the worker
                self.worker_profiled = True
                try:
                    reason = self._get_benchmark_worker().run(
                        KernelTimerProbeJob(
                            None if device is None else device.index,
                            # (behind a prelude the trace must split its
                            # work off too, and under the search's sweep
                            # the sweep)
                            prelude_path=self._prelude_path,
                            l2_flush_sweep=l2_flush_sweep_enabled(),
                            timeout_s=float(self.settings.autotune_benchmark_timeout),
                        ),
                        timeout=float(self.settings.autotune_benchmark_timeout),
                    )
                except BenchmarkWorkerUnkillable:
                    raise
                except Exception as error:
                    # A capability probe: any failure of the trace path (a
                    # torch nightly renaming the private profiler APIs it
                    # reads raises AttributeError or TypeError in the
                    # worker) falls back to the ``call`` regime. A raising
                    # probe is a bug, unlike a reason it returns (another
                    # tool holding the activity API): say so.
                    reason = f"the probe failed: {type(error).__name__}: {error}"
                    if self._prelude_path is None:
                        self.log.warning(
                            "The benchmark worker's kernel trace probe failed: "
                            f"{reason}"
                        )
                available = reason is None
                if not available and self._prelude_path is not None:
                    # Said where the search's user reads it (once, a probe
                    # that raised included): behind a prelude the search
                    # then reads its candidates with CUDA events, which hold
                    # the host's launch of a candidate behind work the
                    # device finishes first (``do_bench``). The worker's own
                    # warnings are captured with its output.
                    self.log.warning(
                        "The benchmark worker cannot time this search's "
                        f"windows behind its prelude from the trace: {reason}"
                    )
                elif not available:
                    # debug: ``_traceable`` says it loudly where ``kernel``
                    # was asked for, not where it is only the default
                    self.log.debug(
                        f"The benchmark worker cannot time kernel windows: {reason}"
                    )
            self._worker_kernel_timer = available
        return self._worker_kernel_timer

    def restart_profiled_benchmark_worker(self) -> None:
        """Give the benchmark worker a new process if a profiling session
        was asked of its current one (``worker_profiled``); the next job
        starts it, as after a job that ran into the timeout.

        A session leaves the activity API attached to its process, and CUDA
        events then read every launch of that process longer: on a B200 a
        short Triton kernel's launch read 16.1 us in a new process and
        19.1 us after one session in it. A search that tried the trace and
        goes on with CUDA events (``PopulationBasedSearch._settle_candidate_timer``)
        read its initial population before the session, so candidates timed
        in that process would read about 3 us above it there, a fifth of
        that kernel's reading and more of a shorter one's. The worker itself
        stays (``benchmark_worker_started``), and so does the probe's answer
        (``worker_kernel_timer_available``, asked once per provider): a
        ``kernel`` or traced window checks its own process again
        (``BenchmarkJob``) and gives no reading where the new one cannot
        trace. A worker that survives its kill raises
        ``BenchmarkWorkerUnkillable``.
        """
        if self.worker_profiled and self._benchmark_worker is not None:
            self._benchmark_worker.shutdown()
        self.worker_profiled = False

    def private_argument_copies_affordable(self, count: int) -> bool:
        """Whether ``count`` private copies of the kernel arguments fit on the
        device next to the originals and leave room for rotating input banks
        (CUDA tensors only; other devices share)."""
        if self._private_argument_copies_disabled:
            return False
        if self._benchmark_prelude is not None:
            # The prelude's work hands every finalist its arguments, written
            # anew behind each flush, and every window first displaces the
            # lines earlier ones pinned (``do_bench``): copies would keep
            # nothing more apart.
            return False
        tensors = [
            tensor
            for tensor in _tensor_operands(self.args)
            if tensor.device.type != "cpu"
        ]
        if not tensors:
            return True
        if not all(tensor.is_cuda for tensor in tensors):
            return False
        total_bytes = tensor_storage_bytes(tensors)
        free_bytes, _total = torch.cuda.mem_get_info(tensors[0].device)
        private_bytes = count * total_bytes
        bank_bytes = (self._input_bank_count - 1) * total_bytes
        if self._input_bank_count > 1:
            # The baseline is already live (and excluded from free_bytes).
            # A captured cycle retains a fresh output for each bank. Charge
            # every unique baseline output allocation conservatively, even
            # when the reference returns a view of its arguments.
            outputs = [
                tensor
                for tensor in _tensor_operands((self._baseline_output,))
                if tensor.device == tensors[0].device
            ]
            # Either the search or final selection can explicitly request a
            # resident cycle. Reserve both primer and timed outputs in that
            # case; the worker also measures the actual live allocation before
            # capturing, including an explicit per-job regime override.
            cycles = (
                2
                if "off"
                in (_resolve_l2_flush_mode(None), final_selection_l2_flush_mode())
                else 1
            )
            bank_bytes += (
                cycles * self._input_bank_count * tensor_storage_bytes(outputs)
            )
        return (
            private_bytes + bank_bytes
            <= _PRIVATE_ARGUMENT_COPIES_MEMORY_FRACTION * free_bytes
            # Bank creation checks its own budget after private copies exist.
            and bank_bytes <= _BATCH_MEMORY_FRACTION * (free_bytes - private_bytes)
        )

    def disable_private_argument_copies(self, fn_index: int, reason: str) -> None:
        """Reap every optional copy and captured closure before a phase retries."""
        self._private_argument_copies_disabled = True
        if self._benchmark_worker is not None:
            self._shutdown_isolated_worker(fn_index)
        self.log.warning(
            "Input-bank memory budget exhausted with optional finalist copies: "
            f"{reason}. Discarding this phase's readings and restarting the entire "
            "phase without private finalist copies."
        )

    def begin_phase_benchmark_cache(self, fns: Sequence[Callable[..., object]]) -> None:
        """Retain compiled wrappers and shared read-only input banks in the
        worker across repeated sweeps of one measurement phase."""
        self._phase_cache_id = uuid.uuid4().hex
        self._phase_fn_slots = {id(fn): index for index, fn in enumerate(fns)}
        self._phase_fn_specs = {}
        self._phase_worker_touched = False

    def release_phase_benchmark_cache(self, *, release_worker: bool = True) -> None:
        """Drop parent phase-cache state and unload worker-retained modules."""
        touched = self._phase_worker_touched
        self._phase_cache_id = None
        self._phase_fn_slots = None
        self._phase_fn_specs = None
        self._phase_worker_touched = False
        if (
            not release_worker
            or not touched
            or self._benchmark_worker is None
            or not self._benchmark_worker.alive()
        ):
            return
        try:
            self._benchmark_worker.run(
                _worker_release_phase_benchmark_cache,
                timeout=float(self.settings.autotune_benchmark_timeout),
            )
        except BenchmarkWorkerUnkillable:
            raise
        except (RuntimeError, BenchmarkSubprocessError) as error:
            self.log.warning(
                "Releasing the measurement phase's worker cache failed; "
                f"the benchmark worker's next job proceeds without it: {error!r}"
            )

    def release_private_argument_copies(self) -> None:
        """Free the finalists' private argument copies held by the worker.

        Best-effort: the selection that used the copies is complete, so a
        release that fails is logged and left for the worker's next job. A
        worker that times out or dies on the release is killed (the copies
        die with it) and respawns on that job; a job that raises in the
        worker (a sticky CUDA error from a finalist's kernel, surfaced by
        the cache release as a ``RuntimeError``) has dropped the copies
        from the cache before the error, and ``BenchmarkWorker.run`` kills
        the worker when the error is unrecoverable. Only those two kinds
        are logged (the ``BenchmarkSubprocessError`` family and
        ``RuntimeError``); a worker that survived its kill still raises
        ``BenchmarkWorkerUnkillable`` and any other error propagates.
        """
        if self._benchmark_worker is None or not self._benchmark_worker.alive():
            return
        try:
            self._benchmark_worker.run(
                release_private_kernel_args,
                timeout=float(self.settings.autotune_benchmark_timeout),
            )
        except BenchmarkWorkerUnkillable:
            raise
        except (RuntimeError, BenchmarkSubprocessError) as error:
            self.log.warning(
                "Releasing the final selection's private argument copies failed; "
                f"the benchmark worker's next job proceeds without them: {error!r}"
            )

    def benchmark_isolated(
        self,
        fns: list[Callable[..., object]],
        *,
        warmup: int,
        rep: int,
        desc: str = "Benchmarking",
        fresh_process: bool = False,
        args_slots: Sequence[int | None] | None = None,
        timeout: float | None = None,
        l2_flush_mode: str | None = None,
        fixed_repetitions: int | None = None,
        central_mean: bool = False,
        release_l2_pins: bool = False,
    ) -> list[IsolatedBenchmarkTiming] | None:
        if not self._subprocess_benchmark_enabled():
            return None
        if self.settings.autotune_benchmark_fn is not None:
            return None
        if args_slots is None:
            args_slots = [None] * len(fns)
        run_job = self._run_subprocess_benchmark_job
        if fixed_repetitions is not None:
            # (named only where given: a job without them is asked as before)
            run_job = functools.partial(run_job, fixed_repetitions=fixed_repetitions)

        timings: list[IsolatedBenchmarkTiming] = []
        for index, (fn, args_slot) in enumerate(zip(fns, args_slots, strict=True)):
            if self._isolated_timings_budgeted and self.budget_exceeded_fn():
                # not timed (``isolated_timings_within_budget``): the caller
                # keeps the reading it has
                timings.append(None)
                continue
            if fresh_process and self._benchmark_worker is not None:
                self._shutdown_isolated_worker(index - 1 if index else None, timings)
            # (named only where asked: a window read by its median calls the
            # job as it always did)
            asked: dict[str, Any] = {}
            if central_mean:
                asked["central_mean"] = True
            if release_l2_pins:
                asked["release_l2_pins"] = True
            try:
                try:
                    timing = run_job(
                        cast("CompiledConfig", fn),
                        warmup=warmup,
                        rep=rep,
                        args_slot=args_slot,
                        timeout=timeout,
                        l2_flush_mode=l2_flush_mode,
                        **asked,
                    )
                except BenchmarkWorkerUnkillable as error:
                    # the worker that could not be reaped ran this candidate;
                    # the batch returns nothing, so what it read goes along
                    error.fn_index = index
                    error.batch_results = tuple(timings)
                    raise
                except InputBankMemoryError as error:
                    if args_slot is not None:
                        # Optional finalist copies can be released and the
                        # entire phase retried with its original arguments.
                        raise
                    self.log.warning(
                        f"{self._isolated_failure_subject(fn, desc)}: {error}"
                    )
                    # Free memory changes between measurements. A bank
                    # allocation failure says nothing about kernel safety.
                    timings.append(None)
                    continue
                except InputBankError:
                    raise
                except BenchmarkTimeout as e:
                    self.log.warning(
                        f"{self._isolated_failure_subject(fn, desc)}: {runtime_error_message(e)}"
                    )
                    self._autotune_metrics.num_isolated_rebenchmark_timeouts += 1
                    timings.append(IsolatedBenchmarkFailure("timeout"))
                    continue
                except (
                    BenchmarkSubprocessError,
                    KernelTraceUnreadable,
                    PreludeFailed,
                ) as e:
                    # A compile deadline, a dead worker or a window the trace
                    # could not read: the candidate was measured before, so
                    # its earlier timing is kept.
                    self.log.warning(
                        f"{self._isolated_failure_subject(fn, desc)}: {runtime_error_message(e)}"
                    )
                    timing = None
                except Exception as e:
                    e.__traceback__ = None
                    # A restored exception keeps its original type, including
                    # a possibly broken __str__. Classify and log the same text.
                    message = runtime_error_message(e)
                    if match_unrecoverable_runtime_error(message):
                        self.log.warning(f"{desc} sticky CUDA error skipped: {message}")
                        # The confirmation re-ran a previously accepted candidate in
                        # an isolated worker; a sticky CUDA error means that config is
                        # still unsafe, so remove it from contention.
                        timings.append(IsolatedBenchmarkFailure("error"))
                        continue
                    self._report_worker_exception(
                        desc,
                        self._isolated_candidate_configs.get(id(fn)),
                        e,
                        retiming=True,
                    )
                    timing = None
                # A wrapper-load failure disables the worker because later
                # candidates may depend on the same unavailable source module.
                # Discard partial timings. Only allow in-process fallback
                # if no earlier candidate faulted in the worker.
                if self._subprocess_wrapper_unloadable:
                    return _failures_before_unavailable(timings, len(fns))
                timings.append(None if timing is None else float(timing))
            finally:
                if fresh_process and self._benchmark_worker is not None:
                    self._shutdown_isolated_worker(index, timings)
        return timings

    def _shutdown_isolated_worker(
        self,
        fn_index: int | None,
        batch_results: Sequence[IsolatedBenchmarkTiming] = (),
    ) -> None:
        """Shut the isolated worker down; a worker that cannot be reaped names
        the batch position of the candidate it last ran and carries
        ``batch_results``, what that batch has read."""
        assert self._benchmark_worker is not None
        try:
            self._benchmark_worker.shutdown()
        except BenchmarkWorkerUnkillable as error:
            error.fn_index = fn_index
            error.batch_results = tuple(batch_results)
            raise
        finally:
            self._benchmark_worker = None


class MultiShapeBenchmarkProvider(BenchmarkProvider):
    """Compose ordinary local providers and expose one scalar per config."""

    mutated_arg_indices: Sequence[int] = ()
    # Candidates attempted past the budget while nothing was measured yet
    # (see ``_BUDGET_EXEMPT_CANDIDATES``), across this provider's batches.
    _budget_exempt_used: int = 0

    def __init__(
        self,
        kernel: _AutotunableKernel,
        settings: Settings,
        config_spec: ConfigSpec,
        args: Sequence[object],
        log: AutotuningLogger,
        autotune_metrics: AutotuneMetrics,
    ) -> None:
        if not isinstance(args, _MultiShapeAutotuneArgs):
            raise TypeError("MultiShapeBenchmarkProvider requires multi-shape args")
        if active_prelude() is not None:
            # A prelude precedes one call of one kernel on one set of
            # arguments (``benchmark_prelude``).
            raise exc.InvalidAPIUsage(
                "a benchmark prelude cannot time a multi-shape search"
            )
        from .metrics import AutotuneMetrics

        self.kernel = kernel
        self.settings = settings
        self.config_spec = config_spec
        self.args = args
        self.log = log
        self._autotune_metrics = autotune_metrics
        self.args.search_started = True
        self.children: list[LocalBenchmarkProvider] = []
        self._collect_effective_source_repairs = config_spec.cute_flash_search_enabled
        self._original_configs_by_materialized_key: dict[object, list[Config]] = {}
        self._anchor_fns_by_materialized_key: dict[object, Callable[..., object]] = {}
        self._effective_source_repairs: MutableMapping[Config, BenchmarkResult] = (
            ConfigCache()
        )
        child_log = copy.copy(log)
        child_log._log_sink = None
        child_log._trace_sink = None
        case_index = 0
        try:
            for index, (case_kernel, case_args) in enumerate(args.cases):
                case_index = index
                child = LocalBenchmarkProvider(
                    kernel=case_kernel,
                    settings=case_kernel.settings,
                    config_spec=case_kernel.config_spec,
                    args=case_args,
                    # Child rows are implementation details, so only their text logs
                    # are forwarded to the aggregate logger.
                    log=child_log,
                    autotune_metrics=AutotuneMetrics(),
                )
                child.set_budget_exceeded_fn(_never_exceeded)
                self.children.append(child)
        except _ArgumentsLeftBinding:
            self._cleanup_children()
            raise
        except Exception as error:
            self._cleanup_children()
            if args.name(case_index) in str(error):
                raise
            raise exc.AutotuneError(
                "Failed to prepare multi-shape autotune "
                f"{args.name(case_index)}: {error}"
            ) from error

    def set_budget_exceeded_fn(self, fn: Callable[[], bool]) -> None:
        self.budget_exceeded_fn = fn
        for child in self.children:
            child.set_budget_exceeded_fn(_never_exceeded)

    def set_compiler_seed_configs(self, configs: Sequence[Config]) -> None:
        if self.args.block_bounds:
            configs = [
                fitted
                for config in configs
                if (fitted := self.args.fit_seed(self.config_spec, config)) is not None
            ]
        for child in self.children:
            child.set_compiler_seed_configs(configs)

    def set_config_roles(self, roles: Mapping[Config, str]) -> None:
        if self.args.block_bounds:
            fitted: ConfigCache[str] = ConfigCache()
            for config, role in roles.items():
                key = self.args.fit_seed(self.config_spec, config)
                if key is None:
                    continue
                if role == "default config" or key not in fitted:
                    fitted[key] = role
            roles = fitted
        for child in self.children:
            child.set_config_roles(roles)

    def unmeasured_config_values(self) -> list[UnmeasuredConfigValue]:
        # A value measured on any shape was reachable; the failure counts of
        # the shapes add up, the first shape's first error is kept.
        measured: set[tuple[str, object]] = set()
        failures: dict[tuple[str, object], tuple[int, str]] = {}
        for child in self.children:
            measured.update(child._measured_config_values or set())
            for pair, (failed, first) in (child._compile_failure_values or {}).items():
                total, kept = failures.get(pair, (0, first))
                failures[pair] = (total + failed, kept)
        return _unmeasured_config_values(measured, failures)

    def settles_source_aliases(self) -> bool:
        # A joint result of ``benchmark`` is a reading of every shape: "ok",
        # "error" or "timeout".  A child may settle a shape's source with
        # its record, but two configs are one kernel only when every shape's
        # source agrees, which no status of the joint result says.  (The
        # repairs a flash search collects are "deduplicated": that search
        # runs its own alias policy.)
        return False

    def take_effective_source_repairs(self) -> MutableMapping[Config, BenchmarkResult]:
        repairs = self._effective_source_repairs
        self._effective_source_repairs = ConfigCache()
        return repairs

    def take_no_viable_config_error(self) -> Exception | None:
        # Mirror _benchmark_child: a failure that would have been skipped for
        # its shape must not surface as the search's fatal compile error.
        result: Exception | None = None
        for child in self.children:
            error = child.take_no_viable_config_error()
            if (
                result is None
                and error is not None
                and not self._is_skippable_child_failure(child, error)
            ):
                result = error
        return result

    def setup(self) -> None:
        case_index = 0
        try:
            for index, child in enumerate(self.children):
                case_index = index
                child.setup()
                child.resident_baseline = index in self.args.batched_reference_cases
            if (
                self.args.relative_to is not None
                and self.args.reference_latencies is None
            ):
                reference_values = []
                with (
                    outside_of_searches()
                    if self.args.relative_to == "baseline"
                    else contextlib.nullcontext()
                ):
                    for case_index, child in enumerate(self.children):
                        reference_values.append(
                            self._measure_reference(child, case_index)
                        )
                references = tuple(reference_values)
                if _aggregate_values(references, self.args.aggregation) == inf:
                    raise exc.AutotuneError(
                        "Multi-shape reference timings must be finite and positive"
                    )
                self.args.reference_latencies = references
                self.args.batched_reference_cases = tuple(
                    i
                    for i, child in enumerate(self.children)
                    if child.resident_baseline
                )
        except _ArgumentsLeftBinding:
            self._cleanup_children()
            raise
        except Exception as error:
            self._cleanup_children()
            case = self.args.name(case_index)
            if case in str(error):
                raise
            raise exc.AutotuneError(
                f"Failed to set up multi-shape autotune {case}: {error}"
            ) from error

    def cleanup(self) -> None:
        try:
            self._cleanup_children()
        finally:
            self._original_configs_by_materialized_key.clear()
            self._anchor_fns_by_materialized_key.clear()
            self._effective_source_repairs.clear()
            self._budget_exempt_used = 0
            self.budget_exceeded_fn = _never_exceeded

    def _cleanup_children(self) -> None:
        errors: list[Exception] = []
        for child in reversed(self.children):
            try:
                child.cleanup()
            except Exception as error:
                errors.append(error)
        # (The caller of a search keeps the config after the second kind.)
        for kind in (_NotRestored, BenchmarkWorkerUnkillable, Exception):
            for error in errors:
                if isinstance(error, kind):
                    raise error

    def _measure_reference(
        self, child: LocalBenchmarkProvider, case_index: int
    ) -> float:
        case = self.args.name(case_index)
        if self.args.relative_to == "default":
            result = child.benchmark(
                [child.config_spec.default_config()],
                desc="Benchmarking default reference",
            )[0]
            if (
                not _benchmark_status_succeeded(result.status)
                or not math.isfinite(result.perf)
                or result.perf <= 0
            ):
                raise exc.AutotuneError(
                    f"Default config reference benchmark failed for {case}"
                )
            return result.perf
        baseline_fn = child.settings.autotune_baseline_fn
        if baseline_fn is None:
            raise exc.AutotuneError(
                f"relative_to='baseline' requires autotune_baseline_fn for {case}"
            )
        backend = getattr(child.config_spec, "backend", None)
        benchmark_runner = (
            backend.get_do_bench() if backend is not None else None
        ) or do_bench
        try:
            with _outside_of_the_search():
                timing = benchmark_runner(
                    functools.partial(baseline_fn, *child.fresh_benchmark_args()),
                    return_mode="median",
                    warmup=1,
                    rep=CANDIDATE_WINDOW_MS,
                    process_group_name=child.kernel.env.process_group_name,
                )
        except Exception as error:
            raise exc.AutotuneError(
                f"Baseline reference benchmark failed for {case}"
            ) from error
        if isinstance(timing, tuple):
            timing = timing[0]
        timing = float(timing)
        if (
            self.args.allow_resident_timing
            and 0 < timing * 1000 < SEARCH_REPLAY_BATCH_US
        ):
            # The baseline can call a Python wrapper around the very
            # kernel that a candidate launches directly. With resident
            # inputs a short event window measures both host dispatches.
            # Move this case's candidates and reference together, only
            # if the baseline actually produced a batched device timing.
            with _outside_of_the_search():
                batched = child.resident_batch_latency(baseline_fn)
            if 0 < batched < inf:
                child.resident_baseline = True
                self.log(f"Timing {case} with batched CUDA graphs")
                timing = batched
        if not math.isfinite(timing) or timing <= 0:
            raise exc.AutotuneError(
                "Baseline reference benchmark returned invalid timing "
                f"{timing!r} for {case}"
            )
        return timing

    def benchmark(
        self,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        return self._benchmark(
            configs,
            desc=desc,
            record_results=True,
            raise_if_no_viable_config=raise_if_no_viable_config,
        )

    def _benchmark(
        self,
        configs: list[Config],
        *,
        desc: str,
        record_results: bool,
        check_budget: bool = True,
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        if not configs:
            return []
        if check_budget and self.budget_exceeded_fn():
            # Like the single-shape provider: past the budget a few more
            # candidates are still attempted while nothing has been measured.
            exempt = 0
            if self._autotune_metrics.num_successful_candidate_measurements == 0:
                exempt = max(0, _BUDGET_EXEMPT_CANDIDATES - self._budget_exempt_used)
            exempt = min(exempt, len(configs))
            self._budget_exempt_used += exempt
            attempted = (
                self._benchmark(
                    configs[:exempt],
                    desc=desc,
                    record_results=record_results,
                    check_budget=False,
                    raise_if_no_viable_config=raise_if_no_viable_config,
                )
                if exempt
                else []
            )
            return [
                *attempted,
                *(
                    BenchmarkResult(
                        config, _unset_fn, inf, "skipped", None, time.perf_counter()
                    )
                    for config in configs[exempt:]
                ),
            ]

        materialized: list[Config] = []
        valid_indices: list[int] = []
        results = [
            BenchmarkResult(config, _unset_fn, inf, "error", None) for config in configs
        ]
        for config_index, config in enumerate(configs):
            try:
                materialized.append(
                    _materialize_multi_shape_config(self.config_spec, config, self.args)
                )
            except exc.InvalidConfig as error:
                results[config_index] = results[config_index]._replace(
                    completed_at=time.perf_counter()
                )
                self.log.debug(
                    f"Skipping config that is invalid for the anchor shape: {error}"
                )
                if record_results:
                    self._record_aggregate_result(config, results[config_index])
            else:
                valid_indices.append(config_index)
        if not materialized:
            return results
        materialized_keys = [_config_key(config) for config in materialized]
        executed_configs = [copy.deepcopy(config) for config in materialized]

        child_metric_snapshots = [
            (
                len(child._accuracy_failure_config_ids),
                len(child._compile_failure_config_ids),
                len(child._worker_failure_config_ids),
                child._autotune_metrics.num_unique_sources,
                child._autotune_metrics.num_source_deduplications,
                child._autotune_metrics.num_worker_job_exceptions,
                child._autotune_metrics.num_isolated_rebenchmark_exceptions,
            )
            for child in self.children
        ]
        child_results: list[list[BenchmarkResult]] = []
        for index, child in enumerate(self.children):
            try:
                child_results.append(
                    self._benchmark_child(
                        child,
                        materialized,
                        desc=f"{desc} shape {index + 1}",
                        case_index=index,
                        raise_if_no_viable_config=raise_if_no_viable_config,
                    )
                )
            except BenchmarkWorkerUnkillable as error:
                # The child numbers the batch of its shape; the caller's
                # batch is the joint one over ``configs``.
                self._number_abandoned_batch(
                    error, child_results, valid_indices, len(configs)
                )
                raise
        # Child retries can repair an aggregate result from an earlier batch.
        # Consume those repairs before the current row replaces the stored
        # multi-shape measurement for the same materialized config.
        if self._collect_effective_source_repairs:
            self._collect_child_effective_source_repairs()
        # Jobs, not configs: each shape's job that raised is one, in a
        # re-timing (``record_results`` unset) as much as in a first timing.
        # The children warn about their jobs (``_report_worker_exception``);
        # the search's summary counts them from here.
        for child, (
            *_,
            before_job_exceptions,
            before_rebenchmark_exceptions,
        ) in zip(self.children, child_metric_snapshots, strict=True):
            self._autotune_metrics.num_worker_job_exceptions += (
                child._autotune_metrics.num_worker_job_exceptions
                - before_job_exceptions
            )
            self._autotune_metrics.num_isolated_rebenchmark_exceptions += (
                child._autotune_metrics.num_isolated_rebenchmark_exceptions
                - before_rebenchmark_exceptions
            )
        if record_results:
            accuracy_failure_ids: set[int] = set()
            compile_failure_ids: set[int] = set()
            worker_failure_ids: set[int] = set()
            for child, (
                before_accuracy,
                before_compile,
                before_worker,
                before_unique_sources,
                before_source_deduplications,
                *_,
            ) in zip(self.children, child_metric_snapshots, strict=True):
                accuracy_failure_ids.update(
                    child._accuracy_failure_config_ids[before_accuracy:]
                )
                compile_failure_ids.update(
                    child._compile_failure_config_ids[before_compile:]
                )
                worker_failure_ids.update(
                    child._worker_failure_config_ids[before_worker:]
                )
                self._autotune_metrics.num_unique_sources += (
                    child._autotune_metrics.num_unique_sources - before_unique_sources
                )
                self._autotune_metrics.num_source_deduplications += (
                    child._autotune_metrics.num_source_deduplications
                    - before_source_deduplications
                )
            self._autotune_metrics.num_accuracy_failures += len(accuracy_failure_ids)
            self._autotune_metrics.num_compile_failures += len(compile_failure_ids)
            self._autotune_metrics.num_worker_failures += len(worker_failure_ids)
        for child_config_index, config_index in enumerate(valid_indices):
            original = configs[config_index]
            row = [child[child_config_index] for child in child_results]
            timings = [result.perf for result in row]
            valid = all(_benchmark_result_has_reading(result) for result in row)
            perf = (
                _aggregate_multi_shape_timings(
                    timings,
                    aggregation=self.args.aggregation,
                    references=self.args.reference_latencies,
                )
                if valid
                else inf
            )
            if valid:
                timing_tuple = tuple(timings)
                statuses = tuple(result.status for result in row)
                self.args.measurements[materialized_keys[child_config_index]] = (
                    timing_tuple,
                    perf,
                    statuses,
                )
                self.log.debug(
                    lambda config=original, values=timing_tuple, objective=perf: (
                        _format_multi_shape_measurement(
                            self.args,
                            config,
                            values,
                            objective,
                            selected=False,
                        )
                    )
                )
            else:
                statuses = tuple(result.status for result in row)
                timing_tuple = tuple(timings)
                measurement_key = materialized_keys[child_config_index]
                self.args.measurements[measurement_key] = (
                    timing_tuple,
                    inf,
                    statuses,
                )
                self.log.debug(
                    lambda config=original, values=timing_tuple, states=statuses: (
                        _format_multi_shape_measurement(
                            self.args,
                            config,
                            values,
                            inf,
                            selected=False,
                            statuses=states,
                        )
                    )
                )
            timed_out = any(result.status == "timeout" for result in row)
            if timed_out:
                status: Literal["ok", "error", "timeout"] = "timeout"
            else:
                status = "ok" if math.isfinite(perf) else "error"
            compile_times = [
                result.compile_time for result in row if result.compile_time is not None
            ]
            compile_time = max(compile_times, default=None)
            anchor_fn = row[0].fn
            if self.args.block_bounds:
                original = materialized[child_config_index]
            result = BenchmarkResult(
                config=original,
                fn=anchor_fn,
                perf=perf,
                status=status,
                compile_time=compile_time,
                # A joint trial completes when its last shape completes, not
                # when the provider finishes aggregating the entire batch.
                completed_at=(
                    max(cast("float", result.completed_at) for result in row)
                    if all(result.completed_at is not None for result in row)
                    else time.perf_counter()
                ),
                per_shape=timing_tuple,
                per_shape_statuses=statuses,
            )
            results[config_index] = result
            if self._collect_effective_source_repairs and not math.isfinite(perf):
                measurement_key = materialized_keys[child_config_index]
                originals = self._original_configs_by_materialized_key.setdefault(
                    measurement_key, []
                )
                if original not in originals:
                    originals.append(copy.deepcopy(original))
                self._anchor_fns_by_materialized_key[measurement_key] = anchor_fn
            if math.isfinite(perf):
                self.args.found_valid_config = True
            if record_results:
                self._record_aggregate_result(
                    executed_configs[child_config_index],
                    result,
                    timings=timings,
                )
        return results

    def _collect_child_effective_source_repairs(self) -> None:
        """Promote child source repairs once every shape has a finite timing."""
        for case_index, child in enumerate(self.children):
            for materialized, repair in child.take_effective_source_repairs().items():
                key = _config_key(materialized)
                measurement = self.args.measurements.get(key)
                if measurement is None:
                    continue
                if case_index == 0:
                    self._anchor_fns_by_materialized_key[key] = repair.fn
                timings, previous_perf, statuses = measurement
                repaired_timings = list(timings)
                repaired_statuses = list(statuses)
                repaired_timings[case_index] = repair.perf
                repaired_statuses[case_index] = repair.status
                valid = all(
                    _benchmark_status_succeeded(status)
                    and math.isfinite(timing)
                    and timing > 0
                    for timing, status in zip(
                        repaired_timings, repaired_statuses, strict=True
                    )
                )
                perf = (
                    _aggregate_multi_shape_timings(
                        repaired_timings,
                        aggregation=self.args.aggregation,
                        references=self.args.reference_latencies,
                    )
                    if valid
                    else inf
                )
                self.args.measurements[key] = (
                    tuple(repaired_timings),
                    perf,
                    tuple(repaired_statuses),
                )
                if math.isfinite(previous_perf) or not math.isfinite(perf):
                    continue
                originals = self._original_configs_by_materialized_key.get(key)
                anchor_fn = self._anchor_fns_by_materialized_key.get(key)
                if not originals or anchor_fn is None:
                    continue
                for original in originals:
                    self._effective_source_repairs[original] = BenchmarkResult(
                        config=original,
                        fn=anchor_fn,
                        perf=perf,
                        status="deduplicated",
                        compile_time=None,
                        completed_at=repair.completed_at,
                        per_shape=tuple(repaired_timings),
                        per_shape_statuses=tuple(repaired_statuses),
                    )
                self._original_configs_by_materialized_key.pop(key, None)
                self._anchor_fns_by_materialized_key.pop(key, None)
                self.args.found_valid_config = True

    def _benchmark_child(
        self,
        child: LocalBenchmarkProvider,
        configs: list[Config],
        *,
        desc: str,
        case_index: int,
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        child.renders_one_in_worker = self.renders_one_in_worker
        try:
            return child.benchmark(
                configs,
                desc=desc,
                raise_if_no_viable_config=raise_if_no_viable_config,
            )
        except Exception as error:
            if not self._is_skippable_child_failure(child, error):
                raise
            self.log.debug(
                "Skipping all configs for "
                f"{self.args.name(case_index)} after {type(error).__name__}: {error}"
            )
            return [
                BenchmarkResult(
                    config, _unset_fn, inf, "error", None, time.perf_counter()
                )
                for config in configs
            ]

    @staticmethod
    def _is_skippable_child_failure(
        child: LocalBenchmarkProvider, error: Exception
    ) -> bool:
        if isinstance(error, (BenchmarkWorkerUnkillable, _PrecompileWorkerUnkillable)):
            return False
        if match_unrecoverable_runtime_error(error):
            return False
        if isinstance(error, exc.InvalidConfig):
            return True
        backend = getattr(child.config_spec, "backend", None)
        action = (
            backend.classify_autotune_exception(error) if backend is not None else None
        ) or classify_triton_exception(error)
        return child.settings.autotune_ignore_errors or action == "debug"

    @staticmethod
    def _number_abandoned_batch(
        error: BenchmarkWorkerUnkillable,
        rows: Sequence[Sequence[BenchmarkResult]],
        valid_indices: Sequence[int],
        count: int,
    ) -> None:
        """Give ``error``, which ended the batch of one shape, the numbering
        of the joint batch over ``count`` configs and what that batch read.

        The child numbers the materialized configs, whose positions in the
        joint batch are ``valid_indices``, and its ``batch_results`` are the
        readings of its shape; ``rows`` are the results of the shapes before
        it. A config failed in the joint batch when it failed on a shape, as
        a timeout when it timed out on one, or when it is invalid for the
        anchor shape and was not materialized. No other config has a joint
        reading: the batch did not time every shape.
        """
        materialized = set(valid_indices)
        joint: list[IsolatedBenchmarkTiming] = [
            None if position in materialized else IsolatedBenchmarkFailure("error")
            for position in range(count)
        ]
        shapes = [
            *([_abandoned_batch_reading(result) for result in row] for row in rows),
            error.batch_results,
        ]
        for readings in shapes:
            for position, reading in zip(valid_indices, readings, strict=False):
                if isinstance(reading, IsolatedBenchmarkFailure) and (
                    joint[position] is None or reading.status == "timeout"
                ):
                    joint[position] = reading
        if error.fn_index is not None:
            error.fn_index = valid_indices[error.fn_index]
        error.batch_results = tuple(joint)

    def _record_aggregate_result(
        self,
        config: Config,
        result: BenchmarkResult,
        *,
        timings: Sequence[float] | None = None,
    ) -> None:
        self._autotune_metrics.num_configs_tested += 1
        if result.status == "ok" and math.isfinite(result.perf):
            self._autotune_metrics.num_successful_candidate_measurements += 1
        config_id = self.log.register_config(config)
        if config_id is None:
            return
        self.log.record_autotune_entry(
            AutotuneLogEntry(
                generation=self._autotune_metrics.num_generations,
                status=result.status,
                perf_ms=(
                    _aggregate_values(timings, self.args.aggregation)
                    if timings is not None and math.isfinite(result.perf)
                    else None
                ),
                compile_time=result.compile_time,
                config_id=config_id,
                config=config,
                objective=result.perf,
                objective_unit="ratio" if self.args.relative_to is not None else "ms",
                completed_at=result.completed_at,
            )
        )

    def raw_latency(self, config: Config) -> float:
        materialized = _materialize_multi_shape_config(
            self.config_spec, config, self.args
        )
        measurement = self.args.measurements.get(_config_key(materialized))
        if measurement is None:
            return inf
        timings, _, _ = measurement
        return _aggregate_values(timings, self.args.aggregation)

    def has_valid_measurement(self, config: Config) -> bool:
        return _has_valid_multi_shape_measurement(self.args, self.config_spec, config)

    def log_selected(self, config: Config) -> None:
        materialized = _materialize_multi_shape_config(
            self.config_spec, config, self.args
        )
        summary = _format_selected_multi_shape_measurement(self.args, materialized)
        if summary is not None:
            self.log(summary)

    def _record_rebenchmark_result(self, result: BenchmarkResult) -> None:
        config_id = self.log.register_config(result.config)
        assert config_id is not None
        # The joint objective is valid even when every input reused a
        # timing from this round. Distinguish those rows in the trace.
        reused = result.status == "ok" and set(result.per_shape_statuses) == {
            "deduplicated"
        }
        self.log.record_trace_entry(
            AutotuneLogEntry(
                generation=self._autotune_metrics.num_generations,
                status="deduplicated" if reused else result.status,
                perf_ms=(
                    _aggregate_values(result.per_shape, self.args.aggregation)
                    if math.isfinite(result.perf)
                    else None
                ),
                compile_time=result.compile_time,
                config_id=config_id,
                config=result.config,
                objective=result.perf,
                objective_unit="ratio" if self.args.relative_to is not None else "ms",
                completed_at=result.completed_at,
            ),
            event="rebenchmark",
        )

    def rebenchmark(
        self,
        configs: list[Config],
        previous_timings: list[float],
        *,
        desc: str,
    ) -> list[float]:
        if self.budget_exceeded_fn():
            return list(previous_timings)
        # Each shape needs a new reading of each program. Only the child
        # knows whether two configs produced the same program on its inputs.
        with contextlib.ExitStack() as fresh:
            for child in self.children:
                fresh.enter_context(child.fresh_source_timings())
            results = self._benchmark(
                configs,
                desc=desc,
                record_results=False,
                check_budget=False,
            )
        if self.log.trace_enabled:
            for result in results:
                self._record_rebenchmark_result(result)
        return [result.perf for result in results]
