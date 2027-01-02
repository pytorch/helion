from __future__ import annotations

import abc
import collections
import contextlib
import copy
import dataclasses
import dis
import functools
import hashlib
import inspect
import logging
import math
from math import inf
import os
from pathlib import Path
import re
import statistics
import sys
import time
import types
from typing import TYPE_CHECKING
from typing import Callable
from typing import Literal
from typing import NamedTuple
from typing import ParamSpec
from typing import Protocol
from typing import TypeVar
from typing import cast

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten

from .. import exc
from .._compat import extract_device
from .._compat import get_device_name
from .._process_state import changed_variable
from .._process_state import outside_of_searches
from .._process_state import own_settings
from .._process_state import seeded_random
from .._process_state import settings_here
from ..runtime.config import _config_key
from ..runtime.config import _config_value_key
from ..runtime.config import _copy_config_structure
from ..runtime.config_cache import ConfigCache
from ..runtime.config_cache import ConfigSet
from ..runtime.config_cache import _stored_config
from ..runtime.settings import _env_get_bool
from ..runtime.settings import _env_get_int
from ..runtime.settings import _env_get_optional_int
from ..runtime.structural_policy import StructuralConfig
from ..runtime.structural_policy import StructuralPolicyError
from ..runtime.structural_policy import bound_structural_policy
from ..runtime.structural_policy import require_same_structural_policy
from .accuracy import effective_fp8_accuracy
from .accuracy import keyable_accuracy_check
from .benchmark_prelude import BenchmarkPrelude
from .benchmark_prelude import PreludeSearchFailed
from .benchmark_prelude import active_prelude
from .benchmark_prelude import is_followed_in_sequence
from .benchmark_provider import _COMPILER_SEED_TIMEOUT_RETRY_LIMIT
from .benchmark_provider import CANDIDATE_WINDOW_MS
from .benchmark_provider import BenchmarkProvider
from .benchmark_provider import BenchmarkResult
from .benchmark_provider import IsolatedBenchmarkFailure
from .benchmark_provider import IsolatedBenchmarkTiming
from .benchmark_provider import LocalBenchmarkProvider
from .benchmark_provider import MultiShapeBenchmarkProvider
from .benchmark_provider import _ArgumentsLeftBinding
from .benchmark_provider import _baseline_faults
from .benchmark_provider import _benchmark_status_succeeded
from .benchmark_provider import _clone_args
from .benchmark_provider import _failures_before_unavailable
from .benchmark_provider import _FaultedKernels
from .benchmark_provider import _materialize_multi_shape_config
from .benchmark_provider import _MultiShapeAutotuneArgs
from .benchmark_provider import _outside_of_the_search
from .benchmark_provider import _searching_candidates
from .benchmark_provider import _take_budget_start
from .benchmark_provider import _unset_fn
from .benchmark_worker import BenchmarkWorkerUnkillable
from .benchmarking import _BENCHMARK_CUDAGRAPH_ENV
from .benchmarking import _FINAL_L2_FLUSH_ENV
from .benchmarking import _L2_FLUSH_ENV
from .benchmarking import _TARGET_REGIME_ENV
from .benchmarking import KERNEL_TRACE_TICK_US
from .benchmarking import PER_CALL_FLUSHED_REGIMES
from .benchmarking import SEARCH_REPLAY_BATCH_US
from .benchmarking import MirroredBenchmarkTrace
from .benchmarking import ReplayTimerArgs
from .benchmarking import _cudagraph_unavailable_reason
from .benchmarking import _mirrored_bench_call_layout
from .benchmarking import _resolve_l2_flush_mode
from .benchmarking import clear_jit_fast_path_caches
from .benchmarking import do_bench
from .benchmarking import do_bench_generic
from .benchmarking import final_selection_l2_flush_mode
from .benchmarking import final_selection_regime_named
from .benchmarking import final_selection_second_regime
from .benchmarking import final_selection_target_regime
from .benchmarking import graph_replay_reads
from .benchmarking import host_staging_copies
from .benchmarking import interleaved_bench
from .benchmarking import kernel_timer_available
from .benchmarking import l2_flush_sweep
from .benchmarking import launch_count
from .benchmarking import mirrored_bench_generic
from .benchmarking import positive_central_mean
from .benchmarking import replay_batch_tick
from .benchmarking import untraced_regime
from .compiler_refinement import MAX_REFINEMENT_TRIALS
from .compiler_refinement import compiler_refinement_candidates
from .compiler_refinement import compiler_refinement_policy
from .compiler_refinement import same_refinement_value
from .effort_profile import get_effort_profile
from .handoff import _active_handoff
from .handoff import _HandoffStop
from .handoff import _observe_handoff
from .handoff import _refresh_handoff
from .input_banks import InputBankError
from .input_banks import InputBankMemoryError
from .kernel_args import _alias
from .kernel_args import _clone_restore_pairs
from .kernel_args import _map_tensor_leaves
from .logger import AutotuneLogEntry
from .logger import AutotuningLogger
from .logger import capture_output
from .logger import log_candidate_compile_failure
from .metrics import AutotuneMetrics
from .metrics import KernelMetadata
from .metrics import _run_post_autotune_hooks
from .precompile_future import PrecompileFuture as PrecompileFuture
from .search_space_logger import canonical_config_id
from .speculative_questions import answer_in_waves
from helion._dist_utils import all_gather_object
from helion._dist_utils import is_master_rank
from helion._dist_utils import sync_object

if TYPE_CHECKING:
    from collections.abc import Hashable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import MutableMapping
    from collections.abc import MutableSet
    from collections.abc import Sequence
    from typing_extensions import Self

    from .._compiler.backend import Backend
    from .._process_state import Saved
    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from ..runtime.settings import Settings
    from ..runtime.structural_policy import StructuralPolicy
    from . import ConfigSpec
    from .config_generation import ConfigGeneration
    from .config_generation import FlatConfig
    from .local_cache import SavedBestConfig
    from .search_space_logger import SearchSpaceTracker
    from helion.autotuner.effort_profile import AutotuneEffortProfile
    from helion.autotuner.effort_profile import FinalSelectionConfig

_T = TypeVar("_T")

_P = ParamSpec("_P")


class _RetryWithoutPrivateCopies(Exception):
    """Discard a finalist phase's readings after its optional copies ran out."""


def _retry_without_private_copies(fn: Callable[_P, _T]) -> Callable[_P, _T]:
    @functools.wraps(fn)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return fn(*args, **kwargs)
        except _RetryWithoutPrivateCopies:
            pass
        # The worker was reaped and copies disabled. Starting the phase over
        # discards every earlier reading, including mirrored sweep positions.
        return fn(*args, **kwargs)

    return wrapped


@functools.cache
def _warn_dataset_without_log(log: AutotuningLogger) -> None:
    """Warn (once) that ``autotune_log_details`` needs ``autotune_log`` (the base path
    the ``.meta.jsonl`` sits next to) or nothing is collected. Cached so the
    warning fires once per logger instead of once per config."""
    log.warning(
        "HELION_AUTOTUNE_LOG_DETAILS is set but HELION_AUTOTUNE_LOG is not; no "
        "autotune dataset will be collected. Set HELION_AUTOTUNE_LOG to a base "
        "path to enable collection."
    )


# Use the standard do_bench effort for confirmation instead of the adaptive
# rebenchmark repeat, which can amplify a single optimistic subprocess timing.
_SUSPICIOUS_REBENCHMARK_WARMUP = 25
_SUSPICIOUS_REBENCHMARK_REP = 100
# A finalist timing is only "suspiciously fast" when it undercuts the search
# time by more than the batched flushed-graph timer resolves (~0.3 us on B200):
# confirming costs a fresh worker process per finalist.
_SUSPICIOUS_REBENCHMARK_MIN_DELTA_MS = 0.001
_FINAL_REBENCHMARK_TOP_K_ENV = "HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K"
# A backend may verify more finalists (``Backend.final_rebenchmark_top_k``).
_FINAL_REBENCHMARK_TOP_K_DEFAULT = 8
_FINAL_REBENCHMARK_TARGET_MS_ENV = "HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS"
_FINAL_REBENCHMARK_TARGET_MS_DEFAULT = 5000.0
_FINAL_REBENCHMARK_TARGET_MS_MAX = 60000.0
_FINAL_REBENCHMARK_ISOLATED_ENV = "HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED"
_FINAL_REBENCHMARK_PINNED_TOLERANCE_ENV = (
    "HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE"
)
_FINAL_REBENCHMARK_PINNED_TOLERANCE_DEFAULT = 0.0
# The single-pass final verification re-times only the shortlist entries the
# search measured within this factor of its best reading: a finalist 1.5x
# slower by the search's own (median, L2-flushed) timing cannot overturn the
# ranking, and every isolated steady window costs seconds (the target window
# plus a worker round trip). The clock regimes a search spans (boost vs. the
# sustained power-limited clock) move a reading by 10-15%, well inside the
# margin; ``inf`` keeps the whole ``top_k``.
_FINAL_REBENCHMARK_MAX_SPREAD_ENV = "HELION_AUTOTUNE_FINAL_REBENCHMARK_MAX_SPREAD"
_FINAL_REBENCHMARK_MAX_SPREAD_DEFAULT = 1.5
# Among the finalists the final verification cannot tell apart (within this
# fraction of the fastest one's steady reading) the backend's preference
# decides (``Backend.finalist_preference``): what a config costs or saves
# outside the kernel's own isolated timing, such as the dependent launch a
# CuTe kernel's successor overlaps with its tail.  The final selection's
# alternating steady windows read identical configs ~0.3-0.5% apart.
_FINAL_SELECTION_PREFERENCE_TOLERANCE_ENV = (
    "HELION_AUTOTUNE_FINAL_SELECTION_PREFERENCE_TOLERANCE"
)
# For a kernel another kernel of its sequence runs right behind
# (``benchmark_prelude.followed_in_sequence``), the band is at least
# ``_FOLLOWED_RELEASE_BAND_TICKS`` ticks of the trace clock
# (``_followed_band``): the release costs the kernel one or two ticks of its
# own reading and saves its successor 0.3-2 us of launch gap (a median 0.37
# us over the 51 G02 train points whose second kernel launches as a
# dependent).  At 1.5 ticks the twin of sum_00305945ce46_fb7c5a2a's first
# kernel (2 ticks behind, GB300) stayed out and the graph read 4.16 us
# against 3.42-3.44 with it.
_FINAL_SELECTION_PREFERENCE_TOLERANCE_DEFAULT = 0.005
_FOLLOWED_RELEASE_BAND_TICKS = 3.0
_REBENCHMARK_TARGET_MS_DEFAULT = 200.0
_REBENCHMARK_INTERLEAVED_REPEAT_MAX = 20_000
# A search that times bank cycles re-times a member in this many windows of
# the candidates' own length (``CANDIDATE_WINDOW_MS``) instead of one window
# of the target above (``PopulationBasedSearch._bank_cycle_retimings``). A
# bank cycle is a burst of back-to-back launches, and what a burst reads
# depends on how long the device has been running it: a power-limited GPU
# leaves its fast state some tens of milliseconds into a burst, so a longer
# window reads another device state than the candidates' windows it is
# compared with, and the candidates' window has no margin to that state. The
# second sweep runs in reverse order, so a member's two windows are taken at
# different places of the two sweeps (but for the middle one of an odd
# number): what a place in a sweep does to a window reaches one of a member's
# two windows and not both. A single window still reads high now and then,
# which is what the median of three readings is for. What was measured, on a
# B200, is in docs/deployment_autotuning.md ("Rotating benchmark inputs").
_BANK_CYCLE_RETIMING_ROUNDS = 2
# A sweep of bank-cycle re-timings whose windows sit this far, as a median
# over its members, from the readings they repeat is logged: the windows of
# one search are meant to read one device state.
_BANK_CYCLE_RETIMING_SHIFT_LOGGED = 0.02
# A member's two re-timing windows that sit further apart than this, as a
# share of the lower one, are counted in the sweep's debug line: the median
# of a sweep's shifts does not see a single window that sits apart.
_BANK_CYCLE_RETIMING_WINDOWS_APART = 0.01
# Rested burst tie-break for power-capped sustained ties in rotating-bank
# searches (``_input_bank_count > 1``, ``regime_label == "off"``, no second L2
# regime). Under a device power cap, two finalists with equal energy per call
# tie within ``tie_tolerance`` in 500+500 ms steady windows while one runs
# several percent faster at unthrottled boost clocks (for example a 3.79-wave
# 256x256 tile vs a 1.89-wave 512x256 tile on GB300 4096x4608x3584: tied
# 81.17 vs 80.66 us sustained while 256x256 wins 69.29 vs 70.87 us burst).
# Sleeping before each short burst window lets the power limiter recover to
# boost clocks before taking the burst reading.
_BURST_TIEBREAK_IDLE_S = 0.25
_BURST_TIEBREAK_WARMUP_MS = 0
_BURST_TIEBREAK_REP_MS = 5
# The only env override of the harness-grade final selection (full effort):
# the number of steady-window rounds, for A/B runs against the profile.
# HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0 restores the single-pass final
# verification (and its HELION_AUTOTUNE_FINAL_REBENCHMARK_* knobs).
_FINAL_SELECTION_ROUNDS_ENV = "HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS"
# The search phase never gives up more than this share of a wall-clock budget
# to the final selection: the selection only re-times configs the search
# found, so a small budget must stay mostly search; the phase is then sized
# to whatever is left when it starts (``FinalSelectionConfig.fit_to_seconds``).
_FINAL_SELECTION_RESERVE_FRACTION = 0.25
# Where a backend cuts the final selection's shortlist of pinned compiler
# seeds by the search's readings (``Backend.final_selection_seed_spread``),
# this many of them, the best the search read, are shortlisted whatever they
# read: the best pinned seed keeps its place in the rounds, and the screen
# keeps a few seeds to pick it from when every seed reads behind a config
# the search found (``PopulationBasedSearch._shortlisted_pinned``).
_FINAL_SELECTION_SEED_FLOOR = 4
# Under a wall-clock budget the initial population spends at most this share
# of what its first config leaves of the search phase (the budget minus the
# final-selection reserve) before it is cut to the configs attempted so far, so
# the search generations that refine the population's best keep at least as much
# time as the rest of it took (see
# ``PopulationBasedSearch._initial_population_budget``).
_INITIAL_POPULATION_BUDGET_FRACTION = 0.5
# Single-pass verification knobs the final selection does not read.
_FINAL_SELECTION_IGNORED_ENVS = (
    _FINAL_REBENCHMARK_TARGET_MS_ENV,
    _FINAL_REBENCHMARK_ISOLATED_ENV,
    _FINAL_REBENCHMARK_MAX_SPREAD_ENV,
)
_final_selection_ignored_envs_warned = False
# The final selection's kernel-timer fallback is said once per process.
_kernel_timer_fallback_warned = False
_CUTE_FLASH_CONFIG_GENERATION_POLICY_VERSION = 8


def _worker_replays_stand_in_for_the_trace() -> bool:
    """Whether a short kernel's search whose benchmark worker cannot trace
    reads its candidates from batched graph replays in that worker
    (``PopulationBasedSearch._settle_on_graph_replays``) instead of keeping
    the CUDA events: on ROCm. Its build has no trace timer
    (``kernel_timer_available``), and its timers cannot rank short kernels:
    on MI350 (ROCm 7.0.2) an event pair around one flushed launch reads a
    floor of about 6.5 us for every vector_add config of 2-3.7 us (as the
    benchmark harness's graph timer reads them), and roctracer's kernel
    durations read 4.9-5.3 us for all of them, so dozens of configs tie
    and the search picks among them at random. Batched replays rank them
    as the harness does. On an NVIDIA build a worker without a trace (one
    that another tool's profiler holds) keeps the events, as before."""
    return torch.version.hip is not None


class _HasDeviceAndProcessGroupName(Protocol):
    device: torch.device
    process_group_name: str | None


class _AutotunableKernel(Protocol):
    @property
    def config_spec(self) -> ConfigSpec: ...

    @property
    def settings(self) -> Settings: ...

    @property  # pyrefly: ignore[bad-return]
    def env(self) -> _HasDeviceAndProcessGroupName: ...

    @property
    def configs(self) -> Sequence[Config]: ...

    def compile_config(
        self,
        config: Config | dict[str, object] | None = None,
        *,
        allow_print: bool = True,
    ) -> Callable[..., object]:
        """Compile a kernel for the given config, used for accuracy checking."""
        ...

    def bench_compile_config(
        self,
        config: Config | dict[str, object] | None = None,
        *,
        allow_print: bool = True,
    ) -> Callable[..., object]:
        """Compile a kernel for the given config, used for benchmarking.

        By default this is the same as compile_config. Override to return
        a different callable for benchmarking, e.g. a fused kernel that
        includes prologue/epilogue code from Inductor.
        """
        ...

    def run_ref_beside_config(self, args: Sequence[object], config: Config) -> object:
        """What the kernel's own Python gives for ``args``, run eagerly."""
        ...

    def format_kernel_decorator(self, config: Config, settings: Settings) -> str: ...

    def get_cached_path(self, config: Config | None = None) -> str | None: ...

    def to_code(
        self,
        config: Config | dict[str, object] | None = None,
        *,
        emit_repro_caller: bool = False,
        output_origin_lines: bool | None = None,
    ) -> str | None:
        """Return source for the selected backend, or None if unavailable."""
        ...

    def to_triton_code(
        self,
        config: Config | dict[str, object] | None = None,
        *,
        emit_repro_caller: bool = False,
        output_origin_lines: bool | None = None,
    ) -> str | None: ...

    def maybe_log_repro(
        self,
        log_func: Callable[[str], None],
        args: Sequence[object],
        config: Config | None = None,
    ) -> None: ...

    def extra_cache_key(self) -> str:
        """Return extra data folded into the disk-cache key.

        Implementations should return ``""`` to leave the cache key
        unchanged, or a non-empty string to differentiate cache entries
        for the same kernel source and args.
        """
        ...

    def supports_subprocess_benchmark(self) -> bool:
        """Whether autotuning may benchmark compiled configs in a subprocess."""
        ...

    def is_cacheable(self) -> bool:
        """Whether this kernel supports the autotuning disk cache."""
        ...

    def written_arg_indices(self, args: Sequence[object]) -> frozenset[int]:
        """The positions among the flattened ``args`` that a run of any config may
        write, as far as the kernel's code tells: an external kernel's says
        nothing."""
        return frozenset()

    def possibly_written_arg_indices(self, args: Sequence[object]) -> frozenset[int]:
        """All of the positions that such a run may write. Every one if the code does
        not tell."""
        return frozenset(range(len(tree_flatten(args)[0])))

    @property
    def takes_other_tensor_objects(self) -> bool:
        """Whether a run may get other tensor objects on the memory of the caller's. Not
        an external kernel, which may need those themselves."""
        return False

    @property
    def takes_launcher(self) -> bool:
        """Whether a compiled config takes the ``_launcher`` that its launches go
        through, as the code that Helion generates does. Not an external kernel's."""
        return True

    @property
    def reaches_past_its_arguments(self) -> bool:
        """Whether a launch may wait for another rank's, or write memory that no
        argument holds, as far as the kernel's code tells: an external kernel's says
        nothing."""
        return False

    @property
    def takes_other_floats(self) -> bool:
        """Whether a run on the call's inputs with other floats in them only computes
        other values: it reaches the same memory, ends, and draws no random numbers. Not
        an external kernel, whose code does not tell."""
        return False


# A code object's text in a key: as Python prints it (with its address, its
# file and its first line), or as a key that outlives the process writes it
# (``_code_text``).
_CODE_OBJECT_RE = re.compile(r"<code object .+?(?:, line \d+|, sha256 [0-9a-f]{64})>")


def _code_constant(value: object) -> object:
    """A constant of a code object as ``_code_digest`` reads it: a code object
    of a nested function by its digest, a tuple and a frozenset by their
    items (a frozenset's sorted: strings hash anew in each process, and so
    does the order of a set of them), any other constant by its type and
    its repr."""
    kind = type(value)
    if kind is types.CodeType:
        return "code", _code_digest(cast("types.CodeType", value))
    if kind is tuple:
        items = cast("tuple[object, ...]", value)
        return "tuple", tuple(_code_constant(item) for item in items)
    if kind is frozenset:
        members = cast("frozenset[object]", value)
        return "frozenset", tuple(
            sorted((_code_constant(item) for item in members), key=repr)
        )
    return kind.__qualname__, repr(value)


def _code_digest(code: types.CodeType) -> str:
    """SHA-256 of a code object as it compares, without its place in a file.

    Code objects compare by their contents and by where they stand (their
    first line and line table; not their file's name). The digest reads the
    contents: the code's name, argument counts and flags, bytecode
    (``co_code``, without the running interpreter's specializations),
    constants, the global and attribute names it reads, the names of its
    variables (a keyword argument binds by its parameter's name) and its
    exception table. So a function has one digest in every process and at
    every line of every file, and a function that computes something else
    has another.
    """
    exception_table = b""
    if sys.version_info >= (3, 11):
        exception_table = code.co_exceptiontable
    identity = (
        code.co_name,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        code.co_code,
        tuple(_code_constant(value) for value in code.co_consts),
        code.co_names,
        code.co_varnames,
        code.co_cellvars,
        code.co_freevars,
        exception_table,
    )
    return hashlib.sha256(
        repr(identity).encode("utf-8", "backslashreplace")
    ).hexdigest()


def _code_text(code: types.CodeType) -> str:
    """A code object as a key that outlives the process prints it: its name
    and ``_code_digest``, where its repr has its address."""
    return f"<code object {code.co_name}, sha256 {_code_digest(code)}>"


def normalize_autotune_seed_configs(
    settings: Settings,
    *,
    structural_policy: StructuralPolicy
    | Callable[[], StructuralPolicy | None]
    | None = None,
) -> tuple[Config, ...]:
    """Return user-provided autotune seed configs from settings as concrete Configs."""
    from .._compiler.backend_registry import get_backend
    from ..runtime.config import Config

    seed_configs = settings.autotune_seed_configs
    if seed_configs is None:
        return ()
    if isinstance(seed_configs, StructuralConfig):
        seed_configs = (seed_configs,)
    if isinstance(seed_configs, Config):
        return (seed_configs,)
    if isinstance(seed_configs, dict):
        return (Config.from_dict(seed_configs),)
    result = []
    policy_type = get_backend(settings.backend).structural_policy_type()
    for seed_config in seed_configs:
        if isinstance(seed_config, StructuralConfig):
            # Legacy search-policy inspection can run before binding. Only a
            # new envelope needs the captured bound's policy, so resolve lazily.
            policy = (
                structural_policy()
                if callable(structural_policy)
                else structural_policy
            )
            require_same_structural_policy(
                seed_config.policy,
                (policy or policy_type.from_settings(settings))
                if policy_type is not None
                else None,
                context="Late autotune seed envelope",
            )
            result.append(seed_config.config)
        else:
            result.append(
                Config.from_dict(seed_config)
                if isinstance(seed_config, dict)
                else seed_config
            )
    return tuple(result)


def _file_sha256(filename: str | None) -> str | None:
    if filename is None:
        return None
    try:
        return hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    except OSError:
        return None


class _UncacheablePythonFunctionPolicy(TypeError):
    pass


def _global_reads(code: types.CodeType) -> Iterable[str]:
    # inspect.getclosurevars misses globals used only by a nested function
    # or generator. co_names alone also includes attribute names.
    for instruction in dis.get_instructions(code):
        if instruction.opname in (
            "LOAD_GLOBAL",
            "LOAD_NAME",
            "LOAD_FROM_DICT_OR_GLOBALS",
        ):
            yield instruction.argval
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _global_reads(const)


def _python_global_cache_policy(value: object, seen: set[int]) -> object:
    if inspect.isfunction(value):
        policy = _python_function_cache_policy_impl(value, seen)
        if policy is None:
            raise _UncacheablePythonFunctionPolicy(
                f"cannot fingerprint Python helper {value.__qualname__}"
            )
        return policy
    if inspect.ismodule(value):
        # torch.__version__ can be a TorchVersion, a subclass of str.
        version = getattr(value, "__version__", None)
        return {
            "kind": "module",
            "name": value.__name__,
            "version": str.__str__(version) if isinstance(version, str) else version,
            "file_sha256": _file_sha256(getattr(value, "__file__", None)),
        }
    if inspect.isbuiltin(value):
        if value.__self__ is not None and not inspect.ismodule(value.__self__):
            # A bound builtin (e.g. a set's __contains__) also reads the
            # object it belongs to. Its qualified name omits that object.
            raise _UncacheablePythonFunctionPolicy
        return {
            "kind": "builtin",
            "module": value.__module__,
            "qualname": value.__qualname__,
        }
    return value


def _python_function_cache_policy_impl(
    callback: object, seen: set[int]
) -> dict[str, object] | None:
    if not inspect.isfunction(callback):
        return None
    identity = {
        "module": callback.__module__,
        "qualname": callback.__qualname__,
    }
    if id(callback) in seen:
        return {**identity, "recursive_reference": True}
    source_file = inspect.getsourcefile(callback)
    if source_file is None:
        return None
    seen.add(id(callback))
    try:
        module_sha256 = _file_sha256(source_file)
        code_sha256 = _code_digest(callback.__code__)
        closure = tuple(cell.cell_contents for cell in (callback.__closure__ or ()))
        names = set(_global_reads(callback.__code__))
        globals_read = {name for name in names if name in callback.__globals__}
        builtins_read = {
            name for name in names - globals_read if name in callback.__builtins__
        }
    except (OSError, TypeError, ValueError):
        return None
    return {
        **identity,
        "module_sha256": module_sha256,
        "code_sha256": code_sha256,
        "defaults": callback.__defaults__,
        "kwdefaults": callback.__kwdefaults__,
        "closure": closure,
        "globals": {
            name: _python_global_cache_policy(callback.__globals__[name], seen)
            for name in sorted(globals_read)
        },
        "builtins": {
            name: _python_global_cache_policy(callback.__builtins__[name], seen)
            for name in sorted(builtins_read)
        },
        "unbound": tuple(sorted(names - globals_read - builtins_read)),
    }


def _python_function_cache_policy(callback: object) -> dict[str, object] | None:
    """Fingerprint a Python function and the runtime globals it reads."""
    try:
        return _python_function_cache_policy_impl(callback, set())
    except _UncacheablePythonFunctionPolicy:
        return None


def _autotune_search_acf_cache_policy(paths: Sequence[str]) -> tuple[object, ...]:
    return tuple({"path": path, "sha256": _file_sha256(path)} for path in paths)


def _normalize_spec_key_str(s: str) -> str:
    """Normalize a specialization_key string for cache comparison.

    Applied to both the text that put() stores and the text of the live key
    (``CacheKeyBase.field_text``), so the two sides can only differ where
    this function differs. Replaces code objects, as Python prints them and
    as that text writes them, with a stable '<code>' sentinel, allowing
    FROM_BEST_AVAILABLE to match function arguments based on their closure
    values only, ignoring code object identity.
    """
    return _CODE_OBJECT_RE.sub("<code>", s)


class BaseAutotuner(abc.ABC):
    """
    Abstract base class for all autotuners and classes that wrap autotuners, like caching.
    """

    @abc.abstractmethod
    def autotune(self, *, skip_cache: bool = False) -> Config:
        raise NotImplementedError


class BaseSearch(BaseAutotuner):
    """
    Base class for search algorithms. This class defines the interface and utilities for all
    search algorithms.

    Attributes:
        kernel: The kernel to be tuned (any ``_AutotunableKernel``).
        settings: The settings associated with the kernel.
        config_spec: The configuration specification for the kernel.
        args: The arguments to be passed to the kernel.
        counters: A counter to track various metrics during the search.
    """

    # Set by an actual unversioned AOT cache, including when it wraps an
    # already constructed search. Such a search may only price deployable slots.
    _requires_unversioned_aot_export: bool = False
    # The global RNG's state before ``_prepare`` seeded it, until the search
    # puts it back (``_restore_caller_random_state``).
    _caller_random_state: Saved | None = None
    # Snapshot the timing policy for all queued measurements in this search.
    _input_bank_count: int = 1
    # The prelude this search's candidates are timed behind, read when the
    # search is made (``benchmark_prelude.timed_behind``); None: alone. Such
    # a search takes every reading in its benchmark worker, as one that
    # reads its candidates from the trace does.
    _benchmark_prelude: BenchmarkPrelude | None = None
    # Whether another kernel of the sequence runs right behind this search's
    # kernel (``benchmark_prelude.followed_in_sequence``), read when the
    # search is made: the final verification (``final_rebenchmark_best``)
    # times the releasing twin of such a kernel's fastest finalist (where
    # the twin is another config than the finalist) and
    # breaks ties by the backend's preference down to the trace clock's
    # resolution. A search that does not end in that verification
    # (HeuristicSearch) holds the mark and reads it nowhere, which is why
    # such a kernel keeps LFBOTreeSearch where its backend's default search
    # is HeuristicSearch (``CuteBackend.default_autotuner``).
    _followed_in_sequence: bool = False
    # Whether a search that takes ``finishing_rounds`` runs the rounds it is
    # given (the searches that end in ``_finalize`` do). One that takes the
    # argument and runs none (HeuristicSearch) is not a backend's default
    # search for a kernel that asks for some, which keeps LFBOTreeSearch
    # (``default_autotuner_fn``).
    runs_finishing_rounds: bool = True
    # The config the search timed the returned kernel under, where it returns
    # a simpler config of that kernel (``_simplified_selected_config``): the
    # trace's trial rows are keyed by this one.
    _selected_config_measured_as: Config | None = None
    # Whether the search returns a simpler config of its selection where it
    # knows one. Off for a search whose config only seeds another search
    # (the LLM stage of the LLM-seeded hybrid): the renders that find the
    # simpler config would be spent on a config the next stage times again.
    _simplifies_selected_config: bool = True
    _faulted: _FaultedKernels | None = None
    # Only AOT collection with a filter needs the proposal
    # that produced each winner, for revalidation during measurement.
    _aot_filter_inputs: ConfigCache[ConfigSet] | None = None
    args: Sequence[object] = ()

    @classmethod
    def takes(cls, bound_kernel: BoundKernel, args: Sequence[object]) -> bool:
        """Whether the search can tune ``bound_kernel`` for ``args``. Where it cannot
        (LoopSearch: a kernel of one loop, or several inputs at once), a kernel whose
        backend or ``HELION_AUTOTUNER`` names it has the next default."""
        return True

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        benchmark_provider_cls: Callable[
            ..., BenchmarkProvider
        ] = LocalBenchmarkProvider,
    ) -> None:
        """
        Initialize the BaseSearch object.

        Args:
            kernel: The kernel to be tuned.
            args: The arguments to be passed to the kernel.
        """
        super().__init__()
        self.kernel = kernel
        self.settings = kernel.settings
        self._input_bank_count = self.settings.autotune_benchmark_input_banks
        self._benchmark_prelude = active_prelude()
        self._followed_in_sequence = is_followed_in_sequence()
        if isinstance(self.settings.autotune_config_overrides, StructuralConfig):
            raise StructuralPolicyError(
                "Policy-bearing autotune overrides must be supplied before "
                "creating a new Kernel; late overrides must be an ordinary "
                "dictionary for the already selected config schema."
            )
        self.config_spec: ConfigSpec = kernel.config_spec
        if not self.config_spec.backend.supports_precompile():
            # Backend.autotune() does this too, but a search can also be
            # constructed directly on a bound kernel.
            from .._compiler.backend import autotune_precompile_mode

            self.settings.autotune_precompile = autotune_precompile_mode(
                self.config_spec.backend, self.settings.autotune_precompile
            )
        from ..runtime.kernel import BoundKernel

        # Direct search construction bypasses BoundKernel.autotune(), which
        # normally fills evaluated defaults. Workers reload generated source
        # without nonportable defaults, so ship the complete argument list.
        # Multi-shape cases are already normalized; retain their carrier so
        # provider selection and aggregate measurements still see every case.
        if isinstance(kernel, BoundKernel) and not isinstance(
            args, _MultiShapeAutotuneArgs
        ):
            args = kernel.kernel.normalize_args(*args)
        self.args = args
        self.log = AutotuningLogger(self.settings)
        self.best_perf_so_far = inf
        self._benchmark_provider_cls = benchmark_provider_cls
        self._prepared = False
        self._skip_cache = False
        self._autotune_budget_start: float | None = None
        self._benchmarked_members: MutableMapping[Config, PopulationMember] = (
            ConfigCache()
        )
        self._pinned_finalist_configs = ConfigSet()
        self._pinned_finalist_members: MutableMapping[Config, PopulationMember] = (
            ConfigCache()
        )
        # Configs excluded from fallback after an unkillable worker: the
        # kernel that may have hung and earlier conclusive selection failures.
        self._fallback_excluded_configs = ConfigSet()
        self._search_space_tracker: SearchSpaceTracker | None = None
        self._uncacheable_search_policy_nonce: str | None = None
        self._search_policy_cacheable = benchmark_provider_cls is LocalBenchmarkProvider

    def _algorithm_cache_policy(self) -> dict[str, object] | None:
        """Return explicit behavior-affecting state for a built-in search."""
        return None

    def _final_rebenchmark_cache_policy(self) -> dict[str, object]:
        return {"enabled": False}

    def cache_policy(self) -> dict[str, object] | None:
        """Return the effective search policy used by CuTe-flash cache keys.

        Unknown search subclasses, benchmark providers and arbitrary callbacks
        fail closed: callers give them a one-shot cache key instead of risking
        reuse across different candidate sets, validation or benchmark objectives.
        """
        from . import search_algorithms

        if (
            type(self) not in search_algorithms.values()
            or self._benchmark_provider_cls is not LocalBenchmarkProvider
        ):
            return None
        algorithm = self._algorithm_cache_policy()
        settings = self.settings
        baseline_fn_policy = (
            None
            if settings.autotune_baseline_fn is None
            else _python_function_cache_policy(settings.autotune_baseline_fn)
        )
        accuracy_check = keyable_accuracy_check(settings)
        if (
            algorithm is None
            or any(
                callback is not None
                for callback in (
                    settings.autotune_config_filter,
                    settings.autotune_benchmark_fn,
                )
            )
            # Of accuracy checks only Helion's own can be keyed: an arbitrary
            # callback cannot be fingerprinted safely.
            or (
                settings.autotune_baseline_accuracy_check_fn is not None
                and accuracy_check is None
            )
            or (
                settings.autotune_baseline_fn is not None and baseline_fn_policy is None
            )
        ):
            return None

        if self.config_spec.cute_flash_search_enabled:
            algorithm = {
                **algorithm,
                "cute_flash_config_generation_policy_version": (
                    _CUTE_FLASH_CONFIG_GENERATION_POLICY_VERSION
                ),
            }

        return {
            "schema": "cute_flash_search_policy_v3",
            "search_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "algorithm": algorithm,
            "settings": {
                **(
                    {"autotune_benchmark_input_banks": self._input_bank_count}
                    if self._input_bank_count > 1
                    else {}
                ),
                "autotune_effort": settings.autotune_effort,
                "autotune_budget_seconds": settings.autotune_budget_seconds,
                "autotune_config_overrides": settings.autotune_config_overrides,
                "autotune_seed_configs": normalize_autotune_seed_configs(
                    settings,
                    structural_policy=lambda: bound_structural_policy(
                        self.kernel, captured=True
                    ),
                ),
                "compiler_seed_configs": tuple(self.config_spec.compiler_seed_configs),
                "compiler_seed_timeout_retry_repetitions": (
                    self.config_spec.compiler_seed_timeout_retry_repetitions
                ),
                "compiler_seed_timeout_retry_limit_per_source": (
                    _COMPILER_SEED_TIMEOUT_RETRY_LIMIT
                ),
                "config_value_priors_version": getattr(
                    self.config_spec.backend, "config_value_priors_version", None
                ),
                "autotune_force_persistent": settings.autotune_force_persistent,
                "disable_autotuner_heuristics": settings.disable_autotuner_heuristics,
                "autotune_accuracy_check": settings.autotune_accuracy_check,
                "autotune_baseline_fn": baseline_fn_policy,
                # What the default check accepts, or the AccuracyCheck that
                # replaces it.
                **(
                    {
                        "autotune_baseline_atol": settings.autotune_baseline_atol,
                        "autotune_baseline_rtol": settings.autotune_baseline_rtol,
                        "autotune_fp8_accuracy": effective_fp8_accuracy(settings),
                    }
                    if accuracy_check is None
                    else {
                        "autotune_baseline_accuracy_check_fn": (
                            accuracy_check.cache_policy()
                        )
                    }
                ),
                "autotune_adaptive_timeout": settings.autotune_adaptive_timeout,
                "autotune_compile_timeout": settings.autotune_compile_timeout,
                "autotune_benchmark_subprocess": (
                    settings.autotune_benchmark_subprocess
                ),
                "autotune_benchmark_timeout": settings.autotune_benchmark_timeout,
                # Whether candidates are rendered in forked workers (a backend
                # without a precompile pool keeping the fork mode) is not in
                # the key. It was left out as changing no result; rendering
                # ahead in workers can change how far a search with a budget
                # gets, and on a kernel without static shapes the source a
                # search times (KNOWN_GAPS.md,
                # to-code-specializes-sizes-for-later-configs). The key stays
                # as it is, so the entries stored under it keep loading.
                "autotune_precompile": (
                    settings.autotune_precompile
                    if self.config_spec.backend.supports_precompile()
                    else None
                ),
                # The number of precompile processes or render workers is not
                # in the key either. It can change how far a search with a
                # budget gets, and for render workers the timed source of
                # such a kernel: a worker renders from the parent's state at
                # its fork, so how many start ahead of the parent's own
                # renders matters. The entry stays (as None) so existing
                # keys hold.
                "autotune_precompile_jobs": None,
                "autotune_ignore_errors": settings.autotune_ignore_errors,
                "autotune_best_of_k": settings.autotune_best_of_k,
                "autotune_with_torch_compile_fusion": (
                    settings.autotune_with_torch_compile_fusion
                ),
                "autotune_rebenchmark_threshold": (
                    settings.get_rebenchmark_threshold()
                ),
                "autotune_suspicious_rebenchmark_ratio": (
                    settings.get_suspicious_rebenchmark_ratio()
                ),
                "autotune_best_available_max_configs": (
                    settings.autotune_best_available_max_configs
                ),
                "autotune_best_available_max_cache_scan": (
                    settings.autotune_best_available_max_cache_scan
                ),
                "autotune_search_acf": _autotune_search_acf_cache_policy(
                    settings.autotune_search_acf
                ),
            },
            "final_rebenchmark": self._final_rebenchmark_cache_policy(),
        }

    @property
    def performance_unit(self) -> Literal["ms", "ratio"]:
        args = getattr(self, "args", ())
        if isinstance(args, _MultiShapeAutotuneArgs) and args.relative_to is not None:
            return "ratio"
        return "ms"

    @property
    def performance_suffix(self) -> str:
        return "x" if self.performance_unit == "ratio" else "ms"

    def format_performance(self, value: float) -> str:
        return f"{value:.4f}{self.performance_suffix}"

    def _prepare(self) -> None:
        """Some initialization deferred until autotuning actually runs.

        This is called at the start of autotune() so that cache hits skip it.
        """
        if self._prepared:
            self.benchmark_provider.settings = self.settings
            if self._caller_random_state is None:
                # Prepared before, with the caller's stream put back since (a second
                # ``autotune`` of this search): seeded again, so a search draws its
                # seed's stream whatever ran on it before.
                self._seed_random()
            return
        if active_prelude() is not self._benchmark_prelude or (
            self._benchmark_prelude is not None
            and self._benchmark_provider_cls is not LocalBenchmarkProvider
        ):
            # The provider made below reads the block it is made in, and
            # only the built-in one runs a prelude: a search that took the
            # prelude for its cache key and its re-timings must not time
            # alone, nor the other way round.
            raise exc.InvalidAPIUsage(
                "a search runs inside the benchmark_prelude.timed_behind block "
                "it was made in (or outside any, as it was made), on the "
                "built-in benchmark provider"
            )
        if (
            self.settings.megakernel_timeline is not None
            and self.config_spec.offers_megakernel
        ):
            # Stamps change a megakernel's timings. (A cache hit returns before
            # the search, so a tuned config is still used.)
            raise exc.AutotuningDisallowedInEnvironment(
                "while megakernel_timeline is set"
            )
        self._autotune_budget_start = _take_budget_start()
        self._budget_exceeded_logged = ()
        self._seed_random()
        budget = self.settings.autotune_budget_seconds
        if budget is not None:
            self.log(f"Autotune budget: {budget}s")
        kernel_obj = getattr(self.kernel, "kernel", None)
        kernel_source = ""
        if kernel_obj is not None:
            try:
                kernel_source = kernel_obj.kernel_source()
            except OSError:
                self.log.debug("Failed to read Helion kernel source", exc_info=True)
        kernel_name = getattr(kernel_obj, "name", "")
        if isinstance(self.args, _MultiShapeAutotuneArgs):
            case_tensors = []
            for _, case_args in self.args.cases:
                leaves, _ = tree_flatten(case_args)
                case_tensors.append(
                    [value for value in leaves if isinstance(value, torch.Tensor)]
                )
            input_shapes = str(
                [
                    [tuple(tensor.shape) for tensor in tensors]
                    for tensors in case_tensors
                ]
            )
            dtypes = str(
                [[str(tensor.dtype) for tensor in tensors] for tensors in case_tensors]
            )
        else:
            tensors = [arg for arg in self.args if isinstance(arg, torch.Tensor)]
            input_shapes = str([tuple(t.shape) for t in tensors])
            dtypes = str([str(t.dtype) for t in tensors])
        hardware = get_device_name(extract_device(self.args)) or ""
        self._autotune_metrics: AutotuneMetrics = AutotuneMetrics(
            kernel_name=kernel_name,
            kernel_source=kernel_source,
            input_shapes=input_shapes,
            dtypes=dtypes,
            hardware=hardware,
            random_seed=self.settings.autotune_random_seed,
            search_algorithm=type(self).__name__,
        )
        # Analyze search space if logging is enabled. Diagnostic only; a failure
        # must not prevent autotuning from running. Verbose logging implies the
        # summary, so either setting enables the analysis.
        if (
            self.settings.autotune_log_search_space
            or self.settings.autotune_log_search_space_verbose
        ):
            try:
                from .search_space_logger import SearchSpaceTracker
                from .search_space_logger import analyze_search_space

                hardware_spec, specialization_key = (
                    self._get_current_hardware_and_specialization()
                )
                report = analyze_search_space(
                    self.config_spec,
                    kernel_name=kernel_name,
                    specialization_key=specialization_key,
                    hardware=hardware_spec,
                    config_overrides=self.config_spec.effective_overrides(
                        self.settings.autotune_config_overrides or {}
                    )
                    or None,
                    advanced_controls_files=self.settings.autotune_search_acf or None,
                )
                self._search_space_tracker = SearchSpaceTracker(report)
            except Exception:
                self.log.warning(
                    "Search space analysis setup failed; the end-of-run summary "
                    "will be skipped (autotuning continues normally)",
                    exc_info=True,
                )
                self._search_space_tracker = None
        host_function = getattr(self.kernel, "host_function", None)
        from .base_cache import should_skip_cache

        metadata_settings = self.settings.to_dict()
        metadata_settings["effective_cache_read_bypass"] = bool(
            self._skip_cache or should_skip_cache()
        )
        self._kernel_metadata: KernelMetadata = KernelMetadata(
            kernel_name=kernel_name,
            kernel_source=kernel_source,
            input_shapes=input_shapes,
            dtypes=dtypes,
            hardware=hardware,
            settings=metadata_settings,
            _device_ir=getattr(host_function, "_device_ir", None),
            cute_structural_policy=bound_structural_policy(self.kernel),
        )
        provider_cls = (
            MultiShapeBenchmarkProvider
            if isinstance(self.args, _MultiShapeAutotuneArgs)
            else self._benchmark_provider_cls
        )
        with _baseline_faults(self.kernel, self._faulted):
            self.benchmark_provider = provider_cls(
                kernel=self.kernel,
                settings=self.settings,
                config_spec=self.config_spec,
                args=self.args,
                log=self.log,
                autotune_metrics=self._autotune_metrics,
            )
        if isinstance(self.benchmark_provider, LocalBenchmarkProvider):
            # The tensors that a candidate of this process may write (ArgsSnapshot).
            self.args = self.benchmark_provider.args
        if self.config_spec.compiler_seed_timeout_retry_repetitions is not None:
            seed_config_gen = self.config_spec.create_config_generation(
                overrides=self.settings.autotune_config_overrides or None,
                advanced_controls_files=self.settings.autotune_search_acf or None,
                process_group_name=self.kernel.env.process_group_name,
            )
            self.benchmark_provider.set_compiler_seed_configs(
                [config for _flat, config in seed_config_gen.seed_flat_config_pairs()]
            )
        self.benchmark_provider.set_config_roles(self._search_config_roles())
        self.benchmark_provider.set_budget_exceeded_fn(self._autotune_budget_exceeded)
        # Last: a provider that refuses the kernel does so again when asked again.
        self._prepared = True

    def _is_restricted_search(self) -> bool:
        """Whether the search space is the user's pinned configs.

        A kernel decorated with ``configs=[...]`` (and not ``force_autotune``)
        tunes only between those user-chosen configs, so its telemetry is a
        biased, non-representative slice; such runs are excluded from data
        collection. ``force_autotune`` searches the full space and is collected.
        Best-effort: a missing kernel object / ``configs`` attribute reads as
        "not restricted" so a genuine search is never dropped by accident.
        """
        kernel_obj = getattr(self.kernel, "kernel", None)
        configs = getattr(kernel_obj, "configs", None)
        return bool(configs) and not self.settings.force_autotune

    # Set once the search phase hands over to the final selection, which then
    # spends the budget share ``_budget_reserve_seconds`` kept back for it.
    _budget_reserve_released: bool = False
    # Phases ("search", "final") whose budget cutoff has been logged: the
    # check runs before every compile once the budget is out, the line once.
    _budget_exceeded_logged: tuple[str, ...] = ()
    # Longest wall time between two generation-boundary budget checks of the
    # search phase (``_autotune_budget_exceeded_across_ranks``: the generation
    # loops and the flash qualification passes call it once per generation).
    # A budget check only stops new compiles; the generation in flight still
    # finishes its benchmark pass, which took 60-120 s past the check in
    # flash searches, so the search phase also holds back one generation of
    # overrun for the final selection (``_in_flight_hold_back_seconds``).
    _longest_generation_seconds: float = 0.0
    _last_generation_boundary: float | None = None

    def _budget_reserve_seconds(self) -> float:
        """Wall-clock seconds the search phase leaves for the final selection."""
        return 0.0

    def _minimum_final_selection_seconds(self) -> float:
        """Estimated seconds of the final selection's smallest plan."""
        return 0.0

    def _in_flight_hold_back_seconds(self, budget: float, reserve: float) -> float:
        """Seconds the search phase stops early on top of ``reserve`` so the
        generation in flight can finish without spending the reserve.

        The reserve and the hold-back together take at most the reserve's
        share of the budget (``_FINAL_SELECTION_RESERVE_FRACTION``): the
        selection sizes itself to what is left when it starts, so a long
        generation shortens the selection rather than the search. The
        selection's smallest plan is the exception, it stays reserved
        whenever a quarter of the budget covers it: when the generation
        would eat the reserve down past it, the hold-back grows by the
        difference (never beyond one generation) and the search stops one
        generation plus that plan before the budget ends.
        """
        longest = self._longest_generation_seconds
        cap = max(reserve, _FINAL_SELECTION_RESERVE_FRACTION * budget)
        keeps_minimum = longest + self._minimum_final_selection_seconds() - reserve
        return min(longest, max(cap - reserve, keeps_minimum))

    def _autotune_budget_state(self) -> tuple[float, float, float, float] | None:
        """``(budget, elapsed, reserve, in_flight)`` in seconds: the autotune
        budget, what is used of it, what the phase in progress leaves for
        the final selection and for the generation in flight; ``None``
        without a budget."""
        budget = self.settings.autotune_budget_seconds
        if budget is None or self._autotune_budget_start is None:
            return None
        elapsed = time.perf_counter() - self._autotune_budget_start
        reserve = (
            0.0 if self._budget_reserve_released else self._budget_reserve_seconds()
        )
        in_flight = (
            self._in_flight_hold_back_seconds(budget, reserve) if reserve > 0 else 0.0
        )
        return budget, elapsed, reserve, in_flight

    def _autotune_budget_left_seconds(self) -> float | None:
        """The time until ``_autotune_budget_exceeded`` says the budget is
        used up, at least zero; ``None`` without a budget."""
        state = self._autotune_budget_state()
        if state is None:
            return None
        budget, elapsed, reserve, in_flight = state
        return max(0.0, budget - reserve - in_flight - elapsed)

    def _autotune_budget_exceeded(self) -> bool:
        state = self._autotune_budget_state()
        if state is None:
            return False
        budget, elapsed, reserve, in_flight = state
        if elapsed < budget - reserve - in_flight:
            return False
        # "best-so-far" holds even when nothing has been measured yet: the
        # provider still attempts a few candidates past the budget (see
        # ``LocalBenchmarkProvider.benchmark``) before the search returns.
        phase = "search" if reserve > 0 else "final"
        if phase in self._budget_exceeded_logged:
            return True
        self._budget_exceeded_logged = (*self._budget_exceeded_logged, phase)
        if reserve > 0:
            self.log(
                f"Autotune budget {budget}s exceeded for the search phase "
                f"(elapsed {elapsed:.1f}s, {reserve:.0f}s reserved for the final "
                f"selection plus {in_flight:.0f}s for the generation in flight); "
                "returning best-so-far."
            )
        else:
            self.log(
                f"Autotune budget {budget}s exceeded "
                f"(elapsed {elapsed:.1f}s); returning best-so-far."
            )
        return True

    def _budgeted_range(self, *args: int) -> Iterator[int]:
        """Yield ``range(*args)`` until the autotune budget is exhausted."""
        for value in range(*args):
            if self._autotune_budget_exceeded_across_ranks():
                return
            yield value

    def _autotune_budget_exceeded_across_ranks(self) -> bool:
        """Synchronize CuTe-flash budget exhaustion before the next round."""
        now = time.perf_counter()
        if not self._budget_reserve_released:
            if self._last_generation_boundary is not None:
                self._longest_generation_seconds = max(
                    self._longest_generation_seconds,
                    now - self._last_generation_boundary,
                )
            self._last_generation_boundary = now
        exceeded = self._autotune_budget_exceeded()
        if not getattr(
            getattr(self, "config_spec", None), "cute_flash_search_enabled", False
        ):
            return exceeded
        return any(
            all_gather_object(
                exceeded,
                process_group_name=self.kernel.env.process_group_name,
            )
        )

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        """
        Retrieve extra kwargs from the effort profile for the autotuner.
        """
        kwargs: dict[str, object] = {}

        if settings.autotune_max_generations is not None:
            kwargs.setdefault("max_generations", settings.autotune_max_generations)

        return kwargs

    def set_adaptive_compile_timeout(
        self,
        members: list[PopulationMember],
        min_seconds: float,
        quantile: float,
    ) -> None:
        """
        Compute and set an adaptive compile timeout based on observed compile times.

        Uses the specified quantile of compile times from the population:
            adaptive_timeout = min(max(quantile_value, min_seconds), original_timeout)

        This feature must be enabled via the setting autotune_adaptive_timeout=True
        or the environment variable HELION_AUTOTUNE_ADAPTIVE_TIMEOUT=1.

        Args:
            members: List of population members with compile_time information.
            min_seconds: Lower bound for the adaptive timeout in seconds.
            quantile: The quantile of compile times to use (e.g., 0.9 for 90th percentile).
        """
        if not self.settings.autotune_adaptive_timeout:
            return
        if not (
            self.settings.autotune_precompile
            and self.config_spec.backend.supports_precompile()
        ):
            # The adapted timeout kills precompile subprocesses. Without a
            # pool, render workers (CuTe) keep the configured timeout: past a
            # narrower one fitted on the population's render times they would
            # only fall back to rendering the slower configs in this process.
            # A pool backend's render workers follow the adapted timeout.
            self.log.debug("No precompile pool; the compile timeout is not adapted")
            return

        # Collect valid compile times (non-None and positive)
        compile_times = [
            m.compile_time
            for m in members
            if m.compile_time is not None and m.compile_time > 0
        ]

        if not compile_times:
            self.log("No valid compile times found, keeping default timeout")
            return

        original_timeout = self.settings.autotune_compile_timeout

        # Compute the quantile
        compile_times_sorted = sorted(compile_times)
        quantile_index = min(
            int(len(compile_times_sorted) * quantile),
            len(compile_times_sorted) - 1,
        )
        quantile_value = compile_times_sorted[quantile_index]

        # adaptive_timeout = min(max(quantile_value, min_seconds), original_timeout)
        adaptive_timeout = int(min(max(quantile_value, min_seconds), original_timeout))

        self.settings.autotune_compile_timeout = adaptive_timeout

        self.log(
            f"Adaptive compile timeout: {adaptive_timeout}s "
            f"({quantile:.0%} percentile={quantile_value:.1f}s, "
            f"bounds=[{min_seconds}s, {original_timeout}s])"
        )

    def _apply_config_filter(
        self,
        configs: list[Config],
        *,
        record_trace: bool = True,
        apply_user_filter: bool = True,
    ) -> tuple[list[Config], list[int]]:
        """Apply backend and user filters, returning configs and source indices.

        This includes configs an earlier worker error retired. A config
        the filters drop is a search candidate that was not tried,
        and the trace gets a ``"filtered"`` trial row for it (not without
        ``record_trace``)."""
        config_filter = (
            self.settings.autotune_config_filter if apply_user_filter else None
        )
        inputs = self._aot_filter_inputs
        if config_filter is not None and inputs is not None:
            # Capture before a possible in-place edit. Ordinary searches
            # need no per-candidate bookkeeping.
            admit = config_filter

            def record_proposal(config: Config) -> Config | None:
                original = _stored_config(config.config)
                result = admit(config)
                if result is not None:
                    # Several distinct proposals can produce the same
                    # winner. A later filter may accept only the first.
                    inputs.setdefault(result, ConfigSet()).add(original)
                return result

            config_filter = record_proposal
        filtered: list[Config | None] = []
        joint = (
            self.args
            if isinstance(self.args, _MultiShapeAutotuneArgs) and self.args.block_bounds
            else None
        )
        for config in configs:
            if joint is not None:
                # The filter must see the block sizes that would be timed.
                try:
                    config = _materialize_multi_shape_config(
                        self.config_spec, config, joint
                    )
                except exc.InvalidConfig:
                    filtered.append(None)
                    continue
            candidate: Config | None = config
            if config_filter is not None:
                with outside_of_searches(), _outside_of_the_search():
                    candidate = config_filter(config)
                if joint is not None and candidate is not None:
                    try:
                        candidate = self.config_spec.normalized_config(candidate)
                    except exc.InvalidConfig:
                        candidate = None
                    if candidate is not None and not joint.admits_blocks(candidate):
                        candidate = None
            if candidate is not None and not self._backend_admits(candidate):
                candidate = None
            if (
                candidate is not None
                and self._faulted is not None
                and candidate in self._faulted.configs
            ):
                candidate = None
            filtered.append(candidate)
        for config, result in zip(configs, filtered, strict=True):
            if (
                result is None
                and record_trace
                and self.log.trace_enabled
                and (config_id := self.log.register_config(config)) is not None
            ):
                self.log.record_trace_entry(
                    AutotuneLogEntry(
                        generation=self._autotune_metrics.num_generations,
                        status="filtered",
                        perf_ms=None,
                        compile_time=None,
                        config_id=config_id,
                        config=config,
                        objective_unit=self.performance_unit,
                    )
                )
        passing_indices = [i for i, fc in enumerate(filtered) if fc is not None]
        passing_configs = cast(
            "list[Config]",
            [filtered[i] for i in passing_indices],
        )
        return passing_configs, passing_indices

    def _backend_admits(self, config: Config) -> bool:
        """Whether ``config`` passes the backend's checks of
        ``_apply_config_filter`` (after the user's filter), which read the
        config alone: a cache's deployment contract, then the viability
        check."""
        if self._requires_unversioned_aot_export:
            # FiniteSearch disables heuristic screening for explicit
            # configs; a cache's deployment contract still applies to them.
            try:
                self.config_spec.backend.validate_aot_bundle_config(config)
            except exc.InvalidConfig:
                return False
        return self._backend_config_is_viable(config)

    def _backend_config_is_viable(self, config: Config) -> bool:
        """Return whether the backend can cheaply rule out an autotune config."""
        return self.config_spec.backend.autotune_config_is_viable(
            self.config_spec, config
        )

    def benchmark_batch(
        self,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        """Compile and benchmark a batch of configurations.

        Applies the config filter, delegates to the provider, and tracks
        best performance.

        Args:
            configs: A list of configurations to benchmark.
            desc: Description for the progress bar.
            raise_if_no_viable_config: Re-raise the compile error when nothing
                has been measured yet and the whole batch fails to compile.
                Pass ``False`` for a batch that has a fallback population.

        Returns:
            A list of BenchmarkResult entries, one per input config.
        """
        return self._benchmark_batch(
            configs,
            desc=desc,
            raise_if_no_viable_config=raise_if_no_viable_config,
            apply_user_filter=True,
        )

    def _benchmark_batch(
        self,
        configs: list[Config],
        *,
        desc: str,
        raise_if_no_viable_config: bool,
        apply_user_filter: bool,
    ) -> list[BenchmarkResult]:
        # AOT measurement already has the result of the user filter.
        # Still run the backend checks on the config it compiles.
        passing_configs, passing_indices = self._apply_config_filter(
            configs, apply_user_filter=apply_user_filter
        )
        filtered_at = time.perf_counter()
        # Record configs for exploration tracking. Diagnostic only; must never
        # interfere with benchmarking.
        if self._search_space_tracker is not None:
            try:
                for config in passing_configs:
                    self._search_space_tracker.record_config(config)
            except Exception:
                self.log.debug(
                    "Exploration tracking failed; continuing autotuning",
                    exc_info=True,
                )
        try:
            inner_results = self.benchmark_provider.benchmark(
                passing_configs,
                desc=desc,
                raise_if_no_viable_config=raise_if_no_viable_config,
            )
        except BenchmarkWorkerUnkillable as error:
            if len(passing_indices) != len(configs):
                # The provider numbers the configs that passed the filters;
                # the caller's batch is ``configs``. A rejected config is a
                # failure in it: a batch that completes returns it without
                # a reading.
                if error.fn_index is not None:
                    error.fn_index = passing_indices[error.fn_index]
                passing = set(passing_indices)
                readings = iter(error.batch_results)
                error.batch_results = tuple(
                    next(readings, None)
                    if index in passing
                    else IsolatedBenchmarkFailure("error")
                    for index in range(len(configs))
                )
            raise

        if len(passing_indices) == len(configs):
            results = inner_results
        else:
            inner_iter = iter(inner_results)
            passing_set = set(passing_indices)
            results = []
            for i, config in enumerate(configs):
                if i in passing_set:
                    results.append(next(inner_iter))
                else:
                    self.log.debug(
                        f"Config filtered out before benchmarking: {config!r}"
                    )
                    results.append(
                        BenchmarkResult(
                            config=config,
                            fn=lambda *a, **kw: None,
                            perf=inf,
                            status="filtered",
                            compile_time=None,
                            completed_at=filtered_at,
                        )
                    )

        # The local provider checks compiled aliases before timing. Other
        # providers can supply readings of their own. Do not rank a result
        # for a kernel that already failed in this search.
        if self._faulted is not None:
            for index, result in enumerate(results):
                # Record aliases even on a missing measurement: best-of-K
                # can fall back to a trial's earlier reading.
                if self._faulted.matches(
                    result.config, result.fn, self.config_spec.backend
                ) and math.isfinite(result.perf):
                    results[index] = result._replace(perf=inf, status="source_rejected")
        for r in results:
            if r.perf < self.best_perf_so_far:
                self.best_perf_so_far = r.perf

        # Check for handoff when enabled. If triggered, raise an internal stop
        # signal that find_handoff() catches after nested searches clean up
        # their resources. Configs the budget skipped were never trials.
        _observe_handoff(self, [r for r in results if r.status != "skipped"])
        return results

    def benchmark(self, config: Config) -> BenchmarkResult:
        """Compile and benchmark a single configuration.

        Convenience wrapper around ``benchmark_batch`` for the
        single-config case.

        Args:
            config: The configuration to benchmark.

        Returns:
            A BenchmarkResult with the compiled function and performance.
        """
        return self.benchmark_batch([config])[0]

    def _generation_invalid_config_count(self) -> int:
        """Number of candidate configs rejected as InvalidConfig during search.

        These are candidates that a config fragment / normalize step ruled out
        before they could be benchmarked (so they never reach the exploration
        tracker's valid-config path). The base implementation reports zero;
        subclasses that own a :class:`ConfigGeneration` expose its running
        count so the search-space logger can report explored-invalid alongside
        explored-valid.
        """
        return 0

    @property
    def settings(self) -> Settings:
        """Those of the kernel.  While the search runs, its own copy of them."""
        return settings_here(self._settings)

    @settings.setter
    def settings(self, settings: Settings) -> None:
        self._settings = settings

    def autotune(self, *, skip_cache: bool = False) -> Config:
        """
        Perform autotuning to find the best configuration.

        This method searches for the optimal configuration by benchmarking multiple configurations.

        Returns:
            The best configuration found during autotuning.
        """
        with (
            own_settings(self.settings),
            self.log.autotune_tracing(type(self).__name__),
        ):
            config = self._autotune_with_logging(skip_cache=skip_cache)
            self.log.record_selected_config(
                config, measured_as=self._selected_config_measured_as
            )
            return config

    def _autotune_with_logging(self, *, skip_cache: bool) -> Config:
        # Every timer of the search, from the reference baseline's to the
        # final selection's, follows its L2 flushes with the sweep where the
        # setting asks (in this process; the benchmark worker's jobs carry
        # the block, ``LocalBenchmarkProvider``).
        with l2_flush_sweep(self.settings.autotune_l2_flush_sweep):
            try:
                return self._autotune_and_log(skip_cache=skip_cache)
            finally:
                if self._faulted is not None:
                    self._faulted.release_opaque_functions()
                self._restore_caller_random_state()

    def _final_selection_in_worker(self) -> bool:
        """Whether the final selection times its finalists in the benchmark
        worker (``_final_selection_measurer``) rather than in this process."""
        provider = self.benchmark_provider
        return (
            isinstance(provider, LocalBenchmarkProvider)
            and provider.steady_window_benchmark_available()
        )

    def _kernel_timer_usable(self) -> bool:
        """Whether the final selection can time ``kernel`` windows: the
        benchmark worker times the finalists, the build and the process group
        admit the trace (``kernel_timer_available``), and the worker's trace
        works (``LocalBenchmarkProvider.worker_kernel_timer_available``).
        Profiling sessions stay out of this process: one leaves the activity
        API attached, slowing every later launch."""
        provider = self.benchmark_provider
        return (
            self._final_selection_in_worker()
            and isinstance(provider, LocalBenchmarkProvider)
            # a wall-clock worker always flushes and ignores the regime
            and not provider._subprocess_benchmark_uses_wall_clock()
            and kernel_timer_available(self.kernel.env.process_group_name)
            and provider.worker_kernel_timer_available()
        )

    @property
    def _ranks_by_trace(self) -> bool:
        """Whether the trial ranked its winner on a worker activity trace."""
        return False

    @property
    def ranks_by_graph_replays(self) -> bool:
        """Whether this search ranked the config it returns on batched CUDA
        graph replays (``PopulationBasedSearch.replays_candidates``): the
        timer that the round picking among best-of-K trials reads them with
        (``AutotuneCacheBase._run_rebench_round``)."""
        return False

    def _seed_random(self) -> None:
        """Give the search a generator seeded with ``autotune_random_seed``,
        from which it draws its configs, so that a seed reproduces the
        search.  The global RNG is seeded as well, for what the application
        draws in a search; the caller's stream is recorded first and put back
        when the search ends (``_restore_caller_random_state``)."""
        seed = self.settings.autotune_random_seed
        self._caller_random_state = seeded_random(seed)
        self.log(f"Autotune random seed: {seed}")

    def _restore_caller_random_state(self) -> None:
        """Put the global RNG back in the state ``_prepare`` found it in,
        once: the search seeds it (``autotune_random_seed``), which used to
        leave every later draw of the caller on the search's stream. A
        benchmark that draws its inputs from
        ``random`` (TritonBench's jagged sequence lengths) then measured other
        inputs after its first autotuned shape than a run whose configs were
        cached, or given."""
        state = self._caller_random_state
        if state is not None:
            self._caller_random_state = None
            state.restore()

    def _autotune_and_log(self, *, skip_cache: bool) -> Config:
        self._skip_cache = skip_cache
        # Constructing the benchmark provider compiles the reference baseline.
        with _searching_candidates():
            self._prepare()
        start = time.perf_counter()
        exit_stack = contextlib.ExitStack()
        best: Config | None = None
        outcome = "failed"
        error_type: str | None = None
        try:
            with exit_stack:
                # set_adaptive_compile_timeout narrows the compile deadline
                # for this search. Its copy of the settings is that of the
                # later stages and trials, whose searches (and accuracy
                # baselines) would otherwise inherit the narrowed deadline.
                exit_stack.callback(
                    setattr,
                    self.settings,
                    "autotune_compile_timeout",
                    self.settings.autotune_compile_timeout,
                )
                exit_stack.enter_context(_searching_candidates())
                if self.settings.autotune_log:
                    # .csv/.log follow the log path; the dataset (.meta.jsonl) also
                    # needs opt-in and a representative (non-restricted) search.
                    collect_dataset = (
                        self.settings.autotune_log_details
                        and not self._is_restricted_search()
                    )
                    exit_stack.enter_context(
                        self.log.autotune_logging(
                            metadata=self._kernel_metadata,
                            collect_dataset=collect_dataset,
                        )
                    )
                elif self.settings.autotune_log_details:
                    _warn_dataset_without_log(self.log)
                self.log.reset()
                # Autotuner triggers bugs in remote triton compile service.
                # Skip storing Triton intermediate IRs (.ttir, .ttgir, .llir, etc.)
                # during autotuning to reduce cache size by ~40%. Only binaries and
                # metadata are needed for execution.
                exit_stack.enter_context(changed_variable("TRITON_LOCAL_BUILD", "1"))
                # (Also where it is set: another search can have done that, and
                # takes its value away when it ends.)
                store_binary_only = os.environ.get("TRITON_STORE_BINARY_ONLY", "1")
                exit_stack.enter_context(
                    changed_variable("TRITON_STORE_BINARY_ONLY", store_binary_only)
                )
                self.benchmark_provider.setup()
                exit_stack.callback(self.benchmark_provider.cleanup)
                try:
                    best = self._autotune()
                    if isinstance(
                        self.benchmark_provider, MultiShapeBenchmarkProvider
                    ) and isinstance(self.args, _MultiShapeAutotuneArgs):
                        if not self.benchmark_provider.has_valid_measurement(best):
                            raise exc.NoConfigFound
                        if not self.args.defer_selected_log:
                            self.benchmark_provider.log_selected(best)
                    best = self._simplified_selected_config(best)
                except exc.NoConfigFound as error:
                    # Every candidate dropped by the worker's compile deadline
                    # is a deadline (or host) problem, not a kernel without a
                    # working config: say so where the search's caller looks.
                    cascade = self.benchmark_provider.compile_deadline_cascade()
                    if cascade is not None:
                        raise exc.NoConfigFound(f": {cascade}") from error
                    # Likewise readings the benchmark prelude took: alone, the
                    # kernel may find a config (its caller can tune it alone
                    # then).
                    behind = self.benchmark_provider.prelude_failure_cascade()
                    if behind is not None:
                        raise PreludeSearchFailed(f": {behind}") from error
                    raise
                finally:
                    self._finalize_autotune_metrics(best)
            outcome = "ok"
        except BenchmarkWorkerUnkillable as error:
            if best is None or best in self._fallback_excluded_configs:
                raise
            # The search already selected a config; only the post-search
            # teardown of a benchmark worker failed (a hung kernel keeps the
            # worker alive past SIGKILL). Keep the result instead of
            # discarding the whole search.
            self.log.warning(
                "Keeping the selected config although a benchmark worker could "
                f"not be reaped after the search finished: {error}"
            )
            outcome = "ok"
        except _HandoffStop:
            # A find_handoff early stop is a controlled exit, not a failure.
            outcome = "handoff"
            raise
        except _ArgumentsLeftBinding:
            outcome = "left"
            raise
        except Exception as error:
            # Tag the failure for the report; the exception propagates unchanged.
            error_type = type(error).__name__
            raise
        finally:
            # Failed searches report their coverage too.
            self._log_search_space_report(
                time.perf_counter() - start, outcome=outcome, error_type=error_type
            )
        assert best is not None
        end = time.perf_counter()
        kernel_decorator = self.kernel.format_kernel_decorator(best, self.settings)

        self.log(
            f"Autotuning complete in {end - start:.1f}s after searching {self._autotune_metrics.num_configs_tested} configs.\n"
            "One can hardcode the best config and skip autotuning with:\n"
            f"    {kernel_decorator}\n",
            level=logging.INFO + 5,
        )
        if self._autotune_metrics.num_accuracy_failures:
            self.log.warning(
                f"{self._autotune_metrics.num_accuracy_failures} of "
                f"{self._autotune_metrics.num_configs_tested} configs failed due "
                "to accuracy checks."
            )
        if not self.settings.autotune_accuracy_check:
            # Say so where the selection is reported: a log that names a
            # selected config without this line reads as if the config had
            # passed a check it never saw (a kernel that disables the check
            # relies on its caller's own comparison).
            self.log.warning(
                "Accuracy checks were disabled (autotune_accuracy_check=False): "
                f"the selected config was ranked among "
                f"{self._autotune_metrics.num_configs_tested} configs by timing "
                "alone and was never compared with the baseline output."
            )
        if self._autotune_metrics.num_compile_failures:
            # Not "N of num_configs_tested": a config that fails to compile is
            # counted here but never benchmarked, so N can exceed that count.
            self.log.warning(
                f"{self._autotune_metrics.num_compile_failures} configs failed to "
                "compile or run."
            )
            self._log_unmeasured_config_values()
        if self._autotune_metrics.num_worker_failures:
            self.log.warning(
                f"{self._autotune_metrics.num_worker_failures} of "
                f"{self._autotune_metrics.num_configs_tested} configs failed in "
                "isolated benchmark workers."
            )
        if self._autotune_metrics.num_worker_job_exceptions:
            # Not configs: a re-timing that raised lost a reading of a config
            # that was measured, and counts in no figure above.
            retimings = self._autotune_metrics.num_isolated_rebenchmark_exceptions
            lost = (
                f", {retimings} of them re-timings, which gave no reading"
                if retimings
                else ""
            )
            # The count is logged either way, as the failure counts above;
            # ``autotune_ignore_errors`` silenced the jobs' own warnings.
            where = (
                "autotune_ignore_errors silenced their warnings; the debug "
                "log has every job's error."
                if self.settings.autotune_ignore_errors
                else "The warnings above quote each different error of a "
                "re-timing and, up to a limit, of a candidate; the debug log "
                "has every job's."
            )
            self.log.warning(
                f"{self._autotune_metrics.num_worker_job_exceptions} benchmark "
                "jobs raised an exception past their candidate's compile and "
                f"first call{lost}. {where}"
            )
        cached_path = self.kernel.get_cached_path(best)
        if cached_path is not None and is_master_rank():
            self.log(f"Code of selected kernel: {cached_path}")
        self.kernel.maybe_log_repro(self.log.warning, self.args, best)
        if self.settings.print_output_code:
            triton_code = self.kernel.to_triton_code(best)
            if triton_code is not None:
                print(triton_code, file=sys.stderr)
        return best

    def _log_search_space_report(
        self,
        elapsed_seconds: float,
        *,
        outcome: str,
        error_type: str | None = None,
    ) -> None:
        """Log and save the end-of-run search space report (best-effort).

        Called from a ``finally`` so failed searches report too; nothing
        here, including the settings check, may mask an in-flight exception.
        """
        try:
            if not (
                self.settings.autotune_log_search_space
                or self.settings.autotune_log_search_space_verbose
            ):
                return
            from .local_cache import stable_autotune_hash
            from .search_space_logger import log_search_space_comparison

            tracker = self._search_space_tracker
            if tracker is None:
                from .search_space_logger import SearchSpaceTracker
                from .search_space_logger import analyze_search_space

                hardware_spec, specialization_key = (
                    self._get_current_hardware_and_specialization()
                )
                tracker = SearchSpaceTracker(
                    analyze_search_space(
                        self.config_spec,
                        kernel_name=self._autotune_metrics.kernel_name,
                        specialization_key=specialization_key,
                        hardware=hardware_spec,
                        config_overrides=(
                            self.config_spec.effective_overrides(
                                self.settings.autotune_config_overrides or {}
                            )
                            or None
                        ),
                        advanced_controls_files=(
                            self.settings.autotune_search_acf or None
                        ),
                    )
                )
            tracker.record_invalid(self._generation_invalid_config_count())
            report = tracker.finish(
                search_algorithm=type(self).__name__,
                elapsed_seconds=elapsed_seconds,
                outcome=outcome,
                error_type=error_type,
            )
            log_search_space_comparison(self.log._logger, report)
            if self.settings.autotune_log_search_space_path:
                saved_path = report.save(
                    self.settings.autotune_log_search_space_path,
                    stable_autotune_hash(self),
                )
                if saved_path:
                    self.log(f"Search space analysis saved to: {saved_path}")
        except Exception:
            self.log.warning(
                "Search space logging failed; the end-of-run summary was not "
                "emitted (autotuning result is unaffected)",
                exc_info=True,
            )

    def _get_current_hardware_and_specialization(
        self,
    ) -> tuple[str | None, str | None]:
        """Return (hardware, specialization_key) for matching cached configs."""
        hardware = get_device_name(extract_device(self.args))

        inner_kernel = getattr(self.kernel, "kernel", None)
        if inner_kernel is None or not hasattr(
            inner_kernel, "_base_specialization_key"
        ):
            return hardware, None
        from ..runtime.kernel import _without_default_dtype
        from .base_cache import _field_text

        spec_key = _without_default_dtype(
            inner_kernel._base_specialization_key(self.args)
        )
        # Compare in the exact form put() stores: the str of the raw key as
        # it outlives the process (``_field_text``). Normalizing the key as
        # an object tree is not equivalent: pytree rebuilds torch.Size as a
        # plain tuple, which reprs differently.
        specialization_key = _normalize_spec_key_str(_field_text(spec_key))

        return hardware, specialization_key

    def _find_similar_cached_configs(
        self, max_configs: int, *, config_spec_hash: str | None = None
    ) -> list[SavedBestConfig]:
        """Return at most ``max_configs`` cached configs matching hardware and
        specialization.

        Scans the local cache first; if more configs are needed and a remote
        backend is configured, queries it via ``RemoteCacheBackend.list()``
        and merges the results, deduplicating against local entries. Explicit
        cache disabling always suppresses these seeds. Forced autotuning
        suppresses them only for CuTe flash, whose structural search must stay
        independent of previous winners; other backends keep their warm-start
        seeds under forced autotuning, which forces a fresh search rather than
        discarding prior measurements.
        """
        from .base_cache import _requires_uncached_tuning
        from .base_cache import should_skip_cache

        if (
            max_configs <= 0
            or _requires_uncached_tuning(self.kernel, self.args)
            or (self._skip_cache and self.config_spec.cute_flash_search_enabled)
            or should_skip_cache()
        ):
            return []

        from .local_cache import get_helion_cache_dir
        from .local_cache import iter_cache_entries
        from .local_cache import parse_cache_entry
        from .remote_cache import _load_remote_backend_if_configured

        current_hardware, current_spec_key = (
            self._get_current_hardware_and_specialization()
        )
        if current_hardware is None or current_spec_key is None:
            return []

        current_fingerprint_hash = (
            config_spec_hash
            if config_spec_hash is not None
            else self.config_spec.cache_fingerprint_hash(
                advanced_controls_files=self.settings.autotune_search_acf or None
            )
        )

        def is_compatible(entry: SavedBestConfig) -> bool:
            return (
                entry.flat_config is not None
                and entry.hardware == current_hardware
                and _normalize_spec_key_str(entry.specialization_key)
                == current_spec_key
                and entry.config_spec_hash == current_fingerprint_hash
                and entry.cute_structural_policy == bound_structural_policy(self.kernel)
            )

        matching: list[SavedBestConfig] = []
        seen: set[str] = set()

        def consider(entry: SavedBestConfig) -> bool:
            """Return True once we have enough matches to stop scanning."""
            if not is_compatible(entry):
                return False
            assert entry.flat_config is not None
            dedup_key = repr(entry.flat_config)
            if dedup_key in seen:
                return False
            matching.append(entry)
            seen.add(dedup_key)
            return len(matching) >= max_configs

        for entry in iter_cache_entries(
            get_helion_cache_dir(),
            max_scan=self.settings.autotune_best_available_max_cache_scan,
        ):
            if consider(entry):
                return matching

        backend = _load_remote_backend_if_configured()
        if backend is None:
            return matching

        # Over-fetch 2x to absorb filtered / duplicate entries.
        remaining = max_configs - len(matching)
        try:
            # Materialize eagerly so any backend failure surfaces here, not
            # mid-iteration when partial results are already in `matching`.
            raw_entries = list(backend.list(max_results=remaining * 2))
        except Exception:
            self.log.warning(
                "Remote cache list failed, using local matches only", exc_info=True
            )
            return matching

        for raw in raw_entries:
            try:
                entry = parse_cache_entry(raw)
            except ValueError:
                continue
            if consider(entry):
                break

        return matching

    def _autotune(self) -> Config:
        """
        Abstract method to perform the actual autotuning.

        This method must be implemented by subclasses.

        Raises:
            NotImplementedError: If the method is not implemented.
        """
        raise NotImplementedError

    def _simplified_selected_config(self, best: Config) -> Config:
        """The config the search returns for its selection ``best``: the same
        one, unless the search knows a simpler config of the same kernel."""
        return best

    def _autotune_seed_configs(self) -> Sequence[Config]:
        """Return user-provided autotune seed configs normalized from settings."""
        return normalize_autotune_seed_configs(
            self.settings,
            structural_policy=lambda: bound_structural_policy(
                self.kernel, captured=True
            ),
        )

    def _search_config_roles(self) -> MutableMapping[Config, str]:
        """The configs this search benchmarks for a reason of their own, by
        role (see :meth:`BenchmarkProvider.set_config_roles`); a search over
        user-given configs has none."""
        return ConfigCache()

    def set_generation(self, generation: int) -> None:
        self._autotune_metrics.num_generations = generation

    # Most lines the unmeasured-values summary prints.
    _UNMEASURED_CONFIG_VALUES_SHOWN = 8

    def _log_unmeasured_config_values(self) -> None:
        """Surface the lowerings the search could not reach.

        A config value every attempted candidate failed to compile with (a
        tensor-core family on a kernel its matcher declines, a lane layout the
        lowering rejects) never appears in the result: the winner simply has
        the knob off, and only ``HELION_AUTOTUNE_LOG_LEVEL=DEBUG`` or a
        hand-compiled config shows why. One INFO line per such value names the
        first failure's reason.
        """
        facts = self.benchmark_provider.unmeasured_config_values()
        if not facts:
            return
        shown = facts[: self._UNMEASURED_CONFIG_VALUES_SHOWN]
        lines = [
            f"  {fact.key}={fact.value!r}: {fact.count} config(s) failed to "
            f"compile; first: {fact.first_error}"
            for fact in shown
        ]
        if len(facts) > len(shown):
            lines.append(f"  ... and {len(facts) - len(shown)} more")
        self.log(
            "Config values no measured candidate carried (every config using "
            "them failed to compile, so the selected config has none):\n"
            + "\n".join(lines)
        )

    def _finalize_autotune_metrics(self, best_config: Config | None = None) -> None:
        """Finalize run metrics and link population winners to measured source.

        Population searches retain compiled callables for benchmarked members,
        which lets us record the selected generated-source hash without
        recompiling. Final verification can re-pick a member while older noisy
        timings still make ``self.best`` point at a different config, so inspect
        all retained members for the returned config. Search implementations that
        do not retain a match leave the source fields unset rather than claiming
        an unverifiable linkage.
        """
        if best_config is not None:
            self._autotune_metrics.selected_config = copy.deepcopy(best_config.config)
            if isinstance(
                self, PopulationBasedSearch
            ) and self.config_spec.backend.should_deduplicate_generated_sources(
                self.config_spec
            ):
                selected_member = getattr(self, "_selected_member", None)
                retained_members = [
                    *(() if selected_member is None else (selected_member,)),
                    *getattr(self, "population", ()),
                    *getattr(self, "_benchmarked_members", {}).values(),
                    *getattr(self, "_pinned_finalist_members", {}).values(),
                ]
                for member in retained_members:
                    if _config_key(member.config) != _config_key(best_config):
                        continue
                    source_hash = self.config_spec.backend.generated_source_hash(
                        member.fn
                    )
                    if source_hash is None:
                        continue
                    if self._autotune_metrics.selected_source_hash is None:
                        self._autotune_metrics.selected_source_hash = source_hash
                    if self.benchmark_provider.has_measured_source_hash(source_hash):
                        self._autotune_metrics.selected_source_hash = source_hash
                        self._autotune_metrics.selected_source_was_measured = True
                        break
        best_perf = self.best_perf_so_far
        if self.performance_unit == "ratio":
            best_perf = (
                self.benchmark_provider.raw_latency(best_config)
                if best_config is not None
                and isinstance(self.benchmark_provider, MultiShapeBenchmarkProvider)
                else inf
            )
        self._autotune_metrics.best_perf_ms = (
            best_perf if math.isfinite(best_perf) else 0.0
        )
        self._autotune_metrics.finalize()
        _run_post_autotune_hooks(self._autotune_metrics)


def check_population_consistency(
    population: Sequence[PopulationMember],
    process_group_name: str | None = None,
) -> None:
    if os.getenv("HELION_DEBUG_DISTRIBUTED") != "1" or not dist.is_initialized():
        return

    # remove unpickled fields
    sanitized_population = tuple((p.config, p.perfs) for p in population)
    all_sanitized_population = all_gather_object(
        sanitized_population, process_group_name=process_group_name
    )
    if all_sanitized_population != all_sanitized_population[:1] * len(
        all_sanitized_population
    ):
        raise exc.InconsistantConfigsAcrossRanks


@dataclasses.dataclass
class PopulationMember:
    """
    Represents a member of the population in population-based search algorithms.

    Attributes:
        perfs (list[float]): The performance of the configuration, accumulated over multiple benchmarks.
        flat_values (FlatConfig): The flat representation of the configuration values.
        config (Config): The full configuration object.
        compile_time (float | None): The compilation time for this configuration.
        timer_readings_from (int): The index in ``perfs`` of the first reading
            the member took itself. Above 0 for a config settled with a copy
            of an earlier candidate's reading in a search that reads its
            candidates from the trace: the copy and a later reading are not
            two readings of one config (``pattern_search.rereading_spread``).
        event_readings_kept (int | None): How many CUDA-event readings the
            member held when the search moved to another timer and left it
            on them (``_move_search_state_to_trace``); ``None`` for every
            other member. The readings behind them in ``perfs`` are the
            other timer's (``_reads_by_events_alone``).
    """

    fn: Callable[..., object]
    perfs: list[float]
    flat_values: FlatConfig
    config: Config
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
        "unknown",
    ] = "unknown"
    compile_time: float | None = None
    timer_readings_from: int = 0
    event_readings_kept: int | None = None

    @property
    def perf(self) -> float:
        return self.perfs[-1]


def _config_family(config: Config, keys: Sequence[str]) -> tuple[object, ...]:
    """The kernel body a config selects: its values of the family knobs."""
    return tuple(config.config.get(key) for key in keys)


def _family_label(family: Sequence[object]) -> str:
    return "/".join(str(value) for value in family)


def performance(member: PopulationMember) -> float:
    """
    Retrieve the performance of a population member.  Used as a sort key.

    Args:
        member: The population member.

    Returns:
        The performance of the member.
    """
    return member.perf


def _no_tie(member: PopulationMember) -> float:
    """The tie-break of a ranking that has none: equal timings keep their
    order."""
    return 0.0


class _PrivateBenchmarkArgs(NamedTuple):
    """Candidate-private kernel arguments for an in-process re-timing.

    ``sacrificial`` absorbs the allocator's recycled addresses and must stay
    alive while ``by_member`` is in use: a single recycled clone would let a
    later candidate inherit L2 eviction priority from an earlier candidate
    that touched the same addresses (for example an ``l2_last`` store).
    """

    sacrificial: Sequence[object]
    by_member: list[Sequence[object]]


def _classify_final_selection_result(
    result: IsolatedBenchmarkTiming,
) -> tuple[float | None, Literal["ok", "incomplete", "error", "timeout"]]:
    if isinstance(result, IsolatedBenchmarkFailure):
        return None, result.status
    if result is None or not math.isfinite(result) or result <= 0:
        return None, "incomplete"
    return float(result), "ok"


class _FinalSelectionMeasurer(Protocol):
    """Steady-window timer the final selection drives one finalist at a time.

    A ``BenchmarkWorkerUnkillable`` raised by either method names the finalist
    it was timing in ``fn_index``.
    """

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type: object, *exc_info: object) -> None: ...

    def warm(self, index: int, duration_ms: int) -> IsolatedBenchmarkTiming:
        """Settle clocks, returning the warmup outcome without a rank sample."""
        ...

    def measure(
        self,
        index: int,
        warmup_ms: int,
        rep_ms: int,
        l2_flush_mode: str | None = None,
    ) -> IsolatedBenchmarkTiming:
        """Median of one ``warmup_ms``+``rep_ms`` steady window of finalist
        ``index``; ``None`` when no reading could be taken. ``l2_flush_mode``
        names the window's L2 regime, else the measurer's own."""
        ...


class _WorkerFinalSelectionMeasurer:
    """Times finalists in the killable benchmark worker (one long-lived
    process, so a hung finalist is reaped instead of hanging the search).
    With ``private_copies`` every finalist reads its own argument copies,
    which are released when the phase ends. With ``release_l2_pins`` the
    finalists share the worker's cached arguments and every window first
    displaces the L2 lines that earlier ones pinned
    (``PopulationBasedSearch._final_selection_shares_arguments``)."""

    def __init__(
        self,
        provider: LocalBenchmarkProvider,
        fns: Sequence[Callable[..., object]],
        *,
        private_copies: bool,
        timeout_s: float,
        l2_flush_mode: str | None = None,
        desc: str = "Final selection",
        central_mean: bool = False,
        release_l2_pins: bool = False,
    ) -> None:
        assert not (private_copies and release_l2_pins)
        self.provider = provider
        self.release_l2_pins = release_l2_pins
        # read the event-timed ``call`` windows by their central mean
        # (``PopulationBasedSearch._final_selection_reads_central_mean``)
        self.central_mean = central_mean
        self.fns = list(fns)
        self.private_copies = private_copies
        self.slots: list[int | None] = [
            index if private_copies else None for index in range(len(self.fns))
        ]
        self.timeout_s = timeout_s
        self.l2_flush_mode = l2_flush_mode
        # what the worker's timer really does with L2: do_bench honours the
        # regime, the wall-clock bench (do_bench_generic) always flushes
        self.regime_label = (
            "call (wall clock, always flushed)"
            if provider._subprocess_benchmark_uses_wall_clock()
            else l2_flush_mode or "call"
        )
        self.desc = desc

    def __enter__(self) -> Self:
        self.provider.begin_phase_benchmark_cache(self.fns)
        return self

    def __exit__(self, exc_type: object, *exc_info: object) -> None:
        self.provider.release_phase_benchmark_cache(release_worker=exc_type is None)
        # The worker stays up for later phases; its private argument copies
        # (up to half of the free device memory) must not. A worker that
        # raised on the way out (hung, died) is not asked to release them.
        if self.private_copies and exc_type is None:
            self.provider.release_private_argument_copies()

    def warm(self, index: int, duration_ms: int) -> IsolatedBenchmarkTiming:
        return self._window(
            index,
            warmup=duration_ms,
            rep=1,
            desc=f"{self.desc} warmup",
            l2_flush_mode=untraced_regime(self.l2_flush_mode),
        )

    def measure(
        self,
        index: int,
        warmup_ms: int,
        rep_ms: int,
        l2_flush_mode: str | None = None,
        *,
        fixed_repetitions: int | None = None,
    ) -> IsolatedBenchmarkTiming:
        return self._window(
            index,
            warmup=warmup_ms,
            rep=rep_ms,
            desc=self.desc,
            l2_flush_mode=l2_flush_mode or self.l2_flush_mode,
            fixed_repetitions=fixed_repetitions,
        )

    def _window(
        self,
        index: int,
        *,
        warmup: int,
        rep: int,
        desc: str,
        l2_flush_mode: str | None = None,
        fixed_repetitions: int | None = None,
    ) -> IsolatedBenchmarkTiming:
        benchmark = self.provider.benchmark_isolated
        if fixed_repetitions is not None:
            benchmark = functools.partial(
                benchmark, fixed_repetitions=fixed_repetitions
            )
        if self.central_mean and l2_flush_mode == "call":
            benchmark = functools.partial(benchmark, central_mean=True)
        if self.release_l2_pins:
            benchmark = functools.partial(benchmark, release_l2_pins=True)
        try:
            results = benchmark(
                [self.fns[index]],
                warmup=warmup,
                rep=rep,
                desc=desc,
                args_slots=[self.slots[index]],
                timeout=self.timeout_s,
                l2_flush_mode=l2_flush_mode,
            )
        except InputBankMemoryError as error:
            if not self.private_copies:
                raise
            self.provider.disable_private_argument_copies(index, str(error))
            raise _RetryWithoutPrivateCopies from error
        except BenchmarkWorkerUnkillable as error:
            # the batch held this one finalist
            error.fn_index = index
            # the calling loop sets batch_results (empty here) where it is read
            raise
        if results is None:
            return None
        return results[0]


class _InProcessFinalSelectionMeasurer:
    """Times finalists in the autotuning process with the backend's steady
    bench; ``args_by_fn`` holds each finalist's (possibly private) arguments.
    With ``pristine``, the caller's arguments, every window starts on their
    values: the finalists of a per-call flushed selection share one clone of
    the arguments the kernel writes
    (``PopulationBasedSearch._final_selection_shares_arguments``), and a
    window must not be timed on what the rivals' windows left in it. The
    values are copied into the clone, whose addresses the finalists share,
    and the window runs on tensor objects of its own on that memory
    (``kernel_args._alias``): what a finalist's host code does to an
    argument's layout (``out.t_()``) stays in its window.
    (The worker's job clones those arguments anew for every window.)"""

    def __init__(
        self,
        fns: Sequence[Callable[..., object]],
        args: _PrivateBenchmarkArgs | Sequence[object],
        steady_bench: Callable[..., float | tuple[float, ...]],
        *,
        process_group_name: str | None,
        log: AutotuningLogger,
        l2_flush_mode: str | None = None,
        timer_kwargs: Mapping[str, object] | None = None,
        central_mean: bool = False,
        release_l2_pins: bool = False,
        pristine: Sequence[object] | None = None,
    ) -> None:
        self.fns = list(fns)
        # What a window copies to start on the caller's values: the storages
        # of the shared clone with the caller's they were cloned from
        # (``pristine``; ``kernel_args._clone_restore_pairs``).
        self.restored: list[tuple[torch.Tensor, torch.Tensor]] = []
        # Whether a window runs on tensor objects of its own.
        self.window_objects = False
        if pristine is not None and not isinstance(args, _PrivateBenchmarkArgs):
            self.restored = _clone_restore_pairs(args, pristine)
            self.window_objects = True
        # What the steady bench takes for a per-call flushed window besides
        # the window: the graph replays of a search that settled on them
        # (``PopulationBasedSearch._replay_timer_kwargs``), so its finalists
        # are read on the timer that ranked its candidates. Another regime's
        # windows are timed as that regime says.
        self.timer_kwargs = dict(timer_kwargs or {})
        # (only the CUDA event timer's ``call`` windows are read that way,
        # and only between events: a search that settled on graph replays
        # reads its finalists from them, ``timer_kwargs``, as it read its
        # candidates)
        self.central_mean = (
            central_mean and steady_bench is do_bench and not self.timer_kwargs
        )
        # (only that timer knows the pins: the finalists of a per-call
        # flushed selection share ``args``,
        # ``PopulationBasedSearch._final_selection_shares_arguments``)
        self.release_l2_pins = release_l2_pins and steady_bench is do_bench
        # the private clones stay alive (with their sacrificial clone) until exit
        self.args: _PrivateBenchmarkArgs | Sequence[object] | None = args
        self.args_by_fn: list[Sequence[object]] = (
            list(args.by_member)
            if isinstance(args, _PrivateBenchmarkArgs)
            else [args] * len(self.fns)
        )
        self.steady_bench = steady_bench
        self.process_group_name = process_group_name
        self.log = log
        # Only the shared timers know the L2 regimes; a backend's own steady
        # bench (Metal) times in its one regime, and the wall-clock bench
        # (Pallas) accepts the regime but always flushes.
        self.l2_flush_mode = (
            l2_flush_mode if steady_bench in (do_bench, do_bench_generic) else None
        )
        if steady_bench is do_bench:
            self.regime_label = l2_flush_mode or "call"
        elif steady_bench is do_bench_generic:
            self.regime_label = "call (wall clock, always flushed)"
        else:
            self.regime_label = "backend bench"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, *exc_info: object) -> None:
        for fn in self.fns:
            clear_jit_fast_path_caches(fn, self.log)
        self.args_by_fn = []
        self.args = None
        self.restored = []

    def warm(self, index: int, duration_ms: int) -> IsolatedBenchmarkTiming:
        return self._bench(index, duration_ms, 1)

    def measure(
        self,
        index: int,
        warmup_ms: int,
        rep_ms: int,
        l2_flush_mode: str | None = None,
    ) -> IsolatedBenchmarkTiming:
        return self._bench(index, warmup_ms, rep_ms, l2_flush_mode=l2_flush_mode)

    def _bench(
        self,
        index: int,
        warmup_ms: int,
        rep_ms: int,
        l2_flush_mode: str | None = None,
    ) -> float:
        args = self.args_by_fn[index]
        if self.window_objects:
            args = _map_tensor_leaves(args, _alias)
        run = functools.partial(self.fns[index], *args)
        kwargs: dict[str, object] = {}
        # a timer that knows the regimes takes the window's, else its own
        if self.l2_flush_mode is not None:
            regime = l2_flush_mode or self.l2_flush_mode
            kwargs["l2_flush_mode"] = regime
            if regime == "call":
                kwargs.update(self.timer_kwargs)
        central = self.central_mean and kwargs.get("l2_flush_mode") == "call"
        if self.release_l2_pins:
            kwargs["release_l2_pins"] = True
        for target, source in self.restored:
            target.copy_(source)
        try:
            timing = self.steady_bench(
                run,
                warmup=warmup_ms,
                rep=rep_ms,
                return_mode="all" if central else "median",
                process_group_name=self.process_group_name,
                **kwargs,
            )
        finally:
            clear_jit_fast_path_caches(self.fns[index], self.log)
        if central:
            return positive_central_mean(cast("Sequence[float]", timing))
        if isinstance(timing, tuple):
            timing = timing[0]
        return float(timing)


class PopulationBasedSearch(BaseSearch):
    """
    Base class for search algorithms that use a population of configurations.

    Attributes:
        population (list[PopulationMember]): The current population of configurations.
        flat_spec (list[ConfigSpecFragment]): The flattened configuration specification.
    """

    # Harness-grade final selection policy, resolved from the effort profile
    # of ``settings.autotune_effort`` (full effort only; the lower efforts
    # keep the single-pass final verification). It is a benchmarking policy
    # rather than a search-algorithm knob, so it is not a constructor
    # argument and ``_final_rebenchmark_cache_policy`` carries it.
    final_selection: FinalSelectionConfig | None = None
    _compiler_refinement_keys: tuple[str, ...] = ()

    # The first compile error of the last benchmarked batch (None when every
    # config compiled), for the initial population's summary line.
    _last_batch_first_error: Exception | None = None
    # Set while the initial population is benchmarked (see
    # ``_initial_population_batch``): the batch methods keep their signatures
    # for callers that stub them and read the phase from here.
    _benchmarking_initial_population: bool = False
    # Whether this search starts from what earlier searches of its kernel returned,
    # and what they returned, newest first, while a cache runs it
    # (``LocalAutotuneCache._run_search``). A ``from_best_available`` population
    # looks for cached configs by itself.
    starts_from_earlier_winners: bool = False
    _earlier_winners: Sequence[Config] = ()
    # What only those gave the initial population.
    _given_by_earlier_searches: Sequence[PopulationMember] = ()
    # The promoted compiler default as this search times it, where the
    # backend has its kernel run the final selection's rounds
    # (``_resolve_defending_default``; set by ``_prepare``), and the
    # generated source of that config, by which a search that drops source
    # aliases knows the default's kernel (``_stands_for_defending_default``;
    # learned in ``_settle_benchmarked_members``, by such a search alone).
    _defending_default: Config | None = None
    _defending_source: str | None = None

    # ``Backend.autotune_short_kernel_below_us`` of the kernel's backend, read
    # at construction: a search whose initial population's best config reads
    # below this many microseconds times every later candidate from the CUDA
    # activity trace (``_settle_candidate_timer``), and one that times its
    # candidates in this process from batched graph replays, below this or a
    # replay batch's kernel time, whichever is larger
    # (``_settle_on_graph_replays``). ``None``: the backend
    # names no bound, and the event timer reads every kernel. An algorithm
    # that reads no initial population (``benchmark_initial_population``; the
    # LLM-guided search times every batch as it comes) never reaches that
    # choice and keeps the event timer whatever the bound.
    short_kernel_below_us: float | None = None
    # Whether this search settled on the trace timer: its candidates and
    # re-timings are then kernel durations from the trace, a pattern search
    # counts steps within their repeatability as ties
    # (``PatternSearch._reading_tolerance``), and the early stop of a
    # differential-evolution search counts a move of the best within it as
    # no improvement (``DifferentialEvolutionSearch._stop_tolerance``).
    traces_candidates: bool = False
    # Whether this search settled on batched CUDA graph replays
    # (``_settle_on_graph_replays``): the timer of a short kernel's search
    # whose candidates are not timed in the benchmark worker, where the
    # trace timer cannot run, and on ROCm of one whose worker cannot trace.
    # Its candidates, re-timings and final selection are then read from
    # replays, and its steps within their repeatability are ties as on the
    # trace (``reads_kernel_durations``).
    replays_candidates: bool = False
    _candidate_timer_settled: bool = False
    # Whether this search kept the CUDA event timer because its initial
    # population's best config reads at or above the bound of its timer
    # choice (``_settle_candidate_timer``: ``short_kernel_below_us``, and
    # for a search that times its candidates in this process no less than
    # a replay batch's kernel time): an event step is then small against a
    # reading, and the final selection ranks its finalists per call with
    # CUDA events, read by their central mean, where the backend names the
    # trace for the kernels the events cannot tell apart
    # (``_events_rank_finalists``). Never set on a search that settled on
    # the trace or on graph replays, and cleared ahead of the final
    # verification when the search's best reading has come under that
    # bound since (``_events_still_resolve``), which
    # ``_events_resolve_above_us`` keeps for it, in microseconds.
    events_resolve_candidates: bool = False
    _events_resolve_above_us: float = 0.0

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        *,
        finishing_rounds: int = 0,
    ) -> None:
        """
        Initialize the PopulationBasedSearch object.

        Args:
            kernel: The kernel to be tuned.
            args: The arguments to be passed to the kernel.
            finishing_rounds: Number of finishing rounds to run after the main search.
        """
        super().__init__(kernel, args)
        self.finishing_rounds = finishing_rounds
        self.final_selection = self._final_selection_from_settings(self.settings)
        self.population: list[PopulationMember] = []
        # Population members corresponding to compiler-seeded configs from
        # ``ConfigSpec.compiler_seed_configs``.  Tracked separately so the
        # final-pick verification phase can re-include them as candidates
        # even when the surrogate-driven search has pruned them away from
        # ``self.population``.
        self._compiler_seed_members: list[PopulationMember] = []
        self._best_available_seed_configs: list[Config] = []
        # Those of them this search does not time as they were given, option
        # for option: their transfer onto its flat fields raised, so it
        # started without them, or left the config without an option they
        # name or with another value for it, so it started from that config.
        # (An option the transfer leaves out may be one the seed names at
        # its default: such a seed counts here too.)
        self.untimed_best_available_seeds: list[Config] = []
        self._selected_member: PopulationMember | None = None
        # The member that holds each kernel this search has timed, by the
        # ``id`` of its compiled function (the member keeps it alive), where
        # the search drops source aliases. Filled where members are settled
        # (``_settle_benchmarked_members``) and read through
        # ``_kernel_holder``. A holder stays here after it has left the
        # population and the final selection's history, so the search can
        # always name the config that stands for a kernel it timed and the
        # reading that kernel has now.
        self._kernels: dict[int, PopulationMember] = {}
        self._terminal_refinement_members: (
            MutableMapping[Config, PopulationMember] | None
        ) = None
        self.config_gen: ConfigGeneration = self.config_spec.create_config_generation(
            overrides=self.settings.autotune_config_overrides or None,
            advanced_controls_files=self.settings.autotune_search_acf or None,
            process_group_name=kernel.env.process_group_name,
            compiler_coverage_enabled=not self.settings.disable_autotuner_heuristics,
        )
        if self.settings.autotune_config_filter is not None:
            # A seed that the user's filter drops or rewrites starts no
            # search. Which seeds those are is the filter's answer when the
            # population is benchmarked (``benchmark_batch``), and the
            # filter may keep state, so it is not asked before: a backend
            # that leaves random draws out of the initial population behind
            # its seeds keeps every draw of this search
            # (``ConfigGenerationExtension.admits_random_initial_flat``).
            self.config_gen.search_filters_configs = True
        self._compiler_refinement_keys = (
            self.config_spec.search_surface.compiler_refinement_keys
        )
        self.short_kernel_below_us = (
            self.config_spec.backend.autotune_short_kernel_below_us(self.config_spec)
        )

    def _prepare(self) -> None:
        super()._prepare()
        if (
            self._terminal_refinement_members is None
            and self._compiler_refinement_enabled()
        ):
            # Reuse measured successes and remember failed trials, including
            # configurations pruned from the final-selection shortlist.
            # The provider and effective verification policy are available now.
            # Leave any independent terminal-refinement registry intact.
            self._terminal_refinement_members = ConfigCache()
        self._defending_default = self._resolve_defending_default()
        self._defending_source = None

    @staticmethod
    def _as_asked(
        members: Sequence[PopulationMember],
    ) -> list[tuple[PopulationMember, Config]]:
        """Each of ``members`` with its config as it is now.  A batch leaves it with
        the one that the user's ``autotune_config_filter`` makes of that."""
        return [(member, _stored_config(member.config.config)) for member in members]

    def _time_earlier_winners(
        self,
        members: list[PopulationMember],
        visited: MutableSet[Config] | None,
        asked: Iterable[Config],
    ) -> tuple[list[tuple[PopulationMember, Config]], ...]:
        """Time what earlier searches of the kernel returned, behind ``members``, the
        first configs of this search (it asked for ``asked``), which are those it times
        without them.  Returns the newest and the others, each with the config that was
        asked for.  They join ``members`` and ``visited``, and the choice of the
        candidates' timer in between (``_settle_candidate_timer``) can take configs out
        of both.

        The newest is timed also when ``autotune_budget_seconds`` is spent, and ahead of
        that choice, which it can decide: the first configs of a search can all take
        155 us, and it 34 us.

        The others follow the choice, if a config ran by then, and get the share of what
        is left that a batch of the initial population gets.  Ahead of it, 20 slow ones
        take the time in which the new timer reads the first configs again, and a budget
        that ends there costs the search a new benchmark worker, about 10 s.  In front
        of the search's own configs, they take a short budget whole, and it returns one
        of them."""
        if not self._earlier_winners:
            return [], []
        tried = ConfigSet([*asked, *(member.config for member in members)])
        pairs = self.config_gen.user_seed_flat_config_pairs(self._earlier_winners)
        given: tuple[list[tuple[PopulationMember, Config]], ...] = ([], [])
        for newest, winners in ((True, pairs[:1]), (False, pairs[1:])):
            self._hold_earlier_winners([config for _flat, config in winners], members)
            batch: list[PopulationMember] = []
            for flat, _config in winners:
                member = self.make_unbenchmarked(flat)
                if member is not None and member.config not in tried:
                    tried.add(member.config)
                    batch.append(member)
            if batch and (newest or not self._autotune_budget_exceeded()):
                for member, config in self._time_winners(batch, members, newest):
                    given[0 if newest else 1].append((member, config))
                    members.append(member)
                    # (the user's filter can make an older one of the newest)
                    tried.add(member.config)
                    if visited is not None:
                        visited.add(config)
            if newest:
                self._settle_candidate_timer(members, visited)
        return given

    def _hold_earlier_winners(
        self, winners: Sequence[Config], members: Sequence[PopulationMember]
    ) -> None:
        """Called before ``winners`` are timed.  Those among ``members`` already were.
        A search that pins finalists pins them here."""

    def _time_winners(
        self,
        batch: list[PopulationMember],
        members: Sequence[PopulationMember],
        newest: bool,
    ) -> list[tuple[PopulationMember, Config]]:
        """Time ``batch``, the newest earlier winner or the others, behind ``members``.
        Returns those that were attempted."""
        winners = self._as_asked(batch)
        provider = self.benchmark_provider
        exceeded = provider.budget_exceeded_fn
        initial = self._benchmarking_initial_population
        # (each of the two batches has a budget of its own)
        self._benchmarking_initial_population = False
        provider.renders_one_in_worker = True
        try:
            if newest:
                provider.set_budget_exceeded_fn(lambda: False)
            with (
                contextlib.nullcontext()
                if newest
                else self._initial_population_budget(batch, "Earlier winners", 0)
            ):
                self.benchmark_population(
                    batch,
                    desc="Newest earlier winner" if newest else "Earlier winners",
                    raise_if_no_viable_config=False,
                    earlier=members,
                )
        finally:
            provider.set_budget_exceeded_fn(exceeded)
            provider.renders_one_in_worker = False
            self._benchmarking_initial_population = initial
        return [(m, asked) for m, asked in winners if m.perfs and m.status != "skipped"]

    def _default_defends_final_selection(self) -> bool:
        """``Backend.default_defends_final_selection`` of the kernel's
        backend."""
        return self.config_spec.backend.default_defends_final_selection()

    def _defending_finalists(self) -> int:
        """Finalists that run the final selection's rounds whatever their
        rank, beyond the best pinned seed and the incumbent
        (``FinalSelectionConfig.finalists``): the one finalist that stands
        for a defending default's kernel (``_run_final_selection`` takes the
        best ranked)."""
        return 0 if self._defending_default is None else 1

    def _resolve_defending_default(self) -> Config | None:
        """The config the kernel runs without autotuning, in the normalized
        form the population builders benchmark, where a compiler seed was
        promoted to it and the backend has it defend its title in the final
        selection (``Backend.default_defends_final_selection``); else
        ``None``.

        The promoted default is transferred by the transfer of the compiler
        seed it is (``ConfigGeneration.transfer_seed``), under this search's
        fixed overrides, so it is the config that seed is benchmarked as. A
        default the overrides make untransferable defends nothing.

        What defends is the code this config generates, which a search can
        hold under another config (``_stands_for_defending_default``)."""
        if not self._default_defends_final_selection():
            return None
        promoted = self.config_spec.compiler_default_config
        if promoted is None:
            return None
        pair = self.config_gen.transfer_seed(promoted)
        return None if pair is None else pair[1]

    def _stands_for_defending_default(self, member: PopulationMember) -> bool:
        """Whether ``member`` stands for the kernel of the defending
        default: the code the kernel runs without autotuning, which the
        final selection has run its rounds whatever it screens
        (``_run_final_selection``). ``False`` where the backend has no
        default defend (``_resolve_defending_default``).

        In a search that drops source aliases
        (``_collapses_source_aliases``) a kernel is a generated source, and
        this rule reads it as one: the member's compiled function has the
        source that the default's config generates
        (``_defending_source``), whichever config the member is listed
        under. Such a search times a code under one config and
        settles its other configs as aliases, so its final selection can
        hold the default's kernel under another config than the default's:
        one that was timed before the default (a user seed), one that
        repaired a default that failed, one that timed the code again after
        the move to the trace timer dropped it
        (``_move_search_state_to_trace``), another repeat of the code in a
        search that pins no seed, or the config the search ended on. The
        source names the kernel under each of them.

        The search learns that source from a member it settles under the
        default's config, a source alias and a member whose timing failed
        included (``_settle_benchmarked_members``), and renders nothing to
        learn it: a default it never compiled (``autotune_config_filter``
        dropped or rewrote it, the budget skipped it, its compile failed,
        or its population never held it) names no code.

        Without that source, the member under the default's own config
        stands for it, if the search has one. That is the rule of a search
        that keeps its aliases (a backend that does not drop them, several
        argument sets, torch.distributed), where every config is a
        candidate of its own, and it is all there is to go by where the
        backend reports no source for the default's function or the
        default was never compiled.

        The rule does not reach a default whose kernel is no live finalist:
        the search has no reading of its code; it did not shortlist it (a
        search without pinned seeds, or one that holds the code only under
        a config that carries no pin: the config that timed it again after
        the trace move, or a later candidate after a failed default left a
        pattern search); or its timing failed in the selection before the
        rounds. Nor a default the search never compiled: there a finalist
        under another config with the default's code is ranked by its
        screen reading like any other."""
        default = self._defending_default
        if default is None:
            return False
        source = self._defending_source
        if source is not None:
            return self.config_spec.backend.generated_source_hash(member.fn) == source
        return _config_key(member.config) == _config_key(default)

    def _generation_invalid_config_count(self) -> int:
        return self.config_gen.invalid_config_count

    def _search_config_roles(self) -> MutableMapping[Config, str]:
        # The normalized forms the population builders benchmark: the user's
        # seeds, the compiler's seeds and the fragment default (which differs
        # from the execution default whenever a seed is promoted or a knob is
        # overridden). The default's role wins when a seed coincides with it.
        roles: MutableMapping[Config, str] = ConfigCache()
        for _flat, config in self.config_gen.user_seed_flat_config_pairs(
            self._autotune_seed_configs()
        ):
            roles[config] = "user seed config"
        for _flat, config in self.config_gen.seed_flat_config_pairs():
            roles[config] = "compiler seed"
        try:
            default = self.config_gen.unflatten(self.config_gen.default_flat())
        except exc.InvalidConfig:
            # A fragment default the spec refuses to normalize (seen under
            # HELION_INTERPRET=1) is never benchmarked, so it names no role.
            return roles
        roles[default] = "default config"
        return roles

    def _final_rebenchmark_cache_policy(self) -> dict[str, object]:
        policy: dict[str, object] = {
            "enabled": True,
            # 2: the non-isolated finalist shootout uses paired interleaved
            # timing instead of sequential steady windows.
            # 3: an in-process fallback for a mutated-argument kernel gives
            # every finalist private storage, preventing cross-config L2
            # eviction-priority leakage.
            # 4: fresh finalist processes cannot inherit cached argument
            # storage or live allocations from candidates measured earlier
            # in search.
            # 5: isolated finalists read private argument copies in one
            # long-lived worker (fresh processes only when the copies do not
            # fit), and the shortlist is sized to the search's spread.
            # (This policy keys CuTe flash searches alone. What changes the
            # timing of bank cycles only is versioned for every search with
            # rotating banks instead: ``local_cache._BANK_TIMING_VERSION``.)
            "timing_version": 5,
            "top_k": self._final_rebenchmark_top_k(),
            "target_ms": self._final_rebenchmark_target_ms(),
            "isolated": self._final_rebenchmark_use_isolated(),
            "pinned_tolerance": self._final_rebenchmark_pinned_tolerance(),
            "max_spread": self._final_rebenchmark_max_spread(),
            "repeat_cap": os.getenv("HELION_CAP_REBENCHMARK_REPEAT"),
            # The harness-grade final selection replaces the pass above at
            # full effort; like the knobs above it decides which finalist is
            # returned, not which candidates the search visits.
            "final_selection": (
                None
                if self.final_selection is None
                else dataclasses.asdict(self.final_selection)
            ),
        }
        if self._compiler_refinement_keys:
            policy["compiler_refinement"] = compiler_refinement_policy(
                self._compiler_refinement_keys
            )
        if self.final_selection is not None:
            backend_regime = self._backend_final_regime()
            if backend_regime is not None:
                # A backend's own final-selection timer (CuTe: the trace
                # kernel timer) picks other finalists than the search's
                # regime would.
                policy["backend_final_regime"] = backend_regime
            # A promoted default that defends its title in the rounds
            # (``_stands_for_defending_default``) is not part of the policy.
            # This policy keys flash searches, whose kernels have no
            # promoted default (test_cute_mma_dag_flash_default.py asserts
            # it where a heuristic that promotes its seed admits a flash
            # kernel). A result any other kernel cached before that rule
            # stays the winner of the search that made it, so its key stays
            # as well.
            seed_spread = self._final_selection_seed_spread()
            if seed_spread is not None:
                # Which pinned compiler seeds the final selection shortlists
                # (``_shortlisted_pinned``): only on a backend that names a
                # spread, so every other backend's key is what it was.
                policy["seed_cut"] = {
                    "spread": seed_spread,
                    "floor": _FINAL_SELECTION_SEED_FLOOR,
                }
        return policy

    @staticmethod
    def _final_selection_from_profile(
        profile: AutotuneEffortProfile,
    ) -> FinalSelectionConfig | None:
        """The profile's final selection policy with the rounds override."""
        policy = profile.final_selection
        if policy is None:
            return None
        rounds = _env_get_optional_int(_FINAL_SELECTION_ROUNDS_ENV)
        if rounds is not None:
            policy = dataclasses.replace(policy, rounds=max(0, rounds))
        if policy.rounds <= 0:
            return None
        return policy

    @classmethod
    def _final_selection_from_settings(
        cls, settings: Settings
    ) -> FinalSelectionConfig | None:
        return cls._final_selection_from_profile(
            get_effort_profile(settings.autotune_effort)
        )

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        """
        Retrieve extra kwargs from the effort profile for the autotuner.
        """
        finishing_rounds = _env_get_optional_int("HELION_AUTOTUNE_FINISHING_ROUNDS")
        if finishing_rounds is None:
            finishing_rounds = profile.finishing_rounds

        return {
            "finishing_rounds": finishing_rounds,
            **super().get_kwargs_from_profile(profile, settings),
        }

    def _final_selection_enabled(self) -> bool:
        """Whether the final pick runs the interleaved steady-window shootout."""
        return (
            self.final_selection is not None
            and self.settings.autotune_benchmark_fn is None
            and not isinstance(self.benchmark_provider, MultiShapeBenchmarkProvider)
        )

    def _final_selection_shortlist_estimate(self) -> int:
        """Longest shortlist ``final_rebenchmark_best`` can hand the selection:
        the retained ``top_k``, the pinned seeds, the incumbent (appended
        when a later phase re-timed it above the shortlist's numbers), a
        followed kernel's releasing twin (``_twin_survivors``) and the
        family quota's representatives where the spec names family knobs."""
        return (
            self._final_rebenchmark_top_k()
            + len(self._pinned_finalist_configs)
            + 1
            + self._twin_survivors()
            + self._final_selection_sizing_policy().family_finalists
        )

    def _twin_survivors(self) -> int:
        """1 for a followed kernel whose backend can name a releasing twin
        for its spec (``Backend.names_releasing_twins``), else 0: the
        finalist ``_releasing_twins`` may add and the rounds keep."""
        from .._compiler.backend_registry import get_backend_class

        if not self._followed_in_sequence:
            return 0
        backend = get_backend_class(self.settings.backend)
        return int(backend.names_releasing_twins(self.config_spec))

    def _final_selection_family_keys(self) -> tuple[str, ...]:
        """The config knobs whose values pick a distinct kernel body
        (``ConfigSpec.final_selection_family_keys``); empty when the surface
        names none, which disables the final selection's family quota."""
        return tuple(self.config_spec.final_selection_family_keys)

    def _final_selection_burst_tiebreak_eligible(
        self,
        regime: str,
        second: str | None,
        policy: FinalSelectionConfig,
    ) -> bool:
        """Whether ``policy`` in ``regime`` (with second L2 regime ``second``)
        can run the rotating-bank rested burst tie-break column."""
        return (
            second is None
            and policy.tiebreak_rounds > 0
            and regime == "off"
            and self._input_bank_count > 1
            and (
                policy.warmup_ms > _BURST_TIEBREAK_WARMUP_MS
                or policy.rep_ms > _BURST_TIEBREAK_REP_MS
            )
        )

    def _final_selection_tiebreak_window_s(
        self, policy: FinalSelectionConfig
    ) -> float | None:
        """Per-window duration of the second column for budget sizing, or
        ``None`` when the second column uses full steady windows."""
        # (the backend's regime as the selection takes it, like the sizing
        # policy's: ``_final_backend_regime``)
        backend_regime = self._final_backend_regime()
        regime = final_selection_l2_flush_mode(backend_regime)
        second = final_selection_second_regime(regime, backend_regime)
        if not self._final_selection_burst_tiebreak_eligible(regime, second, policy):
            return None
        burst_ms = _BURST_TIEBREAK_WARMUP_MS + min(
            policy.rep_ms, _BURST_TIEBREAK_REP_MS
        )
        return _BURST_TIEBREAK_IDLE_S + burst_ms / 1000.0 + policy.WINDOW_OVERHEAD_S

    def _final_selection_sizing_policy(self) -> FinalSelectionConfig:
        """The policy the phase is sized by under a budget: the profile's,
        less the second column when neither a second L2 regime
        (``final_selection_second_regime``) nor rotating-bank rested burst
        tie-breaking applies, so a per-call flushed selection (the default)
        neither reserves search time for a column it never takes nor sheds
        rounds to fit one, and less the family quota where the spec names no
        family knob. The cache policy keeps the profile's fields
        (``_final_rebenchmark_cache_policy``), so the key ignores the regime
        environment variables. The regimes are read from the environment and
        the backend here, a superset of what the measurer will honour (an
        upper bound): a timer without regimes (a backend's own bench) still
        reserves the column under ``replay``, and ``kernel`` and ``call``
        reserve a second column for each other without asking the worker
        whether it can trace (``_traceable``: the probe is a profiling session
        in the worker that times the search, so only the selection itself and
        the timer choice of a search that would move,
        ``_settle_candidate_timer``, ask).
        """
        policy = self.final_selection
        assert policy is not None
        # (the backend's regime as the selection takes it:
        # ``_final_backend_regime``)
        backend_regime = self._final_backend_regime()
        regime = final_selection_l2_flush_mode(backend_regime)
        second = final_selection_second_regime(regime, backend_regime)
        if (
            policy.tiebreak_rounds > 0
            and second is None
            and not self._final_selection_burst_tiebreak_eligible(
                regime, second, policy
            )
        ):
            policy = dataclasses.replace(policy, tiebreak_rounds=0)
        # the family quota admits nothing where the spec names no family knob
        if policy.family_finalists > 0 and not self._final_selection_family_keys():
            policy = dataclasses.replace(policy, family_finalists=0)
        return policy

    def _budget_reserve_seconds(self) -> float:
        budget = self.settings.autotune_budget_seconds
        if budget is None or not self._final_selection_enabled():
            return 0.0
        most = _FINAL_SELECTION_RESERVE_FRACTION * budget
        provider = self.benchmark_provider
        if (
            most < self._minimum_final_selection_seconds()
            and isinstance(provider, LocalBenchmarkProvider)
            and not provider.compiles_ahead
        ):
            # Not enough for any selection, which would then be skipped: 8 of 30
            # seconds in which nothing ran.  (A precompile pool's batch, once
            # started, finishes in them.)
            return 0.0
        policy = self._final_selection_sizing_policy()
        return min(
            policy.estimated_seconds(
                self._final_selection_shortlist_estimate(),
                self._defending_finalists(),
                twins=self._twin_survivors(),
                tiebreak_window_s=self._final_selection_tiebreak_window_s(policy),
            ),
            most,
        )

    def _minimum_final_selection_seconds(self) -> float:
        if not self._final_selection_enabled():
            return 0.0
        sizing = self._final_selection_sizing_policy()
        smallest = sizing.budget_ladder()[-1]
        return smallest.estimated_seconds(
            self._final_selection_shortlist_estimate(),
            self._defending_finalists(),
            twins=self._twin_survivors(),
            tiebreak_window_s=self._final_selection_tiebreak_window_s(sizing),
        )

    def _final_selection_plan(self, shortlist: int) -> FinalSelectionConfig | None:
        """The policy sized to the budget left when the phase starts.

        Without a budget the profile's policy runs as is. Rank 0's plan is
        used on every rank so the ranks take the same windows together.
        """
        policy = self.final_selection
        assert policy is not None
        budget = self.settings.autotune_budget_seconds
        if budget is not None and self._autotune_budget_start is not None:
            remaining = budget - (time.perf_counter() - self._autotune_budget_start)
            sizing = self._final_selection_sizing_policy()
            defending = self._defending_finalists()
            twins = self._twin_survivors()
            tb_window_s = self._final_selection_tiebreak_window_s(sizing)
            plan = sizing.fit_to_seconds(
                remaining,
                shortlist,
                defending,
                twins=twins,
                tiebreak_window_s=tb_window_s,
            )
            if plan is None:
                smallest = sizing.budget_ladder()[-1].estimated_seconds(
                    shortlist,
                    defending,
                    twins=twins,
                    tiebreak_window_s=tb_window_s,
                )
                self.log(
                    f"Final selection skipped: {remaining:.0f}s of the "
                    f"{budget}s budget remain, less than the {smallest:.0f}s of "
                    "its smallest plan; returning the search's best."
                )
                policy = None
            elif plan != sizing:
                dropped_second = (
                    ", no burst tiebreak" if tb_window_s is not None else ", one regime"
                )
                self.log(
                    f"Final selection sized to the {remaining:.0f}s left of the "
                    f"{budget}s budget: up to "
                    f"{plan.finalists(shortlist, defending, twins=twins)} finalists x "
                    f"{plan.rounds} rounds"
                    + (", no screen" if sizing.screens(shortlist) else "")
                    + (
                        dropped_second
                        if plan.tiebreak_rounds == 0 < sizing.tiebreak_rounds
                        else ""
                    )
                    + (
                        ", no thermal warmup"
                        if plan.thermal_warmup_ms == 0 < sizing.thermal_warmup_ms
                        else ""
                    )
                )
                policy = plan
            # else the whole plan fits: the profile's policy runs as is (any
            # second column the sizing left out cannot run in this regime or
            # bank mode anyway)
        return sync_object(
            policy, process_group_name=self.kernel.env.process_group_name
        )

    def _warn_ignored_final_rebenchmark_envs(self) -> None:
        """Say once that the single-pass knobs do not steer the selection."""
        global _final_selection_ignored_envs_warned
        if _final_selection_ignored_envs_warned:
            return
        ignored = [name for name in _FINAL_SELECTION_IGNORED_ENVS if name in os.environ]
        if not ignored:
            return
        _final_selection_ignored_envs_warned = True
        self.log.warning(
            f"{', '.join(ignored)} only steer the single-pass final verification; "
            "the full-effort final selection ignores them (set "
            f"{_FINAL_SELECTION_ROUNDS_ENV}=0 to run that verification instead)."
        )

    def _collapses_source_aliases(self) -> bool:
        """Whether this search drops source aliases: the backend asks for it
        (``Backend.collapses_generated_source_aliases``) and the search's
        provider reports aliases (``BenchmarkProvider.settles_source_aliases``).

        Such a search counts an alias as the kernel it repeats.  The alias
        has that kernel's reading (``_settle_benchmarked_members``), a
        re-timing times the config that holds the kernel once and never the
        alias (``_rebenchmark_kernels``), two configs of one kernel compare
        equal (``compare``), and the alias takes no entry in the history the
        final selection draws its shortlist from (a pinned one passes its
        pin to the kernel's config), so the final selection times a kernel
        under one config.  The pattern and LFBO searches also drop a
        generation's new aliases from the population, so no search path and
        no polish round moves to one, and start one path per kernel; with
        the copies gone the LFBO polish descent crosses to new code that
        reads level with its incumbent, within
        ``LFBOPatternSearch.polish_patience``.  Aliases that stay members
        until the final selection: those of an initial population, and of
        the differential-evolution and LLM-guided searches.

        A multi-shape search reports no joint aliases. Each config keeps
        its own joint result and its own place on the shortlist.
        During verification a child can share a timing between configs
        that emit identical code on its input.
        With torch.distributed initialized, providers also report no
        aliases. Every rank times every config to keep the benchmark
        collectives in order.
        """
        return bool(
            self.config_spec.backend.collapses_generated_source_aliases(
                self.config_spec
            )
            and self.benchmark_provider.settles_source_aliases()
        )

    def _is_source_alias(self, member: PopulationMember) -> bool:
        """Whether ``member`` repeats the generated source of an earlier
        candidate of this run, in a search that drops such aliases."""
        return member.status == "deduplicated" and self._collapses_source_aliases()

    def _without_source_aliases(
        self,
        members: list[PopulationMember],
        benchmarked: Sequence[PopulationMember],
    ) -> list[PopulationMember]:
        """``members`` without the source aliases among the just benchmarked
        ``benchmarked``.

        An alias is an earlier candidate's code under another config: its
        reading is that candidate's (``_settle_benchmarked_members``), so
        keeping it would let a search path move to code it already has and
        fill the final selection's shortlist with copies of one kernel.
        Members benchmarked earlier stay, aliases included (an initial
        population keeps its own; a verification still times their kernel
        once: ``_rebenchmark_kernels``).
        """
        aliases = {
            id(member) for member in benchmarked if self._is_source_alias(member)
        }
        if not aliases:
            return members
        return [member for member in members if id(member) not in aliases]

    def _kernel_holder(
        self, member: PopulationMember, among: Sequence[PopulationMember] = ()
    ) -> PopulationMember:
        """The member that holds ``member``'s kernel: the one place that
        says which config stands for a kernel and has its reading.

        Where the search drops source aliases, an alias is another config of
        a kernel an earlier candidate produced and holds that candidate's
        compiled function (the ``fn`` of a ``"deduplicated"`` result), so
        several members can be configs of one kernel (an initial population
        keeps its aliases).  One of them holds it: it is the member a
        re-timing times, its reading is the kernel's, and its config is the
        kernel's entry in the final selection.

        It is the member with the function that is no alias: one among
        ``among`` where the members at hand hold the kernel themselves (a
        batch with the config that was timed, a list with the final
        selection's entry of the kernel), else the member the search first
        timed it under (``_kernels``), wherever that member is now.  Where
        the search knows the kernel under no such config, the first alias of
        it stands in.  A member that is no alias holds its own kernel, as
        does every member of a search that keeps its aliases.
        """
        if not self._is_source_alias(member):
            return member
        stand_in = None
        for other in among:
            if other.fn is member.fn:
                if not self._is_source_alias(other):
                    return other
                if stand_in is None:
                    stand_in = other
        return self._kernels.get(id(member.fn)) or stand_in or member

    def _kernels_of(
        self, members: Sequence[PopulationMember]
    ) -> list[PopulationMember]:
        """The members that hold the kernels of ``members``, each once, in
        the order of ``members``."""
        kernels = {
            id(kernel): kernel
            for kernel in (self._kernel_holder(member, members) for member in members)
        }
        return [*kernels.values()]

    def _one_member_per_kernel(
        self, members: Sequence[PopulationMember]
    ) -> list[PopulationMember]:
        """``members`` with one member for each kernel, in their order: the
        one that holds the kernel where ``members`` has it, else the first
        config of it.  (A search path that started from a second config of a
        kernel would generate that kernel's neighborhood again, and a final
        selection that held one would time the kernel twice.)"""
        listed = {id(member) for member in members}
        kept: dict[int, PopulationMember] = {}
        for member in members:
            holder = self._kernel_holder(member, members)
            kept.setdefault(id(holder), holder if id(holder) in listed else member)
        return [*kept.values()]

    def _settle_benchmarked_members(
        self,
        members: Sequence[PopulationMember],
        batch: Sequence[PopulationMember],
    ) -> None:
        """What every member takes once it has a result: ``members`` of the
        just benchmarked ``batch``, or earlier members that a result of it
        repaired.

        A member with a kernel of its own holds that kernel from here on
        (``_kernels``) and is recorded for the final selection
        (``_record_benchmarked_member``).  A source alias is not recorded:
        the history already holds its code under the config that holds the
        kernel.  It takes the reading that kernel has now in place of the
        provider's record of the kernel's first reading (every verification
        has re-timed the kernels near the best since).

        A pinned alias passes its pin to the kernel's config.  A pinned
        config (a compiler seed, the default) reaches the final selection
        whatever the search read for it; one that repeats an earlier
        candidate's code takes no entry there, since the kernel would be
        screened twice (``_refresh_benchmarked_members_after_rebenchmark``),
        so the kernel keeps its place in the final selection whichever of its
        configs was benchmarked first.

        A member under the defending default's config tells a search that
        drops aliases which generated source is the default's
        (``_stands_for_defending_default``): the source of its compiled
        function. An alias has the function of the kernel it repeats, a
        member whose timing failed has its own, and a config that was never
        compiled (filtered, skipped by the budget, a compile error) has
        none.
        """
        collapse = self._collapses_source_aliases()
        default = self._defending_default
        if collapse and default is not None:
            default_key = _config_key(default)
            for member in members:
                if _config_key(member.config) != default_key:
                    continue
                source = self.config_spec.backend.generated_source_hash(member.fn)
                if source is not None:
                    self._defending_source = source
        aliases = []
        for member in members:
            if self._retire_if_faulted(member):
                continue
            if self._is_source_alias(member):
                aliases.append(member)
                continue
            if collapse and member.perfs and math.isfinite(member.perf):
                holder = self._kernels.get(id(member.fn))
                # (an alias stands in until the search times the kernel
                # under a config of its own)
                if holder is None or self._is_source_alias(holder):
                    self._kernels[id(member.fn)] = member
            self._record_benchmarked_member(member)
        for alias in aliases:
            kernel = self._kernel_holder(alias, batch)
            if kernel is alias:
                self._kernels.setdefault(id(alias.fn), alias)
                continue
            if kernel.perfs:
                alias.perfs[-1] = kernel.perf
            if (
                alias.config in self._pinned_finalist_configs
                and not self._is_source_alias(kernel)
            ):
                self._pin_finalist(
                    kernel.config,
                    compiler_seed=alias.config not in self._explicit_finalist_configs,
                )
                self._record_best_member_for_config(
                    self._pinned_finalist_members, kernel.config, kernel
                )

    def _simplified_selected_config(self, best: Config) -> Config:
        """``best``, or a simpler config of the same kernel that the backend
        proposes (``Backend.simplified_selected_config``; CuTe: without the
        load-eviction policies the generated code does not depend on), where
        the search drops source aliases.

        Such a search times a kernel under the first config that produced
        its source, so the selection can carry settings that leave no trace
        in the code.  The backend proposes simpler configs and each is
        rendered; one is taken only when its generated source hash is that
        of the kernel the search measured for its selection (the compiled
        function of the member it holds for ``best``), so the returned
        config is the measured kernel.

        Where candidates render in forked workers (fork mode on a backend
        that renders in workers, which rendered candidates of this search;
        their number is ``LocalBenchmarkProvider.comparison_render_jobs``)
        and no ``autotune_config_filter`` is set (a worker would render a
        proposal before the filter, which may keep state, is asked about it
        in its turn), the proposals are rendered in waves: each wave renders
        the backend's next proposal here while the workers render the
        proposals it asks next if the answers go as guessed, and a proposal
        takes a worker's answer only where the backend asks it in turn
        (``speculative_questions.answer_in_waves``).  The backend sees the
        answers it would see one proposal at a time, so the config returned
        is the one it returns then, and the filters see the same proposals
        in the same order.  A worker's answer compares the hash of its
        source (``Backend.rendered_source_hash``); without one, or where
        the worker's render failed, was not taken, or the kernel's shape
        state has moved since the worker's fork, the proposal is rendered
        here in its turn.  A config returned on a worker's answer is
        rendered here once more and returned only when that render has the
        selected code too, so the returned config runs from this process's
        own render, as it does without workers.  A proposal the backend's
        checks rule out by its config alone gets no worker, and the rest
        of a wave is not waited for where the backend's procedure ends
        before it or the budget is used up.  Workers that
        fail are logged at debug level, and after a few waves in a row in
        which workers failed and none rendered they are given up
        (``LocalBenchmarkProvider.render_for_comparison``): the remaining
        proposals are rendered here.  A render here counts toward the
        longest render, which sets the workers' deadline.  Without workers
        every proposal is rendered here.

        A proposal is a candidate config like any other, and the rules for
        one are applied in one place each, to every proposal:

        - It passes the user's ``autotune_config_filter`` and the backend's
          viability check before it is compiled and stands for the selection
          only as it was proposed.  The filters see a copy, and the config
          they return has to be the proposal: a filter that rewrites its
          argument, in place or into another config, has asked for other
          code than the one that was proposed.
        - Every render is compile work, which ``autotune_budget_seconds``
          covers: none starts once the budget is used up, nor a wait for a
          worker, and the answer of a worker's render is used only where
          its wait ended before the budget ran out; the proposals accepted
          until then stand.  (A config accepted on a worker's answer stands
          once it is rendered here too, above: where the budget is used up
          first, the selection is kept.)
        - A render that fails is no kernel: that proposal is not taken.  The
          failure is never raised and is handled as the search handles a
          candidate that fails to compile: the compiler's output is
          captured, and the failure is logged by its classification, not at
          all under ``autotune_ignore_errors``.

        The search returns only a config this step accepted: a backend that
        answers with one it did not ask about gets the selection back.  Not
        for a multi-shape search or in a process with torch.distributed
        initialized (one render does not speak for every shape or rank;
        neither drops aliases, ``_collapses_source_aliases``), not under
        user overrides (their values stay as given), not inside
        ``find_handoff``, whose session confirms the configs that were
        measured, and not in a search whose config only seeds another
        search (``_simplifies_selected_config``).
        """
        if (
            not self._simplifies_selected_config
            or not self._collapses_source_aliases()
            or self.settings.autotune_config_overrides
            or _active_handoff.get() is not None
        ):
            return best
        backend = self.config_spec.backend
        # The kernel that was measured: the member the search holds for its
        # selection.
        searched = self._selected_member
        if searched is None or _config_key(searched.config) != _config_key(best):
            searched = self._benchmarked_members.get(best)
        if searched is None:
            return best
        selected = backend.generated_source_hash(searched.fn)
        if selected is None:
            return best
        accepted: set[Hashable] = set()
        provider = self.benchmark_provider

        def note_render(started: float) -> None:
            # A render here counts toward the longest render, which sets the
            # render workers' deadline (an open wave's too).
            if isinstance(provider, LocalBenchmarkProvider):
                provider.note_render(time.perf_counter() - started)

        def renders_selected_source(candidate: Config) -> bool:
            if self._autotune_budget_exceeded():
                return False
            started = time.perf_counter()
            try:
                with capture_output():
                    compiled = self.kernel.compile_config(candidate, allow_print=False)
            except Exception as error:
                note_render(started)
                # As for a search candidate that fails to compile: no kernel.
                log_candidate_compile_failure(
                    self.log,
                    self.settings,
                    backend,
                    error,
                    f"Not taking {candidate} in place of the selected config: "
                    "rendering it to compare the generated sources failed",
                )
                return False
            note_render(started)
            return backend.generated_source_hash(compiled) == selected

        def passes_filters(candidate: Config) -> bool:
            # The filters get a copy, and what they return is compared with
            # the proposal as the backend made it: its key is taken first,
            # since an opaque value of the copy (a list subclass, say) is
            # the proposal's own, which a filter could edit in place.
            # (a proposal is no candidate of the search: one the filters
            # drop takes no "filtered" trial row)
            key = _config_key(candidate)
            passing, _indices = self._apply_config_filter(
                [_stored_config(candidate.config)], record_trace=False
            )
            return bool(passing) and _config_key(passing[0]) == key

        def same_source(candidate: Config) -> bool:
            if not passes_filters(candidate) or not renders_selected_source(candidate):
                return False
            accepted.add(_config_key(candidate))
            return True

        # The user's filter is asked about each proposal in its turn and may
        # keep state, so it cannot be asked ahead: with one, no worker
        # renders a proposal before the filter has seen it.
        jobs = (
            provider.comparison_render_jobs()
            if isinstance(provider, LocalBenchmarkProvider)
            and self.settings.autotune_config_filter is None
            else 0
        )
        # Proposals whose answer came from a worker's render.
        by_workers: set[Hashable] = set()
        if jobs < 1:
            simplified = backend.simplified_selected_config(
                self.config_spec, best, same_source
            )
        else:
            assert isinstance(provider, LocalBenchmarkProvider)
            # The kernel's shape state at each worker's fork.
            forked: dict[Hashable, object] = {}
            counts = {"waves": 0, "worker renders": 0}

            def answer(candidate: Config, rendered: bool | None) -> bool:
                # A worker's render answers as this process's would where
                # the state that renders read is still the one it forked
                # with; else the proposal is rendered here.
                key = _config_key(candidate)
                if rendered is None or forked[key] != provider.render_state():
                    return same_source(candidate)
                if not passes_filters(candidate):
                    return False
                if rendered:
                    accepted.add(key)
                    by_workers.add(key)
                return rendered

            def render(
                wave: list[Config], meanwhile: Callable[[], bool]
            ) -> list[bool | None]:
                counts["waves"] += 1
                said: list[bool | None] = [None] * len(wave)
                # A proposal the backend's checks rule out by its config
                # alone gets no worker: in its turn the filters drop it
                # without a render, as without workers.  None gets one once
                # the budget is used up (``rendering`` was asked before the
                # procedure ran on to this wave).
                admitted = (
                    []
                    if self._autotune_budget_exceeded()
                    else [
                        index
                        for index, candidate in enumerate(wave)
                        if self._backend_admits(candidate)
                    ]
                )
                with provider.render_for_comparison(
                    [wave[index] for index in admitted]
                ) as renders:
                    if not meanwhile():
                        # The procedure ended on the answer here: closing
                        # the pool stops the workers, whose renders it would
                        # not read.
                        return said
                    for taken, index in enumerate(admitted):
                        # Once the budget is used up no wait for a worker
                        # starts and no worker's answer is used, as no
                        # render starts here: closing the pool stops the
                        # rest, and their proposals are answered in their
                        # turn as one at a time, with no render.  (A wait
                        # the budget runs out in ends as it would, its
                        # answer unused.)
                        if self._autotune_budget_exceeded():
                            break
                        future = renders.take(taken)
                        if self._autotune_budget_exceeded():
                            break
                        candidate = wave[index]
                        forked[_config_key(candidate)] = future.forked_shape_state
                        if future.status == "ok" and future.code is not None:
                            counts["worker renders"] += 1
                            source_hash = backend.rendered_source_hash(future.code)
                            future.code = None
                            if source_hash is not None:
                                said[index] = source_hash == selected
                return said

            simplified = answer_in_waves(
                functools.partial(
                    backend.simplified_selected_config, self.config_spec, best
                ),
                best,
                width=jobs,
                answer=answer,
                render=render,
                rendering=lambda: (
                    not self._autotune_budget_exceeded()
                    and provider.comparison_render_jobs() >= 1
                ),
            )
            self.log.debug(
                f"Simplifying the selected config took {counts['waves']} waves "
                f"of renders of up to {jobs} workers each and "
                f"{counts['worker renders']} worker renders in all"
            )
        if _config_key(simplified) == _config_key(best):
            return best
        if _config_key(simplified) not in accepted:
            self.log.warning(
                "Keeping the selected config as it is: the backend proposed "
                f"{simplified} in its place without asking whether it "
                "renders to the selected code"
            )
            return best
        if _config_key(simplified) in by_workers and not renders_selected_source(
            simplified
        ):
            # Returned, a config runs from this process's own render, as one
            # the procedure rendered here does.
            self.log(
                f"Keeping the selected config as it is: {simplified}, which a "
                "render worker rendered to the selected code, did not render "
                "to it here (or the autotune budget was used up first)"
            )
            return best
        self.log(
            "Returning a simpler config with the selected config's generated "
            f"code: {simplified} (selected as {best})"
        )
        # The run's records name the returned config and keep the ones the
        # kernel was measured under. The trace's trial rows are keyed by the
        # configs the search timed: the kernel's is the config that holds it
        # (the selection itself can be a config that was never timed: the
        # finishing phase ends on a minimized one). The final selection's
        # rows are keyed by the configs it timed, the selection among them.
        holder = self._kernels.get(id(searched.fn))
        self._selected_config_measured_as = best if holder is None else holder.config
        selection = self._autotune_metrics.final_selection
        if selection is not None:
            # (only a run with the record computes the ids)
            measured_id = canonical_config_id(best)
            if selection.get("selected_config_id") == measured_id:
                selection["measured_config_id"] = measured_id
                selection["selected_config_id"] = canonical_config_id(simplified)
        # The returned config stays linked to the measured kernel.
        self._selected_member = dataclasses.replace(
            searched,
            config=simplified,
            flat_values=self.config_gen.flatten(simplified),
            perfs=[*searched.perfs],
        )
        return simplified

    @property
    def best(self) -> PopulationMember:
        """
        Retrieve the best configuration in the population.

        Returns:
            The best population member.
        """
        return min(self.population, key=performance)

    @best.setter
    def best(self, value: PopulationMember) -> None:
        """Replace the current best member in the population."""
        idx = min(range(len(self.population)), key=lambda i: self.population[i].perf)
        self.population[idx] = value

    def capture_compiler_seed_members(
        self, members: Sequence[PopulationMember]
    ) -> None:
        """Record which ``members`` came from compiler-seeded configs (TPU only).

        Only the TPU/Pallas final-pick consumes this, so it's a no-op elsewhere.
        Matches members against ``config_gen.seed_flat_config_pairs()`` so the
        final-pick phase can re-include a seed even if the search later prunes it.
        """
        self._compiler_seed_members = []
        if not self._final_pick_supported():
            return
        try:
            seed_pairs = self.config_gen.seed_flat_config_pairs()
        except Exception:
            return
        if not seed_pairs:
            return
        seed_flats: list[FlatConfig] = [flat for flat, _config in seed_pairs]
        for member in members:
            if member.flat_values in seed_flats:
                self._compiler_seed_members.append(member)

    def benchmark_flat(self, flat_values: FlatConfig) -> PopulationMember:
        """
        Benchmark a flat configuration.

        Args:
            flat_values: The flat configuration values.

        Returns:
            A population member with the benchmark results.
        """
        canonical_flat, config = self.config_gen.canonicalize_flat(flat_values)
        member = PopulationMember(_unset_fn, [], canonical_flat, config)
        self.benchmark_population([member], desc="Benchmarking")
        return member

    def benchmark_flat_batch(
        self,
        to_check: list[FlatConfig],
        *,
        random_fallback_target: int | None = None,
    ) -> list[PopulationMember]:
        """
        Benchmark multiple flat configurations in parallel.

        For an ordinary batch the returned list preserves positional
        correspondence with ``to_check``.  Invalid configurations that cannot
        be unflattened are represented as ``PopulationMember`` objects with
        ``perf == inf`` and ``status == "error"`` (they are not benchmarked).

        Inside :meth:`_initial_population_batch` (or with a
        ``random_fallback_target``) ``to_check`` is the initial population and
        is benchmarked through :meth:`benchmark_initial_population` (budget
        share, the drop of never-attempted configs, the summary line, the
        random fallback when a target is given, and the search's choice of
        its candidates' timer, which can read the members again, drop the
        ones the trace timer cannot read and leave one whose re-timing
        failed with an infinite reading).

        Args:
            to_check: A list of flat configurations to benchmark.
            random_fallback_target: When given, ``to_check`` is a seed-only
                initial population; see :meth:`benchmark_initial_population`.

        Returns:
            For an ordinary batch, one population member per entry in
            ``to_check`` in order.  For the initial population, the members
            that were attempted (never-attempted configs are dropped, random
            fallback members appended, and configs that a search settling on
            the trace timer could not read there are dropped), followed by
            the invalid entries; the positions no longer correspond to
            ``to_check``.
        """
        initial_population = (
            self._benchmarking_initial_population or random_fallback_target is not None
        )
        from ..runtime.config import Config

        valid: list[PopulationMember] = []
        invalid: list[PopulationMember] = []
        result: list[PopulationMember] = []
        for flat in to_check:
            m = self.make_unbenchmarked(flat)
            if m is not None:
                valid.append(m)
                result.append(m)
            else:
                invalid.append(
                    PopulationMember(
                        _unset_fn, [float("inf")], flat, Config(), status="error"
                    )
                )
                result.append(invalid[-1])

        if not initial_population:
            self.benchmark_population(valid)
            return result
        self.benchmark_initial_population(
            valid, random_fallback_target=random_fallback_target
        )
        return [*valid, *invalid]

    def make_unbenchmarked(self, flat_values: FlatConfig) -> PopulationMember | None:
        """
        Create a population member with unbenchmarked configuration.  You
        should pass the result of this to benchmark_population.

        Args:
            flat_values: The flat configuration values.

        Returns:
            A population member with undefined performance, or None if the
            configuration is invalid.
        """
        try:
            canonical_flat, config = self.config_gen.canonicalize_flat(flat_values)
        except exc.InvalidConfig:
            self.config_gen.invalid_config_count += 1
            return None
        if not self._backend_config_is_viable(config):
            self.config_gen.invalid_config_count += 1
            return None
        return PopulationMember(_unset_fn, [], canonical_flat, config)

    def _pad_initial_population_with_unique_random(
        self,
        population: Sequence[FlatConfig],
        target: int,
        *,
        generation: ConfigGeneration | None = None,
        keep_every_draw: bool = False,
    ) -> list[FlatConfig]:
        """Pad an initial population with normalized, unique random configs.

        The pad draws starting points for an iterative search, so a draw the
        backend declines (``ConfigGenerationExtension.
        admits_random_initial_flat``) leaves its slot empty, as it does in
        ``ConfigGeneration.random_population_flat``: the result is then
        shorter than ``target``. ``keep_every_draw`` pads with every draw
        instead, for the fallback whose seeds all failed."""
        generation = self.config_gen if generation is None else generation
        result: list[FlatConfig] = []
        seen: MutableSet[Config] = ConfigSet()
        invalid = 0
        duplicate = 0
        declined = 0

        def append_if_valid(flat: FlatConfig) -> None:
            nonlocal invalid, duplicate
            try:
                canonical_flat, config = generation.canonicalize_flat(flat)
            except exc.InvalidConfig:
                invalid += 1
                return
            if not self._backend_config_is_viable(config):
                invalid += 1
                return
            if config in seen:
                duplicate += 1
                return
            seen.add(config)
            result.append(canonical_flat)

        for flat in population:
            append_if_valid(flat)

        attempts = 0
        max_attempts = max(64, max(0, target - len(result)) * 64)
        while len(result) + declined < target and attempts < max_attempts:
            attempts += 1
            flat = generation.random_flat()
            if not (
                keep_every_draw or generation.extension.admits_random_initial_flat(flat)
            ):
                declined += 1
                continue
            append_if_valid(flat)

        if len(result) + declined < target:
            self.log(
                "Generated only "
                f"{len(result)}/{target} unique valid initial population configs "
                f"after {attempts} random attempts "
                f"({invalid} invalid, {duplicate} duplicate)."
            )
        if declined:
            self.log(
                f"Left {declined} initial population slots empty: the backend "
                "declines those random draws."
            )
        if attempts or invalid or duplicate:
            self.log(
                f"Initial population after unique random padding: {len(result)} total"
            )
        return result

    def _replace_backend_rejected_initial_configs(
        self,
        population: Sequence[FlatConfig],
        target: int,
    ) -> list[FlatConfig]:
        """Refill only when backend screening rejects an initial candidate."""
        for flat in population:
            try:
                _canonical_flat, config = self.config_gen.canonicalize_flat(flat)
            except exc.InvalidConfig:
                continue
            if not self._backend_config_is_viable(config):
                return self._pad_initial_population_with_unique_random(
                    population, target
                )
        return list(population)

    def _generate_best_available_population_flat(
        self, *, generation: ConfigGeneration | None = None
    ) -> list[FlatConfig]:
        """
        Generate initial population using default config, explicit seed configs,
        and cached configs.

        Starts with explicit seed configs, compiler-owned seed configs,
        caller-provided best-available seeds, and the default configuration,
        then adds up to MAX_BEST_AVAILABLE_CONFIGS matching cached configs from
        previous runs. Seeds are tried before the raw default so backend-promoted
        fast paths (for example CuTe flash attention) are benchmarked first even
        when the seed is not also promoted to
        ``ConfigSpec.compiler_default_config``. Explicit seed configs are not
        suppressed by cache-skip settings. No random configs are added.

        A config the spec refuses is left out, the default included (under
        an override its other fields do not go with:
        ``ConfigGeneration.default_flat_config_pair``).

        Returns:
            A list of unique FlatConfig values for the initial population:
            the default where the spec accepts it, plus any valid unique
            explicit/compiler seed configs and up to
            autotune_best_available_max_configs cached configs. Empty where
            the default is refused and the kernel has no seed and no cached
            config: a caller that pads the start with random configs fills
            it with them, and one that does not tries its random fallback
            where it has one, and logs a line when it continues with it
            (``benchmark_initial_population``).
        """
        projected = generation is not None and generation._initial_sampling
        generation = self.config_gen if generation is None else generation
        max_configs = self.settings.autotune_best_available_max_configs

        seen: MutableSet[Config] = ConfigSet()
        result: list[FlatConfig] = []
        pinned_configs: MutableSet[Config] = ConfigSet()
        # (the user's and the caller's seeds and the autotuning reference
        # config, also where a compiler seed names the same config:
        # ``pin_finalist_config``)
        explicit_configs: MutableSet[Config] = ConfigSet()

        # User seed configs are explicit requests, so try them before compiler-owned
        # seeds, the raw default, and cached configs while still deduplicating
        # normalized configs.
        for flat, transferred_config in generation.user_seed_flat_config_pairs(
            self._autotune_seed_configs(), self.log
        ):
            explicit_configs.add(transferred_config)
            if transferred_config not in seen:
                seen.add(transferred_config)
                pinned_configs.add(transferred_config)
                result.append(flat)

        # Compiler-owned seeds come from ConfigSpec.compiler_seed_configs;
        # they encode backend/compiler heuristics and complement user seed configs.
        # Keep them before the raw fragment default so expensive fallback defaults
        # cannot starve a known fast compiler seed in FROM_BEST_AVAILABLE mode.
        for flat, transferred_config in generation.seed_flat_config_pairs(self.log):
            if transferred_config not in seen:
                seen.add(transferred_config)
                pinned_configs.add(transferred_config)
                result.append(flat)

        for config in self._best_available_seed_configs:
            # Transferred as a compiler or user seed is: a config is legal
            # with options this search has no coordinate for and may not
            # be without them, and is then logged and skipped. Whoever
            # handed the seed over reads here that this search never timed
            # it (``LLMSeededSearch``).
            pair = generation.transfer_seed(
                config, log_func=self.log, label="explicit seed config"
            )
            if pair is None:
                self.untimed_best_available_seeds.append(config)
                continue
            flat, transferred_config = pair
            if any(
                key not in transferred_config
                or _config_value_key(transferred_config[key])
                != _config_value_key(value)
                for key, value in config.config.items()
            ):
                # The search starts from the seed without an option it
                # has no coordinate for, or with another value for one
                # by the identity configs are told apart by: another
                # config than the one handed over, which it then never
                # times.
                self.untimed_best_available_seeds.append(config)
            explicit_configs.add(transferred_config)
            if transferred_config not in seen:
                seen.add(transferred_config)
                pinned_configs.add(transferred_config)
                result.append(flat)

        # (no default where the spec refuses it, under an override its other
        # fields do not go with: the seeds and the cached configs remain)
        default = generation.default_flat_config_pair(self.log)
        if default is not None:
            default_flat, default_config = default
            explicit_configs.add(default_config)
            if default_config not in seen:
                seen.add(default_config)
                pinned_configs.add(default_config)
                result.append(default_flat)
        if isinstance(self.args, _MultiShapeAutotuneArgs) and self.args.block_bounds:
            for original, destination in (
                (pinned_configs, self._pinned_finalist_configs),
                (explicit_configs, self._explicit_finalist_configs),
            ):
                for config in original:
                    fitted = self.args.fit_seed(self.config_spec, config)
                    if fitted is not None:
                        destination.add(fitted)
        else:
            self._pinned_finalist_configs.update(pinned_configs)
            self._explicit_finalist_configs.update(explicit_configs)
        self.log("Starting with seed/default configs")

        cached_entries = (
            self._find_similar_cached_configs(
                max_configs,
                config_spec_hash=self.config_spec.projected_cache_fingerprint_hash(
                    advanced_controls_files=self.settings.autotune_search_acf or None
                ),
            )
            if projected
            else self._find_similar_cached_configs(max_configs)
        )

        if cached_entries:
            self.log.debug(
                f"Found {len(cached_entries)} cached config(s) from previous runs"
            )

        duplicates = 0
        for i, entry in enumerate(cached_entries):
            try:
                self.log.debug(f"Cached config {i + 1}: {entry.config}")
                flat = entry.to_mutable_flat_config()
                if projected:
                    flat, transferred_config = generation.projected_cache_flat_pair(
                        flat
                    )
                else:
                    transferred_config = generation.unflatten(flat)
                if transferred_config in seen:
                    duplicates += 1
                    self.log.debug(
                        f"Cached config {i + 1} is a duplicate, skipping: {transferred_config}"
                    )
                    continue
                seen.add(transferred_config)
                result.append(flat)
                self.log.debug(
                    f"Cached config {i + 1} (transferred): {transferred_config}"
                )
            except (
                ValueError,
                TypeError,
                KeyError,
                AssertionError,
                exc.InvalidConfig,
            ) as e:
                self.log(f"Failed to transfer cached config {i + 1}: {e}")
                continue

        if duplicates > 0:
            self.log.debug(f"Discarded {duplicates} duplicate config(s)")

        self.log(f"Seed/default/cache population: {len(result)} total")

        return result

    def _append_compiler_coverage(
        self, population: list[FlatConfig], *, use_cache: bool
    ) -> list[FlatConfig]:
        from .compiler_coverage import append_compiler_coverage

        def cached_configs() -> list[Config]:
            if not use_cache:
                return []
            result: list[Config] = []
            for entry in self._find_similar_cached_configs(
                self.settings.autotune_best_available_max_configs
            ):
                try:
                    result.append(
                        self.config_gen.strict_unflatten(entry.to_mutable_flat_config())
                    )
                except (
                    exc.InvalidConfig,
                    ValueError,
                    TypeError,
                    KeyError,
                    AssertionError,
                ) as error:
                    self.log(
                        f"Failed to transfer expanded coverage cache config: {error}"
                    )
            return result

        result, outcomes = append_compiler_coverage(
            population,
            self.config_gen,
            cached_configs=cached_configs,
            pin=functools.partial(self.pin_finalist_config, compiler_seed=True),
        )
        self.compiler_coverage_outcomes = outcomes
        for outcome in outcomes:
            self.log.debug(
                f"Compiler coverage {outcome.mechanism} ({outcome.origin}): "
                f"{outcome.outcome}; requested={outcome.requested}, effective={outcome.effective}"
            )
        return result

    def set_best_available_seed_configs(
        self,
        configs: Sequence[Config],
    ) -> None:
        self._best_available_seed_configs = list(configs)
        self.untimed_best_available_seeds = []

    def benchmark_population(
        self,
        members: list[PopulationMember],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
        earlier: Sequence[PopulationMember] = (),
    ) -> list[PopulationMember]:
        """
        Benchmark multiple population members in parallel.  Members should be created with make_unbenchmarked.

        Inside :meth:`_initial_population_batch` the batch runs under the
        initial population's share of the autotune budget
        (``_initial_population_budget``).

        Args:
            members: The list of population members to benchmark.
            desc: Description for the progress bar.
            raise_if_no_viable_config: See :meth:`BaseSearch.benchmark_batch`.
            earlier: Members of batches before this one that the population does not
                hold yet. One that failed takes the reading of a config of this batch
                that has its code.
        """
        initial_population = self._benchmarking_initial_population
        budget = (
            self._initial_population_budget(members)
            if initial_population
            else contextlib.nullcontext()
        )
        with budget:
            results = self.benchmark_batch(
                [m.config for m in members],
                desc=desc,
                raise_if_no_viable_config=raise_if_no_viable_config,
            )
        if initial_population:
            # For the batch summary (see ``_benchmark_initial_batch``).
            self._last_batch_first_error = (
                self.benchmark_provider.batch_first_compile_error
            )
        for member, result in zip(members, results, strict=True):
            member.config = result.config
            member.flat_values = self.config_gen.flatten(result.config)
            member.perfs.append(result.perf)
            member.fn = result.fn
            member.status = result.status
            member.compile_time = result.compile_time
            if self.reads_kernel_durations and member.status == "deduplicated":
                # Settled with a copy of its kernel's reading: no reading of
                # this member's own, and no pair with the first one it takes
                # (``rereading_spread``).
                member.timer_readings_from = len(member.perfs)
        self._settle_benchmarked_members(members, members)
        repairs = self.benchmark_provider.take_effective_source_repairs()
        if repairs:
            self._apply_effective_source_repairs(repairs, [*members, *earlier])
        return members

    @contextlib.contextmanager
    def _initial_population_batch(self) -> Iterator[None]:
        """Mark the batches run inside as the initial population.

        :meth:`benchmark_population` then runs under the population's budget
        share and :meth:`benchmark_flat_batch` routes through
        :meth:`benchmark_initial_population`; both keep their signatures.
        """
        previous = self._benchmarking_initial_population
        self._benchmarking_initial_population = True
        try:
            yield
        finally:
            self._benchmarking_initial_population = previous

    def _initial_population_floor(self, total: int) -> int:
        """Leading configs of an initial batch the budget share never cuts.

        A CuTe flash population opens with the structural coverage design,
        one witness per ordinary leaf (and a second for the qualification);
        cutting into those rows would leave the structural qualification to
        re-probe the missing leaves outside the share, or to fail when the
        budget is not actually spent. Other surfaces have no floor.
        """
        if total <= 0 or not self.config_spec.cute_flash_search_enabled:
            return 0
        return min(
            total, self.config_gen.extension.structural_qualification_prefix_count()
        )

    def _untuned_configs(self) -> list[Config]:
        """The search's default config and the one the kernel runs with untuned (a
        promoted seed's, say), as the search's members hold them."""
        pairs = (
            self.config_gen.default_flat_config_pair(),
            self.config_gen.transfer_seed(self.config_spec.default_config()),
        )
        return [pair[1] for pair in pairs if pair is not None]

    @contextlib.contextmanager
    def _initial_population_budget(
        self,
        members: Sequence[PopulationMember],
        name: str = "Initial population",
        floor: int | None = None,
    ) -> Iterator[None]:
        """Cut the initial population to what its share of the budget affords.

        Only under ``autotune_budget_seconds``, and only without a precompile
        pool: there the configs are loaded and timed one at a time, so the cost per
        config is known after the first few and a cut wastes no more than what
        render workers have compiled ahead (with a pool the whole batch is
        precompiled first and keeps the
        global budget check with its first-measurement exemption). The
        provider asks the installed budget hook before each config; this hook
        adds the population's own limit to the global one. Once two configs
        (and ``floor``, or the surface's own, ``_initial_population_floor``) have been
        attempted and one config has been measured successfully, the average
        wall time per config after the first measured one predicts whether the
        next one would push the batch past its share; if so the population stops
        there, logged once with the measured cost. The share is
        ``_INITIAL_POPULATION_BUDGET_FRACTION`` of what is left of the search
        phase (the budget minus the final-selection reserve) when the first config
        has been measured: that one also waits for the benchmark worker, which
        takes five to ten seconds to start, and none behind it does. (A random
        fallback batch has its own share by the same rule; where a config was
        measured before it, its first attempt starts the count.) The configs never
        attempted come back ``skipped`` and the caller drops them. A population that
        fits its share is untouched, so cheap kernels keep their full population
        and search trajectory.

        Where the configs are timed in the order in which their workers finish,
        those that compile sooner can overtake the ones an untuned kernel would run
        (``_untuned_configs``), and a search that skips them can end on a slower one.
        So the provider makes one attempt at each of those that still wait when the
        share or the whole budget is spent, and at no other (``last_attempts``).
        """
        budget = self.settings.autotune_budget_seconds
        start = self._autotune_budget_start
        provider = self.benchmark_provider
        if (
            budget is None
            or start is None
            or not isinstance(provider, LocalBenchmarkProvider)
            or provider.compiles_ahead
        ):
            yield
            return
        search_end = start + budget - self._budget_reserve_seconds()
        total = len(members)
        if floor is None:
            floor = self._initial_population_floor(total)
        phase_start = time.perf_counter()
        metrics = self._autotune_metrics
        cut = False
        # When the first config had been measured, and the attempts until then.
        warm: tuple[float, int] | None = None

        def exceeded() -> bool:
            nonlocal cut, warm
            if self._autotune_budget_exceeded() or cut:
                return True
            attempted = provider.batch_configs_started
            # The cut only ever follows a measured config: with nothing
            # measured the provider would attempt a few more anyway, and
            # the message below is only logged when it stops the batch.
            if metrics.num_successful_candidate_measurements == 0 or attempted == 0:
                return False
            now = time.perf_counter()
            if warm is None:
                warm = now, attempted
            if attempted < 2 or provider.batch_leading_configs_started < floor:
                return False
            since, before = warm
            if attempted == before:
                return False
            deadline = since + _INITIAL_POPULATION_BUDGET_FRACTION * (
                search_end - since
            )
            per_config = (now - since) / (attempted - before)
            if now + per_config <= deadline:
                return False
            cut = True
            self.log(
                f"{name} cut to {attempted} of {total} configs: "
                f"{per_config:.1f}s per config (compile and benchmark) against "
                f"the {deadline - phase_start:.0f}s that it may take of the "
                f"{budget}s budget; the search goes on from the configs measured "
                "so far."
            )
            return True

        previous = provider.budget_exceeded_fn
        provider.set_budget_exceeded_fn(exceeded)
        provider.last_attempts = self._untuned_configs()
        try:
            yield
        finally:
            provider.set_budget_exceeded_fn(previous)
            provider.last_attempts = ()

    def _benchmark_initial_batch(
        self,
        members: list[PopulationMember],
        *,
        desc: str,
        raise_if_no_viable_config: bool,
        visited: MutableSet[Config] | None,
    ) -> None:
        """Benchmark one batch of the initial population under its budget share.

        Members the batch never attempted (``skipped``) are removed from
        ``members`` and ``visited`` rather than kept as failures; the batch's
        outcome is summarized in one log line whatever
        ``autotune_ignore_errors`` says.
        """
        started = time.perf_counter()
        with self._initial_population_batch():
            self.benchmark_population(
                members,
                desc=desc,
                raise_if_no_viable_config=raise_if_no_viable_config,
            )
        skipped = [member for member in members if member.status == "skipped"]
        if skipped:
            members[:] = [member for member in members if member.status != "skipped"]
            if visited is not None:
                for member in skipped:
                    visited.discard(member.config)
        attempted = len(members)
        measured = sum(
            1 for member in members if member.perfs and math.isfinite(member.perf)
        )
        elapsed = time.perf_counter() - started
        per_config = f" ({elapsed / attempted:.1f}s per config)" if attempted else ""
        first_error = self._last_batch_first_error
        failed = f"{attempted - measured} failed to compile or run"
        if attempted > measured and first_error is not None:
            failed += f" (first: {type(first_error).__name__}: {first_error})"
        self.log(
            f"{desc}: {measured} of {attempted} configs measured in "
            f"{elapsed:.0f}s{per_config}; {failed}; {len(skipped)} not attempted "
            "within the autotune budget."
        )

    def benchmark_initial_population(
        self,
        members: list[PopulationMember],
        *,
        random_fallback_target: int | None = None,
        visited: MutableSet[Config] | None = None,
        desc: str = "Initial population",
    ) -> list[PopulationMember]:
        """Benchmark the initial population, recovering from an all-failing seed set.

        ``random_fallback_target`` is the number of unique random configs to
        add when ``members`` holds only seed/default/cache configs and none of
        them compiles or runs (for example a backend default config that
        raises ``BackendUnsupported`` for this kernel). It counts configs
        beyond the seeds, so the fallback is the same size however many
        cached configs were seeded. ``None`` keeps the immediate re-raise of
        the compile error, which is right for random populations: their total
        failure already shows the search space is broken, so padding would
        only double the time to the same error. Fallback members are appended
        to ``members`` (and ``visited``) in place; when no fallback config can
        be generated, or the fallback also fails entirely, the compile error
        is raised exactly as for a random population.

        Under ``autotune_budget_seconds`` the population is also cut to what
        its share of the budget affords (``_initial_population_budget``);
        configs the cut (or the budget itself) never attempted are dropped
        from ``members`` and ``visited`` rather than kept as failures, and
        the outcome is summarized in one log line whatever
        ``autotune_ignore_errors`` says.

        What earlier searches of the kernel returned is timed behind it and
        joins ``members``, all but the newest of it behind the choice of the
        timer if a config ran by then (``_time_earlier_winners``).

        Once the population has a reading, the search chooses the timer of
        its candidates (``_settle_candidate_timer``). A search that settles
        on the CUDA activity trace reads every member with a reading within
        reach of the best (``_settled_reach``) once more there, which
        replaces the member's CUDA-event readings, and
        drops from ``members`` and ``visited`` the configs whose kernel the
        trace read in neither of two passes: a caller that kept its own
        list of the population holds configs that are no longer in it. A
        member whose re-timing there leaves a sticky device error reads
        infinite afterwards, whichever timer the search goes on with, and so
        does one whose window on graph replays leaves one when a ROCm search
        settles on them (``_settle_on_graph_replays``). A seed-only
        population that this leaves without a reading takes the random
        fallback, as one whose configs all failed to compile or run does,
        and the fallback is read on the timer the search kept; the seeds
        that ran are quarantined first (``_apply_rebenchmark_timings``), so
        that no reading from before keeps one a finalist.
        """
        asked = self._as_asked(members) if self._earlier_winners else []
        self._benchmark_initial_batch(
            members,
            desc=desc,
            raise_if_no_viable_config=random_fallback_target is None
            and not self._earlier_winners,
            visited=visited,
        )
        ran = [member for member in members if math.isfinite(member.perf)]
        compile_error = (
            self.benchmark_provider.take_no_viable_config_error()
            if self._earlier_winners
            else None
        )
        newest, others = self._time_earlier_winners(
            members, visited, [config for m, config in asked if m.status != "skipped"]
        )
        given = [*newest, *others]
        if compile_error is not None and not any(
            math.isfinite(member.perf) for member, _asked in given
        ):
            # (the error that the batch raises without them)
            if self.benchmark_provider.prelude_failure_cascade() is not None:
                raise exc.NoConfigFound from compile_error
            raise compile_error
        self._given_by_earlier_searches = [member for member, _asked in given]
        if random_fallback_target is None or ran:
            # (Chosen behind the newest earlier winner, if a config ran by then.  An
            # older one can be the first that does.)
            self._settle_candidate_timer(members, visited)
            # Settling can fail the seeds that ran: one whose reading on
            # the new timer left a sticky device error reads infinite from
            # then on. Without a seed left, the search falls back as when
            # none ran, on the timer it kept.
            if random_fallback_target is None or any(
                math.isfinite(member.perf) for member in members
            ):
                return members
            # Each of them is quarantined (readings [inf], status "error",
            # with its aliases and history snapshots), so that no reading
            # from before settling keeps one a finalist beside the fallback.
            self._apply_rebenchmark_timings(
                ran,
                [inf] * len(ran),
                failure_statuses=["error"] * len(ran),
                record_trace=False,
            )
        compile_error = self.benchmark_provider.take_no_viable_config_error()
        seen = (
            ConfigSet(member.config for member in members)
            if visited is None
            else visited
        )
        fallback: list[PopulationMember] = []
        # The padding helper re-adds the seeds first, so pad past them. Every
        # draw is kept: no seed is left for a declined draw to stand behind.
        for flat in self._pad_initial_population_with_unique_random(
            [member.flat_values for member in members],
            len(members) + random_fallback_target,
            keep_every_draw=True,
        ):
            member = self.make_unbenchmarked(flat)
            if member is not None and member.config not in seen:
                seen.add(member.config)
                fallback.append(member)
        if not fallback:
            # Nothing to fall back to: surface the real compile error rather
            # than letting the search end in a generic NoConfigFound.
            if compile_error is not None:
                if self.benchmark_provider.prelude_failure_cascade() is not None:
                    # (Alone, a config may run.)
                    raise exc.NoConfigFound from compile_error
                raise compile_error
            return members
        if ran:
            self.log.warning(
                f"None of the {len(members)} seed/default/cache configs has a "
                "reading left (those that ran failed when the search settled its "
                f"timer); continuing with {len(fallback)} random configs."
            )
        elif members:
            self.log.warning(
                f"None of the {len(members)} seed/default/cache configs compiled "
                "or ran (the backend may not support the default config for "
                f"this kernel); continuing with {len(fallback)} random configs."
            )
        else:
            # (nothing was tried: the default is not valid and the kernel
            # has no seed and no cached config)
            self.log.warning(
                "The start holds no seed, default or cached config; continuing "
                f"with {len(fallback)} random configs."
            )
        self._benchmark_initial_batch(
            fallback,
            desc="Random fallback population",
            raise_if_no_viable_config=True,
            visited=visited,
        )
        members.extend(fallback)
        self._settle_candidate_timer(members, visited)
        return members

    def _times_prelude_cycles(self) -> bool:
        """BenchmarkJob times every window in cycles before checking whether
        the candidate or final selection asked for the activity trace."""
        return (
            self._benchmark_prelude is not None
            and self.settings.autotune_prelude_regime == "cycle"
        )

    def _settle_candidate_timer(
        self,
        members: list[PopulationMember],
        visited: MutableSet[Config] | None = None,
    ) -> None:
        """Choose, once per search, the timer that reads its candidates,
        after the initial population ``members`` was benchmarked.

        A search timed behind a prelude in the cycle regime keeps the
        timer of its initial population. BenchmarkJob reads the difference
        between two timed batches of CUDA graph replays throughout.

        Otherwise the initial population is timed with CUDA events,
        one event pair around each flushed launch, which reads the
        kernel plus the launch latency in the event clock's steps. When the
        backend names a bound (``Backend.autotune_short_kernel_below_us``)
        and the best of those readings is below it, the kernel's configs
        differ by less than that timer resolves, and every reading from here
        on (each candidate, each re-timing) is a kernel duration from the
        CUDA activity trace in the benchmark worker instead
        (``LocalBenchmarkProvider.trace_search_candidates``).

        The choice is the search's, made once, rather than each reading's:
        the trace leaves the launch latency out (4-5 us on a B200), so a
        launch near the bound that picked its timer by its own reading read
        on two scales from call to call (59 or 64 us for one config). A
        search stays on one timer for all its candidates, short or long.
        Where the backend names a bound, a search behind a flushed prelude
        moves to the trace whatever its best reading:
        behind work that the device finishes before the host has queued the
        candidate, an event-timed sample also holds the candidate's launch
        on the host (``do_bench``), which the trace leaves out. So does a
        search whose best config copies operands on the host ahead of its
        kernel (``benchmarking.host_staging_copies``: the CuTe backend's
        staging of a TensorMap-unaligned operand): between events an eager
        call of it holds PyTorch's dispatch of each copy and the host's gap
        to the kernel's launch, tens of microseconds that differ from call
        to call (a GEMM whose launches take 24 us on the device read 68 to
        183 us), so the events rank no config of it; the trace reads its
        graph replay, which keeps the device-side gaps only
        (``benchmarking._launches_several_kernels``).
        The initial population moves with it: every member with a reading
        within the trace's reach (``_settled_reach``: one replay batch of
        kernel time, and beyond it as far as the trace could read a member
        within the re-timing threshold of the best) is read once more, on
        the trace (``_read_on_settled_timer``), before anything compares it
        with a traced candidate, and a member the trace cannot read leaves
        ``members`` and ``visited``. It keeps the events
        when, without a prelude or such copies, the best reading is at or
        above the bound,
        for a ratio objective, in another L2 regime than the per-call flush,
        under ``HELION_BENCHMARK_CUDAGRAPH=1`` (``do_bench`` then times a
        candidate's graph replay and traces nothing), when that worker
        cannot time the re-timings from the trace (``_kernel_timer_usable``: a
        wall-clock worker, a process group, a build without CUDA activity,
        another tool holding the activity API, and ``autotune_benchmark_fn``,
        under which the re-timings run the user's function in this
        process), inside ``find_handoff`` (its session ranks its shortlist
        by, and returns, the readings of every batch it observed, the
        initial population's among them), once ``autotune_budget_seconds``
        is used up (the search then times no further candidate) or when it
        runs out before the population has moved, and when the trace reads
        none of the population's kernels (``_read_on_settled_timer``).

        A search whose population was not timed in a benchmark worker
        cannot trace (a profiling session stays out of this process). It
        moves to batched CUDA graph replays in this process instead, below
        a bound of its own, and at any length where its best config copies
        operands on the host (``_settle_on_graph_replays``). So does a search
        on ROCm, whose build has no trace timer, in its benchmark worker
        and below the backend's bound
        (``_worker_replays_stand_in_for_the_trace``).

        Whether the worker can trace is asked last, of a search that would
        move otherwise. The first answer runs a profiling session in the
        worker, as every traced window does, and a session leaves the
        activity API attached to that process, which slows its later
        launches (``kernel_timer_available``). A search that keeps the
        events for another reason asks nothing of the worker and is timed
        as before. One that keeps them after a session (a worker whose
        trace does not work, a trace that reads none of the population, a
        budget that runs out during the move) gets a new worker process
        first (``LocalBenchmarkProvider.restart_profiled_benchmark_worker``):
        its later candidates are then read by CUDA events as its initial
        population was, not above it (by about 3 us on a B200).

        Source aliases do not move the choice. An alias carries its
        kernel's reading and none of its own, so the best reading is a timed
        kernel's; and it runs no job, so whether the worker's process is up
        after the last candidate is not asked
        (``LocalBenchmarkProvider.benchmark_worker_started``): a population
        whose last timed kernel ran into the timeout and whose remaining
        candidates repeat earlier code settles as any other.
        """
        if (
            self.short_kernel_below_us is None
            or self._candidate_timer_settled
            or not math.isfinite(self.best_perf_so_far)
        ):
            return
        self._candidate_timer_settled = True
        if self._times_prelude_cycles():
            # Probing the profiler would leave it attached and re-read
            # the initial population on the same timer.
            return
        provider = self.benchmark_provider
        # A search without a benchmark worker times in this process, where
        # an event sample holds the launch's host time: its bound is a
        # replay batch's kernel time (``_settle_on_graph_replays``).
        in_process = (
            isinstance(provider, LocalBenchmarkProvider)
            and not provider.benchmark_worker_started()
        )
        bound = (
            max(self.short_kernel_below_us, SEARCH_REPLAY_BATCH_US)
            if in_process
            else self.short_kernel_below_us
        )
        timed = [
            member for member in members if member.perfs and math.isfinite(member.perf)
        ]
        # (the staging counted here is the binding's: its configs all make
        # those copies, or none does.  A copy that one config chooses, the
        # CuTe backend's ``tcgen05_prologue_precopy``, is a launch of that
        # config's ``launch_count`` and is not asked here.)
        copies_operands = bool(timed) and (
            host_staging_copies(min(timed, key=lambda member: member.perf).fn) > 0
        )
        # A kernel long against an event step, read as every search reads
        # one by default (per call flushed, eagerly): the other reasons to
        # keep the events below say that this search cannot trace, not that
        # its events resolve its configs. The bound is this search's: in
        # this process the events resolve no kernel under a replay batch,
        # whether or not the search can move to the replays.
        self.events_resolve_candidates = (
            self.performance_unit == "ms"
            and self._benchmark_prelude is None
            and not copies_operands
            and self.best_perf_so_far * 1000.0 >= bound
            and _resolve_l2_flush_mode(None) == "call"
            and not _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, default=False)
        )
        self._events_resolve_above_us = bound
        if (
            self.performance_unit != "ms"
            # (behind a flushed prelude any length moves to the trace:
            # an event-timed sample there can hold the launch's host time,
            # ``do_bench``)
            # (and so does a call that copies operands on the host ahead of
            # its kernel: between events it holds the host's gaps)
            or not (
                self._benchmark_prelude is not None
                or copies_operands
                or self.best_perf_so_far * 1000.0 < bound
            )
            or _resolve_l2_flush_mode(None) != "call"
            # every candidate would be a graph replay, which is not traced
            or _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, default=False)
            or not isinstance(provider, LocalBenchmarkProvider)
            # a handoff session ranks and returns every reading it observed
            # (``HandoffPoint.measurements``), which none can read again
            or _active_handoff.get() is not None
            # reading the population again is timing work, which the budget
            # covers; a search that is over it times no further candidate
            or self._autotune_budget_exceeded()
        ):
            return
        if in_process:
            # no profiling session may run in this process
            self._settle_on_graph_replays(members, visited, bound)
            return
        # Asked last: the first answer runs a profiling session in the
        # worker (``worker_kernel_timer_available``), which leaves the
        # activity API attached there, and a search that keeps the events
        # for a reason above goes on timing in that worker. (Also False
        # under ``autotune_benchmark_fn``: the re-timings would run the
        # user's function in this process, on its own scale.)
        if not self._kernel_timer_usable():
            # the initial population was read before the probe's session,
            # where it ran one
            provider.restart_profiled_benchmark_worker()
            if _worker_replays_stand_in_for_the_trace():
                self._settle_on_graph_replays(members, visited, bound, in_worker=True)
            return
        best_us = self.best_perf_so_far * 1000.0
        why = (
            f"under {self.short_kernel_below_us:g} us"
            if best_us < self.short_kernel_below_us
            else "behind a benchmark prelude"
            if self._benchmark_prelude is not None
            else "a call that copies operands on the host ahead of its kernel"
        )
        provider.trace_search_candidates = True
        self.traces_candidates = True
        # reading the population again stops when the budget runs out
        with provider.isolated_timings_within_budget():
            moved = self._read_on_settled_timer(members, visited)
        if not moved:
            provider.trace_search_candidates = False
            self.traces_candidates = False
            # the event readings the search keeps were taken before the
            # sessions of the probe and of the windows just tried
            provider.restart_profiled_benchmark_worker()
            reason = (
                "the autotune budget ran out before the CUDA activity trace "
                "had read every initial config"
                if self._autotune_budget_exceeded()
                else "the CUDA activity trace read none of the initial configs"
            )
            self.log(
                f"The best initial config reads {best_us:.1f} us ({why}), but "
                f"{reason}: timing this search's candidates with CUDA events"
            )
            return
        prelude = self._benchmark_prelude
        how = (
            # (``benchmarking.KernelSequenceWork.replayed``: no trace runs)
            "by replays of its sequence's CUDA graphs with and without "
            "them, between CUDA events"
            if prelude is not None and prelude.replayed
            else "by their kernels' durations in the CUDA activity trace"
        )
        self.log(
            f"The best initial config reads {best_us:.1f} us ({why}): timing "
            f"this search's candidates {how}"
        )

    @property
    def _ranks_by_trace(self) -> bool:
        return self.traces_candidates

    @property
    def ranks_by_graph_replays(self) -> bool:
        return self.replays_candidates

    @property
    def reads_kernel_durations(self) -> bool:
        """Whether this search settled on a timer that reads a kernel's
        duration without its launch latency, in steps far below the event
        clock's: the CUDA activity trace (``traces_candidates``; behind a
        sequence that runs from a CUDA graph, that worker timer reads
        replays of the sequence's graphs between events,
        ``benchmarking.KernelSequenceWork.replayed``) or batched graph
        replays (``replays_candidates``). Either resolves steps smaller than
        its readings repeat to, so the paths of such a search count those
        as ties (``pattern_search.trace_tie_tolerance``)."""
        return self.traces_candidates or self.replays_candidates

    def candidate_timer_tick(self, perf: float) -> float:
        """The relative step of a reading of ``perf`` on the timer this
        search settled on (``reads_kernel_durations``): a step of the
        trace's clock, or of one batched-replay sample. Behind a sequence
        that runs from a CUDA graph the worker's windows are differences of
        event readings over a batch of calls, sized so that a sample's step
        is the trace clock's or finer, or, for a call too long to be
        batched that deep, a share of its reading that is under the floor
        of the tie rule (``benchmarking._sequence_batch_min_calls``): the
        larger of the trace's step and that floor bounds it, which is what
        ``pattern_search.trace_tie_tolerance`` takes of this value."""
        if self.replays_candidates:
            return replay_batch_tick(perf)
        if math.isfinite(perf) and perf > 0.0:
            return KERNEL_TRACE_TICK_US / (perf * 1000.0)
        return 0.0

    def _settle_on_graph_replays(
        self,
        members: list[PopulationMember],
        visited: MutableSet[Config] | None,
        bound_us: float,
        *,
        in_worker: bool = False,
    ) -> None:
        """The timer choice of a search whose candidates are timed in this
        process (``_settle_candidate_timer`` found no benchmark worker:
        ``autotune_benchmark_subprocess`` is off, the arguments cannot cross
        the process boundary, or ``torch.distributed`` is initialized) and
        whose best initial config reads below ``bound_us``: the backend's
        bound, and at least one replay batch of kernel time
        (``SEARCH_REPLAY_BATCH_US``). A best config that copies operands on
        the host ahead of its kernel comes here at any length
        (``benchmarking.host_staging_copies``): a replay keeps the
        device-side gaps of its launches only, as the trace's reading of
        such a call does.

        The trace timer runs in the benchmark worker only (a profiling
        session stays attached to its process), so such a search read every
        candidate between two CUDA events around one flushed launch. That
        sample also holds the launch's time on the host whenever the device
        has finished the flush before the launch is queued (``do_bench``),
        which a compiled CuTe launch always has, and in a process like this
        that time is tens of microseconds and moves by several from sample
        to sample. In one GB300 process nine configs of a grouped projection
        that run 35-45 us read 56-61 us, each within +-8 us and in no order
        of their durations, and those of a 20-23 us projection read 62-67
        us; the search returned a three-stage pipeline 15 us behind the best
        config. A kernel of a few hundred microseconds does not hide that
        time either, hence the bound of a batch rather than the backend's.
        From here on the search reads batched CUDA graph replays instead:
        one graph of [flush, launch] pairs against a graph of the flushes
        (``do_bench``'s ``default_cudagraph``), with batches long enough to
        resolve a fraction of a percent (``SEARCH_REPLAY_BATCH_US``). A
        replay holds no host time, and every launch still meets a flushed
        L2: the same configs repeat within 0.3 us there, in the order of
        their durations.

        The initial population moves with it, as to the trace
        (``_read_on_settled_timer``). The search keeps the events where the
        replays cannot be compared with every other reading it takes: a
        kernel with a process group (its ranks launch in lockstep), the
        user's re-timing function, a backend with its own timer, rotating
        input banks, ``HELION_BENCHMARK_CUDAGRAPH=0``, a device without
        CUDA graphs, and a best config whose launch cannot be captured (one
        that synchronizes with the host). A later candidate that cannot be
        captured is read with events, above the replays, never below. A
        re-timing and a final-selection window read a member from a batched
        replay or give it no reading
        (``LocalBenchmarkProvider.replay_timer_kwargs``): the member keeps
        the reading it has, a finalist misses that round, and one member
        without a replay does not put the others of its pass on single
        calls (``interleaved_bench``). A candidate's window starts without
        the L2 lines that earlier windows pinned (``do_bench``); a re-timing
        pass does not displace them between its members, which read with
        the lines any of them pinned (``interleaved_bench``), so a config
        can read lower in a pass than it did as a candidate.
        It keeps them under ``autotune_l2_flush_sweep`` as well: a batch of
        [flush, sweep, launch] against one of [flush, sweep] reads hinted
        launches low, so graph replays are single ones there
        (``_build_batched_replays``), each with its graph launch inside,
        and nothing of what the batches resolve is left.

        With ``in_worker`` it is the choice of a search on ROCm whose
        candidates are timed in the benchmark worker, which cannot trace
        there (``_worker_replays_stand_in_for_the_trace``), and whose best
        initial config reads below the backend's bound (``bound_us``). The
        worker reads the candidates, the re-timings and the final
        selection's per-call flushed windows from the same batched replays
        (``LocalBenchmarkProvider.replay_search_candidates``), with the
        same exceptions, and a wall-clock worker keeps the events. A pass
        of re-timings there asks the budget before each kernel, as on the
        trace (``LocalBenchmarkProvider.isolated_timings_within_budget``).
        Whether the best config's launch can be captured is asked of the
        worker (``LocalBenchmarkProvider.worker_graph_replay_window``), so
        settling captures no graph in this process; a best config whose
        window there leaves a sticky device error is quarantined there and
        then, with its aliases (readings [inf], status "error"). Replays
        are read in this process only by the
        single-pass final verification of a backend that interleaves it
        here (Triton's, ``final_rebenchmark_isolated``), which compares its
        finalists' replays pairwise as it would their events, and by the
        candidates and re-timing passes that the worker cannot take (they
        fall back to this process, ``replay_timer_kwargs``), all on the
        device's one capture stream (``benchmarking._capture_stream``).
        """
        provider = self.benchmark_provider
        assert isinstance(provider, LocalBenchmarkProvider)
        best = min(
            (member for member in members if member.perfs),
            key=lambda member: member.perf,
            default=None,
        )
        if (
            _cudagraph_unavailable_reason() is not None
            or best is None
            or not math.isfinite(best.perf)
            or self._benchmark_prelude is not None
            or self.settings.autotune_l2_flush_sweep
            or self.kernel.env.process_group_name is not None
            or self.settings.autotune_benchmark_fn is not None
            or self._steady_bench() is not do_bench
            or self.config_spec.backend.get_interleaved_bench() is not None
            or self._input_bank_count > 1
            # In this process: not a provider that times in the worker but
            # started none (its re-timings would run there, with CUDA
            # events). In the worker: one whose timer knows the regimes.
            or provider.steady_window_benchmark_available() != in_worker
            or (in_worker and provider._subprocess_benchmark_uses_wall_clock())
        ):
            return
        if in_worker:
            # (asked of the worker that would read the replays: settling
            # captures no graph in this process, ``_capture_stream``)
            window = provider.worker_graph_replay_window(best.fn)
            if (
                isinstance(window, IsolatedBenchmarkFailure)
                and window.status == "error"
            ):
                # A sticky device error is a failure of the kernel: the
                # config, and its aliases, are quarantined there and then
                # (readings [inf], status "error"), so no low-water reading
                # from before keeps it a finalist that the final
                # verification would launch in this process.
                self._apply_rebenchmark_timings(
                    [best], [inf], failure_statuses=["error"], trace_results=[window]
                )
            if not isinstance(window, float):
                return
        elif not graph_replay_reads(
            functools.partial(best.fn, *self._shared_benchmark_args())
        ):
            return
        best_us = self.best_perf_so_far * 1000.0
        why = (
            f"under {bound_us:g} us"
            if best_us < bound_us
            else "a call that copies operands on the host ahead of its kernel"
        )
        provider.replay_search_candidates = True
        self.replays_candidates = True
        with (
            # reading the population again in the worker stops when the
            # budget runs out
            provider.isolated_timings_within_budget()
            if in_worker
            else contextlib.nullcontext()
        ):
            moved = self._read_on_settled_timer(members, visited)
        if not moved:
            provider.replay_search_candidates = False
            self.replays_candidates = False
            reason = (
                "the autotune budget ran out before CUDA graph replays had "
                "read every initial config"
                if self._autotune_budget_exceeded()
                else "CUDA graph replays read none of the initial configs"
            )
            self.log(
                f"The best initial config reads {best_us:.1f} us ({why}), but "
                f"{reason}: timing this search's candidates with CUDA events"
            )
            return
        where = (
            "its benchmark worker cannot trace on ROCm"
            if in_worker
            else "this search times its candidates in this process"
        )
        self.log(
            f"The best initial config reads {best_us:.1f} us ({why}) and "
            f"{where}: timing them by batched CUDA graph replays (best there: "
            f"{self.best_perf_so_far * 1000.0:.1f} us)"
        )

    def _read_on_settled_timer(
        self,
        members: list[PopulationMember],
        visited: MutableSet[Config] | None = None,
    ) -> bool:
        """Move the initial population ``members`` to the trace timer the
        search is settling on; ``False`` when the trace read none of them
        (or none of them has a reading to move) and when the autotune budget
        ran out before the move was through, so the search stays on the
        events. A search that times in this process moves to batched graph
        replays the same way (``_settle_on_graph_replays``): what is said of
        the trace below holds for them, with two differences. Their
        re-timings are passes in this process that cannot stop between two
        kernels: under a budget a pass has what is left of the budget as
        its time, in place of the hook before each kernel (``rebenchmark``),
        and still reads every kernel it was given once. And a pass reads a
        member from a batched replay or not at all (``interleaved_bench``):
        a member whose launch cannot be captured, or whose samples the
        flushes leave nothing of, has no reading of that pass, as a member
        whose window the trace cannot read.

        Their readings so far are CUDA-event readings, 4-5 us above what the
        trace reads for the same kernel on a B200. A search re-times only
        the members within its re-timing threshold of the best
        (``should_rebenchmark``), and none at an effort whose threshold is
        below 1, so without this the other members kept their event
        readings: a path started from one compared it with traced
        neighbours, a search without a verification pass (differential
        evolution) compared event-read parents with traced children, and a
        surrogate was fit on labels of both scales. Every member with a
        finite reading within the other timer's reach is read here
        (``_settled_reach``): each one the events read within one replay
        batch of kernel time (``benchmarking.SEARCH_REPLAY_BATCH_US``),
        and beyond a batch each one that the other timer could read within
        the re-timing threshold of the best. One timing per kernel
        (``_rebenchmark_kernels``), a population with a single such kernel
        included (``allow_single``), and a member whose reading fails (a
        timeout, a window whose trace cannot be read:
        ``benchmarking.KernelTraceUnreadable``) is read a second time.

        A member beyond that reach is not read. It keeps its event reading:
        an upper bound of what the other timer would read for it, of a
        batch of kernel time or more, and beyond the re-timing threshold of
        the best reading as far as the events bound the other timer (they
        do where no launch of the member costs the host more than the best
        member's whole event reading: ``_settled_reach``). So it ranks
        behind every config within that threshold: the only ones that the
        re-timings which ask ``should_rebenchmark`` read again, and the
        only ones that can rank first. (The single-pass final verification
        takes its shortlist by a spread of its own and always keeps the
        pinned seeds and the incumbent, as the final selection times the
        best seed and the incumbent: a kept member that is one of those
        is read there, on the settled timer.) Among the configs
        beyond the threshold the kept readings give no order: one can stand
        below the reading of a member that was read (a call of more
        launches has a longer reach: beside a best of 1000 us and a
        threshold of 1.5, a one-launch member at 2550 us is kept and a
        two-launch member at 3450 us is read, which can then read above
        2550), and above a later config that reads within the launch's
        addition of it. The reach counts what the events add once for every
        kernel a member's call launches, since they time such a call with
        the host's gaps between its launches. Reading a member beyond the
        reach costs what its kernel takes, many times over where one pass
        batches every kernel alike: in one GB300 search of a grouped
        projection whose best config takes 37 us, the configs of the
        initial population that take 76 to 180 ms kept the pass busy for
        144 s of a 180 s budget, and no generation ran.

        The reach is taken from the best reading, so the members are read
        in rounds. One round reads a population whose best member by the
        events is read by the trace: its reading there is no higher, and
        the reach only shrinks. Where that member gives no reading, the
        reach is taken again from the members still waiting and from what
        the trace has read, and another round reads the members it adds.

        Under ``autotune_budget_seconds`` the passes are timing work
        the budget covers, as it covers the candidates'. The caller runs
        them where the provider asks the budget hook before each kernel
        (``LocalBenchmarkProvider.isolated_timings_within_budget``), and
        neither the second pass of a round nor a later round is started
        once the budget is used up: a failed reading can cost a whole
        benchmark timeout, and so would its repeat. When the budget is
        used up and a member within reach is still without a trace
        reading, the move is undone (``_hold_readings``):
        every member holds its event readings again, the best reading and
        the final selection's history are as they were, and the search
        stays on the events like one whose budget ran out before the move.
        Moving with the members read so far would keep whichever configs
        came first in the population and drop the others, the fastest by
        events possibly among them, and a search over its budget times no
        candidate to make up for them. A search without a budget reads
        every kernel within reach as described above.

        A re-timing that leaves a sticky device error in the worker is a
        failure of the kernel, not a reading of the trace. Its member reads
        infinite from there on (``_resolve_isolated_rebenchmark_results``),
        as after a verification that failed, on whichever timer the search
        goes on with: it is not read a second time, it is no reading that
        a population moves with, and it stays where the search keeps the
        events, also in a move that is undone (``_hold_readings``).

        Where no member has a trace reading after every round, the trace
        does not read this kernel's windows (calls that launch no kernel,
        say), every later candidate would fail the same way, and the search
        keeps the events and every reading it has. Otherwise this is the one
        place where the search changes timers, and nothing keeps an event
        reading past it (``_move_search_state_to_trace``): a member the
        trace read holds trace readings only, one whose re-timing failed
        holds that failure alone, and one it did not read has no reading in
        this search and leaves the population. The members beyond reach are
        the exception: they hold the event readings they had, every one of
        a replay batch of kernel time or more and beyond the bound of
        ``_settled_reach``. The search ranks and compares them with the
        members that were read, and what holds of those comparisons is
        that bound, under its assumption: a kept member stands behind
        every config within the threshold, and in no order among the
        configs beyond it.
        """
        timed = [
            member for member in members if member.perfs and math.isfinite(member.perf)
        ]
        kernels = {id(member): self._kernel_holder(member, timed) for member in timed}
        # What the events read for each member (asked of the kernel, as
        # below: an alias holds its kernel's reading), and the most they add
        # to a launch (``_settled_reach``).
        by_events = {id(member): kernels[id(member)].perf for member in timed}
        addition = min(by_events.values(), default=inf)
        events = {
            id(member): len(member.perfs) for member in (*timed, *kernels.values())
        }
        # (a re-timing also gives the population's aliases their kernels'
        # readings: ``_rebenchmark_kernels``)
        undo = self._hold_readings((*timed, *kernels.values(), *self.population))
        # The members handed to a pass so far.
        read: list[PopulationMember] = []

        def unread() -> list[PopulationMember]:
            # Asked of the kernel: a source alias is read when the member
            # that holds its kernel has a new reading, which the alias then
            # takes (its own list does not say: it gains nothing where that
            # reading equals the one it holds).
            return [
                member
                for member in read
                if math.isfinite(kernels[id(member)].perf)
                and len(kernels[id(member)].perfs) == events[id(kernels[id(member)])]
            ]

        def traced_best() -> float:
            # The best reading the trace gave a kernel, infinite while it
            # read none: a kernel is read when it has a new reading that is
            # a duration (a re-timing that failed leaves an infinite one).
            return min(
                (
                    kernels[id(member)].perf
                    for member in read
                    if len(kernels[id(member)].perfs) > events[id(kernels[id(member)])]
                ),
                default=inf,
            )

        def waiting() -> list[PopulationMember]:
            handed = {id(member) for member in read}
            return [
                member
                for member in timed
                if id(member) not in handed and math.isfinite(member.perf)
            ]

        def within_reach() -> list[PopulationMember]:
            # The members not handed to a pass yet that are within the
            # trace's reach of its best reading. Before it
            # read any kernel, what the events read best among them stands
            # for that reading, which is below it once that member is read;
            # where it gives no reading the next round asks again, so a
            # population whose best member by the events cannot be read
            # still moves with the members behind it.
            pending = waiting()
            best = traced_best()
            if not math.isfinite(best):
                best = min((by_events[id(member)] for member in pending), default=inf)
            return [
                member
                for member in pending
                if by_events[id(member)]
                <= self._settled_reach(
                    addition,
                    best,
                    # (a copy ahead of the kernel is a launch more that the
                    # events time with the host's gap behind it; a copy
                    # kernel's launch is in both counts, which only widens
                    # the reach)
                    launch_count(member.fn) + host_staging_copies(member.fn),
                )
            ]

        desc = "Reading the initial population " + (
            "by graph replays" if self.replays_candidates else "on the trace"
        )
        # One round reads a population whose best member the trace reads as
        # the events did, or below. A later round is not started once the
        # budget is used up, like the second pass of a round.
        while batch := within_reach():
            if read and self._autotune_budget_exceeded():
                break
            read.extend(batch)
            self._rebenchmark_kernels(batch, desc=desc, allow_single=True)
            handed = {id(member) for member in batch}
            again = [member for member in unread() if id(member) in handed]
            if again and not self._autotune_budget_exceeded():
                self._rebenchmark_kernels(
                    again, desc=f"{desc} again", allow_single=True
                )
        if not math.isfinite(traced_best()):
            return False
        if (unread() or within_reach()) and self._autotune_budget_exceeded():
            undo()
            return False
        kept = waiting()
        if kept:
            nearest = min(by_events[id(member)] for member in kept)
            self.log(
                f"{len(kept)} of the {len(timed)} initial configs read "
                f"{nearest * 1000.0:.1f} us or more with CUDA events, beyond a "
                f"replay batch of kernel time ({SEARCH_REPLAY_BATCH_US:g} us) "
                "and beyond the reach of the best "
                f"({traced_best() * 1000.0:.1f} us): they are not read again "
                "and keep those readings"
            )
        self._move_search_state_to_trace(
            read, unread(), kernels, events, members, visited, kept
        )
        return True

    def _settled_reach(self, addition: float, best: float, launches: int = 1) -> float:
        """The CUDA-event reading beyond which a member of the initial
        population is not read again when the search moves to another timer
        (``_read_on_settled_timer``): ``addition`` is the best event reading
        of the population, ``best`` the best reading of the other timer and
        ``launches`` the kernels that one call of the member launches
        (``benchmarking.launch_count``), with the copies its host function
        makes ahead of them (``benchmarking.host_staging_copies``).

        An event pair reads what the trace and the graph replays read plus
        what the pair adds to each launch of the call: the launch latency
        and, in this process, the launch's time on the host. For a call of
        several launches that includes the host's gaps between them, which
        the events time eagerly and the other timers leave out
        (``benchmarking._launches_several_kernels``). The bound takes
        ``addition`` as the most the events add to one launch: the kernel
        that the events read fastest takes no negative time. So a member
        that the events read beyond ``launches * addition + threshold *
        best`` reads beyond ``threshold`` times ``best`` on the other timer
        too. ``threshold`` is the search's re-timing threshold
        (``should_rebenchmark``), and at least 1: beyond it no re-timing
        that asks ``should_rebenchmark`` would read the member again, and
        nothing could rank it first, whichever timer read it (a pinned
        seed or the incumbent is read by the final verification wherever
        it stands). This is a bound under one assumption, not
        a measurement: no launch of a member adds more than ``addition``,
        what the best member's launch adds and its duration together.

        The assumption fails where the host's work for a launch differs by
        config, as it does for a kernel whose launch the host prepares in
        a wrapper of the config's own. In one GB300 search of a grouped
        projection the events read the best member at 24.1 us, which put
        the bound at 60.3 us, and the config with the shortest kernel at
        62.3 us: graph replays read that config at 2.4 us and the search's
        winner at 3.3 us, and the search had left the faster one on its
        event reading. So the bound decides nothing below one replay batch
        of kernel time (``benchmarking.SEARCH_REPLAY_BATCH_US``): a member
        that the events read within a batch is read again whatever the
        bound says. Under that duration the events do not rank this
        search's configs, which is why it changes timers
        (``_settle_on_graph_replays``: host time of tens of microseconds,
        which a kernel of a few hundred does not hide), so they exclude
        none either. Reading such a member is not cheap by itself: a pass
        replays one batch size for all its members, sized by the fastest
        (``benchmarking._build_batched_replays``), so one sample of a
        member near a batch of kernel time holds that many launches of it
        (64 launches of an 850 us kernel are 54 ms). The pass's budget
        bounds it, which lowers the samples of the pass down to one of
        each member (``benchmarking._budgeted_batch_samples``). Beyond a
        batch the bound decides, with its assumption: a member it leaves
        out read at least a batch between two events, and could rank near
        the best only if its launches kept the host busy for nearly all of
        that.

        Before the other timer has read a kernel, ``best`` is at most
        ``addition``, which gives ``1 + threshold`` times the best event
        reading: that reaches beyond a batch where the best config reads
        above 410 us (at the default threshold of 1.5), and for a call of
        several launches sooner.
        """
        threshold = max(1.0, self.settings.get_rebenchmark_threshold())
        return max(
            launches * addition + threshold * best, SEARCH_REPLAY_BATCH_US / 1000.0
        )

    def _reading_registries(self) -> list[MutableMapping[Config, PopulationMember]]:
        """The mappings that hold snapshots of members with their readings:
        the final selection's history, its pins and, where the search has
        one, the refinement registry."""
        registries = [self._benchmarked_members, self._pinned_finalist_members]
        terminal_members = getattr(self, "_terminal_refinement_members", None)
        if terminal_members is not None:
            registries.append(terminal_members)
        return registries

    def _hold_readings(self, members: Iterable[PopulationMember]) -> Callable[[], None]:
        """A function that puts the search's readings back as they are now,
        after re-timings of ``members``: each member's readings, the best
        reading, and the entries of the final selection's history, its pins
        and the refinement registry (``_reading_registries``; an entry is a
        snapshot that a re-timing replaces and never edits, so the items of
        the mappings are all there is to keep).

        An isolated failure survives a rollback. Quarantine replaces the
        entire sample list with [inf], including on previously successful
        snapshots. Restore only the successful members' earlier samples,
        then apply the failures to any snapshots restored from the save."""
        counts = [
            (member, len(member.perfs))
            for member in {id(member): member for member in members}.values()
            if member.perfs and math.isfinite(member.perf)
        ]
        best = self.best_perf_so_far
        entries = [
            (registry, [*registry.items()]) for registry in self._reading_registries()
        ]

        def undo() -> None:
            failed: list[PopulationMember] = []
            statuses: list[Literal["error", "timeout"] | None] = []
            for member, count in counts:
                if not math.isfinite(member.perf) and member.status in (
                    "error",
                    "timeout",
                ):
                    failed.append(member)
                    statuses.append(member.status)
                else:
                    del member.perfs[count:]
            self.best_perf_so_far = best
            for registry, items in entries:
                registry.clear()
                registry.update(items)
            if failed:
                targets = self._invalidate_rebenchmark_failures(failed, statuses)
                self._refresh_benchmarked_members_after_rebenchmark(targets)
                self._recompute_best_perf([member for member, _ in counts])

        return undo

    def _move_search_state_to_trace(
        self,
        read: Sequence[PopulationMember],
        unread: Sequence[PopulationMember],
        kernels: Mapping[int, PopulationMember],
        events: Mapping[int, int],
        members: list[PopulationMember],
        visited: MutableSet[Config] | None,
        kept: Sequence[PopulationMember] = (),
    ) -> None:
        """Leave no CUDA-event reading in the search's state within the
        trace's reach (``_settled_reach``), after the members ``read``
        of the initial population ``members`` were read on the trace
        (``_read_on_settled_timer``; ``kernels[id(member)]`` is the member
        that holds a member's kernel, ``events[id(member)]`` the number of
        event readings a member holds, ``unread`` the members whose kernel
        the trace read in neither pass, ``kept`` the members beyond that
        reach, which keep their event readings: the last item).

        - A member the trace read keeps its trace readings only, so
          whatever ranks it from here on (a comparison, the final
          selection's low-water reading, the spread of re-readings) sees
          one timer.  A source alias of a kernel the trace read holds that
          kernel's trace reading, whatever it held before.  A member whose
          re-timing failed is among them with that failure, an infinite
          reading, alone: it stays a member, ranks last and takes no entry
          in the history.
        - An unread member has no reading in this search. With its event
          reading, 4-5 us above the readings it would be compared with, a
          kernel that is in fact the fastest would lose to slower traced
          ones, and nothing would read it again (it is outside every
          re-timing threshold). It leaves ``members`` and ``visited``, as a
          config the initial population never attempted does
          (``_benchmark_initial_batch``): it starts no path, is no parent,
          no surrogate row and no finalist, and the search may come back to
          its config, which is then timed on the trace like any candidate.
        - The final selection's history, its pins and the refinement
          registry were filled, and the history was trimmed to its top k,
          by event readings: the entries of every member that had one go,
          and the members the trace read are recorded again, so the trim
          ranks them by their trace readings.
        - ``best_perf_so_far``, which the re-timing threshold is taken
          from, is the best trace reading.
        - The provider's record of each kernel's reading, which settles
          later configs with the same generated source, takes the trace
          reading (``LocalBenchmarkProvider.refresh_source_reading``) or,
          for an unread kernel, is dropped (``forget_source_reading``), so
          the next config with that code is timed.
        - What the algorithm keeps besides its members goes
          (``_discard_event_readings``).
        - A member of ``kept`` holds its event readings, its entries and
          its record as they are: every one of them is a replay batch of
          kernel time or more and, under the assumption of
          ``_settled_reach``, beyond the re-timing threshold of the best
          reading, so above every reading within it (not above every
          member that was read: ``_read_on_settled_timer``). A reading it
          takes later is the first of its own on the trace
          (``timer_readings_from``).
        """
        unread_ids = {id(member) for member in unread}
        traced = [member for member in read if id(member) not in unread_ids]
        registries = self._reading_registries()
        for member in kept:
            member.timer_readings_from = len(member.perfs)
            # (the mark is the member's, and so is each snapshot's: every
            # reading taken before the move is an event reading)
            member.event_readings_kept = len(member.perfs)
            for registry in registries:
                entry = registry.get(member.config)
                if entry is not None:
                    entry.event_readings_kept = len(entry.perfs)
        for member in traced:
            kernel = kernels[id(member)]
            if kernel is member:
                # A quarantined member already holds only its failure.
                if math.isfinite(member.perf):
                    del member.perfs[: events[id(member)]]
                member.timer_readings_from = 0
            else:
                # a copy of its kernel's trace reading, none of its own
                member.perfs[:] = [kernel.perf]
                member.timer_readings_from = 1
        members[:] = [member for member in members if id(member) not in unread_ids]
        for member in read:
            for registry in registries:
                registry.pop(member.config, None)
        for member in unread:
            if visited is not None:
                visited.discard(member.config)
            if self._kernels.get(id(member.fn)) is member:
                del self._kernels[id(member.fn)]
        for member in traced:
            if not self._is_source_alias(member):
                self._record_benchmarked_member(member)
        self.best_perf_so_far = min((member.perf for member in traced), default=inf)
        provider = self.benchmark_provider
        if isinstance(provider, LocalBenchmarkProvider):
            for member in traced:
                provider.refresh_source_reading(member.fn, member.perf)
            for member in unread:
                provider.forget_source_reading(member.fn)
        if unread:
            timer = (
                "CUDA graph replays"
                if self.replays_candidates
                else "The CUDA activity trace"
            )
            self.log.warning(
                f"{timer} read {len(unread)} of the initial configs in neither "
                "of two passes: this search reads its candidates there, so "
                f"they leave its initial population (the first: {unread[0].config})"
            )
        self._discard_event_readings()

    def _discard_event_readings(self) -> None:
        """Called once, when the search has moved its members' readings to
        the trace timer (``_read_on_settled_timer``): an algorithm drops the
        readings it holds outside its members, which were taken with CUDA
        events and cannot be read again."""

    def _apply_effective_source_repairs(
        self,
        repairs: MutableMapping[Config, BenchmarkResult],
        current_members: Sequence[PopulationMember],
    ) -> None:
        """Repair failed members after a later config proves the same source.

        A repaired member is that config's kernel under its own config: a
        source alias (``"deduplicated"``).  Where the search drops aliases
        it takes no entry in the final selection's history, which holds the
        kernel under the config that was timed, and a pinned one passes its
        pin to that config, as an alias of the batch does
        (``_settle_benchmarked_members``).
        """
        candidates = [
            *current_members,
            *self.population,
            *self._compiler_seed_members,
            *self._benchmarked_members.values(),
            *self._pinned_finalist_members.values(),
            *(getattr(self, "_terminal_refinement_members", None) or {}).values(),
            *self._members_kept_by_algorithm(),
        ]
        seen: set[int] = set()
        repaired: list[PopulationMember] = []
        for member in candidates:
            if id(member) in seen:
                continue
            seen.add(id(member))
            repair = repairs.get(member.config)
            if repair is None or (member.perfs and math.isfinite(member.perf)):
                continue
            if member.perfs:
                member.perfs = [
                    repair.perf if not math.isfinite(perf) else perf
                    for perf in member.perfs
                ]
            else:
                member.perfs.append(repair.perf)
            member.fn = repair.fn
            member.status = repair.status
            member.compile_time = None
            repaired.append(member)
        self._settle_benchmarked_members(repaired, current_members)

    def _members_kept_by_algorithm(self) -> Iterable[PopulationMember]:
        """Members an algorithm still reads after they left the population,
        which a source repair therefore reaches as well
        (``_apply_effective_source_repairs``).  None by default."""
        return ()

    def _record_benchmarked_member(self, member: PopulationMember) -> None:
        """Keep successful benchmarked members available for final verification."""
        terminal_members = getattr(self, "_terminal_refinement_members", None)
        if terminal_members is not None:
            self._record_terminal_refinement_member(terminal_members, member)
        if not member.perfs or not math.isfinite(member.perf):
            return
        if member.config in self._pinned_finalist_configs:
            self._record_best_member_for_config(
                self._pinned_finalist_members, member.config, member
            )
        top_k = self._final_rebenchmark_top_k()
        if top_k <= 1:
            return
        self._record_best_member_for_config(
            self._benchmarked_members, member.config, member
        )
        self._prune_benchmarked_members(top_k)

    def _record_terminal_refinement_member(
        self,
        target: MutableMapping[Config, PopulationMember],
        member: PopulationMember,
    ) -> None:
        """Refresh terminal history without replacing a reusable result by failure."""
        existing = target.get(member.config)

        def reusable(candidate: PopulationMember | None) -> bool:
            return bool(
                candidate is not None
                and candidate.status in {"ok", "deduplicated"}
                and candidate.perfs
                and math.isfinite(candidate.perf)
            )

        if reusable(existing) and not reusable(member):
            return
        self._record_best_member_for_config(
            target,
            member.config,
            member,
            replace=True,
        )

    def _record_best_member_for_config(
        self,
        target: MutableMapping[Config, PopulationMember],
        config: Config,
        member: PopulationMember,
        *,
        replace: bool = False,
        replace_ties: bool = False,
    ) -> None:
        existing = target.get(config)
        member_perf = self._finalist_history_perf(member)
        existing_perf = (
            inf if existing is None else self._finalist_history_perf(existing)
        )
        if (
            replace
            or existing is None
            or member_perf < existing_perf
            or (replace_ties and member_perf == existing_perf)
        ):
            # Own the built-in containers the search mutates, while preserving
            # opaque selections' identity. Match ConfigCache snapshots without
            # invoking arbitrary copy hooks or changing the compiled selection.
            # Performance history remains independent of later rebenchmarks.
            snapshot = _stored_config(config.config)
            target[snapshot] = dataclasses.replace(
                member,
                perfs=copy.deepcopy(member.perfs),
                flat_values=cast(
                    "FlatConfig", _copy_config_structure(member.flat_values)
                ),
                config=snapshot,
            )

    def _uses_verified_finalist_history(self) -> bool:
        """Whether finalist retention should follow the latest verified timing."""
        config_spec = getattr(self, "config_spec", None)
        return bool(
            config_spec is not None
            and getattr(config_spec, "cute_flash_search_enabled", False)
        )

    def _finalist_history_perf(self, member: PopulationMember) -> float:
        if self._uses_verified_finalist_history():
            if member.perfs and math.isfinite(member.perf):
                return member.perf
            return inf
        return self._member_low_water_perf(member)

    def _refresh_benchmarked_members_after_rebenchmark(
        self, members: Sequence[PopulationMember]
    ) -> None:
        """Refresh finalist history after its source members are rebenchmarked.

        Long CuTe kernels can have optimistic first-call timings. Candidates are
        initially recorded before the normal higher-effort rebenchmark, so the
        first sample must not permanently decide which configs survive in the
        bounded final-verification history. Other backends preserve their prior
        low-water ranking and do not reinsert configs that were already pruned;
        they still need an explicit refresh now that snapshots own their perf lists.
        A failed duplicate retains the last successful snapshot for final checking,
        unless source quarantine has invalidated that snapshot too.
        """
        terminal_members = getattr(self, "_terminal_refinement_members", None)
        if terminal_members is not None:
            for member in members:
                self._record_terminal_refinement_member(terminal_members, member)

        benchmarked_members = getattr(self, "_benchmarked_members", None)
        pinned_configs = getattr(self, "_pinned_finalist_configs", None)
        pinned_members = getattr(self, "_pinned_finalist_members", None)
        if (
            benchmarked_members is None
            or pinned_configs is None
            or pinned_members is None
        ):
            return

        use_verified_history = self._uses_verified_finalist_history()
        top_k = self._final_rebenchmark_top_k()
        refreshed_configs: MutableMapping[Config, None] = ConfigCache()
        finite_members: MutableMapping[Config, PopulationMember] = ConfigCache()
        for member in members:
            if not member.perfs:
                continue
            refreshed_configs.setdefault(member.config, None)
            history_perf = self._finalist_history_perf(member)
            if not math.isfinite(history_perf):
                continue
            existing = finite_members.get(member.config)
            if existing is None or history_perf < self._finalist_history_perf(existing):
                finite_members[member.config] = member

        for config in refreshed_configs:
            member = finite_members.get(config)
            if member is None and use_verified_history and terminal_members is not None:
                # The higher-effort rebenchmark invalidated every fresh sample
                # for this config; drop any older ok snapshot so terminal
                # refinement re-measures the config instead of resurrecting a
                # quarantined result.
                terminal_members.pop(config, None)
            if (
                config in pinned_configs
                and member is not None
                # A pinned config that is a source alias is its kernel under
                # another config, and the pin is with the config that holds
                # the kernel (``_settle_benchmarked_members``): an alias
                # that is timed itself (it stands in for a kernel the search
                # timed under no config of its own) takes no entry here.
                and not self._is_source_alias(member)
            ):
                self._record_best_member_for_config(
                    pinned_members,
                    config,
                    member,
                    replace=use_verified_history,
                    replace_ties=not use_verified_history,
                )
            elif config in pinned_configs and use_verified_history:
                existing = pinned_members.get(config)
                if existing is not None and not math.isfinite(
                    self._finalist_history_perf(existing)
                ):
                    pinned_members.pop(config, None)
            if top_k <= 1 or (
                not use_verified_history and config not in benchmarked_members
            ):
                continue
            if member is not None:
                # CuTe flash reinserts configs pruned by their initial sample.
                # Other backends only refresh existing snapshots above.
                self._record_best_member_for_config(
                    benchmarked_members,
                    config,
                    member,
                    replace=use_verified_history,
                    replace_ties=not use_verified_history,
                )
            elif use_verified_history:
                existing = benchmarked_members.get(config)
                if existing is not None and not math.isfinite(
                    self._finalist_history_perf(existing)
                ):
                    benchmarked_members.pop(config, None)
        if use_verified_history and top_k > 1:
            self._prune_benchmarked_members(top_k)

    def _prune_benchmarked_members(self, top_k: int) -> None:
        if len(self._benchmarked_members) <= top_k:
            return
        for config, _member in sorted(
            self._benchmarked_members.items(),
            key=lambda item: self._finalist_history_perf(item[1]),
        )[top_k:]:
            del self._benchmarked_members[config]

    def _reads_by_events_alone(self, member: PopulationMember) -> bool:
        """Whether ``member`` holds no reading of the timer this search
        settled on: a member of the initial population beyond that timer's
        reach, which kept its CUDA-event readings
        (``PopulationMember.event_readings_kept``) and has taken no reading
        since. Such a reading holds the launch's time on the host, which
        the search's timer leaves out, so the two are not readings of one
        scale.

        The mark is the member's own, and a snapshot of the member carries
        it: another member with the same config has its own readings and no
        mark."""
        held = member.event_readings_kept
        return held is not None and not any(
            math.isfinite(perf) for perf in member.perfs[held:]
        )

    @functools.cached_property
    def _explicit_finalist_configs(self) -> ConfigSet:
        """The pinned configs that a backend's cut of the final selection's
        shortlist leaves alone (``_shortlisted_pinned``): every pin but the
        ones made for a compiler seed (``pin_finalist_config``)."""
        return ConfigSet()

    def pin_finalist_config(
        self, config: Config, *, compiler_seed: bool = False
    ) -> None:
        """Always include a seed/default config in final verification if benchmarked.

        ``compiler_seed`` marks a pin made for a config the compiler
        proposed (a seed of its heuristics, a config of its coverage), which
        nobody asked for by name. Where a backend cuts the final selection's
        shortlist by the search's readings
        (``Backend.final_selection_seed_spread``), a config that only such
        pins hold loses its place once the search reads it beyond the
        backend's spread (``_shortlisted_pinned``). Every other pin (a user
        seed config, a caller's best-available seed, the autotuning
        reference config, any caller that does not say) holds the config
        in the shortlist whatever the search read for it."""
        # Snapshot: configs are mutated in place after being added (see
        # _record_best_member_for_config), which would corrupt this set.
        if isinstance(self.args, _MultiShapeAutotuneArgs) and self.args.block_bounds:
            fitted = self.args.fit_seed(self.config_spec, config)
            if fitted is None:
                return
            config = fitted
        self._pinned_finalist_configs.add(config)
        if not compiler_seed:
            self._explicit_finalist_configs.add(config)

    def pin_finalist_configs(
        self, configs: Sequence[Config], *, compiler_seed: bool = False
    ) -> None:
        for config in configs:
            self._pin_finalist(config, compiler_seed=compiler_seed)

    def _pin_finalist(self, config: Config, *, compiler_seed: bool) -> None:
        """``pin_finalist_config``, with the keyword named only for a
        compiler seed: a subclass that overrides the method as it was before
        the keyword existed still takes every pin made by name."""
        if compiler_seed:
            self.pin_finalist_config(config, compiler_seed=True)
        else:
            self.pin_finalist_config(config)

    def _final_rebenchmark_backend(self) -> Backend | None:
        """The backend whose finalist policy applies, or ``None`` for a search
        built without a config spec (the unit tests' bare searches)."""
        from .._compiler.backend_registry import get_backend

        backend_name = getattr(getattr(self, "config_spec", None), "backend_name", None)
        if backend_name is None:
            return None
        return get_backend(backend_name)

    def _final_rebenchmark_top_k_default(self) -> int:
        backend = self._final_rebenchmark_backend()
        top_k = None if backend is None else backend.final_rebenchmark_top_k()
        return _FINAL_REBENCHMARK_TOP_K_DEFAULT if top_k is None else top_k

    def _final_rebenchmark_top_k(self) -> int:
        default = self._final_rebenchmark_top_k_default()
        raw = os.getenv(_FINAL_REBENCHMARK_TOP_K_ENV)
        if raw is None:
            return default
        try:
            return max(0, int(raw))
        except ValueError:
            self.log.warning(
                f"Ignoring invalid {_FINAL_REBENCHMARK_TOP_K_ENV}={raw!r}; "
                f"using {default}."
            )
            return default

    def _final_rebenchmark_target_ms(self) -> float:
        raw = os.getenv(_FINAL_REBENCHMARK_TARGET_MS_ENV)
        if raw is None:
            return _FINAL_REBENCHMARK_TARGET_MS_DEFAULT
        try:
            target_ms = float(raw)
        except ValueError:
            self.log.warning(
                f"Ignoring invalid {_FINAL_REBENCHMARK_TARGET_MS_ENV}={raw!r}; "
                f"using {_FINAL_REBENCHMARK_TARGET_MS_DEFAULT}."
            )
            return _FINAL_REBENCHMARK_TARGET_MS_DEFAULT
        if not math.isfinite(target_ms):
            self.log.warning(
                f"Ignoring non-finite {_FINAL_REBENCHMARK_TARGET_MS_ENV}={raw!r}; "
                f"using {_FINAL_REBENCHMARK_TARGET_MS_DEFAULT}."
            )
            return _FINAL_REBENCHMARK_TARGET_MS_DEFAULT
        return min(
            _FINAL_REBENCHMARK_TARGET_MS_MAX,
            max(_REBENCHMARK_TARGET_MS_DEFAULT, target_ms),
        )

    def _final_rebenchmark_use_isolated(self) -> bool:
        if self._input_bank_count > 1 or self._benchmark_prelude is not None:
            return True

        # The backend decides whether finalists are timed ISOLATED (each in
        # its own steady window) or interleaved by default
        # (``Backend.final_rebenchmark_isolated``).
        backend = self._final_rebenchmark_backend()
        default = backend is not None and backend.final_rebenchmark_isolated()
        try:
            return _env_get_bool(_FINAL_REBENCHMARK_ISOLATED_ENV, default)
        except ValueError:
            self.log.warning(
                f"Ignoring invalid {_FINAL_REBENCHMARK_ISOLATED_ENV}="
                f"{os.getenv(_FINAL_REBENCHMARK_ISOLATED_ENV)!r}; using {default}."
            )
            return default

    def _final_rebenchmark_pinned_tolerance(self) -> float:
        return self._tolerance_from_env(
            _FINAL_REBENCHMARK_PINNED_TOLERANCE_ENV,
            _FINAL_REBENCHMARK_PINNED_TOLERANCE_DEFAULT,
        )

    def _final_selection_preference_tolerance(self) -> float:
        return self._tolerance_from_env(
            _FINAL_SELECTION_PREFERENCE_TOLERANCE_ENV,
            _FINAL_SELECTION_PREFERENCE_TOLERANCE_DEFAULT,
        )

    @staticmethod
    def _followed_band(member: PopulationMember) -> float:
        """The share of ``member``'s reading that
        ``_FOLLOWED_RELEASE_BAND_TICKS`` ticks of the trace clock make, the
        reading taken as milliseconds (0 for a reading that is not finite and
        positive)."""
        if not math.isfinite(member.perf) or member.perf <= 0:
            return 0.0
        return (
            _FOLLOWED_RELEASE_BAND_TICKS * KERNEL_TRACE_TICK_US / (member.perf * 1000.0)
        )

    @staticmethod
    def _env_tolerance(name: str) -> float | None:
        """The tolerance ``name`` holds (a finite float of at least 0), None
        when it is unset or invalid."""
        raw = os.getenv(name)
        try:
            tolerance = float(raw) if raw is not None else math.nan
        except ValueError:
            return None
        return tolerance if math.isfinite(tolerance) and tolerance >= 0 else None

    def _tolerance_env_is_set(self, name: str) -> bool:
        """Whether ``name`` holds a tolerance _tolerance_from_env() takes,
        not only whether it is set."""
        return self._env_tolerance(name) is not None

    def _tolerance_from_env(self, name: str, default: float) -> float:
        tolerance = self._env_tolerance(name)
        if tolerance is None:
            if (raw := os.getenv(name)) is not None:
                self.log.warning(f"Ignoring invalid {name}={raw!r}; using {default}.")
            return default
        return tolerance

    def _final_rebenchmark_max_spread(self) -> float:
        raw = os.getenv(_FINAL_REBENCHMARK_MAX_SPREAD_ENV)
        if raw is None:
            return _FINAL_REBENCHMARK_MAX_SPREAD_DEFAULT
        try:
            spread = float(raw)
        except ValueError:
            spread = math.nan
        if math.isnan(spread) or spread < 1.0:
            self.log.warning(
                f"Ignoring invalid {_FINAL_REBENCHMARK_MAX_SPREAD_ENV}={raw!r} "
                f"(a factor >= 1, or inf); using "
                f"{_FINAL_REBENCHMARK_MAX_SPREAD_DEFAULT}."
            )
            return _FINAL_REBENCHMARK_MAX_SPREAD_DEFAULT
        return spread

    def _within_final_rebenchmark_spread(
        self,
        finalists: list[PopulationMember],
        keep: Sequence[PopulationMember],
    ) -> list[PopulationMember]:
        """The finalists the search measured within ``max_spread`` of its
        best shortlist reading, plus ``keep`` (pinned seeds, the incumbent).

        The single-pass verification exists to correct a noisy reading of a
        near-tied candidate, not to re-time configs the search already found
        far slower; each dropped finalist saves one isolated steady window.
        """
        spread = self._final_rebenchmark_max_spread()
        if not math.isfinite(spread):
            return finalists
        best = min(self._finalist_history_perf(member) for member in finalists)
        kept_ids = {id(member) for member in keep}
        kept = [
            member
            for member in finalists
            if id(member) in kept_ids
            or self._finalist_history_perf(member) <= best * spread
        ]
        if len(kept) < len(finalists):
            self.log(
                f"Final verification shortlist: {len(kept)} of {len(finalists)} "
                f"configs measured within {spread:g}x of the best search reading "
                f"({self.format_performance(best)}); the rest are not re-timed."
            )
        return kept

    def _releasing_twins(
        self,
        finalists: Sequence[PopulationMember],
        known: Mapping[Config, PopulationMember],
    ) -> list[PopulationMember]:
        """The releasing twin of the fastest finalist (``Backend.releasing_twin``),
        timed, for a kernel another kernel of its sequence runs right behind
        (``_followed_in_sequence``), when the search did not time it already.

        The preference band of such a kernel
        (``_prefer_backend_preference_within_tolerance``) takes a releasing
        finalist within ``_FOLLOWED_RELEASE_BAND_TICKS`` ticks of the trace
        clock of the fastest, but only a finalist: a search that ends in a
        region of non-releasing configs returns one of them, and the kernel
        behind it launches late.  The twin is compared with the finalists and
        the search's timed configs in its canonical form (the search fills
        every field: a knob-on config keeps its placement): a twin that is a
        finalist already is returned as that finalist (the caller adds only
        new members, and the screen keeps the twin either way), and one the
        search timed joins the finalists without being timed again.  In
        better-benchmark's sum_00305945ce46_fb7c5a2a (a [128, 4096] bf16
        kernel ahead of a second one, GB300) the search's finalists sat at
        2.46-2.53 us, none releasing; the graph read 4.16 us with the fastest
        of them and 3.42-3.44 us with its releasing twin (3.49 with the config
        an earlier search had chosen).  One more config to compile and time.
        """
        from .._compiler.backend_registry import get_backend_class

        live = [member for member in finalists if math.isfinite(member.perf)]
        if not live:
            return []
        fastest = min(live, key=self._finalist_history_perf)
        twin = get_backend_class(self.settings.backend).releasing_twin(
            fastest.config, self.config_spec
        )
        if twin is None:
            return []
        member = self.make_unbenchmarked(self.config_gen.flatten(twin))
        if member is None:
            return []
        for other in finalists:
            if _config_key(other.config) == _config_key(member.config):
                return [other] if math.isfinite(other.perf) else []
        timed = known.get(member.config)
        if timed is None:
            self.benchmark_population(
                [member], desc="Releasing twin", raise_if_no_viable_config=False
            )
            timed = member
        # A twin whose kernel a finalist holds already (a source alias: the
        # knob changed nothing in its code) would time that kernel twice.
        if (
            not timed.perfs
            or not math.isfinite(timed.perf)
            or any(other.fn is timed.fn for other in finalists)
        ):
            return []
        return [timed]

    def _timed_module(self, member: PopulationMember) -> str | None:
        """The generated module that the search timed for ``member``, read from the
        file that it was loaded from.  None where the kernel names no such file, or
        where the text in it is not the one that ``member.fn`` was made from, by the
        hash that the backend attached to the function.

        A render takes seconds for a kernel of many loops, and the finalists would
        render here one after the other: 72 s of a search over 127 zero fills in one
        launch."""
        path = self.kernel.get_cached_path(member.config)
        if path is None:
            return None
        backend = self.config_spec.backend
        timed = backend.generated_source_hash(member.fn)
        if timed is None:
            return None
        try:
            # (bytes that are no text any more have another hash below)
            module = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return module if backend.rendered_source_hash(module) == timed else None

    def _prefer_backend_preference_within_tolerance(
        self,
        after: PopulationMember,
        live: Sequence[PopulationMember],
        tie: Callable[[PopulationMember], float] = _no_tie,
        reference: PopulationMember | None = None,
    ) -> PopulationMember:
        """Among the live finalists within the preference tolerance of the
        fastest one, the config the backend ranks first wins
        (``Backend.finalist_preference``: lower is better, the fastest of
        equal rank keeps its place; ``tie`` orders equal perfs of one rank).

        The isolated timing of a kernel cannot see everything a config
        costs or saves in the sequence it will run in: a CuTe kernel whose
        back-to-back calls are separated by a plain launch (a host zero fill)
        reads the same with and without dependent launch, while its
        successor in the real call sequence launches 0.3-1 us earlier when
        the kernel releases its dependents.  Finalists that tie within the
        steady windows' resolution are therefore ranked by the backend's
        preference instead of by noise.

        The backend is reached through its registered name in the kernel's
        settings (``Settings.backend`` is validated against the registry):
        the hook is a class method, so no backend instance is needed, and a
        search built around a stand-in spec ranks by the real backend's rule.
        The hook reads a finalist's lowering off its rendered module, which
        it asks for on demand: the one that the search timed
        (``_timed_module``), else a new render (``BoundKernel.to_code``).
        """
        from .._compiler.backend_registry import get_backend_class

        hook = get_backend_class(self.settings.backend).finalist_preference
        sources: MutableMapping[Config, str] = ConfigCache()
        ranks: MutableMapping[Config, int] = ConfigCache()

        def preference(member: PopulationMember) -> int:
            config = member.config
            if config not in ranks:

                def source() -> str:
                    if config not in sources:
                        sources[config] = (
                            self._timed_module(member)
                            or self.kernel.to_code(config)
                            or ""
                        )
                    return sources[config]

                ranks[config] = hook(config, source)
            return ranks[config]

        best_rank = preference(after)
        if best_rank == 0:
            return after
        # The band is measured from ``reference`` (the fastest finalist,
        # which ``after`` is unless a pinned seed took the tie first,
        # ``_select_finalist``); a preferred config must rank ahead of after.
        reference = after if reference is None else reference
        tolerance = self._final_selection_preference_tolerance()
        followed_band = self._followed_in_sequence and not self._tolerance_env_is_set(
            _FINAL_SELECTION_PREFERENCE_TOLERANCE_ENV
        )
        if followed_band and math.isfinite(reference.perf) and reference.perf > 0:
            # A kernel that another kernel of its sequence runs right behind
            # pays for a release it lacks in its successor's launch, which
            # its own timing cannot see: alone, the releasing twin of a
            # config reads one tick of the trace clock (32 ns) slower, so
            # the 0.5% band misses it on every kernel under 6.4 us, while
            # the successor launches 0.3-2 us earlier behind it.  In
            # better-benchmark's sum_8a2f10cdd825_c5bb71a2 (a where with a
            # store and a sum over r, then the sum of its partials, GB300)
            # the graph read 13.13 us with the first kernel releasing
            # (13.31 us of kernels) and 14.34-14.57 us without it (12.59-
            # 12.67 us of kernels).  Within _FOLLOWED_RELEASE_BAND_TICKS
            # ticks of the trace clock, the preference decides, over the
            # backend's whole ranking: on CuTe the release, its spread pad and
            # the store policy, each a cost or saving that only the kernels
            # around this one see.
            # An explicit HELION_AUTOTUNE_FINAL_SELECTION_PREFERENCE_TOLERANCE
            # stands as given; an invalid one is ignored, as
            # _tolerance_from_env() logs.
            tolerance = max(tolerance, self._followed_band(reference))
        # A tolerance of 0 leaves the band to the exact ties of the reference,
        # the reference itself included where a pinned seed took the tie.
        band = [
            member
            for member in live
            if member is not after and member.perf <= reference.perf * (1.0 + tolerance)
        ]
        preferred = [member for member in band if preference(member) < best_rank]
        if not preferred:
            return after
        chosen = min(preferred, key=lambda m: (preference(m), m.perf, tie(m)))
        self.log(
            "Final selection preferred a config the backend ranks ahead within "
            f"{tolerance:.2%} of the fastest finalist: "
            f"{self.format_performance(chosen.perf)} vs "
            f"{self.format_performance(reference.perf)}"
        )
        return chosen

    @staticmethod
    def _repeat_for_target_ms(target_ms: float, best_perf_so_far: float) -> int:
        if math.isfinite(best_perf_so_far) and best_perf_so_far > 0:
            base_repeat_float = target_ms / best_perf_so_far
            base_repeat = (
                _REBENCHMARK_INTERLEAVED_REPEAT_MAX
                if not math.isfinite(base_repeat_float)
                else int(base_repeat_float)
            )
        else:
            base_repeat = 1000
        return min(_REBENCHMARK_INTERLEAVED_REPEAT_MAX, max(3, base_repeat))

    @staticmethod
    def _repeat_reference_perf(members: list[PopulationMember]) -> float:
        finite = [
            member.perf
            for member in members
            if member.perfs and math.isfinite(member.perf) and member.perf > 0
        ]
        return max(finite, default=inf)

    @staticmethod
    def _isolated_rep_ms(target_ms: float, benchmark_timeout_s: int) -> int:
        timeout_budget_ms = max(1, int(benchmark_timeout_s * 500))
        rep_ms = min(int(target_ms), timeout_budget_ms)
        if (capstr := os.getenv("HELION_CAP_REBENCHMARK_REPEAT")) is not None:
            rep_ms = min(rep_ms, int(capstr))
        return max(1, rep_ms)

    @staticmethod
    def _steady_rebenchmark_rep_ms(target_ms: float) -> int:
        rep_ms = int(target_ms)
        if (capstr := os.getenv("HELION_CAP_REBENCHMARK_REPEAT")) is not None:
            rep_ms = min(rep_ms, int(capstr))
        return max(1, rep_ms)

    @staticmethod
    def _member_low_water_perf(member: PopulationMember) -> float:
        finite = [perf for perf in member.perfs if math.isfinite(perf)]
        return min(finite, default=inf)

    def final_rebenchmark_best(self, best: PopulationMember) -> PopulationMember:
        """Recheck the best seen configs before returning an autotuned result.

        Generation searches can end on a noisy late measurement, especially when a
        budget expires mid-generation. Keep a small history of every compiled
        member and perform one apples-to-apples final verification over the best
        unique configs observed during the run.
        """
        self._events_still_resolve()
        by_config: MutableMapping[Config, PopulationMember] = ConfigCache()
        candidates = [
            *self._pinned_finalist_members.values(),
            *self._benchmarked_members.values(),
            *getattr(self, "population", ()),
            best,
        ]
        if self._faulted is not None:
            candidates = [m for m in candidates if not self._retire_if_faulted(m)]
        # One entry per kernel. A source alias that is still a member (an
        # initial population keeps its own, as do the populations of the
        # differential-evolution and LLM-guided searches) is a kernel that
        # the config holding it stands for. The search's best stands for its
        # kernel under its own config: every other config of that kernel (a
        # member with the same compiled function: the config that holds the
        # kernel where the best is an alias, or the config a finishing phase
        # started from when it reset settings the code does not depend on)
        # stands behind it, so a win returns the config the search ended on.
        # A pin among them passes to the best's config: the kernel keeps the
        # rules of a pinned finalist under whichever config stands for it.
        behind = [
            member
            for member in candidates
            if member is not best and member.fn is best.fn
        ]
        if behind and self._collapses_source_aliases():
            if any(member.config in self._pinned_finalist_configs for member in behind):
                self._pin_finalist(
                    best.config,
                    compiler_seed=not any(
                        member.config in self._explicit_finalist_configs
                        for member in behind
                    ),
                )
            candidates = [member for member in candidates if member.fn is not best.fn]
            candidates.append(best)
        candidates = self._one_member_per_kernel(candidates)
        for member in candidates:
            if not member.perfs or not math.isfinite(
                self._finalist_history_perf(member)
            ):
                continue
            existing = by_config.get(member.config)
            if existing is None or self._finalist_history_perf(
                member
            ) < self._finalist_history_perf(existing):
                by_config[member.config] = member

        live_candidates = [
            member for member in candidates if math.isfinite(member.perf)
        ]
        if math.isfinite(best.perf):
            fallback = best
        elif live_candidates:
            fallback = min(live_candidates, key=performance)
        else:
            raise exc.NoConfigFound

        use_final_selection = self._final_selection_enabled()
        # The single-pass verification is skipped once a wall-clock budget is
        # spent; the final selection instead reserved its share of the budget
        # during the search (``_budget_reserve_seconds``) and sizes itself to
        # what is left (``_final_selection_plan``).
        if not use_final_selection and self._autotune_budget_exceeded_across_ranks():
            return fallback
        top_k = self._final_rebenchmark_top_k()
        if top_k <= 1:
            return fallback

        pinned = [
            member
            for config, member in by_config.items()
            if config in self._pinned_finalist_configs
        ]
        pinned_configs = ConfigSet(member.config for member in pinned)
        remaining = [
            member
            for member in by_config.values()
            if member.config not in pinned_configs
        ]
        ranked = sorted(remaining, key=self._finalist_history_perf)
        # (the search's best reading, of a pinned config or not)
        best_reading = min(
            (self._finalist_history_perf(member) for member in by_config.values()),
            default=inf,
        )
        # The compiler seeds that a backend's cut takes out of the pinned
        # places (none on a backend without one). One of them can still be
        # shortlisted below, as the incumbent or for its family.
        seeds = 0
        cut_seeds: list[PopulationMember] = []
        if use_final_selection:
            pinned, cut_seeds, seeds = self._shortlisted_pinned(pinned, best_reading)
        finalists = [*pinned, *ranked[:top_k]]
        # The incumbent defends its title even when later phases re-timed it
        # above the shortlist's search numbers.
        incumbent = by_config.get(best.config)
        if incumbent is not None and incumbent not in finalists:
            finalists.append(incumbent)
        if use_final_selection:
            # The family quota: the best config of a body the search's
            # readings rank below the cut still gets its screen window (and
            # its rounds when it survives the screen), see
            # ``FinalSelectionConfig.family_finalists``. The incumbent's
            # family is represented already. A seed the backend's cut left
            # out stands for its family like any config below the cut.
            assert self.final_selection is not None
            below_cut = [member for member in ranked[top_k:] if member is not incumbent]
            if cut_seeds:
                below_cut = sorted(
                    [
                        *below_cut,
                        *(member for member in cut_seeds if member is not incumbent),
                    ],
                    key=self._finalist_history_perf,
                )
            finalists.extend(
                self._family_representatives(
                    "shortlist",
                    [member.config for member in finalists],
                    [
                        (member, member.config, self._finalist_history_perf(member))
                        for member in below_cut
                    ],
                    best=best_reading,
                    policy=self.final_selection,
                )
            )
        # The search's own pick, before a releasing twin joins.
        before = min(finalists, key=performance, default=None)
        twins = (
            self._releasing_twins(finalists, by_config)
            if self._followed_in_sequence
            else []
        )
        finalists.extend(
            twin for twin in twins if not any(twin is other for other in finalists)
        )
        if len(finalists) < 2 or before is None:
            live_finalists = [
                member for member in finalists if math.isfinite(member.perf)
            ]
            return min(live_finalists, key=performance, default=fallback)

        if use_final_selection:
            self._warn_ignored_final_rebenchmark_envs()
            plan = self._final_selection_plan(len(finalists))
            if plan is None:
                return fallback
            seed_spread = self._final_selection_seed_spread()
            # (the seeds the cut took out that no other rule put back)
            shortlisted = {id(member) for member in finalists}
            left_out = sum(id(member) not in shortlisted for member in cut_seeds)
            if left_out:
                assert seed_spread is not None
                self.log(
                    f"Final selection shortlist: {left_out} of {seeds} pinned "
                    f"compiler seeds read beyond {seed_spread:g}x of the search's "
                    f"best reading ({self.format_performance(best_reading)}) and "
                    "are left out."
                )
            # (the cut compares readings of the search's timer only:
            # ``_shortlisted_pinned``)
            by_events = sum(
                member.config not in self._explicit_finalist_configs
                and self._reads_by_events_alone(member)
                for member in pinned
            )
            if seed_spread is not None and by_events:
                if plan.screens(len(finalists)):
                    reader = "the screen reads them"
                elif plan.screen_rep_ms > 0:
                    reader = (
                        "a shortlist this short is not screened, and the "
                        "rounds read them"
                    )
                else:
                    reader = (
                        "this selection runs without a screen, and the rounds "
                        "read the ones their ranking takes"
                    )
                self.log(
                    f"Final selection shortlist: {by_events} of {seeds} pinned "
                    "compiler seeds kept a CUDA-event reading (the search's "
                    "timer did not read the config again) and stay shortlisted "
                    f"whatever it says: {reader}."
                )
            after = self._run_final_selection(
                finalists,
                pinned_configs,
                before if incumbent is None else incumbent,
                plan,
                twins=twins,
                # (how the shortlist the table reports was cut; the table is
                # written also where no finalist is left to return)
                seed_cut=None
                if seed_spread is None
                else {"seed_spread": seed_spread, "seeds_cut": left_out},
            )
        else:
            # Finalists have already survived the normal benchmark path. Time
            # the last shortlist with the paired event-based interleaved bench
            # so clock/thermal drift between per-candidate timing windows
            # cannot mis-rank near-tied finalists (unpaired sequential steady
            # windows measured 1-3% apart on identical configs). If a user
            # explicitly opts into isolated finalist timing, keep suspicious
            # confirmation enabled for the in-process fallback.
            use_isolated = self._final_rebenchmark_use_isolated()
            finalists = self._within_final_rebenchmark_spread(
                finalists,
                [*pinned, *([incumbent] if incumbent is not None else []), *twins],
            )
            if len(finalists) < 2:
                live_finalists = [
                    member for member in finalists if math.isfinite(member.perf)
                ]
                return min(live_finalists, key=performance, default=fallback)
            self.rebenchmark(
                finalists,
                desc=f"Final verification top {len(finalists)} configs",
                target_ms=self._final_rebenchmark_target_ms(),
                use_isolated=use_isolated,
                confirm_suspicious=use_isolated,
                use_interleaved=not use_isolated,
                candidate_private_args=use_isolated,
            )
            live_finalists = [
                member for member in finalists if math.isfinite(member.perf)
            ]
            if not live_finalists:
                raise exc.NoConfigFound
            after = self._select_finalist(live_finalists, pinned_configs)
        if _config_key(after.config) != _config_key(before.config):
            self.log(
                "Final verification selected a different config: "
                f"{self.format_performance(before.perf)} -> "
                f"{self.format_performance(after.perf)}"
            )
        return after

    def _final_selection_seed_spread(self) -> float | None:
        """The factor of the search's best reading beyond which the final
        selection takes a pinned compiler seed out of its shortlist
        (``Backend.final_selection_seed_spread``); None, which shortlists
        every pinned seed, on a backend that names none and for a search
        built without a config spec."""
        backend = self._final_rebenchmark_backend()
        return None if backend is None else backend.final_selection_seed_spread()

    def _shortlisted_pinned(
        self, pinned: list[PopulationMember], best: float
    ) -> tuple[list[PopulationMember], list[PopulationMember], int]:
        """The pinned configs that keep their place in the final selection's
        shortlist, in their order; the compiler seeds that lose it, best
        first; and how many of the pinned configs are compiler seeds.

        A pinned config is shortlisted whatever the search read for it, and
        every shortlisted config costs a screen window when the selection
        screens. Where the backend names a spread
        (``Backend.final_selection_seed_spread``), a compiler seed whose
        reading (the one the shortlist is ranked by) is beyond that factor
        of ``best``, the search's best reading, loses the place: the search
        timed it, and a config that much behind does not win the steady
        windows. The best ``_FINAL_SELECTION_SEED_FLOOR`` seeds (by that
        same reading, an event reading where a seed holds no other) keep
        theirs whatever they read, so the rounds always have a best pinned
        seed, and so does every config that another pin holds
        (``pin_finalist_config``). So does the seed that stands for a
        defending default's kernel (``_stands_for_defending_default``):
        that code runs the rounds whatever the search read for it, which it
        can only as a finalist. A seed that lost its place can still be
        shortlisted as the search's incumbent or for its family
        (``final_rebenchmark_best``).

        The cut compares readings of one timer. In a search that moved to
        the trace or to graph replays, a seed of the initial population
        beyond that timer's reach still holds its CUDA-event reading
        (``_reads_by_events_alone``), which is the kernel's time plus the
        launch's time on the host: beside a best reading that leaves the
        host out it says nothing of the kernel, so such a seed keeps its
        place, and the selection reads it beside the other finalists, with
        the timer of its own windows (the search's, unless the selection
        names a regime of its own, ``HELION_AUTOTUNE_FINAL_L2_FLUSH``): in
        its screen window where the shortlist is screened, and in the
        rounds where the shortlist is too short for a screen
        (``_run_final_selection``, whose rule covers every ranked finalist
        on such a reading, pinned or not). Where a budget shed the screen,
        the ranking decides, and such a seed can stay unread. (Such a seed
        read a replay batch of kernel time or more between two events,
        ``_settled_reach``.)
        """
        spread = self._final_selection_seed_spread()
        if spread is None or not math.isfinite(best):
            return pinned, [], 0
        seeds = sorted(
            (
                member
                for member in pinned
                if member.config not in self._explicit_finalist_configs
            ),
            key=self._finalist_history_perf,
        )
        cut = [
            member
            for member in seeds[_FINAL_SELECTION_SEED_FLOOR:]
            if self._finalist_history_perf(member) > best * spread
            and not self._reads_by_events_alone(member)
            and not self._stands_for_defending_default(member)
        ]
        cut_ids = {id(member) for member in cut}
        return (
            [member for member in pinned if id(member) not in cut_ids],
            cut,
            len(seeds),
        )

    def _family_representatives(
        self,
        stage: str,
        represented: Iterable[Config],
        candidates: Sequence[tuple[_T, Config, float]],
        *,
        best: float,
        policy: FinalSelectionConfig,
    ) -> list[_T]:
        """The family quota of the final selection at one of its two cuts.

        ``candidates`` are the configs the cut dropped, best first, each with
        the reading the cut ranked by; ``represented`` the configs it kept.
        Returns the first candidate of every family (the values of the
        spec's ``final_selection_family_keys``) no kept config belongs to,
        closest to ``best`` first, at most ``policy.family_finalists`` of
        them, each reading within ``policy.family_spread`` of ``best``.
        """
        keys = self._final_selection_family_keys()
        quota = policy.family_finalists
        if not keys or quota <= 0 or not candidates or not math.isfinite(best):
            return []
        families = {
            _config_value_key(_config_family(config, keys)) for config in represented
        }
        admitted: list[_T] = []
        notes: list[str] = []
        for item, config, reading in candidates:
            family = _config_family(config, keys)
            family_key = _config_value_key(family)
            if family_key in families:
                continue
            if not math.isfinite(reading) or reading > best * policy.family_spread:
                # the candidates are ranked, so no later one is closer
                break
            families.add(family_key)
            admitted.append(item)
            notes.append(
                f"{_family_label(family)} at {self.format_performance(reading)} "
                f"({reading / best - 1.0:+.1%})"
            )
            if len(admitted) >= quota:
                break
        if admitted:
            self.log(
                f"Final selection family quota ({stage}): kept the best config of "
                f"{len(admitted)} more "
                f"{'family' if len(admitted) == 1 else 'families'} "
                f"({'/'.join(keys)}) within {policy.family_spread:g}x of the best "
                f"{self.format_performance(best)}: " + "; ".join(notes)
            )
        return admitted

    def _select_finalist(
        self,
        live: Sequence[PopulationMember],
        pinned_configs: MutableSet[Config],
        tie: Callable[[PopulationMember], float] = _no_tie,
    ) -> PopulationMember:
        """The fastest of ``live`` by ``(perf, tie)`` after the two tie rules,
        the backend's preference
        (``_prefer_backend_preference_within_tolerance``) and the pinned
        seed's (``_prefer_pinned_within_tolerance``), ``tie`` applied to each
        step (a pinned seed would otherwise win a tie of medians whatever its
        rounds read).  A followed kernel takes the pinned seed's first and
        the preference last, its band still measured from the fastest, so a
        pinned seed that is the fastest finalist cannot undo the release of
        its twin (``_releasing_twins``); every other kernel keeps the
        preference first.  (Under a warm ranking regime, set by environment,
        the cold tiebreak column, ``_break_tie_by_second_column``, can still
        pick the seed back: the twin's cold reading cannot see its
        successor's gain either.)"""
        fastest = min(live, key=lambda member: (member.perf, tie(member)))
        if self._followed_in_sequence:
            return self._prefer_backend_preference_within_tolerance(
                self._prefer_pinned_within_tolerance(
                    fastest, live, pinned_configs, tie=tie
                ),
                live,
                tie=tie,
                reference=fastest,
            )
        return self._prefer_pinned_within_tolerance(
            self._prefer_backend_preference_within_tolerance(fastest, live, tie=tie),
            live,
            pinned_configs,
            tie=tie,
        )

    def _prefer_pinned_within_tolerance(
        self,
        after: PopulationMember,
        live: Sequence[PopulationMember],
        pinned_configs: MutableSet[Config],
        key: Callable[[PopulationMember], float] = performance,
        tie: Callable[[PopulationMember], float] = _no_tie,
    ) -> PopulationMember:
        """A pinned seed within the tolerance of the best finalist wins the
        tie; ``key`` reads the timing compared (the member's perf).

        ``tie`` orders finalists whose ``key`` is equal (the mean of a
        finalist's rounds where their medians sit on a timer grid): the best
        pinned seed is the first by ``(key, tie)``, and at the edge of the
        tolerance it wins only if ``tie`` does not rank it behind ``after``.
        Without one, equal timings keep their order and a pinned seed wins
        an exact tie."""
        live_pinned = [member for member in live if member.config in pinned_configs]
        if not live_pinned:
            return after
        pinned_after = min(live_pinned, key=lambda member: (key(member), tie(member)))
        tolerance = self._final_rebenchmark_pinned_tolerance()
        if (key(pinned_after), tie(pinned_after)) <= (
            key(after) * (1.0 + tolerance),
            tie(after),
        ):
            return pinned_after
        return after

    def _steady_bench(self) -> Callable[..., float | tuple[float, ...]]:
        """The backend's steady-window timer, or the generic ``do_bench``."""
        return self.config_spec.backend.get_do_bench() or do_bench

    def _replay_timer_kwargs(self, timer: object) -> ReplayTimerArgs:
        """What an in-process ``timer`` takes to read from the graph replays
        this search settled on (``replays_candidates``); nothing otherwise
        (``LocalBenchmarkProvider.replay_timer_kwargs``)."""
        provider = self.benchmark_provider
        if not self.replays_candidates or not isinstance(
            provider, LocalBenchmarkProvider
        ):
            return {}
        return provider.replay_timer_kwargs(timer)

    def _private_benchmark_args(self, count: int) -> _PrivateBenchmarkArgs:
        """Private clones of the kernel arguments for ``count`` candidates.

        Raises ``torch.OutOfMemoryError`` when they do not fit on the device.
        """
        process_group_name = self.kernel.env.process_group_name
        clones = [
            _clone_args(self.args, process_group_name, idx_to_clone=None)
            for _ in range(count + 1)
        ]
        return _PrivateBenchmarkArgs(clones[0], clones[1:])

    def _shared_benchmark_args(self) -> Sequence[object]:
        """The kernel arguments every candidate of a re-timing shares: a clone
        of the mutated arguments when the kernel has any, else the originals."""
        mutated = self.benchmark_provider.mutated_arg_indices
        if len(mutated) == 0:
            return self.args
        return _clone_args(
            self.args, self.kernel.env.process_group_name, idx_to_clone=mutated
        )

    def _traceable(self, regime: str | None) -> str | None:
        """``regime``, with ``kernel`` (from the backend or the environment)
        replaced by ``call`` where the selection cannot time it
        (``_kernel_timer_usable``): a selection labelled ``kernel`` must not
        time with CUDA events unseen. Said once per process."""
        global _kernel_timer_fallback_warned
        if regime == "kernel" and self._times_prelude_cycles():
            # The worker uses the same cycle timer for "call" and "kernel".
            # Do not probe the trace or compare those windows twice.
            return "call"
        if regime != "kernel" or self._kernel_timer_usable():
            return regime
        if not _kernel_timer_fallback_warned:
            _kernel_timer_fallback_warned = True
            message = (
                "The final selection times per-call flushed with CUDA events: "
                "the kernel trace timer runs in the benchmark worker only (not "
                "a wall-clock one), on an NVIDIA build that collects CUDA "
                "activity, outside a process group, where the worker's trace "
                "works"
            )
            # loud only where ``kernel`` was asked for, not the backend default
            # (a plain compare: ``_l2_flush_mode_from_env`` raises on the
            # target regime's ``auto``)
            if any(
                os.environ.get(name, "").strip().lower() == "kernel"
                for name in (_L2_FLUSH_ENV, _FINAL_L2_FLUSH_ENV, _TARGET_REGIME_ENV)
            ):
                self.log.warning(message)
            else:
                self.log.debug(message)
        return "call"

    def _backend_final_regime(self) -> str | None:
        """The backend's final-selection regime
        (``Backend.default_final_selection_regime``)."""
        return self.config_spec.backend.default_final_selection_regime()

    def _events_rank_finalists(self) -> bool:
        """Whether CUDA events rank this search's finalists although its
        backend names the trace (``kernel``) for them.

        A backend names the trace for the kernels whose configs an event
        step cannot tell apart. A search that kept the event timer for its
        candidates because its kernel is long against a step
        (``events_resolve_candidates``) has no such kernel, and the trace
        is then the wrong objective: a profiling session changes what it
        times, by an amount that depends on the config. On GB300, RMSNorm
        bf16 ``[32768, 16384]``, the same loop of flushed calls first
        between CUDA events alone and then under the trace as well: every
        kernel starts 4.0 to 4.7 us behind the flush under the trace, and
        a call moves by -2.6 to +4.0 us. One kernel under two launch
        bounds (three resident blocks per SM asked of ptxas, and none)
        read 301.3 and 304.2 us in the trace, and 305.6 and 303.6 us per
        flushed call in a process that never traced, which is what a
        caller's kernel sequence runs (and what a benchmark times). Why is
        not established; the readings fit a launch that the activity API
        delays by about 4 us and a kernel that wins some of that back
        behind a memory system the flush has had time to leave. Such a
        search ranks its finalists as it ranked its candidates, per call
        between CUDA events, in a worker that ran no profiling session.
        (A search whose best reading came under the bound after its initial
        population is no such search by the time it selects:
        ``_events_still_resolve``.)
        A regime that the environment names stands
        (``final_selection_regime_named``: the selection's own, the
        search's or the target's): that selection runs as named, in the
        backend's regime where the names leave one open.
        """
        return (
            self.events_resolve_candidates
            and self._backend_final_regime() == "kernel"
            and not final_selection_regime_named()
        )

    def _events_still_resolve(self) -> None:
        """Ahead of the final verification: whether the kernel of a search
        that kept the event timer because its initial population's best
        config read at or above the bound of the timer choice
        (``events_resolve_candidates``) is still long against an event step.

        The timer is chosen once, from the initial population
        (``_settle_candidate_timer``), and a search can leave that
        population far behind: a kernel whose fast forms none of its seeds
        has. Its best configs are then read in steps of several percent of
        them, and by the events the finalists tie or stand a step apart.
        On a GB300, better-benchmark's var_mean_749a69fc18a5 (one kernel:
        a residual add and a LayerNorm with fp64 moments, 23 us in the
        benchmark at its tuned configs) started at 84 us, above CuTe's bound
        of 64 us, kept the events, and ended at 24.9 us by them; its ten
        finalists read 26.64 and 26.69 us and then 28.57 to 29.14 us by the
        central mean of the event times, two steps of the event clock, where
        the search had read all ten 25.0 to 25.7 us, and two cold searches'
        picks that read alike there took 22.6 and 23.2 us in the benchmark.
        Such a search's finalists are short against a step, which is what
        the backend names the trace for: the flag is cleared, once, and
        the selection runs in the backend's regime as that of a search that
        traced its candidates does (``_events_rank_finalists``). The
        candidates were read by the events all the same; a search that
        moved to the trace when its best reading came under the bound would
        read its later candidates there too."""
        if (
            self.events_resolve_candidates
            and self.best_perf_so_far * 1000.0 < self._events_resolve_above_us
        ):
            self.events_resolve_candidates = False
            self.log(
                f"The best config reads {self.best_perf_so_far * 1000.0:.1f} us "
                f"(under {self._events_resolve_above_us:g} us; the initial "
                "population's best read at or above it, so the candidates were "
                "timed with CUDA events): the finalists are not ranked by the "
                "events"
            )

    def _final_backend_regime(self) -> str | None:
        """``_backend_final_regime`` as this search's final selection uses
        it: none where CUDA events rank the finalists
        (``_events_rank_finalists``), so the regimes resolve as for a
        backend that names no timer."""
        return None if self._events_rank_finalists() else self._backend_final_regime()

    def _final_selection_reads_central_mean(self, regime: str | None) -> bool:
        """Whether a window of the final selection in ``regime`` is read
        by the central mean of its event times instead of their median.

        Event times sit on the device clock's grid (about 1 us on GB300,
        2 us on B200), so the median of a window is a grid value: finalists
        closer than a step tie or swap places with the phase of the grid
        (RMSNorm bf16 ``[32768, 4096]`` configs of 81.6 to 82.3 us read
        81.47 or 82.37). Their mean reads the share of samples on each
        value (``benchmarking.central_mean``). Only the selections that
        take the events in place of the trace read it
        (``_events_rank_finalists``); every other one keeps its median.
        """
        return regime == "call" and self._events_rank_finalists()

    def _final_selection_second_regime(self, regime: str) -> str | None:
        """``final_selection_second_regime`` where this process can time it,
        ``None`` when that falls back to ``regime`` itself (a ``kernel``
        target timed as ``call`` beside a ``call`` selection)."""
        second = self._traceable(
            final_selection_second_regime(regime, self._final_backend_regime())
        )
        return None if second == regime else second

    def _final_selection_regime(self) -> str:
        """The regime the final selection times its finalists in, with the
        backend's default (``final_selection_l2_flush_mode``) unless CUDA
        events rank them (``_events_rank_finalists``)."""
        regime = self._traceable(
            final_selection_l2_flush_mode(self._final_backend_regime())
        )
        assert regime is not None
        return regime

    def _final_selection_shares_arguments(
        self, regime: str, policy: FinalSelectionConfig
    ) -> bool:
        """Whether the finalists of a selection that ranks in ``regime``
        are all timed on one set of the kernel's arguments instead of a
        private copy each.

        A kernel's time depends on where its operands sit. On a GB300, a
        5 us GEMM (bf16 1024 x 1024 x 1024 with a bias and ReLU epilogue):
        four configs, each timed from the trace on five copies of the
        operands at other addresses, kept one order on every copy, 1.9%
        from the first to the last, while each moved by 2.8% between the
        copies (5.10 to 5.25 us; cuBLAS on those copies: 5.12 to 5.25).
        With a private copy per finalist that spread is each finalist's
        own: one selection read four configs of one tiling 3.8% apart
        (4.99 to 5.18 us) that read 0.6 to 1.3% apart on shared operands.

        The copies keep a finalist from reading lines a rival left in L2. A
        regime that flushes before every timed call
        (``PER_CALL_FLUSHED_REGIMES``) leaves only the lines a rival loaded
        or stored with an evict-last hint, which each window displaces
        before it starts (``do_bench``'s ``release_l2_pins``,
        ``benchmarking._release_window_l2_pins``), as a search's traced
        candidate windows and the windows behind a prelude do. Such
        a selection shares the arguments when that holds for every regime
        it may time in, the second column's included
        (``final_selection_second_regime``); a warm regime (``replay``,
        ``off``) keeps the private copies. Only where the event or trace
        timer runs the windows, on an NVIDIA device (the pins are its L2's,
        and so is the measurement above). Elsewhere the selection is as it
        was: a ROCm build's device keeps its private copies, and a device
        that is no CUDA device (XPU) never had them
        (``private_argument_copies_affordable``) and shares its arguments
        without the release."""
        if self.kernel.env.device.type != "cuda" or torch.version.hip is not None:
            return False
        regimes = [regime]
        if policy.tiebreak_rounds > 0:
            second = self._final_selection_second_regime(regime)
            if second is not None:
                regimes.append(second)
        return all(named in PER_CALL_FLUSHED_REGIMES for named in regimes)

    def _final_selection_measurer(
        self, finalists: Sequence[PopulationMember], policy: FinalSelectionConfig
    ) -> _FinalSelectionMeasurer:
        """Steady-window timer for the finalists: the killable benchmark worker
        when the search benchmarks in one, otherwise in-process. Both time in
        the final selection's L2 regime (``_final_selection_regime``), on a
        private copy of the kernel's arguments per finalist or, in a per-call
        flushed selection, on one set that every window starts on clean
        (``_final_selection_shares_arguments``)."""
        provider = self.benchmark_provider
        l2_flush_mode = self._final_selection_regime()
        central_mean = self._final_selection_reads_central_mean(l2_flush_mode)
        shares_arguments = self._final_selection_shares_arguments(l2_flush_mode, policy)
        window_s = (policy.warmup_ms + policy.rep_ms) / 1000.0
        thermal_s = (policy.thermal_warmup_ms + policy.rep_ms) / 1000.0
        # The timer sizes its repetitions from an estimate pass, so a kernel
        # that runs slower in the window than in the estimate stretches the
        # window; three times the longest window still finishes, and 15 s
        # covers a worker spawn with its wrapper and argument loads.
        timeout_s = max(
            float(self.settings.autotune_benchmark_timeout),
            3.0 * max(window_s, thermal_s) + 15.0,
        )
        if isinstance(provider, LocalBenchmarkProvider):
            in_worker = self._final_selection_in_worker()
            # (A wall-clock worker and a backend's own steady bench do not
            # know the pins: their finalists keep the copies.  So do those
            # of a kernel whose custom baseline left alone an argument that
            # the kernel writes (``_caller_snapshot``): only what the
            # baseline wrote is cloned and put back, so a finalist would be
            # timed on what its rivals left in that argument.  And, in this
            # process, those of a kernel that takes the caller's tensor
            # objects alone: a shared window runs on objects of its own.)
            shares_arguments = (
                shares_arguments
                and provider._caller_snapshot is None
                and (
                    not provider._subprocess_benchmark_uses_wall_clock()
                    if in_worker
                    else self._steady_bench() is do_bench
                    and self.kernel.takes_other_tensor_objects
                )
            )
            private_copies = (
                not shares_arguments
                and provider.private_argument_copies_affordable(len(finalists))
            )
            if in_worker:
                provider.register_isolated_candidates(
                    [member.fn for member in finalists],
                    [member.config for member in finalists],
                )
                return _WorkerFinalSelectionMeasurer(
                    provider,
                    [member.fn for member in finalists],
                    private_copies=private_copies,
                    timeout_s=timeout_s,
                    l2_flush_mode=l2_flush_mode,
                    central_mean=central_mean,
                    release_l2_pins=shares_arguments,
                )
        else:
            # (another provider's finalists share the arguments as they did)
            private_copies = False
            shares_arguments = False
        if self._input_bank_count > 1:
            raise exc.InvalidAPIUsage(
                "rotating input banks require isolated final selection"
            )
        if self._benchmark_prelude is not None:
            raise exc.InvalidAPIUsage(
                "a benchmark prelude requires the final selection's windows in "
                "the benchmark worker"
            )
        args: _PrivateBenchmarkArgs | Sequence[object] | None = None
        if private_copies and not dist.is_initialized():
            try:
                args = self._private_benchmark_args(len(finalists))
            except torch.OutOfMemoryError:
                self.log.warning(
                    "Final selection could not allocate private argument copies; "
                    "finalists share one argument set."
                )
        if args is None:
            args = self._shared_benchmark_args()
        return _InProcessFinalSelectionMeasurer(
            [member.fn for member in finalists],
            args,
            self._steady_bench(),
            process_group_name=self.kernel.env.process_group_name,
            log=self.log,
            l2_flush_mode=l2_flush_mode,
            timer_kwargs=self._replay_timer_kwargs(self._steady_bench()),
            central_mean=central_mean,
            release_l2_pins=shares_arguments,
            pristine=self.args if shares_arguments else None,
        )

    @_retry_without_private_copies
    def _run_final_selection(
        self,
        finalists: list[PopulationMember],
        pinned_configs: MutableSet[Config],
        incumbent: PopulationMember,
        policy: FinalSelectionConfig,
        twins: Sequence[PopulationMember] = (),
        *,
        seed_cut: Mapping[str, object] | None = None,
    ) -> PopulationMember:
        """Pick the returned config with interleaved harness-grade windows.

        The shortlist is screened once in the sustained clock regime (when it
        is long enough to be worth it), the best ``top_k`` survivors plus the
        best pinned seed, the ``incumbent`` and the releasing ``twins``
        (``_releasing_twins``) then run ``rounds`` rounds of
        steady windows whose order alternates every round, and the median
        across rounds decides (see ``FinalSelectionConfig``). The kernel of
        a promoted default runs the rounds too, where the backend asks and
        a live finalist stands for it (``_stands_for_defending_default``).
        When the selection's L2 regime calls for a second one
        (``final_selection_second_regime``), the finalists tied within
        ``policy.tie_tolerance`` of the best median (every complete finalist
        under an explicit target regime) run ``policy.tiebreak_rounds`` more
        rounds in it, and that column breaks the tie (selects outright under
        the explicit target, whose medians then become the finalists' perf).
        In a rotating-bank ``off`` selection with no second L2 regime,
        finalists tied within ``policy.tie_tolerance`` at sustained clocks
        whose settled search readings diverge by more than
        ``policy.tie_tolerance`` instead run ``policy.tiebreak_rounds``
        alternating rested burst rounds to break the tie without altering the
        recorded sustained perf.
        Every decision that depends on a reading is taken by rank 0 and
        broadcast, so distributed ranks time the same finalist in every
        window. ``seed_cut`` is what the caller records of a backend's cut
        of the shortlist: it goes into the phase's record with the table.
        """
        start = time.perf_counter()
        count = len(finalists)
        # Rebenchmark failures can invalidate these lists in place, including
        # source aliases that the screen drops. Keep the original readings.
        search_perfs = [
            member.perfs[0] if member.perfs else None for member in finalists
        ]
        # Latest settled search reading (``member.perf``, not the low-water
        # ``_finalist_history_perf``): bank-cycle re-timing updates ``perf`` to
        # the median of its search windows, so an optimistic first sample that
        # later settled higher still reflects its settled search latency.
        settled_search_perfs = [
            member.perf if math.isfinite(member.perf) else inf for member in finalists
        ]
        screen: list[float | None] = [None] * count
        screen_attempted = [False] * count
        readings: list[list[float]] = [[] for _ in range(count)]
        failures: list[Literal["error", "timeout"] | None] = [None] * count
        screen_failures: list[Literal["error", "timeout"] | None] = [None] * count
        warmup_failures: list[Literal["error", "timeout"] | None] = [None] * count
        broadcast_failures: list[Literal["error", "timeout"] | None] = [None] * count
        warmup_status: Literal["not_run", "ok", "incomplete", "error", "timeout"] = (
            "not_run"
        )
        # A missing reading or timeout in the second regime leaves the
        # ranking median usable. A runtime error rules out both regimes.
        second: list[list[float]] = [[] for _ in range(count)]
        second_failures: list[Literal["error", "timeout"] | None] = [None] * count
        second_regime: str | None = None
        burst_tiebreak = False
        select_by_second = False
        group: list[int] = []
        family_survivors: list[int] = []
        defender: int | None = None
        process_group_name = self.kernel.env.process_group_name

        def policy_statuses(
            failed: list[Literal["error", "timeout"] | None],
        ) -> list[Literal["error", "timeout"] | None]:
            _, statuses = self._resolve_isolated_rebenchmark_results(
                finalists,
                [
                    IsolatedBenchmarkFailure(status) if status else None
                    for status in failed
                ],
            )
            return statuses

        def commit_results(
            members: Sequence[PopulationMember],
            results: Sequence[IsolatedBenchmarkTiming],
            failed: list[Literal["error", "timeout"] | None],
        ) -> list[PopulationMember]:
            # A completed selection: the survivors' results and the failures of
            # every stage in one application. A terminal local-worker abort
            # applies its failures through ``_exclude_failed_members``. Retry
            # attempts never reach this commit.
            failed_members = [
                (member, status)
                for member, status in zip(
                    finalists, policy_statuses(failed), strict=True
                )
                if status is not None
            ]
            observed = [*members, *(member for member, _ in failed_members)]
            if not observed:
                return []
            timings, statuses = self._resolve_isolated_rebenchmark_results(
                members, results
            )
            return self._apply_rebenchmark_timings(
                observed,
                [*timings, *([inf] * len(failed_members))],
                failure_statuses=[*statuses, *(status for _, status in failed_members)],
                trace_results=[
                    *results,
                    *(IsolatedBenchmarkFailure(status) for _, status in failed_members),
                ],
            )

        def quarantine_targets(
            failed: list[Literal["error", "timeout"] | None],
        ) -> set[int]:
            # Decide eligibility without changing search state: a private-copy
            # retry must discard this attempt's observations in every phase.
            targets, _ = self._rebenchmark_failure_targets(
                finalists, policy_statuses(failed)
            )
            return {id(member) for member, _ in targets}

        def take(
            index: int,
            warmup_ms: int,
            rep_ms: int,
            regime: str | None = None,
            failed: list[Literal["error", "timeout"] | None] = failures,
        ) -> float | None:
            result = measurer.measure(index, warmup_ms, rep_ms, l2_flush_mode=regime)
            reading, status = _classify_final_selection_result(result)
            if status == "error" or status == "timeout":
                failed[index] = status
            return reading

        def complete_medians(
            samples: list[list[float]],
            failed: list[Literal["error", "timeout"] | None],
            rounds: int,
        ) -> dict[int, float]:
            # A finalist competes on the median of a reading from every
            # round: a round it failed, timed out or produced no reading in
            # disqualifies it (one lucky reading must not win over
            # consistently timed rivals).
            return {
                index: statistics.median(samples[index])
                for index in survivors
                if failed[index] is None and len(samples[index]) == rounds > 0
            }

        def run_rounds(
            order_base: list[int],
            rounds: int,
            samples: list[list[float]],
            failed: list[Literal["error", "timeout"] | None],
            regime: str | None,
            *,
            warmup_ms: int = policy.warmup_ms,
            rep_ms: int = policy.rep_ms,
            idle_s: float = 0.0,
        ) -> None:
            for round_index in range(rounds):
                # A finalist that failed, timed out or missed a reading in
                # an earlier round cannot compete (it needs a reading from
                # every round), so it is not timed again: a hung finalist
                # would otherwise cost every remaining round a timeout.
                disqualified = sync_object(
                    [
                        index
                        for index in order_base
                        if failed[index] is not None
                        or len(samples[index]) < round_index
                    ],
                    process_group_name=process_group_name,
                )
                order = order_base if round_index % 2 == 0 else order_base[::-1]
                for index in order:
                    if index in disqualified:
                        continue
                    if idle_s > 0.0:
                        time.sleep(idle_s)
                    reading = take(index, warmup_ms, rep_ms, regime, failed)
                    if reading is not None:
                        samples[index].append(reading)

        regime_label = self._final_selection_regime()
        try:
            with self._final_selection_measurer(finalists, policy) as measurer:
                regime_label = getattr(measurer, "regime_label", regime_label)
                warmup_skipped: set[int] = set()
                if policy.thermal_warmup_ms > 0:
                    warmup_index = finalists.index(incumbent)
                    warmup_result = measurer.warm(
                        warmup_index, policy.thermal_warmup_ms
                    )
                    _, warmup_status = _classify_final_selection_result(warmup_result)
                    if warmup_status == "error" or warmup_status == "timeout":
                        warmup_failures[warmup_index] = warmup_status
                    # Rank 0 decides which warmup failures must not run again.
                    # Synchronize before choosing screen windows so every rank
                    # takes the same windows even when local warmups disagree.
                    warmup_quarantined = quarantine_targets(warmup_failures)
                    warmup_skipped = {
                        index
                        for index in range(count)
                        if warmup_failures[index] is not None
                        or id(finalists[index]) in warmup_quarantined
                    }
                    # Rank-specialized source equivalence can differ. These
                    # indices protect the screen-window schedule only; they
                    # do not globalize later source-alias invalidation. The
                    # distributed in-process measurer returns no typed failures.
                    warmup_failures, warmup_status, warmup_skipped = sync_object(
                        (warmup_failures, warmup_status, warmup_skipped),
                        process_group_name=process_group_name,
                    )
                    broadcast_failures = warmup_failures
                if warmup_status == "error" or warmup_status == "timeout":
                    self.log.warning(
                        f"Final selection warmup failed for {incumbent.config} "
                        f"in this attempt: {warmup_status}."
                    )
                screened = policy.screens(count)
                if screened:
                    for index in range(count):
                        if index in warmup_skipped:
                            continue
                        screen_attempted[index] = True
                        screen[index] = take(
                            index,
                            policy.screen_warmup_ms,
                            policy.screen_rep_ms,
                            failed=screen_failures,
                        )

                rank_perfs = (
                    [inf if reading is None else reading for reading in screen]
                    if screened
                    else [self._finalist_history_perf(member) for member in finalists]
                )
                # All ranks report the evidence that rank 0 used for the cut,
                # even if another rank saw a different reading or failure.
                (
                    search_perfs,
                    settled_search_perfs,
                    screen,
                    screen_failures,
                    rank_perfs,
                ) = sync_object(
                    (
                        search_perfs,
                        settled_search_perfs,
                        screen,
                        screen_failures,
                        rank_perfs,
                    ),
                    process_group_name=process_group_name,
                )
                # Failed warmups were not screened, so these observations are
                # disjoint. Keep one failure per finalist for the later commit.
                preselection_failures: list[Literal["error", "timeout"] | None] = [
                    warmup_failure or screen_failure
                    for warmup_failure, screen_failure in zip(
                        warmup_failures, screen_failures, strict=True
                    )
                ]
                broadcast_failures = preselection_failures
                # An error also excludes config and source aliases. Flash
                # extends this to timeouts.
                preselection_quarantined = quarantine_targets(preselection_failures)
                alive = [
                    index
                    for index in range(count)
                    if preselection_failures[index] is None
                    and id(finalists[index]) not in preselection_quarantined
                ]
                ranked = sorted(alive, key=rank_perfs.__getitem__)
                survivors = ranked[: policy.top_k]
                pinned_alive = [
                    index
                    for index in ranked
                    if finalists[index].config in pinned_configs
                ]
                if pinned_alive and pinned_alive[0] not in survivors:
                    survivors.append(pinned_alive[0])
                # The incumbent defends its title like the pinned seed: it
                # was shortlisted even where later phases re-timed it above
                # the shortlist's search numbers, which rank it last here
                # whenever the shortlist is not screened.
                incumbent_index = finalists.index(incumbent)
                if incumbent_index in alive and incumbent_index not in survivors:
                    survivors.append(incumbent_index)
                # So does the code the kernel runs without autotuning,
                # where the backend asks: the best-ranked finalist that
                # stands for the default's kernel
                # (``_stands_for_defending_default``), so the rounds gain
                # one finalist at most. The pick is then compared with that
                # kernel in the same windows, not only with the best pinned
                # seed of one screen window.
                defender = next(
                    (
                        index
                        for index in ranked
                        if self._stands_for_defending_default(finalists[index])
                    ),
                    None,
                )
                if defender is not None and defender not in survivors:
                    survivors.append(defender)
                # So does a releasing twin (``_releasing_twins``): it is there
                # for the preference band, which reads it in the rounds.
                for twin in twins:
                    twin_index = finalists.index(twin)
                    if twin_index in alive and twin_index not in survivors:
                        survivors.append(twin_index)
                # A ranked finalist still on its CUDA-event readings
                # (``_reads_by_events_alone``: any of them, a pinned compiler
                # seed or a config the search's ranking shortlisted, on a
                # backend that cuts its seeds or not) has no reading this
                # ranking can use: where the shortlist is too short to
                # screen, it is ranked by a reading that holds the launch's
                # host time, and the rounds are the only windows left to
                # read it beside the other finalists, with the selection's
                # timer. Such a shortlist is ``top_k + 1`` configs at the
                # most, so the rounds take at most one config more than the
                # ranking gave them. Where a budget shed the screen
                # (``screen_rep_ms`` 0) the plan's finalists are all the
                # budget has, and the ranking stands.
                if not screened and policy.screen_rep_ms > 0:
                    survivors.extend(
                        index
                        for index in ranked
                        if index not in survivors
                        and self._reads_by_events_alone(finalists[index])
                    )
                # The family quota: the best-ranked config of a body the cut
                # dropped runs the rounds too (the screen is one window, the
                # rounds a median of four at the sustained clock). The seed,
                # the incumbent and a defending default count as
                # represented, so the quota goes to families none of them
                # belongs to.
                family_survivors = self._family_representatives(
                    "screen" if screened else "rounds",
                    [finalists[index].config for index in survivors],
                    [
                        (index, finalists[index].config, rank_perfs[index])
                        for index in ranked[policy.top_k :]
                        if index not in survivors
                    ],
                    best=rank_perfs[ranked[0]] if ranked else inf,
                    policy=policy,
                )
                survivors.extend(family_survivors)
                # rank 0 decides who goes on so every rank runs the same windows
                survivors = sync_object(
                    survivors, process_group_name=process_group_name
                )
                run_rounds(survivors, policy.rounds, readings, failures, None)

                def eligible_medians() -> dict[int, float]:
                    round_quarantined = quarantine_targets(failures)
                    return {
                        index: median
                        for index, median in complete_medians(
                            readings, failures, policy.rounds
                        ).items()
                        if id(finalists[index]) not in round_quarantined
                    }

                if policy.tiebreak_rounds > 0:
                    second_regime = self._final_selection_second_regime(regime_label)
                if second_regime is not None:
                    select_by_second = final_selection_target_regime() != "auto"
                    group = sync_object(
                        self._final_selection_second_group(
                            eligible_medians(),
                            policy,
                            select_by_second=select_by_second,
                        ),
                        process_group_name=process_group_name,
                    )
                    run_rounds(
                        group,
                        policy.tiebreak_rounds,
                        second,
                        second_failures,
                        second_regime,
                    )
                elif self._final_selection_burst_tiebreak_eligible(
                    regime_label, second_regime, policy
                ):
                    tied = self._final_selection_second_group(
                        eligible_medians(),
                        policy,
                        select_by_second=False,
                    )
                    group = sync_object(
                        tied
                        if self._burst_tiebreak_warranted(
                            tied, settled_search_perfs, policy
                        )
                        else [],
                        process_group_name=process_group_name,
                    )
                    if len(group) > 1:
                        burst_tiebreak = True
                        second_regime = "burst"
                        run_rounds(
                            group,
                            policy.tiebreak_rounds,
                            second,
                            second_failures,
                            None,
                            warmup_ms=_BURST_TIEBREAK_WARMUP_MS,
                            rep_ms=min(policy.rep_ms, _BURST_TIEBREAK_REP_MS),
                            idle_s=_BURST_TIEBREAK_IDLE_S,
                        )
        except BenchmarkWorkerUnkillable as error:
            self._record_unkillable(finalists, error)
            # Worker benchmarks are local: the provider disables them when
            # distributed is initialized. Preserve this attempt's known
            # failures on a terminal abort, without committing retry attempts.
            # Failed warmups skip screening; failed screens skip the rounds,
            # so these three failure lists are disjoint at every index.
            # An error in the second column also makes the kernel unsafe.
            # For a synthetic distributed abort, only already-broadcast
            # evidence is safe here; never synchronize from this handler or
            # promote partial rank-local screen/round observations.
            distributed = dist.is_initialized()
            abort_failures = list(broadcast_failures)
            if not distributed:
                for index in range(count):
                    abort_failures[index] = (
                        warmup_failures[index]
                        or screen_failures[index]
                        or failures[index]
                    )
                    if second_failures[index] == "error":
                        abort_failures[index] = "error"
            if (
                not distributed
                and error.fn_index is not None
                and 0 <= error.fn_index < count
                and abort_failures[error.fn_index] is None
            ):
                # The fatal local candidate needs the same flash alias policy
                # as ordinary timeouts. Synthetic distributed aborts add no
                # unbroadcast evidence beyond the existing direct exclusion.
                abort_failures[error.fn_index] = "timeout"
            # No direct failure can win the fallback, even a timeout
            # outside flash that leaves the earlier readings intact.
            self._exclude_failed_members(finalists, abort_failures)
            raise

        members = [finalists[index] for index in survivors]
        results: list[IsolatedBenchmarkTiming] = []
        medians = complete_medians(readings, failures, policy.rounds)
        for index in survivors:
            status = failures[index]
            if status is not None:
                results.append(IsolatedBenchmarkFailure(status))
            else:
                results.append(medians.get(index))
        # The second column, per survivor: None where it was not timed or
        # missed a round, the failure where it failed there.
        second_results: list[IsolatedBenchmarkTiming] = []
        second_medians = complete_medians(
            second, second_failures, policy.tiebreak_rounds
        )
        for index in survivors:
            status = second_failures[index]
            if index not in group:
                second_results.append(None)
            elif status is not None:
                second_results.append(IsolatedBenchmarkFailure(status))
            else:
                second_results.append(second_medians.get(index))
        results, second_results, reported_readings, reported_second = sync_object(
            (results, second_results, readings, second),
            process_group_name=process_group_name,
        )
        # Warmup and screen failures are absent from the survivors, but must
        # quarantine their source just like failures in the rounds. Commit
        # all stages only after completing without a private-copy retry.
        committed = [
            other
            if isinstance(other, IsolatedBenchmarkFailure) and other.status == "error"
            else result
            for result, other in zip(results, second_results, strict=True)
        ]
        invalidated = commit_results(members, committed, preselection_failures)
        quarantined = {id(member): member.status for member in invalidated}
        selected_by = regime_label

        def log_selection(selected: PopulationMember | None) -> None:
            self._log_final_selection(
                finalists,
                survivors,
                screen,
                reported_readings,
                results,
                selected,
                pinned_configs,
                policy,
                wall_s=time.perf_counter() - start,
                regime_label=regime_label,
                second=reported_second,
                second_results=second_results,
                second_group=group,
                second_regime=second_regime,
                burst_tiebreak=burst_tiebreak,
                select_by_second=select_by_second,
                selected_by=selected_by if selected is not None else None,
                family_indices=family_survivors,
                defender=defender,
                incumbent=incumbent,
                quarantined=quarantined,
                screen_attempted=screen_attempted,
                search_perfs=search_perfs,
                rank_perfs=rank_perfs,
                screen_failures=screen_failures,
                warmup_status=warmup_status,
                seed_cut=seed_cut,
            )

        live = [
            member
            for member, result in zip(members, results, strict=True)
            if isinstance(result, float) and math.isfinite(member.perf)
        ]
        if not live:
            live = [
                member
                for member, result in zip(members, results, strict=True)
                if not isinstance(result, IsolatedBenchmarkFailure)
                and math.isfinite(member.perf)
            ]
            if not live:
                # A screen-passed finalist cut from the rounds still has a
                # valid search measurement. A failure of every round survivor
                # must not discard it, nor revive direct or source-alias failures.
                live = [
                    member
                    for index, member in enumerate(finalists)
                    if index not in survivors
                    and screen[index] is not None
                    and preselection_failures[index] is None
                    and id(member) not in quarantined
                    and math.isfinite(member.perf)
                ]
                if live:
                    selected_by = "search fallback"
            fallback = (
                "keeping the best eligible search config."
                if live
                else "no eligible config remains."
            )
            self.log.warning(
                "Final selection took no eligible complete steady-window readings; "
                f"{fallback}"
            )
        elif len(live) < len(members):
            # finalists rarely fail here: they all ran in the search
            self.log.warning(
                f"Final selection took no eligible complete steady-window readings for "
                f"{len(members) - len(live)} of {len(members)} finalists; "
                "selecting among the rest."
            )
        if not live:
            log_selection(None)
            raise exc.NoConfigFound

        def round_mean(
            column: Sequence[Sequence[float]],
        ) -> Callable[[PopulationMember], float]:
            """The tie-break of a pick by the medians of ``column``'s rounds.

            A bank cycle's reading comes from event times that sit on the
            device timer's grid (``central_mean``). A window of a few
            replays reads one of a few values between two steps of that
            grid, and the median of the rounds is one of those or halfway
            between two, so finalists closer than that tie. The mean of a
            finalist's rounds separates the tied ones. Every other regime
            ranks by the median alone."""
            if self._input_bank_count <= 1:
                return _no_tie
            means = {
                id(finalists[index]): statistics.fmean(column[index])
                for index in survivors
                if column[index]
            }
            return lambda member: means.get(id(member), 0.0)

        after = self._select_finalist(
            live, pinned_configs, round_mean(reported_readings)
        )

        # An error in the second regime can quarantine an alias that
        # completed all its windows. Never restore its median.
        second_by_position = {
            position: result
            for position, result in enumerate(second_results)
            if isinstance(result, float) and id(members[position]) not in quarantined
        }
        # the regime whose column selected ``after``
        if select_by_second:
            if second_by_position:
                # The target regime is the one the kernel is scored in, so
                # its medians are the finalists' perf from here on. A
                # finalist that timed out or missed a round in that column
                # keeps the ranking regime's median as its perf (the table
                # names the regime of each column and its
                # ``second_disqualified`` verdict) and cannot be selected,
                # as a finalist without a complete ranking median keeps the
                # search's perf and cannot be.
                timed = [members[position] for position in second_by_position]
                self._apply_rebenchmark_timings(
                    timed, list(second_by_position.values())
                )
                live_second = [member for member in timed if math.isfinite(member.perf)]
                if live_second:
                    # the same pick, with that column's rounds as tie-break
                    after = self._select_finalist(
                        live_second, pinned_configs, round_mean(reported_second)
                    )
                    selected_by = second_regime
            if selected_by != second_regime:
                self.log.warning(
                    f"Final selection took no eligible complete readings in the L2 "
                    f"{second_regime} regime; selecting by the L2 {regime_label} "
                    "column."
                )
        elif second_by_position:
            after = self._break_tie_by_second_column(
                after, members, second_by_position, pinned_configs, policy
            )
        log_selection(after)
        return after

    @staticmethod
    def _final_selection_second_group(
        medians: dict[int, float],
        policy: FinalSelectionConfig,
        *,
        select_by_second: bool,
    ) -> list[int]:
        """The finalists the second regime times, in survivor order: every
        finalist with a complete median under an explicit target regime,
        else those tied within ``policy.tie_tolerance`` of the best median
        (none when the best stands alone: nothing to break)."""
        if not medians:
            return []
        if select_by_second:
            return list(medians)
        best = min(medians.values())
        tied = [
            index
            for index, median in medians.items()
            if median <= best * (1.0 + policy.tie_tolerance)
        ]
        return tied if len(tied) > 1 else []

    @staticmethod
    def _burst_tiebreak_warranted(
        tied: Sequence[int],
        settled_search_perfs: Sequence[float],
        policy: FinalSelectionConfig,
    ) -> bool:
        """Whether finalists tied in sustained bank-cycle windows diverge enough
        in their settled search readings (``member.perf``) to warrant rested
        burst tie-break rounds.

        Requires at least two tied finalists with finite positive settled
        search readings whose spread exceeds ``policy.tie_tolerance``; when
        search timings already agree (or the sustained winner stands alone), no
        burst rounds run.
        """
        if len(tied) < 2:
            return False
        readings = [
            reading
            for index in tied
            if math.isfinite(reading := settled_search_perfs[index]) and reading > 0
        ]
        if len(readings) < 2:
            return False
        return max(readings) > min(readings) * (1.0 + policy.tie_tolerance)

    def _break_tie_by_second_column(
        self,
        after: PopulationMember,
        members: Sequence[PopulationMember],
        second_by_position: dict[int, float],
        pinned_configs: MutableSet[Config],
        policy: FinalSelectionConfig,
    ) -> PopulationMember:
        """Among the finalists tied in the ranking regime, the fastest in the
        second regime wins unless ``after`` (the ranking regime's pick) is
        within ``policy.tie_tolerance`` of it there too; a pinned seed within
        its tolerance of that fastest keeps its preference."""
        positions = [
            position for position in second_by_position if members[position] is after
        ]
        if not positions:
            # ``after`` has no complete median in the second column: either
            # the pinned preference reached outside the tied group, or the
            # ranking regime's pick itself failed or missed a round there.
            # Without cold evidence against it the ranking pick stands (a
            # rival's cold reading alone is not evidence that ``after`` is
            # slower cold).
            return after
        after_position = positions[0]
        by_member = {
            id(members[position]): median
            for position, median in second_by_position.items()
        }

        def key(member: PopulationMember) -> float:
            return by_member[id(member)]

        candidates = [members[position] for position in second_by_position]
        best = self._prefer_pinned_within_tolerance(
            min(candidates, key=key), candidates, pinned_configs, key=key
        )
        if second_by_position[after_position] <= key(best) * (
            1.0 + policy.tie_tolerance
        ):
            return after
        return best

    def _log_final_selection(
        self,
        finalists: Sequence[PopulationMember],
        survivors: Sequence[int],
        screen: Sequence[float | None],
        readings: Sequence[Sequence[float]],
        results: Sequence[IsolatedBenchmarkTiming],
        selected: PopulationMember | None,
        pinned_configs: MutableSet[Config],
        policy: FinalSelectionConfig,
        *,
        wall_s: float,
        regime_label: str,
        incumbent: PopulationMember,
        quarantined: Mapping[int, str],
        screen_attempted: Sequence[bool],
        search_perfs: Sequence[float | None],
        rank_perfs: Sequence[float],
        screen_failures: Sequence[Literal["error", "timeout"] | None],
        warmup_status: Literal["not_run", "ok", "incomplete", "error", "timeout"],
        second: Sequence[Sequence[float]] | None = None,
        second_results: Sequence[IsolatedBenchmarkTiming] | None = None,
        second_group: Sequence[int] = (),
        second_regime: str | None = None,
        burst_tiebreak: bool = False,
        select_by_second: bool = False,
        selected_by: str | None = None,
        family_indices: Sequence[int] = (),
        defender: int | None = None,
        seed_cut: Mapping[str, object] | None = None,
    ) -> None:
        """Log the final selection's table and record its rows in the
        search's metrics.

        ``defender`` is the finalist that stands for a defending default
        (``_stands_for_defending_default``), which runs the rounds whatever
        its rank. Only a search whose default defends says so: its rows
        have a ``defending_default`` flag and its table a ``D`` mark, and
        every other search logs and records what it did without the rule.
        """
        if selected_by is None and selected is not None:
            selected_by = regime_label
        defends = self._defending_default is not None
        family_keys = self._final_selection_family_keys()
        result_by_index = dict(zip(survivors, results, strict=True))
        second_by_index: dict[int, IsolatedBenchmarkTiming] = (
            {}
            if second_results is None
            else dict(zip(survivors, second_results, strict=True))
        )
        # the finalists whose windows the second column spent, whether or
        # not they produced a reading
        second_timed = {index for index in survivors if index in second_group}
        second_eligible = {
            index
            for index in second_timed
            if isinstance(second_by_index.get(index), float)
            and id(finalists[index]) not in quarantined
        }
        # the table is ordered by the column that selected
        sort_by_second = second_regime is not None and selected_by == second_regime

        def verdict(result: IsolatedBenchmarkTiming) -> str | None:
            if isinstance(result, IsolatedBenchmarkFailure):
                return result.status
            if result is None:
                return "incomplete"
            return None

        def sort_key(index: int) -> float:
            result = (
                second_by_index.get(index) if sort_by_second else result_by_index[index]
            )
            return result if isinstance(result, float) else inf

        rows: list[dict[str, object]] = []
        lines: list[str] = []
        survivor_indices = set(survivors)
        shortlist_rows: list[dict[str, object]] = []
        member_rows: list[dict[str, object]] = [
            {
                "config_id": canonical_config_id(member.config),
                "pinned": member.config in pinned_configs,
                "incumbent": member is incumbent,
                "screen_family_quota": index in family_indices,
                "quarantined": quarantined.get(id(member)),
                "search_ms": search_perfs[index],
                "screen_ms": screen[index],
                "warmup_status": warmup_status if member is incumbent else "not_run",
                **({"defending_default": index == defender} if defends else {}),
            }
            for index, member in enumerate(finalists)
        ]
        if family_keys:
            for member, row in zip(finalists, member_rows, strict=True):
                row["family"] = _family_label(
                    _config_family(member.config, family_keys)
                )
        for index in range(len(finalists)):
            screen_status = "not_run"
            if screen_attempted[index]:
                screen_status = screen_failures[index] or (
                    "ok" if screen[index] is not None else "incomplete"
                )
            shortlist_rows.append(
                {
                    **member_rows[index],
                    "index": index,
                    "rank_ms": rank_perfs[index]
                    if math.isfinite(rank_perfs[index])
                    else None,
                    "screen_status": screen_status,
                    "survived": index in survivor_indices,
                }
            )
        for index in sorted(survivors, key=sort_key):
            member = finalists[index]
            samples = list(readings[index])
            result = result_by_index[index]
            median = result if isinstance(result, float) else None
            config_id = member_rows[index]["config_id"]
            row: dict[str, object] = {
                **member_rows[index],
                # Preserve the existing survivor-table field for consumers.
                "family_quota": index in family_indices,
                "rounds_ms": samples,
                "median_ms": median,
                "disqualified": verdict(result),
            }
            second_text = ""
            if index in second_timed:
                second_result = second_by_index.get(index)
                second_median = (
                    second_result if isinstance(second_result, float) else None
                )
                second_samples = [] if second is None else list(second[index])
                row["second_rounds_ms"] = second_samples
                row["second_median_ms"] = second_median
                row["second_disqualified"] = verdict(second_result)
                second_median_text = (
                    f"{second_median:.4g}"
                    if second_median is not None
                    else verdict(second_result) or "n/a"
                )
                second_text = (
                    f" {second_regime}={second_median_text}"
                    f"[{' '.join(f'{sample:.4g}' for sample in second_samples)}]"
                )
            rows.append(row)
            marks = (
                ("*" if member is selected else " ")
                + ("P" if member.config in pinned_configs else " ")
                + ("F" if index in family_indices else " ")
                + (("D" if index == defender else " ") if defends else "")
            )
            family_text = f" family={row['family']}" if family_keys else ""
            quarantine_text = (
                f" quarantined={row['quarantined']}" if row["quarantined"] else ""
            )
            # four significant digits: microsecond kernels differ in the
            # fourth decimal of a millisecond reading
            median_text = (
                f"{median:.4g}{self.performance_suffix}"
                if median is not None
                else verdict(result) or "n/a"
            )
            rounds_text = " ".join(f"{sample:.4g}" for sample in samples)
            screen_text = "" if screen[index] is None else f"{screen[index]:.4g}"
            search_perf = search_perfs[index]
            search_text = (
                self.format_performance(search_perf)
                if search_perf is not None
                else "n/a"
            )
            lines.append(
                f"  {marks} {median_text:>10} [{rounds_text}]{second_text} "
                f"screen={screen_text} search={search_text}{family_text}"
                f"{quarantine_text} {config_id}"
            )
        second_window_desc = (
            "rested burst windows" if burst_tiebreak else f"L2 {second_regime} windows"
        )
        if second_regime is None:
            second_clause = ""
        elif select_by_second and selected_by == second_regime:
            second_clause = (
                f" by {policy.tiebreak_rounds} rounds of {second_window_desc}"
            )
        elif select_by_second:
            second_clause = (
                f" by the L2 {regime_label} column (no eligible complete reading in "
                f"{policy.tiebreak_rounds} rounds of {second_window_desc})"
            )
        elif len(second_eligible) > 1 and any(
            finalists[index] is selected for index in second_eligible
        ):
            second_clause = (
                f", the tie within {policy.tie_tolerance:.1%} broken by "
                f"{policy.tiebreak_rounds} rounds of {second_window_desc}"
            )
        elif second_eligible:
            second_clause = (
                f", the tie within {policy.tie_tolerance:.1%} unresolved: no "
                f"eligible complete comparison in {policy.tiebreak_rounds} rounds "
                f"of {second_window_desc}"
            )
        elif second_timed:
            second_clause = (
                f", the tie within {policy.tie_tolerance:.1%} unresolved: no "
                f"complete reading in {policy.tiebreak_rounds} rounds of "
                f"{second_window_desc}"
            )
        else:
            second_clause = (
                f", no tie within {policy.tie_tolerance:.1%} for "
                f"{second_window_desc} to break"
            )
        selected_text = (
            self.format_performance(selected.perf)
            if selected is not None
            else "none (no eligible finalist)"
        )
        central_mean = self._final_selection_reads_central_mean(regime_label)
        statistic = ", central mean of the event times" if central_mean else ""
        self.log(
            f"Final selection: {len(finalists)} shortlisted, {len(survivors)} "
            f"finalists x {policy.rounds} rounds of {policy.warmup_ms}+{policy.rep_ms} ms "
            f"windows (L2 {regime_label}{statistic}) in {wall_s:.1f}s; selected "
            f"{selected_text}{second_clause} "
            "(* selected, P pinned seed, F family quota"
            + (", D defending default" if defends else "")
            + "):\n"
            + "\n".join(lines)
        )
        self._autotune_metrics.final_selection = {
            "policy": dataclasses.asdict(policy),
            "family_keys": list(family_keys),
            "input_banks": self._input_bank_count,
            # (only behind a prelude: the earlier kernel calls every window
            # ran between its flush and its timed call)
            **(
                {}
                if self._benchmark_prelude is None
                else {"prelude_steps": len(self._benchmark_prelude.steps)}
            ),
            "l2_flush_mode": regime_label,
            # (only where the windows are not read by their median)
            **({"window_statistic": "central_mean"} if central_mean else {}),
            "second_l2_flush_mode": None if burst_tiebreak else second_regime,
            "burst_tiebreak": burst_tiebreak,
            "target_regime": final_selection_target_regime(),
            "selected_by": selected_by,
            "shortlisted": len(finalists),
            "finalists": len(survivors),
            "wall_s": wall_s,
            "selected_config_id": canonical_config_id(selected.config)
            if selected is not None
            else None,
            "shortlist_rows": shortlist_rows,
            "rows": rows,
            **({} if seed_cut is None else seed_cut),
        }

    def compare(self, a: PopulationMember, b: PopulationMember) -> int:
        """
        Compare two population members based on their performance, possibly with re-benchmarking.

        Args:
            a: The first population member.
            b: The second population member.

        Returns:
            -1 if a is better than b, 1 if b is better than a, 0 if they are equal.
        """
        # Either child of a batched generation can still be waiting in
        # the iterator when an earlier comparison retires its kernel.
        self._retire_if_faulted(a)
        self._retire_if_faulted(b)
        if self._kernel_holder(a, (a, b)) is self._kernel_holder(b, (a, b)):
            # Two configs of one kernel are equal, whatever each has read:
            # there is nothing to time, and a child that repeats its
            # parent's code does not replace it.
            return 0
        # A config reads what its kernel reads now. A candidate that was
        # settled before an earlier comparison re-timed its kernel (a batch
        # that is benchmarked first and compared afterwards) is not a member
        # of the population yet, so that re-timing did not reach it.
        self._follow_kernel_readings((a, b), (a, b))
        if self.should_rebenchmark(a) and self.should_rebenchmark(b):
            self._rebenchmark_kernels([a, b])
        return (a.perf > b.perf) - (a.perf < b.perf)

    def should_rebenchmark(self, member: PopulationMember) -> bool:
        """
        Determine if a population member should be re-benchmarked to avoid outliers.

        Args:
            member: The population member to check.

        Returns:
            True if the member should be re-benchmarked, False otherwise.
        """
        threshold = self.settings.get_rebenchmark_threshold()
        return member.perf < threshold * self.best_perf_so_far and math.isfinite(
            member.perf
        )

    def rebenchmark(
        self,
        members: list[PopulationMember],
        *,
        desc: str = "Rebenchmarking",
        target_ms: float = _REBENCHMARK_TARGET_MS_DEFAULT,
        use_isolated: bool = True,
        confirm_suspicious: bool = True,
        use_interleaved: bool = True,
        candidate_private_args: bool = False,
        allow_single: bool = False,
    ) -> None:
        """
        Re-benchmark a list of population members to avoid outliers.

        Args:
            members: The list of population members to rebenchmark.
            desc: Description for the progress bar.
            target_ms: The length of a member's window. A search that times
                bank cycles keeps the candidates' window instead and takes
                two of them per member (``_bank_cycle_retimings``); its
                final verification (``candidate_private_args``) does not.
            candidate_private_args: Use a fresh worker process per candidate;
                when unavailable, keep argument storage private in-process.
            allow_single: Re-time a single member too. A re-timing compares
                members, so one member alone needs none (the default); a
                pass that moves the readings to another timer
                (``_read_on_settled_timer``) reads every member it names.
        """
        if self._faulted is not None:
            # Some searches reuse a shortlist across confirmation rounds.
            members = [m for m in members if not self._retire_if_faulted(m)]
        if len(members) < (1 if allow_single else 2):
            return
        # A search that reads its candidates from the trace re-times in the
        # benchmark worker whatever the caller asks: the in-process timers
        # read with CUDA events, on another scale than the members' readings
        # (the single-pass final verification asks for them under
        # ``HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED=0``).
        # So does a search behind a prelude: the in-process timers would
        # time its members alone.
        use_isolated = (
            use_isolated
            or self.traces_candidates
            or self._benchmark_prelude is not None
        )
        if isinstance(self.benchmark_provider, MultiShapeBenchmarkProvider):
            try:
                provider_timings = self.benchmark_provider.rebenchmark(
                    [member.config for member in members],
                    [member.perf for member in members],
                    desc=desc,
                )
            except BenchmarkWorkerUnkillable as error:
                # A joint re-timing that completes applies its readings
                # without the alias policy of a flash search, so an abandoned
                # one quarantines nothing either.
                self._record_abandoned_batch(members, error, quarantine=False)
                raise
            # The provider records only fresh joint measurements; skipped work
            # can return retained timings that must not become new trace rows.
            self._apply_rebenchmark_timings(
                members, provider_timings, record_trace=False
            )
            return

        # Size the in-process repeat from the candidates being rechecked. A
        # global optimistic outlier can be the reason we are rebenchmarking.
        repeat = PopulationBasedSearch._repeat_for_target_ms(
            target_ms, PopulationBasedSearch._repeat_reference_perf(members)
        )
        if (capstr := os.getenv("HELION_CAP_REBENCHMARK_REPEAT")) is not None:
            repeat = min(repeat, int(capstr))
        repeat = max(1, repeat)

        in_process_isolation = False
        if use_isolated and self.settings.autotune_benchmark_fn is None:
            try:
                isolated_results = self._isolated_rebenchmark_results(
                    members,
                    rep=PopulationBasedSearch._isolated_rep_ms(
                        target_ms, self.settings.autotune_benchmark_timeout
                    ),
                    desc=desc,
                    candidate_private_args=candidate_private_args,
                )
            except BenchmarkWorkerUnkillable as error:
                self._record_abandoned_batch(members, error)
                raise
            if isolated_results is not None:
                new_timings, failure_statuses = (
                    self._resolve_isolated_rebenchmark_results(
                        members, isolated_results
                    )
                )
                new_timings, failure_statuses = sync_object(
                    (new_timings, failure_statuses),
                    process_group_name=self.kernel.env.process_group_name,
                )
                self._apply_rebenchmark_timings(
                    members,
                    new_timings,
                    failure_statuses=failure_statuses,
                    trace_results=isolated_results,
                )
                return
            if self.traces_candidates:
                # The search reads from the trace in the benchmark worker,
                # which cannot time these members now: the in-process timers
                # read with CUDA events, on another scale than the readings
                # the members have, so they keep those.
                self.log.warning(
                    f"{desc}: the benchmark worker cannot time the "
                    f"{len(members)} configs; this search reads its candidates "
                    "from the CUDA activity trace, so they keep their readings"
                )
                return
            if self._benchmark_prelude is not None:
                # Likewise behind a prelude, which only the worker runs.
                self.log.warning(
                    f"{desc}: the benchmark worker cannot time the "
                    f"{len(members)} configs; this search times its candidates "
                    "behind a prelude, so they keep their readings"
                )
                return
            if candidate_private_args and dist.is_initialized():
                self.log.warning(
                    "Candidate-private mutated-argument isolation is unavailable "
                    "for distributed in-process rebenchmarking."
                )
            in_process_isolation = candidate_private_args and not dist.is_initialized()

        if self._input_bank_count > 1:
            raise exc.InvalidAPIUsage(
                "rotating input banks require isolated rebenchmarking"
            )

        private_args: _PrivateBenchmarkArgs | None = None
        if (
            in_process_isolation
            and len(self.benchmark_provider.mutated_arg_indices) > 0
        ):
            # Every finalist gets private live tensor storage, including
            # inputs that the kernel only reads (see ``_PrivateBenchmarkArgs``
            # for the sacrificial clone it keeps alive).
            try:
                private_args = self._private_benchmark_args(len(members))
            except torch.OutOfMemoryError as error:
                raise exc.AutotuneError(
                    "Unable to allocate candidate-private mutated arguments "
                    "for in-process finalist isolation. Reduce "
                    f"{_FINAL_REBENCHMARK_TOP_K_ENV} and retry."
                ) from error
            benchmark_args_by_member = private_args.by_member
        else:
            benchmark_args_by_member = [self._shared_benchmark_args()] * len(members)

        def make_rebenchmark_callable(
            member: PopulationMember,
            benchmark_args: Sequence[object],
            *,
            clear_each_call: bool,
        ) -> Callable[[], object]:
            run_member = functools.partial(member.fn, *benchmark_args)

            def wrapped() -> object:
                if clear_each_call:
                    try:
                        return run_member()
                    finally:
                        clear_jit_fast_path_caches(member.fn, self.log)
                else:
                    return run_member()

            # The timers read the host function's launch count
            # (``_helion_cute_launches``: a call that launches several kernels
            # is timed as a graph replay where a window reads it like its
            # rivals) off the callable they are given. Only that attribute is
            # carried, not the host's name or signature: a member callable
            # from user code (the external autotuner's ``compile_fn``) may
            # have no ``__dict__`` (a builtin such as ``operator.add``) or one
            # holding the ``__wrapped__`` of ``functools.wraps``, which
            # ``inspect.signature`` would follow. One without the attribute
            # counts one launch.
            launches = getattr(member.fn, "_helion_cute_launches", None)
            if launches is not None:
                wrapped._helion_cute_launches = launches  # pyrefly: ignore[missing-attribute]
            # (and the copies its host function makes ahead of its kernel,
            # which the generated module names on the kernel object:
            # ``benchmarking.host_staging_copies``)
            staging_copies = host_staging_copies(member.fn)
            if staging_copies:
                wrapped._helion_cute_host_staging_copies = staging_copies  # pyrefly: ignore[missing-attribute]
            return wrapped

        try:
            if use_interleaved or self.settings.autotune_benchmark_fn is not None:
                iterator = [
                    make_rebenchmark_callable(
                        member,
                        benchmark_args,
                        clear_each_call=True,
                    )
                    for member, benchmark_args in zip(
                        members, benchmark_args_by_member, strict=True
                    )
                ]
                benchmark_function: Callable[..., list[float]]
                if self.settings.autotune_benchmark_fn is not None:
                    benchmark_function = self.settings.autotune_benchmark_fn
                else:
                    interleaved_benchmark = (
                        self.config_spec.backend.get_interleaved_bench()
                        or interleaved_bench
                    )
                    # ``repeat`` is sized from candidate kernel time alone; for
                    # microsecond kernels the fixed per-call overhead dominates
                    # and the capped repeat count can take minutes of wall
                    # clock. Keep the whole pass near the sequential-window
                    # budget it replaced (target_ms per candidate).
                    max_total_ms = target_ms * len(members)
                    replay_kwargs = self._replay_timer_kwargs(interleaved_benchmark)
                    left = self._autotune_budget_left_seconds()
                    if replay_kwargs and left is not None:
                        # A pass of replays in this process cannot ask the
                        # budget between two kernels, as the worker's
                        # timings do (``isolated_timings_within_budget``):
                        # it has what is left of the budget as its time,
                        # within which it still reads every kernel once.
                        max_total_ms = min(max_total_ms, left * 1000.0)
                    interleaved_kwargs: dict[str, object] = {
                        "max_total_ms": max_total_ms
                    }
                    if interleaved_benchmark is interleaved_bench:
                        # the batched graph timer agrees its batch over the
                        # kernel's process group so every rank launches alike
                        interleaved_kwargs["process_group_name"] = (
                            self.kernel.env.process_group_name
                        )
                    # (a search that settled on graph replays re-times there)
                    interleaved_kwargs.update(replay_kwargs)
                    benchmark_function = functools.partial(
                        interleaved_benchmark, **interleaved_kwargs
                    )
                described = (
                    {"desc": desc} if self.settings.autotune_progress_bar else {}
                )
                with (
                    _outside_of_the_search()
                    if self.settings.autotune_benchmark_fn is not None
                    else contextlib.nullcontext()
                ):
                    new_timings = benchmark_function(
                        iterator, repeat=repeat, **described
                    )
            else:
                iterator = [
                    make_rebenchmark_callable(
                        member,
                        benchmark_args,
                        clear_each_call=False,
                    )
                    for member, benchmark_args in zip(
                        members, benchmark_args_by_member, strict=True
                    )
                ]
                steady_bench = self._steady_bench()
                rep_ms = self._steady_rebenchmark_rep_ms(target_ms)
                warmup_ms = min(1000, rep_ms)
                new_timings = []
                for fn in iterator:
                    timing = steady_bench(
                        fn,
                        warmup=warmup_ms,
                        rep=rep_ms,
                        return_mode="median",
                        process_group_name=self.kernel.env.process_group_name,
                        **self._replay_timer_kwargs(steady_bench),
                    )
                    if isinstance(timing, tuple):
                        timing = timing[0]
                    new_timings.append(float(timing))
        finally:
            for m in members:
                clear_jit_fast_path_caches(m.fn, self.log)
        if confirm_suspicious:
            new_timings = self._confirm_suspicious_rebenchmark_timings(
                members,
                new_timings,
                desc=desc,
            )

        def reading(timing: IsolatedBenchmarkTiming) -> IsolatedBenchmarkTiming:
            if timing is None or isinstance(timing, IsolatedBenchmarkFailure):
                return timing
            if timing <= 0 or math.isnan(timing):
                return None
            # Only the replay timers use infinity for a missing window
            # (e.g. failed capture or no samples left after the flush).
            # For other timers infinity takes the candidate out of contention.
            if self.replays_candidates and timing == inf:
                return None
            return timing

        # The trace also decides whether to append a reading. Broadcast
        # the actual observations so every rank skips the same members.
        observations = sync_object(
            [reading(t) for t in new_timings],
            process_group_name=self.kernel.env.process_group_name,
        )
        resolved_timings, failure_statuses = self._resolve_isolated_rebenchmark_results(
            members, observations
        )
        self._apply_rebenchmark_timings(
            members,
            resolved_timings,
            failure_statuses=failure_statuses,
            trace_results=observations,
        )

    @_retry_without_private_copies
    def _isolated_rebenchmark_results(
        self,
        members: Sequence[PopulationMember],
        *,
        rep: int,
        desc: str,
        candidate_private_args: bool,
    ) -> list[IsolatedBenchmarkTiming] | None:
        """One isolated steady window per member in the killable worker;
        ``None`` when the worker cannot time the batch and it can fall back
        to in-process timers. After an error, keep only the failures so the
        caller cannot relaunch the faulted kernel. A bank-cycle search re-times its
        members in rounds of the candidates' window instead
        (``_bank_cycle_retimings``), except for its final verification.

        With ``candidate_private_args`` every member reads its own copy of the
        kernel arguments in the one long-lived worker -- as the finalists of
        a full-effort final selection in a warm regime do
        (``_final_selection_shares_arguments``): a candidate's L2-resident (or
        ``evict_last``-pinned) input lines cannot become hits for the next
        candidate because the next one reads different addresses. That keeps
        the isolation a fresh process per finalist provided without its cost
        (a spawn re-imports torch, the backend and the caller's ``__main__``,
        then loads the arguments: 7 s per finalist here, 45-60 s under a heavy
        ``__main__``). The copies are released when the batch ends. A fresh
        process per finalist remains the fallback when the copies do not fit
        on the device next to the originals.
        """
        provider = self.benchmark_provider
        fns = [member.fn for member in members]
        if isinstance(provider, LocalBenchmarkProvider):
            # A failed re-timing names its candidate in the log.
            provider.register_isolated_candidates(
                fns, [member.config for member in members]
            )
        if (
            candidate_private_args
            and isinstance(provider, LocalBenchmarkProvider)
            and provider.steady_window_benchmark_available()
            and provider.private_argument_copies_affordable(len(fns))
        ):
            # The timer sizes its repetitions from an estimate pass, so a
            # window can stretch; three windows plus the wrapper and argument
            # loads still finish (see ``_final_selection_measurer``).
            window_s = (1 + rep) / 1000.0
            timeout_s = max(
                float(self.settings.autotune_benchmark_timeout),
                3.0 * window_s + 15.0,
            )
            results: list[IsolatedBenchmarkTiming] = []
            try:
                with _WorkerFinalSelectionMeasurer(
                    provider,
                    fns,
                    private_copies=True,
                    timeout_s=timeout_s,
                    desc=desc,
                ) as measurer:
                    for index in range(len(fns)):
                        results.append(measurer.measure(index, 1, rep))
                        if not provider.steady_window_benchmark_available():
                            # A wrapper the worker cannot load disables it for
                            # the rest of the batch. Do not retry a known
                            # failure in-process.
                            return _failures_before_unavailable(results, len(fns))
            except BenchmarkWorkerUnkillable as error:
                # The measurer's batches hold one member each. The batch this
                # ends is the members so far, also when the worker survives
                # its kill at the release of their copies.
                error.batch_results = tuple(results)
                raise
            return results
        if self._input_bank_count > 1 and not candidate_private_args:
            return self._bank_cycle_retimings(members, rep=rep, desc=desc)
        return provider.benchmark_isolated(
            fns,
            warmup=1,
            rep=rep,
            desc=desc,
            # Behind a prelude neither is needed: every timed call follows
            # a flush and the prelude's work, which hands each member its
            # arguments anew, and every window first displaces the L2 lines
            # earlier ones pinned (``do_bench``), so no member reads what an
            # earlier one left.
            fresh_process=candidate_private_args and self._benchmark_prelude is None,
        )

    def _bank_cycle_retimings(
        self,
        members: Sequence[PopulationMember],
        *,
        rep: int,
        desc: str,
    ) -> list[IsolatedBenchmarkTiming] | None:
        """Re-time ``members`` of a search that times bank cycles: every
        member in ``_BANK_CYCLE_RETIMING_ROUNDS`` windows of the candidates'
        length (``CANDIDATE_WINDOW_MS``; ``rep`` when that is shorter), one
        per sweep over the members, every second sweep in reverse order.

        A member's result is the median of those windows and the reading it
        has: three readings of one window length, so one of them that sits
        apart, the earlier one included, does not become the member's
        reading. The reading moves only when both new windows sit on one
        side of it, and then to the nearer of them, also for a member that
        every generation re-times. A member without a finite reading reads
        the mean of its two windows. The windows are the search's own on
        purpose: a longer one reads another device state than the candidates
        it is compared with (see ``_BANK_CYCLE_RETIMING_ROUNDS``), so
        accuracy comes from the number of windows, as it does in the final
        selection's rounds.

        Every sweep is logged at debug level with what its windows read. One
        line has their shift from the readings they repeat (at info level
        when the windows read another device state than those readings,
        ``_BANK_CYCLE_RETIMING_SHIFT_LOGGED``) and the share of members
        whose two windows sit apart
        (``_BANK_CYCLE_RETIMING_WINDOWS_APART``), which the median shift
        does not see. One has each member's ``config_id``, the reading it
        had, its raw windows and the reading it takes, every value with the
        digits that tell it from any other, so the line shows which of the
        three a member took. A member's ``rebenchmark`` row in the trace
        holds the reading it takes, which is the reading the search goes on
        with, so the raw windows are in that line alone.

        A member that fails in a window has that failure for its result and
        is not timed again; one that the worker gave no reading in a window
        (``None``) keeps the reading it has, as it does when a single window
        gives none. If the worker becomes unavailable, return ``None`` for
        the batch unless an earlier window reported a runtime error. In
        that case return the failures alone.

        A worker that survives its kill ends the re-timing without results
        (``BenchmarkWorkerUnkillable``). The error leaves here in the
        numbering of ``members``: the member it was timing, and in its
        ``batch_results`` every failure the sweeps read, those of the sweep
        it ends included. ``rebenchmark`` applies them as it does for the
        one batch of a one-bank search (``_record_abandoned_batch``): none
        of those members wins the fallback of ``_finalize`` on the reading
        it had. Runtime errors also quarantine config and source
        aliases, as do timeouts in a CuTe flash search.
        """
        provider = self.benchmark_provider
        window = min(rep, CANDIDATE_WINDOW_MS)
        windows: list[list[float]] = [[] for _ in members]
        results: list[IsolatedBenchmarkTiming] = [None] * len(members)
        settled = [False] * len(members)
        for sweep in range(_BANK_CYCLE_RETIMING_ROUNDS):
            order = [index for index in range(len(members)) if not settled[index]]
            if sweep % 2:
                order.reverse()
            if not order:
                break
            try:
                readings = provider.benchmark_isolated(
                    [members[index].fn for index in order],
                    warmup=1,
                    rep=window,
                    desc=desc,
                )
            except BenchmarkWorkerUnkillable as error:
                # The provider numbers the candidates of this sweep, and its
                # error holds what this sweep read. The caller applies the
                # failures of a batch over ``members``: give it their
                # positions, and the failures of the sweeps before as well.
                if error.fn_index is not None and 0 <= error.fn_index < len(order):
                    error.fn_index = order[error.fn_index]
                for index, reading in zip(order, error.batch_results, strict=False):
                    if isinstance(reading, IsolatedBenchmarkFailure):
                        results[index] = reading
                error.batch_results = tuple(results)
                raise
            if readings is None:
                return _failures_before_unavailable(results, len(members))
            for index, reading in zip(order, readings, strict=True):
                if reading is None or isinstance(reading, IsolatedBenchmarkFailure):
                    results[index] = reading
                    settled[index] = True
                else:
                    windows[index].append(reading)
        shifts: list[float] = []
        taken: list[tuple[PopulationMember, float | None, list[float], float]] = []
        for index, member in enumerate(members):
            if settled[index]:
                continue
            raw = windows[index]
            reading = statistics.median(raw)
            earlier = None
            if member.perfs and math.isfinite(member.perf):
                earlier = member.perf
                if earlier > 0.0 and math.isfinite(reading):
                    shifts.append(reading / earlier - 1.0)
                reading = statistics.median([earlier, *raw])
            results[index] = reading
            taken.append((member, earlier, raw, reading))
        if shifts:
            shift = statistics.median(shifts)
            apart = sum(
                max(raw) - min(raw) > _BANK_CYCLE_RETIMING_WINDOWS_APART * min(raw)
                for _, _, raw, _ in taken
            )
            message = (
                f"{desc}: {len(shifts)} configs re-timed in "
                f"{_BANK_CYCLE_RETIMING_ROUNDS} sweeps of {window} ms windows, "
                f"which read {shift:+.1%} (median) from the readings they repeat; "
                f"the two windows of {apart} of {len(taken)} configs "
                f"({apart / len(taken):.0%}) sit more than "
                f"{_BANK_CYCLE_RETIMING_WINDOWS_APART:.0%} apart"
            )
            if abs(shift) >= _BANK_CYCLE_RETIMING_SHIFT_LOGGED:
                self.log(
                    message
                    + ": the windows of this search do not read one device state"
                )
            else:
                self.log.debug(message)
        if taken:
            self.log.debug(
                lambda: (
                    f"{desc}: re-timing windows in ms (config_id: the reading it "
                    "had | its windows | the reading it takes): "
                    + "; ".join(
                        f"{canonical_config_id(member.config)}: "
                        f"{'none' if earlier is None else repr(float(earlier))} | "
                        f"{' '.join(repr(float(value)) for value in raw)} | "
                        f"{float(reading)!r}"
                        for member, earlier, raw, reading in taken
                    )
                )
            )
        return results

    def mirrored_rebenchmark(
        self,
        members: list[PopulationMember],
        *,
        desc: str,
        target_ms: float = _REBENCHMARK_TARGET_MS_DEFAULT,
    ) -> MirroredBenchmarkTrace:
        """Rebenchmark candidates with deterministic mirrored wall-time sweeps."""
        if len(members) < 2:
            return MirroredBenchmarkTrace([], [], [member.perf for member in members])
        if isinstance(self.benchmark_provider, MultiShapeBenchmarkProvider):
            raise exc.AutotuneError(
                "mirrored terminal refinement does not support multi-shape benchmarking"
            )
        if self.settings.autotune_benchmark_fn is not None:
            raise exc.AutotuneError(
                "mirrored terminal refinement requires the default benchmark function"
            )
        if self._benchmark_prelude is not None:
            # (these sweeps run in this process, which has no prelude)
            raise exc.AutotuneError(
                "mirrored terminal refinement cannot time behind a benchmark prelude"
            )

        repeat_reference_perf_ms = self._repeat_reference_perf(members)
        repeat = self._repeat_for_target_ms(target_ms, repeat_reference_perf_ms)
        if (capstr := os.getenv("HELION_CAP_REBENCHMARK_REPEAT")) is not None:
            repeat = min(repeat, int(capstr))
            repeat = max(2, repeat - repeat % 2)
        else:
            repeat = max(2, repeat + repeat % 2)

        if self._input_bank_count > 1:
            return self._mirrored_bank_rebenchmark(
                members, repeat, desc, target_ms, repeat_reference_perf_ms
            )

        if self.benchmark_provider.mutated_arg_indices:
            benchmark_args = _clone_args(
                self.args,
                self.kernel.env.process_group_name,
                idx_to_clone=self.benchmark_provider.mutated_arg_indices,
            )
        else:
            benchmark_args = self.args

        def after_call(index: int) -> None:
            clear_jit_fast_path_caches(members[index].fn, self.log)

        try:
            trace = mirrored_bench_generic(
                [functools.partial(member.fn, *benchmark_args) for member in members],
                repeat=repeat,
                desc=desc if self.settings.autotune_progress_bar else None,
                after_call=after_call,
            )
            trace = dataclasses.replace(
                trace,
                target_ms=target_ms,
                repeat_reference_perf_ms=repeat_reference_perf_ms,
            )
            trace = sync_object(
                trace,
                process_group_name=self.kernel.env.process_group_name,
            )
            self._apply_rebenchmark_timings(members, trace.medians_ms)
            return trace
        finally:
            for member in members:
                clear_jit_fast_path_caches(member.fn, self.log)

    @_retry_without_private_copies
    def _mirrored_bank_rebenchmark(
        self,
        members: list[PopulationMember],
        repeat: int,
        desc: str,
        target_ms: float,
        reference_ms: float,
    ) -> MirroredBenchmarkTrace:
        """Keep mirrored ordering while each worker sample times complete cycles."""
        provider = self.benchmark_provider
        if not isinstance(provider, LocalBenchmarkProvider):
            raise InputBankError("mirrored input banks require the isolated provider")
        fns = [member.fn for member in members]
        provider.register_isolated_candidates(
            fns, [member.config for member in members]
        )
        sweeps, cycles, total_cycles = _mirrored_bench_call_layout(
            math.ceil(repeat / self._input_bank_count)
        )
        samples: list[list[float]] = [[] for _ in members]
        orders: list[list[int]] = []
        elapsed: list[list[float]] = []
        failures: list[Literal["error", "timeout"] | None] = [None] * len(members)
        incomplete = [False] * len(members)
        try:
            with _WorkerFinalSelectionMeasurer(
                provider,
                fns,
                private_copies=provider.private_argument_copies_affordable(len(fns)),
                timeout_s=float(self.settings.autotune_benchmark_timeout),
                l2_flush_mode=final_selection_l2_flush_mode(),
                desc=desc,
            ) as measurer:
                indices = list(range(len(members)))
                for sweep in range(sweeps):
                    offset = (sweep // 2) % len(indices)
                    rotated = indices[offset:] + indices[:offset]
                    order = rotated if sweep % 2 == 0 else list(reversed(rotated))
                    values: list[float] = []
                    for index in order:
                        if failures[index] is not None or incomplete[index]:
                            samples[index].append(inf)
                            values.append(inf)
                            continue
                        result = measurer.measure(
                            index,
                            0,
                            1,
                            fixed_repetitions=cycles,
                        )
                        if result is None:
                            # An unavailable worker reading is not a config failure.
                            # Keep its prior observation, but exclude this candidate
                            # from the comparison rather than retrying part of it.
                            incomplete[index] = True
                            value = inf
                        elif isinstance(result, IsolatedBenchmarkFailure):
                            failures[index] = result.status
                            value = inf
                        else:
                            value = result
                        samples[index].append(value)
                        values.append(value)
                    orders.append(order)
                    elapsed.append(values)
        except BenchmarkWorkerUnkillable as error:
            # The measurer's batches hold one member each. The batch this ends
            # is the sweeps so far, also when the worker survives its kill at
            # the release of the members' copies.
            error.batch_results = tuple(
                IsolatedBenchmarkFailure(failed) if failed else None
                for failed in failures
            )
            self._record_abandoned_batch(members, error)
            raise
        medians = [
            inf if failed or missing else statistics.median(values)
            for failed, missing, values in zip(
                failures, incomplete, samples, strict=True
            )
        ]
        raw_results: list[IsolatedBenchmarkTiming] = [
            None if missing else IsolatedBenchmarkFailure(failed) if failed else median
            for failed, missing, median in zip(
                failures, incomplete, medians, strict=True
            )
        ]
        timings, statuses = self._resolve_isolated_rebenchmark_results(
            members, raw_results
        )
        self._apply_rebenchmark_timings(
            members, timings, failure_statuses=statuses, trace_results=raw_results
        )
        return MirroredBenchmarkTrace(
            orders,
            elapsed,
            medians,
            target_ms=target_ms,
            repeat_reference_perf_ms=reference_ms,
            sweep_count=sweeps,
            calls_per_sample=cycles * self._input_bank_count,
            total_calls=total_cycles * self._input_bank_count,
            statuses=[
                failed or ("incomplete" if missing else "ok")
                for failed, missing in zip(failures, incomplete, strict=True)
            ],
        )

    def _resolve_isolated_rebenchmark_results(
        self,
        members: Sequence[PopulationMember],
        results: Sequence[IsolatedBenchmarkTiming],
    ) -> tuple[list[float], list[Literal["error", "timeout"] | None]]:
        # An isolated runtime error (e.g. illegal memory access) must
        # invalidate even earlier successful readings. Otherwise a search
        # ranking by its fastest sample can launch the kernel in-process
        # during final verification. Only flash also invalidates timeouts.
        invalidate_timeouts = self._uses_verified_finalist_history()
        timings: list[float] = []
        failure_statuses: list[Literal["error", "timeout"] | None] = []
        for member, result in zip(members, results, strict=True):
            if isinstance(result, IsolatedBenchmarkFailure):
                if result.status == "error" or invalidate_timeouts:
                    timings.append(inf)
                    failure_statuses.append(result.status)
                else:
                    timings.append(member.perf)
                    failure_statuses.append(None)
            else:
                timings.append(member.perf if result is None else result)
                failure_statuses.append(None)
        return timings, failure_statuses

    def _apply_rebenchmark_timings(
        self,
        members: Sequence[PopulationMember],
        timings: Sequence[float],
        *,
        failure_statuses: Sequence[Literal["error", "timeout"] | None] | None = None,
        trace_results: Sequence[IsolatedBenchmarkTiming] | None = None,
        record_trace: bool = True,
    ) -> list[PopulationMember]:
        """Apply observations and return every member quarantined by a failure."""
        if failure_statuses is None:
            failure_statuses = [None] * len(members)
        if trace_results is None:
            trace_results = timings
        for member, timing, failure_status, trace_result in zip(
            members, timings, failure_statuses, trace_results, strict=True
        ):
            config_id = (
                self.log.register_config(member.config)
                if record_trace and trace_result is not None and self.log.trace_enabled
                else None
            )
            if config_id is not None and trace_result is not None:
                trace_status = (
                    trace_result.status
                    if isinstance(trace_result, IsolatedBenchmarkFailure)
                    else failure_status
                )
                perf = timing if trace_status is None else inf
                self.log.record_trace_entry(
                    AutotuneLogEntry(
                        generation=self._autotune_metrics.num_generations,
                        status=trace_status
                        or ("ok" if math.isfinite(perf) else "error"),
                        perf_ms=(
                            perf
                            if self.performance_unit == "ms"
                            else self.benchmark_provider.raw_latency(member.config)
                            if isinstance(
                                self.benchmark_provider, MultiShapeBenchmarkProvider
                            )
                            else None
                        ),
                        compile_time=None,
                        config_id=config_id,
                        config=member.config,
                        objective=perf,
                        objective_unit=self.performance_unit,
                    ),
                    event="rebenchmark",
                )
            if (
                failure_status is not None
                or trace_result is None
                or (
                    isinstance(trace_result, IsolatedBenchmarkFailure)
                    and trace_result.status == "timeout"
                )
            ):
                continue
            member.perfs.append(timing)
            if timing < self.best_perf_so_far:
                self.best_perf_so_far = timing
        invalidated = self._invalidate_rebenchmark_failures(members, failure_statuses)
        refreshed = list(members)
        refreshed.extend(invalidated)
        self._refresh_benchmarked_members_after_rebenchmark(refreshed)
        if invalidated:
            self._recompute_best_perf(refreshed)
        _refresh_handoff(refreshed, invalidated)
        return invalidated

    def _retire_if_faulted(self, member: PopulationMember) -> bool:
        """Apply an earlier error to a candidate outside the population."""
        faulted = self._faulted
        if faulted is None or not faulted.matches(
            member.config, member.fn, self.config_spec.backend
        ):
            return False
        member.status = "error"
        member.perfs[:] = [inf]
        return True

    def _rebenchmark_candidates(
        self, members: Sequence[PopulationMember]
    ) -> list[PopulationMember]:
        return [
            *members,
            *getattr(self, "population", ()),
            *getattr(self, "_compiler_seed_members", ()),
            *getattr(self, "_benchmarked_members", {}).values(),
            *getattr(self, "_pinned_finalist_members", {}).values(),
            *(getattr(self, "_terminal_refinement_members", None) or {}).values(),
            *getattr(self, "_kernels", {}).values(),
            *self._members_kept_by_algorithm(),
        ]

    def _rebenchmark_failure_targets(
        self,
        members: Sequence[PopulationMember],
        failure_statuses: Sequence[Literal["error", "timeout"] | None],
    ) -> tuple[list[tuple[PopulationMember, Literal["error", "timeout"]]], set[str]]:
        """Find failed members and their config/source aliases without mutation."""
        failed_member_statuses = {
            id(member): status
            for member, status in zip(members, failure_statuses, strict=True)
            if status is not None
        }
        if not failed_member_statuses:
            return [], set()

        backend = self.config_spec.backend
        failed_config_statuses = ConfigCache(
            (member.config, status)
            for member, status in zip(members, failure_statuses, strict=True)
            if status is not None
        )
        failed_functions = {
            id(member.fn): status
            for member, status in zip(members, failure_statuses, strict=True)
            if status is not None and member.fn is not _unset_fn
        }
        failed_source_statuses: dict[str, Literal["error", "timeout"]] = {}
        for member, status in zip(members, failure_statuses, strict=True):
            if status is None:
                continue
            source_hash = backend.generated_source_hash(member.fn)
            if source_hash is not None:
                existing = failed_source_statuses.get(source_hash)
                if existing != "timeout":
                    failed_source_statuses[source_hash] = status

        targets: list[tuple[PopulationMember, Literal["error", "timeout"]]] = []
        seen: set[int] = set()
        for member in self._rebenchmark_candidates(members):
            if id(member) in seen:
                continue
            seen.add(id(member))
            status = failed_member_statuses.get(id(member))
            if status is None:
                status = failed_config_statuses.get(member.config)
            if status is None:
                status = failed_functions.get(id(member.fn))
            if status is None and failed_source_statuses:
                source_hash = backend.generated_source_hash(member.fn)
                if source_hash is not None:
                    status = failed_source_statuses.get(source_hash)
            if status is None:
                continue
            targets.append((member, status))
        return targets, set(failed_source_statuses)

    def _invalidate_rebenchmark_failures(
        self,
        members: Sequence[PopulationMember],
        failure_statuses: Sequence[Literal["error", "timeout"] | None],
    ) -> list[PopulationMember]:
        targets, source_hashes = self._rebenchmark_failure_targets(
            members, failure_statuses
        )
        if not targets:
            return []
        for source_hash in source_hashes:
            self.benchmark_provider.invalidate_effective_source_hash(source_hash)
        invalidated = []
        invalidated_configs = ConfigSet()
        for member, status in targets:
            if status == "error":
                if self._faulted is None:
                    self._faulted = _FaultedKernels()
                self._faulted.configs.add(member.config)
                if member.fn is not _unset_fn:
                    self._faulted.remember(member.fn, self.config_spec.backend)
            member.perfs[:] = [inf]
            member.status = status
            invalidated.append(member)
            invalidated_configs.add(member.config)
        if isinstance(self.benchmark_provider, LocalBenchmarkProvider):
            self.benchmark_provider._faulted = self._faulted
        self._invalidate_rebenchmark_training_targets(
            invalidated_configs,
            source_hashes,
        )
        return invalidated

    def _invalidate_rebenchmark_training_targets(
        self,
        failed_configs: MutableSet[Config],
        failed_source_hashes: set[str],
    ) -> None:
        """Let surrogate searches discard targets for quarantined sources."""
        return None

    def _recompute_best_perf(self, members: Sequence[PopulationMember]) -> None:
        self.best_perf_so_far = min(
            (
                self._finalist_history_perf(member)
                for member in self._rebenchmark_candidates(members)
            ),
            default=inf,
        )

    def _confirm_suspicious_rebenchmark_timings(
        self,
        members: list[PopulationMember],
        timings: list[float],
        *,
        desc: str,
    ) -> list[IsolatedBenchmarkTiming]:
        updated: list[IsolatedBenchmarkTiming] = list(timings)
        ratio = self.settings.get_suspicious_rebenchmark_ratio()
        if ratio is None or ratio <= 0:
            return updated

        suspicious = [
            i
            for i, (member, timing) in enumerate(zip(members, timings, strict=True))
            if math.isfinite(timing)
            and math.isfinite(member.perf)
            and timing < ratio * member.perf
            and member.perf - timing > _SUSPICIOUS_REBENCHMARK_MIN_DELTA_MS
        ]
        if not suspicious:
            return updated

        try:
            confirmed = self.benchmark_provider.benchmark_isolated(
                [members[i].fn for i in suspicious],
                warmup=_SUSPICIOUS_REBENCHMARK_WARMUP,
                rep=_SUSPICIOUS_REBENCHMARK_REP,
                desc=f"{desc}: confirming suspicious timings",
            )
        except BenchmarkWorkerUnkillable as error:
            self._record_abandoned_batch([members[i] for i in suspicious], error)
            raise
        if confirmed is None:
            return updated

        for i, timing in zip(suspicious, confirmed, strict=True):
            if timing is not None:
                updated[i] = timing
        return updated

    def rebenchmark_population(
        self,
        members: list[PopulationMember] | None = None,
        *,
        desc: str = "Rebenchmarking",
    ) -> None:
        """
        Re-benchmark the entire population to avoid outliers.

        Where the search drops source aliases, each kernel is re-timed once
        however many of ``members`` are configs of it
        (``_rebenchmark_kernels``).

        Args:
            members: The list of population members to rebenchmark.
            desc: Description for the progress bar.
        """
        if members is None:
            members = self.population
        self._rebenchmark_kernels(
            [p for p in members if self.should_rebenchmark(p)], desc=desc
        )

    def _rebenchmark_kernels(
        self,
        members: Sequence[PopulationMember],
        *,
        desc: str = "Rebenchmarking",
        allow_single: bool = False,
    ) -> None:
        """Re-benchmark ``members`` with one timing per kernel, and keep one
        reading per kernel (``rebenchmark`` says what ``allow_single`` is
        for).

        Every re-timing of a search phase comes through here.  A source
        alias is its kernel under another config: the member that holds the
        kernel is timed for it (``_kernel_holder``; its config is the
        kernel's entry in the final selection's history, and only a member
        that is timed refreshes its entry there), once however many of
        ``members`` are configs of it.  A list that is one kernel is not
        timed at all: a re-timing compares kernels, and ``rebenchmark``
        leaves a single member as it is.  Afterwards every other config of a
        kernel, in ``members`` and in the population, has the reading its
        holder has: an alias that a re-timing leaves out (a polish round
        verifies its candidates, ``compare`` a pair) does not keep a reading
        its kernel no longer has. For multi-shape searches we pass all
        members to the provider, which checks for repeats per input.
        """
        if not self._collapses_source_aliases():
            self.rebenchmark([*members], desc=desc, allow_single=allow_single)
            return
        self.rebenchmark(
            self._kernels_of(members), desc=desc, allow_single=allow_single
        )
        self._follow_kernel_readings((*members, *self.population), members)

    def _follow_kernel_readings(
        self,
        members: Iterable[PopulationMember],
        among: Sequence[PopulationMember],
    ) -> None:
        """Give each of ``members`` that is a config of another member's
        kernel the reading that kernel has now (``_kernel_holder``, with
        ``among`` at hand), as a new reading of its own."""
        for member in {id(m): m for m in members}.values():
            kernel = self._kernel_holder(member, among)
            if kernel is not member and kernel.perfs and member.perf != kernel.perf:
                member.perfs.append(kernel.perf)

    def statistics(self) -> str:
        """
        Generate statistics for the current population.

        Returns:
            A string summarizing the population performance.
        """
        return population_statistics(self.population)

    def run_finishing_phase(
        self, best: PopulationMember, rounds: int
    ) -> PopulationMember:
        """
        Run finishing rounds to minimize the configuration by resetting attributes to defaults.

        This phase attempts to simplify the found configuration by resetting as many
        attributes as possible to their default values, while ensuring performance
        does not get worse. It's similar to pattern search but mutations only move
        towards the default configuration.

        Args:
            best: The best configuration found during the main search.
            rounds: Number of finishing rounds to run. If 0, returns best unchanged.

        Returns:
            The minimized configuration (may be the same as input if no simplifications helped).
        """
        if rounds <= 0:
            self._selected_member = best
            return best

        self.log(f"Starting finishing phase with {rounds} rounds")
        default_flat = self.config_gen.default_flat()
        current = best

        def measured(reset: PopulationMember) -> bool:
            return (
                _benchmark_status_succeeded(reset.status)
                and bool(reset.perfs)
                and math.isfinite(reset.perf)
            )

        for round_num in self._budgeted_range(1, rounds + 1):
            if not measured(current):
                break
            simplified = False
            candidates: list[PopulationMember] = [current]

            # Generate candidates by resetting each parameter to its default
            for i in range(len(current.flat_values)):
                if _config_value_key(current.flat_values[i]) != _config_value_key(
                    default_flat[i]
                ):
                    # Create a new config with this parameter reset to default
                    new_flat = [*current.flat_values]
                    new_flat[i] = default_flat[i]
                    candidate = self.make_unbenchmarked(new_flat)
                    # Only add if valid and produces a different config
                    if candidate is not None and _config_key(
                        candidate.config
                    ) != _config_key(current.config):
                        candidates.append(candidate)

            if len(candidates) <= 1:
                self.log(f"Finishing round {round_num}: no more parameters to simplify")
                break

            # Benchmark the candidates
            unbenchmarked = [m for m in candidates if len(m.perfs) == 0]
            if unbenchmarked:
                self.set_generation(self._autotune_metrics.num_generations + 1)
                self.benchmark_population(
                    unbenchmarked, desc=f"Finishing round {round_num}"
                )

            # Rejected resets can carry no-op placeholder functions and
            # skipped members can have no reading. Neither can be timed.
            candidates[1:] = [m for m in candidates[1:] if measured(m)]
            if len(candidates) == 1:
                break

            # Rebenchmark all candidates (including current) for fair
            # comparison. A reset the generated code does not depend on is
            # the incumbent's kernel again: it takes the incumbent's reading
            # instead of a timing of its own, so it counts as a reset that
            # kept the performance.
            self._rebenchmark_kernels(
                candidates, desc=f"Finishing round {round_num}: verifying"
            )

            # Log performance of each candidate at debug level
            current_perf = current.perf
            for candidate in candidates[1:]:
                delta = candidate.perf - current_perf
                delta_pct = (delta / current_perf * 100) if current_perf != 0 else 0
                status = "ok" if candidate.perf <= current_perf else "worse"
                self.log.debug(
                    f"  reset to {candidate.config}: "
                    f"{self.format_performance(candidate.perf)} "
                    f"(delta={delta:+.4f}{self.performance_suffix}, "
                    f"{delta_pct:+.1f}%) [{status}]"
                )

            # Collect all single-attribute resets that maintained performance
            good_candidates = [
                c
                for c in candidates[1:]
                if math.isfinite(c.perf) and c.perf <= current.perf
            ]

            if len(good_candidates) > 1:
                # Try combining all good single-attribute resets at once
                combined_flat = [*current.flat_values]
                for c in good_candidates:
                    for i in range(len(combined_flat)):
                        if _config_value_key(c.flat_values[i]) != _config_value_key(
                            current.flat_values[i]
                        ):
                            combined_flat[i] = c.flat_values[i]
                combined = self.make_unbenchmarked(combined_flat)
                if combined is not None and _config_key(combined.config) != _config_key(
                    current.config
                ):
                    self.benchmark_population(
                        [combined],
                        desc=f"Finishing round {round_num}: combined",
                    )
                    if measured(combined):
                        self._rebenchmark_kernels(
                            [current, combined],
                            desc=f"Finishing round {round_num}: verifying combined",
                        )
                        if (
                            math.isfinite(combined.perf)
                            and combined.perf <= current.perf
                        ):
                            current = combined
                            simplified = True

            if not simplified and good_candidates:
                current = good_candidates[0]
                simplified = True

            if simplified:
                self.log(
                    f"Finishing round {round_num}: simplified to {current.config}, "
                    f"perf={self.format_performance(current.perf)}"
                )
            else:
                self.log(
                    f"Finishing round {round_num}: no simplification maintained performance, stopping early"
                )
                break

        # Multi-shape winners must stay explicit: minimizing can collapse an
        # optional tuned reset and a compiler-promoted default to the same key.
        minimal_config = (
            current.config
            if isinstance(self.args, _MultiShapeAutotuneArgs)
            else current.config.minimize(self.config_spec)
        )
        current = PopulationMember(
            fn=current.fn,
            perfs=current.perfs,
            flat_values=self.config_gen.flatten(minimal_config),
            config=minimal_config,
            status=current.status,
            compile_time=current.compile_time,
            timer_readings_from=current.timer_readings_from,
            event_readings_kept=current.event_readings_kept,
        )
        self._selected_member = current
        self.log(f"Finishing phase complete: final config={current.config}")
        return current

    def _final_pick_supported(self) -> bool:
        """True only on Pallas/TPU; final-pick is untested on other backends."""
        return self.config_spec.backend_name == "pallas"

    def run_final_pick_verification(
        self,
        best: PopulationMember,
        top_k: int | None = None,
    ) -> PopulationMember:
        """Re-benchmark the top-``top_k`` candidates once and re-pick the fastest.

        Beats the noisy single search-time median.  Compiler seeds are merged in.
        Knob: ``HELION_AUTOTUNE_FINAL_PICK_TOP_K`` (10).
        """
        if top_k is None:
            top_k = max(0, _env_get_int("HELION_AUTOTUNE_FINAL_PICK_TOP_K", 10))
        if top_k <= 1:
            return best

        # Candidates: ``best`` first, then the finite population + compiler seeds
        # (so a search-pruned seed still competes), ranked by perf and deduped by
        # identity, capped at top_k.  getattr covers ``__new__`` test scaffolds.
        seed_members = getattr(self, "_compiler_seed_members", []) or []
        ranked = sorted(
            (m for m in (*self.population, *seed_members) if math.isfinite(m.perf)),
            key=performance,
        )
        candidates: list[PopulationMember] = []
        seen: set[int] = set()
        for member in (best, *ranked):
            if id(member) in seen:
                continue
            seen.add(id(member))
            candidates.append(member)
            if len(candidates) >= top_k:
                break
        if len(candidates) < 2:
            return best

        # TPU/Pallas: re-rank by per-call on-device µs when available; else fall
        # back to the absolute-median rebench.
        device_micros_bench = self._resolve_device_micros_paired_bench()
        if device_micros_bench is not None:
            return self._run_final_pick_verification_device_micros(
                best, candidates, device_micros_bench=device_micros_bench
            )
        return self._rebench_and_pick(best, candidates)

    def _rebench_and_pick(
        self, best: PopulationMember, candidates: list[PopulationMember]
    ) -> PopulationMember:
        """Re-benchmark ``candidates`` by absolute median and return the fastest."""
        self.rebenchmark(candidates, desc="Final-pick verification")
        best_member = min(candidates, key=performance)
        if not math.isfinite(best_member.perf):
            return best
        if best_member is not best:
            self.log(
                f"Final-pick re-picked {best_member.config} "
                f"({self.format_performance(best_member.perf)}) over {best.config}"
            )
        self.best_perf_so_far = min(self.best_perf_so_far, best_member.perf)
        return best_member

    def _record_unkillable(
        self, members: list[PopulationMember], error: BenchmarkWorkerUnkillable
    ) -> None:
        """Exclude the config under test when an isolated worker cannot be reaped."""
        if error.fn_index is not None and 0 <= error.fn_index < len(members):
            self._fallback_excluded_configs.add(members[error.fn_index].config)

    def _record_abandoned_batch(
        self,
        members: list[PopulationMember],
        error: BenchmarkWorkerUnkillable,
        *,
        quarantine: bool = True,
    ) -> None:
        """Apply what a re-timing batch over ``members`` found before a
        worker of it could not be reaped. The batch returns nothing, so
        nothing else applies its failures.

        The member under test may have hung that worker and counts as a
        timeout, beside every member that ``error.batch_results`` holds a
        failure for. None of them can win the fallback of ``_finalize``, an
        error and a timeout alike, nor can another config of their kernels
        where the search drops source aliases. As for a completed batch,
        quarantine applies to errors and, for CuTe flash, timeouts
        (``_exclude_failed_members``). An abandoned
        final selection treats its failed finalists the same way. The joint
        re-timing of a multi-shape search passes ``quarantine=False``: it
        applies no alias policy when it completes, so its failed members
        leave the fallback and keep their readings. Where
        ``torch.distributed`` is initialized only the config under test is
        excluded, and as on that abort no evidence of one rank is promoted.
        That branch is a guard, in step with the final selection's handler:
        no provider starts a benchmark worker in such a process
        (``LocalBenchmarkProvider._subprocess_benchmark_enabled``), so no
        batch ends this way there today.
        """
        if dist.is_initialized():
            self._record_unkillable(members, error)
            return
        failed: list[Literal["error", "timeout"] | None] = [None] * len(members)
        for index, result in enumerate(error.batch_results):
            if isinstance(result, IsolatedBenchmarkFailure):
                failed[index] = result.status
        if (
            error.fn_index is not None
            and 0 <= error.fn_index < len(members)
            and failed[error.fn_index] is None
        ):
            failed[error.fn_index] = "timeout"
        self._exclude_failed_members(members, failed, quarantine=quarantine)

    def _exclude_failed_members(
        self,
        members: Sequence[PopulationMember],
        failed: Sequence[Literal["error", "timeout"] | None],
        *,
        quarantine: bool = True,
    ) -> None:
        """Apply the failures of a batch over ``members`` that ended in a
        worker which could not be reaped: ``failed`` holds each member's
        failure by position, ``None`` where it has none.

        A failed member cannot win the fallback of ``_finalize``. Where the
        search drops source aliases (``_collapses_source_aliases``) neither
        can another config of its kernel: a member of the population with
        the same compiled function is the kernel that failed, and has only
        that kernel's reading. With ``quarantine`` an error sets every
        config and source alias to inf with the failure for its status.
        A CuTe flash search does the same for a timeout.
        """
        excluded = [
            member
            for member, status in zip(members, failed, strict=True)
            if status is not None
        ]
        self._fallback_excluded_configs.update(member.config for member in excluded)
        kernels = {id(member.fn) for member in excluded}
        other_configs = [
            member.config
            for member in self.population
            if id(member.fn) in kernels
            and member.config not in self._fallback_excluded_configs
        ]
        if other_configs and self._collapses_source_aliases():
            self._fallback_excluded_configs.update(other_configs)
        if not quarantine:
            return
        _, statuses = self._resolve_isolated_rebenchmark_results(
            members,
            [IsolatedBenchmarkFailure(status) if status else None for status in failed],
        )
        quarantined = [
            (member, status)
            for member, status in zip(members, statuses, strict=True)
            if status is not None
        ]
        if quarantined:
            self._apply_rebenchmark_timings(
                [member for member, _ in quarantined],
                [inf] * len(quarantined),
                failure_statuses=[status for _, status in quarantined],
                trace_results=[
                    IsolatedBenchmarkFailure(status) for _, status in quarantined
                ],
            )

    def _finalize(self) -> Config:
        """Finishing phase, terminal refinement, final selection (or the
        single-pass final verification) and the final-pick re-rank.

        Shared tail of every search's ``_autotune``; the final-pick re-rank
        runs only on TPU/Pallas (see ``_final_pick_supported``).
        """
        # Never time a placeholder when the initial search had no usable
        # member, even if logging skipped the population statistics check.
        if any(m.perfs and math.isfinite(m.perf) for m in self.population):
            best = self.best
        else:
            # Evolution may have trimmed every surviving finalist out of
            # the population. Verification can still use a live snapshot.
            history = [
                member
                for member in (
                    *getattr(self, "_pinned_finalist_members", {}).values(),
                    *getattr(self, "_benchmarked_members", {}).values(),
                )
                if member.perfs
                and math.isfinite(member.perf)
                and not self._retire_if_faulted(member)
                and member.config not in self._fallback_excluded_configs
            ]
            if not history:
                raise exc.NoConfigFound
            best = min(history, key=performance)
            if not self.population:
                # Both the fallback and the best setter need an incumbent.
                self.population.append(best)
        try:
            if self._final_selection_enabled():
                # The finishing phase and the terminal refinement generate
                # candidates and compare them with the search's short windows;
                # their picks join the shortlist of the final selection, which
                # runs last so the returned config is the one that won the
                # harness-grade shootout rather than a later short-window pick.
                # They spend the search phase's share of the budget: the
                # reserve kept for the final selection opens only once they
                # are done.
                best = self.run_finishing_phase(best, self.finishing_rounds)
                best = self.run_terminal_refinement(best)
                best = self.run_compiler_refinement(best)
                self._budget_reserve_released = True
                best = self.final_rebenchmark_best(best)
                self._selected_member = best
            else:
                self._budget_reserve_released = True
                best = self.final_rebenchmark_best(best)
                best = self.run_finishing_phase(best, self.finishing_rounds)
                best = self.run_terminal_refinement(best)
            if self._final_pick_supported():
                best = self.run_final_pick_verification(best)
        except BenchmarkWorkerUnkillable as error:
            # A benchmark worker survived SIGKILL (a hung kernel), so no further
            # worker may be launched and the verification phases cannot run.
            # Keep the best config the search measured instead of discarding
            # the search, except configs already known to have failed.
            live = [
                member
                for member in (best, self.best, *self.population)
                if math.isfinite(member.perf)
                and member.config not in self._fallback_excluded_configs
            ]
            if not live:
                raise
            best = min(live, key=performance)
            self.log.warning(
                f"Final verification abandoned; keeping {best.config} "
                f"({self.format_performance(best.perf)}): {error}"
            )
        # In single-pass searches the finishing phase runs after final
        # verification. The incumbent and every reset can fail there.
        if self._retire_if_faulted(best) or not math.isfinite(best.perf):
            live = [
                member
                for member in self.population
                if not self._retire_if_faulted(member)
                and math.isfinite(member.perf)
                and member.config not in self._fallback_excluded_configs
            ]
            if not live:
                raise exc.NoConfigFound
            best = min(live, key=performance)
            self._selected_member = best
        self.best = best
        return best.config

    def run_terminal_refinement(self, best: PopulationMember) -> PopulationMember:
        """Run an optional backend/search-specific post-search refinement."""
        return best

    def _compiler_refinement_enabled(self) -> bool:
        return bool(
            self._compiler_refinement_keys
            and self._final_selection_enabled()
            and self._final_rebenchmark_top_k() > 1
            and not self.settings.disable_autotuner_heuristics
            # Rank-local histories need not agree. Do not introduce collective
            # benchmark calls until the parent/candidate plan is synchronized.
            and self.kernel.env.process_group_name is None
        )

    def run_compiler_refinement(self, best: PopulationMember) -> PopulationMember:
        """Cross compiler options with the best measured structures, then verify.

        This phase spends the search budget; it never opens the final-selection
        reserve or records per-candidate checks as population generations. Its
        short-window winner still enters the ordinary shootout.
        """
        if not self._compiler_refinement_enabled():
            return best
        registry = self._terminal_refinement_members
        assert registry is not None

        def reusable(member: PopulationMember) -> bool:
            return (
                member.status in {"ok", "deduplicated"}
                and bool(member.perfs)
                and math.isfinite(member.perf)
                and member.config not in self._fallback_excluded_configs
            )

        def prior_outcome(
            config: Config,
        ) -> tuple[PopulationMember | None, str | None]:
            """Check prior results and current admission limits for one trial."""
            member = registry.get(config)
            if member is not None:
                return member, "reused" if reusable(member) else "prior_failure"
            if config in self._fallback_excluded_configs:
                return None, "quarantined"
            if self._autotune_budget_exceeded():
                return None, "budget_exhausted"
            if not self._backend_config_is_viable(config):
                return None, "invalid"
            return None, None

        trials: list[dict[str, object]] = []
        transcript: dict[str, object] = {
            **compiler_refinement_policy(self._compiler_refinement_keys),
            "initial_config_id": canonical_config_id(best.config),
            "trials": trials,
            "new_trials": 0,
            "budget_exhausted": False,
            "completed": False,
        }
        self._autotune_metrics.compiler_refinement = transcript
        try:
            history = sorted(
                (member for member in registry.values() if reusable(member)),
                key=performance,
            )
            # A lucky earlier sample must not displace the actual incumbent.
            # Rank other parents by the same latest timing used below to pick.
            parents = [best, *history] if reusable(best) else history
            candidates = compiler_refinement_candidates(
                self.config_gen,
                [member.config for member in parents],
                self._compiler_refinement_keys,
            )
            new_trials = 0
            for candidate in candidates:
                trial: dict[str, object] = {
                    "parent_config_id": canonical_config_id(candidate.parent),
                    "config_id": canonical_config_id(candidate.config),
                    "config": _copy_config_structure(candidate.config.config),
                }
                trials.append(trial)
                member, outcome = prior_outcome(candidate.config)
                if outcome is not None:
                    trial["outcome"] = outcome
                    if outcome == "budget_exhausted":
                        transcript["budget_exhausted"] = True
                    if member is None:
                        continue
                elif new_trials >= MAX_REFINEMENT_TRIALS:
                    trial["outcome"] = "trial_limit"
                    continue
                elif self._autotune_budget_exceeded():
                    trial["outcome"] = "budget_exhausted"
                    transcript["budget_exhausted"] = True
                    continue
                else:
                    # Admit one trial at a time: its compile/measurement spends
                    # the search budget before the next admission check, and
                    # an unkillable worker must stop all subsequent work.
                    member = self.make_unbenchmarked(candidate.flat_values)
                    if member is None or not same_refinement_value(
                        member.config.config, candidate.config.config
                    ):
                        trial["outcome"] = "invalid"
                        continue
                    if self._autotune_budget_exceeded():
                        trial["outcome"] = "budget_exhausted"
                        transcript["budget_exhausted"] = True
                        continue
                    new_trials += 1
                    transcript["new_trials"] = new_trials
                    trial["outcome"] = "benchmarking"
                    try:
                        self.benchmark_population(
                            [member],
                            desc="Compiler-option refinement",
                            raise_if_no_viable_config=False,
                        )
                    except BenchmarkWorkerUnkillable as error:
                        self._record_unkillable([member], error)
                        trial["outcome"] = "unkillable_worker"
                        raise
                    trial["outcome"] = member.status
                    if self._is_source_alias(member):
                        # Code an earlier candidate already produced: no
                        # trial of a new kernel, and its reading is that
                        # candidate's, an earlier sample that must not
                        # displace the incumbent.
                        new_trials -= 1
                        transcript["new_trials"] = new_trials
                        continue
                if reusable(member):
                    trial["perf"] = member.perf
                    if member.perf < best.perf:
                        best = member
            transcript["completed"] = True
            transcript["selected_config_id"] = canonical_config_id(best.config)
            return best
        finally:
            self.log.record_compiler_refinement(transcript)

    def _resolve_device_micros_paired_bench(
        self,
    ) -> Callable[..., list[tuple[float, float]]] | None:
        """Paired device-µs bench from the backend, or None.

        Pallas/TPU returns a ``jax.profiler`` closure (per-call on-chip µs) when
        ``static_shapes`` is on and ``HELION_AUTOTUNE_PALLAS_RANK_BY=device_time`` (the
        default); other backends and the ``wall_time`` opt-out return None.
        """
        # settings/config_spec are unset on the minimal final-pick test scaffolds;
        # real searches always have them.
        settings = getattr(self, "settings", None)
        config_spec = getattr(self, "config_spec", None)
        if (
            isinstance(
                getattr(self, "benchmark_provider", None),
                MultiShapeBenchmarkProvider,
            )
            or settings is None
            or config_spec is None
            or not settings.static_shapes
        ):
            return None
        return config_spec.backend.get_paired_device_micros_bench()

    def _run_final_pick_verification_device_micros(
        self,
        best: PopulationMember,
        candidates: list[PopulationMember],
        *,
        device_micros_bench: Callable[..., list[tuple[float, float]]],
    ) -> PopulationMember:
        """Re-rank the cohort by per-call on-chip µs instead of wall-clock.

        ``device_micros_bench`` returns ``(device_micros, delta-vs-best)`` per candidate;
        per-call device µs isn't masked by the ~125µs dispatch overhead. Picks the
        smallest delta (tie-broken by absolute device µs). Device µs is not folded
        into ``perfs`` (those are wall-clock ms). Falls back to the absolute-median
        rebench on any error.
        """
        if len(self.benchmark_provider.mutated_arg_indices) > 0:
            benchmark_args = _clone_args(
                self.args,
                self.kernel.env.process_group_name,
                idx_to_clone=self.benchmark_provider.mutated_arg_indices,
            )
        else:
            benchmark_args = self.args
        candidate_fns: list[Callable[..., object]] = [
            functools.partial(member.fn, *benchmark_args) for member in candidates
        ]
        reference_fn: Callable[..., object] = functools.partial(
            best.fn, *benchmark_args
        )
        desc = (
            "Final-pick verification device_micros"
            if self.settings.autotune_progress_bar
            else None
        )
        try:
            results = device_micros_bench(candidate_fns, reference_fn, desc=desc)
        except Exception as err:
            self.log(f"Device-µs re-rank failed ({err!r}); falling back to rebench.")
            return self._rebench_and_pick(best, candidates)

        # results[i] == (absolute device µs, paired delta vs best).
        device_micros_by_slot = [device_micros for device_micros, _ in results]
        delta_by_slot = [delta for _, delta in results]
        if not any(math.isfinite(u) and math.isfinite(d) for u, d in results):
            self.log(
                "Device-µs re-rank got no finite readings; falling back to rebench."
            )
            return self._rebench_and_pick(best, candidates)

        def _device_key(slot: int) -> tuple[float, float]:
            delta, device_micros = delta_by_slot[slot], device_micros_by_slot[slot]
            if not math.isfinite(delta) or not math.isfinite(device_micros):
                return (inf, inf)
            return (delta, device_micros)

        best_slot = min(range(len(candidates)), key=_device_key)
        if not math.isfinite(delta_by_slot[best_slot]):
            return best
        best_member = candidates[best_slot]

        # Every delta is measured against a fresh run of ``best``. Sampling
        # noise can make the incumbent's own pair nonzero, so the smallest
        # positive delta may belong to another candidate. Keep the incumbent
        # unless at least one paired measurement is actually faster.
        if best_member is not best and delta_by_slot[best_slot] >= 0:
            return best

        if best_member is not best:
            self.log(
                f"Final-pick re-picked {best_member.config} (delta "
                f"{delta_by_slot[best_slot]:+.3f}µs, absolute "
                f"{device_micros_by_slot[best_slot]:.3f}µs) over {best.config}"
            )
        return best_member


def population_statistics(population: list[PopulationMember]) -> str:
    """
    Create a summary of the population performance.

    Args:
        population: The population of configurations.

    Returns:
        A string summarizing the performance of the population.
    """
    population = sorted(population, key=performance)
    status_counts: collections.Counter[str] = collections.Counter()
    working: list[PopulationMember] = []
    for member in population:
        status = member.status
        if math.isfinite(member.perf):
            working.append(member)
            if status not in {"ok", "error", "timeout"}:
                status = "ok"
        elif status not in {"error", "timeout", "skipped"}:
            # "skipped": never attempted (the autotune budget ran out).
            status = "error"
        status_counts[status] += 1
    if len(working) == 0:
        raise exc.NoConfigFound
    count_parts = [
        f"{label}={status_counts[label]}"
        for label in ("error", "timeout", "skipped", "ok")
        if status_counts[label]
    ]
    perf_parts = (
        f"min={working[0].perf:.4f}",
        f"mid={working[len(working) // 2].perf:.4f}",
        f"max={working[-1].perf:.4f}",
    )
    lines = [f"{' '.join(count_parts)} | {' '.join(perf_parts)}", "best:"]
    best_config = dict(population[0].config)
    key_width = max((len(k) for k in best_config), default=0)
    lines.extend(f"  {k:<{key_width}} = {v!r}" for k, v in best_config.items())
    return "\n" + "\n".join(lines)
