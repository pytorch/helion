from __future__ import annotations

import array
import ast
import collections
from collections import OrderedDict
from collections.abc import Sequence
import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect
import itertools
import logging
import os
import re
import struct
import sys
import textwrap
import threading
import time
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Generic
from typing import Hashable
from typing import Literal
from typing import NamedTuple
from typing import TypeVar
from typing import cast
from typing import overload
from typing_extensions import Protocol
from typing_extensions import runtime_checkable
import weakref

import numpy as np
import sympy
import torch
from torch._dynamo.convert_frame import compile_lock
from torch._dynamo.source import AttrSource
from torch._dynamo.source import GetItemSource
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codecache import compiled_fx_graph_hash
from torch._subclasses import FakeTensor
from torch._subclasses.fake_tensor import unset_fake_temporarily
import torch.distributed as dist
from torch.utils._pytree import tree_flatten
from torch.utils.weak import WeakIdKeyDictionary

from .. import exc
from .._argument_device import _ArgumentDeviceResolver
from .._argument_device import _canonicalize_argument_device
from .._argument_device import _current_device_index
from .._argument_device import _find_argument_device as _find_device
from .._argument_device import _follows_current_device
from .._compat import _amd_base_arch_for_index
from .._compat import requires_torch_version
from .._compat import shape_env_size_hint
from .._compat import supports_torch_compile_fusion
from .._compat import target_device_capability
from .._compat import xpu_model
from .._compile_time import measure
from .._compiler.ast_extension import unparse
from .._compiler.autotuner_heuristics import compiler_promotion_specialization_key
from .._compiler.autotuner_heuristics import compiler_seed_configs
from .._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from .._compiler.autotuner_heuristics import deferred_seed_heuristics
from .._compiler.autotuner_heuristics import register_compiler_coverage_groups
from .._compiler.backend_registry import get_backend
from .._compiler.backend_registry import get_backend_class
from .._compiler.backend_registry import registry_generation
from .._compiler.compile_environment import CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
from .._compiler.compile_environment import DESCRIPTOR_BASE_ALIGNMENT
from .._compiler.compile_environment import STORAGE_BASE_ALIGNMENT
from .._compiler.compile_environment import CodegenFacts
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.compile_environment import _concrete_tensor_satisfies_alignment_guard
from .._compiler.compile_environment import _is_captured_tensor_input_source
from .._compiler.compile_environment import _is_supported_tensor_input_source
from .._compiler.compile_environment import _replay_tensor_input_source
from .._compiler.compile_environment import _symint_free_symbols
from .._compiler.compile_environment import namedtuple_fields
from .._compiler.compile_environment import rows_overlap
from .._compiler.compile_environment import shape_env_var_hints
from .._compiler.compile_environment import (
    tensor_descriptor_layout_signature_from_strides,
)
from .._compiler.fragment_call import _PLAIN_WALK_HOLDERS
from .._compiler.fragment_call import _WALKED
from .._compiler.fragment_call import _WalkMemo
from .._compiler.generate_ast import generate_ast
from .._compiler.generate_ast import host_expressions_as_written
from .._compiler.host_function import ReproValues
from .._compiler.host_function import repro_symbol_value
from .._compiler.inductor_lowering_extra import patch_inductor_lowerings
from .._compiler.kernel_compiler import KernelCompiler
from .._compiler.loop_dependency_checker import _storage_id
from .._compiler.loop_dependency_checker import reaches_past_arguments
from .._compiler.loop_dependency_checker import steered_by_floats
from .._compiler.loop_dependency_checker import written_storage_ids
from .._compiler.output_code_utils import needs_kernel_scope
from .._compiler.output_code_utils import scope_kernel_globals
from .._compiler.output_header import assert_no_conflicts
from .._compiler.runtime_tensor_guards import _CanonicalLayoutClassifier
from .._compiler.tensor_utils import _holds_none_of_its_own
from .._compiler.tensor_utils import exact_tensor
from .._compiler.tensor_utils import function_modes_trusted
from .._compiler.tensor_utils import host_modes_trusted
from .._compiler.variable_origin import ArgumentOrigin
from .._compiler.variable_origin import BlockSizeOrigin
from .._dist_utils import _find_process_group_name
from .._dist_utils import check_config_consistancy as dist_check_config_consistancy
from .._dist_utils import kernel_declares_process_group
from .._dist_utils import kernel_uses_symm_mem
from .._logging import LazyString
from .._process_state import settings_here
from .._storage import has_storage_bytes
from .._storage import is_fake
from .._storage import overlapping_storages
from .._utils import _read_cell
from .._utils import counters
from .._utils import eval_guard_source
from .._utils import indexing_uses_tensor_descriptor
from .._utils import next_power_of_2
from ..autotuner.base_search import _AutotunableKernel
from ..autotuner.base_search import _code_digest
from ..autotuner.base_search import _code_text
from ..autotuner.base_search import _normalize_spec_key_str
from ..autotuner.benchmark_prelude import PreludeRefused
from ..autotuner.benchmark_prelude import PreludeSearchFailed
from ..autotuner.benchmark_provider import _BUDGET_START
from ..autotuner.benchmark_provider import _SEARCHED_CASES
from ..autotuner.benchmark_provider import _SEARCHING_CANDIDATES
from ..autotuner.benchmark_provider import _ArgumentsLeftBinding
from ..autotuner.benchmark_provider import _baseline_failure_is_unrecoverable
from ..autotuner.benchmark_provider import _budget_since
from ..autotuner.benchmark_provider import _LeftSearch
from ..autotuner.benchmark_provider import _NotRestored
from ..autotuner.benchmark_provider import _SearchedCases
from ..autotuner.benchmark_provider import _searching_for
from ..autotuner.config_fragment import _BUILTIN_TUNABLE_FRAGMENTS
from ..autotuner.config_fragment import ConfigSpecFragment
from ..autotuner.config_fragment import _immutable_fragment_key
from ..autotuner.config_fragment import _plain_builtin_fragment_key
from ..autotuner.kernel_args import _input_tree_leaves
from ..autotuner.kernel_args import _leaf_paths
from ..autotuner.render_pool import in_render_worker
from ..language._decorators import is_api_func_itself
from ..language._tracing_ops import _host_tensor
from ..language.constexpr import ConstExpr
from .config import Config
from .config import _config_key
from .config_cache import ConfigCache
from .cute.structural_config import DEFAULT_STRUCTURAL_POLICY
from .cute.structural_config import CuteStructuralConfig
from .cute.structural_config import select_structural_policy
from .ref_mode import RefMode
from .ref_mode import RefModeContext
from .ref_mode import is_ref_mode_enabled
from .settings import Settings
from .settings import default_autotuner_fn
from .settings import default_dot_precision
from .settings import runs_default_search
from .structural_policy import SelectedConfig
from .structural_policy import StructuralConfig
from .structural_policy import StructuralPolicyError
from .structural_policy import require_same_structural_policy

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Mapping

    from torch._guards import Source

    from .._compiler.autotuner_heuristics.registry import (
        CompilerHeuristicSpecializationFact,
    )
    from .._compiler.compile_environment import PreparedGuardFactory
    from .._compiler.compile_environment import RuntimeInputSpecialization
    from .._compiler.compile_environment import TensorDescriptorLayoutGuard
    from .._compiler.device_ir import DeviceIR
    from .._compiler.host_function import HostFunction
    from ..autotuner import ConfigSpec
    from ..autotuner.aot_cache import _CapturedHeuristic
    from ..autotuner.aot_cache import _MeasurementCallbacks
    from ..autotuner.base_cache import AutotuneCacheBase
    from ..autotuner.base_cache import BoundKernelInMemoryCacheKey
    from .cute.structural_config import CuteStructuralPolicyRequest
    from .cute.structural_policy import CuteStructuralPolicy

    ConfigLike = Config | dict[str, object] | CuteStructuralConfig

log: logging.Logger = logging.getLogger(__name__)


def _indexing_config_uses_tensor_descriptor(indexing: object, index: int) -> bool:
    if indexing == "tensor_descriptor":
        return True
    if isinstance(indexing, list):
        return index < len(indexing) and indexing[index] == "tensor_descriptor"
    return False


class _TensorDescriptorOperationGuard(Protocol):
    memory_op_indices: set[int]
    atomic_op_indices: set[int]


def _td_guard_active_for_config(
    guard: _TensorDescriptorOperationGuard,
    config: Config,
    descriptor_memory_ops: frozenset[int],
) -> bool:
    """Whether ``config`` indexes one of ``guard``'s memory ops through a
    tensor descriptor.  ``descriptor_memory_ops`` holds the loads and stores
    its code does, by their facts' ``indexing_index``
    (``BoundKernel._descriptor_memory_ops``)."""
    return not guard.memory_op_indices.isdisjoint(descriptor_memory_ops) or any(
        _indexing_config_uses_tensor_descriptor(config.atomic_indexing, index)
        for index in guard.atomic_op_indices
    )


_R = TypeVar("_R")
_T = TypeVar("_T")
CompiledConfig = Callable[..., _R]


def _with_evaluated_defaults(
    function: types.FunctionType, signature: inspect.Signature
) -> types.FunctionType:
    """Attach public defaults without mutating a shared PyCodeCache function."""
    defaults: list[object] = []
    for name in function.__code__.co_varnames[: function.__code__.co_argcount]:
        parameter = signature.parameters.get(name)
        if parameter is None or parameter.default is inspect.Parameter.empty:
            defaults.clear()
        else:
            defaults.append(parameter.default)
    if not defaults:
        return function
    result = types.FunctionType(
        function.__code__,
        function.__globals__,
        function.__name__,
        tuple(defaults),
        function.__closure__,
    )
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = function.__annotations__
    result.__dict__.update(function.__dict__)
    result.__module__ = function.__module__
    result.__qualname__ = function.__qualname__
    return result


# Opt-in: auto-capture Pallas kernels under torch.compile (see
# pallas._tpu_compile_capture).
# Off by default so the eager dispatch path is unchanged.
_TPU_COMPILE_CAPTURE = os.environ.get("HELION_TPU_COMPILE_CAPTURE", "0") == "1"

# Cache for GraphModule hashes
_graph_module_hash_cache: WeakIdKeyDictionary = WeakIdKeyDictionary()

_CUSTOM_KEY_UNSET = object()
_OPAQUE_BINDING_CACHE_SIZE = 16
_FRESH_SELECTION_CACHE_SIZE = 16
# The fast keys a Kernel keeps in its dispatch cache (``Kernel._dispatch_cache``),
# and the fast-key prefixes whose schemas it memoizes
# (``Kernel._fast_dispatch_schemas``); past it, one leaves for each one
# stored (the dispatch cache's only where ``_dispatch_cache_is_bounded``).
# A call of a shape that no kept key has binds again, and in eager mode
# finds its binding in ``Kernel._bound_kernels``.
_DISPATCH_CACHE_SIZE = 1024


@dataclasses.dataclass(frozen=True)
class _DefaultDtype:
    """The default dtype of a call, in its key where it is not float32.

    ``torch.ones(n)`` in the wrapper and an integer times 0.5 in the loop have that
    dtype, and a trace holds the one of its time: a call under another one is
    another program."""

    dtype: torch.dtype


def _without_default_dtype(key: tuple[Hashable, ...]) -> tuple[Hashable, ...]:
    """``key``, a base key, as what outlives the process holds it: a config is one
    of the kernel, whatever the default dtype that it was tuned under."""
    return tuple(entry for entry in key if type(entry) is not _DefaultDtype)


def _dispatch_cache_is_bounded(backend: str) -> bool:
    """Whether a Kernel of ``backend`` drops keys from its dispatch cache
    past ``_DISPATCH_CACHE_SIZE``.  Not where ``torch.compile`` traces its
    calls inline, on a PyTorch build without Helion's fusion entrypoints
    and a backend whose launch Dynamo traces (as
    ``torch_compile_captures_kernel_hop`` decides): under that capture the
    dispatch cache is a call's only warm path, and a miss takes an isolated
    bind, which the trace cannot follow, so a shape warmed in eager mode
    keeps its key there, as it did before the bound."""
    return (
        supports_torch_compile_fusion()
        or not get_backend(backend).dynamo_captures_kernel_launch
    )


# The prepared calls a Kernel keeps (``Kernel._prepared_calls``), how many of
# the most recently used of them it tries in turn (``Kernel._prepared_front``,
# as it tried each one it kept when it kept eight), and how many of one size
# hint it keeps (``Kernel._prepared_hint``).  Only a call that the whole
# front refuses reads its hint and tries the others of that hint
# (``Kernel._prepared_index``, which files the back): one that matches none
# tries at most ``_PREPARED_CALL_FRONT_SIZE`` + ``_PREPARED_CALL_BUCKET_SIZE``
# guards before its dispatch, however many shapes the kernel keeps.
_PREPARED_CALL_CACHE_SIZE = 64
_PREPARED_CALL_FRONT_SIZE = 8
_PREPARED_CALL_BUCKET_SIZE = 8
# Whether a tensor is wrapped by a functorch transform (``torch.vmap``,
# ``torch.func.grad``), and a tensor's element count read without its
# instance's attributes (``_holds_nested_tensor``, ``Kernel._prepared_hint``).
_is_functorch_wrapped = torch._C._functorch.is_functorch_wrapped_tensor
_TENSOR_NUMEL = torch.Tensor.numel
# The types that ``_holds_nested_tensor`` and ``Kernel._prepared_hint``
# compare by identity, one name each (a type is not hashed or asked: its
# metaclass can define both).
_TENSOR_TYPE = torch.Tensor
_PARAMETER_TYPE = torch.nn.Parameter
_FUNCTION_TYPE = types.FunctionType
# The argument types that a prepared call's hint reads (``Kernel._prepared_hint``).
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)

_HostSemanticInputNormalization = tuple[tuple[int, str, int, int], ...]


class _FastDispatchEntry(NamedTuple):
    """A dispatch key together with the state used to build it."""

    key: tuple[Hashable, ...]
    extra_guards: tuple[tuple[Callable[[Sequence[object]], Hashable], Hashable], ...]
    specialization_generation: int
    custom_markers: bool = False


class _FastDispatchSchema:
    """What one exact fast-key prefix resolves to.

    The prefix (exact per-argument metadata, ``is_distributed``, the custom
    key and the input-alias partition) of a call the memo admits determines
    the base specialization signature for fixed kernel settings
    (``Kernel._memoized_fast_dispatch_key``), hence which published
    ``_specialize_extra`` list applies and the result of every extractor that
    exact metadata implies (``_implied_by_exact_metadata``).  ``results``
    holds the extras tuple of the call that resolved the prefix; ``per_call``
    names the slots every call re-evaluates (pointer alignment, runtime input
    classifiers, ``hl.specialize``'d scalar values, ...).
    """

    __slots__ = (
        "extra_fns",
        "full_key",
        "generation",
        "per_call",
        "results",
        "settings",
    )

    def __init__(
        self,
        generation: int,
        settings: tuple[Hashable, ...],
        extra_fns: list[Callable[[Sequence[object]], Hashable]],
        results: tuple[Hashable, ...],
        per_call: tuple[tuple[int, Callable[[Sequence[object]], Hashable]], ...],
        prefix: tuple[Hashable, ...],
    ) -> None:
        self.generation = generation
        self.settings = settings
        # Held so the list cannot be collected while this entry is alive.
        self.extra_fns = extra_fns
        self.results = results
        self.per_call = per_call
        # Without per-call slots, the whole fast key: one object shared by
        # every call, so dispatch-cache lookups compare it by identity.
        self.full_key: tuple[Hashable, ...] | None = None
        if not per_call:
            self.full_key = (*prefix, results) if extra_fns else prefix


# Custom static-index iterators, keyed by the identity of the marked tensor.
_Markers = dict[int, tuple[object, frozenset[int]]]


class _TensorKeyReads:
    """Caller-supplied readings local to one key, including nested arguments."""

    __slots__ = ("frozen", "inputs", "layouts", "markers", "paths", "tensor_keys")

    def __init__(self, markers: _Markers | None = None) -> None:
        self.markers: _Markers = {} if markers is None else markers
        self.tensor_keys: dict[tuple[int, bool], Hashable] = {}
        # Only calls with subclass or custom marker hooks need to check
        # for mutations during the layout walk and the trace.
        self.layouts: dict[int, tuple[torch.Tensor, Hashable]] | None = None
        self.paths: tuple[Hashable, ...] = ()
        self.inputs: tuple[Kernel, list[Hashable], list[Hashable]] | None = None
        self.frozen = False

    def watch(self, tensor: torch.Tensor) -> None:
        if self.layouts is None:
            self.layouts = {}
        if id(tensor) not in self.layouts:
            self.layouts[id(tensor)] = (tensor, _physical_layout(tensor))

    def changed_layouts(self) -> set[int]:
        assert self.layouts is not None
        # When both native reads fail, rely on the wrapper's own key.
        # A change in whether the layout is readable still counts.
        return {
            ident
            for ident, (tensor, layout) in self.layouts.items()
            if _physical_layout(tensor) != layout
        }

    def tensor_paths(
        self, kernel: Kernel, args: Sequence[object], *, watch: bool = False
    ) -> tuple[Hashable, ...]:
        # The same tensor keys can survive a swap. Check identity at each
        # path too, including in lifted closure cells and constexprs.
        result = []
        for index, value in enumerate(args):
            for path, tensor in _walk_input_and_closure_tensors(
                value,
                (("sequence", type(args), index),),
                check="constexpr" if index in kernel._constexpr_params else "argument",
            ):
                if watch:
                    self.watch(tensor)
                result.append((path, _IdentityKey(tensor)))
        return tuple(result)

    @classmethod
    def for_case(cls, kernel: Kernel, args: Sequence[object]) -> _TensorKeyReads:
        reads = cls()
        reads.layouts = {}
        reads.paths = reads.tensor_paths(kernel, args, watch=True)
        reads.inputs = kernel, *reads._input_keys(kernel, args)
        return reads

    def _input_keys(
        self, kernel: Kernel, args: Sequence[object]
    ) -> tuple[list[Hashable], list[Hashable]]:
        # Start at the arguments on both walks. A hook may replace a
        # function in a container, and a back reference in a default is
        # keyed relative to the enclosing functions (_WalkKey). Compare
        # tensors by identity at each path and check layouts separately,
        # without calling key=, iterating markers or asking a subclass
        # for its sizes and strides again.
        check = _TensorKeyReads()
        check.frozen = True
        check.layouts = self.layouts
        check.tensor_keys = self.tensor_keys
        numbers: list[Hashable] = []
        check.inputs = kernel, [], numbers
        return kernel._argument_specialization_keys(args, check), numbers

    def changed_inputs(self, args: Sequence[object]) -> bool:
        assert self.inputs is not None
        kernel, keys, numbers = self.inputs
        return (
            (keys, numbers) != self._input_keys(kernel, args)
            or self.paths != self.tensor_paths(kernel, args)
            or bool(self.changed_layouts())
        )

    def require_stable_layouts(self, args: Sequence[object]) -> None:
        if self.layouts is not None and self.changed_inputs(args):
            raise exc.InvalidAPIUsage(
                "An input tensor layout changed, a tensor was replaced or an "
                "argument key changed during specialization. Keep tensors, sizes, "
                "strides, dtype, storage, storage offset and function defaults "
                "stable while Helion reads and traces the inputs."
            )


class _KeptLocks(threading.local):
    """What lets go of the locks that the thread keeps at bindings which its searches have
    left (``_keeping``)."""

    def __init__(self) -> None:
        self.held: list[contextlib.ExitStack] = []


_KEPT_LOCKS = _KeptLocks()


class _FirstCompileLock:
    """The lock of a binding, for the call that finds its config and compiles it.

    The search of that call can go on at another binding.  The call keeps this lock then:
    another one would search here beside it otherwise, and each of them would slow down the
    kernels that the other one times.

    But a thread that has to wait for such a lock lets go of those that it only keeps.
    The one that it waits for can need them, as ``autotune_baseline_fn`` can call the
    kernel with the arguments of a binding that was left."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def acquire(self) -> None:
        if not self._lock.acquire(blocking=False):
            for held in _KEPT_LOCKS.held:
                held.close()
            self._lock.acquire()

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


@contextlib.contextmanager
def _keeping(held: contextlib.ExitStack) -> Generator[None, None, None]:
    """While a search goes on at another binding than the one whose lock is ``held``."""
    _KEPT_LOCKS.held.append(held)
    try:
        yield
    finally:
        _KEPT_LOCKS.held.remove(held)


class _FunctionWalk(threading.local):
    """The functions whose closure cells and defaults a key of a callable
    argument is being read from, the outermost first: a thread's walk from
    the argument down to the value it is at.

    A function can reach itself through its cells and defaults: a local
    ``def`` that names itself, two that name each other, a decorator's
    wrapper, a default that calls the argument.  The walk of an argument
    that is such a function, or reaches one, has no end.  It stops there,
    and the argument has no key: ``_function_key`` refuses it by name, and
    the fast key is None, so no prepared call is built for it.  What a key
    of such an argument would have to read is the listed gap of
    ``KNOWN_GAPS.md`` (``function-argument-key-misses-baked-values``).

    The specialization key reads a function in two ways (``_function_key``):
    by the types of what its cells hold, or, below a default, by their
    values.  A function that the walk meets again in the other way is no
    cycle: the read by value ends, at a number or at a container (the
    last paragraph).  So ``full`` holds each function with the way it is
    read, and the walk stops only where the same pair comes back.  The fast
    key and the prepared guard read by type alone (``fast``).

    A Helion API function also holds itself in a cell, its decorator's.
    Where it is the argument itself it is not walked and keys by itself
    (``is_api_func_itself``); where the walk of another function meets it,
    that argument has no key either.  A user's wrapper that carries an API
    function's attributes is walked like any function.

    A holder below a default (a container, a dataclass, a bound method, a
    partial) keeps its own key, an equality or an identity, and
    ``_constant_key`` reads beside it what it holds (``_held_node``).
    That read is no part of this walk: it reads the functions it meets
    itself and refuses none, since without the read the walk never came
    there and the argument had the holder's own key.  It names a function
    whose cells are being read above it by its place in ``full``
    (``_WalkKey``).
    """

    def __init__(self) -> None:
        self.full: list[tuple[types.FunctionType, bool]] = []
        # The walk can reenter a kernel through a tensor's size(). Its
        # arguments are outside the closure being read by the outer key.
        self.base_depth = 0
        self.fast: list[types.FunctionType] = []
        self.tensor_reads: _TensorKeyReads | None = None


_function_walk = _FunctionWalk()


def _freeze_static_indices(
    tensor: torch.Tensor,
    indices: Iterable[int],
    markers: _Markers | None,
) -> frozenset[int]:
    """Remember a caller-defined iterator across the two metadata walks.

    Dynamo's ordinary sets need no second walk. Iterating a custom marker
    can change any earlier tensor, including one in another container.
    The second walk takes fresh layouts without running the iterator again.
    """
    if (
        markers is not None
        and type(indices) is not set
        and type(indices) is not frozenset
    ):
        entry = markers.get(id(tensor))
        if entry is None or entry[0] is not indices:
            entry = markers[id(tensor)] = (indices, frozenset(indices))
        return entry[1]
    return frozenset(indices)


def _fast_dispatch_tensor_presence(
    args: Sequence[object],
    annotations: Sequence[object] = (),
    markers: _Markers | None = None,
) -> bool | None:
    """Whether a fast key would have a tensor, or None for unsupported inputs.

    Only a call eligible for dispatch invokes ``key=`` here. Check common
    arguments and sequences by type. Freeze custom markers before the
    callback as in bind, but read the final layouts after it.
    """
    has_tensor = False
    for index, arg in enumerate(args):
        t = type(arg)
        if t is _TENSOR_TYPE or t is _PARAMETER_TYPE:
            has_tensor = True
            if (indices := getattr(arg, "_dynamo_static_indices", None)) is not None:
                _freeze_static_indices(cast("torch.Tensor", arg), indices, markers)
        elif t is not int and t is not float and t is not bool and arg is not None:
            specialized = index < len(annotations) and annotations[index] is ConstExpr
            if (t is tuple or t is list) and not specialized:
                present = _fast_dispatch_tensor_presence(
                    cast("Sequence[object]", arg), markers=markers
                )
                if present is None:
                    return None
                has_tensor = has_tensor or present
            else:
                # (no record: the key of a kernel with a ``key=`` function
                # has none, ``Kernel._fast_dispatch_key``)
                nested = _nested_fast_dispatch_key(
                    arg,
                    specialize_numeric=specialized,
                    check_only=True,
                    markers=markers,
                    records=False,
                )
                if nested is None:
                    return None
                has_tensor = has_tensor or nested[1]
    return has_tensor


class _NamedTupleProbe(NamedTuple):
    """A namedtuple as Python generates one, for its ``_asdict``."""


# The code of the ``_asdict`` that every generated namedtuple class has
# (``collections.namedtuple``, ``typing.NamedTuple`` and their subclasses).
_NAMEDTUPLE_ASDICT_CODE = _NamedTupleProbe._asdict.__code__


def _is_generated_namedtuple(record_type: type) -> bool:
    """Whether ``record_type`` is a class that ``collections.namedtuple``
    made (a ``typing.NamedTuple`` class is one), and no subclass of one.

    Such a class holds its field names and the generated ``_asdict`` in its
    own dict, and its instances have no ``__dict__`` (checked: a class
    built by hand from a generated one's parts may have one, in which an
    instance can shadow ``_fields``), so ``x._fields`` names the tuple's
    items in their order for every instance.  A subclass can change what
    its instances answer (a descriptor for ``_fields``, an instance
    ``__dict__``) and is left to the full key, which reads the record's
    own ``_fields`` (``namedtuple_fields``).
    """
    own = vars(record_type)
    asdict = own.get("_asdict")
    return (
        record_type.__bases__ == (tuple,)
        and record_type.__dictoffset__ == 0
        and type(own.get("_fields")) is tuple
        and type(asdict) is types.FunctionType
        and asdict.__code__ is _NAMEDTUPLE_ASDICT_CODE
    )


def _record_argument_fields(
    value: object,
) -> tuple[tuple[str, object], ...] | None:
    """The fields of a namedtuple or dataclass argument, in declaration
    order, each as the source suffix that reads it and its value; None for
    any other value.

    These are the fields the full key walks
    (``_specialization_extractors["namedtuple"]`` and ``["dataclass"]``,
    ``_walk_input_tensors``).  A record that the argument walks treat as
    something else as well stays with the full key: a ``ConstExpr``, a
    config fragment (a dataclass with identity rules of its own), a tensor
    or module subclass, a dataclass that is also a builtin container,
    whose items the device lookup would walk, and one with a field whose
    name begins with ``__closure__``, whose guard path would be taken for a
    function's cells and left out of the alias partition
    (``_is_input_path``).  So does a namedtuple that may read or name its
    items its own way: the full key and the trace pair the record's
    ``_fields`` with the tuple's items (``namedtuple_fields``), the fast
    key iterates the record and the prepared guard indexes it, and all of
    them must read the same fields.  That holds for a class that Python
    generated as a namedtuple (``_is_generated_namedtuple``: not a subclass
    of one) whose ``__getitem__``, ``__iter__``, ``__len__`` and
    ``__getattribute__`` are tuple's (a ``typing.NamedTuple`` body may
    define them).
    """
    value_type = type(value)
    if isinstance(value, tuple):
        tuple_type = cast("type[tuple[object, ...]]", value_type)
        if (
            not _is_generated_namedtuple(value_type)
            or tuple_type.__getitem__ is not tuple.__getitem__
            or tuple_type.__iter__ is not tuple.__iter__
            or tuple_type.__len__ is not tuple.__len__
            or tuple_type.__getattribute__ is not tuple.__getattribute__
            or len(vars(value_type)["_fields"]) != len(value)
            or isinstance(value, ConstExpr)
            or dataclasses.is_dataclass(value)
        ):
            return None
        return tuple((f"[{index}]", item) for index, item in enumerate(value))
    if not hasattr(value_type, "__dataclass_fields__") or isinstance(
        value,
        (
            type,
            list,
            dict,
            torch.Tensor,
            torch.nn.Module,
            ConfigSpecFragment,
        ),
    ):
        return None
    # pyrefly: ignore [bad-argument-type]
    names = [field.name for field in dataclasses.fields(value)]
    if not all(_is_input_path(f".{name}") for name in names):
        return None
    return tuple((f".{name}", getattr(value, name)) for name in names)


def _record_fast_dispatch_key(
    value: object,
    *,
    device_lookups: list[object] | None = None,
    check_only: bool = False,
    markers: _Markers | None = None,
) -> tuple[Hashable, bool, bool] | None:
    """``_nested_fast_dispatch_key`` of a namedtuple or dataclass argument:
    its type and the key of every field, which refines the full key's
    ``(type, fields by name)`` because each field's key refines that
    field's.  None for anything else, and for a field without a key.

    ``device_lookups`` collects from a namedtuple's items, which the device
    lookup walks like a tuple's, and from no dataclass field, which it does
    not enter (``_find_device``).
    """
    fields = _record_argument_fields(value)
    if fields is None:
        return None
    if not isinstance(value, tuple):
        device_lookups = None
    items: list[Hashable] = []
    has_tensor = False
    has_fragment = False
    for _suffix, item in fields:
        nested = _nested_fast_dispatch_key(
            item,
            device_lookups=device_lookups,
            check_only=check_only,
            markers=markers,
        )
        if nested is None:
            return None
        item_key, item_has_tensor, item_has_fragment = nested
        items.append(item_key)
        has_tensor = has_tensor or item_has_tensor
        has_fragment = has_fragment or item_has_fragment
    return (type(value), tuple(items)), has_tensor, has_fragment


def _nested_fast_dispatch_key(
    value: object,
    *,
    specialize_numeric: bool = False,
    device_lookups: list[object] | None = None,
    check_only: bool = False,
    markers: _Markers | None = None,
    records: bool = True,
) -> tuple[Hashable, bool, bool] | None:
    """Return a safe key, tensor presence, and canonicalized fragment presence.

    With ``check_only``, check eligibility and tensor presence without
    reading tensor metadata that a custom key can still change.

    ``records=False`` gives None for a namedtuple or dataclass among the
    values: the fast key of a kernel with a ``key=`` function
    (``Kernel._fast_dispatch_key``).

    ``device_lookups`` collects what the device of a call can depend on
    beyond this key, among the lists, tuples (namedtuples too) and dicts of
    ``value`` that the device lookup walks: the accelerator devices without
    an index,
    which follow the current device, and the dicts of more than one entry,
    whose insertion order the key does not hold
    (``Kernel._fast_dispatch_key``).
    """
    value_type = type(value)
    if value_type is _TENSOR_TYPE or value_type is _PARAMETER_TYPE:
        if specialize_numeric:
            # A constexpr-annotated argument specializes on the raw container,
            # so tensor identity (not metadata) drives the full key; a
            # metadata-based fast key would conflate keys the full key
            # distinguishes.
            return None
        tensor = cast("torch.Tensor", value)
        if _has_layout_override(tensor):
            return None
        si = getattr(tensor, "_dynamo_static_indices", None)
        static_indices = (
            None if si is None else _freeze_static_indices(tensor, si, markers)
        )
        if check_only:
            return None, True, False
        return (
            (
                tensor.dtype,
                tensor.shape,
                tensor.stride(),
                tensor.device,
                static_indices,
            ),
            True,
            False,
        )
    if value_type in (int, float, bool):
        if specialize_numeric and value_type is float:
            value = struct.pack("!d", cast("float", value))
        return ((value_type, value) if specialize_numeric else value_type), False, False
    if value_type is str:
        return (value_type, value), False, False
    if isinstance(value, ConstExpr):
        constexpr_key = _constexpr_key(value.value)
        try:
            hash(constexpr_key)
        except TypeError:
            return None
        return (
            (value_type, constexpr_key),
            False,
            type(value.value) is not float and constexpr_key is not value.value,
        )
    if specialize_numeric and value_type in _BUILTIN_TUNABLE_FRAGMENTS:
        constexpr_key = _constexpr_key(value)
        try:
            hash(constexpr_key)
        except TypeError:
            return None
        return (value_type, constexpr_key), False, constexpr_key is not value
    if value is None:
        return None, False, False
    if value_type is torch.dtype:
        return cast("Hashable", value), False, False
    if value_type is torch.device:
        device = cast("torch.device", value)
        if device_lookups is not None and _follows_current_device(device):
            device_lookups.append(device)
        return device, False, False
    if value_type is tuple or value_type is list:
        items: list[Hashable] = []
        has_tensor = False
        has_fragment = False
        for item in cast("Sequence[object]", value):
            nested = _nested_fast_dispatch_key(
                item,
                specialize_numeric=specialize_numeric,
                device_lookups=device_lookups,
                check_only=check_only,
                markers=markers,
                records=records,
            )
            if nested is None:
                return None
            item_key, item_has_tensor, item_has_fragment = nested
            items.append(item_key)
            has_tensor = has_tensor or item_has_tensor
            has_fragment = has_fragment or item_has_fragment
        return (value_type, tuple(items)), has_tensor, has_fragment
    if value_type is dict:
        entries: list[tuple[str | int, Hashable]] = []
        has_tensor = False
        has_fragment = False
        mapping = cast("dict[object, object]", value)
        if device_lookups is not None and len(mapping) > 1:
            device_lookups.append(mapping)
        for item_key, item_value in mapping.items():
            if type(item_key) not in (str, int):
                return None
            nested = _nested_fast_dispatch_key(
                item_value,
                specialize_numeric=specialize_numeric,
                device_lookups=device_lookups,
                check_only=check_only,
                markers=markers,
                records=records,
            )
            if nested is None:
                return None
            value_key, value_has_tensor, value_has_fragment = nested
            entries.append((cast("str | int", item_key), value_key))
            has_tensor = has_tensor or value_has_tensor
            has_fragment = has_fragment or value_has_fragment
        try:
            entries.sort()
        except TypeError:
            return None
        return (value_type, tuple(entries)), has_tensor, has_fragment
    if value_type is types.FunctionType and not specialize_numeric:
        return _function_fast_dispatch_key(
            cast("types.FunctionType", value),
            check_only=check_only,
            markers=markers,
            records=records,
        )
    if value_type is types.BuiltinFunctionType:
        # ``_specialization_extractors`` keys builtins by identity.
        return (value_type, value), False, False
    if records and not specialize_numeric:
        # A constexpr record keys by its own equality (``_constexpr_key``).
        return _record_fast_dispatch_key(
            value,
            device_lookups=device_lookups,
            check_only=check_only,
            markers=markers,
        )
    return None


def _function_fast_dispatch_key(
    fn: types.FunctionType,
    *,
    check_only: bool = False,
    markers: _Markers | None = None,
    records: bool = True,
) -> tuple[Hashable, bool, bool] | None:
    """Refine ``_function_key``: the code object, every closure cell's key and
    every default value's key.

    Callable arguments (score-modifier style hooks) are common in attention
    kernels; keying them by code object keeps repeat calls on the prepared
    fast path even when the caller rebuilds the function object per call.
    Closure cells are re-read on every call because ``nonlocal`` rebinding can
    change their contents without changing the function object.  Default
    values are baked into the compiled kernel when the lifted function is
    traced (``lift_closures`` passes ``__defaults__`` through), so they key by
    value like constexpr arguments; a default the constexpr rules cannot key
    (a tensor, a function) keeps the slow path.  Module globals the function
    reads are not part of the key: like the kernel's own globals they are read
    from the module when the kernel runs and specialized once, on the first
    call's values.
    """
    closure = fn.__closure__
    defaults = _function_defaults_fast_dispatch_key(fn)
    if defaults is None:
        return None
    defaults_key, has_fragment = defaults
    if not closure and not defaults_key:
        return (types.FunctionType, fn.__code__), False, False
    walk = _function_walk.fast
    if is_api_func_itself(fn):
        # One object for every kernel, as a builtin is: where it is the
        # argument itself it keys by itself and is not walked (its cells
        # are the decorator's, the function itself among them).  Where the
        # walk of another function meets it, that argument has no key.
        return None if walk else ((types.FunctionType, fn), False, False)
    if fn in walk:
        # The function reaches itself (``_FunctionWalk``): no fast key for
        # the argument; the specialization key refuses it by name.
        return None
    cells: list[Hashable] = []
    has_tensor = False
    walk.append(fn)
    try:
        for cell in closure or ():
            filled, contents = _read_cell(cell)
            if not filled:
                return None
            nested = _nested_fast_dispatch_key(
                contents, check_only=check_only, markers=markers, records=records
            )
            if nested is None:
                return None
            cell_key, cell_has_tensor, cell_has_fragment = nested
            cells.append(cell_key)
            has_tensor = has_tensor or cell_has_tensor
            has_fragment = has_fragment or cell_has_fragment
    finally:
        walk.pop()
    if not defaults_key:
        return (types.FunctionType, fn.__code__, tuple(cells)), has_tensor, has_fragment
    return (
        (types.FunctionType, fn.__code__, tuple(cells), defaults_key),
        has_tensor,
        has_fragment,
    )


def _function_defaults_fast_dispatch_key(
    fn: types.FunctionType,
) -> tuple[Hashable, bool] | None:
    """Default keys and fragment presence, or None for an unsupported default."""
    defaults = fn.__defaults__ or ()
    kwdefaults = fn.__kwdefaults__ or {}
    if not defaults and not kwdefaults:
        return (), False
    positional: list[Hashable] = []
    has_fragment = False
    for value in defaults:
        nested = _nested_fast_dispatch_key(value, specialize_numeric=True)
        if nested is None:
            return None
        positional.append(nested[0])
        has_fragment = has_fragment or nested[2]
    keyword: list[tuple[str, Hashable]] = []
    for name, value in kwdefaults.items():
        nested = _nested_fast_dispatch_key(value, specialize_numeric=True)
        if nested is None:
            return None
        keyword.append((name, nested[0]))
        has_fragment = has_fragment or nested[2]
    keyword.sort()
    return (tuple(positional), tuple(keyword)), has_fragment


_TensorMetadataPathStep = (
    tuple[Literal["sequence"], type[object], int]
    | tuple[Literal["mapping"], type[object], type[object], Hashable]
    | tuple[Literal["dataclass"], type[object], str]
    | tuple[Literal["closure"], int]
    | tuple[Literal["defaults", "kwdefaults"]]
)


_untyped_storage = torch._C.TensorBase.__dict__["untyped_storage"]


def _mapping_metadata_sort_key(key: object) -> tuple[str, str, str]:
    key_type = type(key)
    return key_type.__module__, key_type.__qualname__, repr(key)


def _walk_input_tensors(
    value: object,
    path: tuple[_TensorMetadataPathStep, ...] = (),
) -> Generator[tuple[tuple[_TensorMetadataPathStep, ...], torch.Tensor], None, None]:
    """Yield input tensors with deterministic structural roles."""
    if isinstance(value, torch.Tensor):
        yield path, value
        return
    if isinstance(value, ConstExpr):
        return
    container_type = type(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _walk_input_tensors(
                getattr(value, field.name),
                (*path, ("dataclass", container_type, field.name)),
            )
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _walk_input_tensors(
                item,
                (*path, ("sequence", container_type, index)),
            )
    elif isinstance(value, dict):
        for key, item in sorted(
            value.items(),
            key=lambda entry: _mapping_metadata_sort_key(entry[0]),
        ):
            yield from _walk_input_tensors(
                item,
                (
                    *path,
                    ("mapping", container_type, type(key), cast("Hashable", key)),
                ),
            )


def _exact_tensor_metadata(
    path: tuple[_TensorMetadataPathStep, ...], tensor: torch.Tensor
) -> Hashable:
    """The exact sizes and strides of ``tensor`` under its role ``path``,
    with None for the one that the tensor does not answer for.

    The walk of a call's arguments reaches tensors that nothing else in a
    bind reads.  No trace converts or types a field beside the ``fn`` of an
    argument that the trace takes by that function
    (``CompileEnvironment.to_fake``), or a field of a callable argument of
    a constexpr parameter (``TypeInfo.from_example``), and the key of a
    dynamic-shape bind only needs strides for a strided view's index
    width (``_dynamic_tensor_key``).  Such a tensor need not answer: a sparse CSR
    tensor raises when it is asked for its strides, a nested tensor when it
    is asked for its sizes, and a tensor of the caller's own class raises
    what its class raises.  So this read raises nothing, and a bind that
    reads no fact of such a tensor is not refused for it here.

    A tensor that a trace converts has answered: for its sizes to the key,
    and for its strides, where its layout has strides, to the conversion
    (``describe_tensor`` in ``torch._subclasses.meta_utils``).  So a None
    stands for nothing that code depends on, and it equals the sizes or
    the strides of no tensor that answers.
    """
    try:
        sizes = _hashable_dims(tensor.size())
    except Exception:
        sizes = None
    try:
        strides = _hashable_dims(tensor.stride())
    except Exception:
        strides = None
    return path, sizes, strides


def _walk_input_and_closure_tensors(
    value: object,
    path: tuple[_TensorMetadataPathStep, ...] = (),
    inside: tuple[object, ...] = (),
    *,
    check: Literal["argument", "constexpr"] | None = None,
) -> Generator[tuple[tuple[_TensorMetadataPathStep, ...], torch.Tensor], None, None]:
    """``_walk_input_tensors``, with the same roles, and the tensors that a
    function argument captures among them, by the index of their cell: the
    trace lifts the cells of such a function as inputs of the kernel
    (``lift_closures``), and ``_function_key`` keys them like arguments.
    (To the alias partition and to the device lookup a function is flat.)
    A Helion API function is flat here as well (``is_api_func_itself``):
    the trace takes it as it is and lifts none of its cells
    (``CompileEnvironment.to_fake``), which are its decorator's and hold
    the function itself.

    ``inside`` is empty until the walk enters a function, and then holds
    that function and what the walk is inside in its cells.  None of them
    is entered again from inside itself: a function that calls itself
    captures itself, and a cell can hold a list that holds itself.
    (Outside a function nothing is tracked, as in ``_walk_input_tensors``,
    which does not return from an argument that holds itself either.)

    Unless only checking identity or native layout (check),
    a tensor in a cell is left out where it could answer for its sizes
    or strides with code of the caller's (``_captured_tensor_is_plain``;
    KNOWN_GAPS.md,
    exact-metadata-does-not-ask-a-captured-tensor-through-caller-code).
    """
    if isinstance(value, torch.Tensor):
        if not inside or check is not None or _captured_tensor_is_plain(value):
            yield path, value
        return
    if isinstance(value, ConstExpr):
        return
    if inside:
        for entered in inside:
            if entered is value:
                return
        inside = (*inside, value)
    container_type = type(value)
    if check == "constexpr" and inside and isinstance(value, types.MappingProxyType):
        # A proxy delegates even .items() to the underlying mapping.
        # This identity-keyed argument never invoked that code.
        return
    if check == "constexpr" and inside and not isinstance(value, types.FunctionType):
        # An identity-keyed function's defaults and cells can contain
        # holders whose iterators run caller code. Inspect storage only.
        for index, item in enumerate(_container_items(value)):
            yield from _walk_input_and_closure_tensors(
                item, (*path, ("sequence", container_type, index)), inside, check=check
            )
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _walk_input_and_closure_tensors(
                getattr(value, field.name),
                (*path, ("dataclass", container_type, field.name)),
                inside,
                check=check,
            )
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _walk_input_and_closure_tensors(
                item,
                (*path, ("sequence", container_type, index)),
                inside,
                check=check,
            )
    elif isinstance(value, dict):
        for key, item in sorted(
            value.items(),
            key=lambda entry: _mapping_metadata_sort_key(entry[0]),
        ):
            yield from _walk_input_and_closure_tensors(
                item,
                (
                    *path,
                    ("mapping", container_type, type(key), cast("Hashable", key)),
                ),
                inside,
                check=check,
            )
    elif container_type is types.FunctionType and not is_api_func_itself(value):
        inside = inside or (value,)
        for index, cell in enumerate(
            cast("types.FunctionType", value).__closure__ or ()
        ):
            filled, contents = _read_cell(cell)
            if filled:
                yield from _walk_input_and_closure_tensors(
                    contents,
                    (*path, ("closure", index)),
                    inside,
                    check=check,
                )
        if check == "constexpr":
            # For ordinary functions _constant_key already checks tensors
            # in defaults, without invoking a holder's custom iterator.
            # A constexpr function keys by identity and skips that walk.
            fn = cast("types.FunctionType", value)
            if fn.__defaults__:
                yield from _walk_input_and_closure_tensors(
                    fn.__defaults__,
                    (*path, ("defaults",)),
                    inside,
                    check=check,
                )
            if fn.__kwdefaults__:
                yield from _walk_input_and_closure_tensors(
                    fn.__kwdefaults__,
                    (*path, ("kwdefaults",)),
                    inside,
                    check=check,
                )


def _input_tensor_metadata(
    values: Sequence[object], constexpr_params: frozenset[int] = frozenset()
) -> tuple[Hashable, ...]:
    """Return exact tensor metadata keyed by deterministic structural roles:
    of every tensor whose sizes and strides the trace takes from the
    arguments ``values`` of a call, those in the closure of a function
    argument included.

    ``constexpr_params`` are the positions of the parameters that are
    annotated ``hl.constexpr`` (``Kernel._constexpr_params``).  The trace
    takes the argument of such a parameter as it is and lifts no cell of a
    function in it (``BoundKernel.__init__``), so those cells hold no
    input, and its key holds that function by its identity, whatever is
    in them.  Such an argument is walked as ``_walk_input_tensors`` walks
    it, to which a function is flat.

    A tensor in a cell of another function argument, which has a closure
    step in its path, is read by ``_captured_tensor_metadata``, and every
    other tensor by ``_exact_tensor_metadata``.
    """
    sequence_type = type(values)
    return tuple(
        _captured_tensor_metadata(path, tensor)
        if len(path) > 1 and any(step[0] == "closure" for step in path)
        else _exact_tensor_metadata(path, tensor)
        for index, value in enumerate(values)
        for path, tensor in (
            _walk_input_tensors
            if index in constexpr_params
            else _walk_input_and_closure_tensors
        )(value, (("sequence", sequence_type, index),))
    )


# The readers of a captured tensor (``_captured_tensor_metadata``), from the
# ``__dict__`` of the C base class of ``torch.Tensor``.  That class cannot be
# assigned to, where ``torch.Tensor.stride`` is whatever the caller has
# assigned to ``torch.Tensor``, also before this module was imported.
_tensor_dim = torch._C.TensorBase.__dict__["dim"]
_tensor_size = torch._C.TensorBase.__dict__["size"]
_tensor_stride = torch._C.TensorBase.__dict__["stride"]
_tensor_itemsize = torch._C.TensorBase.__dict__["element_size"]
_tensor_storage_offset = torch._C.TensorBase.__dict__["storage_offset"]
_tensor_layout = torch._C.TensorBase.__dict__["layout"].__get__
_tensor_dtype = torch._C.TensorBase.__dict__["dtype"].__get__
_tensor_data = torch._C.TensorBase.__dict__["data"].__get__
_dispatch_keys = torch._C._dispatch_keys
_PYTHON_DISPATCH_KEY = torch._C.DispatchKey.Python


def _physical_layout(tensor: torch.Tensor) -> Hashable:
    """Check for mutations without invoking another layout reader.

    The key and the trace both need the subclass's own answers. Use native
    metadata only to check whether those answers need refreshing. Even
    TensorBase.size can call __torch_dispatch__ on a wrapper. In that
    case take a temporary, read-only alias of the physical tensor with
    Python dispatch disabled. This also works for inference tensors,
    which have no version counter.
    """
    with torch._C.DisableTorchFunction():
        if _dispatch_keys(tensor).has(_PYTHON_DISPATCH_KEY):
            with torch._C._DisableTorchDispatch():
                try:
                    tensor = _tensor_data(tensor)
                except RuntimeError:
                    return None
                if _dispatch_keys(tensor).has(_PYTHON_DISPATCH_KEY):
                    return None
        # set_ can change which inputs overlap without changing any
        # sizes or strides. Keep the storage alive only for this check,
        # never as part of the specialization key.
        storage = offset = None
        if torch._C._has_storage(tensor):
            storage = _untyped_storage(tensor)
            offset = _hashable_dim(_tensor_storage_offset(tensor))
        return (
            _tensor_dtype(tensor),
            _captured_tensor_metadata((), tensor),
            storage,
            offset,
        )


def _captured_tensor_is_plain(tensor: torch.Tensor) -> bool:
    """Whether ``tensor``, in a cell of a function argument, answers for
    its sizes and strides with the code of ``torch.Tensor`` alone: its
    class is ``torch.Tensor`` or ``nn.Parameter`` itself, by identity
    (``exact_tensor``), it holds no ``size`` and no ``stride`` of its
    own, which an assignment to the tensor would put before the method,
    and it is not marked for Python dispatch.  A tensor of another class
    can answer through its ``__torch_function__``, its
    ``__torch_dispatch__`` or a method of its own.  So can one that was
    made of a class with a ``__torch_dispatch__`` and strides or a layout
    of its own and then assigned the class ``torch.Tensor``: it keeps the
    dispatch key, and asked for its strides it calls a torch dispatch mode
    of the caller's, or raises where there is none.  The trace takes what
    such code reports, and the exact metadata cannot ask it
    (``_captured_tensor_metadata``).  (What the caller assigns to the
    class ``torch.Tensor`` or ``nn.Parameter`` itself is not told apart
    here.  The reading looks none of it up, and the trace does:
    KNOWN_GAPS.md,
    exact-metadata-does-not-ask-a-captured-tensor-through-caller-code.)"""
    return (
        exact_tensor(tensor)
        and _holds_none_of_its_own(tensor, "size")
        and _holds_none_of_its_own(tensor, "stride")
        and not _dispatch_keys(tensor).has(_PYTHON_DISPATCH_KEY)
    )


def _captured_tensor_metadata(
    path: tuple[_TensorMetadataPathStep, ...], tensor: torch.Tensor
) -> Hashable:
    """The exact metadata of a tensor in a cell of a function argument,
    which ``_captured_tensor_is_plain`` holds.

    The key of such an argument takes every tensor that has sizes, and
    with dynamic shapes it asks a captured tensor for its sizes and never
    for its strides or its layout (``_dynamic_tensor_key``).  So this
    reading must run no additional code of the caller's. A stride
    override could mutate an argument after the base key was read. A torch
    function mode of the caller's would see what the tensor is asked, so
    torch functions are disabled while it is, and the sizes, the strides
    and the layout are asked of the C base class of ``torch.Tensor``, by
    the methods and the descriptor in its own ``__dict__``
    (``torch._C.TensorBase``, which cannot be assigned to).  A lookup on
    the tensor or on ``torch.Tensor`` would find what the caller has
    assigned to the class ``torch.Tensor`` or ``nn.Parameter``, before
    this module was imported or since: a ``stride``, a ``layout``
    property.  (A torch dispatch mode is asked for them by a
    tensor that is marked for Python dispatch alone, which
    ``_captured_tensor_is_plain`` leaves out.)  And the strides are None
    for a layout that has none: a sparse CSR tensor raises when it is
    asked for them.

    The reading raises nothing, as ``_exact_tensor_metadata`` raises
    nothing: None stands for the sizes or the strides that the tensor does
    not give it.  The key took the sizes through the torch function modes
    of the caller's, which this reading does not ask, so a nested tensor
    whose sizes such a mode answered has none to give here; and the trace
    of a function that is never called lifts no cell of it.
    """
    with torch._C.DisableTorchFunction():
        try:
            sizes = _hashable_dims(_tensor_size(tensor))
        except Exception:
            sizes = None
        try:
            strides = (
                _hashable_dims(_tensor_stride(tensor))
                if _tensor_layout(tensor) is torch.strided
                else None
            )
        except Exception:
            strides = None
        return path, sizes, strides


def _input_tensor_layouts(values: Sequence[object]) -> tuple[Hashable, ...]:
    """Each input tensor's dtype, device, sizes and strides: what host code
    can change in place behind a launch, also where the key that selects the
    binding does not hold it (a dynamic extent inside its size class).  The
    walk reaches tensors that need not answer: a nested tensor has no sizes,
    a sparse CSR one no strides, and a tensor of the caller's own class
    raises what its class raises, for its dtype and device too
    (``_exact_tensor_metadata``).  Taken ahead of a launch, this raises for
    none of them and holds None for what a tensor does not answer."""
    layouts: list[Hashable] = []
    for path, tensor in _walk_input_tensors(values):
        try:
            kind: Hashable = (tensor.dtype, tensor.device)
        except Exception:
            kind = None
        layouts.append((kind, _exact_tensor_metadata(path, tensor)))
    return tuple(layouts)


def _input_tensors_laid_out_as(
    values: Sequence[object], layouts: tuple[Hashable, ...]
) -> bool:
    """Whether ``values``' tensors have ``layouts``
    (``_input_tensor_layouts``). Asked behind a launch, where nothing may
    fail: arguments that can no longer be read are not as they were."""
    try:
        return _input_tensor_layouts(values) == layouts
    except Exception:
        return False


def _shared_global_layout(value: object) -> Hashable:
    """Read a global sharing a cell's symbols without running layout overrides."""
    if not (
        isinstance(value, torch.Tensor)
        and _captured_tensor_is_plain(value)
        and _holds_none_of_its_own(value, "storage_offset")
    ):
        return None
    with torch._C.DisableTorchFunction():
        if _tensor_layout(value) is not torch.strided:
            return None
        return (
            _tensor_dtype(value),
            _native_device(value),
            _captured_tensor_metadata((), value),
            _tensor_storage_offset(value),
        )


def _input_tensor_aliases(
    values: Sequence[object], *, by_storage: bool = False
) -> tuple[Hashable, ...] | None:
    """Return a canonical key only when tensor arguments alias
    (``_tensor_aliases``)."""
    # Eager dispatch normally receives a flat argument list. Only structured
    # inputs need the deterministic recursive walk and its metadata paths.
    tensors: list[torch.Tensor] = []
    for value in values:
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif isinstance(value, ConstExpr):
            continue
        elif isinstance(value, (tuple, list, dict)) or (
            dataclasses.is_dataclass(value) and not isinstance(value, type)
        ):
            tensors = [tensor for _path, tensor in _walk_input_tensors(values)]
            break
    return _tensor_aliases(tensors, by_storage=by_storage)


def _input_fragment_aliases(values: Sequence[object]) -> tuple[int, ...] | None:
    """Keep observable fragment identity relationships beside their domain keys.

    Fresh declarations may share a binding only if their alias partition also
    agrees. In particular, BooleanFragment uses identity equality, so (f, f)
    and two distinct declarations can generate different code.

    Every path to a fragment is an occurrence of it. Once the walk has
    entered many holders again it keeps a memo (``_WalkMemo``): a holder
    that holds no fragment by any path is then walked once, however many
    paths reach it.
    """
    fragments: list[object] = []
    plain = shared = _PLAIN_WALK_HOLDERS
    entered: set[int] = set()
    memo: _WalkMemo | None = None

    pending: list[tuple[object, frozenset[int]]] = [
        (value, frozenset()) for value in reversed(values)
    ]
    while pending:
        value, ancestors = pending.pop()
        if memo is not None and ancestors is _WALKED:
            memo.leave(value, len(fragments))
            continue
        kind = type(value)
        if kind in _BUILTIN_TUNABLE_FRAGMENTS:
            if (
                _plain_builtin_fragment_key(cast("ConfigSpecFragment", value))
                is not None
            ):
                fragments.append(value)
            continue
        if isinstance(value, ConstExpr):
            pending.append((value.value, ancestors))
            continue
        is_dataclass = dataclasses.is_dataclass(value) and not isinstance(value, type)
        is_namedtuple = isinstance(value, tuple) and hasattr(kind, "__match_args__")
        if (
            kind not in (tuple, list, dict, frozenset, types.FunctionType)
            and not is_dataclass
            and not is_namedtuple
        ):
            continue
        identity = id(value)
        if identity in ancestors:
            if memo is not None:
                memo.came_back(identity)
            continue
        if memo is not None and identity in memo.without:
            continue
        ancestors = ancestors | {identity}
        if is_dataclass:
            # pyrefly: ignore [bad-argument-type]
            children = [getattr(value, f.name) for f in dataclasses.fields(value)]
        elif is_namedtuple:
            # Match the named fields traversed by specialization_key.
            # pyrefly: ignore [missing-attribute]
            children = [getattr(value, name) for name in kind.__match_args__]
        elif kind is dict:
            mapping = cast("dict[object, object]", value)
            children = [mapping[key] for key in sorted(mapping, key=repr)]
        elif kind is frozenset:
            # Ordering equal-domain members arbitrarily can cause an extra
            # cache miss, but retaining every occurrence never merges distinct
            # alias graphs. No process-specific identity enters the key.
            children = sorted(
                cast("frozenset[object]", value),
                key=lambda item: repr(_constexpr_key(item)),
            )
        elif kind is types.FunctionType:
            function = cast("types.FunctionType", value)
            children = [
                *(
                    contents
                    for cell in function.__closure__ or ()
                    for filled, contents in (_read_cell(cell),)
                    if filled
                ),
                *(function.__defaults__ or ()),
                function.__kwdefaults__ or {},
            ]
        else:
            children = cast("Sequence[object]", value)
        if not children:
            continue
        if memo is None:
            if plain:
                plain -= 1
            elif identity not in entered:
                entered.add(identity)
            elif shared:
                shared -= 1
            else:
                memo = _WalkMemo()
        if memo is not None:
            pending.append(memo.enter(value, len(ancestors), len(fragments)))
        pending.extend((child, ancestors) for child in reversed(children))
    if len(fragments) < 2:
        return None
    unique: list[object] = []
    partition: list[int] = []
    for fragment in fragments:
        for index, previous in enumerate(unique):
            if fragment is previous:
                partition.append(index)
                break
        else:
            partition.append(len(unique))
            unique.append(fragment)
    return tuple(partition)


# A view's bytes: per dimension, largest stride first, its size and stride
# in bytes, and its element size.
_ByteLayout = tuple[tuple[tuple[int, int], ...], int]


def _bytes_meet(offset: int, first: _ByteLayout, second: _ByteLayout) -> bool:
    """Whether two views of one storage may share a byte, ``second`` starting
    ``offset`` bytes after ``first``.  Where their outer dimensions step by
    one stride and each step's row is narrower than it, only the rows whose
    spans meet are compared, dimension by dimension, so the column slices of
    ``qkv.split(..., dim=-1)`` are apart."""
    (first_dims, first_item), (second_dims, second_item) = first, second
    first_width = first_item + sum((n - 1) * stride for n, stride in first_dims)
    second_width = second_item + sum((n - 1) * stride for n, stride in second_dims)
    if offset >= first_width or offset + second_width <= 0:
        return False
    if first_dims and first_dims[0][0] == 1:
        return _bytes_meet(offset, (first_dims[1:], first_item), second)
    if second_dims and second_dims[0][0] == 1:
        return _bytes_meet(offset, first, (second_dims[1:], second_item))
    if not first_dims or not second_dims or first_dims[0][1] != second_dims[0][1]:
        return True
    (first_rows, row), (second_rows, _) = first_dims[0], second_dims[0]
    first_row = first_width - (first_rows - 1) * row
    second_row = second_width - (second_rows - 1) * row
    if row <= 0 or first_row > row or second_row > row:
        return True
    # Row ``i`` of ``first`` against row ``i - k`` of ``second``.
    low = max(1 - second_rows, (offset - first_row) // row + 1)
    high = min(first_rows - 1, -(-(offset + second_row) // row) - 1)
    return any(
        _bytes_meet(
            offset - k * row,
            (first_dims[1:], first_item),
            (second_dims[1:], second_item),
        )
        for k in range(low, high + 1)
    )


def _byte_layout(tensor: torch.Tensor) -> _ByteLayout:
    # The bytes a view covers do not depend on the order of its dimensions.
    item = _tensor_itemsize(tensor)
    dims = sorted(
        zip(_tensor_size(tensor), _tensor_stride(tensor), strict=True),
        key=lambda dim: -dim[1],
    )
    return tuple((size, stride * item) for size, stride in dims), item


def _identity_only(tensor: torch.Tensor) -> bool:
    # Reading storage_offset can dispatch to a wrapper with no underlying
    # data. Real meta tensors do have a storage-relative layout.
    return is_fake(tensor) or (
        not exact_tensor(tensor)
        and not has_storage_bytes(tensor)
        and _dispatch_keys(tensor).has(_PYTHON_DISPATCH_KEY)
    )


def _byte_width(tensor: torch.Tensor) -> int:
    """From the first byte of a view through the last, including gaps."""
    if torch._C.TensorBase.__dict__["is_contiguous"](tensor):
        return _TENSOR_NUMEL(tensor) * _tensor_itemsize(tensor)
    dims, item = _byte_layout(tensor)
    return (_TENSOR_NUMEL(tensor) != 0) * (item + sum((n - 1) * s for n, s in dims))


def _overlap_classes(
    tensors: Sequence[torch.Tensor],
    layout: tuple[tuple[int, int], ...],
    identity: tuple[int, ...] | None,
) -> list[int]:
    """The overlap class of each eager tensor: tensors that may share a byte
    (``_bytes_meet``), directly or through others, share one."""
    spans = [
        (group, start, 0 if _identity_only(tensor) else _byte_width(tensor))
        for (group, start), tensor in zip(layout, tensors, strict=True)
    ]
    classes = list(identity or range(len(tensors)))
    for i, (storage, start, width) in enumerate(spans):
        for j, (other_storage, other_start, other_width) in enumerate(spans[:i]):
            if (
                other_storage == storage
                and width > 0
                and other_width > 0
                and start < other_start + other_width
                and other_start < start + width
                and _bytes_meet(
                    start - other_start,
                    _byte_layout(tensors[j]),
                    _byte_layout(tensors[i]),
                )
            ):
                old, new = classes[i], classes[j]
                classes = [new if c == old else c for c in classes]
    return classes


# Overlap partitions by everything they depend on: the identity partition,
# which tensors share an allocation at which byte offsets, and the sizes, strides and
# element sizes.  Cleared when full.
_OVERLAP_PARTITIONS: dict[Hashable, tuple[Hashable, ...] | None] = {}
_OVERLAP_PARTITIONS_LIMIT = 1024


def _overlap_aliases(tensors: Sequence[torch.Tensor]) -> tuple[Hashable, ...] | None:
    """Canonical partition of eager ``tensors`` by runtime overlap; None when
    none overlap.

    Each tensor maps to its (overlap class, tensor class) pair, so a view of
    another argument's elements keys apart from distinct tensors and from
    the same tensor passed twice.  Where tensors overlap only by identity,
    the key is the identity partition (``_tensor_aliases``); disjoint slices
    of one storage key as distinct tensors.
    """
    if len(tensors) < 2:
        return None
    # The common case: disjoint live allocations, including disjoint
    # external buffers. Compare spans before building a canonical key.
    spans = []
    for tensor in tensors:
        if not has_storage_bytes(tensor):
            # The other inputs can still alias. Use the ordinary
            # partition with independent identities for the fakes.
            break
        storage = _untyped_storage(tensor)
        spans.append((storage.data_ptr(), storage.nbytes()))
    else:
        if _disjoint(spans):
            return None
    locations = _storage_layout(tensors)
    regions = 1 + max(group for group, _ in locations)
    if regions == len(tensors):
        return None
    identity = cast("tuple[int, ...] | None", _tensor_aliases(tensors))
    if identity is not None and max(identity) + 1 == regions:
        return identity
    layout = (
        identity,
        locations,
        tuple(
            None
            if _identity_only(tensor)
            else (
                _tensor_size(tensor),
                _tensor_stride(tensor),
                _tensor_itemsize(tensor),
            )
            for tensor in tensors
        ),
    )
    try:
        return _OVERLAP_PARTITIONS[layout]
    except KeyError:
        pass
    first: dict[int, int] = {}
    aliases = tuple(
        (first.setdefault(overlap, len(first)), index)
        for overlap, index in zip(
            _overlap_classes(tensors, locations, identity),
            identity or range(len(tensors)),
            strict=True,
        )
    )
    distinct = all(overlap == index for overlap, index in aliases)
    partition = identity if distinct else aliases
    if len(_OVERLAP_PARTITIONS) >= _OVERLAP_PARTITIONS_LIMIT:
        _OVERLAP_PARTITIONS.clear()
    _OVERLAP_PARTITIONS[layout] = partition
    return partition


def _input_storage_aliases(
    args: Sequence[object], fake_args: Sequence[object]
) -> dict[int, int]:
    """The fake storage id of each tensor argument that overlaps an earlier
    one, mapped to the earliest one's
    (``CompileEnvironment.input_storage_aliases``), from the partition the
    cache key holds (``_overlap_aliases``)."""
    partition = _input_tensor_aliases(args, by_storage=True)
    if partition is None:
        return {}
    fakes: list[torch.Tensor | None] = []
    for arg, fake_arg in zip(args, fake_args, strict=True):
        # ``to_fake`` keeps each container's type, so a tensor's path names
        # its fake.  An argument it lifts to a function (an object with an
        # ``fn`` attribute) has none: its tensors merge with nothing.
        fake_paths = dict(_walk_input_tensors(fake_arg))
        fakes.extend(fake_paths.get(path) for path, _tensor in _walk_input_tensors(arg))
    first: dict[Hashable, int] = {}
    aliases: dict[int, int] = {}
    for entry, fake in zip(partition, fakes, strict=True):
        if fake is None:
            continue
        # An overlapping view's entry is (overlap class, tensor class).
        overlap = entry[0] if isinstance(entry, tuple) else entry
        storage = id(fake.untyped_storage())
        canonical = first.setdefault(overlap, storage)
        if canonical != storage:
            aliases[storage] = canonical
    return aliases


def _tensor_aliases(
    tensors: Sequence[torch.Tensor], *, by_storage: bool = False
) -> tuple[Hashable, ...] | None:
    """Canonical alias partition of ``tensors``; None when all are distinct.

    By tensor identity, or ``by_storage`` by runtime overlap
    (``_overlap_aliases``) for a kernel whose barrier walks order overlapping
    arguments (``Backend.orders_overlapping_inputs``).  Dynamo traces each
    ``untyped_storage()`` as a fresh value, so while it traces, the overlap
    partition falls back to identity.
    """
    if by_storage and not torch.compiler.is_compiling():
        return _overlap_aliases(tensors)
    if len(tensors) < 2:
        return None
    # Identity comparisons only: ``id()`` fires an audit event per call once
    # any audit hook is installed (importing inductor installs one).  The
    # common all-distinct case returns before building the partition.
    unique_tensors: list[torch.Tensor] = []
    for tensor in tensors:
        for previous_tensor in unique_tensors:
            if tensor is previous_tensor:
                break
        else:
            unique_tensors.append(tensor)
            continue
        break
    else:
        return None
    aliases: list[int] = []
    unique_tensors = []
    for tensor in tensors:
        for index, previous_tensor in enumerate(unique_tensors):
            if tensor is previous_tensor:
                aliases.append(index)
                break
        else:
            aliases.append(len(unique_tensors))
            unique_tensors.append(tensor)
    return tuple(aliases)


@dataclasses.dataclass(frozen=True)
class _CompilerSeedSpecializationExtractor:
    fact: CompilerHeuristicSpecializationFact
    reserved_sms: int
    # The positions of the kernel's ``hl.constexpr`` parameters, whose
    # arguments the exact metadata reads without their closures
    # (``_input_tensor_metadata``): the same for every binding of a kernel.
    constexpr_params: frozenset[int] = frozenset()

    def for_device(self, device: torch.device) -> Hashable:
        from . import get_num_sm
        from .settings import is_pallas_interpret

        if device.type == "cpu" and not is_pallas_interpret():
            # CPU tensors bound on a GPU backend (e.g. type-propagation debug
            # binds) have no SM count and can never launch; any stable key
            # keeps the specialization cache coherent.
            return self.fact, 0
        if self.fact == "device_num_sm":
            num_sm = get_num_sm
        else:
            assert self.fact == "config_num_sm"
            num_sm = functools.partial(get_num_sm, reserved_sms=self.reserved_sms)
        if device.type != "meta":
            return self.fact, num_sm(device)
        # A meta tensor cannot launch either, but a target model may answer
        # for it (``get_num_sm`` patched or overridden), and the seeds then
        # follow that count.  Without one the count is unknown, and the key
        # is the one a CPU tensor gets.
        try:
            return self.fact, num_sm(device)
        except (AssertionError, NotImplementedError):
            return self.fact, 0

    def __call__(self, values: Sequence[object]) -> Hashable:
        if self.fact == "input_tensor_metadata":
            return self.fact, _input_tensor_metadata(values, self.constexpr_params)

        device = _canonicalize_argument_device(_find_device(tuple(values)))
        return self.for_device(device)


def _compiler_seed_specialization_extractors(
    facts: frozenset[CompilerHeuristicSpecializationFact],
    reserved_sms: int,
    *,
    static_shapes: bool,
    constexpr_params: frozenset[int],
) -> tuple[_CompilerSeedSpecializationExtractor, ...]:
    if static_shapes:
        facts = frozenset(fact for fact in facts if fact != "input_tensor_metadata")
    return tuple(
        _CompilerSeedSpecializationExtractor(fact, reserved_sms, constexpr_params)
        for fact in sorted(facts)
    )


# Marks the extras of a key that names them (``Kernel._extra_result_namer``).
_NAMED_EXTRAS = "named extras"

# (slot index, extractor) pairs of an extras tuple re-evaluated on every call.
_PerCallSlots = tuple[tuple[int, Callable[[Sequence[object]], Hashable]], ...]


class _SpecializationAlias:
    """An omitted-default signature backed by a normalized signature.

    Only of defaults that give the normalized signature the same part in
    every call (``_default_key_is_fixed``): a call that leaves another
    kind out has no signature of its own (``Kernel._keyed_default_args``).
    Of a function among them, that part is its code object, and the alias
    is of the code object that the function had when it was made
    (``Kernel._default_codes``). If the custom keys disagree, a function
    default still needs a record for renewal. Such a record has no
    canonical signature and never serves as an extractor or a dispatch
    target.
    """

    __slots__ = (
        "schemas",
        "canonical_signature",
        "trailing_defaults",
        "per_call_cache",
    )

    def __init__(
        self,
        schemas: dict[Hashable, list[Callable[[Sequence[object]], Hashable]]],
        canonical_signature: tuple[Hashable, ...] | None,
        trailing_defaults: tuple[object, ...],
    ) -> None:
        self.schemas = schemas
        self.canonical_signature = canonical_signature
        self.trailing_defaults = trailing_defaults
        # The canonical list ``_specialization_alias_per_call`` last split and
        # its result: published lists are replaced, never mutated.
        self.per_call_cache: (
            tuple[
                list[Callable[[Sequence[object]], Hashable]] | None,
                _PerCallSlots | None,
            ]
            | None
        ) = None

    def __call__(self, values: Sequence[object]) -> Hashable:
        normalized = (*values, *self.trailing_defaults)
        return tuple(
            extractor(normalized)
            for extractor in self.schemas[self.canonical_signature]
        )


@dataclasses.dataclass(frozen=True)
class PreparedMetadataSpecializationExtractor:
    """Specialization read from input tensor metadata.

    Exact argument metadata can omit a storage offset or a tensor a
    callable record selects through its closure (``_implied_by_exact_metadata``).
    """

    extractor: Callable[[Sequence[object]], Hashable]
    per_call: bool = False

    def __call__(self, args: Sequence[object]) -> Hashable:
        return self.extractor(args)


@dataclasses.dataclass(frozen=True, eq=False)
class _TensorDescriptorAlignmentExtractor:
    """Whether a host-descriptor tensor's base pointer meets its alignment
    guard (``alignment`` bytes) on the input ``source``.  Prepared metadata
    guards do not cover base pointers, so this runs on every call."""

    extract_tensor: Callable[[Sequence[object]], Hashable]
    requires_zero_storage_offset: bool
    source: Source
    alignment: int = DESCRIPTOR_BASE_ALIGNMENT

    def __call__(self, args: Sequence[object]) -> Hashable:
        tensor = self.extract_tensor(args)
        tensor_type = type(tensor)
        if tensor_type is torch.Tensor or tensor_type is torch.nn.Parameter:
            # ``_concrete_tensor_satisfies_alignment_guard`` for a concrete
            # tensor, inline: this runs on every dispatch.
            tensor = cast("torch.Tensor", tensor)
            return tensor.data_ptr() % self.alignment == 0 and (
                not self.requires_zero_storage_offset or tensor.storage_offset() == 0
            )
        return _concrete_tensor_satisfies_alignment_guard(
            tensor, self.requires_zero_storage_offset, self.alignment
        )


@dataclasses.dataclass(frozen=True, eq=False)
class _StorageBaseAlignmentExtractor:
    """Whether the storage base of the input ``source`` is ``alignment``-byte
    aligned (``STORAGE_BASE_ALIGNMENT``).  Runs on every call."""

    extract_tensor: Callable[[Sequence[object]], Hashable]
    source: Source
    alignment: int = DESCRIPTOR_BASE_ALIGNMENT

    def __call__(self, args: Sequence[object]) -> Hashable:
        tensor = self.extract_tensor(args)
        tensor_type = type(tensor)
        if tensor_type is torch.Tensor or tensor_type is torch.nn.Parameter:
            storage = cast("torch.Tensor", tensor).untyped_storage()
            return storage.data_ptr() % self.alignment == 0
        return _concrete_tensor_satisfies_alignment_guard(
            tensor, STORAGE_BASE_ALIGNMENT, self.alignment
        )


@dataclasses.dataclass(frozen=True)
class _HostModesTrustedExtractor:
    """Whether the active torch modes run no Python of their own inside host
    torch calls (``host_modes_trusted``), which decides whether a binding
    knows a host torch.ops call.  Modes change between calls with the same
    arguments, so this runs on every call."""

    def __call__(self, args: Sequence[object]) -> Hashable:
        if torch.compiler.is_dynamo_compiling():
            # Dynamo tracks function modes symbolically and runs a frame under
            # a dispatch mode eagerly (where the full check applies).
            return function_modes_trusted()
        return host_modes_trusted()


def _needs_closure_replay(env: CompileEnvironment, source: Source) -> bool:
    """Check every cell owner, including cells holding containers or functions."""
    while isinstance(source, (AttrSource, GetItemSource)):
        if (
            isinstance(source, AttrSource)
            and source.member == "__closure__"
            and source.base not in env.pinned_closure_owners
        ):
            return True
        source = source.base
    return False


def _implied_by_exact_metadata(
    extractor: Callable[[Sequence[object]], Hashable],
) -> bool:
    """Whether exact argument metadata implies ``extractor``'s result.

    Both the fast-key prefix and the prepared argument guard
    (``_make_prepared_arg_guard``) pin each tensor's exact
    dtype/shape/stride/device but not its storage offset (symbolic in a
    dynamic-shape compile), so a guard fact over a storage-offset symbol is
    evaluated on every call like pointer alignment and scalar values.
    """
    if (
        not isinstance(extractor, PreparedMetadataSpecializationExtractor)
        or extractor.per_call
    ):
        return False
    inner = extractor.extractor
    return not (
        isinstance(inner, _GuardedInputFact)
        and any(
            source.prop == TensorProperty.STORAGE_OFFSET
            for _symbol, source in inner.sources
        )
    )


# Omitted defaults an alias can look through: immutable, so the canonical
# extractors exact metadata implies read nothing a later call can change.
_IMMUTABLE_DEFAULT_TYPES: tuple[type[object], ...] = (
    int,
    float,
    bool,
    str,
    type(None),
    torch.dtype,
    torch.device,
)


def _holds_some(held: object, kind: type[object]) -> bool:
    """Whether ``held``, the ``__closure__``, the ``__defaults__`` or the
    ``__kwdefaults__`` of a function, holds something.  None holds nothing,
    and neither does an empty ``kind`` (a tuple, a dict).  One of a subclass
    of ``kind`` is taken to hold something: its length and its truth are its
    class's to answer (``_default_key_is_fixed``)."""
    return held is not None and (type(held) is not kind or bool(held))


def _marked_api_function(function: types.FunctionType) -> bool:
    """``is_api_func_itself`` of a function among a kernel's defaults, asked
    without code of the caller's (``_default_key_is_fixed``).  The mark is an
    entry of the function's ``__dict__``, and a lookup there hashes and
    compares the keys that the caller has put into it.  So the entries are
    taken at once, from a ``__dict__`` that is exactly a dict, and the mark
    is looked for among those whose key is exactly a string: an API
    function stays one whatever else its ``__dict__`` holds.  A function
    whose ``__dict__`` is of a subclass is taken for no API function."""
    attributes = function.__dict__
    if type(attributes) is not dict:
        return False
    for name, value in tuple(attributes.items()):
        if type(name) is str and name == "_helion_api_function":
            return value is function
    return False


def _default_key_is_fixed(value: object) -> bool:
    """Whether ``value``, the default of a parameter, gives the signature of
    a call the same part in every call that leaves the parameter out.

    It does where nothing changes the value in place: a number, a string,
    None, a dtype, a builtin, a Helion API function, which keys by itself
    as a builtin does (``is_api_func_itself``), a device with an index, a
    tuple of such values, and a function without cells and without
    defaults of its own, which keys by its code object
    (``_function_key``).  It does not for a tensor, whose sizes and
    strides ``resize_`` or ``t_`` change, for a list, a dict or any other
    object with state, for another function whose cells a ``nonlocal``
    assignment rebinds or whose defaults are replaced (its
    ``__kwdefaults__`` is a dict), or for an accelerator device without an
    index, which each call resolves against the device that is current
    then (``_canonicalize_argument_device``).  (A function that
    has no defaults when a call that leaves it out is bound is called with
    all its arguments; giving it defaults afterwards changes its key and
    not what it computes.)  An assignment to the ``__code__`` of such a
    function changes its part of the signature, and is what
    ``Kernel._default_codes`` holds every call that leaves the function
    out to: until then that part is the same in every call.

    The tuples that a tuple holds are read in a loop: this runs where the
    kernel is made and ahead of a bind's reads, and a default that is
    nested deeper than Python's recursion limit is refused by its name
    where a call is bound (``_endless_argument_error``).  Each tuple is
    read once, however many tuples hold it: this also runs for a default
    that no key is read of, where the kernel is made and for a call whose
    own signature holds nothing of the default, and tuples that share
    their tuples then cost their count, not the count of the paths
    through them.  (A key that holds such a default reads it once for
    every path: ``KNOWN_GAPS.md``, ``shared-holders-keyed-per-path``.)

    And it runs no code of the caller's, for the same reason: a kernel is
    made, and a call is keyed, whatever the class of a default that the
    call may never leave out.  A class is compared by identity, since its
    ``==`` is its metaclass's to answer, and the cells and the defaults of
    a function are not asked for their length or their truth where they
    are of a subclass of tuple or dict (``_holds_some``).  A default of
    such a class, and such a function, are taken to change.  The mark of
    an API function is read without a lookup among keys of the caller's
    (``_marked_api_function``).
    """
    pending = [value]
    read: set[int] = set()
    while pending:
        value = pending.pop()
        value_type = type(value)
        if value_type is torch.device:
            if _follows_current_device(cast("torch.device", value)):
                return False
        elif value_type is tuple:
            if id(value) not in read:
                read.add(id(value))
                pending.extend(cast("tuple[object, ...]", value))
        elif value_type is types.FunctionType:
            function = cast("types.FunctionType", value)
            if not _marked_api_function(function) and (
                _holds_some(function.__closure__, tuple)
                or _holds_some(function.__defaults__, tuple)
                or _holds_some(function.__kwdefaults__, dict)
            ):
                return False
        elif value_type is not types.BuiltinFunctionType:
            for fixed in _IMMUTABLE_DEFAULT_TYPES:
                if value_type is fixed:
                    break
            else:
                return False
    return True


def _default_functions(
    value: object,
) -> Generator[types.FunctionType, None, None]:
    """The functions that ``value``, the default of a parameter, holds:
    the default itself, or those of a tuple default, through the tuples
    that it holds.  Each of them once, however many places of the default
    hold it, and each tuple read once (``_default_key_is_fixed``): the
    record that this fills is read where the kernel is made and compared
    in every call that leaves the function out, and a function has one
    code object to compare.  Where ``_default_key_is_fixed`` holds for
    the default, each of them keys by its code object: the part of a
    signature for such a default has the code object in every place of
    the function (``_function_key``) and ``(tuple, parts)`` in the place
    of a tuple (``_sequence_key``), which is where
    ``Kernel._keyed_over_default_codes`` reads it.  (A builtin has no code
    object and keys by its identity, and so does a Helion API function,
    ``is_api_func_itself``, which has one: neither is among them.)

    A function with cells or with defaults of its own is among them as
    well, so that the record has one entry for each function whatever its
    default keys as by now (``Kernel._read_default_codes``; a function can
    be given defaults after the kernel is made).  No call compares such an
    entry: a call that leaves a default of that kind out is keyed with its
    defaults before anything is compared (``Kernel._keyed_default_args``).

    In the order of the indices that lead to each function first, and in
    a loop (``_default_key_is_fixed``)."""
    met: set[int] = set()
    pending = [value]
    while pending:
        value = pending.pop()
        value_type = type(value)
        if value_type is tuple:
            if id(value) not in met:
                met.add(id(value))
                pending.extend(reversed(cast("tuple[object, ...]", value)))
        elif value_type is types.FunctionType:
            function = cast("types.FunctionType", value)
            if id(function) not in met and not _marked_api_function(function):
                met.add(id(function))
                yield function


class _SpecializationAliasDispatch:
    """The per-call part of an omitted-default ``_SpecializationAlias`` slot.

    Produces the alias's result tuple from memoized canonical results,
    re-evaluating only the canonical extractors that exact metadata does not
    imply, on the arguments with the trailing defaults appended.
    """

    __slots__ = ("per_call", "results", "trailing_defaults")

    def __init__(
        self,
        trailing_defaults: tuple[object, ...],
        results: tuple[Hashable, ...],
        per_call: tuple[tuple[int, Callable[[Sequence[object]], Hashable]], ...],
    ) -> None:
        self.trailing_defaults = trailing_defaults
        self.results = results
        self.per_call = per_call

    def __call__(self, args: Sequence[object]) -> Hashable:
        normalized = (*args, *self.trailing_defaults)
        results = list(self.results)
        for index, extractor in self.per_call:
            results[index] = extractor(normalized)
        return tuple(results)


def _evaluate_fast_dispatch_extras(
    extra_fns: Sequence[Callable[[Sequence[object]], Hashable]],
    args: Sequence[object],
) -> tuple[
    tuple[Hashable, ...],
    tuple[tuple[int, Callable[[Sequence[object]], Hashable]], ...],
]:
    """Evaluate a published schema on ``args``, in order, and split off the
    slots the exact fast-key prefix does not imply (with what re-evaluates
    each)."""
    results: list[Hashable] = []
    per_call: list[tuple[int, Callable[[Sequence[object]], Hashable]]] = []
    for index, extractor in enumerate(extra_fns):
        dispatch: Callable[[Sequence[object]], Hashable] | None
        if isinstance(extractor, _SpecializationAlias):
            result, dispatch = _evaluate_specialization_alias(extractor, args)
        else:
            result = extractor(args)
            dispatch = None if _implied_by_exact_metadata(extractor) else extractor
            if isinstance(dispatch, _RuntimeInputSpecializationExtractor):
                dispatch = _fast_canonical_metadata_dispatch(dispatch, result, args)
        results.append(result)
        if dispatch is not None:
            per_call.append((index, dispatch))
    return tuple(results), tuple(per_call)


def _specialization_alias_per_call(
    alias: _SpecializationAlias,
) -> tuple[list[Callable[[Sequence[object]], Hashable]], _PerCallSlots] | None:
    """The canonical schema behind ``alias`` and its slots exact metadata does
    not imply; None when the whole alias stays per call (a trailing default
    whose type is none of ``_IMMUTABLE_DEFAULT_TYPES``, such as a tuple or a
    function, or no canonical schema, which makes the alias raise).

    Cached per canonical list: every re-prepared call looks it up.
    """
    canonical = alias.schemas.get(alias.canonical_signature)
    cached = alias.per_call_cache
    if cached is None or cached[0] is not canonical:
        per_call = None
        if canonical is not None and all(
            type(default) in _IMMUTABLE_DEFAULT_TYPES
            for default in alias.trailing_defaults
        ):
            per_call = tuple(
                (index, extractor)
                for index, extractor in enumerate(canonical)
                if not _implied_by_exact_metadata(extractor)
            )
        cached = alias.per_call_cache = (canonical, per_call)
    canonical, per_call = cached
    if canonical is None or per_call is None:
        return None
    return canonical, per_call


def _evaluate_specialization_alias(
    alias: _SpecializationAlias,
    args: Sequence[object],
) -> tuple[Hashable, Callable[[Sequence[object]], Hashable] | None]:
    """``alias(args)`` and what re-evaluates it per call (None when exact
    metadata implies all of it)."""
    if (split := _specialization_alias_per_call(alias)) is None:
        return alias(args), alias
    canonical, per_call = split
    normalized = (*args, *alias.trailing_defaults)
    # The same tuple ``alias(args)`` builds.
    results = tuple(extractor(normalized) for extractor in canonical)
    if not per_call:
        return results, None
    per_call = tuple(
        (
            index,
            _fast_canonical_metadata_dispatch(extractor, results[index], normalized)
            if isinstance(extractor, _RuntimeInputSpecializationExtractor)
            else extractor,
        )
        for index, extractor in per_call
    )
    return results, _SpecializationAliasDispatch(
        alias.trailing_defaults, results, per_call
    )


def _capture_safe_specialization(
    extractor: Callable[[Sequence[object]], Hashable],
) -> bool:
    if isinstance(extractor, PreparedMetadataSpecializationExtractor):
        return True
    if isinstance(extractor, _HostModesTrustedExtractor):
        # It reads mode state only: Dynamo's symbolic stack while Dynamo
        # traces, the real stacks otherwise.
        return True
    if isinstance(extractor, _RuntimeInputSpecializationExtractor):
        # This classifier reads only projected tensor layout/size/stride
        # metadata. Keep its live call; capture safety is not a promise that
        # eager prepared argument guards imply its result.
        return type(extractor.classifier) is _CanonicalLayoutClassifier
    if isinstance(extractor, _SpecializationAlias):
        return all(
            _capture_safe_specialization(item)
            for item in extractor.schemas[extractor.canonical_signature]
        )
    return False


@dataclasses.dataclass(frozen=True)
class _RuntimeInputSpecializationExtractor:
    """Runtime classifier together with its source projections."""

    source_extractors: tuple[Callable[[Sequence[object]], Hashable], ...]
    classifier: Callable[[Sequence[object]], Hashable]
    reusable_tensor_properties: frozenset[str]
    specialization_key: str | None = None
    prepared_guard_factory: PreparedGuardFactory | None = None
    specialization: RuntimeInputSpecialization | None = dataclasses.field(
        default=None, compare=False, repr=False
    )

    def source_values(self, args: Sequence[object]) -> tuple[object, ...]:
        return tuple(extract(args) for extract in self.source_extractors)

    def __call__(self, args: Sequence[object]) -> Hashable:
        return self.classifier(self.source_values(args))


def _fast_canonical_metadata_dispatch(
    extractor: _RuntimeInputSpecializationExtractor,
    expected: Hashable,
    args: Sequence[object],
) -> Callable[[Sequence[object]], Hashable]:
    # A fast-schema hit already pins the same container/tensor metadata as
    # prepared dispatch. Only the typed canonical classifier supplies this
    # narrow residual-layout predicate; generic classifiers remain live.
    if type(extractor.classifier) is not _CanonicalLayoutClassifier:
        return extractor
    guard = _build_prepared_fact_guard(extractor, expected, tuple(args))
    if guard is None:
        return extractor

    def read(values: Sequence[object]) -> Hashable:
        return expected if guard(values) else extractor(values)

    return read


def _partition_prepared_extra_guards(
    args: tuple[object, ...],
    extra_guards: tuple[tuple[Callable[[Sequence[object]], Hashable], Hashable], ...],
) -> tuple[
    tuple[tuple[Callable[[Sequence[object]], Hashable], Hashable], ...],
    tuple[Callable[[Sequence[object]], bool], ...],
]:
    """Split guards into always-check classifiers and prepared fact guards.

    Tensor type/shape/stride/dtype/device facts are already checked by the
    prepared argument guard, so extractors exact metadata implies are
    dropped, and an omitted-default alias keeps only its per-call part
    (``_prepared_alias_guard``).  A runtime input specialization may supply a
    ``prepared_guard_factory`` that turns its expected result into a direct
    check of the pointer/storage facts those pins leave open, so repeat calls
    with fresh output tensors never re-run the full classifier.  Classifiers
    without one (tensor contents, arbitrary Python state) remain in the
    always-check set, as does any factory guard that rejects the very
    arguments it was prepared from.
    """
    always_check: list[tuple[Callable[[Sequence[object]], Hashable], Hashable]] = []
    fact_guards: list[Callable[[Sequence[object]], bool]] = []
    # Every specialization below is checked on each call, by its own fact
    # guard or classifier, so another one's guard may assume it
    # (``RuntimeInputSpecialization.prepared_guard_given``).
    checked = {
        extractor.specialization_key: (extractor, expected)
        for extractor, expected in extra_guards
        if isinstance(extractor, _RuntimeInputSpecializationExtractor)
        and extractor.specialization_key is not None
    }
    for extractor, expected in extra_guards:
        if isinstance(extractor, _SpecializationAlias):
            alias_guard = _prepared_alias_guard(extractor, expected, args)
            if alias_guard is not None:
                always_check.append((alias_guard, expected))
            continue
        if _implied_by_exact_metadata(extractor):
            continue
        guard = (
            _build_prepared_fact_guard(extractor, expected, args, checked)
            if isinstance(extractor, _RuntimeInputSpecializationExtractor)
            else None
        )
        if guard is None:
            always_check.append((extractor, expected))
        else:
            fact_guards.append(guard)
    return tuple(always_check), tuple(fact_guards)


def _prepared_alias_guard(
    alias: _SpecializationAlias,
    expected: Hashable,
    args: tuple[object, ...],
) -> Callable[[Sequence[object]], Hashable] | None:
    """What a prepared call re-evaluates for an omitted-default alias slot.

    Looks through to the canonical schema like the fast-key memo
    (``_specialization_alias_per_call``): None when exact metadata, which the
    prepared argument guard pins, implies every canonical extractor, else a
    ``_SpecializationAliasDispatch`` that re-evaluates only the rest and
    takes the implied slots from ``expected``, the fast key's value for these
    arguments (as the guards of non-alias extractors exact metadata implies
    are dropped unevaluated; evaluating them would cost a few microseconds
    each time a call re-prepares).  The whole alias stays when the type of
    one of its defaults is none of ``_IMMUTABLE_DEFAULT_TYPES`` or its
    canonical schema is missing, and, failing closed, when ``expected``
    does not have the canonical shape or the re-evaluated slots do not
    reproduce it.
    """
    split = _specialization_alias_per_call(alias)
    if split is None or type(expected) is not tuple or len(expected) != len(split[0]):
        return alias
    per_call = split[1]
    if not per_call:
        return None
    dispatch = _SpecializationAliasDispatch(alias.trailing_defaults, expected, per_call)
    return dispatch if dispatch(args) == expected else alias


def _build_prepared_fact_guard(
    extractor: _RuntimeInputSpecializationExtractor,
    expected: Hashable,
    args: tuple[object, ...],
    checked: Mapping[
        str, tuple[_RuntimeInputSpecializationExtractor, Hashable]
    ] = types.MappingProxyType({}),
) -> Callable[[Sequence[object]], bool] | None:
    """The prepared guard of ``extractor``'s specialization, or None.  Where
    the specialization's guard may assume another one that the call checks
    too (``checked``, by key) and that one assumes none in turn, so that
    its own check is whole, that guard; else its standalone guard."""
    specialization = extractor.specialization
    given = None if specialization is None else specialization.prepared_guard_given
    assumed = None if given is None else checked.get(given[0])
    if (
        given is not None
        and assumed is not None
        and (
            assumed[0].specialization is None
            or assumed[0].specialization.prepared_guard_given is None
        )
    ):
        other, other_expected = assumed
        try:
            guard = given[1](
                extractor.source_extractors,
                expected,
                other.source_extractors,
                other_expected,
            )
        except ValueError:
            # The factory does not apply to these specializations.
            guard = None
        try:
            if guard is not None and guard(args):
                return guard
        except Exception:
            pass
    factory = extractor.prepared_guard_factory
    if factory is None:
        return None
    try:
        guard = factory(extractor.source_extractors, expected)
        return guard if guard(args) else None
    except Exception:
        return None


def _is_input_path(prefix: str) -> bool:
    """Whether the guard path ``prefix`` reaches a value the alias partition
    walks, not one a function argument's closure holds."""
    return ".__closure__" not in prefix


def _storage_layout(tensors: Sequence[torch.Tensor]) -> tuple[tuple[int, int], ...]:
    """Allocation classes and byte offsets, independent of absolute addresses."""
    storages = list(map(_untyped_storage, tensors))
    bases = {
        storage: (group[0][1], offset)
        for group in overlapping_storages(
            s for t, s in zip(tensors, storages, strict=True) if has_storage_bytes(t)
        )
        for offset, storage in group
    }
    regions: dict[object, int] = {}
    result = []
    for tensor, storage in zip(tensors, storages, strict=True):
        if _identity_only(tensor):
            # A fake view binds like an independent tensor. Meta tensors
            # still have the ordinary storage-relative layout.
            result.append((regions.setdefault(id(tensor), len(regions)), 0))
            continue
        first, shift = bases.get(storage, (storage, 0))
        result.append(
            (
                regions.setdefault(first, len(regions)),
                shift + int(_tensor_storage_offset(tensor)) * _tensor_itemsize(tensor),
            )
        )
    return tuple(result)


def _disjoint_spans_guard(
    distinct: list[tuple[str, torch.Tensor]],
    namespace: dict[str, object],
) -> str:
    """Check adjacent spans in the order observed at preparation. The
    guard pins each tensor's shape and stride, hence its span width. No
    address becomes part of the generated code or specialization key.
    """
    namespace["_data_ptr"] = torch._C.TensorBase.__dict__["data_ptr"]
    ptrs = []
    for i, (path, tensor) in enumerate(distinct):
        namespace[f"width_{i}"] = _byte_width(tensor)
        ptrs.append(f"_data_ptr({path})")
    if len(ptrs) == 2:
        return f"(not (-width_0 < {ptrs[0]} - {ptrs[1]} < width_1))"
    if len(ptrs) == 3:
        return (
            f"(not (-width_0 < (p0 := {ptrs[0]}) - (p1 := {ptrs[1]}) < width_1)"
            f" and not (-width_0 < p0 - (p2 := {ptrs[2]}) < width_2)"
            " and not (-width_1 < p1 - p2 < width_2))"
        )
    # Keep even the order of the pointers out of the guard's source.
    # A shape rotation shares that text across different allocations.
    order = sorted(range(len(distinct)), key=lambda i: distinct[i][1].data_ptr())
    for i, index in enumerate(order):
        namespace[f"order_{i}"] = index
        namespace[f"span_{i}"] = namespace[f"width_{index}"]
    namespace["_disjoint"] = _disjoint
    spans = ", ".join(f"(ptrs[{i}], width_{i})" for i in range(len(ptrs)))
    checks = [
        f"ptrs[order_{i}] + span_{i} <= ptrs[order_{i + 1}]"
        for i in range(len(ptrs) - 1)
    ]
    return (
        f"((ptrs := ({', '.join(ptrs)})) and ("
        + " and ".join(checks)
        + f" or _disjoint([{spans}])))"
    )


def _disjoint(spans: list[tuple[int, int]]) -> bool:
    spans.sort()
    end = 0
    for start, width in spans:
        if start < end or not width:
            return False
        end = start + width
    return True


def _append_tensor_alias_checks(
    kernel: Kernel,
    checks: list[str],
    namespace: dict[str, object],
    tensor_paths: list[tuple[str, weakref.ReferenceType[torch.Tensor]]],
    identity_checks: list[tuple[str, bool]],
) -> None:
    """Check that a call's tensors alias as the prepared call's did: by
    identity, or where the kernel keys by overlap
    (``Kernel._keys_storage_aliases``) by the overlap partition of the
    tensors the key walks."""
    inputs = [(prefix, ref) for prefix, ref in tensor_paths if _is_input_path(prefix)]
    # (Stand-in kernels of the tests pass one tensor and carry no flag.)
    if len(inputs) < 2 or not kernel._keys_storage_aliases:
        checks.extend(check for check, _function in identity_checks)
        return
    tensors = [cast("torch.Tensor", ref()) for _prefix, ref in inputs]
    tensor_aliases = _overlap_aliases(tensors)
    # The overlap partition implies the other identity relations.
    checks.extend(
        check for check, open_ in identity_checks if open_ or tensor_aliases is not None
    )
    distinct = [
        (prefix, tensor)
        for index, ((prefix, _ref), tensor) in enumerate(
            zip(inputs, tensors, strict=True)
        )
        if all(tensor is not previous for previous in tensors[:index])
    ]
    if len(distinct) < 2:
        return
    namespace["_overlap_aliases"] = _overlap_aliases
    namespace["_storage_layout"] = _storage_layout
    namespace["tensor_aliases"] = tensor_aliases
    namespace["storage_layout"] = _storage_layout([t for _p, t in distinct])
    paths = ", ".join(prefix for prefix, _ref in inputs)
    distinct_paths = ", ".join(prefix for prefix, _tensor in distinct)
    # Different storage objects may still refer to the same bytes.
    alternatives = [
        f"_storage_layout(({distinct_paths},)) == storage_layout",
        f"_overlap_aliases(({paths},)) == tensor_aliases",
    ]
    if (tensor_aliases is None or isinstance(tensor_aliases[0], int)) and all(
        has_storage_bytes(tensor) for _, tensor in distinct
    ):
        alternatives.insert(0, _disjoint_spans_guard(distinct, namespace))
    checks.append(f"({' or '.join(alternatives)})")


def _make_prepared_arg_guard(
    kernel: Kernel,
    args: tuple[object, ...],
) -> Callable[[tuple[object, ...]], bool]:
    namespace: dict[str, object] = {
        "get_default_dtype": torch.get_default_dtype,
        "default_dtype": torch.get_default_dtype(),
    }
    checks = [f"len(args) == {len(args)}", "get_default_dtype() is default_dtype"]
    counter = itertools.count()
    tensor_paths: list[tuple[str, weakref.ReferenceType[torch.Tensor]]] = []
    # Each tensor's identity relation to each earlier one, and whether the
    # overlap partition leaves it open: either tensor sits in a function
    # argument's closure, where the alias partition does not look
    # (``_input_tensor_aliases``), or both are empty, so they overlap nothing.
    # Checked after the structural checks (``_append_tensor_alias_checks``).
    identity_checks: list[tuple[str, bool]] = []
    # Dynamo checks these tensors' dtype, device, shape and stride after
    # the structural and alias checks. This includes Parameters: the guard
    # pins the exact type and they read metadata like plain tensors.
    cxx_tensor_paths: list[tuple[str, torch.Tensor]] = []
    # The function arguments whose cells are being guarded, the outermost
    # first (``_FunctionWalk``).
    guarded_functions: list[types.FunctionType] = []
    # A marker can resize even an earlier tensor. Finish the structural
    # and marker checks before comparing any of the tensor metadata.
    marked_checks: list[str] = []
    # What the device of a call can depend on beyond the checks of its
    # arguments, where the device lookup walks (it does not enter a
    # function): the paths of the accelerator devices without an index,
    # and the dicts of more than one entry.
    indexless_devices: list[str] = []
    reorderable_dicts: list[dict[object, object]] = []
    if len(args) < len(kernel._annotations):
        # The call leaves defaults out, and its binding was traced over the
        # code objects that ``Kernel._default_codes`` records for the
        # functions among them.  The check is of the recorded objects, not
        # of what the functions hold while this guard is built, which is
        # after the bind and the launch; and by identity, as it is for a
        # function that the call passes (below).
        for position, function, code in kernel._default_codes:
            if position >= len(args):
                token = next(counter)
                namespace[f"default_{token}"] = function
                namespace[f"default_code_{token}"] = code
                checks.append(f"default_{token}.__code__ is default_code_{token}")

    def append_checks(
        value: object,
        prefix: str,
        annotation: object | None = None,
    ) -> None:
        token = next(counter)
        value_type = type(value)
        namespace[f"type_{token}"] = value_type
        checks.append(f"type({prefix}) is type_{token}")
        fragment = (
            value.value
            if isinstance(value, ConstExpr)
            else value
            if annotation is ConstExpr
            else None
        )
        if type(fragment) in _BUILTIN_TUNABLE_FRAGMENTS:
            fragment_key = _constexpr_key(fragment)
            if not isinstance(fragment_key, _FragmentValueKey):
                raise TypeError("fragment without an immutable constexpr key")
            namespace[f"value_{token}"] = fragment_key
            namespace["_constexpr_key"] = _constexpr_key
            source = f"{prefix}.value" if isinstance(value, ConstExpr) else prefix
            checks.append(f"_constexpr_key({source}) == value_{token}")
        elif value_type in (torch.Tensor, torch.nn.Parameter):
            assert isinstance(value, torch.Tensor)
            for previous_prefix, previous_tensor_ref in tensor_paths:
                previous = cast("torch.Tensor", previous_tensor_ref())
                relation = "is" if previous is value else "is not"
                identity_checks.append(
                    (
                        f"{prefix} {relation} {previous_prefix}",
                        not _is_input_path(prefix)
                        or not _is_input_path(previous_prefix)
                        or value.numel() == previous.numel() == 0,
                    )
                )
            tensor_paths.append((prefix, weakref.ref(value)))
            static_indices = getattr(value, "_dynamo_static_indices", None)
            if static_indices is None:
                # (The C++ guard also pins requires_grad and the dispatch
                # keys: a change there falls back to the full dispatch.)
                cxx_tensor_paths.append((prefix, value))
            else:
                namespace[f"static_indices_{token}"] = frozenset(static_indices)
                namespace[f"dtype_{token}"] = value.dtype
                namespace[f"shape_{token}"] = value.shape
                namespace[f"stride_{token}"] = value.stride()
                namespace[f"device_{token}"] = value.device
                marked_checks.extend(
                    (
                        f"{prefix}.dtype is dtype_{token}",
                        f"{prefix}.shape == shape_{token}",
                        f"{prefix}.stride() == stride_{token}",
                        f"{prefix}.device == device_{token}",
                    )
                )
            if static_indices is None:
                checks.append(
                    f"getattr({prefix}, '_dynamo_static_indices', None) is None"
                )
            else:
                # The incoming marker need not be a set just because the
                # one we prepared for was. Iterating it here could change
                # a function whose code we already checked.
                checks.extend(
                    (
                        (
                            f"(type(indices := getattr({prefix}, '_dynamo_static_indices', None))"
                            " is set or type(indices) is frozenset)"
                        ),
                        f"indices == static_indices_{token}",
                    )
                )
        elif value_type is tuple or value_type is list:
            sequence = cast("Sequence[object]", value)
            checks.append(f"len({prefix}) == {len(sequence)}")
            for item_index, item in enumerate(sequence):
                append_checks(
                    item,
                    f"{prefix}[{item_index}]",
                    annotation,
                )
        elif value_type is dict:
            mapping = cast("dict[str | int, object]", value)
            checks.append(f"len({prefix}) == {len(mapping)}")
            if len(mapping) > 1 and ".__" not in prefix:
                reorderable_dicts.append(cast("dict[object, object]", mapping))
            for item_key, item_value in mapping.items():
                key_name = f"key_{token}_{len(namespace)}"
                namespace[key_name] = item_key
                checks.append(f"{key_name} in {prefix}")
                append_checks(
                    item_value,
                    f"{prefix}[{key_name}]",
                    annotation,
                )
        elif value_type in (bool, int, float):
            # Ordinary numeric arguments are runtime values in Helion's base
            # specialization.  A constexpr annotation is the one exception;
            # hl.specialize() constraints are covered by ``_extra_guards``.
            if annotation is ConstExpr:
                if value_type is float and value != value:
                    # The hex-based prepared guard cannot distinguish NaN
                    # payloads. Keep those calls on the regular bit-exact
                    # specialization path.
                    raise TypeError("constexpr NaN cannot use a prepared call")
                namespace[f"value_{token}"] = (
                    cast("float", value).hex() if value_type is float else value
                )
                checks.append(
                    f"{prefix}.hex() == value_{token}"
                    if value_type is float
                    else f"{prefix} == value_{token}"
                )
        elif value_type in (str, type(None), torch.dtype, torch.device):
            namespace[f"value_{token}"] = value
            checks.append(f"{prefix} == value_{token}")
            if (
                value_type is torch.device
                and ".__" not in prefix
                and _follows_current_device(cast("torch.device", value))
            ):
                indexless_devices.append(prefix)
        elif isinstance(value, ConstExpr):
            inner = value.value
            namespace[f"inner_type_{token}"] = type(inner)
            checks.append(f"type({prefix}.value) is inner_type_{token}")
            if type(inner) is float:
                if inner != inner:
                    # Match the constexpr-annotation path above: the hex-based
                    # guard cannot distinguish NaN payloads.
                    raise TypeError("constexpr NaN cannot use a prepared call")
                namespace[f"value_{token}"] = inner.hex()
                checks.append(f"{prefix}.value.hex() == value_{token}")
            else:
                key = _constexpr_key(inner)
                namespace[f"value_{token}"] = key
                if key is inner and type(inner) not in (tuple, frozenset):
                    checks.append(f"{prefix}.value == value_{token}")
                else:
                    # Even an all-integer container needs the canonical key:
                    # Python equality also accepts incoming float/bool members.
                    namespace["_constexpr_key"] = _constexpr_key
                    checks.append(f"_constexpr_key({prefix}.value) == value_{token}")
        elif value_type is types.FunctionType and annotation is not ConstExpr:
            # Mirror ``_function_key``: the code object identifies the
            # function, every closure cell is guarded like an argument of its
            # own type (cells are re-read because ``nonlocal`` can rebind them
            # without replacing the function object), and every default value
            # like a constexpr argument (defaults are baked into the traced
            # kernel).  Module globals the function reads are not guarded, as
            # the kernel's own globals are not.
            function = cast("types.FunctionType", value)
            if is_api_func_itself(function) and not guarded_functions:
                # The argument itself: keyed by the function
                # (``_function_key``).
                namespace[f"value_{token}"] = value
                checks.append(f"{prefix} is value_{token}")
                return
            if function in guarded_functions or is_api_func_itself(function):
                # No key (``_FunctionWalk``), so no call to prepare.
                raise TypeError(
                    "a function that reaches itself cannot use a prepared call"
                )
            namespace[f"code_{token}"] = function.__code__
            checks.append(f"{prefix}.__code__ is code_{token}")
            guarded_functions.append(function)
            for cell_index, cell in enumerate(function.__closure__ or ()):
                filled, contents = _read_cell(cell)
                if not filled:
                    raise TypeError("empty closure cell cannot use a prepared call")
                cell_prefix = f"{prefix}.__closure__[{cell_index}]"
                namespace["_read_cell"] = _read_cell
                checks.append(f"_read_cell({cell_prefix})[0]")
                append_checks(contents, f"{cell_prefix}.cell_contents")
            guarded_functions.pop()
            if _function_defaults_fast_dispatch_key(function) is None:
                raise TypeError("callable default without a constexpr key")
            defaults = function.__defaults__ or ()
            checks.append(f"len({prefix}.__defaults__ or ()) == {len(defaults)}")
            for default_index, default in enumerate(defaults):
                append_checks(
                    default, f"{prefix}.__defaults__[{default_index}]", ConstExpr
                )
            kwdefaults = function.__kwdefaults__ or {}
            checks.append(f"len({prefix}.__kwdefaults__ or {{}}) == {len(kwdefaults)}")
            for name, default in kwdefaults.items():
                checks.append(f"{name!r} in {prefix}.__kwdefaults__")
                append_checks(default, f"{prefix}.__kwdefaults__[{name!r}]", ConstExpr)
        elif value_type is types.BuiltinFunctionType:
            namespace[f"value_{token}"] = value
            checks.append(f"{prefix} is value_{token}")
        elif (
            annotation is not ConstExpr
            and (fields := _record_argument_fields(value)) is not None
        ):
            # A namedtuple or dataclass: the exact type (checked above) fixes
            # the fields, each guarded like an argument of its own type.
            walked = isinstance(value, tuple)
            if walked:
                checks.append(f"len({prefix}) == {len(fields)}")
            lookups = len(indexless_devices), len(reorderable_dicts)
            for suffix, item in fields:
                append_checks(item, f"{prefix}{suffix}")
            if not walked:
                # The device lookup does not enter a dataclass.
                del indexless_devices[lookups[0] :]
                del reorderable_dicts[lookups[1] :]
        else:
            raise TypeError(f"unsupported prepared-call argument: {value_type!r}")

    try:
        for index, arg in enumerate(args):
            append_checks(arg, f"args[{index}]", kernel._annotations[index])

    finally:
        # Break the recursive closure cycle so its temporary C++ guard inputs
        # are released even when cyclic GC is disabled or traversal raises.
        append_checks = cast("Any", None)
    checks.extend(marked_checks)
    if cxx_tensor_paths:
        # A rotation of shapes tries several prepared calls. Reject a
        # different element count before storage alias and metadata checks.
        # Leave the full check in place for equal counts and for modes
        # that could intercept numel.
        prefix, first_tensor = cxx_tensor_paths[0]
        namespace["numel"] = _TENSOR_NUMEL
        with torch._C.DisableTorchFunction():
            namespace["first_count"] = _TENSOR_NUMEL(first_tensor)
        namespace["function_mode"] = torch._C._is_torch_function_mode_enabled
        checks.append(f"(function_mode() or numel({prefix}) == first_count)")
    _append_tensor_alias_checks(
        kernel, checks, namespace, tensor_paths, identity_checks
    )
    if (fragment_aliases := _input_fragment_aliases(args)) is not None:
        namespace["_input_fragment_aliases"] = _input_fragment_aliases
        namespace["fragment_aliases"] = fragment_aliases
        checks.append("_input_fragment_aliases(args) == fragment_aliases")
    if cxx_tensor_paths:
        cxx_check = _prepared_cxx_tensor_check(
            [tensor for _prefix, tensor in cxx_tensor_paths]
        )
        if cxx_check is not None:
            namespace["cxx_tensor_check"] = cxx_check
            paths = ", ".join(prefix for prefix, _tensor in cxx_tensor_paths)
            # After every structural check: a path below a container or a
            # closure cell exists only once the checks before it have held
            # (a shorter list, a builtin in a function's place), and the
            # chain short-circuits before reading it.
            checks.append(f"cxx_tensor_check(({paths},))")
        else:
            for prefix, value in cxx_tensor_paths:
                token = next(counter)
                namespace[f"dtype_{token}"] = value.dtype
                namespace[f"shape_{token}"] = value.shape
                namespace[f"stride_{token}"] = value.stride()
                namespace[f"device_{token}"] = value.device
                checks.extend(
                    (
                        f"{prefix}.dtype is dtype_{token}",
                        f"{prefix}.shape == shape_{token}",
                        f"{prefix}.stride() == stride_{token}",
                        f"{prefix}.device == device_{token}",
                    )
                )
    if indexless_devices or reorderable_dicts:
        # The checks above pin the arguments as they are given, and the
        # binding is that of the device of the call
        # (``_resolved_argument_device``), which they leave open in two
        # cases: the lookup finds an accelerator device without an index,
        # which follows the current device, or it walks a dict whose
        # values are on more than one device, and whose insertion order no
        # check pins.  The call is then asked for its device, last, of the
        # calls that everything else admits.
        if any(map(_dict_devices_differ, reorderable_dicts)) or (
            indexless_devices
            and (found := _argument_device(args)) is not None
            and _follows_current_device(found)
        ):
            namespace["_resolved_argument_device"] = _resolved_argument_device
            namespace["argument_device"] = _resolved_argument_device(args)
            checks.append("_resolved_argument_device(args) == argument_device")
    return eval_guard_source(f"lambda args: {' and '.join(checks)}", namespace)


def _prepared_cxx_tensor_check(
    tensors: Sequence[torch.Tensor],
) -> Callable[[tuple[torch.Tensor, ...]], bool] | None:
    """Check all tensors with Dynamo's TensorCheck behind a pybind boundary.

    TensorGuards.check reads sizes and strides without translating C++
    exceptions. Even an exact Tensor can throw on those reads (nested
    tensors or custom strides), aborting the process. RootGuardManager
    propagates the exception to matches(), which falls back to dispatch.
    _append_tensor_alias_checks already checks argument identity.
    """
    try:
        from torch._C._dynamo.guards import RootGuardManager
        from torch._dynamo.guards import GuardManagerType
    except ImportError:  # pragma: no cover - older torch
        return None

    try:
        root = RootGuardManager()
        takes_user_stack = requires_torch_version("2.11")
        for i, tensor in enumerate(tensors):
            name = f"t{i}"
            item = root.tuple_getitem_manager(
                i, name, tensor, GuardManagerType.GUARD_MANAGER
            )
            # Read the same metadata as the dispatch key, including
            # overrides. Fall back to Python if the actual layout differs.
            sizes = list(tensor.shape)
            strides = list(tensor.stride())
            # TENSOR_MATCH interprets an empty list as "read the real
            # metadata". A mode could have reported a scalar for a vector.
            with torch._C.DisableTorchFunction():
                ndim = _tensor_dim(tensor)
            if len(sizes) != ndim or len(strides) != ndim:
                return None
            args: list[Any] = [tensor, sizes, strides, name, []]
            if takes_user_stack:
                args.append(None)
            args.extend((type(tensor), _dispatch_keys(tensor)))
            item.add_tensor_match_guard(*args)

        native_check = root.check
        restores_state = requires_torch_version("2.17")
        busy = threading.Lock()

        def check(values: tuple[torch.Tensor, ...]) -> bool:
            # Reading custom strides can run Python that re-enters this
            # same guard. Never wait on the manager's nonrecursive mutex.
            # A concurrent or recursive check can use normal dispatch.
            if not busy.acquire(False):
                return False
            try:
                if restores_state:
                    return native_check(values)
                # Before pytorch/pytorch#198264 an exception in an accessor
                # could leave torch function disabled.
                with torch._C.DisableTorchFunction():
                    return native_check(values)
            finally:
                busy.release()

        if not check(tuple(tensors)):
            return None
        return check
    except Exception:
        return None


def _holds_nested_tensor(args: Sequence[Any]) -> bool:
    """Whether a nested tensor, or a tensor that a functorch transform
    wraps, is among ``args``, in a list, a tuple or a dict among them, or
    in the closure cells or the defaults of a function among them, at any
    depth: wherever a prepared argument guard reads a tensor
    (``_make_prepared_arg_guard``), and so wherever its C++ check can, but
    for the fields of a namedtuple or dataclass argument.  Those are not
    walked: a tensor there relies on the metadata check of each guard that
    is tried, whose error is a miss.  A
    batched nested tensor, which ``torch.vmap`` over a nested tensor
    passes (and which can be kept after it returns), is not nested by
    ``is_nested`` but is wrapped.  Any wrapped tensor sends the call to its
    dispatch, which costs it at most a hit of the back.  Each container and
    function is walked once, so an argument that holds itself ends the
    walk.  It runs no code of the arguments' types (exact types, compared
    by identity), and no ``cast`` call: a call that the back serves pays
    for it, as does one that the back's prepared calls of its hint refuse
    (``Kernel.__call__`` walks only where the back has prepared calls of
    the call's hint).  A function's ``__closure__``, ``__defaults__`` and
    ``__kwdefaults__`` can hold a subclass of tuple or of dict, whose
    methods would be such code: one held there is not read, and the answer
    is True, so that the call goes to its dispatch, which reads it."""
    deep: list[Any] | None = None
    for value in args:
        value_type = type(value)
        if value_type is _TENSOR_TYPE or value_type is _PARAMETER_TYPE:
            if value.is_nested or _is_functorch_wrapped(value):
                return True
        elif (
            value_type is list
            or value_type is tuple
            or value_type is dict
            or value_type is _FUNCTION_TYPE
        ):
            if deep is None:
                deep = [value]
            else:
                deep.append(value)
    if deep is None:
        return False
    walked: set[int] = set()
    while deep:
        value = deep.pop()
        value_type = type(value)
        if value_type is _TENSOR_TYPE or value_type is _PARAMETER_TYPE:
            if value.is_nested or _is_functorch_wrapped(value):
                return True
        elif id(value) in walked:
            continue
        elif value_type is list or value_type is tuple:
            walked.add(id(value))
            deep.extend(value)
        elif value_type is dict:
            walked.add(id(value))
            deep.extend(value.values())
        elif value_type is _FUNCTION_TYPE:
            walked.add(id(value))
            closure = value.__closure__
            if type(closure) is tuple:
                for cell in closure:
                    filled, contents = _read_cell(cell)
                    if filled:
                        deep.append(contents)
            elif closure is not None:
                return True
            defaults = value.__defaults__
            if type(defaults) is tuple:
                deep.extend(defaults)
            elif defaults is not None:
                return True
            kwdefaults = value.__kwdefaults__
            if type(kwdefaults) is dict:
                deep.extend(kwdefaults.values())
            elif kwdefaults is not None:
                return True
    return False


def _tuple_without(
    items: tuple[_PreparedCall, ...], item: _PreparedCall
) -> tuple[_PreparedCall, ...]:
    """``items`` without ``item`` (by identity: a prepared call has no
    ``__eq__``)."""
    position = items.index(item)
    return items[:position] + items[position + 1 :]


def _file_prepared_call(
    index: dict[Hashable, tuple[_PreparedCall, ...]], prepared: _PreparedCall
) -> None:
    """File ``prepared``, which goes to the head of the back, at the head of
    its bucket of ``Kernel._prepared_index``."""
    index[prepared.hint] = (prepared, *index.get(prepared.hint, ()))


def _unfile_prepared_call(
    index: dict[Hashable, tuple[_PreparedCall, ...]], prepared: _PreparedCall
) -> None:
    """Take ``prepared``, which leaves the back, out of its bucket of
    ``Kernel._prepared_index``, and the bucket out of the index once empty."""
    if rest := _tuple_without(index[prepared.hint], prepared):
        index[prepared.hint] = rest
    else:
        del index[prepared.hint]


class _PreparedCall:
    """Monomorphic eager-call guard for a compiled ``BoundKernel``.

    ``Kernel._dispatch_cache`` remains the general multi-specialization cache.
    This object only makes one of its latest entries cheap to revisit
    (``Kernel._prepared_calls``): it compares argument metadata without
    rebuilding and hashing a nested cache key, then calls the
    already-compiled host wrapper directly.
    """

    __slots__ = (
        "_dist_initialized",
        "_extra_guards",
        "_fact_guards",
        "_is_distributed",
        "_matches_args",
        "_reset_generation",
        "_specialization_generation",
        "bound",
        "hint",
    )

    def __init__(
        self,
        bound: BoundKernel,
        args: tuple[object, ...],
        *,
        dist_initialized: bool,
        extra_guards: tuple[
            tuple[Callable[[Sequence[object]], Hashable], Hashable], ...
        ],
        is_distributed: bool,
    ) -> None:
        self._matches_args = _make_prepared_arg_guard(bound.kernel, args)
        self._dist_initialized = dist_initialized
        self._is_distributed = is_distributed
        self._extra_guards, self._fact_guards = _partition_prepared_extra_guards(
            args, extra_guards
        )
        self._specialization_generation = bound.kernel._specialization_generation
        self._reset_generation = bound.kernel._reset_generation
        self.bound = bound
        # Where ``Kernel._prepared_index`` files it: the ``Kernel._prepared_hint``
        # of ``args``, set by the kernel that prepares it.
        self.hint: Hashable = None

    @classmethod
    def build(
        cls,
        kernel: Kernel,
        bound: BoundKernel,
        args: tuple[object, ...],
        *,
        dist_initialized: bool,
        extra_guards: tuple[
            tuple[Callable[[Sequence[object]], Hashable], Hashable], ...
        ],
        is_distributed: bool,
    ) -> _PreparedCall | None:
        if (
            not bound.env.backend.supports_eager_prepared_call
            or kernel._key_fn is not None
        ):
            return None
        # The caller already obtained a non-None ``_fast_dispatch_key``, which
        # proves every argument has a supported type.
        try:
            return cls(
                bound,
                args,
                dist_initialized=dist_initialized,
                extra_guards=extra_guards,
                is_distributed=is_distributed,
            )
        except Exception:
            # Preparation is optional and must not introduce a new user-visible
            # failure after a kernel has run successfully.
            return None

    def matches(self, kernel: Kernel, args: tuple[object, ...]) -> bool:
        try:
            if (
                self._reset_generation != kernel._reset_generation
                or self._specialization_generation != kernel._specialization_generation
                or not self._matches_args(args)
            ):
                return False
            dist_initialized = dist.is_initialized()
            # ``kernel_uses_symm_mem`` and declared distributed intent are both
            # false before process-group initialization. If that state changes,
            # reject the prepared call before rechecking it.
            if dist_initialized != self._dist_initialized or (
                dist_initialized
                and kernel._compute_is_distributed(
                    args, dist_initialized=dist_initialized
                )
                != self._is_distributed
            ):
                return False
            for extractor, expected in self._extra_guards:
                if extractor(args) != expected:
                    return False
            for guard in self._fact_guards:
                if not guard(args):
                    return False
            return (
                self._reset_generation == kernel._reset_generation
                and self._specialization_generation == kernel._specialization_generation
            )
        except Exception:
            # Guard evaluation is an optional fast path. Falling through lets
            # the normal dispatch machinery preserve its own error semantics.
            return False


def _canonicalize_multi_shape_device(device: torch.device) -> torch.device:
    if device.type in ("cpu", "meta", "mps"):
        raise exc.InvalidAPIUsage(
            f"autotune_multi requires an indexed accelerator device, got {device}"
        )
    if device.index is not None:
        return device
    try:
        index = _current_device_index(device.type)
    except exc.InvalidAPIUsage as error:
        raise exc.InvalidAPIUsage(
            "autotune_multi requires a current indexed accelerator, "
            f"got {device.type!r}"
        ) from error
    return torch.device(device.type, index)


def _has_unspecialized_numeric_value(value: object) -> bool:
    """Return whether normal specialization records only a numeric value's type."""
    if isinstance(value, ConstExpr):
        return False
    if type(value) in (bool, int, float):
        return True
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(
            _has_unspecialized_numeric_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        )
    if isinstance(value, dict):
        return any(_has_unspecialized_numeric_value(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_unspecialized_numeric_value(item) for item in value)
    return False


# These width helpers are linked by source into standalone AOT files.
def _index_tensors(
    value: object, parents: tuple[object, ...] = ()
) -> Generator[torch.Tensor, None, None]:
    # An unregistered dataclass is a pytree leaf. The kernel can read its
    # fields: for holder.table[rows] with stride 2**29, row 4 needs Int64.
    for leaf in torch.utils._pytree.tree_leaves(value):
        if isinstance(leaf, torch.Tensor):
            yield leaf
        elif dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
            # Leave a cycle to argument typing, which can name the parameter
            # in its error. Other fields can still hold a wide tensor.
            if any(leaf is parent for parent in parents):
                continue
            path = (*parents, leaf)
            for field in dataclasses.fields(leaf):
                yield from _index_tensors(getattr(leaf, field.name), path)


def _tensor_index_class(
    tensor: torch.Tensor, index_limit: int | None, *, use_strides: bool = True
) -> int:
    # Class 2 needs wide storage indexes. Class 1 has no elements, but one
    # dimension can still supply a live independent grid axis.
    limit = 2**31 - 1 if index_limit is None else index_limit
    numel = tensor.numel()
    if numel > limit:
        return 2
    if numel == 0:
        return int(any(s > limit for s in tensor.size()))
    if (
        index_limit is None
        and use_strides
        and tensor.layout is torch.strided
        and not tensor.is_nested
        # Checking contiguity can guard each symbolic size against 1,
        # rejecting e.g. a Metal export at (1, 50) captured at (32, 20).
        # Compute the offset directly in that case.
        and (tensor._has_symbolic_sizes_strides or not tensor.is_contiguous())
    ):
        # For a (5, 64) view with stride (2**29, 1), Int32(row) * 2**29
        # wraps at row 4. An explicit dtype keeps its coordinate width,
        # e.g. for descriptors that widen only the fallback pointer offset.
        # Offsets start at the view's pointer, which includes storage_offset.
        last = sum(
            (size - 1) * stride
            for size, stride in zip(tensor.size(), tensor.stride(), strict=True)
        )
        if last > limit:
            return 2
    return 0


def _dynamic_tensor_width_key(
    tensor: torch.Tensor, index_limit: int | None, *, use_strides: bool = True
) -> int:
    if index_limit is not None and index_limit >= 2**63 - 1:
        return 0  # Every PyTorch dimension and numel fit, including symbolic ones.
    # Automatic indexing uses Int64 for either kind of wide tensor. A fixed
    # dtype distinguishes a wide empty grid from unrepresentable storage.
    try:
        width_class = _tensor_index_class(tensor, index_limit, use_strides=use_strides)
    except RuntimeError:  # unbacked SymInt
        width_class = 2
    return bool(width_class) if index_limit is None else width_class


class _EndlessArgumentError(TypeError):
    """The refusal that ``_endless_argument_error`` builds: a ``TypeError``
    to a caller, and a class of its own for the two places of this module
    that tell it from every other ``TypeError``, an application's among
    them: the fast key, which gives None for it, and the base key, which
    marks the one that a ``key=`` function raised
    (``_KEY_FUNCTION_ERROR``)."""


def _endless_argument_error(
    kernel_name: str, parameter: str | None
) -> _EndlessArgumentError:
    """The refusal of an argument whose read reached Python's recursion
    limit: a value that holds itself (a list appended to itself; a dict,
    tuple or dataclass that holds a list which holds it; two values that
    hold each other), as the argument, in a container, in a closure cell or
    as a default of a function argument, or one nested deeper than the
    limit lets a read go.  A function whose closure cells or defaults come
    back to it does not get here: ``_function_key`` refuses it by name
    (``_FunctionWalk``).

    A read can reach the limit in the specialization key, the walks for
    aliases, the device and index widths, the walk for symmetric-memory
    tensors in a process group, the typing of an argument at the start of
    the compile, or a constexpr's hash or ``==`` during key lookup.
    ``_index_tensors`` tracks dataclasses on its path so typing can report
    a cycle through one by parameter name. Other containers, e.g. a list
    that holds itself, can still reach the limit in the index-width walk.

    Such an argument is not compiled for.  ``parameter`` names the
    argument where the read was of one argument (its key, its typing).
    It is None where the read takes the arguments together (``Kernel._endless_read``)."""
    if parameter is None:
        which = "arguments"
        what = "one of them holds itself or holds a value that does, or is"
    else:
        which = f"argument {parameter!r}"
        what = "it holds itself or holds a value that does, or it is"
    return _EndlessArgumentError(
        f"unsupported {which} of kernel {kernel_name!r}: {what} nested too "
        "deep to read. A read of the arguments goes through a container's "
        "items, a dataclass's fields and a function's closure cells and "
        "defaults level by level, and this one reached Python's recursion "
        "limit. Pass a value that does not hold itself and is not nested "
        "this deep."
    )


# Set on an error of the application's ``key=`` function that this module
# would otherwise take for its own: a ``RecursionError``, or the refusal
# that a kernel called inside the function raised.  The function is the
# application's code and not a read of the arguments by this module: its
# error stays what it raised, from the one call (``Kernel._endless_read``).
_KEY_FUNCTION_ERROR = "_helion_key_function_error"


def _resolve_index_widths(
    settings: Settings, args: Sequence[object]
) -> tuple[torch.dtype, bool]:
    dtype = settings.index_dtype
    limit = None if dtype is None else torch.iinfo(dtype).max
    use_strides = get_backend_class(settings.backend).indexes_strided_inputs
    width_class = 0

    for tensor in _index_tensors(args):
        try:
            width_class = max(
                width_class, _tensor_index_class(tensor, limit, use_strides=use_strides)
            )
        except RuntimeError:  # unbacked SymInt
            if dtype is None:
                width_class = 2
        if width_class == 2:
            break

    if dtype is None:
        return (torch.int64 if width_class else torch.int32), False
    if width_class == 2:
        raise exc.InputTensorNumelExceedsIndexType(index_dtype=dtype)
    return dtype, width_class == 1


def _argument_device_is_fixed(args: Sequence[object]) -> bool:
    """Whether the device ``_device_specialization_key`` keys is the same for
    every insertion order of ``args``' dicts and every current device.

    True when every tensor and ``torch.device`` that ``_find_device`` can
    reach is one device, and that device is indexed (or has no index to
    resolve).  The fast-key prefix sorts dict entries, so with several devices
    a dict's insertion order can change which one is found first.  ``args``
    are arguments ``_fast_dispatch_key`` admits: every value has an exact
    type or is a namedtuple or a dataclass, so these checks walk what
    ``_find_device``'s ``isinstance`` checks do (a namedtuple's items, but
    neither a ``ConstExpr``'s value nor a dataclass's fields).
    """
    device: torch.device | None = None
    pending = list(args)
    while pending:
        value = pending.pop()
        value_type = type(value)
        if value_type is torch.Tensor or value_type is torch.nn.Parameter:
            value_device = cast("torch.Tensor", value).device
        elif value_type is torch.device:
            value_device = cast("torch.device", value)
        else:
            if value_type is tuple or value_type is list:
                pending.extend(cast("Sequence[object]", value))
            elif value_type is dict:
                pending.extend(cast("dict[object, object]", value).values())
            elif isinstance(value, tuple) and not isinstance(value, ConstExpr):
                pending.extend(value)
            continue
        if device is None:
            device = value_device
        elif value_device != device:
            return False
    return device is None or not _follows_current_device(device)


def _dict_devices_differ(mapping: dict[object, object]) -> bool:
    """Whether the insertion order of ``mapping`` decides which device the
    lookup takes from it: the values that ``_find_device`` can reach in it
    are on more than one device.  (Of the types that the fast key and the
    prepared guard admit, as in ``_argument_device_is_fixed``, which walks
    the values where one of them is a container, a namedtuple among them,
    and which also counts one accelerator device without an index as open
    there.)
    """
    first: torch.device | None = None
    for value in mapping.values():
        value_type = type(value)
        if value_type is torch.Tensor or value_type is torch.nn.Parameter:
            device = cast("torch.Tensor", value).device
        elif value_type is torch.device:
            device = cast("torch.device", value)
        elif (
            value_type is tuple
            or value_type is list
            or value_type is dict
            or (isinstance(value, tuple) and not isinstance(value, ConstExpr))
        ):
            return not _argument_device_is_fixed(tuple(mapping.values()))
        else:
            continue
        if first is None:
            first = device
        elif device != first:
            return True
    return False


def _device_lookups_are_open(lookups: list[object]) -> bool:
    """Whether what ``_nested_fast_dispatch_key`` collected leaves the device
    of a call open: an accelerator device without an index, or a dict whose
    order decides among several devices."""
    for lookup in lookups:
        if type(lookup) is torch.device or _dict_devices_differ(
            cast("dict[object, object]", lookup)
        ):
            return True
    return False


def _argument_device(args: Sequence[object]) -> torch.device | None:
    """The device that the lookup of a call of ``args`` finds first
    (``_find_device``), as the arguments give it; None without one."""
    try:
        return _find_device(args)
    except exc.NoTensorArgs:
        return None


def _resolved_argument_device(args: Sequence[object]) -> torch.device | None:
    """The device of a call of ``args`` as its full key takes it: the first
    that the lookup finds, an accelerator without an index
    (``torch.device("cuda")`` ahead of every tensor) resolved against the
    device that is current at the call (``_canonicalize_argument_device``).

    The base signature holds the hardware key of the target (including
    ROCm architecture and CU count), and the compiler facts its SM count
    (``_device_specialization_key``, ``_CompilerSeedSpecializationExtractor``).
    The values of the arguments do not fix it where it follows the current
    device, or where a dict's insertion order decides which of several
    devices the lookup finds.
    """
    return _canonicalize_argument_device(_argument_device(args))


def _device_specialization_key(
    args: Sequence[object],
    *,
    backend: str,
    compiler_heuristics_enabled: bool,
) -> tuple[
    str | None,
    tuple[int, int] | None,
    tuple[tuple[str, str | None], ...],
]:
    """Return the recursive argument device key used by bound-kernel caching.

    `_find_device` intentionally searches tensors and bare `torch.device`
    objects inside supported containers to match binding device selection.
    CUDA capability, ROCm architecture and CU count, and targets used by
    compiler promotion heuristics split entries. On XPU the model also
    sets the minimum dot tile even with heuristics disabled. Compatible
    devices can share a binding.
    """
    try:
        device = _canonicalize_argument_device(_find_device(tuple(args)))
    except exc.NoTensorArgs:
        return None, None, ()
    promotion_key = (
        compiler_promotion_specialization_key(backend, device)
        if compiler_heuristics_enabled
        else ()
    )
    device_type = device.type
    if device_type == "xpu":
        # The Intel backend selects its minimum dot tile from the device
        # properties. The fast key already includes the resolved ordinal,
        # but a new ordinal can still hit an old binding on the slow path.
        model, product = xpu_model(device)
        promotion_key = (("xpu_model", model), ("xpu_product", product), *promotion_key)
    elif (
        torch.version.hip is not None
        and device_type == "cuda"
        and device.index is not None
        and (arch := _amd_base_arch_for_index(device.index)) is not None
    ):
        # ROCm can report the same major/minor pair for architectures
        # with different tuning domains, including GFX9 APUs without MFMA.
        count = torch.cuda.get_device_properties(device.index).multi_processor_count
        promotion_key = (("amd_arch", arch), ("amd_cus", str(count)), *promotion_key)
    return device_type, target_device_capability(device), promotion_key


@dataclasses.dataclass
class OutputCodeOptions:
    """Options for :meth:`BoundKernel.to_code`.

    Passing ``options=None`` (the default) keeps ``to_code``'s original behavior.

    Attributes:
        allow_helion_deps: When ``False``, emit a self-contained module that does
            not import ``helion`` at runtime -- the dependency-free launcher is
            inlined (and any in-kernel runtime helpers are embedded) so the only
            deps are ``torch`` + the backend DSL.
        jax_fn: Pallas only. When ``True``, emit a module whose entrypoint operates
            on ``jax.Array`` inputs instead of TorchTPU tensors. Orthogonal to
            ``allow_helion_deps``: combine with ``allow_helion_deps=False`` for a
            pure-JAX module (launch core inlined), or leave ``allow_helion_deps=True``
            to import the launch core from helion.
    """

    allow_helion_deps: bool = True
    jax_fn: bool = False


class Kernel(Generic[_R]):
    # A later graph capture without callbacks must not take an eager
    # choice made before the application removed the filter or timer.
    _has_callback_selection: bool = False
    # Initial callback fingerprint shared by the shapes of one AOT sweep.
    _aot_measurement_callbacks: _MeasurementCallbacks | None = None

    def __init__(
        self,
        fn: Callable[..., _R],
        *,
        configs: Sequence[ConfigLike] | None = None,
        settings: Settings | None,
        key: Callable[..., Hashable] | None = None,
        cute_structural_policy: CuteStructuralPolicyRequest = DEFAULT_STRUCTURAL_POLICY,
    ) -> None:
        """
        Initialize the Kernel object.  This is typically called from the `@helion.kernel` decorator.

        Args:
            fn: The function to be compiled as a Helion kernel.
            configs: A list of configurations to use for the kernel.
            settings: The settings to be used by the Kernel. If None, a new `Settings()` instance is created.
            key: Optional callable that adds a hashable component to the
                specialization key. See :func:`~helion.kernel` for how it receives defaults.
        """
        super().__init__()
        assert isinstance(fn, types.FunctionType)
        assert_no_conflicts(fn)
        self.name: str = fn.__name__
        # pyrefly: ignore [read-only]
        self.fn: types.FunctionType = fn
        self._kernel_source: str | None = None
        self.signature: inspect.Signature = inspect.signature(fn)
        self.settings, selected_configs, self._cute_structural_policy = (
            select_structural_policy(
                settings or Settings(), configs or [], cute_structural_policy
            )
        )
        # The ``settings.backend`` that ``_validate_structural_policy`` last
        # accepted for a policy-bound kernel, and the backend registry's
        # generation at the time (a backend registered again under the same
        # name defines other policy classes).
        self._structural_policy_backend: str | None = None
        self._structural_policy_generation = -1
        self._key_fn: Callable[..., Hashable] | None = key
        # Whether the kernel declares distributed intent via an hl.ProcessGroupName
        # argument. Computed once so the per-call is_distributed check stays cheap
        # on the dispatch hot path (avoids re-running inspect.signature). See #3024.
        self._declares_process_group: bool = kernel_declares_process_group(fn)
        # The cache key holds what the bindings' code depends on: argument
        # overlap where the barrier walks order overlapping arguments.
        self._keys_storage_aliases: bool = get_backend(
            self.settings.backend
        ).orders_overlapping_inputs
        self.configs: list[Config] = [
            # pyrefly: ignore [bad-argument-type]
            Config(**config) if isinstance(config, dict) else config
            for config in selected_configs
        ]
        self._bind_lock = threading.RLock()
        self._specialize_extra_lock = threading.Lock()
        self._bound_kernels: dict[BoundKernelInMemoryCacheKey, BoundKernel] = {}
        self._opaque_bindings: OrderedDict[BoundKernel, None] = OrderedDict()
        # Fresh traces cannot share bounds, but compatible frontend programs can
        # keep an explicitly selected configuration. No inputs or launchers live
        # here, and the fixed bound avoids growth from arbitrary Python branches.
        # They have a lock of their own: a lowering of Inductor asks for one with
        # Dynamo's compile lock held, for which an eager bind may wait that holds
        # ``_bind_lock``.
        self._fresh_selections: OrderedDict[Hashable, tuple[Config, bool]] = (
            OrderedDict()
        )
        self._fresh_selections_lock = threading.Lock()
        self._warned_fresh_selection = False
        self._warned_uncovered_specializations: set[str] = set()
        # Fast dispatch cache: maps a cheap, fine-grained argument key (exact
        # dtype/shape/stride/device per tensor) directly to a BoundKernel,
        # skipping the full specialization-key machinery on repeat calls.
        # Where ``_dispatch_cache_is_bounded``, the ``_DISPATCH_CACHE_SIZE``
        # keys used last stay: a store, or a hit of ``__call__``'s dispatch
        # path under ``_bind_lock``, moves its key to the end.  Nothing else
        # moves one: not a call that a prepared call serves, the lock-free
        # hit of a kernel with ``key=``, or a hit under ``torch.compile``
        # capture.  Elsewhere every key stays and none moves.
        self._dispatch_cache: dict[Hashable, BoundKernel] = {}
        # Fast-key prefix -> the schema it resolves to (``_FastDispatchSchema``),
        # so repeat ``_fast_dispatch_key`` calls skip the base specialization
        # key and the extractors exact metadata implies.  Entries are valid for
        # one ``_specialization_generation``; every generation bump drops them.
        # The ``_DISPATCH_CACHE_SIZE`` prefixes stored last stay (a hit moves
        # none: the memo is read without a lock).
        self._fast_dispatch_schemas: dict[
            tuple[Hashable, ...], _FastDispatchSchema
        ] = {}
        # The prepared calls of the latest specializations, the most recently
        # used first (``_prepared_calls``): a kernel called with several
        # specializations in turn (a backward's two matmuls) finds each one's
        # without building a guard again.  The first
        # ``_PREPARED_CALL_FRONT_SIZE`` of them are the front, the rest the
        # back, which holds any only behind a full front; each is in one of
        # the two, once.  Each tuple is replaced, never mutated, and only
        # under ``_bind_lock``, so the eager fast path reads them without one.
        self._prepared_front: tuple[_PreparedCall, ...] = ()
        self._prepared_back: tuple[_PreparedCall, ...] = ()
        # The back by hint (``_prepared_hint``): each bucket holds the back's
        # prepared calls of its hint in the back's order, the most recently
        # used first, and no bucket is empty.  Updated in place under
        # ``_bind_lock``, before the tuples; the eager fast path reads it
        # without one.
        self._prepared_index: dict[Hashable, tuple[_PreparedCall, ...]] = {}
        # The argument positions whose element counts the hint holds: those
        # of the plain tensors of the first prepared call, set once, under
        # ``_bind_lock``, before its hint is read.
        self._prepared_hint_positions: tuple[int, ...] | None = None
        # Signature -> its published extractor list.  Writers either fill a
        # slot that has had no list or bump ``_specialization_generation``,
        # and a published list is replaced, never mutated in place: memoized
        # fast dispatch schemas (and any cache keyed by a list's id(), which
        # must also hold the list) rely on both.  A list is taken away with
        # a bump as well (``reset``, ``_renew_default_codes``), and so is
        # the slot filled that a renewal emptied (``_renewed_signatures``).
        self._specialize_extra: dict[
            Hashable, list[Callable[[Sequence[object]], Hashable]]
        ] = {}
        self._compiler_seed_specialize_extra: dict[
            Hashable, tuple[_CompilerSeedSpecializationExtractor, ...]
        ] = {}
        self._specialization_aliases: dict[
            tuple[Hashable, ...], _SpecializationAlias
        ] = {}
        # A key= function can distinguish an omitted default from the same
        # value passed explicitly. Once seen at an arity, dispatch that arity
        # with its defaults. A warm hit still evaluates the callback once,
        # and uses the canonical schema even as it gains new specializations.
        self._custom_key_defaults: dict[int, tuple[object, ...]] = {}
        # The signatures whose published list a renewal of the default
        # codes took away (``_renew_default_codes``), until a bind publishes
        # a list for them again.  That bind advances the generation
        # (``_bind``).  A call of such a signature that was past its own
        # bind when the list went, on another thread, can have computed its
        # fast key since: at the generation that the renewal left, and with
        # no schema, so without the extras and their guards.  Filled in
        # silence, the slot would leave that key current.  Until then
        # ``specialization_key`` keys a call of such a signature as the
        # call that passes its defaults.
        self._renewed_signatures: set[Hashable] = set()
        self._specialization_generation = 0
        self._reset_generation = 0
        self._has_specialization_extras = False
        # Whether a binding of this kernel has a call that takes a record
        # the fast key reads (``CompileEnvironment.call_input_records_keyed``).
        # The per-call guard such an input had was a specialization extra,
        # which sent the direct calls of every binding of the kernel through
        # its cache; they still go there (``BoundKernel._binding_of_call``).
        self._has_keyed_call_records = False
        # What the bindings of a signature keyed from their traces, by
        # descriptor (``BoundKernel._described_specialize_extra``), with the
        # extractor that the schema holds for it, so each is keyed once: the
        # first binding of a signature publishes its own
        # (``_create_bound_kernel_cache_key``), and a later one adds what
        # the signature lacks (``_extend_bind_specializations``).  A schema
        # that code generation published ahead of every bind holds none
        # (``_publish_guard_facts``).
        self._bind_specialization_descriptors: dict[
            Hashable, dict[Hashable, Callable[[Sequence[object]], Hashable]]
        ] = {}
        # The signatures whose schema a later binding changed at its bind:
        # with a compiler fact (``_extend_compiler_seed_specializations``)
        # or with what its trace keys (``_extend_bind_specializations``).
        # Later than the schema: the first binding of a signature is one
        # where code generation published the schema ahead of it.
        # A key of such a signature that outlives the process names its
        # extras (``_extra_result_namer``).
        self._bind_extended_signatures: set[Hashable] = set()
        # Descriptors of the input-value specializations a backend registered
        # from generated code (``Backend.after_codegen`` / ``after_compile``),
        # per signature, so each is keyed once.
        self._cute_grouped_static_tail_extra_descriptors: dict[
            Hashable, set[Hashable]
        ] = {}
        self._cute_reduction_extent_descriptors: dict[Hashable, set[Hashable]] = {}
        # The extractor that keys each such descriptor, per signature: a code
        # generation that derives the descriptor again outside a call checks
        # what it read against the binding's key
        # (``BoundKernel._extend_descriptor_specializations``).
        self._late_descriptor_extractors: dict[
            Hashable, dict[Hashable, Callable[[Sequence[object]], Hashable]]
        ] = {}
        if any(
            param.kind
            in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            for param in self.signature.parameters.values()
        ):
            raise TypeError(
                f"Kernel({self.name}) cannot have *args, **kwargs, or keyword-only arguments"
            )

        self._annotations: list[object] = []
        for param in self.signature.parameters.values():
            ann = param.annotation
            if isinstance(ann, str) and re.search(r"constexpr", ann, re.IGNORECASE):
                self._annotations.append(ConstExpr)
            else:
                self._annotations.append(ann)
        # The positions of the parameters annotated ``hl.constexpr``.  The
        # trace takes their arguments as they are and lifts no cell of a
        # function among them, so the exact metadata of a call's inputs
        # leaves those cells out (``_input_tensor_metadata``).
        self._constexpr_params: frozenset[int] = frozenset(
            index
            for index, annotation in enumerate(self._annotations)
            if annotation is ConstExpr
        )

        # Cache the number of parameters to avoid accessing self.signature.parameters
        # during torch.compile tracing.
        self._num_params: int = len(self.signature.parameters)
        # A call with fewer arguments than this leaves out a default whose
        # part of the signature is not the same in every call
        # (``_default_key_is_fixed``), so that no signature of the arguments
        # that it gives could stand for it.  It is bound, keyed and
        # dispatched as the call that passes its defaults.
        self._keyed_default_args: int = self._count_keyed_default_args()
        # The functions among the defaults that key by their code objects
        # (``_default_functions``), each once for a parameter, with the
        # position of that parameter and the code object that the function
        # had when this was last read.  A call that leaves
        # such a function out keeps a signature of its own
        # (``_default_key_is_fixed``), which holds nothing of the function,
        # where the signature of the call that passes it holds the code
        # object.  So the alias of that call, the bindings that the cache
        # holds under its signature and its fast paths are all of the code
        # objects recorded here.  The bind that gives the call its alias
        # sees to that (``_keyed_over_default_codes``), and each path that
        # serves such a call compares the record with what the functions
        # hold now (``_default_codes_hold``): a prepared call of the kernel
        # or of a binding in its guard (``_make_prepared_arg_guard``),
        # ``__call__`` ahead of the dispatch cache,
        # ``_prepare_dispatch_entry``, ``_bind``, which then makes the alias
        # anew (``_renew_default_codes``), and ``specialization_key``.
        # The comparison is ``function.__code__ is code``, by identity.  It
        # costs the same for a code object of any size and cannot take one
        # code object for another, where the hash and the ``==`` of a code
        # object are computed from its bytecode, constants and names on
        # each call; and a hash that is kept for the function would be one
        # more thing that an assignment to ``__code__`` leaves stale.  (An
        # equal code object that is another object costs one renewal, which
        # finds the binding again: the signature of the call that passes
        # the function compares code objects by value.)  Reading
        # ``__code__`` raises an audit event (``object.__getattr__``), so
        # each comparison also runs the audit hooks of the process, as the
        # check of a function that a call passes does.  Empty for a kernel
        # without such a default, whose calls compare nothing.
        self._default_codes: tuple[
            tuple[int, types.FunctionType, types.CodeType], ...
        ] = self._read_default_codes()
        self._normalize_args_plans: dict[
            tuple[int, tuple[str, ...]],
            tuple[tuple[object, ...], tuple[int, ...]] | None,
        ] = {}

        # Expose function attributes for compatibility with torch.library.custom_op
        # These are set as instance attributes to allow the Kernel to be used
        # as if it were a regular function for introspection purposes
        functools.update_wrapper(self, fn)
        # Manually add function-specific attributes not copied by update_wrapper
        self.__globals__ = fn.__globals__
        self.__code__ = fn.__code__
        self.__defaults__ = fn.__defaults__
        self.__kwdefaults__ = fn.__kwdefaults__

        # Opt-in: register the torch.compile(backend="tpu") capture op now, so an
        # annotated/functional/benchmark-free Pallas kernel is captured with zero
        # warm-up (like a hand-written custom_op). None if it must use first-call
        # registration (unannotated, mutating, or autotuning among configs=[...]).
        self._capture_op: Callable[..., Any] | None = None
        if self.settings.backend == "pallas" and _TPU_COMPILE_CAPTURE:
            from .pallas._tpu_compile_capture import register_decoration_op

            self._capture_op = register_decoration_op(self)

    def _count_keyed_default_args(self) -> int:
        """The number of arguments below which a call leaves out a default
        whose part of the signature is not the same in every call
        (``_default_key_is_fixed``), as the defaults are now."""
        return max(
            (
                index + 1
                for index, param in enumerate(self.signature.parameters.values())
                if param.default is not inspect.Parameter.empty
                and not _default_key_is_fixed(param.default)
            ),
            default=0,
        )

    def _read_keyed_default_args(self) -> int:
        """Classify the defaults again and return ``_keyed_default_args``,
        which the call paths compare with.  The bind of a call that leaves
        a default out does, before it gives the call a signature of its
        own: a function default can be given defaults of its own between
        the kernel's decoration and that bind.  (After it they change
        nothing that the kernel computes: the bind traced a call of the
        function that needed none.)

        Where the count grows, the calls that it now covers had signatures
        of their own until this reading, and fast paths can be of them:
        the kernel's prepared calls, the prepared call of a binding, the
        dispatch of a keyed kernel.  The specialization generation is
        advanced, which retires them (``_PreparedCall.matches``), so that
        such a call goes on to the binding that ``bind`` gives it from now
        on, that of the call with its defaults.  Their entries of the
        dispatch cache are not looked up again: ``__call__`` adds the
        defaults first, and ``_prepare_dispatch_entry`` refuses a call
        that was on its way without them.

        The reading is one step under the bind lock, which the fast paths
        are published under: ``specialization_key`` reads outside a bind,
        and what it read before another reading must not be what it
        writes after it."""
        with self._bind_lock:
            keyed = self._count_keyed_default_args()
            if keyed > self._keyed_default_args:
                with self._specialize_extra_lock:
                    self._specialization_generation += 1
                    self._fast_dispatch_schemas = {}
            self._keyed_default_args = keyed
        return keyed

    def _read_default_codes(
        self,
    ) -> tuple[tuple[int, types.FunctionType, types.CodeType], ...]:
        """``_default_codes`` as the defaults are now, in the order of the
        parameters.  The parameters annotated ``hl.constexpr`` are left
        out: the signature of a call holds the argument of such a
        parameter by its own equality (``_constexpr_key``), a function by
        its identity, so no code object is in it for a call that passes
        the function either."""
        return tuple(
            (index, function, function.__code__)
            for index, param in enumerate(self.signature.parameters.values())
            if index not in self._constexpr_params
            for function in _default_functions(param.default)
        )

    def _default_codes_hold(self, given: int) -> bool:
        """Whether every function that a call of ``given`` arguments leaves
        out among its defaults has the code object that ``_default_codes``
        records for it, so that the alias and the fast paths of the call
        are of the functions as they are now."""
        for position, function, code in self._default_codes:
            if position >= given and function.__code__ is not code:
                return False
        return True

    def _alias_matches_arguments(
        self,
        signature: tuple[Hashable, ...],
        canonical: tuple[Hashable, ...],
        normalized: tuple[object, ...],
        given: int,
    ) -> bool:
        """Compare the shared parts of two _base_specialization_key results.

        Reading a key can run caller code that changes the arguments.
        Drop just the trailing defaults, preserving the alias partition,
        device and distribution. The caller checks the custom key
        separately to track function defaults even for distinct keys.
        """
        if self._key_fn is not None:
            signature, canonical = signature[:-1], canonical[:-1]
        prefix = int(self.cute_structural_policy is not None)
        shorter = canonical[: prefix + given] + canonical[prefix + len(normalized) :]
        if signature[-3] is None and signature[-2] is None:
            # A fixed default may be the only device of the call.
            # Query the defaults alone, never reread a passed argument.
            device, capability, hardware = _device_specialization_key(
                normalized[given:],
                backend=self.settings.backend,
                compiler_heuristics_enabled=not self.settings.disable_autotuner_heuristics,
            )
            if device is not None:
                signature = (
                    *signature[:-3],
                    device,
                    capability,
                    *((hardware,) if hardware else ()),
                    signature[-1],
                )
        return signature == shorter

    def _alias_matches_custom_key(
        self,
        short: Hashable,
        full: Hashable,
        normalized: tuple[object, ...],
        given: int,
    ) -> bool:
        # Match dictionary semantics, including identity and the hash
        # check before calling a user-defined equality operator.
        if short is full or (hash(short) == hash(full) and short == full):
            return True
        if type(short) is not tuple or type(full) is not tuple:
            return False

        from ..autotuner.aot_kernel import HeuristicKeyFunction
        from ..autotuner.aot_kernel import extract_shape_features

        # The built-in AOT fallback adds a feature for each scalar
        # default. Complete its sorted feature tuple from the defaults
        # alone. Never infer agreement for a user key or a selector.
        key = self._key_fn
        if (
            type(key) is not HeuristicKeyFunction
            or key.user_key is not None
            or any(model.key is not None for model in tuple(key._models.values()))
        ):
            return False
        defaults = extract_shape_features((None,) * given + normalized[given:])
        return tuple(sorted((*short, *defaults.items()))) == full

    def _require_custom_key_defaults(
        self, given: int, normalized: tuple[object, ...]
    ) -> None:
        # A key can agree for one group of inputs and disagree for
        # another, even at the same short signature. Retire all aliases
        # of this arity, including their cached guard results.
        if given in self._custom_key_defaults:
            return
        retired = {
            short: alias
            for short, alias in self._specialization_aliases.items()
            if self._num_params - len(alias.trailing_defaults) == given
        }
        if retired:
            self._retire_aliases(retired, defaults=normalized[given:])
        else:
            self._custom_key_defaults[given] = normalized[given:]

    def _alias_extractors(
        self,
        signature: tuple[Hashable, ...],
        canonical: tuple[Hashable, ...],
        normalized: tuple[object, ...],
        given: int,
        renewed: bool,
    ) -> list[Callable[[Sequence[object]], Hashable]] | None:
        """Return the shorter signature's extractors, or None to skip caching.

        After an arity mismatch, only an omitted function still needs a
        record so its next code change retires the empty schema
        (``_renew_default_codes``). It never serves as a lookup alias.
        """
        previous = self._specialization_aliases.get(signature)
        if given in self._custom_key_defaults:
            if previous is not None or not any(
                position >= given for position, _, _ in self._default_codes
            ):
                return None
            self._specialization_aliases[signature] = _SpecializationAlias(
                self._specialize_extra, None, normalized[given:]
            )
            # Install a renewal record. As in _create_bound_kernel_cache_key,
            # retire fast keys before removing a renewal mark.
            with self._specialize_extra_lock:
                self._specialize_extra[signature] = []
                if renewed:
                    self._specialization_generation += 1
                    self._fast_dispatch_schemas = {}
                    self._renewed_signatures.discard(signature)
            return None
        if previous is None:
            previous = self._specialization_aliases[signature] = _SpecializationAlias(
                self._specialize_extra, canonical, normalized[given:]
            )
        elif previous.canonical_signature != canonical:
            return None
        return [previous] if self._specialize_extra.get(canonical) else []

    def _keyed_over_default_codes(self, bound: BoundKernel, given: int) -> bool:
        """Whether ``bound``, the binding of a call with all its arguments,
        is keyed over the code objects that ``_default_codes`` records for
        the functions that a call of ``given`` arguments leaves out.

        ``_bind`` compares the record with the functions before it keys
        such a call with its defaults, and the key reads the functions
        again.  An assignment to a ``__code__`` on another thread between
        the two gives a binding of a code object that the record does not
        hold; and where the assignment is taken back afterwards, every
        later comparison of the record with the function passes.  So the
        signature of ``bound`` is what is compared here, before the call
        gets an alias for it or an entry under its own signature.

        By value: the cache finds a binding by the value of its signature,
        so that after an assignment of an equal code object that is another
        object, the binding of the call is one that was keyed with the
        object before it.

        In every place of the function: the record has a function once,
        and the signature read its code object once for each place of the
        function in a tuple default, through each of the tuples that lead
        to it (``_sequence_key``).  So the default and its part of the
        signature are walked together here, by path as the key was read
        (``KNOWN_GAPS.md``, ``shared-holders-keyed-per-path``): in the bind
        that read that key, and in no call that is served without one.
        """
        recorded: dict[int, dict[types.FunctionType, types.CodeType]] = {}
        for position, function, code in self._default_codes:
            if position >= given:
                recorded.setdefault(position, {})[function] = code
        if not recorded:
            return True
        defaults = [param.default for param in self.signature.parameters.values()]
        for position, codes in recorded.items():
            pending: list[tuple[object, Any]] = [
                (defaults[position], bound._keyed_argument(position))
            ]
            while pending:
                value, keyed = pending.pop()
                value_type = type(value)
                if value_type is tuple:
                    pending.extend(
                        zip(cast("tuple[object, ...]", value), keyed[1], strict=True)
                    )
                elif value_type is types.FunctionType:
                    code = codes.get(cast("types.FunctionType", value))
                    if code is not None and keyed != code:
                        return False
        return True

    def _renew_default_codes(self) -> None:
        """Retire what stands for a code object that a function default no
        longer has, and record the code objects as they are now
        (``_default_codes``).  Called under the bind lock, by the bind of a
        call that leaves such a function out.

        An alias that leaves the function out resolves its signature to a
        binding that was traced over the old code.  It goes, with the
        schema that is published for its signature, with the bindings that
        the cache holds under that signature and with the dispatch entries
        of the bindings of the signature that it resolved to.  The bind
        then finds no schema for the arguments as they are given: it binds
        the call that passes its defaults, whose key holds the code as it
        is now, and makes the alias for that.  The binding of the old code
        stays in the cache under its own key, for a function that gets its
        code back.

        A published list goes, so the specialization generation advances,
        which retires the memoized fast keys, the prepared calls of the
        kernel and of its bindings, and the dispatch of a keyed kernel
        (``_PreparedCall.matches``).  The lists of every alias that leaves
        the function out go, not only that of the call which is bound, and
        each of those signatures is without one until its own next bind.
        A call of one of them that is past its bind on another thread
        computes its fast key from no schema meanwhile, at the generation
        that this leaves.  So the signatures are remembered
        (``_renewed_signatures``), and the bind that publishes a list for
        one of them advances the generation again.

        The functions are read once, first, and that reading is stored
        last.  What goes and what the record becomes are then of the same
        code objects: a function that another thread assigns after the
        reading keeps a record that it does not agree with, so that the
        aliases which leave it out go with the next bind.  (Read a second
        time for the record, it would be recorded with a code object that
        the aliases which leave it out were not made for, and every later
        comparison would pass.)  And the record is stored last: until
        then a comparison outside the bind lock (``__call__``, a prepared
        call) fails, and by then nothing of the old code is left to
        serve.
        """
        renewed = self._read_default_codes()
        # By parameter and function, not by their place in the record: a
        # function can have come into the record or left it since (the mark
        # of an API function is an attribute that the caller can assign).
        before = {
            (position, function): code
            for position, function, code in self._default_codes
        }
        now = {(position, function): code for position, function, code in renewed}
        stale = sorted(
            {
                position
                for position, function in before.keys() | now.keys()
                if before.get((position, function)) is not now.get((position, function))
            }
        )
        if not stale:
            return
        # What goes is selected before anything changes.  The selection
        # hashes and compares signatures, which hold what a ``key=`` function
        # returned: one that does not end is the refusal of the bind
        # (``_bind``), and leaves the kernel as it was.
        retired = {
            signature: alias
            for signature, alias in self._specialization_aliases.items()
            # An alias leaves out the parameters from this position on.
            if self._num_params - len(alias.trailing_defaults) <= stale[-1]
        }
        self._retire_aliases(retired)
        self._default_codes = renewed

    def _retire_aliases(
        self,
        retired: dict[tuple[Hashable, ...], _SpecializationAlias],
        *,
        defaults: tuple[object, ...] | None = None,
    ) -> None:
        """Remove short entries while retaining the canonical bindings.

        A default-code change can republish these signatures, so mark the
        emptied slots. An arity that now always passes its defaults never
        publishes a short binding again.
        """
        canonical = {alias.canonical_signature for alias in retired.values()}
        bound_keys = [
            key for key in self._bound_kernels if key.specialization_key in retired
        ]
        fast_keys = [
            fast_key
            for fast_key, cached in self._dispatch_cache.items()
            if cached._base_spec_key in canonical
        ]
        # The marks as they will be, in a set of their own: it compares
        # the signatures with those marked before, and nothing has changed
        # where that does not end.
        marked = (
            self._renewed_signatures.union(retired)
            if defaults is None
            else self._renewed_signatures
        )
        # The marks are made first and the aliases go last, ahead of the
        # record alone.  Should a step below not finish, a signature that
        # lost its list is marked, the record still disagrees with the
        # function, so that the next bind renews again, and what that
        # renewal selects is the aliases that are left: an alias outlives
        # nothing that was kept under its signature.  (A mark on a signature
        # that kept its list costs nothing: ``specialization_key`` keys such
        # a call as the call that passes its defaults.)
        with self._specialize_extra_lock:
            if defaults is not None:
                self._custom_key_defaults[self._num_params - len(defaults)] = defaults
            self._renewed_signatures = marked
            for signature in retired:
                self._specialize_extra.pop(signature, None)
                self._compiler_seed_specialize_extra.pop(signature, None)
            # Removing a published list requires the generation bump.
            self._specialization_generation += 1
            self._fast_dispatch_schemas = {}
        for key in bound_keys:
            del self._bound_kernels[key]
        for fast_key in fast_keys:
            del self._dispatch_cache[fast_key]
        self._prepared_call = None
        for signature in retired:
            del self._specialization_aliases[signature]

    def kernel_source(self) -> str:
        """
        Return the kernel's source text.

        This is the stable identifier across processes/runs, suitable for
        grouping telemetry rows by kernel during analysis.
        """
        if self._kernel_source is None:
            self._kernel_source = inspect.getsource(self.fn)
        return self._kernel_source

    @property
    def _prepared_calls(self) -> tuple[_PreparedCall, ...]:
        """The kept prepared calls, the most recently used first: the front,
        then the back (read under ``_bind_lock``, or where no other thread
        changes them)."""
        return self._prepared_front + self._prepared_back

    @property
    def _prepared_call(self) -> _PreparedCall | None:
        """The most recently used prepared call (``_prepared_calls``)."""
        front = self._prepared_front
        return front[0] if front else None

    @_prepared_call.setter
    def _prepared_call(self, prepared: _PreparedCall | None) -> None:
        """Publish ``prepared`` at the head of the front (under
        ``_bind_lock``); None drops them all.  The front's last goes to the
        head of the back past ``_PREPARED_CALL_FRONT_SIZE``.  The least
        recently used leave past ``_PREPARED_CALL_CACHE_SIZE`` (the back's
        last), and past ``_PREPARED_CALL_BUCKET_SIZE`` of ``prepared``'s
        hint (the last of its bucket, or of the front where the back has
        none of it): one at most, as both bounds held before.  Only the
        buckets that change are filed again."""
        if prepared is None:
            self._prepared_index = {}
            self._prepared_back = ()
            self._prepared_front = ()
            return
        front = self._prepared_front
        back = self._prepared_back
        index = self._prepared_index
        hint = prepared.hint
        # A prepared call has no ``__eq__``: ``in`` (and ``index`` in
        # ``_tuple_without``) find the object itself.  One published again
        # moves to the head.
        if prepared in front:
            front = _tuple_without(front, prepared)
        elif prepared in back:
            back = _tuple_without(back, prepared)
            _unfile_prepared_call(index, prepared)
        filed = index.get(hint, ())
        if (
            len(filed) + sum(other.hint == hint for other in front)
            >= _PREPARED_CALL_BUCKET_SIZE
        ):
            if filed:
                victim = filed[-1]
                back = _tuple_without(back, victim)
                _unfile_prepared_call(index, victim)
            else:
                victim = next(other for other in reversed(front) if other.hint == hint)
                front = _tuple_without(front, victim)
        front = (prepared, *front)
        if len(front) > _PREPARED_CALL_FRONT_SIZE:
            demoted = front[-1]
            front = front[:-1]
            back = (demoted, *back)
            _file_prepared_call(index, demoted)
        if len(front) + len(back) > _PREPARED_CALL_CACHE_SIZE:
            if back:
                victim = back[-1]
                back = back[:-1]
                _unfile_prepared_call(index, victim)
            else:
                # Fewer kept than the front holds (a smaller bound).
                front = front[:-1]
        self._prepared_back = back
        self._prepared_front = front

    def _prepared_hint(self, args: tuple[object, ...]) -> Hashable:
        """Where ``_prepared_index`` files a prepared call of ``args``, and
        where a call of ``args`` that the front refused looks for one: the
        element counts of its arguments at ``_prepared_hint_positions``
        (``torch.Tensor.numel``, which an instance attribute does not
        replace), or None where one of them is not a plain tensor (or is
        missing).  A call can only match a prepared call of its own hint: a
        prepared guard pins the number of arguments, the exact type of each
        and the shape of each tensor.  The hint is a lookup aid only (calls of
        other shapes with the same counts share one); a prepared call found
        under it still has to pass ``matches``.  (Counts, not shapes: half
        the cost, a ``torch.Size`` apiece to build and hash.)

        A strided nested tensor is exactly ``torch.Tensor`` and has an
        element count, so the hint reads it as any tensor.  A call that the
        front refused tries the back only when the walk finds no nested
        tensor in it (``_holds_nested_tensor``, which reads no field of a
        namedtuple or dataclass argument and which ``__call__`` walks once
        the bucket of the call's hint is not empty). A batched nested
        tensor has
        count zero and is identified by its functorch wrapper. The walk
        avoids trying a whole bucket of calls that cannot accept these
        tensors. A metadata error in any individual guard propagates to
        Python through Dynamo's guard manager and counts as a miss, even
        for calls in the front and direct calls of a bound kernel."""
        positions = self._prepared_hint_positions
        if positions is None:
            return None
        counts = []
        try:
            for position in positions:
                arg: Any = args[position]
                # By identity, as ``_fast_dispatch_key`` compares: a type
                # whose metaclass has an ``__eq__`` is not asked.
                arg_type = type(arg)
                if arg_type is not _TENSOR_TYPE and arg_type is not _PARAMETER_TYPE:
                    return None
                counts.append(_TENSOR_NUMEL(arg))
        except IndexError:
            return None
        return tuple(counts)

    def _promote_prepared_call(self, prepared: _PreparedCall) -> None:
        """Move ``prepared``, which a call just took in the front, to its
        head, so the calls of the latest specializations stay
        (``_prepared_calls``).  Only while ``_bind_lock`` is free: a call
        never waits on another thread's compile, and an invalidation holding
        the lock is not undone (a dropped prepared call is not published
        again)."""
        lock = self._bind_lock
        if not lock.acquire(blocking=False):
            return
        try:
            prepared_calls = self._prepared_front
            if prepared in prepared_calls:
                index = prepared_calls.index(prepared)
                self._prepared_front = (
                    prepared,
                    *prepared_calls[:index],
                    *prepared_calls[index + 1 :],
                )
        finally:
            lock.release()

    def _promote_back_prepared_call(self, prepared: _PreparedCall) -> None:
        """Move ``prepared``, which a call just took in the back, to the
        head of the front, whose last goes to the head of the back, as
        ``_promote_prepared_call`` does within the front.  One that another
        call moved to the front, or an invalidation dropped, meanwhile is
        not in the back: nothing moves."""
        lock = self._bind_lock
        if not lock.acquire(blocking=False):
            return
        try:
            back = self._prepared_back
            try:
                position = back.index(prepared)
            except ValueError:
                return
            front = self._prepared_front
            demoted = front[-1]
            index = self._prepared_index
            _file_prepared_call(index, demoted)
            self._prepared_back = (demoted, *back[:position], *back[position + 1 :])
            self._prepared_front = (prepared, *front[:-1])
            _unfile_prepared_call(index, prepared)
        finally:
            lock.release()

    def _drop_prepared_calls_of(self, bound: BoundKernel) -> None:
        """Drop the prepared calls that run ``bound`` (under ``_bind_lock``);
        the others keep their order, the back's first moving up to fill the
        front, and the index files the new back."""
        kept = tuple(
            prepared for prepared in self._prepared_calls if prepared.bound is not bound
        )
        back = kept[_PREPARED_CALL_FRONT_SIZE:]
        index: dict[Hashable, tuple[_PreparedCall, ...]] = {}
        for prepared in reversed(back):
            _file_prepared_call(index, prepared)
        self._prepared_index = index
        self._prepared_back = back
        self._prepared_front = kept[:_PREPARED_CALL_FRONT_SIZE]

    def _validate_structural_policy(self) -> None:
        # Legacy kernels retain their existing mutable Settings behavior. An
        # explicitly policy-bound kernel cannot silently change its IR contract.
        policy = self._cute_structural_policy
        if policy is None:
            return
        settings = self.settings
        # Every call asks, since the settings are mutable.  The backend that
        # the full check last accepted, as it is registered still, and
        # settings that are the policy's need no second policy object.  (The
        # backend's name is read once: the one that is checked is the one
        # that is remembered.)
        backend = settings.backend
        generation = registry_generation()
        if (
            backend == self._structural_policy_backend
            and generation == self._structural_policy_generation
            and policy.matches_settings(settings)
        ):
            return
        policy_type = get_backend(backend).structural_policy_type()
        if policy_type is None:
            raise StructuralPolicyError(
                "A policy-bound Kernel requires a backend with a structural "
                f"policy (the {backend} backend has none)"
            )
        require_same_structural_policy(
            policy_type.from_settings(settings),
            policy,
            context="Kernel settings",
        )
        self._structural_policy_backend = backend
        self._structural_policy_generation = generation

    @property
    def cute_structural_policy(self) -> CuteStructuralPolicy | None:
        """The explicitly selected policy, or None for the unchanged legacy API."""
        return self._cute_structural_policy

    def _default_dtype_key(self) -> tuple[_DefaultDtype, ...]:
        """What the key of a call holds of the default dtype: nothing where the call may
        write a standalone file (``AOTAutotuneCache`` in compile mode), which has one
        program for all of them, the one of the first call."""
        dtype = torch.get_default_dtype()
        if dtype is torch.float32 or (
            os.environ.get("HELION_AOT_MODE", "").lower() == "compile"
            and self._fixed_config_kind() is None
            and not self._selects_given_config()
            # An ``autotuner_fn`` of the application may be a search with that cache.
            and (
                self.settings.autotune_cache == "AOTAutotuneCache"
                or not runs_default_search(self.settings.autotuner_fn)
            )
        ):
            return ()
        return (_DefaultDtype(dtype),)

    def _get_bound_kernel_cache_key(
        self,
        args: tuple[object, ...],
        signature: tuple[Hashable, ...],
        *,
        persistent: bool = False,
    ) -> BoundKernelInMemoryCacheKey | None:
        """The key of the bound kernel cache for ``args``, or None for a
        signature without a schema; with ``persistent`` in the form of a key
        that outlives the process (``_extra_result_namer``), which the cache
        does not hold."""
        from ..autotuner.base_cache import BoundKernelInMemoryCacheKey

        extra_results, compiler_seed_results = self._stable_schema_results(
            args, signature, persistent=persistent
        )
        if extra_results is None or compiler_seed_results is None:
            return None
        return BoundKernelInMemoryCacheKey(
            _without_default_dtype(signature) if persistent else signature,
            extra_results,
            compiler_seed_results=compiler_seed_results,
        )

    def _stable_schema_results(
        self,
        args: Sequence[object],
        signature: tuple[Hashable, ...],
        *,
        persistent: bool = False,
    ) -> tuple[tuple[Hashable, ...] | None, tuple[Hashable, ...] | None]:
        """The results of the extras and of the compiler facts of
        ``signature`` for ``args``, each None where the signature has no
        such schema.

        Both are of one generation of the schemas: a bind that changes one
        of them between two reads (a compiler fact that a later binding
        registers, ``_extend_compiler_seed_specializations``) would pair
        the extras of the schema before it with the facts of the schema
        after it.  With ``persistent`` the extras are those of a key that
        outlives the process (``_extra_result_namer``).
        """
        # Evaluate outside the schema lock because some backend extractors may
        # synchronize device data. Schema changes are finite and retry here.
        while True:
            with self._specialize_extra_lock:
                extra_fns = self._specialize_extra.get(signature)
                extractors = self._compiler_seed_specialize_extra.get(signature)
                generation = self._specialization_generation
                values = self._compiler_seed_values(args, signature)
                namer = (
                    self._extra_result_namer(signature, extra_fns)
                    if persistent and extra_fns is not None
                    else None
                )
            extra_results = (
                None if extra_fns is None else tuple(fn(args) for fn in extra_fns)
            )
            compiler_seed_results = (
                None
                if extractors is None
                else tuple(extractor(values) for extractor in extractors)
            )
            with self._specialize_extra_lock:
                if (
                    self._specialization_generation == generation
                    and self._specialize_extra.get(signature) is extra_fns
                    and self._compiler_seed_specialize_extra.get(signature)
                    is extractors
                ):
                    if namer is not None and extra_results is not None:
                        extra_results = namer(extra_results)
                    return extra_results, compiler_seed_results

    def _extra_result_namer(
        self,
        signature: tuple[Hashable, ...],
        extra_fns: Sequence[Callable[[Sequence[object]], Hashable]],
    ) -> Callable[[tuple[Hashable, ...]], tuple[Hashable, ...]] | None:
        """What turns the results of the schema ``extra_fns`` of
        ``signature`` into the extras of a key that outlives the process (an
        autotune cache key, the workload key of ``autotune_multi``,
        ``specialization_key``), or None where the results are those extras.

        A schema grows in the order in which a process makes its bindings
        and generates their code, so its results alone do not say what they
        are results of.  Two processes that bind the classes of a signature
        in different orders can hold the same results for different
        extractors, and one would read what the other cached for another
        program.  Where a later binding changed the schema at its bind
        (``_bind_extended_signatures``), each result is paired with the
        name of what its extractor keys (None for an extractor that has
        none): equal keys then name equal values.  Such a signature has
        bindings that it would not have without that change, so no key of
        it is one that an earlier version wrote.  A signature that no later
        binding changed keeps its results as they are, and with them the
        keys under which its configs are cached.

        Called with the schema lock held, which every writer of the names
        holds, and takes the names of ``extra_fns`` there: the results that
        are read from that list afterwards get the names of that list,
        whatever becomes of the schema meanwhile.
        """
        alias = self._specialization_aliases.get(signature)
        if alias is not None and len(extra_fns) == 1 and extra_fns[0] is alias:
            # The one result packs those of the canonical schema.
            assert alias.canonical_signature is not None
            canonical = self._specialize_extra.get(alias.canonical_signature)
            if canonical is None:
                return None
            canonical_namer = self._extra_result_namer(
                alias.canonical_signature, canonical
            )
            if canonical_namer is None:
                return None
            count = len(canonical)

            def packed_named(
                extra_results: tuple[Hashable, ...],
            ) -> tuple[Hashable, ...]:
                (packed,) = extra_results
                if not isinstance(packed, tuple) or len(packed) != count:
                    return extra_results
                return (canonical_namer(packed),)

            return packed_named
        if signature not in self._bind_extended_signatures:
            return None
        described: dict[int, str] = {
            id(extractor): repr(descriptor)
            for descriptor, extractor in self._bind_specialization_descriptors.get(
                signature, {}
            ).items()
        }
        described.update(
            (id(extractor), f"generated code: {descriptor!r}")
            for descriptor, extractor in self._late_descriptor_extractors.get(
                signature, {}
            ).items()
        )

        def name(extractor: Callable[[Sequence[object]], Hashable]) -> str | None:
            if isinstance(extractor, _RuntimeInputSpecializationExtractor):
                return f"runtime input: {extractor.specialization_key}"
            if isinstance(
                extractor, PreparedMetadataSpecializationExtractor
            ) and isinstance(extractor.extractor, _GuardedInputFact):
                return repr(extractor.extractor)
            return described.get(id(extractor))

        names = tuple(name(extractor) for extractor in extra_fns)

        def named(extra_results: tuple[Hashable, ...]) -> tuple[Hashable, ...]:
            return ((_NAMED_EXTRAS, tuple(zip(names, extra_results, strict=True))),)

        return named

    def _compiler_seed_values(
        self,
        args: Sequence[object],
        signature: tuple[Hashable, ...],
    ) -> Sequence[object]:
        """The arguments that the compiler facts of ``signature`` are read
        from.  A signature that leaves trailing defaults out reads them from
        the arguments with those defaults, as its extras are
        (``_SpecializationAlias``): its key holds the facts of the canonical
        signature, and the device that they are read from can be among the
        defaults.  (A tensor cannot: a call that leaves one out is keyed
        as the call that passes it, ``_keyed_default_args``.)"""
        alias = self._specialization_aliases.get(signature)
        return args if alias is None else (*args, *alias.trailing_defaults)

    def _runtime_specialization_extensions(
        self,
        signature: tuple[Hashable, ...],
        specializations: Mapping[str, RuntimeInputSpecialization],
    ) -> set[str] | None:
        """New/stronger guard metadata, or None for incompatible classifiers."""
        with self._specialize_extra_lock:
            published = self._specialize_extra.get(signature)
        if published is None:
            return set()
        descriptors = {
            extractor.specialization_key: extractor.specialization
            for extractor in published
            if isinstance(extractor, _RuntimeInputSpecializationExtractor)
        }
        incompatible = [
            key
            for key, specialization in specializations.items()
            if key in descriptors
            and (
                (previous := descriptors[key]) is None
                or not previous.same_binding_semantics(specialization)
            )
        ]
        if not incompatible:
            # Tensor-property snapshots must still describe this exact trace;
            # unused scalar guards may safely remain in the extended schema,
            # and so may the tensor-property ones that say so (the snapshot
            # leaves them out: ``_record_runtime_input_specialization_results``).
            if any(
                specialization.reusable_tensor_properties
                and not specialization.optional_in_schema
                and key not in specializations
                for key, specialization in descriptors.items()
                if specialization is not None
            ):
                return None
            extensions = specializations.keys() - descriptors.keys()
            extensions.update(
                key
                for key, specialization in specializations.items()
                if specialization.retains_input_identity
                and (previous := descriptors.get(key)) is not None
                and not previous.retains_input_identity
            )
            return extensions
        with self._specialize_extra_lock:
            new_warnings = [
                key
                for key in incompatible
                if key not in self._warned_uncovered_specializations
            ]
            self._warned_uncovered_specializations.update(new_warnings)
        for key in new_warnings:
            log.warning(
                "Kernel %s requires an uncovered binding specialization %s; "
                "calls using this guard will be traced again to preserve correctness.",
                self.name,
                key,
            )
        return None

    def _create_bound_kernel_cache_key(
        self,
        bound_kernel: BoundKernel,
        args: tuple[object, ...],
        signature: tuple[Hashable, ...],
        *,
        extra_fns: list[Callable[[Sequence[object]], Hashable]] | None = None,
        snapshot_runtime_results: bool = False,
        persistent: bool = False,
        renewed: bool = False,
    ) -> BoundKernelInMemoryCacheKey:
        """The key of ``bound_kernel`` for ``args``, publishing the schema of
        ``signature`` where it has none; with ``persistent`` in the form of
        a key that outlives the process (``_extra_result_namer``), which
        the bound kernel cache does not hold.

        ``renewed`` says that a renewal of the default codes took the
        schema of ``signature`` (``_renewed_signatures``): the generation
        then advances in the step that installs a schema again, ahead of
        every extractor, so that one which raises leaves no schema behind
        that a key read from none is still current for."""
        from ..autotuner.base_cache import BoundKernelInMemoryCacheKey

        # What the binding keys from its trace, for the schema of its own
        # signature when this publishes it.
        descriptors: dict[Hashable, Callable[[Sequence[object]], Hashable]] | None
        descriptors = None
        if extra_fns is None:
            described = bound_kernel._described_specialize_extra()
            extra_fns = [extractor for _descriptor, extractor in described]
            if signature == bound_kernel._base_spec_key:
                descriptors = {
                    descriptor: extractor
                    for descriptor, extractor in described
                    if descriptor is not None
                }
        compiler_seed_fns = bound_kernel._compiler_seed_specialization_extractors
        # What the binding itself publishes or, retired, keys: ``extra_fns``
        # becomes the published list below.
        own_extra_fns = extra_fns
        key = _without_default_dtype(signature) if persistent else signature
        if not bound_kernel._cache_managed:
            extra_results = tuple(s(args) for s in extra_fns)
            compiler_seed_results = tuple(s(args) for s in compiler_seed_fns)
            return BoundKernelInMemoryCacheKey(
                key,
                extra_results,
                compiler_seed_results=compiler_seed_results,
            )

        # Autotune cache keys can be generated outside eager binding, so
        # schema synchronization must not wait for the eager bind lock or hold
        # the schema lock while backend extractors run.
        while True:
            with self._specialize_extra_lock:
                if bound_kernel._reset_generation != self._reset_generation:
                    active_extra_fns = own_extra_fns
                    active_compiler_seed_fns = compiler_seed_fns
                    generation = None
                else:
                    # The compiler facts of a signature that publishes none
                    # yet.  A signature that leaves defaults out resolves to
                    # the bindings of its canonical signature, and is keyed
                    # on the facts of all of them, which that schema holds
                    # (``_extend_compiler_seed_specializations``), not on
                    # those of the one binding that publishes it.
                    unpublished_compiler_seed_fns = (
                        compiler_seed_fns
                        if signature == bound_kernel._base_spec_key
                        else self._compiler_seed_specialize_extra.get(
                            bound_kernel._base_spec_key, compiler_seed_fns
                        )
                    )
                    published_extra_fns = self._specialize_extra.get(signature)
                    if published_extra_fns is None:
                        # Fills an unpublished slot, which no memoized fast
                        # dispatch schema references, without a generation bump;
                        # but for a slot that a renewal of the default codes
                        # emptied, which a fast key can have been read from
                        # meanwhile.
                        extra_fns = own_extra_fns
                        self._specialize_extra[signature] = extra_fns
                        if renewed:
                            self._specialization_generation += 1
                            self._fast_dispatch_schemas = {}
                        self._compiler_seed_specialize_extra[signature] = (
                            unpublished_compiler_seed_fns
                        )
                        if descriptors is not None:
                            self._bind_specialization_descriptors[signature] = (
                                descriptors
                            )
                        if extra_fns:
                            self._has_specialization_extras = True
                    else:
                        # Late specialization can extend this schema after the
                        # bound is constructed. The published list is the
                        # authoritative schema.
                        extra_fns = published_extra_fns
                    active_compiler_seed_fns = self._compiler_seed_specialize_extra.get(
                        signature
                    )
                    if active_compiler_seed_fns is None:
                        active_compiler_seed_fns = unpublished_compiler_seed_fns
                        self._compiler_seed_specialize_extra[signature] = (
                            active_compiler_seed_fns
                        )
                    generation = self._specialization_generation
                    active_extra_fns = extra_fns
                compiler_seed_values = self._compiler_seed_values(args, signature)
                # The names of the schema that is read below.  A binding
                # that a reset retired keys its own extractors, in the order
                # of its trace.
                namer = (
                    self._extra_result_namer(signature, active_extra_fns)
                    if persistent and generation is not None
                    else None
                )
            extra_results = tuple(s(args) for s in active_extra_fns)
            compiler_seed_results = tuple(
                s(compiler_seed_values) for s in active_compiler_seed_fns
            )
            cache_key = BoundKernelInMemoryCacheKey(
                key,
                extra_results if namer is None else namer(extra_results),
                compiler_seed_results=compiler_seed_results,
            )
            if generation is None:
                return cache_key
            with self._specialize_extra_lock:
                if bound_kernel._reset_generation != self._reset_generation:
                    return cache_key
                if (
                    self._specialization_generation == generation
                    and self._specialize_extra.get(signature) is active_extra_fns
                    and self._compiler_seed_specialize_extra.get(signature)
                    is active_compiler_seed_fns
                ):
                    if snapshot_runtime_results:
                        bound_kernel._record_runtime_input_specialization_results(
                            active_extra_fns,
                            extra_results,
                        )
                    return cache_key

    def _extend_compiler_seed_specializations(
        self, bound_kernel: BoundKernel, signature: tuple[Hashable, ...]
    ) -> bool:
        """Key ``signature`` on the compiler facts of ``bound_kernel`` as well.

        The first binding of a signature publishes the facts that its seeds
        and its code depend on as the signature's schema
        (``_create_bound_kernel_cache_key``).  A later binding of the
        signature can trace another program (another ``hl.specialize``d
        value, another class of a runtime specialization) and register a
        fact that the schema lacks.  Its key would not hold that fact, and
        the binding would serve the calls that differ in it: a device with
        another SM count, inputs of other sizes and strides.  The schema
        becomes the union of the two.  The bindings that the cache holds for
        the signature keep their place: none of them depends on a fact that
        is new to the schema, and each is keyed by what that fact is for the
        arguments that it was bound with
        (``BoundKernel._compiler_seed_result_at_bind``).

        A signature whose extras code generation published ahead of its
        first bind (``_publish_guard_facts``) has no facts yet.  That bind
        publishes its own here, ahead of the extension of the extras
        (``_extend_bind_specializations``), which caches the binding under
        the key of both schemas: a key without the facts would stay in the
        cache beside the binding's own, for a later binding to merge a fact
        into.

        Called under the bind lock by the bind that constructs
        ``bound_kernel``, before the cache holds it.  True when the schema
        changed.
        """
        from ..autotuner.base_cache import BoundKernelInMemoryCacheKey

        own = bound_kernel._compiler_seed_specialization_extractors
        # A published schema is replaced under the bind lock only.
        published = self._compiler_seed_specialize_extra.get(signature)
        if published is None:
            if signature not in self._specialize_extra:
                # The first binding of a signature publishes its own facts
                # with its extras (``_create_bound_kernel_cache_key``).
                return False
            # Fills an unpublished slot, as that publication does.
            with self._specialize_extra_lock:
                self._compiler_seed_specialize_extra[signature] = own
            return True
        if all(extractor in published for extractor in own):
            return False
        merged = tuple(
            sorted(
                {*published, *own},
                key=lambda extractor: (extractor.fact, extractor.reserved_sms),
            )
        )
        aliases = {
            alias_signature
            for alias_signature, alias in self._specialization_aliases.items()
            if alias.canonical_signature == signature
        }
        # Every new key before anything is published: a fact that cannot be
        # read leaves the schema and the cache as they were.
        rekeyed: dict[BoundKernelInMemoryCacheKey, BoundKernelInMemoryCacheKey] = {}
        for key, cached in self._bound_kernels.items():
            if key.specialization_key == signature:
                results = dict(zip(published, key.compiler_seed_results, strict=True))
                rekeyed[key] = BoundKernelInMemoryCacheKey(
                    signature,
                    key.extra_results,
                    compiler_seed_results=tuple(
                        results[extractor]
                        if extractor in results
                        else cached._compiler_seed_result_at_bind(extractor)
                        for extractor in merged
                    ),
                )
        with self._specialize_extra_lock:
            # Replacing a published schema requires the generation bump below.
            self._compiler_seed_specialize_extra[signature] = merged
            self._bind_extended_signatures.add(signature)
            for alias_signature in aliases:
                if alias_signature in self._compiler_seed_specialize_extra:
                    self._compiler_seed_specialize_extra[alias_signature] = merged
            self._specialization_generation += 1
            self._fast_dispatch_schemas = {}
        for key in list(self._bound_kernels):
            # An alias key packs the canonical results; the next call through
            # it finds the binding again.
            if key.specialization_key in aliases:
                del self._bound_kernels[key]
        for key, new_key in rekeyed.items():
            self._bound_kernels[new_key] = self._bound_kernels.pop(key)
        # The fast paths of the signature were resolved under the old schema.
        for fast_key, cached in list(self._dispatch_cache.items()):
            if cached._base_spec_key == signature:
                del self._dispatch_cache[fast_key]
        self._prepared_call = None
        return True

    def _bind_specialization_extensions(
        self, bound_kernel: BoundKernel, signature: tuple[Hashable, ...]
    ) -> list[tuple[Hashable | None, Callable[[Sequence[object]], Hashable]]]:
        """The extractors of the trace of ``bound_kernel`` that the schema of
        ``signature`` lacks, each with its descriptor
        (``BoundKernel._described_specialize_extra``), for
        ``_extend_bind_specializations``.  Nothing is published here: a
        trace that specializes a value which no extractor takes is refused
        before a schema changes."""
        known = self._bind_specialization_descriptors.get(signature)
        pending = bound_kernel._pending_runtime_specialization_keys
        if known is None and not pending:
            # The first binding of a signature publishes its own schema.
            return []
        extensions: list[
            tuple[Hashable | None, Callable[[Sequence[object]], Hashable]]
        ] = []
        for descriptor, extractor in bound_kernel._described_specialize_extra(
            later=True
        ):
            if descriptor is None:
                if (
                    isinstance(extractor, _RuntimeInputSpecializationExtractor)
                    and extractor.specialization_key in pending
                ):
                    extensions.append((None, extractor))
            elif known is not None and descriptor not in known:
                extensions.append((descriptor, extractor))
        return extensions

    def _extend_bind_specializations(
        self,
        bound_kernel: BoundKernel,
        signature: tuple[Hashable, ...],
        args: Sequence[object],
        extensions: Sequence[
            tuple[Hashable | None, Callable[[Sequence[object]], Hashable]]
        ],
    ) -> bool:
        """Key ``signature`` on what the trace of ``bound_kernel`` keys and
        the schema of the signature lacks: ``extensions``
        (``_bind_specialization_extensions``).

        The first binding of a signature publishes the extractors of its
        trace as the signature's schema (``_create_bound_kernel_cache_key``).
        A later binding of the signature can trace another program and key
        what that schema does not hold: a value that only its branch
        ``hl.specialize``s, a tensor descriptor guard of a load that only it
        makes, the trusted host modes, a runtime input specialization.  Its
        key would not hold that value, and the binding would serve the calls
        that differ in it, with the value of its bind in its code.  The
        schema gets the extractors that it lacks
        (``BoundKernel._described_specialize_extra`` says which a later
        binding adds).  The bindings that the cache holds for the signature
        leave it: what the new extractors give for the arguments that they
        were bound with is not known, and their calls bind again, against
        the extended schema.  (But for those of a search:
        ``_keys_of_searched_cases``.)

        Bindings of one signature can also key different alignment guards
        for one program: the signature does not tell views of one tensor
        from separate allocations.

        The first binding of a signature is such a later one where code
        generation published the schema ahead of it
        (``_publish_guard_facts``): that schema holds guard facts alone,
        and the binding adds what a later binding adds of its trace
        (``BoundKernel._described_specialize_extra``).

        Called under the bind lock by the bind that constructs
        ``bound_kernel``, before the cache holds it.  True when the schema
        changed.
        """
        added = {
            descriptor: extractor
            for descriptor, extractor in extensions
            if descriptor is not None
        }
        was_extended = signature in self._bind_extended_signatures
        if added:
            # Before the schema holds them: a key that names its extras
            # (``_extra_result_namer``) finds the name of every extractor of
            # the schema that it reads.  Not for a runtime input
            # specialization alone, which a later binding has always added,
            # in the order of the process's binds.
            with self._specialize_extra_lock:
                self._bind_specialization_descriptors[signature].update(added)
                self._bind_extended_signatures.add(signature)
        extended = False
        try:
            # Publish only after construction succeeds. The existing
            # extension path invalidates cached/prepared schemas and evicts
            # the signature's other bindings.
            extended = self._extend_bound_kernel_specializations(
                bound_kernel,
                signature,
                [extractor for _descriptor, extractor in extensions],
                args,
                creating=True,
            )
        finally:
            if added and not extended:
                # The schema is as it was: so is what it is known to key.
                with self._specialize_extra_lock:
                    known = self._bind_specialization_descriptors[signature]
                    for descriptor in added:
                        del known[descriptor]
                    if not was_extended:
                        self._bind_extended_signatures.discard(signature)
        return extended

    def _extend_bound_kernel_specializations(
        self,
        bound_kernel: BoundKernel,
        signature: tuple[Hashable, ...],
        extractors: list[Callable[[Sequence[object]], Hashable]],
        args: Sequence[object],
        *,
        creating: bool = False,
        outside_call: bool = False,
    ) -> bool:
        """Key ``signature`` on ``extractors`` and ``bound_kernel`` with it.

        ``creating`` is the bind that constructs ``bound_kernel``, before the
        cache holds it.  Any later extension re-keys a binding that the cache
        holds.  ``args`` are the arguments of the call or the search whose
        compile came across the extractors, and the binding keeps its place
        only where they still describe it (below).

        With ``outside_call`` no call and no search compiles
        (``BoundKernel.set_config`` on a binding, ``to_code``), and ``args``
        are what code generation read in their place: the binding's example
        tensors by parameter, None for every other argument.  Nothing is
        evaluated on them but an extractor of ``extractors`` whose value code
        generation took from them.  The key that the cache holds the binding
        under already says what its inputs gave the published extractors,
        and an extractor that is keyed by the bind-time hints
        (``HintKeyedExtractor``) adds its value there: the binding keeps its
        key, extended, whatever became of its example since the bind.
        """
        if not extractors:
            return False

        from ..autotuner.base_cache import BoundKernelInMemoryCacheKey

        with self._bind_lock:
            if bound_kernel._reset_generation != self._reset_generation:
                return False
            full_args = tuple(args)
            aliases = {
                alias_signature: alias
                for alias_signature, alias in self._specialization_aliases.items()
                if alias.canonical_signature == signature
            }
            # The key that the cache holds the binding under, when it does.
            own_key = next(
                (
                    key
                    for key, cached in self._bound_kernels.items()
                    if cached is bound_kernel and key.specialization_key == signature
                ),
                None,
            )
            if own_key is None and not creating:
                # The cache does not hold the binding: an earlier extension
                # left it out (below), or it was evicted.  No dispatch reaches
                # its code, so the schema needs nothing for it, and there is
                # no key to tell whether ``args`` still describe it.  A
                # binding that the cache holds publishes the descriptor when
                # it comes across it.
                return False
            # Keep cache-key generation from snapshotting the old schema while
            # this extension is being validated and published.
            with self._specialize_extra_lock:
                published_count = len(self._specialize_extra.get(signature, ()))
                updated_extractors = list(self._specialize_extra.get(signature, []))
                for extractor in extractors:
                    if (
                        isinstance(extractor, _RuntimeInputSpecializationExtractor)
                        and extractor.specialization is not None
                        and extractor.specialization.retains_input_identity
                    ):
                        for index, previous in enumerate(updated_extractors):
                            if (
                                isinstance(
                                    previous, _RuntimeInputSpecializationExtractor
                                )
                                and previous.specialization_key
                                == extractor.specialization_key
                                and previous.specialization is not None
                                and previous.specialization.same_binding_semantics(
                                    extractor.specialization
                                )
                            ):
                                # Lifetime facts only grow. Keep the published
                                # classifier and its captured anchors unchanged.
                                updated_extractors[index] = dataclasses.replace(
                                    previous,
                                    specialization=dataclasses.replace(
                                        previous.specialization,
                                        retains_input_identity=True,
                                    ),
                                )
                                break
                        else:
                            updated_extractors.append(extractor)
                    else:
                        updated_extractors.append(extractor)
                compiler_seed_fns = self._compiler_seed_specialize_extra.get(
                    signature,
                    (),
                )
                with unset_fake_temporarily():
                    if outside_call:
                        # ``creating`` is a bind, which has its arguments.
                        assert own_key is not None
                        new_results: list[Hashable] = []
                        for extractor in updated_extractors[published_count:]:
                            hinted = _hint_keyed_value(bound_kernel, extractor)
                            new_results.append(
                                extractor(full_args) if hinted is None else hinted
                            )
                        current_results = (*own_key.extra_results, *new_results)
                        current_compiler_seed_results = own_key.compiler_seed_results
                        # An alias packs the canonical results of a call that
                        # leaves trailing defaults out.  Without a call there
                        # is nothing to try its key on.
                        tried_aliases: dict[
                            tuple[Hashable, ...], _SpecializationAlias
                        ] = {}
                    else:
                        current_results = tuple(
                            extractor(full_args) for extractor in updated_extractors
                        )
                        current_compiler_seed_results = tuple(
                            extractor(full_args) for extractor in compiler_seed_fns
                        )
                        tried_aliases = aliases
                    updated_cache_key = BoundKernelInMemoryCacheKey(
                        signature,
                        current_results,
                        compiler_seed_results=current_compiler_seed_results,
                    )
                    hash(updated_cache_key)
                    # Whether ``args`` give each new extractor the value that
                    # the binding's code was generated for, where the
                    # extractor knows it (``HintKeyedExtractor``).
                    hints_hold = all(
                        result == expected
                        for extractor, result in zip(
                            updated_extractors[published_count:],
                            current_results[published_count:],
                            strict=True,
                        )
                        if (expected := _hint_keyed_value(bound_kernel, extractor))
                        is not None
                    )
                    keys_of_cases = self._keys_of_searched_cases(
                        bound_kernel, signature, updated_extractors, current_results
                    )
                    for alias_signature, alias in tried_aliases.items():
                        alias_arg_count = len(full_args) - len(alias.trailing_defaults)
                        alias_args = full_args[:alias_arg_count]
                        alias_normalized_args = (
                            *alias_args,
                            *alias.trailing_defaults,
                        )
                        alias_results = tuple(
                            extractor(alias_normalized_args)
                            for extractor in updated_extractors
                        )
                        alias_compiler_seed_results = tuple(
                            extractor(alias_normalized_args)
                            for extractor in compiler_seed_fns
                        )
                        hash(
                            BoundKernelInMemoryCacheKey(
                                alias_signature,
                                (alias_results,),
                                compiler_seed_results=alias_compiler_seed_results,
                            )
                        )

                # Publish the extended specialization only after every extractor
                # succeeds. Otherwise a failed extension could leave a prepared
                # call guarding an already-mutated extractor list.  Replacing
                # published lists requires the generation bump below.
                self._has_specialization_extras = True
                self._specialize_extra[signature] = updated_extractors
                for alias_signature, alias in aliases.items():
                    self._specialize_extra[alias_signature] = [alias]
                    self._compiler_seed_specialize_extra[alias_signature] = (
                        compiler_seed_fns
                    )
                self._specialization_generation += 1
                # Every memoized fast dispatch schema is stale now.
                self._fast_dispatch_schemas = {}

            affected_signatures = {signature, *aliases}
            stale_keys = [
                key
                for key in self._bound_kernels
                if key.specialization_key in affected_signatures
            ]
            for stale_key in stale_keys:
                self._bound_kernels.pop(stale_key)
            for fast_key, cached_bound in list(self._dispatch_cache.items()):
                if cached_bound._base_spec_key == signature:
                    self._dispatch_cache.pop(fast_key)
            self._prepared_call = None
            if not bound_kernel._record_runtime_input_specialization_results(
                updated_extractors,
                current_results,
            ):
                # A BoundKernel's generated programs may already consume its
                # construction-time storage facts.  If those facts changed
                # while a late specialization was discovered, do not migrate
                # the existing programs to the new cache identity.  Retire the
                # bound through the same generation check used by reset(); a
                # later call will bind and compile against the extended schema.
                bound_kernel._reset_generation = self._reset_generation - 1
                bound_kernel._direct_prepared_call = None
                bound_kernel._run = None
                bound_kernel._config = None
                bound_kernel._compile_cache.clear()
                bound_kernel._cache_path_map.clear()
            elif own_key is None or (
                current_results[:published_count] == own_key.extra_results
                and current_compiler_seed_results == own_key.compiler_seed_results
                and hints_hold
            ):
                self._bound_kernels[updated_cache_key] = bound_kernel
            # Otherwise the arguments of the call do not describe the
            # binding: they do not give the key that the cache held it under,
            # or they give a new extractor another value than the bind-time
            # hints that its code was generated from
            # (``HintKeyedExtractor``).  The call reached the binding past its
            # dispatch (its holder called it with other inputs), or it is the
            # first to show the difference.  The rebuilt key would hand the
            # binding's code to the calls of another class, so the binding
            # stays out of the cache, usable by its holders; a later call
            # binds against the extended schema, and so does the call whose
            # compile this is (``BoundKernel._call_with_bound_args``).
            # Outside a call the key is the binding's own, extended.
            # The bindings of a search keep their place under the keys of its cases.
            for key, bound in keys_of_cases.items():
                if (
                    bound._reset_generation == self._reset_generation
                    and bound not in self._bound_kernels.values()
                    and bound._record_runtime_input_specialization_results(
                        updated_extractors, key.extra_results
                    )
                ):
                    self._bound_kernels.setdefault(key, bound)
            return True

    def _key_holds_for_generated_code(
        self,
        bound_kernel: BoundKernel,
        extractors: Sequence[Callable[[Sequence[object]], Hashable]],
        args: Sequence[object],
    ) -> bool:
        """Whether the cache still holds ``bound_kernel`` after a code
        generation outside a call that read again what ``extractors`` key.

        ``extractors`` are published extractors of the binding's signature
        whose descriptors that code generation derived again, and ``args``
        are what it read in the place of arguments (``outside_call`` in
        ``_extend_bound_kernel_specializations``).  The key that the cache
        holds the binding under has their values from the inputs that keyed
        them.  An extractor that is keyed by the bind-time hints
        (``HintKeyedExtractor``) is not asked: code generation took its
        value from the hints again.  Any other one reads its value from
        argument data, which the binding's example can have changed in place
        since.  Where that value differs from the key, the code that was
        just generated is for another class of inputs than the key names,
        and no dispatch may hand it to the calls of the key: the binding
        leaves the cache, usable by its holders, as it does when the
        arguments of a call do not describe it.  False then, and for a
        binding that the cache does not hold.
        """
        signature = bound_kernel._base_spec_key
        with self._bind_lock:
            if bound_kernel._reset_generation != self._reset_generation:
                return False
            own_key = next(
                (
                    key
                    for key, cached in self._bound_kernels.items()
                    if cached is bound_kernel and key.specialization_key == signature
                ),
                None,
            )
            if own_key is None:
                return False
            keyed = {
                id(extractor): result
                for extractor, result in zip(
                    self._specialize_extra.get(signature, ()),
                    own_key.extra_results,
                    strict=True,
                )
            }
            full_args = tuple(args)
            with unset_fake_temporarily():
                holds = all(
                    extractor(full_args) == keyed[id(extractor)]
                    for extractor in extractors
                    if _hint_keyed(extractor) is None
                )
            if not holds:
                for key, cached in list(self._bound_kernels.items()):
                    if cached is bound_kernel:
                        del self._bound_kernels[key]
                for fast_key, cached in list(self._dispatch_cache.items()):
                    if cached is bound_kernel:
                        del self._dispatch_cache[fast_key]
                self._drop_prepared_calls_of(bound_kernel)
                bound_kernel._direct_prepared_call = None
                # A fast path of another thread that fetched the binding
                # before this point compares the generation again before it
                # launches (``_PreparedCall.matches``, the keyed dispatch).
                with self._specialize_extra_lock:
                    self._specialization_generation += 1
                    self._fast_dispatch_schemas = {}
            return holds

    def _publish_guard_facts(
        self,
        bound_kernel: BoundKernel,
        facts: Sequence[PreparedMetadataSpecializationExtractor],
    ) -> None:
        """Append guard facts to a signature's dispatch schema.

        A guard fact evaluates at any cached bound's bind-time hints, so every
        bound of the signature (the publishing one included) is re-keyed in
        place rather than evicted, and no runtime arguments are needed: code
        generation can publish too.

        The code generation of a bound kernel that no bind made (one built
        by hand) can publish for a signature that has no schema.  That
        schema holds the facts and nothing that a trace keys, which is what
        the signature is then known to key: nothing.  Its first bind adds
        the extractors of its trace as a later binding does
        (``_bind_specialization_extensions``); without that record it would
        take the facts for a schema that its trace had published, and serve
        the calls that differ in a value that it specializes or in a tensor
        descriptor guard.
        """
        from ..autotuner.base_cache import BoundKernelInMemoryCacheKey

        signature = bound_kernel._base_spec_key
        with self._bind_lock, self._specialize_extra_lock:
            if bound_kernel._reset_generation != self._reset_generation:
                return
            published = self._specialize_extra.get(signature, [])
            new_facts = [fact for fact in facts if fact not in published]
            if not new_facts:
                return
            if signature not in self._specialize_extra:
                # The schema that this creates keys nothing of a trace.
                self._bind_specialization_descriptors[signature] = {}
            aliases = {
                alias_signature: alias
                for alias_signature, alias in self._specialization_aliases.items()
                if alias.canonical_signature == signature
            }
            for key, bound in list(self._bound_kernels.items()):
                if key.specialization_key not in (signature, *aliases):
                    continue
                del self._bound_kernels[key]
                # Alias keys pack the canonical results; let them rebind.
                if (
                    key.specialization_key == signature
                    and (results := _bound_guarded_input_facts(bound, new_facts))
                    is not None
                ):
                    self._bound_kernels[
                        BoundKernelInMemoryCacheKey(
                            signature,
                            (*key.extra_results, *results),
                            compiler_seed_results=key.compiler_seed_results,
                        )
                    ] = bound
            # Replacing a published list requires the generation bump below.
            self._specialize_extra[signature] = [*published, *new_facts]
            for alias_signature, alias in aliases.items():
                # An alias published while the canonical schema was empty
                # keys no canonical extractor; let it key the new facts.
                if alias_signature in self._specialize_extra:
                    self._specialize_extra[alias_signature] = [alias]
            self._has_specialization_extras = True
            self._specialization_generation += 1
            self._fast_dispatch_schemas = {}
            for fast_key, cached_bound in list(self._dispatch_cache.items()):
                if cached_bound._base_spec_key == signature:
                    del self._dispatch_cache[fast_key]
            self._prepared_call = None

    def _compute_is_distributed(
        self,
        args: Sequence[object],
        *,
        dist_initialized: bool | None = None,
    ) -> bool:
        """Whether this call should compile as a distributed kernel.

        True when the arguments carry symmetric-memory tensors, or the author
        declared distributed intent (``settings.distributed`` or an
        ``hl.ProcessGroupName`` argument) inside an initialized process group.
        This is folded into the specialization key so a symmetric-memory call
        and an identically-shaped ordinary call never share a compiled kernel.
        See GitHub issue #3024.
        """
        if dist_initialized is None:
            dist_initialized = dist.is_initialized()
        return kernel_uses_symm_mem(tuple(args), dist_initialized=dist_initialized) or (
            dist_initialized
            and (self.settings.distributed or self._declares_process_group)
        )

    def _endless_argument(self, index: int | None = None) -> TypeError:
        """``_endless_argument_error`` for this kernel's argument at
        ``index``, or for its arguments together."""
        return _endless_argument_error(
            self.name,
            None if index is None else tuple(self.signature.parameters)[index],
        )

    def _endless_read(self, error: RecursionError) -> TypeError:
        """The refusal that a ``RecursionError`` becomes where an entry reads
        a call's arguments ahead of the compile (``_endless_argument_error``
        for the arguments together); the handler of each such read:
        ``except RecursionError as error: raise self._endless_read(error)
        from error``.

        Every entry of this module that reads arguments has its reads in a
        ``try`` with that handler: ``Kernel.__call__`` (its lookups of the
        dispatch cache), ``Kernel.bind`` (``_bind`` and ``_bind_isolated``),
        ``Kernel.specialization_key``, ``Kernel.autotune_multi``, the
        construction of a ``BoundKernel`` up to its compile, and the call
        of a ``BoundKernel``, which compares the arguments with those it
        was bound for.  ``Kernel.autotune`` and ``BoundKernel.autotune``
        read them through ``Kernel.bind``.  The reads end where the compile
        begins: the compile types each argument and refuses it by its name
        (``_create_type_propagation``), and the kernel's body after that,
        like the run of a compiled kernel, keeps its own ``RecursionError``.

        Three kinds of code inside such a ``try`` give it nothing to turn:
        the key of one argument, which catches the error itself to name the
        argument (``_base_specialization_key``); the fast paths, which do
        not raise, so that the bind after them refuses
        (``_fast_dispatch_key`` is None; a prepared call is not built or
        does not match); and the application's ``key=`` function, whose
        error is raised again as it is (``_KEY_FUNCTION_ERROR``).  Once a
        call's kernel has run nothing is refused any more: the fast paths
        are then not published."""
        if getattr(error, _KEY_FUNCTION_ERROR, False):
            raise error
        return self._endless_argument()

    def _fast_dispatch_key(
        self,
        args: tuple[object, ...],
        *,
        is_distributed: bool | None = None,
        dist_initialized: bool | None = None,
        signature: tuple[Hashable, ...] | None = None,
        _extra_guards: list[tuple[Callable[[Sequence[object]], Hashable], Hashable]]
        | None = None,
        _markers: _Markers | None = None,
    ) -> tuple[Hashable, ...] | None:
        """Build a specialization-safe eager key, optionally collecting guards.

        Without ``signature``, a kernel with specialization extras reads them
        through the schema memoized for the key's prefix
        (``_memoized_fast_dispatch_key``); the key's value is the same.

        None as well for an argument whose read does not end: the key does
        not raise for it (``_endless_read``).

        A kernel with a ``key=`` function gets no key for a namedtuple or
        dataclass among its arguments (as an argument, in a container or in
        a function's cell), as before records had one: its first call reads
        this key again behind the launch (the publication in ``__call__``),
        which asks the function once more, on arguments the kernel may have
        written.  A record keeps that call on the full path, where the bind
        alone asks.
        """
        try:
            custom_key: object = _CUSTOM_KEY_UNSET
            markers = _markers
            replay = bool(markers)
            if self._key_fn is not None:
                if signature is None:
                    if markers is None:
                        markers = {}
                    if not _fast_dispatch_tensor_presence(
                        args, self._annotations, markers
                    ):
                        return None
                    try:
                        custom_key = self._key_fn(*args)
                    except (RecursionError, _EndlessArgumentError) as error:
                        # The application's function: its error passes.
                        setattr(error, _KEY_FUNCTION_ERROR, True)
                        raise
                else:
                    custom_key = signature[-1]
            # (see the docstring: no record for a kernel with a key function)
            records = self._key_fn is None
            key: list[Hashable] = []
            has_tensor = False
            # Top-level tensors, for the alias partition below; a container
            # argument defers to the recursive ``_input_tensor_aliases`` walk.
            tensors: list[torch.Tensor] = []
            has_container = False
            has_fragment = False
            # A constexpr-annotated tensor keys the base signature by identity,
            # which its metadata in the prefix does not pin, and an index-less
            # accelerator device resolves against the current device.
            memoizable = True
            # What the device of the call can depend on beyond the key of
            # the arguments: the accelerator devices without an index among
            # them, as they are given or in a container, and the dicts of
            # more than one entry (``_nested_fast_dispatch_key``).
            device_lookups: list[object] = []
            for index, a in enumerate(args):
                t = type(a)
                annotation = (
                    self._annotations[index] if index < self._num_params else None
                )
                if t is _TENSOR_TYPE or t is _PARAMETER_TYPE:
                    tensor = cast("torch.Tensor", a)
                    if self._key_fn is not None and _has_layout_override(tensor):
                        return None
                    has_tensor = True
                    tensors.append(tensor)
                    if annotation is ConstExpr:
                        memoizable = False
                    si = getattr(tensor, "_dynamo_static_indices", None)
                    static_indices = None
                    if si is not None:
                        if markers is None:
                            markers = {}
                        static_indices = _freeze_static_indices(tensor, si, markers)
                    key.append(
                        (
                            tensor.dtype,
                            tensor.shape,
                            tensor.stride(),
                            tensor.device,
                            static_indices,
                        )
                    )
                elif t is int or t is float or t is bool:
                    key.append((t, _constexpr_key(a)) if annotation is ConstExpr else t)
                elif t is str:
                    key.append((t, a))
                elif isinstance(a, ConstExpr):
                    constexpr_key = _constexpr_key(a.value)
                    has_fragment = has_fragment or (
                        type(a.value) not in (bool, float)
                        and constexpr_key is not a.value
                    )
                    try:
                        hash(constexpr_key)
                    except TypeError:
                        return None
                    key.append((t, constexpr_key))
                elif annotation is ConstExpr and t in _BUILTIN_TUNABLE_FRAGMENTS:
                    constexpr_key = _constexpr_key(a)
                    has_fragment = has_fragment or constexpr_key is not a
                    try:
                        hash(constexpr_key)
                    except TypeError:
                        return None
                    key.append((t, constexpr_key))
                elif a is None:
                    key.append(None)
                elif t is torch.dtype:
                    key.append(a)
                elif t is torch.device:
                    key.append(a)
                    device = cast("torch.device", a)
                    # (Even behind a tensor, which ``_find_device`` would find
                    # first: rare enough to stay conservative.)
                    if _follows_current_device(device):
                        memoizable = False
                        device_lookups.append(device)
                elif (
                    t is tuple
                    or t is list
                    or t is dict
                    or t is types.FunctionType
                    or t is types.BuiltinFunctionType
                ):
                    if markers is None:
                        markers = {}
                    nested = _nested_fast_dispatch_key(
                        a,
                        specialize_numeric=annotation is ConstExpr,
                        device_lookups=device_lookups,
                        markers=markers,
                        records=records,
                    )
                    if nested is None:
                        return None
                    nested_key, nested_has_tensor, nested_has_fragment = nested
                    key.append(nested_key)
                    has_tensor = has_tensor or nested_has_tensor
                    has_fragment = has_fragment or nested_has_fragment
                    # Callables are flat to the alias walk and the device lookup.
                    if t is tuple or t is list or t is dict:
                        has_container = True
                else:
                    # A namedtuple or dataclass; a constexpr one keys by its
                    # own equality, which the fields' keys do not refine.
                    if markers is None:
                        markers = {}
                    nested = (
                        None
                        if annotation is ConstExpr or not records
                        else _record_fast_dispatch_key(
                            a, device_lookups=device_lookups, markers=markers
                        )
                    )
                    if nested is None:
                        return None
                    nested_key, nested_has_tensor, nested_has_fragment = nested
                    key.append(nested_key)
                    has_tensor = has_tensor or nested_has_tensor
                    has_fragment = has_fragment or nested_has_fragment
                    has_container = True
            if not has_tensor:
                return None
            if markers and not replay:
                # Rebuild the whole prefix after the last custom iterator.
                # Reuse both its result and the callback's result.
                if signature is None:
                    signature = self._base_specialization_key(
                        args, custom_key=custom_key, _markers=markers
                    )
                return self._fast_dispatch_key(
                    args,
                    is_distributed=is_distributed,
                    dist_initialized=dist_initialized,
                    signature=signature,
                    _extra_guards=_extra_guards,
                    _markers=markers,
                )
            if is_distributed is None:
                is_distributed = self._compute_is_distributed(
                    args, dist_initialized=dist_initialized
                )
            key.append(is_distributed)
            # A custom marker or key callback can change the code of an
            # omitted function. Only bind can renew the corresponding alias.
            if (
                self._default_codes
                and (markers or self._key_fn is not None)
                and not self._default_codes_hold(len(args))
            ):
                return None
            if self._key_fn is not None:
                key.append(custom_key)
            # ``_input_tensor_aliases(args)`` without re-walking flat arguments.
            by_storage = self._keys_storage_aliases
            tensor_aliases = None
            if has_container:
                tensor_aliases = _input_tensor_aliases(args, by_storage=by_storage)
            elif len(tensors) > 1:
                tensor_aliases = _tensor_aliases(tensors, by_storage=by_storage)
            key.extend(self._default_dtype_key())
            if tensor_aliases is not None:
                key.append(("input_tensor_aliases", tensor_aliases))
            if has_fragment:
                if (fragment_aliases := _input_fragment_aliases(args)) is not None:
                    key.append(("input_fragment_aliases", fragment_aliases))
            if (
                device_lookups
                # (A leading tensor is the device of the call.)
                and not (tensors and tensors[0] is args[0])
                and _device_lookups_are_open(device_lookups)
            ):
                # The device that the full key resolves now: the binding of
                # one current device is not that of another, nor is that of
                # the device that another order of a dict puts first.
                key.append(("argument_device", _resolved_argument_device(args)))
            prefix = tuple(key)
            if signature is None:
                if not self._has_specialization_extras:
                    return prefix
                # Dynamo would guard on the memo's contents and replay its writes.
                if memoizable and not torch.compiler.is_compiling():
                    return self._memoized_fast_dispatch_key(
                        prefix,
                        args,
                        is_distributed,
                        custom_key,
                        _extra_guards,
                        has_container,
                    )
                signature = self._base_specialization_key(
                    args, is_distributed=is_distributed, custom_key=custom_key
                )
            extra_fns = self._specialize_extra.get(signature)
            if not extra_fns:
                return prefix
            extra_results: list[Hashable] = []
            for extractor in extra_fns:
                result = extractor(args)
                extra_results.append(result)
                if _extra_guards is not None:
                    _extra_guards.append((extractor, result))
            return (*prefix, tuple(extra_results))
        except (RecursionError, _EndlessArgumentError) as error:
            # The read of an argument did not end (``_endless_argument_error``).
            # The fast paths do not raise for it: without a fast key the call
            # binds, and the bind refuses the argument.  So for the refusal
            # itself: for a kernel with specialization extras the body above
            # reads the specialization key, which refuses by name, and a
            # call asks for the fast key once more after its kernel has run,
            # a frame or two deeper than its bind read the key: no failure
            # then.  The application's ``key=`` function keeps its error.
            if getattr(error, _KEY_FUNCTION_ERROR, False):
                raise
            return None

    def _memoized_fast_dispatch_key(
        self,
        prefix: tuple[Hashable, ...],
        args: tuple[object, ...],
        is_distributed: bool,
        custom_key: object,
        extra_guards: list[tuple[Callable[[Sequence[object]], Hashable], Hashable]]
        | None,
        has_container: bool,
    ) -> tuple[Hashable, ...]:
        """``_fast_dispatch_key``'s value from the schema memoized for ``prefix``.

        The base signature is a function of the prefix and the kernel settings
        it reads: every per-argument component of ``_base_specialization_key``
        derives from the exact metadata/values the prefix records, and the
        alias partition, custom key and ``is_distributed`` are in it.  Its
        device component comes from the first device-bearing argument
        and each XPU tensor's model. The prefix pins the devices of flat
        arguments, except an index-less accelerator
        ``torch.device`` resolving against the *current* device (such calls
        never get here).  The prefix sorts dict entries, so with container
        arguments a miss memoizes only when every reachable device is one
        indexed device (``_argument_device_is_fixed``).  Nor is a signature
        without a published schema memoized: its first publication does not
        bump the generation.  A hit skips ``_base_specialization_key`` and
        every extractor exact metadata implies.
        """
        settings = self.settings
        # The settings ``_base_specialization_key`` reads.
        base_key_settings = (
            settings.static_shapes,
            settings.index_dtype,
            settings.backend,
            settings.disable_autotuner_heuristics,
        )
        schema = self._fast_dispatch_schemas.get(prefix)
        if (
            schema is not None
            and schema.generation == self._specialization_generation
            and schema.settings == base_key_settings
        ):
            if (key := schema.full_key) is not None:
                extras = schema.results
            else:
                results = list(schema.results)
                for index, extractor in schema.per_call:
                    results[index] = extractor(args)
                extras = tuple(results)
                key = (*prefix, extras)
            if extra_guards is not None:
                extra_guards.extend(zip(schema.extra_fns, extras, strict=True))
            return key
        # Read before the schema: an extension publishes its list before
        # bumping the generation, so a racing resolve can only memoize an
        # entry that is already stale.
        generation = self._specialization_generation
        signature = self._base_specialization_key(
            args, is_distributed=is_distributed, custom_key=custom_key
        )
        extra_fns = self._specialize_extra.get(signature)
        if extra_fns is None:
            return prefix
        if has_container and not _argument_device_is_fixed(args):
            # The signature is not a function of the prefix: evaluate the
            # schema as for an explicit signature.
            extras = tuple(extractor(args) for extractor in extra_fns)
            if extra_guards is not None:
                extra_guards.extend(zip(extra_fns, extras, strict=True))
            return (*prefix, extras) if extra_fns else prefix
        extras, per_call = _evaluate_fast_dispatch_extras(extra_fns, args)
        if extra_guards is not None:
            extra_guards.extend(zip(extra_fns, extras, strict=True))
        schema = _FastDispatchSchema(
            generation, base_key_settings, extra_fns, extras, per_call, prefix
        )
        schemas = self._fast_dispatch_schemas
        # A prefix stored again moves to the end.
        schemas.pop(prefix, None)
        schemas[prefix] = schema
        while len(schemas) > _DISPATCH_CACHE_SIZE:
            # The prefix stored longest ago leaves.  The memo is written
            # without a lock: where another thread's store or drop comes
            # between the two steps, the next store trims what is left.
            # (A drop can be the in-place clear of
            # ``_retain_opaque_binding``, which leaves no prefix to read.)
            try:
                del schemas[next(iter(schemas))]
            except RecursionError:
                # Hashing that prefix again does not end at this depth of
                # the stack: the memo is emptied, which hashes nothing, so
                # that it stays bounded (its prefixes resolve again).
                schemas.clear()
                break
            except (KeyError, RuntimeError, StopIteration):
                break
        if schema.full_key is not None:
            return schema.full_key
        return (*prefix, extras)

    def _fast_dispatch_key_and_guards(
        self,
        args: tuple[object, ...],
        *,
        is_distributed: bool | None = None,
        signature: tuple[Hashable, ...] | None = None,
    ) -> _FastDispatchEntry | None:
        """
        Build a cheap dispatch key for the fast-path cache in ``__call__``.

        The key records exact per-argument metadata (dtype/shape/stride/device
        for tensors), exact values for specialized arguments, types for
        ordinary runtime numeric values, and the device of the call where
        the arguments leave it open (``_resolved_argument_device``: an
        index-less accelerator device, or a dict whose order decides among
        several devices). It refines the full specialization
        key: any two argument lists that produce different full keys also
        produce different fast keys. That makes it safe to map a fast key
        directly to the BoundKernel that a full ``bind()`` resolved for the
        same arguments.

        If a base signature has extra specialization extractors, their results
        are appended to preserve the same no-collision invariant for
        value-based specializations.

        Returns None when an argument type is not handled (for example, tensor
        subclasses or unsupported objects nested in a container), when an
        argument holds itself or is nested too deep to read
        (``_endless_argument_error``), or when there is no tensor argument to
        pin down the device; callers must then take the regular ``bind()`` path.
        """
        specialization_generation = self._specialization_generation
        extra_guards: list[tuple[Callable[[Sequence[object]], Hashable], Hashable]] = []
        markers: _Markers = {}
        key = self._fast_dispatch_key(
            args,
            is_distributed=is_distributed,
            signature=signature,
            _extra_guards=extra_guards,
            _markers=markers,
        )
        if key is None:
            return None
        return _FastDispatchEntry(
            key,
            tuple(extra_guards),
            specialization_generation,
            bool(markers),
        )

    def _cached_binding(
        self,
        args: tuple[object, ...],
        custom_key: object = _CUSTOM_KEY_UNSET,
        *,
        with_defaults: bool = False,
    ) -> BoundKernel[_R] | None:
        """The binding that ``_bind`` would return for ``args`` from the
        cache, or None where it would make one (or the key cannot be read).
        ``custom_key`` is what the kernel's ``key=`` function gave for the
        call; a kernel without one passes none.  The function is not asked
        here: the key it gave is the caller's to pass.
        ``with_defaults`` looks ``args`` up as the call that passes its
        defaults, whose signature a binding is made under
        (``_base_spec_key``): a call that leaves a default out has a
        signature of its own, with the function's key for the arguments as
        they were given, and ``custom_key`` is then the key of the call
        with its defaults.

        Called behind a launch, where nothing may fail: the base key and the
        specialization extras are read from the arguments as the launch left
        them, and a read that does not end (``_endless_argument_error``)
        gives None like any other error.  ``_bind`` first reads the
        defaults of a call that leaves one out, and where one keys
        differently by now, or a function among them has another code
        object than its alias was made for, it writes before it looks up
        (``_read_keyed_default_args``, ``_renew_default_codes``).  Nothing
        is written here: for such arguments the answer is None, nothing
        is published for them and the next call binds.  (``__call__``
        passes a call that leaves a keyed default out with its defaults.)
        """
        try:
            if with_defaults:
                args = self.normalize_args(*args)
            if len(args) < self._num_params and (
                len(args) < self._count_keyed_default_args()
                or not self._default_codes_hold(len(args))
            ):
                return None
            signature = self._base_specialization_key(
                args,
                is_distributed=self._compute_is_distributed(args),
                custom_key=custom_key,
            )
            cache_key = self._get_bound_kernel_cache_key(args, signature)
            return None if cache_key is None else self._bound_kernels.get(cache_key)
        except Exception:
            return None

    def _prepare_dispatch_entry(
        self,
        args: tuple[object, ...],
        bound: BoundKernel[_R],
        fast_entry: _FastDispatchEntry,
    ) -> tuple[_PreparedCall | None, bool] | None:
        """Validate and construct eager fast paths from one runtime snapshot."""
        try:
            if (
                len(args) < self._keyed_default_args
                or len(args) in self._custom_key_defaults
            ):
                # The call set out before a reading of the defaults found
                # that it leaves out one which keys differently by now
                # (``_read_keyed_default_args``).  No fast path is built
                # from it: it is bound again, with its defaults.
                return None
            if bound.env.requires_fresh_binding:
                return None
            if fast_entry.specialization_generation != self._specialization_generation:
                return None
            if bound._reset_generation != self._reset_generation:
                return None
            dist_initialized = dist.is_initialized()
            is_distributed = self._compute_is_distributed(
                args, dist_initialized=dist_initialized
            )
            if fast_entry.key[len(args)] != is_distributed:
                return None
            if self._key_fn is None:
                raw_signature = self._base_specialization_key(
                    args, is_distributed=is_distributed
                )
            else:
                # Reuse the custom key captured by the dispatch lookup; user
                # key functions must execute exactly once per launch.
                raw_signature = self._base_specialization_key(
                    args,
                    is_distributed=is_distributed,
                    custom_key=fast_entry.key[len(args) + 1],
                )
            # A bind for late specializations can have run caller code
            # again after we took the fast key. Never publish a new binding
            # under the old exact metadata or guard results.
            if (
                fast_entry.custom_markers
                or (self._key_fn is not None and self._has_specialization_extras)
            ) and fast_entry.key != self._fast_dispatch_key(
                args, is_distributed=is_distributed, signature=raw_signature
            ):
                return None
            # Recheck omitted functions after reading the markers, even
            # when a custom iterator replaced itself with an equal set.
            if len(args) < self._num_params and not self._default_codes_hold(len(args)):
                return None
            alias = self._specialization_aliases.get(raw_signature)
            signature = raw_signature if alias is None else alias.canonical_signature
            if signature != bound._base_spec_key:
                return None

            # Building a prepared guard over a custom marker would run
            # caller code again after validating the layout. Keep dispatch.
            if self._key_fn is None and not fast_entry.custom_markers:
                prepared = _PreparedCall.build(
                    self,
                    bound,
                    args,
                    dist_initialized=dist_initialized,
                    extra_guards=fast_entry.extra_guards,
                    is_distributed=is_distributed,
                )
                if prepared is not None:
                    if self._prepared_hint_positions is None:
                        # By identity, as ``_prepared_hint`` compares.
                        self._prepared_hint_positions = tuple(
                            position
                            for position, arg in enumerate(args)
                            if any(type(arg) is plain for plain in _PLAIN_TENSOR_TYPES)
                        )
                    prepared.hint = self._prepared_hint(args)
                keyed_direct_dispatch = False
            else:
                prepared = None
                keyed_direct_dispatch = (
                    self._key_fn is not None
                    and not self.settings.distributed
                    and not self._declares_process_group
                    and not bound._env._is_distributed
                )
            # Process-group initialization is external to ``_bind_lock``. Do
            # not publish a key assembled across a state transition.
            if dist.is_initialized() != dist_initialized:
                return None
            return prepared, keyed_direct_dispatch
        except Exception:
            # Fast-path publication is optional and must not add a failure
            # after the compiled kernel has already run successfully.
            return None

    def bind(self, args: tuple[object, ...]) -> BoundKernel[_R]:
        """
        Bind the given arguments to the Kernel and return a BoundKernel object.

        Args:
            args: The arguments to bind to the Kernel.

        Returns:
            BoundKernel: A BoundKernel object with the given arguments bound.
        """
        # Dynamo executes bind while capturing the call but cannot trace an RLock.
        # Capture only needs an independent host function and compile environment.
        if torch.compiler.is_compiling():
            return self._bind_isolated(args)
        with self._bind_lock:
            return self._bind(args)

    def _validate_bind_args(
        self, args: tuple[object, ...] | list[object]
    ) -> tuple[object, ...]:
        if not isinstance(args, tuple):
            assert isinstance(args, list), "args must be a tuple or list"
            args = tuple(args)
        if len(args) > self._num_params:
            raise TypeError(
                f"Too many arguments passed to the kernel, expected: {self._num_params} got: {len(args)}."
            )
        return args

    def _bind_isolated(
        self, args: tuple[object, ...], *, rewrite_ast: bool = True
    ) -> BoundKernel[_R]:
        """Construct a canonical bound without reading or publishing shared caches.

        ``rewrite_ast=False`` traces the kernel as written, without the
        backend's AST customizations.
        """
        self._validate_structural_policy()
        args = self._validate_bind_args(args)
        args = self.normalize_args(*args)
        reads = _TensorKeyReads()
        dist_initialized = dist.is_initialized()
        try:
            is_distributed = self._compute_is_distributed(
                args, dist_initialized=dist_initialized
            )
            signature = self._base_specialization_key(
                args, is_distributed=is_distributed, _reads=reads
            )
        except RecursionError as error:
            raise self._endless_read(error) from error
        # This may be the last attempt after a mutation in _bind. Check
        # both the key and the trace before the caller can launch it.
        reads.require_stable_layouts(args)
        bound = self._new_bound_kernel(
            args,
            base_spec_key=signature,
            is_distributed=is_distributed,
            cache_managed=False,
            rewrite_ast=rewrite_ast,
        )
        reads.require_stable_layouts(args)
        return bound

    def _bind_changing_layouts(self, args: tuple[object, ...]) -> BoundKernel[_R]:
        # Caller code continued to change the inputs after the key was
        # refreshed, or changed them while tracing. Bind the current call
        # without consulting or publishing any of the disputed entries.
        bound = self._bind_isolated(args)
        bound.env.requires_fresh_binding = True
        return bound

    def _new_bound_kernel(
        self,
        args: tuple[object, ...],
        *,
        base_spec_key: tuple[Hashable, ...],
        is_distributed: bool,
        cache_managed: bool = True,
        rewrite_ast: bool = True,
    ) -> BoundKernel[_R]:
        """A bound kernel of ``args``. These choose the type of its indices, but it can
        create a larger tensor: the product of 65,536 x 64 and 64 x 50,257 has 3.3
        billion elements. Only its trace shows that, and it is traced again."""

        def bind(index_dtype: torch.dtype | None) -> BoundKernel[_R]:
            return BoundKernel(
                self,
                args,
                base_spec_key=base_spec_key,
                is_distributed=is_distributed,
                cache_managed=cache_managed,
                rewrite_ast=rewrite_ast,
                index_dtype=index_dtype,
            )

        bound = bind(None)
        return bind(torch.int64) if bound._creates_wide_tensor() else bound

    def _bind(self, args: tuple[object, ...]) -> BoundKernel[_R]:
        self._validate_structural_policy()
        with measure("Kernel.bind"):
            args = self._validate_bind_args(args)
            if (given := len(args)) < self._num_params:
                if given < self._read_keyed_default_args():
                    # No alias: the signature of the arguments as given says
                    # nothing of a default that keys differently by now.
                    args = self.normalize_args(*args)
                elif not self._default_codes_hold(given):
                    # The alias of the call is of another code object than a
                    # function that the call leaves out has now.  Without
                    # that alias the call is bound below as the call that
                    # passes its defaults, and gets its alias anew.  The
                    # renewal hashes and compares the signatures of earlier
                    # calls, which hold what a ``key=`` function returned.
                    try:
                        self._renew_default_codes()
                    except RecursionError as error:
                        raise self._endless_read(error) from error
                elif given in self._custom_key_defaults:
                    args = (*args, *self._custom_key_defaults[given])
            # Counted once: ``bind`` takes a tuple of a subclass as it is, and
            # its length is its class's to answer.
            given = len(args)
            dist_initialized = dist.is_initialized()
            reads = _TensorKeyReads()
            try:
                is_distributed = self._compute_is_distributed(
                    args, dist_initialized=dist_initialized
                )
                signature = self._base_specialization_key(
                    args, is_distributed=is_distributed, _reads=reads
                )
                # The short key omits function defaults. Reading it can
                # run a custom marker, tensor subclass or key callback.
                if (
                    self._default_codes
                    and given < self._num_params
                    and not self._default_codes_hold(given)
                ):
                    self._renew_default_codes()
                # Ahead of the lookups of the signature: what they find is
                # read again below where the generation has moved since.
                generation = self._specialization_generation
                # The lookups hash the key and compare it with the keys of
                # earlier binds, by the ``==`` of a constexpr's value.
                # After an arity mismatch a change of default code still
                # reads the short key for renewal, never for lookup.
                cache_key = (
                    None
                    if given in self._custom_key_defaults
                    else self._get_bound_kernel_cache_key(args, signature)
                )
                bound_kernel = (
                    None
                    if cache_key is None
                    else self._bound_kernels.get(cache_key, None)
                )
                # One more such lookup: whether a renewal of the default
                # codes left this signature without a list
                # (``_renewed_signatures``), for the publication below.
                renewed = (
                    bool(self._renewed_signatures)
                    and signature in self._renewed_signatures
                )
            except RecursionError as error:
                raise self._endless_read(error) from error
            if reads.layouts is not None and reads.changed_inputs(args):
                return self._bind_changing_layouts(args)
            created = False
            if bound_kernel is None:
                normalized_args: tuple[object, ...] = self.normalize_args(*args)
                extra_fns: list[Callable[[Sequence[object]], Hashable]] | None = None
                if len(normalized_args) != given:
                    # we had default args that needed to be applied
                    bound_kernel = self._bind(normalized_args)
                    if bound_kernel.env.requires_fresh_binding:
                        return bound_kernel
                    canonical_signature = bound_kernel._base_spec_key
                    try:
                        # Compare the custom keys even if the layouts also
                        # disagree: a short key for a previous call may now
                        # select the wrong program. Hash and equality can
                        # themselves change an input after the full bind.
                        check = (
                            _TensorKeyReads.for_case(self, normalized_args)
                            if self._key_fn is not None
                            else None
                        )
                        if (
                            self._key_fn is not None
                            and not self._alias_matches_custom_key(
                                signature[-1],
                                canonical_signature[-1],
                                normalized_args,
                                given,
                            )
                        ):
                            self._require_custom_key_defaults(given, normalized_args)
                        matches = self._alias_matches_arguments(
                            signature, canonical_signature, normalized_args, given
                        )
                        if check is not None and check.changed_inputs(normalized_args):
                            return self._bind_changing_layouts(normalized_args)
                        if not matches:
                            return bound_kernel
                    except RecursionError as error:
                        raise self._endless_read(error) from error
                    if not self._keyed_over_default_codes(bound_kernel, given):
                        # Another thread assigned to the ``__code__`` of a
                        # function that the call leaves out, after the
                        # comparison above: the binding is of the call as
                        # it was keyed then, and not of the code objects
                        # that the record holds.  The call gets it without
                        # an alias and without an entry under its own
                        # signature, and its next bind compares again.
                        return bound_kernel
                    if self._specialization_generation != generation:
                        # The bind above changed what this signature is
                        # keyed on.  Or a bind inside this one, which code of
                        # the caller's can make (a ``key=`` function, the
                        # class of the arguments), renewed the default codes
                        # and took this signature's list.  The key and the
                        # mark are read again, by lookups as above.
                        try:
                            if cache_key is not None:
                                cache_key = self._get_bound_kernel_cache_key(
                                    args, signature
                                )
                            renewed = (
                                bool(self._renewed_signatures)
                                and signature in self._renewed_signatures
                            )
                        except RecursionError as error:
                            raise self._endless_read(error) from error
                    try:
                        extra_fns = self._alias_extractors(
                            signature,
                            canonical_signature,
                            normalized_args,
                            given,
                            renewed,
                        )
                        if extra_fns is None:
                            return bound_kernel
                    except RecursionError as error:
                        raise self._endless_read(error) from error
                else:
                    bound_kernel = self._new_bound_kernel(
                        args, base_spec_key=signature, is_distributed=is_distributed
                    )
                    if reads.layouts is not None and reads.changed_inputs(args):
                        return self._bind_changing_layouts(args)
                    created = True
                if bound_kernel.env.requires_fresh_binding:
                    # No nonce or growing cache: opaque identity decisions get
                    # a fresh unmanaged binding for this exact invocation.
                    return bound_kernel
                if created:
                    if bound_kernel.env.call_input_records_keyed:
                        self._has_keyed_call_records = True
                    # Read before either schema changes: a trace that the
                    # extras cannot key is refused here.
                    extensions = self._bind_specialization_extensions(
                        bound_kernel, signature
                    )
                    if self._extend_compiler_seed_specializations(
                        bound_kernel, signature
                    ):
                        cache_key = self._get_bound_kernel_cache_key(args, signature)
                    if self._extend_bind_specializations(
                        bound_kernel, signature, args, extensions
                    ):
                        cache_key = self._get_bound_kernel_cache_key(args, signature)
                if cache_key is None:
                    cache_key = self._create_bound_kernel_cache_key(
                        bound_kernel,
                        args,
                        signature,
                        extra_fns=extra_fns,
                        snapshot_runtime_results=(
                            signature == bound_kernel._base_spec_key
                        ),
                        renewed=renewed,
                    )
                    if renewed:
                        # The signature has a list again, where a renewal
                        # of the default codes left it without one.  What
                        # was keyed from no schema meanwhile went with the
                        # generation, which the installing step advanced
                        # (``_create_bound_kernel_cache_key``).  Taking the
                        # mark off compares the signature with the
                        # remembered ones once more.  A comparison that does
                        # not end leaves the mark, under which
                        # ``specialization_key`` keys the call as the call
                        # that passes its defaults, whose binding it gets.
                        with self._specialize_extra_lock:
                            try:
                                self._renewed_signatures.discard(signature)
                            except RecursionError as error:
                                raise self._endless_read(error) from error
                elif signature == bound_kernel._base_spec_key:
                    published_extra_fns = self._specialize_extra.get(signature)
                    if published_extra_fns is not None:
                        bound_kernel._record_runtime_input_specialization_results(
                            published_extra_fns,
                            cache_key.extra_results,
                        )
                if not created:
                    # _SpecializationAlias wraps every canonical extra in
                    # a single tuple. Publish only if those readings and
                    # the compiler facts still select this binding in
                    # the canonical cache, including after a schema change.
                    canonical_key = dataclasses.replace(
                        cache_key,
                        specialization_key=bound_kernel._base_spec_key,
                        extra_results=cast(
                            "tuple[Hashable, ...]", cache_key.extra_results[0]
                        )
                        if cache_key.extra_results
                        else (),
                    )
                    try:
                        if self._bound_kernels.get(canonical_key) is not bound_kernel:
                            return bound_kernel
                    except RecursionError as error:
                        raise self._endless_read(error) from error
                if reads.layouts is not None and reads.changed_inputs(args):
                    return self._bind_changing_layouts(args)
                self._bound_kernels[cache_key] = bound_kernel
                if created:
                    # Key the input-shape guards this compile recorded.
                    bound_kernel._publish_guarded_input_facts()
            self._retain_opaque_binding(bound_kernel)
            return bound_kernel

    def _retain_opaque_binding(self, bound: BoundKernel) -> None:
        """Bound owner retention for identity-sensitive opaque helper calls.

        Called under the bind lock. Keep insertion order: a fast-path hit need
        not acquire a new lock merely to update the cache's eviction order.
        Explicitly retained BoundKernel objects remain usable after eviction.
        """
        if not bound.env.has_opaque_fragment_inputs:
            return
        self._opaque_bindings.setdefault(bound, None)
        while len(self._opaque_bindings) > _OPAQUE_BINDING_CACHE_SIZE:
            evicted, _ = self._opaque_bindings.popitem(last=False)
            # Autotuning publishes its own selection. Eviction must not turn a
            # bound-only set_config override into a winner for other bindings.
            for key, cached in list(self._bound_kernels.items()):
                if cached is evicted:
                    del self._bound_kernels[key]
            for key, cached in list(self._dispatch_cache.items()):
                if cached is evicted:
                    del self._dispatch_cache[key]
            self._drop_prepared_calls_of(evicted)
            # Memoized classifier results can themselves own the fragment.
            self._fast_dispatch_schemas.clear()

    def _argument_specialization_keys(
        self, args: Sequence[object], reads: _TensorKeyReads, *, replay: bool = False
    ) -> list[Hashable]:
        result: list[Hashable] = []
        if replay:
            # The fast key can supply already frozen markers directly.
            if reads.layouts is None:
                reads.layouts = {}
            reads.paths = reads.tensor_paths(self, args)
            reads.inputs = self, result, []
        if self.cute_structural_policy is not None:
            result.append(
                ("cute_structural_policy", self.cute_structural_policy.identity())
            )
        assert len(args) <= len(self._annotations)
        outer_depth = _function_walk.base_depth
        outer_reads = _function_walk.tensor_reads
        _function_walk.base_depth = len(_function_walk.full)
        _function_walk.tensor_reads = reads
        try:
            for value, annotation in zip(args, self._annotations, strict=False):
                if isinstance(value, ConstExpr):
                    result.append(_constexpr_key(value.value))
                elif annotation is ConstExpr:
                    result.append(_constexpr_key(value))
                elif type(value) is torch.Tensor or type(value) is torch.nn.Parameter:
                    # The common flat call already has this walk's state.
                    result.append(_concrete_tensor_key(self, value, reads))
                else:
                    result.append(self._specialization_key(value))
        except RecursionError as error:
            # The read of one argument did not end, and this is where the
            # refusal can name it (``_endless_argument_error``): ``result``
            # holds the structural policy's entry, if there is one, and a
            # key for each argument before it.
            raise self._endless_argument(
                len(result) - (self.cute_structural_policy is not None)
            ) from error
        finally:
            _function_walk.base_depth = outer_depth
            _function_walk.tensor_reads = outer_reads
        result.extend(self._default_dtype_key())
        if reads.frozen:
            return result
        if replay:
            # Preserve the argument keys exactly as read, before adding
            # alias partitions. A hook could restore a default to its
            # original value after the key has read a different one.
            result = result.copy()
        elif reads.markers or reads.layouts is not None:
            # A later marker or tensor subclass could have changed an
            # earlier input. Read the final layouts, even in containers.
            if reads.markers or len(reads.tensor_keys) > 1:
                # With more than one source of caller code, a subclass
                # can itself have been resized by another reader.
                reads.tensor_keys.clear()
                reads.layouts = {}
            result = self._argument_specialization_keys(args, reads, replay=True)
            if reads.layouts and (changed := reads.changed_layouts()):
                # A subclass can also resize an earlier input on the
                # second walk. Keep every unaffected reader frozen. A
                # further change makes this bind unsafe to cache.
                for ident in changed:
                    del reads.layouts[ident]
                    reads.tensor_keys.pop((ident, True), None)
                    reads.tensor_keys.pop((ident, False), None)
                result = self._argument_specialization_keys(args, reads, replay=True)
            return result
        if (
            tensor_aliases := _input_tensor_aliases(
                args, by_storage=self._keys_storage_aliases
            )
        ) is not None:
            result.append(("input_tensor_aliases", tensor_aliases))
        if (fragment_aliases := _input_fragment_aliases(args)) is not None:
            result.append(("input_fragment_aliases", fragment_aliases))
        return result

    def _base_specialization_key(
        self,
        args: Sequence[object],
        *,
        is_distributed: bool | None = None,
        custom_key: object = _CUSTOM_KEY_UNSET,
        _markers: _Markers | None = None,
        _reads: _TensorKeyReads | None = None,
    ) -> tuple[Hashable, ...]:
        """Key the input arguments without extras discovered during compilation."""
        if self._key_fn is not None and custom_key is _CUSTOM_KEY_UNSET:
            # Validate the inputs before calling user code. The callback
            # may replace arguments, so retain only the final reading.
            self._argument_specialization_keys(args, _TensorKeyReads())
            try:
                custom_key = self._key_fn(*args)
            except (RecursionError, _EndlessArgumentError) as error:
                # The application's function: ``_endless_read`` raises
                # its error again as it is.
                setattr(error, _KEY_FUNCTION_ERROR, True)
                raise
            is_distributed = None
        reads = _reads or _TensorKeyReads(_markers)
        result = self._argument_specialization_keys(
            args, reads, replay=_markers is not None
        )
        device_type, device_capability, promotion_hardware_key = (
            _device_specialization_key(
                args,
                backend=self.settings.backend,
                compiler_heuristics_enabled=(
                    not self.settings.disable_autotuner_heuristics
                ),
            )
        )
        promotion_key = (promotion_hardware_key,) if promotion_hardware_key else ()
        if is_distributed is None or reads.layouts is not None:
            # A marker can replace an input with a symmetric-memory
            # tensor of the same shape, dtype and strides.
            is_distributed = self._compute_is_distributed(args)
        if self._key_fn is not None:
            # Equal selector indices in different AOT models need not
            # select the same config, even at equal compute capabilities.
            from ..autotuner.aot_kernel import HeuristicKeyFunction

            if isinstance(self._key_fn, HeuristicKeyFunction):
                target = self._key_fn._binding_target(args)
                if target is not None:
                    result.append(("aot_target", target))
        # A caller retaining the reads checks them after its extra guards
        # or trace. Direct users must never get an invalidated signature.
        if _reads is None and reads.layouts is not None:
            reads.require_stable_layouts(args)
        return (
            *result,
            device_type,
            device_capability,
            *promotion_key,
            is_distributed,
            *((cast("Hashable", custom_key),) if self._key_fn is not None else ()),
        )

    def specialization_key(self, args: Sequence[object]) -> tuple[Hashable, ...]:
        """
        Generate the full specialization key for the given arguments, including
        any additional specialization constraints discovered during compilation
        (e.g. from hl.specialize() calls).  It leaves out the default dtype
        (``torch.set_default_dtype``): calls under two of them can have two bindings,
        and have one key here where the rest of it is the same.

        Before the first compilation, these extras are not yet known and the
        key may be incomplete.

        Args:
            args: The arguments to generate a specialization key for.

        Returns:
            Hashable: A hashable key representing the specialization of the arguments.
        """
        # As ``_bind`` keys the call: a tuple, with the defaults that it
        # leaves out where one of them keys differently by now, or is a
        # function with another code object than the alias of the call was
        # made for (``_default_codes``; the next bind makes that alias
        # anew, and this reads outside a bind).  The tuple is a read of the
        # caller's sequence, whose iteration is its class's.
        try:
            args = tuple(args)
        except RecursionError as error:
            raise self._endless_read(error) from error
        given = len(args)
        if given < self._num_params and (
            given < self._read_keyed_default_args()
            or given in self._custom_key_defaults
            or not self._default_codes_hold(given)
        ):
            args = self.normalize_args(*args)
        try:
            reads = _TensorKeyReads()
            base = self._base_specialization_key(args, _reads=reads)
            if (self._renewed_signatures and base in self._renewed_signatures) or (
                len(args) < self._num_params
                and self._key_fn is not None
                and self._specialize_extra
                and base not in self._specialize_extra
            ):
                # A renewal may have removed this alias and its schema.
                # A keyed call with explicit defaults can also have been
                # compiled before we have ever seen the shorter arity.
                # Either way the canonical schema holds the known extras.
                args = self.normalize_args(*args)
                reads = _TensorKeyReads()
                base = self._base_specialization_key(args, _reads=reads)
            extra_results, compiler_seed_results = self._stable_schema_results(
                args, base, persistent=True
            )
            if len(args) < self._num_params and (
                self._default_codes or given in self._custom_key_defaults
            ):
                # A bind between choosing the short signature and reading
                # its schema can retire it, either on an arity mismatch or
                # when a function default changes code.
                if given in self._custom_key_defaults:
                    taken = True
                elif extra_results is None:
                    # No schema was read.  A signature that never had one has
                    # none now and is not among the renewed ones.  One whose
                    # schema a renewal took is among them, until a bind of the
                    # call publishes a schema for it again; and that schema
                    # goes with the next renewal.  Both are changed under the
                    # schema lock, so both are read in one step under it: read
                    # one after the other, the signature can be off the renewed
                    # ones for the first and without a schema for the second.
                    with self._specialize_extra_lock:
                        taken = (
                            base in self._renewed_signatures
                            or base in self._specialize_extra
                        )
                else:
                    # The schema that was read is of an alias.  A renewal
                    # since then leaves the call without one.
                    taken = base in self._renewed_signatures
                if taken or not self._default_codes_hold(given):
                    # The call is keyed once more, as the call that passes its
                    # defaults, whose schema no renewal takes, and nothing is
                    # read a third time: what else advances the generation (a
                    # reset, the bind of another signature) is no reason to
                    # read again, and a ``key=`` function runs in every
                    # reading.
                    args = self.normalize_args(*args)
                    reads = _TensorKeyReads()
                    base = self._base_specialization_key(args, _reads=reads)
                    extra_results, compiler_seed_results = self._stable_schema_results(
                        args, base, persistent=True
                    )
        except RecursionError as error:
            raise self._endless_read(error) from error
        # The last refresh can invalidate a retained reading, as can an
        # extractor. Only the signature whose results we return matters.
        reads.require_stable_layouts(args)
        compiler_seed_key = (
            ()
            if compiler_seed_results is None or not compiler_seed_results
            else (("compiler_seed_results", compiler_seed_results),)
        )
        return (
            *_without_default_dtype(base),
            *compiler_seed_key,
            *(extra_results or ()),
        )

    def _specialization_key(self, obj: object) -> Hashable:
        """
        Helper used to generate a specialization key for the given object.

        This method determines a unique key for the object based on its type
        and the corresponding extractor function defined in `_specialization_extractors`.

        Args:
            obj: The argument to generate a specialization key for.

        Returns:
            Hashable: A hashable key representing the specialization of the object.
        """
        extractor = _specialization_extractors.get(type(obj))
        if extractor is None:
            if isinstance(obj, torch.fx.GraphModule):
                # GraphModule subclasses need special handling
                extractor = _specialization_extractors[torch.fx.GraphModule]
            elif isinstance(obj, torch.Tensor):
                # torch.Tensor subclasses (e.g. the JAX-export adapter)
                # share the standard tensor specialization key. Use the
                # SymInt-safe extractor: unlike exact ``torch.Tensor``,
                # subclasses may carry symbolic sizes/strides.
                extractor = _specialization_extractors["tensor_subclass"]
            elif isinstance(obj, tuple) and hasattr(obj, "_fields"):
                # this is a namedtuple
                extractor = _specialization_extractors["namedtuple"]
            elif dataclasses.is_dataclass(obj):
                extractor = _specialization_extractors["dataclass"]
            else:
                raise TypeError(f"unsupported argument type: {type(obj).__name__}")
        return extractor(self, obj)

    def normalize_args(self, *args: object, **kwargs: object) -> tuple[object, ...]:
        """
        Normalize the given arguments and keyword arguments according to the function signature.

        Args:
            args: The positional arguments to normalize.
            kwargs: The keyword arguments to normalize.

        Returns:
            tuple[object, ...]: A tuple of normalized positional arguments.
        """
        key = (len(args), tuple(kwargs))
        plans = self._normalize_args_plans
        if torch.compiler.is_compiling():
            # Dynamo would guard on the plan cache's contents and replay the
            # write, recompiling once per call shape; trace inspect instead.
            plan = None
        elif key in plans:
            plan = plans[key]
        else:
            plan = plans[key] = self._plan_normalize_args(*key)
        if plan is None:
            # Calls that ``inspect`` must reject (or that need its binding
            # rules) raise its errors.
            bound_args = self.signature.bind(*args, **kwargs)
            bound_args.apply_defaults()
            return tuple(bound_args.args)
        defaults, positions = plan
        normalized = [*args, *defaults[len(args) :]]
        for position, value in zip(positions, kwargs.values(), strict=True):
            normalized[position] = value
        return tuple(normalized)

    def _plan_normalize_args(
        self, positional_count: int, keyword_names: tuple[str, ...]
    ) -> tuple[tuple[object, ...], tuple[int, ...]] | None:
        """Defaults template and keyword slots for one call shape, if bindable.

        ``inspect.Signature.bind`` costs ~10us per call; a call shape (count of
        positional arguments plus the keyword names) that binds cleanly to a
        positional-or-keyword-only signature can be replayed from this plan.
        """
        parameters = list(self.signature.parameters.values())
        if positional_count > len(parameters) or any(
            parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
            for parameter in parameters
        ):
            return None
        names = [parameter.name for parameter in parameters]
        positions: list[int] = []
        for name in keyword_names:
            if name not in names or names.index(name) < positional_count:
                return None
            positions.append(names.index(name))
        defaults = tuple(parameter.default for parameter in parameters)
        if any(
            default is inspect.Parameter.empty
            for index, default in enumerate(defaults)
            if index >= positional_count and index not in positions
        ):
            return None
        return defaults, tuple(positions)

    def autotune(
        self,
        args: Sequence[object],
        *,
        force: bool = True,
        **options: object,
    ) -> Config:
        """
        Perform autotuning to find the optimal configuration for the kernel.  This uses the
        default setting, you can call helion.autotune.* directly for more customization.

        If config= or configs= is provided to helion.kernel(), the search will be restricted to
        the provided configs.  Use force=True to ignore the provided configs.

        Mutates (the bound version of) self so that `__call__` will run the best config found.

        Args:
            args: Example arguments used for benchmarking during autotuning.
            force: If True, force full autotuning even if a config is provided.
            options: Additional keyword options forwarded to the autotuner.

        Returns:
            Config: The best configuration found during autotuning.
        """
        args = self.normalize_args(*args)
        return self.bind(args).autotune(args, force=force, **options)

    def autotune_multi(
        self,
        arg_sets: Sequence[Sequence[object]],
        *,
        aggregation: Literal["geomean", "max"] = "geomean",
        relative_to: Literal["default", "baseline"] | None = None,
        cache_tag: str | None = None,
        force: bool = True,
        **options: object,
    ) -> Config:
        """Find one config using an objective measured across several inputs.

        The first argument set anchors config generation. Each candidate is measured
        on every set, then reduced with a geometric mean or maximum. ``relative_to``
        optionally optimizes per-shape latency relative to each shape's default config
        or custom baseline. Only the supplied bound specializations are configured.
        For differing registered block ranges, the search uses the intersection
        after raising each upper bound to the backend minimum. Matmul tiles
        can exceed their registered search range. An empty intersection or a
        conflicting block-size override raises InvalidAPIUsage. Application
        configs selected with force=False keep their explicit sizes.

        Every argument set must bind normally to the same exact, current accelerator
        device. Distributed processes are not supported. A non-empty ``cache_tag`` is
        required for custom callbacks, dynamic-shape tuning, and runtime numeric
        arguments; callers own tag invalidation in those cases. Structural differences
        in per-operation fields are allowed when a scalar override broadcasts across
        every operation. CuTe's ``cute_staged_load`` is searched if the first argument
        set has a use for it, and ignored by the sets that have none. Its
        ``cute_atomic_add_slots`` is searched if the first set can have it, and chosen
        only if all of them can. Other options whose values depend on the strides of
        the inputs can still make two sets incompatible.

        Args:
            arg_sets: Non-empty sequence of representative kernel argument sequences.
            aggregation: Joint objective, either ``"geomean"`` or ``"max"``.
            relative_to: Optional ``"default"`` or ``"baseline"`` normalization.
            cache_tag: User-managed cache discriminator for dynamic shapes, runtime
                numeric arguments, or callbacks.
            force: If true, ignore pinned configs and cache reads during the search.
            options: Additional options forwarded to the registered autotuner.

        Returns:
            The config selected for the supplied specializations, which each of
            them compiles and installs. (Two argument sets can share one until the
            code of a config tells them apart. During the search, it starts again with
            one for each, in what is left of its budget, and without a set whose own one
            has another search space. If the config that is installed tells them apart,
            each new one gets it as well, unless it does not take it, which raises for a
            config of the application. stderr names the sets that get no config: their
            calls find one as if they had not been in ``arg_sets``. A winner of the
            autotune cache that code generation refuses starts a new search, and none of
            them keeps it.) Two exceptions: a config
            that no search under ``autotune_config_overrides`` produced (a cache
            hit, a default) is installed as the backend holds it to those overrides
            for each binding, and one that refuses a default installs what its calls
            run then. The call then returns the config the first
            specialization installs (or the winner, if the first set gets none), and a
            specialization that installs another one says so on stderr.
        """
        from ..autotuner.benchmark_provider import LocalBenchmarkProvider

        if aggregation not in ("geomean", "max"):
            raise exc.InvalidAPIUsage(
                "autotune_multi aggregation must be 'geomean' or 'max'"
            )
        if relative_to not in (None, "default", "baseline"):
            raise exc.InvalidAPIUsage(
                "autotune_multi relative_to must be None, 'default', or 'baseline'"
            )
        if cache_tag is not None and (not isinstance(cache_tag, str) or not cache_tag):
            raise exc.InvalidAPIUsage(
                "autotune_multi cache_tag must be a non-empty string"
            )
        if (
            not isinstance(arg_sets, Sequence)
            or isinstance(arg_sets, (str, bytes))
            or not arg_sets
        ):
            raise exc.InvalidAPIUsage(
                "autotune_multi arg_sets must be a non-empty sequence"
            )
        if dist.is_initialized():
            raise exc.InvalidAPIUsage(
                "autotune_multi does not support an initialized distributed process group"
            )
        if not get_backend(self.settings.backend).supports_autotune_multi:
            raise exc.InvalidAPIUsage(
                f"autotune_multi does not support backend {self.settings.backend!r}"
            )
        if self.settings.autotuner_fn is not default_autotuner_fn:
            raise exc.InvalidAPIUsage(
                "autotune_multi requires the default registered autotuner"
            )
        if self.settings.autotune_cache == "AOTAutotuneCache":
            raise exc.InvalidAPIUsage(
                "autotune_multi does not support AOTAutotuneCache"
            )
        if self.settings.autotune_cache not in {
            "LocalAutotuneCache",
            "StrictLocalAutotuneCache",
            "RemoteAutotuneCache",
            "StrictRemoteAutotuneCache",
        }:
            raise exc.InvalidAPIUsage(
                "autotune_multi requires a built-in local or remote best-config cache"
            )
        if "benchmark_provider_cls" in options:
            if options.pop("benchmark_provider_cls") is not LocalBenchmarkProvider:
                raise exc.InvalidAPIUsage(
                    "autotune_multi does not support a custom benchmark provider"
                )
        if relative_to == "baseline" and self.settings.autotune_baseline_fn is None:
            raise exc.InvalidAPIUsage(
                "autotune_multi relative_to='baseline' requires autotune_baseline_fn"
            )
        if self.settings.autotune_benchmark_input_banks > 1:
            raise exc.InvalidAPIUsage(
                "autotune_multi does not support rotating benchmark input banks"
            )
        if self.settings.autotune_benchmark_fn is not None:
            raise exc.InvalidAPIUsage(
                "autotune_multi does not support autotune_benchmark_fn"
            )

        custom_callbacks = (
            self.settings.autotune_baseline_fn,
            self.settings.autotune_baseline_accuracy_check_fn,
            self.settings.autotune_config_filter,
        )
        if cache_tag is None and any(fn is not None for fn in custom_callbacks):
            raise exc.InvalidAPIUsage(
                "autotune_multi requires cache_tag when a custom baseline, "
                "accuracy check, or config filter is configured"
            )
        if cache_tag is None and not self.settings.static_shapes:
            raise exc.InvalidAPIUsage(
                "autotune_multi requires cache_tag when static_shapes=False"
            )

        normalized_arg_sets: list[tuple[object, ...]] = []
        for case_index, arg_set in enumerate(arg_sets):
            if not isinstance(arg_set, Sequence) or isinstance(arg_set, (str, bytes)):
                raise exc.InvalidAPIUsage(
                    f"autotune_multi arg_sets[{case_index}] must be a sequence"
                )
            try:
                normalized_arg_sets.append(self.normalize_args(*arg_set))
            except TypeError as error:
                raise exc.InvalidAPIUsage(
                    f"autotune_multi arg_sets[{case_index}] does not match the "
                    f"kernel signature: {error}"
                ) from error

        if cache_tag is None:
            # This walk of the arguments comes ahead of their bind.
            try:
                for case_index, normalized_args in enumerate(normalized_arg_sets):
                    if any(
                        annotation is not ConstExpr
                        and _has_unspecialized_numeric_value(value)
                        for value, annotation in zip(
                            normalized_args, self._annotations, strict=True
                        )
                    ):
                        raise exc.InvalidAPIUsage(
                            "autotune_multi requires cache_tag when an argument "
                            "set contains a runtime numeric value; "
                            f"arg_sets[{case_index}] does"
                        )
            except RecursionError as error:
                raise self._endless_read(error) from error

        left: list[AutotuneCacheBase | None] = []
        searched_arg_sets = dict(enumerate(normalized_arg_sets))
        started = time.perf_counter()
        while True:
            try:
                with _budget_since(started if left else None):
                    config = self._autotune_cases(
                        searched_arg_sets,
                        restarted=bool(left),
                        aggregation=aggregation,
                        relative_to=relative_to,
                        cache_tag=cache_tag,
                        force=force,
                        **options,
                    )
                break
            except _ArgumentsLeftBinding as error:
                # Cases that shared a binding have two now.  Each is measured, and
                # configured, on its own.  (Or all have another entry in the cache: a
                # winner that code generation refuses published a key first.)
                log.info("The search starts again at the bindings of its arguments.")
                left.append(error.cache)
        if len(searched_arg_sets) == len(normalized_arg_sets):
            # (Else no search has measured the winner for the key of all.)
            for cache in left:
                if cache is not None:
                    cache._save_for_left_search(config)
        return config

    def _autotune_cases(
        self,
        arg_sets: dict[int, tuple[object, ...]],
        *,
        restarted: bool,
        aggregation: Literal["geomean", "max"],
        relative_to: Literal["default", "baseline"] | None,
        cache_tag: str | None,
        force: bool,
        **options: object,
    ) -> Config:
        """``autotune_multi`` of the bindings that ``arg_sets`` have now.  A search that
        starts again goes on without a set whose binding has another search space, and
        takes it out of ``arg_sets``."""
        from ..autotuner.benchmark_provider import _has_valid_multi_shape_measurement
        from ..autotuner.benchmark_provider import _installing_shared_winner
        from ..autotuner.benchmark_provider import _joint_block_bounds
        from ..autotuner.benchmark_provider import _materialize_multi_shape_config
        from ..autotuner.benchmark_provider import _MultiShapeAutotuneArgs
        from ..autotuner.benchmark_provider import _resident_baseline_graphs
        from ..autotuner.benchmark_provider import _RetryMultiShapeOnEvents

        # The bind of a later case can change what the signature of an earlier
        # one is keyed on: a compiler fact that its binding registers
        # (``_extend_compiler_seed_specializations``), a value that its
        # trace specializes or a runtime specialization
        # (``_extend_bind_specializations``, which takes the earlier
        # binding out of the cache).  The inputs of the earlier case can
        # then be those of another binding than the one that its bind
        # returned, under another key.  The cases are bound and keyed again
        # until a pass changes no schema: each is tuned and configured
        # through the binding that the cache routes its inputs to, under a
        # workload key that a repeated call computes as well.  A fresh
        # binding is its case's own, for as long as no ``reset`` retires it.
        cases: list[tuple[BoundKernel[_R], tuple[object, ...]]] = []
        case_keys: list[tuple[object, ...]] = []
        watched: list[tuple[_TensorKeyReads, tuple[object, ...]]] = []
        fresh_bounds: list[tuple[BoundKernel[_R], Hashable | None]] = []
        generation: int | None = None
        while generation != self._specialization_generation:
            generation = self._specialization_generation
            # (Empty in the first pass, and shorter behind one that a reset ended.)
            bound_before = dict(zip(arg_sets, cases, strict=False))
            previous_reads = dict(zip(arg_sets, watched, strict=False))
            cases, case_keys, fresh_bounds, watched = [], [], [], []
            for case_index, normalized_args in arg_sets.items():
                bound_kernel, _ = bound_before.get(case_index, (None, None))
                if (
                    bound_kernel is None
                    or not bound_kernel.env.requires_fresh_binding
                    or bound_kernel._reset_generation != self._reset_generation
                ):
                    try:
                        bound_kernel = self.bind(normalized_args)
                    except exc.NoTensorArgs as error:
                        raise exc.InvalidAPIUsage(
                            "autotune_multi requires each argument set to have a device "
                            f"discoverable by normal kernel binding; arg_sets[{case_index}] did not"
                        ) from error
                    # A later case can run caller code even if this one
                    # has only plain tensors. Include fresh bindings,
                    # which have no persistent key to walk their inputs.
                    try:
                        snapshot = _TensorKeyReads.for_case(self, normalized_args)
                    except RecursionError as error:
                        raise self._endless_read(error) from error
                else:
                    # The snapshot belongs to the trace. Earlier cases
                    # in this pass may have already changed the inputs.
                    snapshot = previous_reads[case_index][0]
                cases.append((bound_kernel, normalized_args))
                watched.append((snapshot, normalized_args))
                if bound_kernel.env.requires_fresh_binding:
                    # Snapshot compatibility before code generation mutates any
                    # per-config facts. The property retains immutable keys only.
                    fresh_bounds.append(
                        (bound_kernel, bound_kernel._fresh_selection_key)
                    )
                    # Invocation-local only: the no-I/O wrapper below must not
                    # turn this ordinal into a persistent specialization
                    # identity.
                    case_keys.append(("fresh_case", case_index))
                    continue
                try:
                    signature = self._base_specialization_key(normalized_args)
                    snapshot.require_stable_layouts(normalized_args)
                    case_key = self._get_bound_kernel_cache_key(
                        normalized_args, signature, persistent=True
                    )
                except RecursionError as error:
                    raise self._endless_read(error) from error
                if case_key is None:
                    # ``reset`` on another thread retired the binding and
                    # took the schema that its bind published.  It moved the
                    # generation: the cases are bound again.  Without a
                    # reset the case has no key because its signature is
                    # another one than at its bind, as a ``key=`` function
                    # makes it that answers differently for the same
                    # arguments.  Binding again would not end: the call
                    # fails.
                    if bound_kernel._reset_generation == self._reset_generation:
                        raise exc.InvalidAPIUsage(
                            f"autotune_multi could not key arg_sets[{case_index}] "
                            "after binding it: the specialization key of its "
                            "arguments changed between the two. A key= function "
                            "must return the same key for the same arguments"
                        )
                    generation = None
                    break
                case_keys.append(
                    (
                        case_key.specialization_key,
                        case_key.extra_results,
                        case_key.compiler_seed_results,
                    )
                )

            # Check each pass, since fresh bindings can survive a retry.
            try:
                for snapshot, normalized_args in watched:
                    snapshot.require_stable_layouts(normalized_args)
            except RecursionError as error:
                raise self._endless_read(error) from error
        anchor = cases[0][0]
        canonical_device = _canonicalize_multi_shape_device(anchor.env.device)
        current_index = _current_device_index(canonical_device.type)
        if canonical_device.index != current_index:
            raise exc.InvalidAPIUsage(
                "autotune_multi requires the indexed accelerator to be current: "
                f"got {canonical_device}, current index is {current_index}"
            )

        unique_bound_kernels: list[BoundKernel[_R]] = []
        seen_bound_kernel_ids: set[int] = set()
        for bound_kernel, _ in cases:
            if id(bound_kernel) not in seen_bound_kernel_ids:
                seen_bound_kernel_ids.add(id(bound_kernel))
                unique_bound_kernels.append(bound_kernel)

        anchor_backend = anchor.env.backend.name
        anchor_capability = target_device_capability(anchor.env.device)
        advanced_controls_files = self.settings.autotune_search_acf or None
        broadcastable_per_operation_fields = frozenset(
            {
                "indexing",
                "atomic_indexing",
                "prefetch_indexing",
                "load_eviction_policies",
            }
        )
        scalar_overridden_config_keys = frozenset(
            key
            for key, value in (self.settings.autotune_config_overrides or {}).items()
            if key in broadcastable_per_operation_fields and isinstance(value, str)
        )

        # (Of every binding: another one can have fewer choices for a field that one of
        # them lists here, and not list it itself.)
        ignored = scalar_overridden_config_keys.union(
            *(
                bound_kernel.config_spec.search_surface.multi_shape_optional_fields(
                    bound_kernel.config_spec
                )
                for bound_kernel in unique_bound_kernels
            )
        )

        def effective_fingerprint(
            bound_kernel: BoundKernel[_R],
        ) -> tuple[tuple[str | int, ...], ...]:
            # Only the anchor samples flat coordinates. Each child receives
            # a named Config and normalizes it against its own binding.
            spec = bound_kernel.config_spec
            return tuple(
                field
                for field in spec.structural_fingerprint(
                    advanced_controls_files=advanced_controls_files
                )
                if field[0] not in ignored
            )

        def without_config(indices: Sequence[int], why: str) -> None:
            print(
                f"autotune_multi gives {', '.join(f'arg_sets[{i}]' for i in indices)} "
                "no config: the code of a config needs a binding of its own there, "
                f"{why}. A call with these arguments finds its config as if it had not "
                "been in arg_sets.",
                file=sys.stderr,
            )

        for case_index, (bound_kernel, _) in zip(arg_sets, cases, strict=True):
            if bound_kernel.env.process_group_name is not None:
                raise exc.InvalidAPIUsage(
                    "autotune_multi does not support a bound kernel with a process group"
                )
            bound_device = _canonicalize_multi_shape_device(bound_kernel.env.device)
            if bound_device != canonical_device:
                raise exc.InvalidAPIUsage(
                    "autotune_multi bound a different device for "
                    f"arg_sets[{case_index}]: {bound_device} != {canonical_device}"
                )
            if bound_kernel.env.backend.name != anchor_backend:
                raise exc.InvalidAPIUsage(
                    "autotune_multi requires every case to use the same backend"
                )
            if target_device_capability(bound_kernel.env.device) != anchor_capability:
                raise exc.InvalidAPIUsage(
                    "autotune_multi requires every case to have the same device capability"
                )
        allow_resident_timing = relative_to == "baseline" and _resident_baseline_graphs(
            self.settings, canonical_device, anchor.env.backend
        )
        workload_key = (
            "multi_shape:resident_baseline_v2"
            if allow_resident_timing
            else "multi_shape:v1",
            aggregation,
            relative_to,
            cache_tag,
            tuple(case_keys),
        )
        specs = [bound.config_spec for bound in unique_bound_kernels]
        with contextlib.ExitStack() as contexts:
            contexts.enter_context(
                anchor.config_spec.search_surface.multi_shape_search(specs)
            )
            others: list[int] = []
            anchor_fingerprint = effective_fingerprint(anchor)
            for case_index, (bound_kernel, _) in zip(arg_sets, cases, strict=True):
                fingerprint = effective_fingerprint(bound_kernel)
                if fingerprint != anchor_fingerprint:
                    if restarted:
                        # A config separated cases that shared a binding.
                        others.append(case_index)
                        continue
                    raise exc.InvalidAPIUsage(
                        "autotune_multi requires structurally compatible ConfigSpec "
                        f"instances; arg_sets[{case_index}] is incompatible with the anchor"
                    )
            if others:
                without_config(others, "which has another search space")
                for case_index in others:
                    del arg_sets[case_index]
                raise _ArgumentsLeftBinding(None)
            given = self._selects_given_config(force=force)
            block_bounds = () if given else _joint_block_bounds(specs)
            forced_fields = frozenset()
            if block_bounds:
                from ..autotuner.block_id_sequence import flattened_entries

                forced = (
                    {}
                    if self._fixed_config_kind(force=force) == "default"
                    else self.settings.autotune_config_overrides or {}
                )
                forced_fields = frozenset(
                    anchor.config_spec.effective_overrides(forced)
                )
                for name in ("block_size", "block_sizes"):
                    requested = flattened_entries(forced.get(name))
                    for index, low, high in block_bounds:
                        if (
                            index < len(requested)
                            and isinstance(size := requested[index], int)
                            and not low <= size <= high
                        ):
                            raise exc.InvalidAPIUsage(
                                f"autotune_config_overrides forces {name} at slot {index} "
                                f"to {size}, outside the common range [{low}, {high}]"
                            )
                workload_key = (*workload_key, ("registered_blocks", block_bounds))
            ephemeral = anchor.env.backend.make_ephemeral_cache()
            # Use the generation at which the cases were bound and keyed.
            assert generation is not None
            searched = self._searched_cases(cases, generation)
            assert searched is not None
            anchor._selected_from_cache = None
            if ephemeral is not None:
                contexts.enter_context(ephemeral)
            contexts.enter_context(_searching_for(searched))
            while True:
                multi_args = _MultiShapeAutotuneArgs(
                    cases=tuple(cases),
                    aggregation=aggregation,
                    relative_to=relative_to,
                    cache_tag=cache_tag,
                    workload_key=workload_key,
                    allow_resident_timing=allow_resident_timing,
                    block_bounds=block_bounds,
                    forced_fields=forced_fields,
                    arg_set_indices=tuple(arg_sets),
                )
                try:
                    config = anchor.env.backend.autotune(
                        anchor,
                        cast("Sequence[object]", multi_args),
                        force=force,
                        **options,
                    )
                    break
                except _RetryMultiShapeOnEvents:
                    if not allow_resident_timing:
                        raise
                    # Discard every partial measurement. The completed winner
                    # belongs to the timing policy the caller requested.
                    log.info(
                        "A multi-shape candidate could not be batched. "
                        "Restarting the full search with ordinary timings."
                    )
                    allow_resident_timing = False
                except _NotRestored:
                    raise
                except (
                    exc.AutotuneError,
                    exc.InvalidConfig,
                    exc.NoConfigFound,
                ) as error:
                    # (As in ``BoundKernel.autotune``.  The set-up of a case wraps the
                    # error of its search.)
                    failure = error
                    if isinstance(error.__cause__, exc.BaseError):
                        failure = error.__cause__
                    moved = []
                    for bound_kernel, args in cases:
                        with bound_kernel._compiling_for(args):
                            moved.append(
                                bound_kernel._binding_after_failed_search(args, failure)
                            )
                    if not any(moved):
                        raise
                    raise _ArgumentsLeftBinding(searched.cache) from error
        if multi_args.search_started and not multi_args.found_valid_config:
            raise exc.NoConfigFound
        if multi_args.search_started and not _has_valid_multi_shape_measurement(
            multi_args,
            anchor.config_spec,
            config,
        ):
            raise exc.NoConfigFound
        winner = _materialize_multi_shape_config(anchor.config_spec, config, multi_args)
        if given:
            # The application's own config: every binding compiles it as
            # written, as the backend's autotune returned it.
            selected = [(bound_kernel, winner) for bound_kernel in unique_bound_kernels]
        else:
            # The backend's autotune returned its selection as made: for
            # this call's carrier ``Backend.autotune`` and a cache hit leave
            # the hook for unsearched configs to this loop, since that hook
            # may decide by the binding. Each binding, the anchor among
            # them, compiles the winner as its own spec leaves it, which is
            # the winner itself unless a backend holds such configs to some
            # of the overrides. The anchor, whose config the call returns,
            # says so where the overrides change it; a binding that then
            # installs another config is reported below.
            selected = [
                (
                    bound_kernel,
                    bound_kernel._unsearched_config(
                        winner, report=bound_kernel is anchor
                    ),
                )
                for bound_kernel in unique_bound_kernels
            ]
        set_aside = force and self._selects_given_config()
        # Whether the autotune cache had the winner.
        stored = not (force or anchor.settings.force_autotune) and (
            anchor._selected_from_cache is config
        )
        # The winner as each binding's overrides leave it, and what the binding runs, which
        # is another one where it refuses a default.
        held: dict[BoundKernel[_R], Config] = dict(selected)
        installed: dict[BoundKernel[_R], Config] = {}
        refused: set[BoundKernel[_R]] = set()
        bindings = [bound_kernel for bound_kernel, _ in cases]
        # What each binding had, and what it has of this call.
        before: dict[
            BoundKernel[_R],
            tuple[
                Callable[..., _R] | None,
                tuple[Config | None, bool],
                tuple[Config | None, bool],
            ],
        ] = {}

        def install(bound_kernel: BoundKernel[_R], compiled: Config) -> None:
            before[bound_kernel] = bound_kernel._install_config(
                compiled, was_set=set_aside
            )

        def restore() -> None:
            for bound_kernel, (run, config_in_place, installed_here) in before.items():
                # Leave a concurrent install or a retired binding alone.
                if bound_kernel._config_in_place is installed_here:
                    bound_kernel._run = run
                    bound_kernel._config_in_place = config_in_place

        def blocks_still_fit(current: Sequence[BoundKernel[_R]]) -> bool:
            # Compare with the anchor even when every case moved. A single
            # new binding can have a narrower symbolic registration. A
            # different slot layout still decides for itself at compile time.
            slots = len(anchor.config_spec.block_sizes)
            matching = [
                bound.config_spec
                for bound in dict.fromkeys((anchor, *current))
                if len(bound.config_spec.block_sizes) == slots
            ]
            try:
                bounds = _joint_block_bounds(matching)
            except exc.InvalidAPIUsage:
                # A restart checks structural compatibility before reporting
                # an empty intersection among the cases that remain.
                return False
            return all(low <= winner.block_sizes[i] <= high for i, low, high in bounds)

        retune = False
        try:
            # A searched winner that a case's shape normalizes differently from
            # the anchor's installs silently there; a config the application
            # passed warns on each binding as any provided config does.
            with (
                contextlib.nullcontext() if given else _installing_shared_winner(),
                _searching_for(searched),
            ):
                if ephemeral is not None:
                    for bound_kernel, compiled in selected:
                        bound_kernel.env.backend.finalize_ephemeral_cache(
                            bound_kernel, compiled
                        )

                selected = [
                    (
                        bound_kernel,
                        bound_kernel._with_fallback(
                            compiled, bound_kernel.compile_config, force=force
                        )[0],
                    )
                    for bound_kernel, compiled in selected
                ]
                installed.update(selected)
                for bound_kernel, compiled in selected:
                    install(bound_kernel, compiled)
                # That can publish a key which gives cases other bindings: the code of a
                # config from the autotune cache is new here, and CuTe keys the thread
                # layout of a config where it is installed.  These bindings get the
                # config as well.
                while (
                    generation != self._specialization_generation
                    and not torch.compiler.is_compiling()
                ):
                    generation = self._specialization_generation
                    try:
                        bindings = searched.rebind()
                    except exc.BackendUnsupported:
                        # (An error of a trace, which refuses no config: the winner
                        # stays where it is installed.)
                        stored = False
                        raise
                    current = list(dict.fromkeys(bindings))
                    if (
                        not given
                        and any(bound not in installed for bound in current)
                        and not blocks_still_fit(current)
                    ):
                        # Resizing here would install a config the search
                        # neither filtered nor measured. Rebuild its workload.
                        restore()
                        raise _ArgumentsLeftBinding(searched.cache)
                    for bound_kernel in current:
                        if bound_kernel in installed or bound_kernel in refused:
                            continue
                        try:
                            compiled = (
                                winner
                                if given
                                else bound_kernel._unsearched_config(winner)
                            )
                            held[bound_kernel] = compiled
                            installed[bound_kernel], _ = bound_kernel._with_fallback(
                                compiled,
                                functools.partial(install, bound_kernel),
                                force=force,
                            )
                        except (exc.InvalidConfig, exc.BackendUnsupported) as error:
                            if given or (
                                stored and isinstance(error, exc.BackendUnsupported)
                            ):
                                raise
                            refused.add(bound_kernel)
        except exc.BackendUnsupported as error:
            # A stored winner that the cache answered with and that a
            # binding's code generation refuses is a miss, by the rule and the
            # exceptions of ``BoundKernel.autotune``: no binding keeps it.
            if not stored:
                raise
            restore()
            if os.environ.get("HELION_ASSERT_CACHE_HIT") == "1":
                raise
            # One search answers for a workload, whose key is the entry's:
            # the anchor remembers it, and a later refused hit raises.
            keyed_anew = searched.keyed_anew()
            if not keyed_anew and workload_key in anchor._retuned_multi_cache_refusals:
                raise
            log.warning(
                "Code generation refuses the cached config of %s; tuning it again",
                self.name,
            )
            if keyed_anew:
                # The cases have another entry now, and maybe other bindings.
                raise _ArgumentsLeftBinding(searched.cache) from error
            retune = True
        if retune:
            # A forced search, which stores its winner over the entry.
            anchor._retuned_multi_cache_refusals.add(workload_key)
            try:
                return self._autotune_cases(
                    arg_sets,
                    restarted=restarted,
                    aggregation=aggregation,
                    relative_to=relative_to,
                    cache_tag=cache_tag,
                    force=True,
                    **options,
                )
            except BaseException as error:
                if not isinstance(error, Exception):
                    # A search that was interrupted is no answer.
                    anchor._retuned_multi_cache_refusals.discard(workload_key)
                raise
        if refused_by := [
            case_index
            for case_index, bound_kernel in zip(arg_sets, bindings, strict=True)
            if bound_kernel not in installed
        ]:
            without_config(refused_by, "which does not take the winner of the search")
        # The call returns what the first case has, and the winner as it was installed
        # before the bindings changed if the first case has none.
        first = bindings[0] if bindings[0] in installed else anchor
        returned = installed[first]
        for bound_kernel in dict.fromkeys(bindings):
            compiled = installed.get(bound_kernel, returned)
            if compiled != returned:
                decorator = bound_kernel.format_kernel_decorator(
                    compiled, bound_kernel.settings
                )
                why = (
                    "autotune_config_overrides change the selected config by binding"
                    if held[bound_kernel] != held[first]
                    else "a binding refuses the default config"
                )
                print(
                    f"{why}; a specialization installs another config than the one "
                    f"returned:\n\t{decorator}",
                    file=sys.stderr,
                )
        for bound_kernel, selection_key in fresh_bounds:
            bound_kernel._remember_fresh_selection(selection_key)
        return returned

    def _search_on(
        self,
        left: _LeftSearch,
        args: tuple[object, ...],
        configure: Callable[[BoundKernel[_R], int], tuple[Config, bool] | _LeftSearch],
    ) -> tuple[BoundKernel[_R], Config, bool]:
        """Go on with a search that ``left`` its binding, at the one that ``args`` have
        now.  ``configure`` gives that one a config, as ``BoundKernel._autotune_here``
        does.  Returns the binding, its config, and whether a search found that.

        Another call with such arguments can search there already.  Two searches of one
        binding share its compile cache, so this one waits."""
        while True:
            bound = self.bind(args)
            waits, budget_start = time.perf_counter(), left.budget_start
            with contextlib.ExitStack() as held:
                held.enter_context(bound._first_compile_lock)
                if budget_start is not None:
                    budget_start += time.perf_counter() - waits
                generation = self._specialization_generation
                if bound._binding_to_search(args) is not bound:
                    # The search that it waited for has published another key.
                    left = left._replace(budget_start=budget_start)
                    continue
                with _budget_since(budget_start):
                    result = configure(bound, generation)
                if isinstance(result, _LeftSearch):
                    with _keeping(held):
                        bound, config, found = self._search_on(result, args, configure)
                else:
                    config, found = result
            if found and left.cache is not None:
                left.cache._save_for_left_search(config)
            return bound, config, found

    def _binding_with_config(
        self,
        args: tuple[object, ...],
        left: _LeftSearch | None = None,
        *,
        reports: bool = False,
    ) -> BoundKernel[_R]:
        """The binding of a call with ``args``, once it has a config and its code.  For a
        call whose search ``left`` another one, too.  ``reports``: that config, if it is
        new (``Settings.print_repro``)."""
        args = self.normalize_args(*args)
        while True:
            bound, *_ = self._search_on(
                left or _LeftSearch(None, None),
                args,
                lambda bound, _: bound._config_for_call(args, reports=reports),
            )
            if bound._binding_to_search(args) is bound:
                return bound
            # The code of its config has told the arguments apart once more.
            left = None

    def _searched_cases(
        self,
        cases: Sequence[tuple[BoundKernel[_R], tuple[object, ...]]],
        generation: int,
        *,
        stays: bool = False,
    ) -> _SearchedCases | None:
        """For ``_searching_for``: a search of ``cases`` that starts again if one of them
        has another binding by now.  None in a process group, whose ranks would not start
        alike (``BoundKernel._binding_after_failed_search``)."""
        if any(bound.env.process_group_name is not None for bound, _ in cases):
            return None
        for bound, _ in cases:
            # The search before this one asked for its own arguments alone whether the
            # sources of its render workers serve them.
            bound._forget_unrendered_configs()
        return _SearchedCases(self, cases, generation, stays)

    def _keys_of_searched_cases(
        self,
        compiled: BoundKernel,
        signature: tuple[Hashable, ...],
        extractors: Sequence[Callable[[Sequence[object]], Hashable]],
        results: Sequence[Hashable],
    ) -> dict[BoundKernelInMemoryCacheKey, BoundKernel]:
        """The keys of the search's bindings under ``extractors``, the schema that
        ``signature`` gets now: for ``_extend_bound_kernel_specializations``, whose
        ``compiled`` has come across the new ones at arguments that give ``results``.

        No other binding of the signature can stay in the cache, as nobody has the
        arguments there that would give its key the new results.  For those of a search
        its cases have them.  With two cases that differ in ``x``, and a config that keys
        ``out`` as well::

            autotune_multi([(x1, out1), (x2, out2)])  # keyed by x: two bindings
            out_desc.store(
                ...
            )  # in the code of the first: keyed by x and out from now on

        ``(x2, out2)`` gives the second its new key.  Without that, the search would find
        a new binding there, and start again for each such config.

        A binding has the key of one case: that whose arguments give the old key, and
        each new extractor the value that the binding's code rests on."""
        from ..autotuner.base_cache import BoundKernelInMemoryCacheKey

        keys: dict[BoundKernelInMemoryCacheKey, BoundKernel] = {}
        if (searched := _SEARCHED_CASES.get()) is None:
            return keys
        held = {
            bound: key
            for key, bound in self._bound_kernels.items()
            if key.specialization_key == signature
        }
        for bound, args in searched.cases:
            if (old := held.get(bound)) is None or bound in keys.values():
                continue
            key = BoundKernelInMemoryCacheKey(
                signature,
                tuple(extractor(args) for extractor in extractors),
                compiler_seed_results=tuple(
                    extractor(args)
                    for extractor in self._compiler_seed_specialize_extra.get(
                        signature, ()
                    )
                ),
            )
            if (
                key.extra_results[: len(old.extra_results)] == old.extra_results
                and key.compiler_seed_results == old.compiler_seed_results
                and all(
                    result == expected
                    for extractor, result, at_hand in zip(
                        extractors, key.extra_results, results, strict=True
                    )
                    if (
                        expected := at_hand
                        if bound is compiled and _hint_keyed(extractor) is None
                        else _hint_keyed_value(bound, extractor)
                    )
                    is not None
                )
            ):
                keys[key] = bound
        return keys

    def __call__(self, *args: object, **kwargs: object) -> _R:
        """
        Call the Kernel with the given arguments and keyword arguments.

        Args:
            args: The positional arguments to pass to the Kernel.
            kwargs: The keyword arguments to pass to the Kernel.

        Returns:
            _R: The result of the Kernel function call.
        """
        self._validate_structural_policy()
        if kwargs:
            args = self.normalize_args(*args, **kwargs)
        is_compiling = torch.compiler.is_compiling()
        if not is_compiling:
            prepared_calls = self._prepared_front
            for prepared in prepared_calls:
                if (
                    prepared.matches(self, args)
                    and (run := prepared.bound._run) is not None
                ):
                    if prepared is not prepared_calls[0]:
                        self._promote_prepared_call(prepared)
                    return run(*args)
            if self._prepared_back:
                # The front refused the call: the back's prepared calls of
                # its hint, the only ones of the back it can match, unless
                # the walk finds a nested tensor in it or one that a
                # functorch transform wraps (``_prepared_hint``; a record's
                # fields are not walked).  Walked only when there are
                # some, so that a call of a new shape does not pay for the
                # walk.
                bucket = self._prepared_index.get(self._prepared_hint(args), ())
                if bucket and not _holds_nested_tensor(args):
                    for prepared in bucket:
                        if (
                            prepared.matches(self, args)
                            and (run := prepared.bound._run) is not None
                        ):
                            self._promote_back_prepared_call(prepared)
                            return run(*args)
        default_codes_hold = True
        if len(args) < self._num_params:
            if len(args) < self._keyed_default_args:
                # The fast paths key and guard the arguments that they are
                # given, and this call leaves out a default that keys
                # differently from call to call: it is the call that passes
                # its defaults.  (Checked behind the prepared calls, which are
                # of all the arguments and match none that leaves one out,
                # so that a prepared hit does not pay for the comparison.)
                return self(*self.normalize_args(*args))
            if self._custom_key_defaults:
                args += self._custom_key_defaults.get(len(args), ())
            if self._default_codes:
                # The fast key holds nothing of a function that the call
                # leaves out, and the entries of the dispatch cache are of
                # the code object that is recorded for it.  Where the
                # function has another by now, none of them serves the
                # call (under capture a hit is launched as it is found): it
                # goes on to its bind, which outside capture makes its
                # alias anew.
                default_codes_hold = self._default_codes_hold(len(args))
        # Runtime specialization extractors can inspect pointers/storage offsets.
        # Capture may reuse metadata-only entries; legacy Dynamo integration
        # needs their compiled launchers and cannot trace isolated binding.
        if (
            default_codes_hold
            and self._dispatch_cache
            and (
                not is_compiling
                or all(
                    _capture_safe_specialization(extractor)
                    for extractors in self._specialize_extra.values()
                    for extractor in extractors
                )
            )
        ):
            # Fast path: repeat call with argument metadata seen before. The
            # cache is only populated by calls that already took the slow
            # path below, so hitting it cannot skip autotuning/compilation.
            # (The cache stays empty under TPU compile capture, so this
            # cannot bypass auto_capture_call below.)
            fast_entry: _FastDispatchEntry | None = None
            if (
                self._key_fn is not None
                and not self.settings.distributed
                and not self._declares_process_group
            ):
                # Keyed kernels cannot use a prepared call. Build their legacy
                # exact key without allocating guard metadata on every launch.
                specialization_generation = self._specialization_generation
                dist_initialized = dist.is_initialized()
                try:
                    fast_key = self._fast_dispatch_key(
                        args, dist_initialized=dist_initialized
                    )
                    # The lookup hashes the key and compares it with the keys
                    # of earlier calls, by the ``==`` of a constexpr's value.
                    bound = (
                        None if fast_key is None else self._dispatch_cache.get(fast_key)
                    )
                except RecursionError as error:
                    raise self._endless_read(error) from error
                if fast_key is not None:
                    if bound is not None and bound._run is not None:
                        run = bound._run
                        if is_compiling:
                            return run(*args)
                        if (
                            bound._dispatch_generation == specialization_generation
                            and bound._run is run
                            and self._specialization_generation
                            == specialization_generation
                            and dist.is_initialized() == dist_initialized
                        ):
                            return run(*args)
                    fast_entry = _FastDispatchEntry(
                        fast_key,
                        (),
                        specialization_generation,
                    )
            else:
                # A keyed lookup above that returned None must fall back
                # to bind without another attempt at the same fast key.
                fast_entry = self._fast_dispatch_key_and_guards(args)
            if fast_entry is not None:
                fast_key = fast_entry.key
                try:
                    bound = self._dispatch_cache.get(fast_key)
                except RecursionError as error:
                    raise self._endless_read(error) from error
                if bound is not None and bound._run is not None:
                    run = bound._run
                    if is_compiling:
                        return run(*args)
                    # A compilation can discover a late specialization while a
                    # different thread is reading this cache. Revalidate fast-
                    # path state while the mapping is still current; the same
                    # lock protects specialization-driven invalidation.
                    with self._bind_lock:
                        cache = self._dispatch_cache
                        try:
                            current = cache.get(fast_key) is bound
                            if current and _dispatch_cache_is_bounded(
                                self.settings.backend
                            ):
                                # A hit moves its key to the end: the cache
                                # drops the key used longest ago.  (Not
                                # where it drops none: between the two steps
                                # the key is missing for a lock-free reader,
                                # such as a capture on another thread.)
                                cache[fast_key] = cache.pop(fast_key)
                        except RecursionError as error:
                            raise self._endless_read(error) from error
                        if current and bound._run is run:
                            entry = self._prepare_dispatch_entry(
                                args,
                                bound,
                                fast_entry,
                            )
                            if entry is not None:
                                if entry[0] is not None:
                                    self._prepared_call = entry[0]
                                if entry[1]:
                                    bound._dispatch_generation = (
                                        fast_entry.specialization_generation
                                    )
                            else:
                                run = None
                        else:
                            run = None
                    if run is not None:
                        return run(*args)
        if self.settings.backend == "pallas" and _TPU_COMPILE_CAPTURE:
            # Local import: _tpu_compile_capture pulls in the dynamo HOP machinery,
            # not ready when kernel.py first loads during ``import helion``.
            from .pallas._tpu_compile_capture import RUN_NORMAL
            from .pallas._tpu_compile_capture import auto_capture_call

            result = auto_capture_call(self, args)
            if result is not RUN_NORMAL:
                return cast("_R", result)
            return self.bind(args)(*args)
        bound = self.bind(args)
        if len(args) < self._keyed_default_args:
            # The bind read the defaults again and found one that keys
            # differently by now (``_read_keyed_default_args``).  It bound
            # the call that passes its defaults, which is the call to launch
            # and to publish as well.
            args = self.normalize_args(*args)
        elif len(args) < self._num_params and self._custom_key_defaults:
            # This bind may have discovered an arity-dependent custom key.
            # Publish under the same full key the next call will look up.
            args += self._custom_key_defaults.get(len(args), ())
        if bound.env.requires_fresh_binding:
            return bound._call_with_bound_args(*args)
        # (the tensors as they are passed, for the read behind the launch
        # that asks a ``key=`` function again)
        passed_layouts = (
            None
            if self._key_fn is None or is_compiling
            else _input_tensor_layouts(args)
        )
        result = bound(*args)
        if is_compiling:
            return result
        # Avoid a second bind for signatures the fast paths cannot support.
        # This cheap key check also captures a custom key exactly once.
        # It reads the arguments as the launch left them: host code can
        # change one in place, and a key function need not take what it has
        # become. Publication is optional, so an error of this read ends it
        # and is not the call's, with one exception: where the launch left
        # the arguments as they were passed, this module's own reads of
        # them have just passed and the error is the application's: its
        # ``key=`` function's, for the arguments as they were passed. That
        # one stays what the function raised (``_endless_read``). The
        # arguments are as they were passed where they still select the
        # binding that ran and every tensor among them has the layout it
        # was passed with: under dynamic shapes a length that changes
        # inside its size class keeps the binding's key, and a key function
        # reads the length. (Values that the kernel wrote are not compared:
        # a key function that reads them and fails keeps its error.)
        try:
            fast_entry = self._fast_dispatch_key_and_guards(args)
        except Exception:
            # (selected as the call that passes its defaults, with the key
            # the function gave for that call ahead of the launch: the
            # signature the binding that ran is keyed by, also for a call
            # that leaves a default out, whose own signature holds the
            # function's key for the arguments as given)
            if (
                self._cached_binding(
                    args,
                    _CUSTOM_KEY_UNSET
                    if self._key_fn is None
                    else bound._base_spec_key[-1],
                    with_defaults=True,
                )
                is bound
            ) and (
                passed_layouts is None
                or _input_tensors_laid_out_as(args, passed_layouts)
            ):
                raise
            return result
        if fast_entry is not None:
            fast_key = fast_entry.key
            # Resolve any late specialization and publish both fast paths as
            # one atomic update with respect to discovery and reset.
            with self._bind_lock:
                if self._has_specialization_extras:
                    # A late specialization may have keyed the arguments to
                    # another binding than the one that ran. Take the one
                    # the cache holds for them and make none: host code can
                    # change an argument in place (``scratch.set_(fresh)``
                    # through a second name of the tensor), the arguments
                    # are then others than the launch ran, and a binding of
                    # those can fail with the result computed. The next
                    # call binds what the cache does not hold. (Nor is
                    # anything refused here: a read that does not end
                    # publishes nothing, as for the store below.)
                    cached = self._cached_binding(
                        args,
                        # (the custom key this read captured)
                        _CUSTOM_KEY_UNSET
                        if self._key_fn is None
                        else fast_entry.key[len(args) + 1],
                    )
                    if cached is None:
                        return result
                    bound = cached
                if bound._run is not None:
                    entry = self._prepare_dispatch_entry(
                        args,
                        bound,
                        fast_entry,
                    )
                    if entry is not None:
                        cache = self._dispatch_cache
                        bounded = _dispatch_cache_is_bounded(self.settings.backend)
                        try:
                            if bounded:
                                # A key stored again moves to the end (as
                                # a hit's does, only where keys are dropped).
                                cache.pop(fast_key, None)
                            cache[fast_key] = bound
                        except RecursionError:
                            # The kernel has run, and publication is
                            # optional: a key whose store among the keys
                            # of earlier calls does not end is not
                            # published, and the next call binds.
                            return result
                        if bounded and len(cache) > _DISPATCH_CACHE_SIZE:
                            # The key used longest ago leaves.
                            try:
                                del cache[next(iter(cache))]
                            except RecursionError:
                                # Hashing that key again does not end at
                                # this depth of the stack (the kernel has
                                # run): the cache is emptied, which hashes
                                # nothing, so that it stays bounded; its
                                # keys' calls bind again.
                                cache.clear()
                        if entry[0] is not None:
                            self._prepared_call = entry[0]
                        if entry[1]:
                            bound._dispatch_generation = (
                                fast_entry.specialization_generation
                            )
        return result

    def _fixed_config_kind(
        self, *, force: bool = False
    ) -> Literal["default", "given"] | None:
        """How calls get a config without an autotune search: the default
        config under ``autotune_effort="none"`` (without configs, or when
        forced by ``force`` or ``force_autotune``), or the one config given
        (unless forced); ``None`` when they search."""
        settings = self.settings
        force = force or settings.force_autotune
        if settings.autotune_effort == "none" and (not self.configs or force):
            return "default"
        if not force and len(self.configs) == 1:
            return "given"
        return None

    def _selects_given_config(self, *, force: bool = False) -> bool:
        """Whether calls select one of the configs the application passed:
        the one of ``config=``, or the fastest of ``configs=[...]``. Such a
        config is compiled as written. ``force`` and ``force_autotune`` set
        the configs aside."""
        return not (force or self.settings.force_autotune) and bool(self.configs)

    def _has_a_set_config(self) -> bool:
        """Whether calls can run a config that is not the kernel's own: one from
        ``set_config``, or from a search that set the given configs aside."""
        with self._fresh_selections_lock:
            selections = [*self._fresh_selections.values()]
        bounds = list(self._bound_kernels.values())
        in_place = [bound._config_in_place for bound in bounds]
        return any(was_set for _, was_set in [*selections, *in_place])

    def reset(self) -> None:
        """
        Clears the cache of bound kernels, meaning subsequent calls will
        recompile and re-autotune.
        """
        with self._bind_lock:
            self._bound_kernels.clear()
            self._has_callback_selection = False
            self._aot_measurement_callbacks = None
            self._opaque_bindings.clear()
            self._dispatch_cache.clear()
            self._prepared_call = None
            # The bindings of a since-changed backend are gone; key by the
            # current one.
            self._keys_storage_aliases = get_backend(
                self.settings.backend
            ).orders_overlapping_inputs
            # Specialization extractors are discovered by tracing the host
            # function and can change after an explicit reset. Keeping the old
            # schema could hide newly discovered hl.specialize() calls.
            with self._specialize_extra_lock:
                # Replace rather than clear: in-flight omitted-default aliases
                # retain the old schema mapping while new work starts fresh.
                # The generation bump below retires every published list.
                self._specialize_extra = {}
                self._compiler_seed_specialize_extra = {}
                self._specialization_aliases = {}
                self._custom_key_defaults = {}
                self._renewed_signatures = set()
                self._bind_specialization_descriptors = {}
                self._bind_extended_signatures = set()
                self._cute_grouped_static_tail_extra_descriptors = {}
                self._cute_reduction_extent_descriptors = {}
                self._late_descriptor_extractors = {}
                self._has_specialization_extras = False
                self._has_keyed_call_records = False
                self._specialization_generation += 1
                with self._fresh_selections_lock:
                    # Together: a binding from before stores none behind this.
                    self._reset_generation += 1
                    self._fresh_selections.clear()
                self._fast_dispatch_schemas = {}

    @property
    def jax_fn(self) -> Callable[..., Any]:
        """A pure-JAX callable view of this Helion kernel.

        Pallas-backend kernels can be called directly with JAX arrays
        or tracers (i.e. inside ``jax.jit``) by going through this
        property.  The kernel's compile/specialize path runs the first
        time the callable is invoked; subsequent calls reuse the
        cached compilation just like ``__call__``.

        This only supports kernels compiled for the Pallas backend.
        """
        from .pallas.jax_export import make_jax_fn

        cached = getattr(self, "_jax_fn_callable", None)
        if cached is not None:
            return cast("Callable[..., Any]", cached)
        rv = make_jax_fn(self)
        # pyrefly: ignore [unsupported-attribute-set]
        self._jax_fn_callable = rv
        return rv


def apply_mark_static(
    env: CompileEnvironment, args: Sequence[object], fake_args: Sequence[object]
) -> None:
    """Mark the dims each tensor argument's ``torch._dynamo.mark_static()``
    names (its ``_dynamo_static_indices``) specialized in ``env``: the symbols
    of those sizes of its fake argument join ``env.specialized_vars``."""
    for arg, fake_arg in zip(args, fake_args, strict=True):
        if isinstance(arg, torch.Tensor) and isinstance(fake_arg, torch.Tensor):
            for dim in getattr(arg, "_dynamo_static_indices", ()):
                size = fake_arg.size(dim)
                if isinstance(size, torch.SymInt):
                    env.specialized_vars.update(_symint_free_symbols(size))


def _without_constexpr(args: Iterable[object]) -> list[object]:
    return [arg.value if isinstance(arg, ConstExpr) else arg for arg in args]


class BoundKernel(_AutotunableKernel, Generic[_R]):
    # Only an isolated binding for Inductor can carry a captured AOT model.
    _captured_heuristic: _CapturedHeuristic | None = None

    def __init__(
        self,
        kernel: Kernel[_R],
        args: tuple[object, ...],
        *,
        base_spec_key: tuple[Hashable, ...] | None = None,
        is_distributed: bool | None = None,
        cache_managed: bool = True,
        rewrite_ast: bool = True,
        index_dtype: torch.dtype | None = None,
    ) -> None:
        """
        Initialize a BoundKernel object.

        This constructor sets up the environment, compiles the kernel function, and prepares
        the arguments for execution.

        Args:
            kernel: The Kernel object to bind.
            args: A tuple of arguments to bind to the kernel.
            cache_managed: Whether this bound participates in the kernel's shared
                specialization and bound caches.
            rewrite_ast: Whether to apply the backend's AST customizations.
            index_dtype: The type of the indices, if not by the settings and ``args``.
        """
        super().__init__()
        kernel._validate_structural_policy()
        self.kernel = kernel
        self._reset_generation = kernel._reset_generation
        # Extending this bound's schema evicts all of its dispatch mappings.
        self._dispatch_generation: int | None = None
        # ``Kernel.__call__`` owns a shared prepared fast path, but callers may
        # also retain and invoke a BoundKernel directly (benchmark harnesses do
        # this deliberately). Keep the latest validated direct-call guard here.
        self._direct_prepared_call: _PreparedCall | None = None
        # What the trace takes ``torch.ones(n)`` for, also where the key does not
        # hold it (``Kernel._default_dtype_key``).
        self._default_dtype = torch.get_default_dtype()
        self._cache_managed = cache_managed
        self._pending_runtime_specialization_keys: set[str] = set()
        # The construction reads ``args`` in three places ahead of the
        # compile: here, for the index widths and the device below, and inside
        # the environment.  (The backend's ``on_bind`` between them may trace
        # the kernel: a compile already.)  After the compile it looks the key
        # up, inside a fourth one.
        try:
            self._has_input_fragment_aliases = _input_fragment_aliases(args) is not None
            # Which of the inputs are one tensor (or, where the backend
            # orders overlapping inputs, share storage): what the binding
            # was keyed and traced for, and what a direct call is compared
            # with (``_binding_of_call``).
            self._bound_tensor_aliases = _input_tensor_aliases(
                args, by_storage=kernel._keys_storage_aliases
            )
            if is_distributed is None:
                dist_initialized = dist.is_initialized()
                is_distributed = kernel._compute_is_distributed(
                    args, dist_initialized=dist_initialized
                )
            # Base specialization key from the REAL args (the same key bind() uses to
            # distinguish BoundKernels).  Reused in compile_config as the PyCodeCache
            # ``extra`` discriminator for backends that cache shape-specific module state
            # (Backend.requires_shape_specialized_module).  Must be computed on the real
            # args: fake_args turn scalar int/float/bool into SymInt/SymFloat/SymBool,
            # which the specialization extractors reject.
            reads = None
            if base_spec_key is None:
                # Direct construction has no enclosing bind to check the trace.
                reads = _TensorKeyReads()
                base_spec_key = kernel._base_specialization_key(
                    args, is_distributed=is_distributed, _reads=reads
                )
                reads.require_stable_layouts(args)
            self._base_spec_key = base_spec_key
            # Use the decision made after marker and custom key callbacks.
            is_distributed = cast(
                "bool", self._base_spec_key[-2 if kernel._key_fn is not None else -1]
            )
            # The exact sizes and strides of the inputs of the bind, where
            # the kernel's cache may come to key this binding on them: a
            # later binding of its signature can register that fact
            # (``Kernel._extend_compiler_seed_specializations``).  A
            # static-shape signature holds them already.  A binding of
            # reference mode traces nothing, so none of its kernel registers
            # a fact and the record would be read by no one.
            self._bind_input_tensor_metadata: tuple[Hashable, ...] | None = (
                _input_tensor_metadata(args, kernel._constexpr_params)
                if cache_managed
                and not kernel.settings.static_shapes
                and not is_ref_mode_enabled(kernel.settings)
                else None
            )
        except RecursionError as error:
            raise kernel._endless_read(error) from error
        self._run: Callable[..., _R] | None = None
        # The config in place, and whether the application set it past the kernel's own
        # ones (``Kernel._has_a_set_config``).  One attribute, so that a reader in
        # another thread gets both of one call.
        self._config_in_place: tuple[Config | None, bool] = (None, False)
        # The stored winner that this binding's cache answered its last
        # ``autotune`` with (``AutotuneCacheBase.autotune``; None: it ran a
        # search, or the cache's hits are no search results): ``autotune``
        # tunes again where code generation refuses that very config.
        self._selected_from_cache: Config | None = None
        # Whether a search has answered the refusal of a cached winner for
        # this binding in this process (``autotune``), and what the binding
        # compiled from its last tuning since (None: nothing).  The cache
        # can still hold a refused entry afterwards (the search stored none
        # or another refused one, or the store took none): one search
        # answers, whichever config the binding's entry holds later.
        self._retuned_cache_refusal = False
        self._retuned_config: Config | None = None
        # The same memory for the multi-shape searches that this binding
        # anchors (``Kernel.autotune_multi``), whose entries are keyed by
        # their workload: the keys of the workloads whose refused winner a
        # search has answered.
        self._retuned_multi_cache_refusals: set[Hashable] = set()
        self._compiler_seed_specialization_extractors: tuple[
            _CompilerSeedSpecializationExtractor, ...
        ] = ()
        self._compiler_seed_specialization_results: tuple[Hashable, ...] = ()
        # Direct BoundKernel calls bypass Kernel's dispatch cache. Remember the
        # first device-bearing argument path and the immutable SM-derived facts
        # per device so their hot path does not recursively walk args or query
        # device properties on every launch.
        self._compiler_seed_device_resolver: _ArgumentDeviceResolver | None = None
        self._compiler_seed_device_results: dict[
            torch.device,
            tuple[Hashable | None, ...],
        ] = {}
        self._compile_cache: ConfigCache[CompiledConfig] = ConfigCache()
        # Source an autotune render worker produced, keyed like the compile
        # cache and consumed by the next compile_config of that config.
        self._primed_renders: ConfigCache[tuple[str, object]] = ConfigCache()
        # Configs whose cached callable was loaded from a worker's source, on
        # a backend whose renders register specializations: those are
        # missing on this kernel until the parent renders the config itself.
        self._render_only_configs: ConfigCache[None] = ConfigCache()
        # Map a refused persistent config to its successful rolled retry
        # (``render_rolled_fallback``), including a row whose thread budget
        # shrinks when the retry counts the fixed tile beside it.
        self._rolled_fallbacks: ConfigCache[Config] = ConfigCache()
        # What runs in place of a default that the backend refused (``_with_fallback``).
        self._default_fallbacks: ConfigCache[Config] = ConfigCache()
        # Shape guards recorded past this index come from code generation.
        self._bind_guard_count = 0
        # The shape facts the first code generation started from, which every
        # later one starts from too where the backend's renders start alike
        # (``_start_codegen``).
        self._codegen_facts: CodegenFacts | None = None
        # Backend specialization descriptors recorded per generated config
        # (``Backend.after_codegen``; CuTe: hint-sized reduction extents).
        self._cute_reduction_extents: ConfigCache[tuple[Hashable, ...]] = ConfigCache()
        self._cache_path_map: ConfigCache[str | None] = ConfigCache()
        self._host_semantic_fingerprints: dict[
            tuple[_HostSemanticInputNormalization, tuple[object, ...]], str
        ] = {}
        self._fresh_input_layouts: tuple[Hashable, ...] | None = None
        # Direct to_code() has no call arguments, so keep this bound kernel's
        # construction-time tensor values as its stable weak fallback.
        self._runtime_tensor_refs_by_name = {
            name: weakref.ref(value)
            for name, value in zip(self.kernel.signature.parameters, args, strict=False)
            if isinstance(value, torch.Tensor)
        }
        # Bool and float arguments trace as unbacked symbols that carry no
        # value (an int keeps its value as the symbol's hint) and key a bound
        # kernel by type, so this one serves every value. A standalone export
        # that opts into it makes the ones its host code branches on concrete,
        # with the values of the call being exported or else these
        # construction-time values, and hard-codes them as constants of the
        # exported kernel.
        self._runtime_scalar_args_by_name: dict[str, bool | float] = {
            name: value
            for name, value in zip(self.kernel.signature.parameters, args, strict=False)
            if type(value) is bool or type(value) is float
        }
        # The parameters that the call gave as ``hl.constexpr(...)``: a repro
        # script that is written from the trace wraps their values again.
        self._constexpr_wrapped_args = frozenset(
            name
            for name, value in zip(self.kernel.signature.parameters, args, strict=False)
            if isinstance(value, ConstExpr)
        )
        self._first_compile_lock = _FirstCompileLock()
        self._backward_compiled: (
            tuple[Kernel[object], str, BoundKernel[object]] | None
        ) = None
        # The tiles that this kernel runs for a config, which its gradient has in it
        # (``helion.experimental.backward``).
        self._backward_tile_sizes: ConfigCache[dict[int, int]] = ConfigCache()
        # Distributed detection lives on Kernel so the same value feeds both the
        # specialization cache key and CompileEnvironment gating; that keeps a
        # symmetric-memory call from ever aliasing a non-distributed compiled
        # kernel of the same shape. See GitHub issue #3024.
        try:
            resolved_dtype, wide_empty_grid = _resolve_index_widths(
                self.kernel.settings, args
            )
            self._env = CompileEnvironment(
                _canonicalize_argument_device(_find_device(args)),
                self.kernel.settings,
                index_dtype=index_dtype or resolved_dtype,
                wide_empty_grid=wide_empty_grid,
                is_distributed=is_distributed,
            )
        except RecursionError as error:
            raise kernel._endless_read(error) from error
        # The original AOT bundler cannot preserve every backend schedule.
        # Carry this binding's actual deployment format into its search surface.
        self._env.config_spec.unversioned_aot_bundle = (
            runs_default_search(kernel.settings.autotuner_fn)
            and kernel.settings.autotune_cache == "AOTAutotuneCache"
            and kernel.cute_structural_policy is None
        )
        # The structural policy the traced IR will follow (None for backends
        # whose config schema does not depend on Settings).
        policy_type = self._env.backend.structural_policy_type()
        self._structural_policy = (
            None if policy_type is None else policy_type.from_settings(kernel.settings)
        )

        # Whether Inductor renders and tunes this binding under its graph's
        # facts (``inductor_call_facts``): set from the traced kernel below.
        self.reads_inductor_call_facts = self._env.backend.binds_inductor_call_facts
        if is_ref_mode_enabled(self.kernel.settings):
            self.fake_args = []  # type: ignore[assignment]
            self.host_function = None  # type: ignore[assignment]
            return

        self._env.backend.on_bind(self, args, rewrite_ast=rewrite_ast)

        with self.env:
            try:
                self._env.process_group_name = _find_process_group_name(
                    kernel.fn, args, is_distributed
                )
                assert len(args) == len(self.kernel.signature.parameters)
                self.fake_args: list[object] = []
                constexpr_args = {}
                for name, arg, annotation in zip(
                    self.kernel.signature.parameters,
                    args,
                    self.kernel._annotations,
                    strict=False,
                ):
                    if isinstance(arg, ConstExpr):
                        assert not isinstance(arg.value, torch.Tensor), (
                            "ConstExpr cannot be a tensor"
                        )
                        self.fake_args.append(arg.value)
                        constexpr_args[name] = arg.value
                    elif annotation is ConstExpr:
                        assert not isinstance(arg, torch.Tensor), (
                            "ConstExpr cannot be a tensor"
                        )
                        self.fake_args.append(arg)
                        constexpr_args[name] = arg
                    else:
                        self.fake_args.append(
                            self.env.to_fake(arg, ArgumentOrigin(name))
                        )

                # Merge where the kernel also keys by overlap; its backend may
                # since have changed (``Kernel._keys_storage_aliases``).
                if (
                    self.kernel._keys_storage_aliases
                    and self._env.backend.orders_overlapping_inputs
                ):
                    self._env.input_storage_aliases = _input_storage_aliases(
                        args, self.fake_args
                    )

                self._apply_mark_static(args)
                runtime_args = dict(
                    zip(self.kernel.signature.parameters, args, strict=False)
                )
            except RecursionError as error:
                raise kernel._endless_read(error) from error

            with (
                maybe_skip_dtype_check_in_meta_registrations(),
                patch_inductor_lowerings(),
                measure("BoundKernel.create_host_function"),
            ):
                try:
                    compiler = KernelCompiler(self.env)
                    with self.env.use_runtime_arg_values(runtime_args):
                        self.host_function: HostFunction = compiler.compile(
                            self.kernel.fn,
                            self.fake_args,
                            constexpr_args,
                            rewrite_ast=rewrite_ast,
                        )
                        self.env.key_traced_zeros()
                except Exception:
                    config = self.env.config_spec.default_config()
                    self.maybe_log_repro(log.warning, args, config=config)
                    raise
                self.reads_inductor_call_facts = (
                    self.env.backend.reads_inductor_call_facts(
                        self.env, self.host_function.device_ir
                    )
                )

                if self._cache_managed:
                    # The lookups of the key: its first ones where the bound
                    # kernel is built by hand and not by ``Kernel.bind``.
                    try:
                        if any(
                            isinstance(extractor, _RuntimeInputSpecializationExtractor)
                            and extractor.specialization is not None
                            and extractor.specialization.retains_input_identity
                            for extractor in self.kernel._specialize_extra.get(
                                self._base_spec_key, ()
                            )
                        ):
                            self.env.has_opaque_fragment_inputs = True
                        extensions = self.kernel._runtime_specialization_extensions(
                            self._base_spec_key, self.env.runtime_input_specializations
                        )
                    except RecursionError as error:
                        raise kernel._endless_read(error) from error
                    if extensions is None:
                        # A changed classifier or anchor cannot be merged merely
                        # because its source-site key happens to match.
                        self.env.requires_fresh_binding = True
                    else:
                        self._pending_runtime_specialization_keys = extensions
                if self.env.requires_fresh_binding:
                    # Frontend identity folding can disable shared reuse. Set
                    # this before snapshots/seeds, just as for isolated binds.
                    self._cache_managed = False
                if (
                    self.env.requires_fresh_binding
                    or self.env.has_opaque_fragment_inputs
                ):
                    self._fresh_input_layouts = self._snapshot_fresh_input_layouts(
                        runtime_args
                    )
                self.env.restrict_pid_types_for_persistent(args)
                self._bind_guard_count = len(self.env.shape_env.guards)

                self.env.config_spec.configure_epilogue_subtile_autotune(args)
                self.env.snapshot_tensor_descriptor_alignments(runtime_args)

                # Structural facts the compiler seeds and the search surface
                # read off the traced host function (recorded before
                # ``compiler_seed_configs`` runs; independent of the runtime
                # arguments).
                self.env.backend.host_structural_facts(
                    self.host_function, self.env.config_spec
                )
                device_ir = self.host_function.device_ir
                other_args = {
                    name: value
                    for name, value in runtime_args.items()
                    if not isinstance(value, torch.Tensor)
                }
                with self.env.use_runtime_arg_values(runtime_args):
                    # Ranking the seeds waits for a default config or a search,
                    # holding the arguments besides the tensors (held weakly)
                    # only where none of them holds a tensor.
                    waiting = (
                        None
                        if any(
                            _contains_tensor(value, set())
                            for value in other_args.values()
                        )
                        else deferred_seed_heuristics(self.env, device_ir)
                    )
                    if waiting is None:
                        self._rank_compiler_seeds(device_ir)
                    if not self._cache_managed:
                        self.env.snapshot_runtime_input_specialization_results(
                            runtime_args
                        )
                if waiting is not None:
                    self.env.config_spec.defer_compiler_seeds(
                        functools.partial(
                            self._rank_deferred_compiler_seeds, device_ir, other_args
                        )
                    )
                # Grid floors are chosen before ranking and also with
                # heuristics disabled. When visible devices differ in SM
                # count the extra fact also partitions disk and AOT keys.
                grid_facts: frozenset[CompilerHeuristicSpecializationFact] = (
                    frozenset({"device_num_sm"})
                    if self.config_spec.grid_needs_device_key()
                    else frozenset()
                )
                self._compiler_seed_specialization_extractors = (
                    _compiler_seed_specialization_extractors(
                        compiler_seed_specialization_facts(
                            self.env.backend_name,
                            self.config_spec.autotuner_heuristics
                            if waiting is None
                            else waiting,
                            self.env,
                        )
                        | self.env.compiler_fact_specialization_facts
                        | grid_facts,
                        self.settings.persistent_reserved_sms,
                        static_shapes=self.settings.static_shapes,
                        constexpr_params=kernel._constexpr_params,
                    )
                )
                self._compiler_seed_specialization_results = tuple(
                    extractor(args)
                    for extractor in self._compiler_seed_specialization_extractors
                )
                if any(
                    extractor.fact != "input_tensor_metadata"
                    for extractor in self._compiler_seed_specialization_extractors
                ):
                    self._compiler_seed_device_resolver = (
                        _ArgumentDeviceResolver.from_values(args)
                    )
                    self._compiler_seed_device_results[self.env.device] = tuple(
                        (None if extractor.fact == "input_tensor_metadata" else result)
                        for extractor, result in zip(
                            self._compiler_seed_specialization_extractors,
                            self._compiler_seed_specialization_results,
                            strict=True,
                        )
                    )

                with self.env.use_runtime_arg_values(runtime_args):
                    register_compiler_coverage_groups(
                        self.env, self.host_function.device_ir
                    )
        self._env.backend.after_bind(self, args)
        if reads is not None:
            reads.require_stable_layouts(args)

    @contextlib.contextmanager
    def _persistent_cache_key(
        self, args: Sequence[object]
    ) -> Generator[BoundKernelInMemoryCacheKey, None, None]:
        """Check the base signature before publishing a schema and again
        after the extractors and any cache-specific input reads."""
        reads = _TensorKeyReads()
        signature = self.kernel._base_specialization_key(args, _reads=reads)
        # Both user keys and constexpr arguments may run caller code
        # on equality, even when the kernel has no key callback.
        check = _TensorKeyReads.for_case(self.kernel, args)
        if _without_default_dtype(signature) != _without_default_dtype(
            self._base_spec_key
        ):
            raise exc.InvalidAPIUsage(
                "A persistent cache key must match the binding's input signature"
            )
        reads.require_stable_layouts(args)
        check.require_stable_layouts(args)
        # Persistent keys omit the default dtype. Publish the in-memory
        # schema only under the original binding's complete signature.
        key = self.kernel._create_bound_kernel_cache_key(
            self, tuple(args), self._base_spec_key, persistent=True
        )
        check.require_stable_layouts(args)
        # Equal function keys can carry distinct code objects. Retain
        # this invocation's objects for the serializer and diagnostics.
        yield dataclasses.replace(
            key, specialization_key=_without_default_dtype(signature)
        )
        reads.require_stable_layouts(args)
        check.require_stable_layouts(args)

    def _rank_compiler_seeds(self, device_ir: DeviceIR) -> None:
        """Rank this binding's compiler seeds, the user's autotune seeds after
        them (``compiler_seed_configs``)."""
        seeds = self.env.config_spec.seeds
        # Fixed blocks derived from registered widths and host arguments
        # need the same symbol origins as code generation. This also runs
        # on a deferred first read, outside the original binding context.
        assert self.host_function is not None
        with self.host_function:
            seeds.compiler_seed_configs = compiler_seed_configs(self.env, device_ir)
        if not self.env.settings.disable_autotuner_heuristics:
            for seed_config in self.env.config_spec.autotune_seed_configs():
                if seed_config not in seeds.compiler_seed_configs:
                    seeds.compiler_seed_configs.append(seed_config)

    def _rank_compiler_seeds_again(self, args: Sequence[object]) -> None:
        """Rank the seeds of this binding once more, on ``args``, and declare the
        coverage, whose witnesses are copies of seeds, again: what some of the
        seeds rest on no longer holds (``ConfigSpec.seeds_rest_on_addresses``)."""
        self.env.config_spec.seeds_rest_on_addresses = False
        args = self.kernel.normalize_args(*args) if args else ()
        values = dict(zip(self.kernel.signature.parameters, args, strict=False))
        assert self.host_function is not None
        with self.env.use_runtime_arg_values(values):
            self._rank_deferred_compiler_seeds(
                self.host_function.device_ir, values, again=True
            )

    def _rank_deferred_compiler_seeds(
        self,
        device_ir: DeviceIR,
        other_args: dict[str, object],
        *,
        again: bool = False,
    ) -> None:
        """The seeds a binding deferred (``ConfigSpec.defer_compiler_seeds``),
        ranked on the arguments it was bound with: ``other_args``, those
        besides its tensors, and the tensors of the call underway or else its
        own while they live (as code generation reads them,
        ``_runtime_arg_values_for_codegen``).  It runs in this binding's
        environment, wherever the first read is, and keys the input-size
        guards it records, if any, as code generation does.  ``again``: the seeds
        were ranked before, and the coverage declared."""
        with contextlib.ExitStack() as stack:
            active = (
                CompileEnvironment.current()
                if CompileEnvironment.has_current()
                else None
            )
            if active is not self.env:
                if active is not None:
                    stack.enter_context(active.suspend())
                stack.enter_context(self.env)
            stack.enter_context(self._runtime_arg_values_for_codegen())
            values = {**other_args, **self.env.runtime_arg_values_by_name}
            stack.enter_context(self.env.use_runtime_arg_values(values))
            shape_env = self.env.shape_env
            guards = (
                len(shape_env.guards),
                len(shape_env.replacements),
                len(self.env.keyed_size_equalities),
            )
            if again:
                self.env.config_spec.forget_compiler_coverage_groups()
            self._rank_compiler_seeds(device_ir)
            if again:
                register_compiler_coverage_groups(self.env, device_ir)
            if guards != (
                len(shape_env.guards),
                len(shape_env.replacements),
                len(self.env.keyed_size_equalities),
            ):
                self._publish_guarded_input_facts()

    def _apply_mark_static(self, args: tuple[object, ...]) -> None:
        """
        Apply torch._dynamo.mark_static() markings from input tensors.

        This reads _dynamo_static_indices from each tensor argument and marks
        the corresponding dimensions as specialized (constant) in the kernel.
        """
        apply_mark_static(self.env, args, self.fake_args)

    def _compiler_seed_result_at_bind(
        self, extractor: _CompilerSeedSpecializationExtractor
    ) -> Hashable:
        """What ``extractor`` gives for the arguments of the bind, for the
        key of a binding that does not hold its fact
        (``Kernel._extend_compiler_seed_specializations``): their sizes and
        strides as the bind recorded them, and the SM count of their device,
        which is asked now and is the same for the life of a process."""
        if extractor.fact == "input_tensor_metadata":
            return extractor.fact, self._bind_input_tensor_metadata
        return extractor.for_device(self.env.device)

    @property
    def env(self) -> CompileEnvironment:  # pyrefly: ignore[bad-override]
        return self._env

    def _creates_wide_tensor(self) -> bool:
        """Whether the kernel loads or stores a tensor of its own that its Int32 indices
        cannot reach. A kernel of dynamic shapes serves other sizes than those it is
        traced with, so that its trace does not tell. Nor does it for a size or stride
        that is an argument or a block size."""
        settings = self.kernel.settings
        if (
            self.host_function is None
            or settings.index_dtype is not None
            or not settings.static_shapes
            or self.env.index_dtype != torch.int32
            or not self.env.backend.widens_for_created_tensors
        ):
            return False
        tensors = (
            node.meta["val"]
            for info in self.host_function.device_ir.graphs
            for node in info.graph.nodes
            if node.target is _host_tensor
        )
        return any(
            _tensor_index_class(
                tensor, None, use_strides=not tensor._has_symbolic_sizes_strides
            )
            for tensor in tensors
            if all(isinstance(size, int) for size in tensor.size())
        )

    @property
    def settings(self) -> Settings:
        """
        Retrieve the settings associated with the kernel.

        Returns:
            Settings: The settings of the kernel. In a search, its own copy of them.
        """
        return settings_here(self.kernel.settings)

    def _keyed_argument(self, position: int) -> Hashable:
        """What the base specialization key of this binding holds of the
        argument at ``position``: ``Kernel._base_specialization_key`` writes
        one entry an argument, in the arguments' order, behind the entry of
        the kernel's structural policy where it has one."""
        return self._base_spec_key[
            position + (self.kernel.cute_structural_policy is not None)
        ]

    @property
    def config_spec(self) -> ConfigSpec:
        """
        Retrieve the configuration specification for the kernel.

        Returns:
            ConfigSpec: The configuration specification.
        """
        return self.env.config_spec

    @property
    def configs(self) -> list[Config]:
        """Return the kernel's configured configs (alias for `self.kernel.configs`)."""
        return self.kernel.configs

    def _normalize_config(self, config: ConfigLike | StructuralConfig) -> Config:
        self.kernel._validate_structural_policy()
        if isinstance(config, StructuralConfig):
            require_same_structural_policy(
                config.policy, self._structural_policy, context="Late config envelope"
            )
            return config.config
        if isinstance(config, Config):
            return config
        # pyrefly: ignore [bad-argument-type]
        return Config(**config)

    def _normalized_config_copy(self, config: ConfigLike) -> Config:
        normalized = self.env.config_spec.normalized_config(
            self._normalize_config(config)
        )
        # A config the backend refused to render with a reduction kept
        # persistent compiles as its rolled form.
        return self._rolled_fallbacks.get(normalized, normalized)

    def render_rolled_fallback(
        self, config: Config, render: Callable[[Config], ast.Module]
    ) -> tuple[Config, ast.Module]:
        """Return the config and its render, retrying a refused persistent
        reduction in chunks when the backend can roll it.

        On BackendUnsupported or InvalidConfig, normalize again without an
        override's request for persistence (``_override_persistence``) or
        a layout that holds a wide row in registers (``_wide_persistent_rows``).
        With the latter flag off, CuTe can also count fixed tile threads
        that leave too few threads for a single otherwise persistent row.  A
        refusal of a row inside the lanes of another slice
        (``Backend.refuses_a_row_inside_lanes``) rolls every row.
        Retry only if a persistent slot becomes a chunk. Cache a successful
        retry and warn; otherwise propagate the original refusal if nothing
        rolled, or the retry's own error if it failed.
        """
        config = self._rolled_fallbacks.get(config, config)
        try:
            return config, render(config)
        except (exc.BackendUnsupported, exc.InvalidConfig) as refusal:
            spec = self.env.config_spec
            rolled = spec.normalized_config(
                config,
                _override_persistence=False,
                _wide_persistent_rows=False,
                _rows_inside_lanes=not self.env.backend.refuses_a_row_inside_lanes(
                    refusal
                ),
            )
            # The slots the config keeps persistent and the rolled form rolls.
            slots = [
                i
                for i, (loop, chunk) in enumerate(
                    zip(config.reduction_loops, rolled.reduction_loops, strict=False)
                )
                if loop is None and chunk is not None
            ]
            if not slots:
                raise
            module = render(rolled)
            self._rolled_fallbacks[config] = rolled
            marked = [i for i in slots if spec.reduction_loops[i].override_persistent]
            if marked:
                spec.warn_override_persistence_refused(refusal)
            if wide := [i for i in slots if i not in marked]:
                spec.warn_wide_persistent_rows_refused(refusal, wide)
            return rolled, module

    def config_envelope(self, config: ConfigLike) -> CuteStructuralConfig:
        """Snapshot a config and this bound's policy for a later pre-binding load."""
        if self._structural_policy is None:
            raise ValueError("Config policy envelopes require backend='cute'")
        return CuteStructuralConfig(
            self._normalize_config(config), self._structural_policy
        )

    def format_kernel_decorator(self, config: ConfigLike, settings: Settings) -> str:
        """Return the @helion.kernel decorator capturing backend codegen settings."""
        if self is not None and self.kernel.cute_structural_policy is not None:
            config = self.config_envelope(config)
        parts = [
            f"config={config.__repr__()}",
            f"static_shapes={settings.static_shapes}",
        ]
        if settings.index_dtype is not None:
            parts.append(f"index_dtype={settings.index_dtype}")
        if settings.split_k_reduction != "accumulator":
            # The split-K forms a config may take: a printed config replays
            # under the setting it was chosen under (helion.inductor emits
            # split_k_reduction="output" under torch's default flags).
            parts.append(f"split_k_reduction={settings.split_k_reduction!r}")
        # Resolved from the settings' backend: callers pass foreign Settings
        # and ``self`` may be None.
        parts.extend(get_backend(settings.backend).decorator_settings(settings))
        return f"@helion.kernel({', '.join(parts)})"

    def to_code(
        self,
        config: ConfigLike | None = None,
        *,
        options: OutputCodeOptions | None = None,
        emit_repro_caller: bool = False,
        output_origin_lines: bool | None = None,
    ) -> str:
        """
        Generate backend-specific code for the kernel based on the given configuration.

        Args:
            config: The configuration to use for code generation.
            options: Optional :class:`~helion.runtime.kernel.OutputCodeOptions`.
                With ``allow_helion_deps=False`` the returned module is
                self-contained (no ``helion`` import at runtime); ``jax_fn=True``
                (Pallas only) emits a pure-JAX module operating on ``jax.Array``s.
                ``None`` keeps the default behavior.
            emit_repro_caller: Emits a main function to call the kernel with example inputs.

        Generated source preserves already-evaluated literal parameter defaults,
        including complex numbers and recursively immutable tuples.
        Other defaults, such as mutable objects, functions and config fragments,
        must be passed explicitly when calling a raw generated or standalone
        entrypoint. Their original default expressions are never re-executed.
        :meth:`compile_config` retains all original evaluated defaults.

        Where the kernel's host code calls ``torch.promote_types`` on the
        dtypes of its inputs, the generated host code names the dtype that
        call returns for this binding's dtypes, as the module that
        :meth:`compile_config` builds does (the source is the same), and
        keeps the call for a launch under a torch function mode, which sees
        and may answer it: ``torch.float32 if not
        torch._C._is_torch_function_mode_enabled() else
        torch.promote_types(x.dtype, y.dtype)``.  The
        kernel's dispatch checks those dtypes on every call; the callable
        that :meth:`compile_config` returns does not, and is for inputs of
        the binding's types.  A dependency-free export
        (``allow_helion_deps=False``) and ``jax_fn`` keep the call alone:
        whoever loads such a module may pass other dtypes.

        Returns:
            str: The generated code as a string.

        Raises:
            RefEagerModeCodePrintError: The kernel is in reference mode
                (``ref_mode=RefMode.EAGER`` or ``HELION_INTERPRET=1``), which
                runs the kernel's Python and generates no code.
        """
        if is_ref_mode_enabled(self.kernel.settings):
            # ``__init__`` builds no host function in reference mode.
            raise exc.RefEagerModeCodePrintError
        if config is None:
            _, code = self._with_fallback(
                self._require_implicit_config(),
                functools.partial(
                    self.to_code,
                    options=options,
                    emit_repro_caller=emit_repro_caller,
                    output_origin_lines=output_origin_lines,
                ),
            )
            return code
        renders_start_alike = self.env.backend.renders_start_alike()
        # The guard facts of a render whose backend starts renders alike,
        # published once the compile lock is released (below).
        guarded_facts: list[PreparedMetadataSpecializationExtractor] | None = None
        with (
            # Where renders start alike, Dynamo's compile lock keeps other
            # threads' renders of the binding out (``_start_codegen``). It is
            # taken before the environment is entered, the order of a
            # torch.compile, which holds it around its backend.
            compile_lock if renders_start_alike else contextlib.nullcontext(),
            self.env,
            measure("BoundKernel.to_code"),
        ):
            # Work on a copy so the caller's Config is not mutated with defaults
            # specific to this BoundKernel's config_spec.
            if options is not None and not options.allow_helion_deps:
                config = self.env.backend.standalone_config(
                    self.config_spec, self._normalize_config(config)
                )
            config = self._normalized_config_copy(config)
            jax_fn = options is not None and options.jax_fn
            dependency_free = (
                options is not None and not jax_fn and not options.allow_helion_deps
            )
            if options is not None:
                # An export the backend has for no config of this bound
                # kernel is refused here, not after code generation:
                # generating code may specialize sizes on the bound kernel,
                # and a call that then failed would leave them to the
                # configs after it.
                self.env.backend.check_export(self, options)
            with (
                self._runtime_arg_values_for_codegen(),
                # The module's own launcher validates the arguments' metadata
                # and holds no cache key.
                self.env.without_per_call_facts()
                if dependency_free or jax_fn
                else contextlib.nullcontext(),
                measure("BoundKernel.generate_ast"),
                # an export is called by whoever loads it
                host_expressions_as_written()
                if jax_fn or dependency_free
                else contextlib.nullcontext(),
            ):

                def render(config: Config) -> ast.Module:
                    self._start_codegen()
                    self.env.backend.before_codegen(self, config)
                    # pyrefly: ignore [bad-argument-type]
                    return generate_ast(self.host_function, config, emit_repro_caller)

                try:
                    config, root = self.render_rolled_fallback(config, render)
                except (exc.BackendUnsupported, exc.InvalidConfig):
                    if not self.env.can_guard_static_aot_call:
                        raise
                    checked = self.env.backend.render_checked_static_aot(
                        self, config, render
                    )
                    if checked is None:
                        raise
                    root = checked
                # Code generation can guard on input sizes too.
                if renders_start_alike:
                    # Taken now, while no other render can restore the shape
                    # facts, and published after the compile lock is
                    # released: publishing takes the kernel's bind lock,
                    # which a bind holds while it waits for the compile lock.
                    guarded_facts = self._guarded_input_facts_to_publish()
                else:
                    self._publish_guarded_input_facts()
                self.env.backend.after_codegen(self, config)
            if output_origin_lines is None:
                output_origin_lines = self.settings.output_origin_lines
            import_lines: list[str] = []
            body_start = 0
            for i, stmt in enumerate(root.body):
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    if not (
                        isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
                    ):
                        import_lines.append(ast.unparse(stmt))
                    continue
                body_start = i
                break
            else:
                body_start = len(root.body)
            body_root = ast.Module(body=root.body[body_start:], type_ignores=[])
            ast.fix_missing_locations(body_root)
            private_globals = needs_kernel_scope(root, self.kernel.name)
        if guarded_facts is not None:
            self.kernel._publish_guard_facts(self, guarded_facts)
        # Export after codegen and outside the fake-tensor environment: backends
        # may capture launch metadata before rewriting the module. Check jax_fn
        # first because it supports both dependency modes.
        if jax_fn:
            from .._compiler.output_code_utils import build_jax_fn_module
            from .._compiler.output_code_utils import capture_jax_launch_metadata

            assert options is not None
            jax_meta = capture_jax_launch_metadata(self, config)
            body_root = build_jax_fn_module(
                self, options, import_lines, body_root, jax_meta
            )
        elif dependency_free:
            from .._compiler.output_code_utils import build_dependency_free_code

            assert options is not None
            body_root = build_dependency_free_code(
                self, options, import_lines, body_root
            )
        imports = "\n".join(import_lines)
        with measure("BoundKernel.unparse"):
            # Exports can add dependencies in either part of the module.
            # In particular the JAX launcher puts its imports in the header.
            if private_globals or (
                (dependency_free or jax_fn)
                and (
                    needs_kernel_scope(body_root, self.kernel.name)
                    or needs_kernel_scope(ast.parse(imports), self.kernel.name)
                )
            ):
                body_root = scope_kernel_globals(body_root, self.kernel.name)
            body = unparse(body_root, output_origin_lines=output_origin_lines)
        if imports:
            return f"from __future__ import annotations\n\n{imports}\n\n{body}"
        return f"from __future__ import annotations\n\n{body}"

    def to_triton_code(
        self,
        config: ConfigLike | None = None,
        *,
        emit_repro_caller: bool = False,
        output_origin_lines: bool | None = None,
    ) -> str:
        """Backward-compatible alias for :meth:`to_code`."""
        return self.to_code(
            config,
            emit_repro_caller=emit_repro_caller,
            output_origin_lines=output_origin_lines,
        )

    def has_compiled_config(self, config: ConfigLike) -> bool:
        """Whether ``compile_config(config)`` would hit this kernel's compile cache.

        A config the strict normalization rejects (a search candidate carrying
        a knob its other knobs do not admit, e.g. a grouped register profile
        on a schedule without one) is not compiled: it answers ``False`` and
        the compile path reports the rejection for that one config, instead
        of the rejection aborting the batch that asked.
        """
        try:
            normalized = self._normalized_config_copy(self._normalize_config(config))
        except exc.InvalidConfig:
            return False
        return normalized in self._compile_cache

    def prime_rendered_code(
        self, config: ConfigLike, code: str, record: object = None
    ) -> None:
        """Hand :meth:`compile_config` the source a render worker made for ``config``.

        Honoured only while the autotuner measures candidates: the next
        ``compile_config(config)`` loads ``code`` instead of generating it.
        ``record`` is what the worker's backend sent with the source because
        the search needs it (``Backend.render_record``); the backend takes it
        at that compile (``Backend.adopt_render_record``).

        On a backend whose renders register specializations
        (``Backend.render_registers_specializations``: CuTe), those are
        missing for that config, and its first ``compile_config`` outside the
        search renders it again, so a config that runs for real always went
        through this process's code generation; that render happens when the
        selected config is set on the kernel, after the search returned and
        outside its wall-clock budget. Workers render from the parent's
        state at fork time; with ``static_shapes=False`` that state holds
        the sizes the parent's own renders have specialized so far, so
        ``code`` can differ from what this process generates for ``config``
        at another time (``KNOWN_GAPS.md``,
        to-code-specializes-sizes-for-later-configs and
        render-history-changes-source).

        On the others (Triton) the kernel loaded from ``code`` is the one
        that runs wherever it stays in the compile cache, like one rendered
        here (the ephemeral cache of :meth:`autotune` still evicts the
        winner, which is rendered again). ``code`` then has to be the source
        this process would render now, from a render that left the state
        later renders are known to read as it is: the autotuner hands over
        no other (``RenderAhead``'s ``shape_state``,
        ``render_pool.shape_env_state``; see
        :mod:`helion.autotuner.render_pool`), and the load publishes the
        guard facts.
        """
        normalized = self._normalized_config_copy(self._normalize_config(config))
        self._primed_renders[normalized] = (code, record)

    def _forget_unrendered_configs(self) -> None:
        """Drop the configs whose code came from a render worker: this process has
        published nothing of what it rests on."""
        for config in list(self._render_only_configs):
            self._compile_cache.pop(config, None)
        self._render_only_configs.clear()

    def _forget_compiled_configs(self) -> None:
        """Drop the code that the binding has compiled, or was handed, for
        configs, so that ``compile_config`` generates each again: for a
        caller that changed what code generation rests on.  The config that
        the binding runs stays as it is."""
        self._compile_cache.clear()
        self._cache_path_map.clear()
        self._primed_renders.clear()
        self._render_only_configs.clear()
        self._backward_tile_sizes.clear()

    def compile_config(
        self, config: ConfigLike | None = None, *, allow_print: bool = True
    ) -> CompiledConfig:
        """
        Compile the kernel for a specific configuration.

        Args:
            config: The configuration to compile the kernel with.
            allow_print: Set to suppress printing the output code when autotuning.

        Returns:
            CompiledConfig: A callable object representing the compiled kernel.
                Its omitted arguments use the original evaluated parameter
                defaults, including their object identities.
        """
        if config is None:
            _, compiled = self._with_fallback(
                self._require_implicit_config(),
                functools.partial(self.compile_config, allow_print=allow_print),
            )
            return compiled
        requested_config = self._normalize_config(config)
        config = self._normalized_config_copy(requested_config)
        dist_check_config_consistancy(
            config, process_group_name=self._env.process_group_name
        )
        primed = self._primed_renders.pop(config, None)
        if (rv := self._compile_cache.get(config)) is not None:
            if config in self._render_only_configs and not _SEARCHING_CANDIDATES.get():
                # Loaded from a render worker's source for a measurement; a
                # config about to run for real is rendered here so to_code
                # records its guard facts and CuTe specializations.
                self._render_only_configs.pop(config, None)
                del self._compile_cache[config]
            else:
                self.env.backend.after_compile(self, config)
                return rv
        device_index = (
            self._env.device.index if self._env.device.index is not None else 0
        )
        self.env.backend.setup_compile_cache_dir(device_index)
        try:
            if primed is not None and _SEARCHING_CANDIDATES.get():
                triton_code, record = primed
                if self.env.backend.render_registers_specializations():
                    self._render_only_configs[config] = None
                else:
                    # ``primed`` is what a render here would produce now, and
                    # that render would leave nothing that later renders are
                    # known to read (the pool's ``shape_env_state`` check);
                    # of what this process publishes, the guard facts.
                    with self.env:
                        self._publish_guarded_input_facts()
                    self._render_only_configs.pop(config, None)
                if record is not None:
                    self.env.backend.adopt_render_record(self, config, record)
            else:
                triton_code = self.to_triton_code(
                    config, emit_repro_caller=self.settings.print_output_code
                )
                # The render of a config that rolls what it kept persistent
                # keys that rolled config (``render_rolled_fallback``).
                config = self._rolled_fallbacks.get(config, config)
                self._render_only_configs.pop(config, None)
            # static_shapes=True keys a distinct BoundKernel per input shape (see
            # _tensor_key), but PyCodeCache keys compiled modules by SOURCE TEXT, so
            # two shapes that emit byte-identical source (e.g. compact_worklist, whose
            # token dim enters only via runtime offsets + a data-dependent loop) would
            # share one module.  For backends whose generated module caches shape-
            # specific state (Backend.requires_shape_specialized_module -- e.g. Pallas
            # output-meta descriptors proved fixed by the input specialization),
            # that shared module returns the first shape's cached output extent for
            # both. Fold the text of the specialization key into the PyCodeCache key
            # (via ``extra``, leaving the source untouched) so that two shapes do not
            # share a module: the key that distinguishes BoundKernels
            # (``self._base_spec_key``, computed from the real args in __init__)
            # covers shape/dtype/stride recursively through nested container args.
            # The text is no name of the BoundKernel: two unequal keys can print
            # alike (identity-keyed defaults whose values print alike; defaults that
            # differ by a set's iteration order or by which of two equal holders a
            # place comes back to, ``_default_text``; two code objects with one
            # contents at two places, ``_persistent_key_text``, which names the
            # module that the code cache writes to disk alike in every process).
            # Kernels whose code differs are kept apart by the generated source,
            # which is part of the same PyCodeCache key.
            cache_extra = ""
            if (
                self.settings.static_shapes
                and self.env.backend.requires_shape_specialized_module
            ):
                cache_extra = _persistent_key_text(
                    repr(self._base_spec_key), self._base_spec_key
                )
            if self.kernel.cute_structural_policy is not None:
                cache_extra += self.extra_cache_key()
            with measure("BoundKernel.PyCodeCache.load"):
                module = PyCodeCache.load(triton_code, extra=cache_extra)
            self.env.backend.annotate_compiled_module(
                module, triton_code, self.kernel.name
            )
        except Exception:
            log.warning(
                "Helion compiler triton codegen error for %s",
                self.format_kernel_decorator(requested_config, self.settings),
                exc_info=True,
            )
            if self.settings.print_repro:
                # The arguments of the trace, with the bool and float values
                # that the binding has in place of their symbols, and with
                # ``hl.constexpr(...)`` around the values that the call gave so.
                repro_args = [
                    ConstExpr(fake)
                    if name in self._constexpr_wrapped_args
                    else self._runtime_scalar_args_by_name.get(name, fake)
                    for name, fake in zip(
                        self.kernel.signature.parameters, self.fake_args, strict=True
                    )
                ]
                self.maybe_log_repro(log.warning, repro_args, config=requested_config)
            raise
        if allow_print:
            log.info("Output code written to: %s", module.__file__)
            log.debug("Debug string: \n%s", LazyString(lambda: self._debug_str()))

            # for distributed kernel, print rank1 code since rank0
            # code can skip some offset computation.
            if (
                not dist.is_initialized() or dist.get_rank() == 1
            ) and self.settings.print_output_code:
                log.info("Output code: \n%s", triton_code)
                print(f"# Output code written to: {module.__file__}", file=sys.stderr)
                print(triton_code, file=sys.stderr)
        rv = _with_evaluated_defaults(
            getattr(module, self.kernel.name), self.kernel.signature
        )
        self._compile_cache[config] = rv
        self._cache_path_map[config] = module.__file__
        self.env.backend.after_compile(self, config)
        return rv

    def bench_compile_config(
        self,
        config: Config | dict[str, object] | None = None,
        *,
        allow_print: bool = True,
    ) -> Callable[..., object]:
        return self.compile_config(config, allow_print=allow_print)

    def extra_cache_key(self) -> str:
        """Return extra data folded into the disk-cache key.

        Returns ``""`` by default, leaving the cache key unchanged.  Code
        generated for calls that hold fewer facts than the binding's own
        launches (an Inductor render, ``inductor_call_facts``) keys by those
        facts: a config tuned for one set of calls may be refused for another.
        Non-default math codegen settings (``fast_math``, ``fp_contraction``,
        ``dot_precision``) also alter the generated instructions and optimal
        schedule for the same kernel source and arguments, so they are folded
        into the key when set away from their static defaults.
        """
        policy = self.kernel.cute_structural_policy
        key = "" if policy is None else f"cute_structural_policy:{policy.identity()}"
        env = self.env
        if env.input_alignment_limit is not None or not env.dispatch_guards_enforced:
            strides = sorted(map(repr, env.symbolic_stride_sources))
            key += (
                f"call_facts:{env.input_alignment_limit}:"
                f"{env.dispatch_guards_enforced}:{strides}"
            )
        settings = env.settings
        math_parts: list[str] = []
        if settings.fast_math:
            math_parts.append("fast_math=1")
        if not settings.fp_contraction:
            math_parts.append("fp_contraction=0")
        mapped_dot = env.backend.map_dot_precision(settings.dot_precision)
        ref_dot = (
            default_dot_precision(settings.backend, device=env.device)
            if env.device.type == "cuda"
            else settings._host_default_dot_precision
        )
        default_dot = env.backend.map_dot_precision(ref_dot)
        if mapped_dot != default_dot:
            math_parts.append(f"dot_precision={mapped_dot}")
        if math_parts:
            key += f"math_settings:{','.join(math_parts)}"
        return key

    def supports_subprocess_benchmark(self) -> bool:
        return True

    def is_cacheable(self) -> bool:
        return not self.env.requires_fresh_binding

    def written_arg_indices(self, args: Sequence[object]) -> frozenset[int]:
        """The positions among the flattened ``args`` of those that hold a tensor
        that the device code may write: with a store or an atomic, through a view or
        a name that the host code gives it, or in an opaque op that is given the
        tensor (``hl.inline_triton``, ``hl.triton_kernel``, a distributed op). Not
        one that the code reaches through a device pointer only. Empty in reference
        mode, which builds no device code."""
        host = self.host_function
        if host is None:
            return frozenset()
        with self.env, host:
            written = written_storage_ids(host.device_ir)
            # By their paths: this binding also serves a call whose dicts have their
            # entries in another order.
            stored = {
                path
                for path, arg in zip(
                    _leaf_paths(self.fake_args),
                    tree_flatten(self.fake_args)[0],
                    strict=True,
                )
                if any(
                    isinstance(leaf, torch.Tensor) and _storage_id(leaf) in written
                    for leaf in _input_tree_leaves(arg)
                )
            }
        return frozenset(
            index for index, path in enumerate(_leaf_paths(args)) if path in stored
        )

    @property
    def takes_other_tensor_objects(self) -> bool:
        return self.host_function is not None

    @functools.cached_property
    def reaches_past_its_arguments(self) -> bool:
        host = self.host_function
        if host is None:
            return False
        with self.env, host:
            return reaches_past_arguments(host.device_ir)

    @property
    def takes_other_floats(self) -> bool:
        host = self.host_function
        if host is None or host.rng_seed_slot_count:
            return False
        written = self.possibly_written_arg_indices(self.fake_args)
        with self.env, host:
            fixed = {
                _storage_id(tensor)
                for index, leaf in enumerate(tree_flatten(self.fake_args)[0])
                if index not in written
                for tensor in _input_tree_leaves(leaf)
                if isinstance(tensor, torch.Tensor) and not tensor.is_floating_point()
            }
            return not steered_by_floats(host.device_ir, fixed)

    def possibly_written_arg_indices(self, args: Sequence[object]) -> frozenset[int]:
        """``written_arg_indices``, or every position if the host code may write an
        argument too: with ``x[...] = y`` or ``Tensor.add_``, say, or in a function that
        it calls and that the trace cannot see into, which can find a tensor anywhere."""
        from .._compiler._dynamo.variables import _host_mutates_caller
        from .._compiler._dynamo.variables import _tensor_inputs

        host = self.host_function
        if host is None or _host_mutates_caller(
            self,
            _tensor_inputs(dict(host.params.arguments)),
            stores=self.env.host_subscript_stores,
            callbacks=True,
        ):
            return super().possibly_written_arg_indices(args)
        return self.written_arg_indices(args)

    def get_cached_path(self, config: ConfigLike | None = None) -> str | None:
        """
        Get the file path of the generated code for a specific configuration.

        Args:
            config: The configuration to get the file path for.
        Returns:
            str | None: The file path of the generated code, or None if not found.
        """
        if config is None:
            config = self._require_implicit_config()
        requested_config = self._normalize_config(config)
        if requested_config in self._cache_path_map:
            return self._cache_path_map[requested_config]
        try:
            config = self._normalized_config_copy(requested_config)
        except exc.InvalidConfig:
            return None
        return self._cache_path_map.get(config, None)

    def _debug_str(self) -> str:
        """
        Generate a debug string for the kernel.

        Returns:
            str: A string containing debug information about the kernel.
        """
        if self.host_function is None:
            # In ref mode, host_function is not created
            return f"<BoundKernel {self.kernel.fn.__name__} in ref mode>"
        with self.env:
            return self.host_function.debug_str()

    def _get_host_semantic_input_normalization(
        self,
    ) -> _HostSemanticInputNormalization:
        """Return capture-time equivalence classes for dynamic input symbols."""
        if self.settings.static_shapes:
            return ()

        canonical_by_expr: dict[sympy.Expr, int] = {}
        normalization: list[tuple[int, str, int, int]] = []
        with self.env:
            tensor_args = self._host_semantic_input_tensors()
            for tensor_index, arg in enumerate(tensor_args):
                for property_name, values in (
                    ("size", arg.size()),
                    ("stride", arg.stride()),
                ):
                    for index, value in enumerate(values):
                        if not isinstance(value, torch.SymInt):
                            continue
                        expr = self.env.shape_env.simplify(value._sympy_())
                        if isinstance(expr, sympy.Integer):
                            continue
                        canonical = canonical_by_expr.get(expr)
                        if canonical is None:
                            canonical = len(canonical_by_expr)
                            canonical_by_expr[expr] = canonical
                        normalization.append(
                            (tensor_index, property_name, index, canonical)
                        )
        return tuple(normalization)

    def _host_semantic_debug_renames(
        self,
        normalization: _HostSemanticInputNormalization,
    ) -> tuple[dict[sympy.Basic, sympy.Basic], bool]:
        tensor_args = self._host_semantic_input_tensors()
        renames: dict[sympy.Basic, sympy.Basic] = {}
        class_by_expr: dict[sympy.Basic, int] = {}
        compatible = True
        for tensor_index, property_name, index, canonical in normalization:
            # A missing or concretized property is left unnormalized. If it is
            # semantically used, the rendered host/device trace still differs.
            if tensor_index >= len(tensor_args):
                continue
            tensor = tensor_args[tensor_index]
            values = tensor.size() if property_name == "size" else tensor.stride()
            if index >= len(values):
                continue
            value = values[index]
            if not isinstance(value, torch.SymInt):
                continue
            expr = self.env.shape_env.simplify(value._sympy_())
            existing = class_by_expr.get(expr)
            if existing is not None and existing != canonical:
                compatible = False
                continue
            class_by_expr[expr] = canonical
            renames[expr] = sympy.Symbol(
                f"<helion_input_symbol_{canonical}>",
                integer=True,
            )
        return renames, compatible

    def _host_semantic_input_tensors(self) -> list[torch.Tensor]:
        return [
            tensor
            for tensor, source in self.env.input_sources.items()
            if _is_supported_tensor_input_source(source)
        ]

    def _host_semantic_external_tensor_keys(self) -> tuple[object, ...]:
        return tuple(
            (
                type(source).__name__,
                tuple(self._semantic_dimension_key(dim) for dim in tensor.shape),
                tuple(self._semantic_dimension_key(dim) for dim in tensor.stride()),
                str(tensor.dtype),
                str(tensor.device),
                str(tensor.layout),
                tensor.requires_grad,
            )
            for tensor, source in self.env.input_sources.items()
            if not _is_supported_tensor_input_source(source)
        )

    def _get_host_semantic_fingerprint(
        self,
        outputs: Sequence[object],
        *,
        input_normalization: _HostSemanticInputNormalization | None = None,
    ) -> str:
        assert self.host_function is not None
        if input_normalization is None:
            input_normalization = self._get_host_semantic_input_normalization()

        output_keys: list[object] = []
        for output in outputs:
            if isinstance(output, torch.Tensor):
                if self.settings.static_shapes:
                    shape = tuple(
                        self._semantic_dimension_key(dim) for dim in output.shape
                    )
                else:
                    shape = ("rank", output.ndim)
                output_keys.append(
                    (
                        "tensor",
                        shape,
                        str(output.dtype),
                        str(output.device),
                        str(output.layout),
                    )
                )
            elif isinstance(output, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                output_keys.append((type(output).__name__,))
            elif output is None or type(output) in (bool, float, int, str):
                output_type = type(output)
                output_keys.append(
                    (
                        f"{output_type.__module__}.{output_type.__qualname__}",
                        repr(output),
                    )
                )
            else:
                raise TypeError(
                    f"Unsupported Helion host output in semantic fingerprint: "
                    f"{type(output).__name__}"
                )

        output_key = tuple(output_keys)
        cache_key = (input_normalization, output_key)
        fingerprint = self._host_semantic_fingerprints.get(cache_key)
        if fingerprint is not None:
            return fingerprint

        normalization_compatible = True
        with self.env:
            if input_normalization:
                renames, normalization_compatible = self._host_semantic_debug_renames(
                    input_normalization
                )
                with self.env.use_debug_shape_renames(renames):
                    host_source = self.host_function.semantic_debug_str()
            else:
                host_source = self.host_function.semantic_debug_str()

        payload = (
            input_normalization,
            normalization_compatible,
            self.env.backend_name,
            str(self.env.index_dtype),
            self._host_semantic_external_tensor_keys(),
            host_source,
            output_key,
        )
        fingerprint = hashlib.sha256(repr(payload).encode()).hexdigest()
        self._host_semantic_fingerprints[cache_key] = fingerprint
        return fingerprint

    def _semantic_dimension_key(self, dim: object) -> object:
        if isinstance(dim, torch.SymInt) and dim.node.shape_env is self.env.shape_env:
            return shape_env_size_hint(self.env.shape_env, dim.node.expr)
        return dim

    def _snapshot_fresh_input_layouts(
        self, runtime_args: dict[str, object]
    ) -> tuple[Hashable, ...] | None:
        # Static fake inputs can erase storage offsets. Snapshot real metadata
        # before argument references leave construction, without retaining any
        # input allocation or replaying a custom container conversion.
        assert self.host_function is not None
        layouts: list[Hashable] = []
        with self.host_function, self.env.use_runtime_arg_values(runtime_args):
            for fake in self._host_semantic_input_tensors():
                tensor = self.env.runtime_value_for_tensor(fake)
                if not isinstance(tensor, torch.Tensor):
                    return None
                layouts.append(
                    (
                        _hashable_dims(tensor.size()),
                        _hashable_dims(tensor.stride()),
                        _hashable_dim(tensor.storage_offset()),
                        tensor.dtype,
                        tensor.layout,
                    )
                )
        return tuple(layouts)

    @functools.cached_property
    def _fresh_selection_key(self) -> Hashable | None:
        """Identity of the complete frontend trace and its concrete domains."""
        if not (self.env.requires_fresh_binding or self.env.has_opaque_fragment_inputs):
            return None
        if self._fresh_input_layouts is None:
            return None
        domains = []
        for name, fragment in sorted(self.config_spec.user_defined_tunables.items()):
            key = _plain_builtin_fragment_key(fragment)
            if key is None:
                return None
            domains.append((name, type(fragment), key))
        # This is the existing capture/lowering semantic fingerprint, including
        # *all* FX branch graphs, not code rendered under a default config.
        semantic = self._get_host_semantic_fingerprint((), input_normalization=())
        with self.env:
            domain = self.config_spec.cache_fingerprint_hash(
                advanced_controls_files=self.settings.autotune_search_acf or None
            )
        return (
            semantic,
            domain,
            tuple(domains),
            self._fresh_input_layouts,
            self.env.device,
            target_device_capability(self.env.device),
            # The base key already evaluated the user key once. Preserve its
            # partition even when traces, layouts and config domains match.
            *((self._base_spec_key[-1],) if self.kernel._key_fn is not None else ()),
        )

    def _warn_fresh_selection(self) -> None:
        with self.kernel._fresh_selections_lock:
            if self.kernel._warned_fresh_selection:
                return
            self.kernel._warned_fresh_selection = True
        log.warning(
            "Kernel %s selected configs cannot be retained for fresh or evicted "
            "bindings with unproved input layouts or custom or opaque "
            "config domains. Calls may repeat autotuning. "
            "Explicit BoundKernel.set_config "
            "remains available.",
            self.kernel.name,
        )

    def _remember_fresh_selection(self, key: Hashable | None) -> None:
        from ..autotuner.base_cache import should_skip_cache

        config, was_set = self._config_in_place
        if config is None or should_skip_cache():
            return
        if key is None:
            if self.env.requires_fresh_binding or self.env.has_opaque_fragment_inputs:
                self._warn_fresh_selection()
            return
        if _immutable_fragment_key(config.config) is None:
            self._warn_fresh_selection()
            return
        with self.kernel._fresh_selections_lock:
            if self._reset_generation != self.kernel._reset_generation:
                return
            selections = self.kernel._fresh_selections
            selections[key] = copy.deepcopy(config), was_set
            selections.move_to_end(key)
            if len(selections) > _FRESH_SELECTION_CACHE_SIZE:
                selections.popitem(last=False)

    def _retained_fresh_selection(self) -> tuple[Config | None, bool]:
        """What ``_remember_fresh_selection`` kept, as ``_config_in_place`` has it."""
        from ..autotuner.base_cache import should_skip_cache

        nothing = None, False
        if self.settings.force_autotune or should_skip_cache():
            return nothing
        key = self._fresh_selection_key
        if key is None:
            return nothing
        with self.kernel._fresh_selections_lock:
            if self._reset_generation != self.kernel._reset_generation:
                return nothing
            selections = self.kernel._fresh_selections
            if key not in selections:
                return nothing
            selections.move_to_end(key)
            config, was_set = copy.deepcopy(selections[key])
        if self.env.backend.can_reuse_autotune_result(self.config_spec, config):
            return config, was_set
        return nothing

    def autotune(
        self,
        args: Sequence[object],
        *,
        force: bool = True,
        **kwargs: object,
    ) -> Config:
        """
        Perform autotuning to find the optimal configuration for the kernel.  This uses the
        default setting, you can call helion.autotune.* directly for more customization.

        If config= or configs= is provided to helion.kernel(), the search will be restricted to
        the provided configs.  Use force=True to ignore the provided configs.

        Mutates self so that `__call__` will run the best config found.  If the code of a
        config shows that ``args`` belong to another binding of the kernel, the search goes
        on there, and that one gets the config.

        Args:
            args: Example arguments used for benchmarking during autotuning.
            force: If True, force full autotuning even if a config is provided.
            kwargs: Additional keyword options forwarded to the autotuner.

        Returns:
            Config: The best configuration found during autotuning.
        """
        normalized_args = self.kernel.normalize_args(*args)
        generation = self.kernel._specialization_generation
        rebound = self._binding_to_search(normalized_args)
        if rebound is not self:
            return rebound.autotune(normalized_args, force=force, **kwargs)

        def search(
            bound: BoundKernel[_R], generation: int
        ) -> tuple[Config, bool] | _LeftSearch:
            return bound._autotune_here(
                normalized_args, generation, force=force, options=kwargs
            )

        result = search(self, generation)
        if isinstance(result, _LeftSearch):
            return self.kernel._search_on(result, normalized_args, search)[1]
        config, _ = result
        return config

    def _binding_to_search(self, args: tuple[object, ...]) -> BoundKernel[_R]:
        """The cached binding that ``args`` specialize to. Not while compiling: bind()
        then returns an isolated one, and tuning that would leave this one, which
        Inductor's lowering holds, without a config."""
        if not self._cache_managed or torch.compiler.is_compiling():
            return self
        return self.kernel.bind(args)

    def _autotune_here(
        self,
        normalized_args: tuple[object, ...],
        generation: int,
        *,
        force: bool,
        stays: bool = False,
        options: dict[str, object],
    ) -> tuple[Config, bool] | _LeftSearch:
        """``autotune`` of this binding, which the arguments had at ``generation``: the
        config, and whether a search found it (or the application's ``set_config``).
        ``stays``: the caller takes the config of this binding, whatever code shows."""
        selection_key = self._fresh_selection_key
        started = _BUDGET_START.get() or time.perf_counter()
        # What the search and the compile of its config publish late is
        # answered by the arguments of the search
        # (``_extend_descriptor_specializations``), which code generation
        # reads as well.
        with self._compiling_for(normalized_args):
            if not force:
                config, was_set = self._retained_fresh_selection()
                if config is not None:
                    self._install_config(config, was_set=was_set)
                    return config, not was_set
            ephemeral = self.env.backend.make_ephemeral_cache()
            ctx = ephemeral if ephemeral is not None else contextlib.nullcontext()
            searched = self.kernel._searched_cases(
                [(self, normalized_args)], generation, stays=stays
            )
            self._selected_from_cache = None
            left = refused = None
            # (Another thread can have published a key since the bind, and a hit of the
            # autotune cache does not ask.)
            stay = searched is None or searched.stay()
            try:
                if not stay:
                    raise _ArgumentsLeftBinding(None)
                with ctx, _searching_for(searched):
                    config = self.env.backend.autotune(
                        self,
                        normalized_args,
                        force=force,
                        **options,
                    )
            except _ArgumentsLeftBinding as error:
                # This binding was made for other arguments, and the code of a config
                # does not serve these.  The search goes to their own binding.
                log.info("The search goes on at the binding of its arguments.")
                left = _LeftSearch(error.cache, started)
            except (exc.InvalidConfig, exc.NoConfigFound) as error:
                # The search ended without a config: its reference config
                # and the fallbacks of that did not run on the arguments, or
                # none of its candidates did.  The code that it compiled may
                # show that the arguments belong to another binding: it is
                # laid out for the hints of the bind, and the arguments come
                # at other sizes.  The backend keys what sets them apart
                # (``Backend.after_failed_search``), and the search goes to
                # the binding of the arguments, as above.
                if (
                    stays
                    or self._binding_after_failed_search(normalized_args, error) is None
                ):
                    raise
                left = _LeftSearch(None if searched is None else searched.cache, None)
            else:
                if ephemeral is not None:
                    self.env.backend.finalize_ephemeral_cache(self, config)
                try:
                    set_aside = force and self.kernel._selects_given_config()
                    install = functools.partial(self._install_config, was_set=set_aside)
                    config, _ = self._with_fallback(config, install, force=force)
                except exc.BackendUnsupported:
                    # Code generation refuses a config that the autotune
                    # cache held, as a search's candidate that does not
                    # compile: a winner that an earlier version stored and
                    # this one no longer generates.  The entry is a hit on
                    # every call, so the kernel would fail every call and
                    # never be tuned again.  It is a miss instead: the
                    # search below reads no cache and stores its winner over
                    # the entry, as under ``HELION_FORCE_AUTOTUNE``.  The
                    # refusal is raised of a config that is not the stored
                    # winner the cache answered with (a search's, the
                    # application's, what an autotuner made of a hit), of
                    # one that an autotuner returned to a call that reads no
                    # cache (forced, by its argument or by the setting), and
                    # where no search may follow: the application
                    # asserts that none runs, or the kernel is distributed,
                    # whose ranks would have to agree on the search.
                    if (
                        force
                        or self.settings.force_autotune
                        or self._selected_from_cache is not config
                        or os.environ.get("HELION_ASSERT_CACHE_HIT") == "1"
                        or self.env.process_group_name is not None
                    ):
                        raise
                    keyed_anew = (
                        searched is not None
                        and self._cache_managed
                        and searched.keyed_anew()
                    )
                    if self._retuned_cache_refusal and not keyed_anew:
                        # A search has answered a refusal for this binding
                        # in this process: no second one, whichever entry
                        # the cache holds now.  The binding compiles what it
                        # tuned last, and raises the refusal where it has
                        # tuned nothing.
                        if self._retuned_config is None:
                            raise
                        self._install_config(self._retuned_config)
                        return self._retuned_config, True
                    log.warning(
                        "Code generation refuses the cached config of %s; "
                        "tuning it again",
                        self.kernel.name,
                    )
                    if searched is not None and keyed_anew:
                        # Its code published a key first.  The arguments have
                        # another entry now, and maybe another binding.  What
                        # they get replaces the entry here as well.
                        refused = searched.cache
                        if (
                            not stays
                            or self._binding_to_search(normalized_args) is not self
                        ):
                            left = _LeftSearch(refused, started)
                else:
                    if self._retuned_cache_refusal:
                        self._retuned_config = self._config
                    self._remember_fresh_selection(selection_key)
                    return config, True
        # Past the handlers, which hold what the failed search allocated and
        # the refusal's traceback.
        if left is not None:
            return left
        # The search that answers the refusal.  However it ends, it is the
        # only one: the binding keeps what it compiles from it, which is
        # nothing where the search raises or goes on to another binding,
        # whose winner is not this one's.  A search that was interrupted is
        # no answer, and neither is one behind a prelude that found no
        # config (``PreludeRefused``, ``PreludeSearchFailed``): its caller
        # tunes the kernel alone in its place (``GraphKernels.launch``),
        # where the cache holds the same entry
        # (``AutotuneCacheBase._save_for_replaced_search``), and the search
        # alone answers.
        self._retuned_cache_refusal, self._retuned_config = True, None
        try:
            result = self._autotune_here(
                normalized_args, generation, force=True, stays=stays, options=options
            )
        except (PreludeRefused, PreludeSearchFailed):
            self._retuned_cache_refusal = False
            raise
        except BaseException as error:
            self._retuned_cache_refusal = isinstance(error, Exception)
            raise
        if refused is not None and not isinstance(result, _LeftSearch):
            config, _ = result
            refused._save_for_left_search(config)
        return result

    def _config_for_call(
        self, args: tuple[object, ...], *, reports: bool
    ) -> tuple[Config, bool] | _LeftSearch:
        """For ``Kernel._search_on``: a call takes the config that is here by now."""
        if self._run is None:
            with self._compiling_for(args):
                if (left := self.ensure_config_exists(args)) is not None:
                    return left
            if reports and self._binding_to_search(args) is self:
                # (Else the call runs another one.)
                self.maybe_log_repro(log.warning, args)
        config, was_set = self._config_in_place
        if config is None:
            # A late key of another thread has retired the binding since.
            return _LeftSearch(None, None)
        return config, not was_set

    def _binding_after_failed_search(
        self, args: tuple[object, ...], error: exc.BaseError
    ) -> BoundKernel[_R] | None:
        """The binding of ``args`` once the backend has keyed what the failed
        search of this one showed, or None where the failure stands: the
        backend keyed nothing, or the arguments stay this binding's.
        ``autotune`` calls it with ``args`` as the environment's runtime
        arguments.

        The failure stands as well where another search cannot follow it: on
        a device that an unrecoverable error may have left in a bad state
        (the baseline stops its search there for that reason), and in a
        distributed search, whose ranks fail alike and would not decide
        alike from what each of them compiled.
        """
        if (
            not self._cache_managed
            or torch.compiler.is_compiling()
            or self.env.process_group_name is not None
            or _baseline_failure_is_unrecoverable(error)
        ):
            return None
        generation = self.kernel._specialization_generation
        self.env.backend.after_failed_search(self, args)
        if self.kernel._specialization_generation == generation:
            return None
        rebound = self.kernel.bind(args)
        return None if rebound is self else rebound

    def set_config(self, config: ConfigLike) -> None:
        """
        Set the configuration for the kernel and compile it.

        Mutates self so that `__call__` will run the provided config.

        Args:
            config: The configuration to set.
        """
        self._install_config(config, was_set=True)

    @property
    def _config(self) -> Config | None:
        return self._config_in_place[0]

    @_config.setter
    def _config(self, config: Config | None) -> None:
        self._config_in_place = config, config is not None

    def _install_config(
        self, config: ConfigLike, *, was_set: bool = False
    ) -> tuple[
        Callable[..., _R] | None,
        tuple[Config | None, bool],
        tuple[Config | None, bool],
    ]:
        """``set_config`` for Helion's own calls, which install the kernel's own config or
        what a search found.  Returns the launcher and the config that were in place, and
        the config that is now."""
        requested_config = config
        config = self._normalize_config(config)
        run = self.env.backend.guard_launches(self, self.compile_config(config))
        if (
            self.settings.autotune_config_filter is not None
            or self.settings.autotune_benchmark_fn is not None
        ):
            self.kernel._has_callback_selection = True
        replaced, in_place = (self._run, self._config_in_place), (config, was_set)
        self._run, self._config_in_place = run, in_place
        repro_config = (
            requested_config
            if isinstance(requested_config, StructuralConfig)
            else config
        )
        counters["best_config_decorator"][
            self.format_kernel_decorator(repro_config, self.settings)
        ] = 1
        return *replaced, in_place

    def _specialize_extra(self) -> list[Callable[[Sequence[object]], Hashable]]:
        """
        Returns a list of functions that will be called to generate extra specialization keys.
        This is used to specialize on the values hl.specialize()'ed arguments.

        Returns:
            list[Callable[[Sequence[object]], Hashable]]: A list of functions that generate extra specialization keys.
        """
        # Unbound: a stand-in with the fields of a binding, as tests pass to
        # this method, has no other method of the class.
        return [
            extractor
            for _descriptor, extractor in BoundKernel._described_specialize_extra(self)
        ]

    def _described_specialize_extra(
        self, *, later: bool = False
    ) -> list[tuple[Hashable | None, Callable[[Sequence[object]], Hashable]]]:
        """``_specialize_extra`` with a descriptor of what each function
        keys, which is the same for every binding of the kernel whose trace
        keys it: the input value that the trace specializes, by its source;
        a tensor descriptor guard by its source and its classes; the trusted
        host modes.  A later binding of a signature whose trace keys what
        the schema of the signature lacks adds it by its descriptor
        (``Kernel._extend_bind_specializations``).  None for a runtime input
        specialization, which is compared by its own key
        (``Kernel._runtime_specialization_extensions``).

        ``later`` is for such a binding, and leaves out a size that its
        trace collapsed as a singleton (``CompileEnvironment.singleton_vars``)
        where a guard fact that holds at the bind pins that size to its
        value: the fact keys it for every binding of the signature
        (``_guarded_input_facts``), the bindings that the cache holds
        included, which adding the exact size would take out of it.  A
        collapsed size that is an expression of an input size (the
        ``(n + 7) // 8`` elements of ``x[:, ::8]``) has no such fact for
        ``n``, which is added like any specialized value.
        """
        tensor_descriptor_layout_guards = self.env.tensor_descriptor_layout_guards
        tensor_descriptor_alignment_guards = getattr(
            self.env, "tensor_descriptor_alignment_guards", {}
        )
        # A callable record can select a tensor of another rank even
        # when the metadata of every field is unchanged. Key the rank
        # as well, so a new axis can change the helper's control flow.
        rank_sources = [
            source
            for source in self.env.rank_checked_sources
            if _needs_closure_replay(self.env, source)
            and _is_supported_tensor_input_source(source, allow_closures=True)
        ]
        if (
            not rank_sources
            and not self.env.specialized_vars
            and not self.env.specialized_strides
            and not tensor_descriptor_layout_guards
            and not tensor_descriptor_alignment_guards
            and not self.env.runtime_input_specializations
            and not self.env.torch_mode_sensitive
        ):
            return []

        def make_extractor(
            v: Source, *, captured: bool = False, allow_closures: bool = False
        ) -> Callable[[Sequence[object]], Hashable]:
            """Read a source from the caller's arguments. A runtime input
            specialization can use the captured tensor itself. A helper
            that took a stride as an integer must also replay the closure
            leading to that stride. Other specialized sizes still need an
            ordinary argument source."""
            if isinstance(v, TensorPropertySource):
                index = v.idx
                if index is None:
                    # A storage offset: neither a size nor a stride.
                    raise exc.SpecializeArgType(v)
                inner = make_extractor(
                    v.base,
                    captured=captured,
                    allow_closures=v in self.env.specialized_strides,
                )
                if v.prop == TensorProperty.SIZE:

                    def size_extractor(
                        args: Sequence[object],
                        _inner: Callable[[Sequence[object]], Hashable] = inner,
                        _index: int = index,
                    ) -> Hashable:
                        result = _inner(args)
                        if (
                            not isinstance(result, torch.Tensor)
                            or not -result.ndim <= _index < result.ndim
                        ):
                            return None
                        return result.size(_index)

                    return size_extractor
                if v.prop == TensorProperty.STRIDE:

                    def stride_extractor(
                        args: Sequence[object],
                        _inner: Callable[[Sequence[object]], Hashable] = inner,
                        _index: int = index,
                    ) -> Hashable:
                        result = _inner(args)
                        if (
                            not isinstance(result, torch.Tensor)
                            or not -result.ndim <= _index < result.ndim
                        ):
                            return None
                        return result.stride(_index)

                    return stride_extractor
                raise exc.SpecializeArgType(v)
            if isinstance(v, AttrSource):
                if not (
                    _is_supported_tensor_input_source(v, allow_closures=allow_closures)
                    or (captured and _is_captured_tensor_input_source(v))
                ):
                    raise exc.SpecializeArgType(v)
                inner = make_extractor(
                    v.base, captured=captured, allow_closures=allow_closures
                )

                def attribute_extractor(
                    args: Sequence[object],
                    _inner: Callable[[Sequence[object]], Hashable] = inner,
                    _member: str = v.member,
                ) -> Hashable:
                    return getattr(_inner(args), _member)

                return attribute_extractor
            if isinstance(v, GetItemSource):
                if not isinstance(v.index, (int, str)) or v.index_is_slice:
                    raise exc.SpecializeArgType(v)
                inner = make_extractor(
                    v.base, captured=captured, allow_closures=allow_closures
                )

                def getitem_extractor(
                    args: Sequence[object],
                    _inner: Callable[[Sequence[object]], Hashable] = inner,
                    _index: int | str = v.index,
                ) -> Hashable:
                    result: Any = _inner(args)
                    return result[_index]

                return getitem_extractor
            if isinstance(v, LocalSource):
                index = arg_name_to_index[v.local_name]

                def local_extractor(
                    args: Sequence[object],
                    _index: int = index,
                ) -> Hashable:
                    return args[_index]  # pyrefly: ignore[bad-return]

                # The argument index, for generated guards that read the
                # argument directly instead of calling the extractor.
                local_extractor._helion_arg_index = index  # pyrefly: ignore[missing-attribute]
                return local_extractor
            raise exc.SpecializeArgType(v)

        arg_name_to_index: dict[str, int] = {
            n: i for i, n in enumerate(self.kernel.signature.parameters.keys())
        }
        extractors: list[
            tuple[Hashable | None, Callable[[Sequence[object]], Hashable]]
        ] = []
        for source in sorted(rank_sources, key=repr):

            def rank_extractor(
                args: Sequence[object], _source: Source = source
            ) -> Hashable:
                roots = dict(zip(arg_name_to_index, args, strict=False))
                tensor = _replay_tensor_input_source(_source, roots)
                return tensor.ndim if isinstance(tensor, torch.Tensor) else None

            extractors.append(
                (
                    ("helper_rank", source),
                    PreparedMetadataSpecializationExtractor(
                        rank_extractor, per_call=True
                    ),
                )
            )
        extracted_strides: set[TensorPropertySource] = set()
        # The singleton sizes that a guard fact of this binding pins to a
        # constant: an equality that holds at the bind.  One that does not
        # (a masked load's "the size is 0") says only what the size is not.
        fact_pinned: set[sympy.Expr] = set()
        if later and self.env.singleton_vars:
            for fact in self._guarded_input_facts():
                guard = cast("_GuardedInputFact", fact.extractor)
                if (
                    guard.lhs in self.env.singleton_vars
                    and guard.equal
                    and not guard.block
                    and not guard.rhs.free_symbols
                    and guard.bound_value(self.env) is True
                ):
                    fact_pinned.add(guard.lhs)
        for v in sorted(self.env.specialized_vars, key=lambda v: v.name):
            if v in fact_pinned:
                continue
            sources = self.env.shape_env.var_to_sources.get(v)
            if not sources:
                raise exc.TypeInferenceError(
                    "hl.specialize requires a value that can be guarded from an "
                    "entry input. Specialize the required input metadata before "
                    "host mutation instead of specializing an unbacked result."
                )
            source = sources[0]
            extractor = make_extractor(source)
            if isinstance(source, TensorPropertySource):
                extractor = PreparedMetadataSpecializationExtractor(
                    extractor, per_call=_needs_closure_replay(self.env, source.base)
                )
            extractors.append((("value", source), extractor))
            if (
                isinstance(source, TensorPropertySource)
                and source.prop == TensorProperty.STRIDE
                and source.idx is not None
            ):
                extracted_strides.add(source)
        for source in sorted(self.env.specialized_strides, key=repr):
            if source in extracted_strides:
                continue
            extractors.append(
                (
                    ("value", source),
                    PreparedMetadataSpecializationExtractor(
                        make_extractor(source),
                        per_call=_needs_closure_replay(self.env, source.base),
                    ),
                )
            )
        candidate_configs: tuple[Config, ...] | None
        if tensor_descriptor_layout_guards or tensor_descriptor_alignment_guards:
            implicit_config = self._fixed_config_for_td_layout_guards()
            if implicit_config is not None:
                candidate_configs = (implicit_config,)
            elif not self.settings.force_autotune and len(self.kernel.configs) > 1:
                normalized_configs = []
                for config in self.kernel.configs:
                    try:
                        normalized_configs.append(self._normalized_config_copy(config))
                    except exc.InvalidConfig:
                        # Finite-search autotuning deliberately permits invalid
                        # candidates and skips them at compile time. Descriptor
                        # guard discovery must not make those failures eager.
                        continue
                candidate_configs = tuple(normalized_configs)
            else:
                candidate_configs = None
        else:
            candidate_configs = None

        # Each candidate with the memory ops its code indexes through
        # tensor descriptors.
        candidates = (
            None
            if candidate_configs is None
            else [
                (config, self._descriptor_memory_ops(config))
                for config in candidate_configs
            ]
        )

        def guard_is_active(guard: _TensorDescriptorOperationGuard) -> bool:
            return candidates is None or any(
                _td_guard_active_for_config(guard, config, memory_ops)
                for config, memory_ops in candidates
            )

        def descriptor_extent_cap(
            guard: TensorDescriptorLayoutGuard,
        ) -> int | None:
            if guard.has_derived_block_extent:
                return (
                    CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
                    if self.env.device.type == "cuda"
                    else None
                )
            if candidates is None:
                return (
                    CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
                    if self.env.device.type == "cuda"
                    else None
                )
            active_configs = tuple(
                config
                for config, memory_ops in candidates
                if _td_guard_active_for_config(guard, config, memory_ops)
            )
            # Registered block sizes resolve through the host function's origins.
            assert self.host_function is not None
            with self.env, self.host_function:
                resolved_block_sizes = (
                    block_size.from_config(config)
                    for config in active_configs
                    for block_size in self.env.block_sizes
                )
                cap = max(
                    (
                        value
                        for value in resolved_block_sizes
                        if type(value) is int and value > 0 and value & (value - 1) == 0
                    ),
                    default=None,
                )
            if self.env.device.type != "cuda":
                return cap
            if cap is None:
                return CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
            return min(cap, CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE)

        # A guard the native packed MXFP8 lowering registers
        # (``register_native_packed_mxfp8_guard``) is active whatever
        # ``indexing`` says.
        for source, guard in sorted(
            tensor_descriptor_layout_guards.items(),
            key=lambda item: repr(item[0]),
        ):
            indexed = guard_is_active(guard)
            if not indexed and not guard.native_packed_mxfp8:
                continue
            extract_tensor = make_extractor(source)
            # Only the native lowering reads this guard: it keys the
            # classes empty, one and more, not every block size's.
            extent_cap = descriptor_extent_cap(guard) if indexed else 2

            def td_layout_extractor(
                args: Sequence[object],
                _extract_tensor: Callable[
                    [Sequence[object]], Hashable
                ] = extract_tensor,
                _ndim: int = guard.ndim,
                _element_size: int = guard.element_size,
                _extent_cap: int | None = extent_cap,
            ) -> Hashable:
                tensor = cast("torch.Tensor", _extract_tensor(args))
                if tensor.ndim != _ndim:
                    return ("ndim", tensor.ndim)
                layout = tensor_descriptor_layout_signature_from_strides(
                    tensor.stride(),
                    _element_size,
                )
                # Extent classes guard Triton's descriptor block-shape and
                # int32-coordinate legality. Other backends retain the legacy
                # layout-only key; they neither consume host descriptors nor
                # use Triton's descriptor legality checks.
                if not self.env.backend.uses_triton_compiler:
                    return layout
                return (
                    layout,
                    tuple(
                        _tensor_descriptor_extent_class(int(size), _extent_cap)
                        for size in tensor.size()
                    ),
                    all(int(size) < 2**31 for size in tensor.size()),
                )

            extractors.append(
                (
                    (
                        "tensor_descriptor_layout",
                        source,
                        guard.ndim,
                        guard.element_size,
                        extent_cap,
                    ),
                    PreparedMetadataSpecializationExtractor(td_layout_extractor),
                )
            )

        for (source, mode, alignment), guard in sorted(
            tensor_descriptor_alignment_guards.items(),
            key=lambda item: repr(item[0]),
        ):
            # Prepared metadata guards do not cover base pointers: key one when a
            # candidate config reads the input (or a view derived from it, or
            # one of a storage it shares) through a descriptor, when the
            # native packed MXFP8 lowering does whatever ``indexing`` says, or
            # when a candidate config gives some prefetch the box form.
            descriptor = (
                bool(guard.memory_op_indices or guard.atomic_op_indices)
                and guard_is_active(guard)
            ) or guard.native_packed_mxfp8
            prefetch = guard.prefetch and (
                candidates is None
                or any(
                    indexing_uses_tensor_descriptor(config.prefetch_indexing)
                    for config, _memory_ops in candidates
                )
            )
            if descriptor or prefetch:
                # (A wider guard than a TMA map's keys its bytes too.)
                wider = () if alignment == DESCRIPTOR_BASE_ALIGNMENT else (alignment,)
                extractors.append(
                    (
                        ("tensor_descriptor_alignment", source, mode, *wider),
                        _StorageBaseAlignmentExtractor(
                            make_extractor(source), source, alignment
                        )
                        if mode == STORAGE_BASE_ALIGNMENT
                        else _TensorDescriptorAlignmentExtractor(
                            make_extractor(source), mode, source, alignment
                        ),
                    )
                )

        for key, specialization in sorted(
            self.env.runtime_input_specializations.items(),
        ):
            source_extractors = tuple(
                make_extractor(source, captured=True)
                for source in specialization.sources
            )

            extractors.append(
                (
                    None,
                    _RuntimeInputSpecializationExtractor(
                        source_extractors,
                        specialization.classifier,
                        frozenset(specialization.reusable_tensor_properties),
                        key,
                        specialization.prepared_guard_factory,
                        specialization,
                    ),
                )
            )
        if self.env.torch_mode_sensitive:
            extractors.append((("host_modes_trusted",), _HostModesTrustedExtractor()))
        return extractors

    def _start_codegen(self) -> None:
        """Start code generation from the shape facts the first one started
        from, where the backend's renders start alike
        (``Backend.renders_start_alike``).  The caller then holds Dynamo's
        compile lock, which keeps other threads' renders out: ``to_code``
        until it has taken the guard facts to publish, which a concurrent
        restore would otherwise take from under code specialized by them,
        ``render_inductor_ast`` (which publishes none) past the render.
        Code generation
        guards on input sizes (``size == 1`` where a tile indexes a dim,
        ``CompileEnvironment.resolve_broadcast_dim``), which replaces symbols
        in the ShapeEnv; each such guard keys the binding
        (``_publish_guarded_input_facts``), but left in place it would also
        reach the code of every config generated after it, which then
        differs from that config's code generated first, as in a fresh
        process."""
        if not self.env.backend.renders_start_alike():
            return
        if self._codegen_facts is None:
            self._codegen_facts = self.env.codegen_facts()
        else:
            self.env.restore_codegen_facts(self._codegen_facts)

    def _publish_guarded_input_facts(self) -> None:
        """Extend the dispatch schema with guard facts it does not check yet."""
        if (facts := self._guarded_input_facts_to_publish()) is not None:
            self.kernel._publish_guard_facts(self, facts)

    def _guarded_input_facts_to_publish(
        self,
    ) -> list[PreparedMetadataSpecializationExtractor] | None:
        """The guard facts ``_publish_guarded_input_facts`` would publish now,
        or None where a binding publishes none (one the kernel's dispatch
        does not manage, or a render worker's)."""
        if self._cache_managed and not in_render_worker():
            return self._guarded_input_facts()
        return None

    def _code_serves(self, args: Sequence[object]) -> bool:
        """Whether ``args`` have the facts on input sizes that the code of a render worker
        rests on, as the binding's own arguments do.  (The worker publishes no key.  It
        cannot generate code that rests on the values of a tensor on the device.)"""
        return not self._cache_managed or all(
            (expected := _hint_keyed_value(self, fact)) is None
            or fact(args) == expected
            for fact in self._guarded_input_facts()
        )

    def _guarded_input_facts(
        self,
    ) -> list[PreparedMetadataSpecializationExtractor]:
        """Input-shape guards this dynamic-shape compilation baked into its code.

        ``static_shapes=False`` keeps 0/1 sizes symbolic so one bound kernel
        can serve every size, but a compile-time comparison still guards on
        them: ``size == 1`` at a size-1 dim replaces the symbol and drops that
        dim's index, ``size != 1`` keeps a broadcast dim's index, and equal
        sizes merge two reduction dims.  Each replacement of an input
        size/stride (by a constant or other input sizes) and each ``!=``
        against a constant that code generation recorded becomes a cache-key
        fact, as do those on a reduction block symbol (an empty reduction
        guarded 1-wide), keyed by the block its extent's input sizes give.
        Nothing is added when no such guard fired, so the common case keeps
        #2353's single bound kernel and its dispatch cost.
        """
        if self.settings.static_shapes:
            return []
        shape_env = self.env.shape_env
        # Item and field projections identify individual tensor leaves. Replay
        # their shape guards just like those on direct tensor parameters.
        fake_by_name = dict(
            zip(self.kernel.signature.parameters, self.fake_args, strict=False)
        )
        sources: dict[sympy.Symbol, TensorPropertySource] = {}
        for symbol, symbol_sources in shape_env.var_to_sources.items():
            for source in symbol_sources:
                if (
                    isinstance(source, TensorPropertySource)
                    and _is_supported_tensor_input_source(source.base)
                    and isinstance(
                        _replay_tensor_input_source(source.base, fake_by_name),
                        torch.Tensor,
                    )
                ):
                    sources[symbol] = source
                    break

        def guarded_quantity(symbol: sympy.Symbol) -> tuple[sympy.Expr, bool] | None:
            """The input expression a guarded symbol stands for, and if a block."""
            if (source := sources.get(symbol)) is not None:
                # hl.specialize already keys the exact value.
                if (
                    symbol in self.env.specialized_vars
                    and symbol not in self.env.singleton_vars
                ) or source in self.env.specialized_strides:
                    return None
                return symbol, False
            assert self.host_function is not None
            origin = self.host_function.expr_to_origin.get(symbol)
            if (
                origin is not None
                and isinstance(origin.origin, BlockSizeOrigin)
                and (info := self.env.block_sizes[origin.origin.block_id]).reduction
                and isinstance(info.size, torch.SymInt)
            ):
                return cast("sympy.Expr", info.size._sympy_()), True
            return None

        relations: list[tuple[sympy.Symbol, sympy.Expr, bool]] = [
            (symbol, expr, True)
            for symbol, expr in shape_env.replacements.items()
            if expr != symbol
        ]
        relations.extend(
            (symbol, expr, True) for symbol, expr in self.env.keyed_size_equalities
        )
        relations.extend(
            (lhs, rhs, False)
            # Binding records ``!= 1`` for any size it saw >= 2 without code
            # depending on it; code generation's (block pointers keep a
            # broadcast dim's index) does.
            for guard in shape_env.guards[self._bind_guard_count :]
            if isinstance(guard.expr, sympy.Ne)
            and isinstance(lhs := guard.expr.lhs, sympy.Symbol)
            and isinstance(rhs := guard.expr.rhs, sympy.Integer)
        )
        param_names = tuple(self.kernel.signature.parameters)
        facts: dict[_GuardedInputFact, None] = {}
        # Literal strides have no symbol, and a lifted callable in
        # fake_args has the wrapper's cells. Replay these checks directly
        # on the original arguments, just like symbolic zero predicates.
        zeros = self.env.input_zero_checks.keys() - self.env.specialized_strides
        zeros.difference_update(
            sources[symbol]
            for symbol in self.env.specialized_vars - self.env.singleton_vars
            if symbol in sources
        )
        for symbol, expr, equal in relations:
            if (quantity := guarded_quantity(symbol)) is None:
                continue
            lhs, block = quantity
            if not block and expr == 0 and equal:
                zeros.add(sources[symbol])
                continue
            free_symbols = sorted(
                {
                    cast("sympy.Symbol", free)
                    for free in (*lhs.free_symbols, *expr.free_symbols)
                },
                key=str,
            )
            if lhs.free_symbols and all(free in sources for free in free_symbols):
                bindings = tuple((free, sources[free]) for free in free_symbols)
                if isinstance(lhs, sympy.Symbol) and lhs == symbol and expr == 0:
                    lhs = sympy.Symbol(lhs.name, integer=True)
                    bindings = ((lhs, sources[symbol]),)
                facts.setdefault(
                    _GuardedInputFact(
                        lhs,
                        expr,
                        bindings,
                        block,
                        equal,
                        param_names,
                    )
                )
        # The same property can have different symbol names and assumptions
        # on different traces. Publish one predicate per input path.
        for source in zeros:
            facts.setdefault(
                _GuardedInputFact(
                    _ZERO_INPUT,
                    sympy.Integer(0),
                    ((_ZERO_INPUT, source),),
                    False,
                    True,
                    param_names,
                )
            )
        for alias, original in self.env.aliased_input_properties.items():
            if isinstance(original, sympy.Integer):
                facts.setdefault(
                    _GuardedInputFact(
                        _CAPTURED_PROPERTY,
                        original,
                        ((_CAPTURED_PROPERTY, alias),),
                        False,
                        True,
                        param_names,
                    )
                )
                continue
            facts.setdefault(
                _GuardedInputFact(
                    _INPUT_PROPERTY,
                    _CAPTURED_PROPERTY,
                    ((_INPUT_PROPERTY, original), (_CAPTURED_PROPERTY, alias)),
                    False,
                    True,
                    param_names,
                )
            )
        for (lhs, rhs), bindings in self.env.helper_layout_conditions.items():
            # A helper can decide a comparison in Python before torch
            # records a guard. Replay the decision on the original cells.
            facts.setdefault(
                _GuardedInputFact(lhs, rhs, bindings, False, True, param_names)
            )
        return [
            PreparedMetadataSpecializationExtractor(
                fact,
                per_call=any(
                    _needs_closure_replay(self.env, source.base)
                    for _, source in fact.sources
                ),
            )
            for fact in sorted(facts, key=repr)
        ]

    def _record_runtime_input_specialization_results(
        self,
        extractors: Sequence[Callable[[Sequence[object]], Hashable]],
        results: Sequence[Hashable],
    ) -> bool:
        """Initialize immutable reusable facts from an exact cache-key evaluation."""
        expected_keys = {
            key
            for key, specialization in self.env.runtime_input_specializations.items()
            if specialization.reusable_tensor_properties
        }
        observed = {
            extractor.specialization_key: result
            for extractor, result in zip(extractors, results, strict=True)
            if isinstance(extractor, _RuntimeInputSpecializationExtractor)
            and extractor.specialization_key is not None
            and extractor.reusable_tensor_properties
            # A published specialization this trace does not register keys
            # the binding unread (``RuntimeInputSpecialization
            # .optional_in_schema``).
            and (
                extractor.specialization_key in expected_keys
                or extractor.specialization is None
                or not extractor.specialization.optional_in_schema
            )
        }
        if observed.keys() != expected_keys:
            return False
        previous = self.env.bound_runtime_input_specialization_results
        if previous and previous != observed:
            return False
        if not previous:
            self.env.bound_runtime_input_specialization_results = observed
        return True

    @contextlib.contextmanager
    def _runtime_arg_values_for_codegen(self) -> Generator[None, None, None]:
        values: dict[str, object] = self.env.runtime_arg_values_by_name
        if not values:
            values = {
                name: value
                for name, ref in self._runtime_tensor_refs_by_name.items()
                if (value := ref()) is not None
            }
        with self.env.use_runtime_arg_values(values):
            yield

    @contextlib.contextmanager
    def _compiling_for(self, args: tuple[object, ...]) -> Generator[None, None, None]:
        """A call or a search with the arguments ``args``, every one of them
        in the order of the kernel's parameters, compiles on this binding.
        Code generation reads their tensors by parameter name, and a late
        specialization is evaluated on them
        (``_extend_descriptor_specializations``): the code and the key come
        from the same inputs."""
        values: dict[str, object] = {
            name: value
            for name, value in zip(self.kernel.signature.parameters, args, strict=False)
            if isinstance(value, torch.Tensor)
        }
        with (
            self.env.use_runtime_arg_values(values),
            self.env.use_runtime_args(args),
        ):
            yield

    def _extend_descriptor_specializations(
        self,
        seen_by_signature: dict[Hashable, set[Hashable]],
        descriptors: Sequence[Hashable],
        make_extractor: Callable[[Any], Callable[[Sequence[object]], Hashable]],
    ) -> None:
        """Key every descriptor that this signature does not key yet.

        Backends call this from their ``after_codegen`` / ``after_compile``
        hooks with a per-kernel ``seen_by_signature`` slot, and with every
        descriptor that the code generation at hand derived: outside a call,
        one that the signature keys already is checked against the key of
        the binding (``Kernel._key_holds_for_generated_code``).
        """
        if not descriptors or in_render_worker():
            return
        signature = self._base_spec_key
        # Serialize descriptor discovery with schema extension so concurrent
        # code generation cannot publish duplicate equivalent extractors.
        with self.kernel._bind_lock:
            if self._reset_generation != self.kernel._reset_generation:
                return
            seen = seen_by_signature.setdefault(signature, set())
            new_descriptors = [
                descriptor for descriptor in descriptors if descriptor not in seen
            ]
            keyed_by = self.kernel._late_descriptor_extractors.setdefault(signature, {})
            # The arguments of the call or the search that compiles, where
            # there is one: every argument, a container of tensors included.
            # A config that is compiled without one (``set_config`` on a
            # binding, ``to_code``) has what its code generation read: the
            # example tensors that the binding holds weakly, by the names of
            # its tensor parameters.  They stand in for no call, and the
            # binding is keyed from its own key there
            # (``Kernel._extend_bound_kernel_specializations``).
            runtime_args = self.env.runtime_args
            outside_call = runtime_args is None
            if outside_call:
                with self._runtime_arg_values_for_codegen():
                    runtime_args = tuple(
                        self.env.runtime_arg_values_by_name.get(name)
                        for name in self.kernel.signature.parameters
                    )
                # A descriptor that the signature keys already has its value
                # in the binding's key, from the inputs that keyed it.  The
                # code that was just generated read the example again, which
                # can have changed in place since: a binding whose key no
                # longer describes that code leaves the cache, and publishes
                # nothing more.
                derived_again = [
                    keyed_by[descriptor]
                    for descriptor in descriptors
                    if descriptor in seen and descriptor in keyed_by
                ]
                if derived_again and not self.kernel._key_holds_for_generated_code(
                    self, derived_again, runtime_args
                ):
                    return
            # One extractor for a descriptor, which names it; a descriptor
            # that code generation gives twice gets a slot for each.
            new_extractors = {
                descriptor: make_extractor(descriptor) for descriptor in new_descriptors
            }
            previous = {
                descriptor: keyed_by[descriptor]
                for descriptor in new_extractors
                if descriptor in keyed_by
            }
            # Before the schema holds them, and under the schema lock: a key
            # that names its extras (``Kernel._extra_result_namer``) finds
            # the name of every extractor of the schema that it reads.
            with self.kernel._specialize_extra_lock:
                keyed_by.update(new_extractors)
            published = False
            try:
                published = self.kernel._extend_bound_kernel_specializations(
                    self,
                    signature,
                    [new_extractors[descriptor] for descriptor in new_descriptors],
                    runtime_args,
                    outside_call=outside_call,
                )
            finally:
                if not published:
                    with self.kernel._specialize_extra_lock:
                        for descriptor in new_extractors:
                            del keyed_by[descriptor]
                        keyed_by.update(previous)
            if published:
                seen.update(new_descriptors)

    def _descriptor_memory_ops(self, config: Config) -> frozenset[int]:
        """The facts' ``indexing_index`` (``memory_op_facts``) of the loads
        and stores the code for ``config`` indexes through tensor
        descriptors.  ``indexing`` follows that code's slots, which a config
        that rolls a reduction orders differently from the facts
        (``DeviceIR.config_memory_op_fact_pairs``)."""
        indexing = config.indexing
        if not indexing_uses_tensor_descriptor(indexing):
            return frozenset()
        every_op = frozenset(
            fact.indexing_index for fact in self.config_spec.memory_op_facts
        )
        if indexing == "tensor_descriptor":
            # Every load and store, in any order.
            return every_op
        assert self.host_function is not None
        device_ir = self.host_function.device_ir
        try:
            with self.env:
                graphs = device_ir.config_codegen_graphs(config)
        except Exception:
            # Its code cannot be built, so its compile fails too, which
            # autotuning skips; guard discovery must not make that failure
            # eager.  Count every load and store as a descriptor's.
            log.debug(
                "descriptor guards: the codegen graphs of %s do not build",
                config,
                exc_info=True,
            )
            return every_op
        from .._compiler.device_ir import codegen_memory_op_fact_pairs

        with self.env:
            pairs = codegen_memory_op_fact_pairs(graphs, device_ir.root_ids)
        return frozenset(
            fact.indexing_index
            for fact, config_fact in pairs
            if _indexing_config_uses_tensor_descriptor(
                indexing, config_fact.indexing_index
            )
        )

    def _fixed_config(
        self, *, force: bool = False, report: bool = False
    ) -> Config | None:
        """The config calls take without an autotune search (see
        ``Kernel._fixed_config_kind``), or None when they search. The default
        config is the one a kernel that does not autotune runs
        (``_unsearched_default_config``, which ``report`` is for)."""
        kind = self.kernel._fixed_config_kind(force=force)
        if kind == "default":
            return self._unsearched_default_config(report=report)
        if kind == "given":
            return self.kernel.configs[0]
        return None

    def _fixed_config_for_td_layout_guards(self) -> Config | None:
        """Return the fixed config if TD layout guards can be filtered safely."""
        if self._config is not None:
            config = self._config
        elif self.kernel._fixed_config_kind() == "default":
            # Not the config that the backend runs in its place. That one can rest on facts
            # about the arguments, which the binding records with the key that asks here.
            config = self._unsearched_config(self.config_spec.default_config())
        else:
            config = self._fixed_config()
        if config is None:
            return None

        # Decorator configs are intentionally allowed to omit inferred fields
        # such as block_sizes.  Resolve the same effective config that codegen
        # will see before asking BlockSizeSource to read those fields.
        return self._normalized_config_copy(config)

    def _unsearched_config(
        self, config: SelectedConfig, *, report: bool = False
    ) -> SelectedConfig | Config:
        """``config``, which this kernel selects without a search under its
        ``autotune_config_overrides`` having produced it, as the kernel
        compiles it (``ConfigSpec.unsearched_config``): what its autotuner
        returned, which may be a cache hit; AOT tuning data; its default.
        A config a search under the overrides did produce comes back
        unchanged, and a config the application passes does not come here.

        ``report`` says on stderr what the kernel compiles where that is
        not what its autotuner returned."""
        selected = self.config_spec.unsearched_config(
            config, self.settings.autotune_config_overrides
        )
        if selected is config:
            return config
        assert isinstance(selected, Config)
        # ``set_config`` would have read ``config``, where a policy envelope
        # answers for its policy; the replacement carries none.
        self._normalize_config(config)
        if report:
            decorator = self.format_kernel_decorator(selected, self.settings)
            print(
                "autotune_config_overrides change the config the autotuner "
                f"returned; using:\n\t{decorator}",
                file=sys.stderr,
            )
        return selected

    def _unsearched_overrides_identity(self) -> str | None:
        """The part of this kernel's ``autotune_config_overrides`` that
        ``_unsearched_config`` can apply, as an identity
        (``ConfigSpec.unsearched_overrides_identity``); ``None`` where it
        applies nothing."""
        return self.config_spec.unsearched_overrides_identity(
            self.settings.autotune_config_overrides
        )

    def _unsearched_default_config(self, *, report: bool = False) -> Config:
        """The backend's execution default, with the overrides a search would
        apply, or what this kernel runs where that was refused. ``report`` says
        on stderr where the overrides change the default."""
        config = self.env.backend.unsearched_default_config(self)
        config = self._unsearched_config(config, report=report)
        return self._default_fallbacks.get(config, config)

    def _user_provided_config(self) -> Config | None:
        """Return a config if the user explicitly provided one, else None.

        Checks the kernel's config list and settings to determine if
        a config can be resolved without autotuning.
        """
        config = self._fixed_config()
        if (
            config is not None
            and self.kernel._fixed_config_kind() == "default"
            and not is_ref_mode_enabled(self.kernel.settings)
        ):
            kernel_decorator = self.format_kernel_decorator(config, self.settings)
            print(
                f"Using implicit config: {kernel_decorator}",
                file=sys.stderr,
            )
        return config

    def _implicit_config(self) -> Config | None:
        """
        Returns a single config that is implicitly used by this kernel, if any.
        """
        if self._config is not None:
            return self._config
        return self._user_provided_config()

    def _require_implicit_config(self) -> Config:
        """
        Returns the implicit config for this kernel, or raises an error if no implicit config is available.
        """
        if (config := self._implicit_config()) is None:
            raise RuntimeError("no config provided and no implicit config available")
        return config

    def ensure_config_exists(
        self, args: Sequence[object], *, stays: bool = False
    ) -> _LeftSearch | None:
        """
        Ensure a config is available, triggering autotuning if needed.

        Retained autotune selections precede implicit configs (from a configs
        list or default). Otherwise, autotune with the provided args. If these
        belong to another binding of the kernel, this one gets no config, and
        the caller goes on there (``Kernel._search_on``). ``stays`` is for Inductor's
        lowering, which renders the code of this binding: a search that has begun
        here does not leave then.
        """
        if self._config is not None:
            return None  # Already have a config
        config, was_set = self._retained_fresh_selection()
        if config is not None:
            self._install_config(config, was_set=was_set)
        elif self._config is not None:
            return None  # From another thread, whose set_config() stays one.
        elif (config := self._user_provided_config()) is not None:
            with measure("BoundKernel.set_config"):
                self._set_implicit_config(config)
        else:
            with measure("BoundKernel.autotune"):
                normalized_args = self.kernel.normalize_args(*args)
                generation = self.kernel._specialization_generation
                if self._binding_to_search(normalized_args) is not self:
                    return _LeftSearch(None, _BUDGET_START.get())
                result = self._autotune_here(
                    normalized_args, generation, force=False, stays=stays, options={}
                )
                if isinstance(result, _LeftSearch):
                    return result
        return None

    def _set_implicit_config(self, config: Config) -> None:
        self._with_fallback(config, self._install_config)

    def _with_fallback(
        self,
        config: SelectedConfig,
        generate: Callable[[SelectedConfig | Config], _T],
        *,
        force: bool = False,
        remember: bool = True,
    ) -> tuple[SelectedConfig | Config, _T]:
        """A config and ``generate`` of it: ``config``, which this kernel has or
        selects, or the one that runs where ``config`` is a refused default.

        If the backend declines its execution-only choice, keep the spec's
        default. A backend that allows falling back even from that default
        uses the autotuning reference instead. Never retry an explicit config.

        ``force`` is that of a search, which sets the given configs aside. Without
        ``remember`` this kernel's own calls try the default again."""
        try:
            return config, generate(config)
        except (exc.InvalidConfig, exc.BackendUnsupported) as error:
            if (
                self.kernel._fixed_config_kind(force=force) != "default"
                or self._config_in_place == (config, True)
                # Ranks would have to agree on the fallback.
                or self.env.process_group_name is not None
            ):
                raise
            reference = self._unsearched_config(
                self.config_spec.autotune_reference_config()
                if self.env.backend.falls_back_from_refused_default
                else self.config_spec.default_config()
            )
            if reference == config:
                raise
            decorator = self.format_kernel_decorator(reference, self.settings)
            log.warning(
                f"The default config failed to compile ({error}); using:\n\t{decorator}"
            )
            generated = generate(reference)
            if remember:
                self._default_fallbacks[self._normalize_config(config)] = reference
            return reference, generated

    def run_ref_beside_config(self, args: Sequence[object], config: Config) -> object:
        """``run_ref`` for a binding that compiles: what the kernel's own Python gives
        for ``args``, with the tunables of ``config``."""
        settings = dataclasses.replace(
            self.settings, ref_mode=RefMode.EAGER, print_output_code=False
        )
        env = CompileEnvironment(
            self.env.device, settings, index_dtype=self.env.index_dtype
        )
        with (
            torch.no_grad(),
            torch.autocast(env.device.type, enabled=False),
            RefModeContext(env, config),
        ):
            return self.kernel.fn(*_without_constexpr(args))

    # pyrefly: ignore [bad-return]
    def run_ref(self, *args: object) -> _R:
        clean_args = _without_constexpr(args)

        # Pass the config to RefModeContext. Ref mode does not autotune, so
        # without a config of its own a kernel whose calls select among the
        # configs given to it takes the first of them.
        config = self._config
        if config is None and self.kernel._selects_given_config():
            config = self.kernel.configs[0]
        with RefModeContext(self.env, config):
            result = self.kernel.fn(*clean_args)
            return cast("_R", result)

    def __call__(self, *args: object) -> _R:
        """
        Execute the kernel with the given arguments.

        Args:
            args: The arguments to pass to the kernel.

        Returns:
            _R: The result of the kernel execution.
        """
        # The repeat of a call this binding prepared (``_prepare_direct_call``)
        # goes straight to the compiled wrapper: every frame in front of the
        # launch is host time a short kernel waits for.  A prepared call that
        # a ``Kernel.reset`` retired does not match.
        prepared = self._direct_prepared_call
        if (
            prepared is not None
            and prepared.bound is self
            and self._cache_managed
            and not self._env.requires_fresh_binding
            and not torch.compiler.is_compiling()
            and prepared.matches(self.kernel, args)
            and (run := self._run) is not None
        ):
            return run(*args)
        if self.env.requires_fresh_binding:
            rebound = self.kernel.bind(args)
            config, was_set = self._config_in_place
            if not rebound.env.requires_fresh_binding:
                # This specialization can be shared with ordinary kernel calls.
                # Its own selected config must survive a call through a fresh bound.
                if rebound._config is None and config is not None:
                    rebound._install_config(config, was_set=was_set)
                return rebound(*args)
            if config is not None:
                # Preserve explicit set_config/autotune choices, but compile
                # them against the new trace rather than copying its launcher.
                rebound._install_config(config, was_set=was_set)
            return rebound._call_with_bound_args(*args)
        return self._call_with_bound_args(*args)

    def _call_with_bound_args(self, *args: object) -> _R:
        """Execute an invocation whose metadata was just bound or guarded."""
        if (
            self._cache_managed
            and self._reset_generation != self.kernel._reset_generation
        ):
            return self.kernel.bind(args)(*args)
        is_compiling = torch.compiler.is_compiling()
        if len(args) < self.kernel._keyed_default_args:
            # As ``Kernel.__call__``: the call that passes its defaults,
            # which a prepared call of this binding is built from.
            # (``__call__`` tried the prepared call on the arguments as they
            # were given, which leave a default out: only this call asks here.)
            args = self.kernel.normalize_args(*args)
            if (
                not is_compiling
                and self._cache_managed
                and (prepared := self._direct_prepared_call) is not None
                and prepared.bound is self
                and prepared.matches(self.kernel, args)
                and self._run is not None
            ):
                return self._run(*args)
            return self._call_with_bound_args(*args)
        # (``__call__`` has tried this binding's prepared call.)

        if self._cache_managed and self._compiler_seed_specialization_extractors:
            # With the defaults that the call leaves out, as the key of its
            # signature reads the facts (``Kernel._compiler_seed_values``):
            # the device and the tensors of the bind can be among them.
            fact_args = (
                args
                if len(args) == self.kernel._num_params
                else self.kernel.normalize_args(*args)
            )
            try:
                device_results: tuple[Hashable | None, ...] | None = None
                new_compiler_seed_device = False
                if self._compiler_seed_device_resolver is not None:
                    device = self._compiler_seed_device_resolver(fact_args)
                    device_results = self._compiler_seed_device_results.get(device)
                    if device_results is None:
                        new_compiler_seed_device = True
                        device_results = tuple(
                            (
                                None
                                if extractor.fact == "input_tensor_metadata"
                                else extractor.for_device(device)
                            )
                            for extractor in self._compiler_seed_specialization_extractors
                        )
                        self._compiler_seed_device_results[device] = device_results
                compiler_seed_results = tuple(
                    (
                        extractor(fact_args)
                        if extractor.fact == "input_tensor_metadata"
                        else cast("tuple[Hashable | None, ...]", device_results)[index]
                    )
                    for index, extractor in enumerate(
                        self._compiler_seed_specialization_extractors
                    )
                )
            except RecursionError as error:
                raise self.kernel._endless_read(error) from error
            if (
                new_compiler_seed_device
                or compiler_seed_results != self._compiler_seed_specialization_results
            ):
                rebound = self.kernel.bind(args)
                if rebound is not self:
                    return rebound(*args)
        rebound = self._binding_of_call(args)
        if rebound is not self:
            return rebound(*args)

        if self._run is None:
            with contextlib.ExitStack() as held:
                held.enter_context(self._first_compile_lock)
                # Another caller may have discovered a late specialization while
                # this caller waited for the first compile.
                rebound = self._binding_of_call(args)
                if rebound is self and self._run is None:
                    if is_ref_mode_enabled(self.kernel.settings):
                        if self._config is None:
                            self._config_in_place = self._user_provided_config(), False
                        return self.run_ref(*args)
                    # With the defaults that the call leaves out: the
                    # extractors of the signature read by position.
                    with self._compiling_for(self.kernel.normalize_args(*args)):
                        left = self.ensure_config_exists(args)
                    # The compile may have published a late specialization
                    # that this call answers differently from the binding: a
                    # value that the code takes from the bind-time hints (the
                    # bucket of a reduction extent) where the call comes at
                    # another size.  The binding is out of the cache then
                    # (``Kernel._extend_bound_kernel_specializations``), and
                    # the call goes to the binding of its own key, as every
                    # later one does.  A binding without code is not the
                    # one of the arguments either: a late specialization of
                    # another call took it out of the cache while this call
                    # waited, or its own search ended without a config and
                    # keyed what sets the arguments apart, and the search
                    # goes on at the binding that the cache holds for them.
                    if isinstance(left, _LeftSearch):
                        with _keeping(held):
                            rebound = self.kernel._binding_with_config(
                                args, left, reports=True
                            )
                    else:
                        rebound = (
                            self.kernel.bind(args)
                            if self._run is None
                            else self._binding_of_call(args)
                        )
                        if rebound is self:
                            self.maybe_log_repro(
                                log.warning, self.kernel.normalize_args(*args)
                            )
            # (Not under the lock of this binding: this call only waits at the other one.)
            if rebound is not self:
                return rebound(*args)
            assert self._run is not None

        result = self._run(*args)
        if not is_compiling and self._cache_managed:
            self._prepare_direct_call(args)
        return result

    def _binding_of_call(self, args: tuple[object, ...]) -> BoundKernel[_R]:
        """The binding that the kernel's cache routes ``args`` to: this one,
        or another where a late specialization or the storage that the
        inputs share sets the call apart from the binding.  Asked of the
        cache for a kernel with specialization extras, for one with a
        binding whose calls take a record that the fast key reads
        (``Kernel._has_keyed_call_records``: the per-call guard such an
        input had was an extra), and for a call whose tensors alias
        otherwise than the binding's did (one tensor passed twice; storage
        that overlaps, where the backend orders such inputs): the binding
        was traced for its own partition.  The binding that a call reaches
        has its config, not this one's: one that was set on it or selected
        for it, and otherwise the one its first call selects."""
        if not self._cache_managed:
            return self
        kernel = self.kernel
        if (
            kernel._has_specialization_extras
            or self._has_input_fragment_aliases
            or kernel._has_keyed_call_records
        ):
            return kernel.bind(args)
        if not torch.compiler.is_compiling():
            # (while Dynamo captures, a partition is by identity alone and
            # a bind is an isolated one: the call keeps this binding)
            passed = (
                args
                if len(args) == kernel._num_params
                else kernel.normalize_args(*args)
            )
            try:
                aliases = _input_tensor_aliases(
                    passed, by_storage=kernel._keys_storage_aliases
                )
            except RecursionError as error:
                raise kernel._endless_read(error) from error
            if aliases != self._bound_tensor_aliases:
                return kernel.bind(args)
        return self

    def _prepare_direct_call(self, args: tuple[object, ...]) -> None:
        """Publish a monomorphic fast path for repeated BoundKernel calls."""
        run = self._run
        if (
            run is None
            or self.kernel._key_fn is not None
            or not self.env.backend.supports_eager_prepared_call
            or not (
                self.kernel._has_specialization_extras
                or self.kernel._has_keyed_call_records
            )
        ):
            return
        try:
            fast_entry = self.kernel._fast_dispatch_key_and_guards(args)
            if fast_entry is None:
                return
            with self.kernel._bind_lock:
                if (
                    self._reset_generation != self.kernel._reset_generation
                    or self.kernel._cached_binding(args) is not self
                    or self._run is not run
                ):
                    return
                entry = self.kernel._prepare_dispatch_entry(args, self, fast_entry)
                if entry is not None and entry[0] is not None:
                    self._direct_prepared_call = entry[0]
        except Exception:
            # Preparation runs after the real kernel call.  It is optional and
            # must not turn a successful launch into a user-visible failure.
            return

    def _matching_compiled_configs(
        self, config: ConfigLike
    ) -> list[tuple[Config, CompiledConfig]]:
        """Find cached wrappers for a winner, allowing stripped defaults.

        Multiple equivalent wrappers can exist, and a rendered wrapper need not
        have launched yet. Preserve all matches so it cannot hide another
        wrapper's compiled binary. Return a snapshot for callers that evict.
        Compilation itself keeps its exact normalized key.
        """
        requested = self._normalize_config(config)
        normalized = self._normalized_config_copy(requested)
        defaults = self.config_spec.default_config().config

        def expanded(candidate: Config) -> Config:
            return self._normalized_config_copy(
                Config.from_dict(defaults | candidate.config)
            )

        matches = ConfigCache[CompiledConfig]()
        if (compiled_fn := self._compile_cache.get(normalized)) is not None:
            matches[normalized] = compiled_fn
        # Restore omitted search defaults before normalization inserts generic
        # defaults (e.g. num_warps=4, while the search default may be 1).
        try:
            full_config = expanded(requested)
        except exc.InvalidConfig:
            # Defaults may describe another schedule than a valid explicit AOT
            # config. Expansion is optional; keep any direct match.
            return list(matches.items())
        if (compiled_fn := self._compile_cache.get(full_config)) is not None:
            matches[full_config] = compiled_fn
        # A caller can compile a config with only some defaults explicit. Neither
        # the minimized nor fully expanded form is then its stored cache key.
        full_key = _config_key(full_config)
        for cached_config, compiled_fn in self._compile_cache.items():
            if cached_config in matches:
                continue
            try:
                cached_key = _config_key(expanded(cached_config))
            except exc.InvalidConfig:
                continue
            if cached_key == full_key:
                matches[cached_config] = compiled_fn
        return list(matches.items())

    def backend_cache_key(self, config: ConfigLike | None = None) -> str | None:
        """
        Return the backend cache key for the compiled kernel.

        For the Triton backend, this is the base32 encoding of the SHA-256
        hash that Triton uses to cache compiled GPU binaries under
        ``TRITON_CACHE_DIR/<key>/``.  For the CuTe backend, it is the base32
        encoding of the SHA-256 hash of the compiled IR module, which names the
        ``CUTE_DSL_CACHE_DIR/<key>.mlir`` artifact.

        Args:
            config: The configuration to look up. Defaults to the implicit config.

        Returns:
            str | None: The cache key, or None if the kernel hasn't been
            JIT-compiled yet or the backend doesn't support cache keys.
        """
        if config is None:
            config = self._require_implicit_config()
        for _, compiled_fn in self._matching_compiled_configs(config):
            if (
                key := self.env.backend.compiled_cache_key(self, compiled_fn)
            ) is not None:
                return key
        return None

    def maybe_log_repro(
        self,
        log_func: Callable[[str], None],
        args: Sequence[object],
        config: Config | None = None,
    ) -> None:
        if not self.settings.print_repro:
            return

        effective_config = config or self._config
        assert effective_config is not None

        # Get kernel source
        try:
            raw_source = inspect.getsource(self.kernel.fn)
            source_lines = textwrap.dedent(raw_source).splitlines()
            # Skip decorator lines (including multi-line decorators)
            start_idx = 0
            while start_idx < len(source_lines) and not source_lines[
                start_idx
            ].lstrip().startswith("def "):
                start_idx += 1
            kernel_body = "\n".join(source_lines[start_idx:])
        except (OSError, TypeError):
            kernel_body = f"# Source unavailable for {self.kernel.fn.__module__}.{self.kernel.fn.__qualname__}"

        # Format decorator
        decorator = self.format_kernel_decorator(effective_config, self.settings)

        # Build output
        output_lines = [
            "# === HELION KERNEL REPRO ===",
            "import helion",
            "import helion.language as hl",
            "import torch",
            "from torch._dynamo.testing import rand_strided",
            "",
            *(
                [f"torch.set_default_dtype({self._default_dtype})", ""]
                if self._default_dtype is not torch.float32
                else []
            ),
            decorator,
            kernel_body,
        ]

        # Generate caller function
        if args:
            sig_param_names = list(self.kernel.signature.parameters.keys())
            assert len(args) == len(sig_param_names)
            values = ReproValues({self.kernel.name, *sig_param_names})

            def _render_tensor(value: torch.Tensor) -> str:
                shape = tuple(int(d) for d in value.shape)
                stride = tuple(int(s) for s in value.stride())
                device = str(value.device)
                dtype = str(value.dtype)
                return f"rand_strided({shape!r}, {stride!r}, dtype={dtype}, device={device!r})"

            def _render_leaf(value: object) -> str:
                # A tensor inside a list, a tuple or a dictionary.
                if isinstance(value, torch.Tensor):
                    grad = ".requires_grad_(True)" if value.requires_grad else ""
                    return _render_tensor(value) + grad
                if isinstance(value, ConstExpr):
                    return f"hl.constexpr({values.render(value.value, _render_leaf)})"
                # The script of a failed code generation has the binding's
                # trace for arguments.
                if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                    return values.render(
                        repro_symbol_value(value, self.env), _render_leaf
                    )
                return repr(value)

            def _render_input_arg_assignment(name: str, value: object) -> list[str]:
                if isinstance(value, torch.Tensor):
                    lines = [f"{name} = {_render_tensor(value)}"]

                    if value.requires_grad:
                        lines.append(f"{name}.requires_grad_(True)")
                    return lines

                return [f"{name} = {values.render(value, _render_leaf)}"]

            caller_lines: list[str] = []
            arg_names: list[str] = []

            for i, value in enumerate(args):
                var_name = sig_param_names[i]
                arg_names.append(var_name)

                # Add assignment lines with indentation
                for line in _render_input_arg_assignment(var_name, value):
                    caller_lines.append(f"    {line}")

            output_lines.extend(["", "def helion_repro_caller():"])
            output_lines.append("    torch.manual_seed(0)")
            if values.import_line is not None:
                output_lines.append(f"    {values.import_line}")
            output_lines.extend(caller_lines)

            # Add return statement
            call_args = ", ".join(arg_names)
            output_lines.append(f"    return {self.kernel.name}({call_args})")
            output_lines.extend(["", "helion_repro_caller()"])

        output_lines.append("# === END HELION KERNEL REPRO ===")
        repro_text = "\n" + "\n".join(output_lines)
        log_func(repro_text)


class _KernelDecorator(Protocol):
    def __call__(
        self,
        fn: Callable[..., _R],
    ) -> Kernel[_R]: ...


@overload
def kernel(
    fn: Callable[..., _R],
    *,
    config: ConfigLike | None = None,
    configs: Sequence[ConfigLike] | None = None,
    key: Callable[..., Hashable] | None = None,
    cute_structural_policy: CuteStructuralPolicyRequest = DEFAULT_STRUCTURAL_POLICY,
    **settings: object,
) -> Kernel[_R]: ...


@overload
def kernel(
    fn: None = None,
    *,
    config: ConfigLike | None = None,
    configs: Sequence[ConfigLike] | None = None,
    key: Callable[..., Hashable] | None = None,
    cute_structural_policy: CuteStructuralPolicyRequest = DEFAULT_STRUCTURAL_POLICY,
    **settings: object,
) -> _KernelDecorator: ...


def kernel(
    fn: Callable[..., _R] | None = None,
    *,
    config: ConfigLike | None = None,
    configs: Sequence[ConfigLike] | None = None,
    key: Callable[..., Hashable] | None = None,
    cute_structural_policy: CuteStructuralPolicyRequest = DEFAULT_STRUCTURAL_POLICY,
    **settings: object,
) -> Kernel[_R] | _KernelDecorator:
    """
    Decorator to create a Kernel object from a Python function.

    Args:
        fn: The function to be wrapped by the Kernel. If None, a decorator is returned.
        config: A single configuration to use for the kernel. Refer to the
            ``helion.Config`` class for details.
        configs: A list of configurations to use for the kernel. Can only specify
            one of config or configs. Refer to the ``helion.Config`` class for
            details.
        key: Optional callable returning a hashable that augments the specialization key.
            Helion passes arguments positionally. For a call that omits
            trailing defaults, the callback can run both with and without
            those defaults. If the results differ, subsequent lookups for
            that argument count include the defaults until the kernel is
            reset. Give the callback the same defaults as the kernel.
        cute_structural_policy: Select the CuTe config schema before binding.
            Ordinary CuTe searches without recorded configs automatically enable
            proved structural passes while honoring explicit settings. None
            preserves legacy configs and cache identity; "auto" also permits
            selection for a no-search invocation. A recorded policy selects its
            exact schema. Existing unversioned declarations retain their axes.
        settings: Keyword arguments representing settings for the Kernel.
            Can also use settings=Settings(...) to pass a Settings object
            directly. Refer to the ``helion.Settings`` class for available
            options.

    Returns:
        object: A Kernel object or a decorator that returns a Kernel object.

    See Also:
        - :class:`~helion.Settings`: Controls compilation behavior and debugging options
        - :class:`~helion.Config`: Controls GPU execution parameters and optimization strategies
    """
    if config is not None:
        assert not configs, "Cannot specify both config and configs"
        configs = [config]
    elif configs is None:
        configs = []

    if settings_obj := settings.get("settings"):
        assert len(settings) == 1, "settings must be the only keyword argument"
        assert isinstance(settings_obj, Settings), "settings must be a Settings object"
    else:
        settings_obj = Settings(**settings)

    if fn is None:
        return functools.partial(
            kernel,
            configs=configs,
            settings=settings_obj,
            key=key,
            cute_structural_policy=cute_structural_policy,
        )
    return Kernel(
        fn,
        configs=configs,
        settings=settings_obj,
        key=key,
        cute_structural_policy=cute_structural_policy,
    )


def _hashable_dim(s: int | torch.SymInt) -> Hashable:
    if isinstance(s, torch.SymInt):
        return (id(s.node.shape_env), s.node.expr)
    return s


def _safe_bucket_dim(s: int | torch.SymInt) -> Hashable:
    if isinstance(s, torch.SymInt):
        return (id(s.node.shape_env), s.node.expr)
    # Dynamic-shape kernels should not get separate bound kernels for sizes
    # 0 or 1.  Keep 2 as the canonical "dynamic dimension" bucket that was
    # already used for all concrete sizes >= 2.
    return 2


def _tensor_descriptor_extent_class(size: int, cap: int | None) -> int:
    """Largest power-of-two descriptor block that can fit this dimension."""
    result = 0 if size <= 0 else 1 << (size.bit_length() - 1)
    return result if cap is None else min(result, cap)


_EMPTY_FROZENSET: frozenset[int] = frozenset()


def _bucketed_size(obj: torch.Tensor) -> tuple[Hashable, ...]:
    sz = obj.size()
    n = len(sz)
    if n == 1:
        return (_safe_bucket_dim(sz[0]),)
    if n == 2:
        return (_safe_bucket_dim(sz[0]), _safe_bucket_dim(sz[1]))
    if n == 3:
        return (
            _safe_bucket_dim(sz[0]),
            _safe_bucket_dim(sz[1]),
            _safe_bucket_dim(sz[2]),
        )
    return tuple(_safe_bucket_dim(s) for s in sz)


def _hashable_dims(dims: Sequence[int | torch.SymInt]) -> tuple[Hashable, ...]:
    n = len(dims)
    if n == 1:
        return (_hashable_dim(dims[0]),)
    if n == 2:
        return (_hashable_dim(dims[0]), _hashable_dim(dims[1]))
    if n == 3:
        return (_hashable_dim(dims[0]), _hashable_dim(dims[1]), _hashable_dim(dims[2]))
    return tuple(_hashable_dim(s) for s in dims)


_native_device = torch._C.TensorBase.__dict__["device"].__get__


def _with_xpu_model(tensor: torch.Tensor, key: Hashable) -> Hashable:
    """A dot reads its operand's model even if a CPU tensor provides the
    shape or a callable supplies the operand from its closure. Add that
    fact only where we already key a tensor. In particular, don't visit
    a constexpr payload or invoke a device override on a captured tensor.
    """
    if type(tensor) is FakeTensor:
        device = tensor.fake_device
    elif torch.version.xpu is not None:
        with torch._C.DisableTorchFunction():
            if _dispatch_keys(tensor).has(_PYTHON_DISPATCH_KEY):
                # A subclass can route even the native device getter
                # through __torch_dispatch__. Its storage has a physical
                # device even when it is a wrapper with no data pointer.
                if not torch._C._has_storage(tensor):
                    return key
                device = _untyped_storage(tensor).device
            else:
                device = _native_device(tensor)
    else:
        return key
    if device.type == "xpu":
        return key, ("xpu_model", xpu_model(device))
    return key


def _has_layout_override(tensor: torch.Tensor) -> bool:
    """Can a layout read run an instance method, even for an exact tensor?"""
    # Dynamo supplies guarded tensor metadata. Inspecting a tensor's
    # instance dictionary is unsupported inside the captured program.
    if torch.compiler.is_compiling():
        return False
    # Layout, indexing and overlap checks use different tensor methods.
    # Reading a class dictionary invokes no descriptor on the tensor.
    own = vars(tensor)
    if type(own) is not dict:
        return True
    if not own:
        return False
    return any(
        type(name) is not str
        or any(name in cls.__dict__ for cls in type(tensor).__mro__)
        for name in own
    )


def _concrete_tensor_key(
    fn: Kernel, obj: torch.Tensor, reads: _TensorKeyReads | None = None
) -> Hashable:
    # Fast extractor for plain ``torch.Tensor`` / ``torch.nn.Parameter``:
    # exact-type dispatch guarantees concrete int sizes/strides, so
    # ``torch.Size`` and the stride tuple can be used directly (both are
    # tuple subclasses that hash/compare identically to plain int tuples).
    # The ``_hashable_dims`` wrap in ``_tensor_key`` exists only to
    # normalize SymInts, which appear on FakeTensors during tracing.
    if reads is None:
        # A nested argument comes through the extractor dictionary.
        # A subclass's metaclass can compare equal to torch.Tensor.
        if not exact_tensor(obj):
            return _tensor_key(fn, obj)
        reads = _function_walk.tensor_reads
    if reads is not None and _has_layout_override(obj):
        # An instance override can run caller code just like a subclass.
        return _tensor_key(fn, obj)
    if reads is not None and reads.layouts is not None:
        if reads.frozen:
            return _tensor_key(fn, obj)
        reads.watch(obj)
    si = getattr(obj, "_dynamo_static_indices", None)
    static_indices = _EMPTY_FROZENSET
    if si is not None:
        static_indices = _freeze_static_indices(
            obj, si, reads.markers if reads else None
        )
    if fn.settings.static_shapes:
        key = _with_xpu_model(
            obj, (obj.dtype, obj.size(), obj.stride(), static_indices)
        )
    else:
        key = _dynamic_tensor_key(fn, obj, static_indices)
    if reads is not None and reads.inputs is not None:
        reads.tensor_keys[_tensor_key_slot(obj)] = key
    return key


def _tensor_key_slot(obj: torch.Tensor) -> tuple[int, bool]:
    return id(obj), len(_function_walk.full) == _function_walk.base_depth


def _tensor_key(fn: Kernel, obj: torch.Tensor) -> Hashable:
    reads = _function_walk.tensor_reads
    if reads is None:
        return _subclass_tensor_key(fn, obj)
    # A subclass can answer size() by running caller code. Reuse its
    # answer when refreshing plain inputs, taking the same distinction
    # between arguments and captured tensors as _dynamic_tensor_key.
    slot = _tensor_key_slot(obj)
    if reads.frozen:
        # Multi-shape snapshots have no bind-time tensor keys. Both
        # walks use identity for them. A new tensor during a recheck
        # also misses here and cannot match the old tensor's key.
        return reads.tensor_keys.get(slot, _IdentityKey(obj))
    if type(obj) is FakeTensor and reads.inputs is None:
        return _subclass_tensor_key(fn, obj)
    if slot not in reads.tensor_keys:
        reads.watch(obj)
        reads.tensor_keys[slot] = _subclass_tensor_key(fn, obj)
    return reads.tensor_keys[slot]


def _subclass_tensor_key(fn: Kernel, obj: torch.Tensor) -> Hashable:
    si = getattr(obj, "_dynamo_static_indices", None)
    static_indices = _EMPTY_FROZENSET
    if si is not None:
        reads = _function_walk.tensor_reads
        static_indices = _freeze_static_indices(
            obj, si, reads.markers if reads else None
        )
    if fn.settings.static_shapes:
        return _with_xpu_model(
            obj,
            (
                obj.dtype,
                _hashable_dims(obj.size()),
                _hashable_dims(obj.stride()),
                static_indices,
            ),
        )
    return _dynamic_tensor_key(fn, obj, static_indices)


def _dynamic_tensor_key(
    fn: Kernel, obj: torch.Tensor, static_indices: frozenset[int]
) -> Hashable:
    dtype = fn.settings.index_dtype
    bucketed = _bucketed_size(obj)
    # Nothing for the usual tensor, whose key and saved configs stay as they were.
    overlap = ("rows_overlap",) if _overlaps_itself(obj) else ()
    if dtype is torch.int64:
        # Tensor dimensions and total storage already fit signed Int64.
        return _with_xpu_model(obj, (obj.dtype, bucketed, static_indices, *overlap))
    limit = None if dtype is None else torch.iinfo(dtype).max
    width = _dynamic_tensor_width_key(
        obj,
        limit,
        # _resolve_index_widths walks argument tensors, not the cells of
        # a callable argument. Reading a cell's layout here could run the
        # caller's code and resize an input already keyed (e.g. 16 to 32).
        use_strides=(
            len(_function_walk.full) == _function_walk.base_depth
            and get_backend_class(fn.settings.backend).indexes_strided_inputs
        ),
    )
    return _with_xpu_model(obj, (obj.dtype, bucketed, width, static_indices, *overlap))


def _overlaps_itself(tensor: torch.Tensor) -> bool:
    """Whether two indices of ``tensor`` name one element (``rows_overlap``), on which
    a binding may rest (``CompileEnvironment.rows_lie_apart``).  Not asked of a tensor
    of another trace, whose symbols a comparison would guard, nor of one in a cell of
    a callable, whose layout may run the caller's code when it is read."""
    return (
        len(_function_walk.full) == _function_walk.base_depth
        and tensor.layout is torch.strided
        and not tensor._has_symbolic_sizes_strides
        and not tensor.is_contiguous()
        and rows_overlap(tensor.size(), tensor.stride())
    )


def _sequence_key(fn: Kernel, obj: Sequence) -> Hashable:
    return type(obj), tuple([fn._specialization_key(item) for item in obj])


def _mapping_key(
    fn: Kernel, obj: dict[str | int, object], real_type: type[object]
) -> Hashable:
    # Visit markers in insertion order, as dispatch does. Associate
    # each snapshot with its key so swapping entries cannot hide a
    # change to a number specialized during tracing.
    reads = _function_walk.tensor_reads
    items = []
    for key, value in obj.items():
        if reads is not None and reads.inputs is not None:
            reads.inputs[2].append((real_type, key))
        items.append((key, fn._specialization_key(value)))
    return real_type, tuple(sorted(items))


def _namedtuple_key(fn: Kernel, obj: tuple[object, ...]) -> Hashable:
    # Every binding asks for the key, also one that an equal key lets it
    # reuse: a record that does not iterate its fields in order is refused
    # here as well.
    # pyrefly: ignore [bad-argument-type]
    return _mapping_key(fn, namedtuple_fields(obj), type(obj))


def _number_key(fn: Kernel, n: float | bool) -> object:
    # A specialization discovered in the trace can depend on a number
    # whose base key records only its type. Check its value across the
    # trace without specializing calls that take other values.
    reads = _function_walk.tensor_reads
    if reads is not None and reads.inputs is not None:
        reads.inputs[2].append(_constexpr_key(n))
    return type(n)


def _baked_defaults(fn: Kernel, obj: types.FunctionType) -> tuple[object, object]:
    return (
        tuple(_constant_key(fn, value) for value in obj.__defaults__ or ()),
        tuple(
            sorted(
                (name, _constant_key(fn, value))
                for name, value in (obj.__kwdefaults__ or {}).items()
            )
        ),
    )


def _function_key(
    fn: Kernel, obj: types.FunctionType, *, baked: bool = False
) -> object:
    """Specialization key of a callable argument: its code object, the key of
    every closure cell and the key of every default.

    A cell of the argument itself is a runtime input of the compiled kernel
    (``lift_closures`` lifts it, so it is read on each call) and keys like an
    argument of its type. Defaults are baked into the kernel when the lifted
    function is traced, so they key like constexprs through ``_constant_key``,
    and so does everything reachable from a default: with ``baked`` the
    function is itself a default (``lift_closures`` passes ``__defaults__``
    through raw, so a default function is traced with its own cells, which
    are never lifted) and its cells key by value too. Module globals the
    function reads are not part of the key: like the kernel's own globals
    they are read from the module when the kernel runs and specialized once,
    on the first call's values.

    A Helion API function (one that ``helion.language``'s ``api`` decorator
    made: ``is_api_func_itself``, which a user's wrapper that carries its
    attributes does not pass) that is the argument itself, or an element of
    an argument, keys by itself: it is the same object for every kernel and
    holds no state of the user's, and its decorator's cells hold the
    function itself. An argument has no key and is refused by name
    (``_FunctionWalk``) when the walk of its cells and defaults comes back
    to a function read the same way, or meets an API function. A function
    that a holder below a default holds is not read here and refuses
    nothing (``_held_node``): there the API function keys by itself, and a
    function met again is named and not read a second time."""
    cells = obj.__closure__ or ()
    defaults = obj.__defaults__ or ()
    kwdefaults = obj.__kwdefaults__ or {}
    if not cells and not defaults and not kwdefaults:
        return obj.__code__
    walk = _function_walk.full
    met = None
    if is_api_func_itself(obj):
        if not walk:
            # The argument itself: one object for every kernel, as a builtin
            # is.  Its cells are the decorator's, the function itself among
            # them, and none is the user's: it is not walked.
            return obj
        met = (
            f"meets the Helion API function {obj.__qualname__!r}, which has a "
            "key only where it is itself an argument"
        )
    elif (obj, baked) in walk:
        met = f"comes back to {obj.__qualname__!r}, a function that reaches itself"
    if met is not None:
        raise TypeError(
            f"unsupported function argument {walk[0][0].__qualname__!r}: the "
            f"walk of its closure cells and defaults {met}, and the "
            "specialization key does not read such a function: what the "
            "kernel bakes of the argument could change and keep the kernel "
            "compiled for it. Reach that function through a module global "
            "and not through a closure cell or a default, or pass what it "
            "needs as arguments of the kernel."
        )
    walk.append((obj, baked))
    try:
        closure_keys = []
        for cell in cells:
            filled, contents = _read_cell(cell)
            closure_keys.append(
                (
                    _constant_key(fn, contents)
                    if baked
                    else fn._specialization_key(contents)
                )
                if filled
                else (types.CellType,)
            )
        defaults_key = _baked_defaults(fn, obj)
        return (obj.__code__, tuple(closure_keys), *defaults_key)
    finally:
        walk.pop()


@dataclasses.dataclass(frozen=True)
class _BoolValueKey:
    # Python equality merges bool with int; their compiled tensor arithmetic
    # can have different dtypes, including inside immutable containers.
    value: bool


@dataclasses.dataclass(frozen=True)
class _FloatValueKey:
    # A tagged binary64 value cannot collide with an ordinary constexpr tuple
    # or bytes argument, and retains signed zero and every NaN payload.
    bits: bytes


@dataclasses.dataclass(frozen=True)
class _FragmentValueKey:
    fragment_type: type[ConfigSpecFragment]
    fields: Hashable


@dataclasses.dataclass(frozen=True)
class _FragmentSetValueKey:
    # Distinct fragment objects with equal domains must retain their count:
    # replacing them directly in a frozenset would change its cardinality.
    entries: frozenset[tuple[Hashable, int]]

    def __repr__(self) -> str:
        return f"_FragmentSetValueKey({', '.join(sorted(map(repr, self.entries)))})"


_TRANSFORMED_CONSTEXPR_TYPES = frozenset(
    (*_BUILTIN_TUNABLE_FRAGMENTS, bool, float, tuple, frozenset)
)


def _constexpr_key(value: object) -> Hashable:
    if type(value) is bool:
        return _BoolValueKey(value)
    if type(value) is float:
        return _FloatValueKey(struct.pack("!d", value))
    # Built-in scalar declarations need value keys, including identity-based
    # Boolean/NumThreads fragments and unhashable integer-family dataclasses.
    # Snapshot their concrete fields into a stable value key: it is also part
    # of persistent autotune serialization, so object identity is unsuitable.
    # Plain immutable containers apply this to nested declarations too.
    # Other constexpr values, including hashable custom fragments and
    # built-ins with extra state and container subclasses, retain their
    # existing equality policy.
    # Exact immutable containers canonicalize nested declarations, booleans and
    # all floats. Other members and subclasses retain their equality policy.
    # Return the original object when no member needed a value key. Fast
    # dispatch uses that identity to decide whether aliases need a walk.
    if type(value) in _BUILTIN_TUNABLE_FRAGMENTS:
        fragment = cast("ConfigSpecFragment", value)
        key = _plain_builtin_fragment_key(fragment)
        if key is not None:
            return _FragmentValueKey(type(fragment), key)
    if type(value) is tuple or type(value) is frozenset:
        keys: list[Hashable] = []
        changed = False
        for item in cast("tuple[object, ...] | frozenset[object]", value):
            key = (
                _constexpr_key(item)
                if type(item) in _TRANSFORMED_CONSTEXPR_TYPES
                else cast("Hashable", item)
            )
            keys.append(key)
            changed |= key is not item
        if changed:
            if type(value) is tuple:
                return tuple(keys)
            counts: dict[Hashable, int] = {}
            for key in keys:
                counts[key] = counts.get(key, 0) + 1
            return _FragmentSetValueKey(frozenset(counts.items()))
    return cast("Hashable", value)


class _IdentityKey:
    """Hashable stand-in for a baked-in value that cannot key by its own
    equality (a tensor or a container holding one, whose ``==`` is not a
    bool; an unhashable object): equal only to a key of the same object. It
    keeps the object alive, so its identity cannot pass to another object
    while a cache holds the key."""

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return type(other) is _IdentityKey and other.value is self.value

    def __repr__(self) -> str:
        # The object as it prints, as before: the autotune cache hashes this
        # text for its file name, and a warm start matches it with the text
        # that another process stored. A holder prints its type alone: what
        # it holds stands beside this key, each part once, where the
        # holder's own repr prints a shared part at every place it has (it
        # does not end for holders that share their items 60 levels deep)
        # and reads every field of a dataclass, also one that was never
        # assigned. Where the repr of any other object raises: its type
        # and identity.
        value = self.value
        try:
            if _holder_items(value) is not None:
                return f"_IdentityKey({type(value).__qualname__})"
            text = repr(value)
        except Exception:
            text = f"{type(value).__qualname__} at {id(value):#x}"
        return f"_IdentityKey({text})"


class _EqualityKey:
    """Stand-in for a baked-in value that keys by its own equality: equal to
    a key of an equal value of the same type. What a cache does with a key
    runs no method of the value that can stop a call: the hash is taken
    once, where the key is made and its error is the maker's to judge; an
    equality that raises is no equality; and the repr, which the autotune
    cache hashes to name its file, is the pair of the type and the value as
    it prints, with the type's name and the id where the value's own repr
    raises."""

    __slots__ = ("_hash", "value")

    def __init__(self, value: Hashable) -> None:
        self.value = value
        self._hash = hash((type(value), value))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if type(other) is not _EqualityKey:
            return False
        if other.value is self.value:
            return True
        if type(other.value) is not type(self.value):
            return False
        try:
            return bool(other.value == self.value)
        except Exception:
            return False

    def __repr__(self) -> str:
        try:
            text = repr(self.value)
        except Exception:
            text = f"{type(self.value).__qualname__} at {id(self.value):#x}"
        return f"({type(self.value)!r}, {text})"


@dataclasses.dataclass(frozen=True)
class _SeenKey:
    # In the key of what a default holds: a holder or a function that the
    # read met before, named by how many it had read ahead of it (the same
    # count on every call for the same objects).  One that holds itself and
    # one that two places share are each read once.  Two keys compare that
    # count alone.  The text of a default does not print it
    # (``_default_text``) and takes the other two: ``held`` gets the node of
    # what this comes back to once that is read, and ``up`` says how many
    # holders and functions above this place that one stands where the read
    # was still inside it (0 where it had been read).
    index: int
    held: list[Hashable] = dataclasses.field(compare=False, repr=False)
    up: int = dataclasses.field(compare=False, repr=False)


@dataclasses.dataclass(frozen=True)
class _WalkKey:
    # In the key of what a default holds: a function whose cells are being
    # read above that read, named by its place in the walk.
    index: int


@dataclasses.dataclass(frozen=True)
class _SetItemsKey:
    # In the key of what a default holds: the nodes of a set's items in the
    # order the set gives them, which is the order a trace reads.  Strings
    # hash anew in each process, so that order is one process's, and so is
    # which of two items that share a holder has its node.  The AOT cache,
    # whose key outlives the process, writes no node (``_DefaultNode``).
    nodes: tuple[Hashable, ...]


# What ``_default_text`` does not print through ``repr``.
_PRINTED_APART = (tuple, _SeenKey, _SetItemsKey)


def _persistent_key_text(text: str, value: object) -> str:
    """``text``, the repr or the str of ``value`` (a key or a part of one),
    as what outlives the process hashes, writes and matches it
    (``CacheKeyBase.stable_hash`` and ``CacheKeyBase.field_text``, a warm
    start, the module that ``PyCodeCache`` writes for a binding): each
    object in ``value`` whose repr has its address, but that another
    process has as well, printed by what the two have in common.

    - A code object (the key of a function argument, ``_function_key``, and
      of a function that a default holds, ``_held_node``) by its name and
      the digest of its contents (``_code_text``), which the key compares.
    - A function (a Helion API function keys by itself; the repr of a
      holder that a default is prints the functions in it) by its module,
      its qualified name and the digest of its code. Where a holder prints
      it, its cells and defaults are in the holder's node.
    - A built-in method of a type (``torch.relu`` and the other functions
      of the ``torch`` namespace, ``dict.fromkeys``) by its module and its
      qualified name.

    A value keyed by its identity (``_IdentityKey``), an instance of a
    class of the user's and a built-in method of one keep their addresses:
    no other process holds that object, so a key with one does not hit in
    another process, as before. A text with none of these objects is
    returned as it is, so such a key hashes as it did.
    """
    texts: dict[str, str] = {}
    # Every object walked, by its id, kept alive until the walk ends: a
    # field read anew can build a new object, and an object that died could
    # pass its id to it.
    walked: dict[int, object] = {}
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if id(item) in walked:
            continue
        walked[id(item)] = item
        kind = type(item)
        if kind is types.CodeType:
            texts[repr(item)] = _code_text(cast("types.CodeType", item))
        elif kind is types.FunctionType:
            function = cast("types.FunctionType", item)
            name = f"{function.__module__}.{function.__qualname__}"
            digest = _code_digest(function.__code__)
            texts[repr(function)] = f"<function {name}, sha256 {digest}>"
        elif kind is types.BuiltinFunctionType:
            builtin = cast("types.BuiltinFunctionType", item)
            printed = repr(builtin)
            owner = builtin.__self__
            if " at 0x" in printed and (owner is None or isinstance(owner, type)):
                # ``__self__`` is None for a static method of a type
                # (``METH_STATIC``: ``torch.relu``), which the repr names by
                # the type's address; ``__qualname__`` names the type.
                module = builtin.__module__ if owner is None else owner.__module__
                texts[printed] = f"<built-in method {module}.{builtin.__qualname__}>"
        elif kind is _EqualityKey:
            pending.append(cast("_EqualityKey", item).value)
        elif kind is not _IdentityKey:
            pending.extend(_container_items(item))
    if not texts:
        return text
    printed_forms = sorted(texts, key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, printed_forms)))
    return pattern.sub(lambda match: texts[match.group()], text)


class _DefaultNode(tuple[Hashable, ...]):
    """Node of a default that holds something (``_held_node``): the tuple of
    its own key and the nodes of what it holds, which is what the caches of
    the process compare, hash and print. The AOT cache, whose key outlives
    the process, writes the own key alone (``_serialize_value``): what it
    wrote for such a default before, or refused to write."""

    __slots__ = ()


class _ReadOrderNode(_DefaultNode):
    """The node of a default that holds a set or comes back to something
    that it holds (``_SeenKey``): such a node follows the order of the
    read, and its text does not (``_default_text``)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return _default_text(self)


def _default_text(root: tuple[Hashable, ...]) -> str:
    """Text of the node of a default, which names the autotune cache's file
    and is matched with the text that another process stored (a warm
    start), and names a compiled module in the process. The node follows
    the read: a set's items stand in the order the set gave them, and a
    holder that two places share has its node where the read met it first
    and a count elsewhere. Strings hash anew in each process, so that
    order is one process's, and the default's own repr, which was the text
    before, did not always show it (a field with ``repr=False``; items
    that print alike). So the text has neither the order nor the count:

    - A set's items print sorted by their text as it outlives the process
      (``_persistent_key_text``: a code object's address is no order), and
      by their text where those agree.
    - A holder or a function that something comes back to (``_SeenKey``)
      prints at each of its places, the first one too, as its own key or
      code object and a digest of its text; that text stands once behind
      the default's nodes, under the same digest. The digest is of the
      text as a warm start matches it (``_persistent_key_text`` and
      ``_normalize_spec_key_str``), so two such texts that differ by a
      code object alone have one digest: the second of them is numbered,
      at its places and behind the nodes, in the order in which the print
      meets them.
    - One that the read was still inside (it holds itself) prints how many
      holders and functions up it stands.

    Left to the read's order, so one process's where the default's own
    repr did not show a set: which of two texts with one digest is
    numbered, where two items of a set hold them; holders that hold each
    other through two items of a set; and a holder that one item of a set
    holds ``_HELD_DEPTH`` deep and another one above that.

    A default that holds no set and nothing twice does not come here: its
    node prints as the tuple that it is (``_DefaultNode``). Every holder's
    text is made once, however many places share it, in a loop that does
    not recurse: the text of holders that share their items 60 levels deep
    has 61 short parts, where the holders' own repr has two to the power
    of 60."""
    # The nodes that something comes back to, by id (the node of each
    # holder and function is a tuple of its own), to what each prints at
    # its places once its text is made.
    shared: dict[int, list[str]] = {}
    pending: list[object] = [root]
    while pending:
        item = pending.pop()
        kind = type(item)
        if kind is _SeenKey:
            seen = cast("_SeenKey", item)
            if not seen.up:
                shared.setdefault(id(seen.held[0]), [])
        elif kind is _SetItemsKey:
            pending.extend(cast("_SetItemsKey", item).nodes)
        elif kind is tuple or kind is _ReadOrderNode:
            pending.extend(cast("tuple[Hashable, ...]", item))
    # The texts of the shared ones by their digest, in the order met.
    behind: dict[str, list[str]] = {}
    # What the print is inside, outermost first: what the text is of (a
    # tuple: None; a set's items; a shared node: where its places' text is
    # put), the parts, and the parts' texts.
    inside: list[tuple[object, tuple[Hashable, ...], list[str]]] = [(None, root, [])]
    text = ""
    while inside:
        about, parts, texts = inside[-1]
        index, count = len(texts), len(parts)
        while index < count:
            part = parts[index]
            kind = type(part)
            if kind is _SetItemsKey:
                inside.append((part, cast("_SetItemsKey", part).nodes, []))
                break
            if kind is _SeenKey and cast("_SeenKey", part).up:
                texts.append(f"_SeenKey({cast('_SeenKey', part).up} up)")
            elif kind is tuple or kind is _SeenKey:
                node = cast(
                    "tuple[Hashable, ...]",
                    cast("_SeenKey", part).held[0] if kind is _SeenKey else part,
                )
                places = shared.get(id(node))
                if places:
                    texts.append(places[0])
                elif places is None and not any(
                    type(item) in _PRINTED_APART for item in node
                ):
                    # A leaf's key: the tuple as it prints.
                    texts.append(repr(node))
                else:
                    # Its text first; a shared one's places then print.
                    inside.append((places, node, []))
                    break
            else:
                texts.append(repr(part))
            index += 1
        else:
            inside.pop()
            if type(about) is _SetItemsKey:
                # By their text as it outlives the process, where this text
                # has the addresses of code objects and functions, and by
                # this text where two items print alike in the other one.
                ranked: list[tuple[str, str, str]] = []
                for item_text, item in zip(texts, parts, strict=True):
                    lasting = _persistent_key_text(item_text, item)
                    ranked.append(
                        (_normalize_spec_key_str(lasting), lasting, item_text)
                    )
                texts = [item_text for *_, item_text in sorted(ranked)]
            text = f"({', '.join(texts)}{',' if count == 1 else ''})"
            if type(about) is _SetItemsKey:
                text = f"_SetItemsKey(nodes={text})"
            elif about is not None:
                lasting = _persistent_key_text(text, parts)
                digest = hashlib.sha256(
                    _normalize_spec_key_str(lasting).encode("utf-8", "backslashreplace")
                ).hexdigest()[:12]
                alike = behind.setdefault(digest, [])
                if text not in alike:
                    alike.append(text)
                if at := alike.index(text):
                    digest = f"{digest}.{at}"
                text = f"_SeenKey({parts[0]!r} #{digest})"
                cast("list[str]", about).append(text)
            if inside:
                inside[-1][2].append(text)
    if behind:
        full = sorted(
            f"#{digest}.{at}={body}" if at else f"#{digest}={body}"
            for digest, alike in behind.items()
            for at, body in enumerate(alike)
        )
        text = f"{text[:-1]}, ({', '.join(full)}{',' if len(full) == 1 else ''}))"
    return text


# A holder or a function that the read of a default has entered: how many
# it had entered before, the object, where its node is put once it is read,
# and how many the read was inside when it entered.
_Met = tuple[int, object, list[Hashable], int]

# One that the read is inside: what finishes its node, its parts, the
# parts' nodes, and where its node is put.
_Inside = tuple[tuple[object, object], list[object], list[Hashable], list[Hashable]]

# How many holders and functions below one another the read of a default
# enters: one nested deeper has its identity (``_held_node``).  The key is
# as nested as what was read, and a cache compares and prints a key by
# recursion, so the read ends at a number, the same one wherever the key
# is asked.  No default that a program writes comes near it.
_HELD_DEPTH = 100

# What ``_held_enter`` returns for a holder or a function that it has opened.
_OPENED: Hashable = object()

# Exact types whose values hold nothing (``_container_items``).
_ATOM_TYPES = frozenset(
    (int, float, bool, complex, str, bytes, type(None), torch.Tensor)
)


def _watch_default_tensor(tensor: torch.Tensor) -> None:
    # Defaults pass through lifting untouched. The trace can call
    # arbitrary methods on them, including a method such as numel
    # installed directly on an otherwise ordinary tensor.
    reads = _function_walk.tensor_reads
    if reads is not None:
        reads.watch(tensor)


def _constant_key(fn: Kernel, value: object) -> Hashable:
    """Key of a value baked into the compiled kernel: by value through the
    constexpr rules (numbers, strings, dtypes, containers of them), a
    function through ``_function_key`` with its cells baked too (a lambda
    default rebuilt per call keys like one passed as an argument), any other
    hashable value with no tensor inside by its own equality (a frozenset,
    a namedtuple, an enum member, a frozen dataclass, a bound method), else
    by identity (a tensor or a container holding one, an unhashable
    object).

    A value keyed by equality or identity keeps that key, so a container
    built again is the specialization it was (a lambda rebuilt per call
    inside a tuple is a new one each call). Where the value is a holder
    (``_container_items``: a container, a dataclass, a bound method, a
    ``functools.partial``) its key is a node: that key, and the nodes of
    what it holds in the order the trace reads it (``_held_node``). The
    holder's own key did not say that a cell of a function in it was
    rebound, that an item was replaced in place, or that an item is ``1.0``
    and not ``1`` or ``True``, and the call kept the old kernel. A buffer
    that can change in place (``_buffer_digest``) has its identity and
    a digest of its bytes.

    The hash of the value is asked once, as before, and what it raises is
    raised, as before: a default that had no key has none. A ``TypeError``
    (unhashable) leaves the value its identity, as before. No other error
    of the hash becomes an identity, since an identity is sound only for
    what the key reads beside it: a holder with a field that was never
    assigned raises ``AttributeError``, one that holds itself
    ``RecursionError``, a writable ``memoryview`` ``ValueError``. The walk
    for tensors raises what it raised as well. (A ``RecursionError`` of
    either leaves the specialization key as its refusal of the argument
    by name: ``_endless_argument_error``.)

    Built-in float defaults retain their binary value, including signed
    zero, through nested built-in containers and through the nodes of a
    holder. Not read (``KNOWN_GAPS.md``): an attribute of an instance, of a
    class or of a function; the order of a dict that the constexpr rules
    key; the elements of a NumPy array that holds no object and the items
    of a ``memoryview``; what lies more than ``_HELD_DEPTH`` holders and
    functions deep."""
    if type(value) is types.FunctionType:
        return cast("Hashable", _function_key(fn, value, baked=True))
    nested = _nested_fast_dispatch_key(value, specialize_numeric=True)
    if nested is not None:
        return nested[0]
    if isinstance(value, torch.Tensor):
        _watch_default_tensor(value)
    if (contents := _buffer_digest(value)) is not None:
        return _IdentityKey(value), contents
    # The value's own key, by its hash as before.
    key: Hashable = _IdentityKey(value)
    try:
        equal = _EqualityKey(cast("Hashable", value))
    except TypeError:
        # Unhashable: its identity.
        pass
    else:
        # A tensor inside: its ``==`` is not a bool.
        if not _contains_tensor(value, set()):
            key = equal
    items = _container_items(value)
    if not items:
        return key
    # What the value holds, beside that key.
    return _held_node(value, key, items)


def _held_node(value: object, own: Hashable, items: list[object]) -> Hashable:
    """Node of a default that holds something: its own key ``own`` (which
    ``_constant_key`` made from the default's own hash) and the nodes of its
    ``items`` in the order the trace reads them. An item that is a holder
    is such a node in turn; a function is its code object with the nodes of
    what its cells and defaults hold, in the shape ``_function_key`` gives
    a default that is a function; anything else is a leaf (``_leaf_key``).

    A holder below the default is not asked for a hash or an equality, which
    no key asked of it before and which can raise or not end: it has its
    identity where its type is unhashable or compares by identity (a list,
    a ``functools.partial``), else its type, and its items say the rest.
    Each holder and each function is read once: one met again is named by
    how many the read had entered before it (``_SeenKey``), so the key says
    which one a reference comes back to, and the read ends on a holder that
    holds itself and is linear where holders are shared. A function whose
    cells are being read above the read is named by its place in that walk
    (``_WalkKey``), and a Helion API function keys by itself. Nothing met
    here refuses the argument (``_FunctionWalk``).

    The read does not recurse: it keeps the holders and functions that it
    is inside in a list, so it takes the same few frames of the
    interpreter's stack whatever the default holds, and the key of one
    default is one key however deep the call stands. It enters
    ``_HELD_DEPTH`` holders and functions below one another: a holder's
    items and a function's cells and defaults are one deeper than it. One
    nested deeper has its identity, and what stands beside it is read."""
    # The id of each holder and function entered, to how many were entered
    # before it, the object (kept, so no id passes to another one while the
    # read lasts), where its node is put, and how many the read was inside.
    seen: dict[int, _Met] = {}
    # The holders and functions that the read is inside, outermost first:
    # for each what finishes its node, its parts, the parts' nodes, and
    # where its node is put for those that come back to it (``_SeenKey``).
    inside: list[_Inside] = []
    # Whether the node follows the read's order: it has a set's items, or
    # comes back to something (``_ReadOrderNode``).
    ordered = False
    node = _held_enter(inside, seen, value, own, items)
    while inside:
        about, parts, nodes, held = inside[-1]
        index, count = len(nodes), len(parts)
        while index < count:
            part = parts[index]
            if type(part) in _ATOM_TYPES:
                nodes.append(_leaf_key(part))
            else:
                node = _held_enter(inside, seen, part, None, None)
                if node is _OPENED:
                    # Its parts first; its node then comes after ``nodes``.
                    break
                if type(node) is _SeenKey:
                    ordered = True
                nodes.append(node)
            index += 1
        else:
            inside.pop()
            node = _held_finish(about, nodes)
            if about[1] is True:
                ordered = True
            held.append(node)
            if inside:
                inside[-1][2].append(node)
    kind = _ReadOrderNode if ordered else _DefaultNode
    return kind(cast("tuple[Hashable, ...]", node))


def _held_enter(
    inside: list[_Inside],
    seen: dict[int, _Met],
    value: object,
    own: Hashable | None,
    items: list[object] | None,
) -> Hashable:
    """The node of ``value`` where it holds nothing that is read (a leaf,
    one met again, one nested too deep); else ``_OPENED``, with the value
    put on ``inside`` for ``_held_node`` to read its parts."""
    kind = type(value)
    if kind in _ATOM_TYPES:
        return _leaf_key(value)
    if kind is types.FunctionType:
        function = cast("types.FunctionType", value)
        cells = function.__closure__ or ()
        defaults = function.__defaults__ or ()
        kwdefaults = function.__kwdefaults__ or {}
        if not cells and not defaults and not kwdefaults:
            return function.__code__
        if is_api_func_itself(function):
            # One object for every kernel, as a builtin is.
            return function
        if (met := seen.get(id(function))) is not None:
            return _SeenKey(met[0], met[2], 0 if met[2] else len(inside) - met[3])
        walk = _function_walk.full
        if (function, True) in walk:
            return _WalkKey(walk.index((function, True)))
        if len(inside) >= _HELD_DEPTH:
            # Nested too deep to read: its identity.
            return _IdentityKey(function)
        held: list[Hashable] = []
        seen[id(function)] = (len(seen), function, held, len(inside))
        filled: list[bool] = []
        parts: list[object] = []
        for cell in cells:
            has, contents = _read_cell(cell)
            filled.append(has)
            if has:
                parts.append(contents)
        parts.extend(defaults)
        names = sorted(kwdefaults)
        parts.extend(kwdefaults[name] for name in names)
        shape = (tuple(filled), len(defaults), tuple(names))
        inside.append(((function.__code__, shape), parts, [], held))
        return _OPENED
    if (met := seen.get(id(value))) is not None:
        return _SeenKey(met[0], met[2], 0 if met[2] else len(inside) - met[3])
    if items is None:
        items = _container_items(value)
    if not items:
        return _leaf_key(value)
    if len(inside) >= _HELD_DEPTH:
        # Nested too deep to read: its identity.
        return _IdentityKey(value)
    held = []
    seen[id(value)] = (len(seen), value, held, len(inside))
    if own is None:
        by_identity = kind.__hash__ is None or kind.__eq__ is object.__eq__
        own = _IdentityKey(value) if by_identity else kind
    inside.append(((own, isinstance(value, (set, frozenset))), items, [], held))
    return _OPENED


def _held_finish(about: tuple[object, object], nodes: list[Hashable]) -> Hashable:
    """The node of a holder or a function from the nodes of its parts."""
    first, second = about
    if second is True:
        return cast("Hashable", first), _SetItemsKey(tuple(nodes))
    if second is False:
        return cast("Hashable", first), tuple(nodes)
    # A function: ``_function_key``'s shape for one that is a default.
    filled, defaults, names = cast(
        "tuple[tuple[bool, ...], int, tuple[str, ...]]", second
    )
    closures: list[Hashable] = []
    at = 0
    for has in filled:
        if has:
            closures.append(nodes[at])
            at += 1
        else:
            closures.append((types.CellType,))
    return (
        cast("Hashable", first),
        tuple(closures),
        tuple(nodes[at : at + defaults]),
        tuple(zip(names, nodes[at + defaults :], strict=True)),
    )


def _leaf_key(value: object) -> Hashable:
    """Key of a value that holds nothing, read below a holder: the key a
    default of its own has (the constexpr rules, a buffer's digest, its
    equality), and its identity for a tensor, for a ``memoryview`` (its
    hash reads every byte, or raises) and whatever its ``hash`` raises:
    no key asked a hash of what an unhashable default holds before."""
    nested = _nested_fast_dispatch_key(value, specialize_numeric=True)
    if nested is not None:
        return nested[0]
    if (contents := _buffer_digest(value)) is not None:
        return _IdentityKey(value), contents
    if isinstance(value, torch.Tensor):
        _watch_default_tensor(value)
        return _IdentityKey(value)
    if isinstance(value, memoryview):
        return _IdentityKey(value)
    try:
        return _EqualityKey(cast("Hashable", value))
    except Exception:
        return _IdentityKey(value)


def _buffer_digest(value: object) -> Hashable | None:
    """The SHA-256 of the bytes of a ``bytearray`` or an ``array.array``, which
    can change in place; None for any other value, a subclass of the two
    among them. Its key is its identity and this. The digest is taken
    through the buffer protocol without a copy: every call reads the whole
    buffer, and the key holds 32 bytes of it whatever its size."""
    if type(value) is bytearray:
        return hashlib.sha256(value).digest()
    if type(value) is array.array:
        return value.typecode, hashlib.sha256(value).digest()
    return None


def _container_items(value: object) -> list[object]:
    """What a holder holds, in the order the trace reads it; empty for a
    value that is no holder. The items of a tuple, list, set, frozenset or
    ``collections.deque`` (a set's in its iteration order); the keys and
    values of a dict or a ``mappingproxy`` (a ``defaultdict``'s factory
    ahead of them); the maps of a ``collections.ChainMap``; the data of a
    ``UserList``, ``UserDict`` or ``UserString``; the function, arguments
    and keywords of a ``functools.partial``; the fields of a dataclass
    (``_field_value``); the function and the object of a bound method; the
    shape and the elements of a NumPy array that holds objects (of dtype
    ``object``, or of records with a field of that dtype), and the fields
    of one such record.

    The read raises nothing: an unhashable default had a key before this
    read existed, and keeps one. A subclass of a built-in container is
    read through the built-in type's own iterator, so no method that the
    subclass overrides runs, and the read returns the stored objects. A
    holder whose read raises all the same (the iteration of a mapping of
    the user's behind a ``mappingproxy``) is not read: it keeps its own
    key, and what stands beside it is read. No attribute outside those
    named is read."""
    try:
        return _holder_items(value) or []
    except Exception:
        return []


def _holder_items(value: object) -> list[object] | None:
    """The items of a holder; None for a value that is no holder."""
    if isinstance(value, tuple):
        return list(tuple.__iter__(value))
    if isinstance(value, list):
        return list(list.__iter__(value))
    if isinstance(value, set):
        return list(set.__iter__(value))
    if isinstance(value, frozenset):
        return list(frozenset.__iter__(value))
    if isinstance(value, collections.deque):
        return list(collections.deque.__iter__(value))
    if isinstance(value, dict):
        if isinstance(value, collections.OrderedDict):
            pairs = collections.OrderedDict.items(value)
        else:
            pairs = dict.items(value)
        items = [item for pair in pairs for item in pair]
        if isinstance(value, collections.defaultdict):
            items.insert(0, value.default_factory)
        return items
    if isinstance(value, types.MappingProxyType):
        return [item for pair in value.items() for item in pair]
    if isinstance(value, collections.ChainMap):
        return [value.maps]
    if isinstance(
        value, (collections.UserList, collections.UserDict, collections.UserString)
    ):
        return [value.data]
    if isinstance(value, functools.partial):
        return [value.func, *value.args, value.keywords]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [_field_value(value, field.name) for field in dataclasses.fields(value)]
    if isinstance(value, types.MethodType):
        return [value.__func__, value.__self__]
    if isinstance(value, np.ndarray):
        if np.ndarray.dtype.__get__(value).hasobject:
            return _object_array_items(value)
        # No object in it: not read (``KNOWN_GAPS.md``).
        return None
    if isinstance(value, np.void):
        # One record on its own.
        dtype = np.generic.dtype.__get__(value)
        if dtype.hasobject:
            return [str(dtype), *_record_fields(value, dtype)]
    return None


def _object_array_items(value: np.ndarray) -> list[object]:
    """What a NumPy array that holds objects holds, as a list holds them: its
    shape, which says which element an index reads, and its elements. An
    array of records with a field of objects gives its dtype as well, which
    says which field a name reads, and each record as the tuple of its
    fields (``_record_fields``)."""
    dtype = np.ndarray.dtype.__get__(value)
    shape = np.ndarray.shape.__get__(value)
    elements = np.ndarray.flat.__get__(value)
    if dtype.kind == "O":
        return [shape, *elements]
    return [shape, str(dtype), *[_record_fields(record, dtype) for record in elements]]


def _record_fields(
    record: np.void | tuple[object, ...], dtype: np.dtype
) -> tuple[object, ...]:
    """The fields of a NumPy record of ``dtype`` (the record, or the tuple
    that ``numpy.void.item`` gives for one inside a record), with every
    part that NumPy makes anew at each read replaced by a tuple, since such
    a part has no identity to key by: a record in the record by its own
    fields, and a field of several items (an array) by its shape and its
    items, or its bytes where it holds no object. A number, and the object
    of a field of dtype ``object``, stand as they are."""
    if isinstance(record, np.void):
        record = cast("tuple[object, ...]", np.void.item(record))
    parts: list[object] = []
    for part, name in zip(record, dtype.names or (), strict=True):
        field = dtype[name]
        if field.subdtype is not None:
            assert isinstance(part, np.ndarray)
            if field.hasobject:
                part = tuple(_object_array_items(part))
            else:
                part = np.ndarray.shape.__get__(part), np.ndarray.tobytes(part)
        elif field.names is not None:
            assert isinstance(part, tuple)
            part = _record_fields(part, field)
        parts.append(part)
    return tuple(parts)


def _field_value(value: object, name: str) -> object:
    """A dataclass field as the key reads it: ``dataclasses.MISSING`` where
    the read raises, for a field that was never assigned and for one behind
    a property that raises. The trace's read of such a field raises too,
    and the other fields are read."""
    try:
        return getattr(value, name)
    except Exception:
        return dataclasses.MISSING


def _contains_tensor(value: object, visited: set[int]) -> bool:
    """Whether a ``torch.Tensor`` is reachable from ``value`` through tuples,
    lists, sets, frozensets, dict keys and values, dataclass fields or a
    bound method's ``__self__``. ``visited`` holds the ids of the objects
    already walked (every object reachable from ``value`` stays alive for
    the walk), so a cycle such as a dataclass holding itself ends."""
    if isinstance(value, torch.Tensor):
        return True
    if id(value) in visited:
        return False
    visited.add(id(value))
    if isinstance(value, (tuple, list, set, frozenset)):
        return any(_contains_tensor(item, visited) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_tensor(key, visited) or _contains_tensor(item, visited)
            for key, item in value.items()
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(
            _contains_tensor(getattr(value, field.name), visited)
            for field in dataclasses.fields(value)
        )
    if isinstance(value, types.MethodType):
        return _contains_tensor(value.__self__, visited)
    return False


def tensor_property_value(
    source: TensorPropertySource, root_values: dict[str, object]
) -> int | None:
    tensor = _replay_tensor_input_source(source.base, root_values)
    if not isinstance(tensor, torch.Tensor):
        return None
    if source.prop == TensorProperty.STORAGE_OFFSET:
        return int(tensor.storage_offset())
    assert source.idx is not None
    if not -tensor.ndim <= source.idx < tensor.ndim:
        return None
    if source.prop == TensorProperty.SIZE:
        return int(tensor.size(source.idx))
    return int(tensor.stride(source.idx))


def evaluate_sympy_expr(expr: sympy.Expr, values: dict[sympy.Symbol, int]) -> int:
    if isinstance(expr, sympy.Symbol):
        return values[expr]
    if isinstance(expr, sympy.Integer):
        return int(expr)
    return int(expr.xreplace(values))


_ZERO_INPUT = sympy.Symbol("input_property", integer=True)
_INPUT_PROPERTY = sympy.Symbol("input_layout", integer=True)
_CAPTURED_PROPERTY = sympy.Symbol("captured_layout", integer=True)


@dataclasses.dataclass(frozen=True)
class _GuardedInputFact:
    """Whether a guard ``lhs == rhs`` (or ``!=`` without ``equal``) still holds.

    Both sides are expressions of input sizes/strides; ``sources`` names the
    input behind each symbol.  With ``block`` the guarded symbol was a
    reduction block, whose value is ``next_power_of_2`` of the extent ``lhs``.
    """

    lhs: sympy.Expr
    rhs: sympy.Expr
    sources: tuple[tuple[sympy.Symbol, TensorPropertySource], ...]
    block: bool
    equal: bool
    param_names: tuple[str, ...]

    def _holds(self, values: dict[sympy.Symbol, int]) -> bool:
        lhs = evaluate_sympy_expr(self.lhs, values)
        same = (next_power_of_2(lhs) if self.block else lhs) == evaluate_sympy_expr(
            self.rhs, values
        )
        # Branch rather than compare: traced by dynamo the sizes are SymInts,
        # and their SymBool compared with a bool nests an Eq the shape env
        # cannot evaluate, while a branch guards on it.
        return self.equal if same else not self.equal

    def __call__(self, args: Sequence[object]) -> Hashable:
        root_values = dict(zip(self.param_names, args, strict=False))
        values: dict[sympy.Symbol, int] = {}
        for symbol, source in self.sources:
            if (value := tensor_property_value(source, root_values)) is None:
                return None
            values[symbol] = value
        return self._holds(values)

    def bound_value(self, env: CompileEnvironment) -> Hashable:
        """This fact at ``env``'s bind-time hints (None when not recoverable)."""
        if self.lhs == _ZERO_INPUT:
            source = self.sources[0][1]
            if source in env.input_zero_checks:
                return env.input_zero_checks[source]
        symbols = {
            source: symbol
            for symbol, sources in env.shape_env.var_to_sources.items()
            for source in sources
        }
        hints = shape_env_var_hints(env.shape_env)
        values: dict[sympy.Symbol, int] = {}
        for symbol, source in self.sources:
            # Aliased captures only have a hint at the original source.
            original = env.aliased_input_properties.get(source, source)
            if isinstance(original, sympy.Integer):
                values[symbol] = int(original)
                continue
            if (
                bound_symbol := symbols.get(original)
            ) is None or bound_symbol not in hints:
                return None
            values[symbol] = int(hints[bound_symbol])
        return self._holds(values)


@runtime_checkable
class HintKeyedExtractor(Protocol):
    """A key extractor whose value code generation takes from the binding's
    bind-time hints, whatever the inputs of the call that generates the code:
    ``bound_value`` is that value (None when the hints do not give it)."""

    def bound_value(self, env: CompileEnvironment) -> Hashable: ...


def _hint_keyed(
    extractor: Callable[[Sequence[object]], Hashable],
) -> HintKeyedExtractor | None:
    """``extractor`` as a ``HintKeyedExtractor``, where it is one."""
    if isinstance(extractor, PreparedMetadataSpecializationExtractor):
        extractor = extractor.extractor
    return extractor if isinstance(extractor, HintKeyedExtractor) else None


def _hint_keyed_value(
    bound: BoundKernel, extractor: Callable[[Sequence[object]], Hashable]
) -> Hashable:
    """The value of ``extractor`` that the code of ``bound`` was generated
    for, where the extractor knows it (``HintKeyedExtractor``), else None."""
    hint_keyed = _hint_keyed(extractor)
    return None if hint_keyed is None else hint_keyed.bound_value(bound.env)


def _bound_guarded_input_facts(
    bound: BoundKernel,
    extractors: Sequence[Callable[[Sequence[object]], Hashable]],
) -> tuple[Hashable, ...] | None:
    """Guard-fact results for a cached bound, or None if any is not a guard fact."""
    results: list[Hashable] = []
    for extractor in extractors:
        if not (
            isinstance(extractor, PreparedMetadataSpecializationExtractor)
            and isinstance(fact := extractor.extractor, _GuardedInputFact)
        ):
            return None
        if (result := fact.bound_value(bound.env)) is None:
            return None
        results.append(result)
    return tuple(results)


def _graph_module_key(fn: Kernel, obj: torch.fx.GraphModule) -> Hashable:
    """Generate a specialization key for GraphModule arguments."""
    # Check if already cached
    if obj in _graph_module_hash_cache:
        return _graph_module_hash_cache[obj]

    # Check for unsupported operations
    unsupported_ops = {
        node.op
        for node in itertools.chain(
            obj.graph.find_nodes(op="call_module"),
            obj.graph.find_nodes(op="get_attr"),
        )
    }
    if unsupported_ops:
        raise exc.GraphModuleUnsupportedOps(", ".join(sorted(unsupported_ops)))

    _graph_module_hash_cache[obj] = rv = str(compiled_fx_graph_hash(obj, [], {}, []))
    return rv


_specialization_extractors: dict[
    type[object] | str,
    Callable[[Kernel, object], Hashable],
    # pyrefly: ignore [bad-assignment]
] = {
    # Exact-type dispatch (see ``_specialization_key``): plain tensors and
    # Parameters always have concrete int sizes/strides and take the fast
    # extractor. Subclasses (FakeTensor below, or anything hitting the
    # ``isinstance`` fallback) go through SymInt-safe ``_tensor_key``.
    torch.Tensor: _concrete_tensor_key,
    torch.nn.Parameter: _concrete_tensor_key,
    FakeTensor: _tensor_key,
    # SymInt-safe extractor for torch.Tensor subclasses reached via the
    # isinstance fallback in ``_specialization_key`` (string key so the
    # fallback stays loosely typed, like "namedtuple" / "dataclass").
    "tensor_subclass": _tensor_key,
    torch.dtype: lambda fn, x: x,
    torch.device: lambda fn, x: x,
    int: _number_key,
    float: _number_key,
    bool: _number_key,
    str: lambda fn, x: x,
    list: _sequence_key,
    tuple: _sequence_key,
    # pyrefly: ignore [bad-argument-type]
    dict: lambda fn, x: _mapping_key(fn, x, type(x)),
    "namedtuple": _namedtuple_key,
    # pyrefly: ignore [no-matching-overload, bad-argument-type]
    "dataclass": lambda fn, x: _mapping_key(
        fn,
        # pyrefly: ignore [bad-argument-type]
        {f.name: getattr(x, f.name) for f in dataclasses.fields(x)},
        type(x),
    ),
    types.FunctionType: _function_key,
    types.BuiltinFunctionType: lambda fn, x: x,
    torch.fx.GraphModule: _graph_module_key,
    # pyrefly: ignore [missing-attribute]
    ConstExpr: lambda fn, x: _constexpr_key(x.value),
    type(None): lambda fn, x: None,
}


def maybe_skip_dtype_check_in_meta_registrations() -> contextlib.AbstractContextManager[
    None, None
]:
    # pyrefly: ignore [implicit-import]
    if hasattr(torch.fx.experimental._config, "skip_dtype_check_in_meta_registrations"):
        # pyrefly: ignore [implicit-import, missing-attribute]
        return torch.fx.experimental._config.patch(
            skip_dtype_check_in_meta_registrations=True
        )
    return contextlib.nullcontext()
