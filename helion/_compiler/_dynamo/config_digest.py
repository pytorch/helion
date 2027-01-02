"""A digest of what decides the code of a kernel in a compiled function, beside the
kernel's body: its configs and settings, the variables of the environment that code
generation reads, and Helion's sources.

PyTorch keeps the code of a compiled function on disk, by its graph.  The graph has the
call of a kernel with its spec (``variables.infer_output_spec``), and the spec has this
digest.  Without it the code for

    @helion.kernel(config=helion.Config(block_sizes=[32]))

would run in later processes as well, after a change to ``block_sizes=[64]``.
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from collections.abc import Mapping
import copy
import dataclasses
import enum
import hashlib
import operator
import os
from pathlib import Path
import types
from typing import TYPE_CHECKING
from typing import cast
import uuid
import weakref

import numpy as np
import torch

from ...autotuner.accuracy import keyable_accuracy_check
from ...autotuner.aot_cache import AOT_MODE_ENV
from ...autotuner.aot_cache import AOTAutotuneCache
from ...autotuner.aot_cache import _CapturedHeuristic
from ...autotuner.aot_cache import _MeasurementCallbacks
from ...autotuner.aot_kernel import HeuristicKeyFunction
from ...autotuner.base_cache import helion_key
from ...autotuner.base_cache import should_skip_cache
from ...autotuner.base_search import _autotune_search_acf_cache_policy
from ...autotuner.callbacks import callback_policy
from ...autotuner.callbacks import copy_callback_state
from ...autotuner.callbacks import search_callbacks
from ...runtime.config import Config
from ...runtime.ref_mode import RefMode
from ...runtime.settings import runs_default_search

if TYPE_CHECKING:
    from ...autotuner.aot_cache import _MeasurementSweep
    from ...autotuner.aot_kernel import KeyFunction
    from ...autotuner.callbacks import SearchCallbacks
    from ...runtime.kernel import Kernel

# The digest's place in the spec, and what it starts with where no other process may find
# the code.
CONFIGS_AND_SETTINGS = "_configs_and_settings"
_FOR_ONE_COMPILE = "for one compile: "
# Keep the callback and model snapshots out of FX. Like the kernel itself
# they are needed for a delayed lowering, including a backward graph.
_SELECTION = "selection: "
_OPAQUE_SEARCH = _FOR_ONE_COMPILE + "opaque search: "
_selections: weakref.WeakKeyDictionary[Kernel, dict[str, _CapturedSelection]] = (
    weakref.WeakKeyDictionary()
)
# What stands in it for a value of a setting that is not known here.
_UNKNOWN = "there is one"
# The settings that are not in it: the seed is another one in every process, the next
# three say how a search compiles and measures, and the others only log or print.
_SETTINGS_LEFT_OUT = frozenset(
    {
        "autotune_random_seed",
        "autotune_precompile",
        "autotune_compile_timeout",
        "autotune_benchmark_subprocess",
        "autotune_log",
        "autotune_log_details",
        "autotune_log_level",
        "autotune_log_search_space",
        "autotune_log_search_space_path",
        "autotune_log_search_space_verbose",
        "autotune_progress_bar",
        "ignore_warnings",
        "print_output_code",
        "print_repro",
    }
)
# What the variables of the environment start with that are in it.  The others are
# settings, or guard, measure or log a search, or say where its results are.
_CODEGEN_VARIABLES = (
    "HELION_AOT_",
    "HELION_AUTOTUNER",
    "HELION_CUTE_",
    "HELION_DISABLE_",
    "HELION_FUSER_",
    "HELION_HEURISTIC_",
    "HELION_LOAD_PIPELINE_",
    "HELION_ONLINE_TO_3PASS_",
    "HELION_SKIP_CACHE",
    "HELION_TOPK_",
)
# Those of them that only log, or that are accepted without an effect.
_VARIABLES_LEFT_OUT = frozenset(
    {
        "HELION_AOT_VERBOSE",
        "HELION_AUTOTUNER_TRITON_FAILURE_DUMP_DIR",
        "HELION_CUTE_LAUNCH_SHAPE_LOG",
        "HELION_DISABLE_MERGE_VLOOPS",
    }
)


class _MeasurementDigest(str):
    """An FX string constant with the sweep of this particular capture.

    Two sweeps can reach the same callback state. The string value keys
    the shared snapshot and the graph. Only lowering needs the sweep.
    """

    __slots__ = ("sweep",)

    sweep: _MeasurementSweep

    def __deepcopy__(self, memo: dict[int, object]) -> _MeasurementDigest:
        # Copies of a graph must still see the first cache freeze the sweep.
        return self


class _NotDescribed(Exception):
    """``_described`` does not know a value."""


def _captures_heuristic(kernel: Kernel) -> bool:
    if kernel.configs or kernel.settings.force_autotune:
        return False
    tuner = kernel.settings.autotuner_fn
    if runs_default_search(tuner):
        return kernel.settings.autotune_cache == "AOTAutotuneCache"
    # AOTAutotuneCache[Search] selects its own cache.
    cache = (
        getattr(tuner, "_helion_cache_cls", None)
        if type(tuner) is types.FunctionType
        else None
    )
    return isinstance(cache, type) and issubclass(cache, AOTAutotuneCache)


@dataclasses.dataclass(frozen=True)
class _CapturedSelection:
    heuristic: _CapturedHeuristic | None
    key: KeyFunction | None
    callbacks: SearchCallbacks | None
    callback_digest: str | None = None
    measurement_sweep: _MeasurementSweep | None = None

    def for_lowering(self, kernel: Kernel) -> Kernel:
        """Keep writes to unchanged callbacks visible to the application.

        If their inputs changed since capture, a search must still see the
        state in the graph key. Give it a private copy of that state.
        """
        if self.key is None and self.callbacks is None:
            return kernel
        private = copy.copy(kernel)
        if self.callbacks is not None:
            private.settings = kernel.settings.copy()
        self.refresh_callbacks(private)
        return private

    def refresh_callbacks(self, private: Kernel) -> None:
        """Recheck shared inputs both at binding and just before selection."""
        if self.key is not None:
            key = private._key_fn
            current = key.user_key if isinstance(key, HeuristicKeyFunction) else key
            if (
                current is None
                or callback_policy(current, warn=False)[0] != self.callback_digest
            ):
                pinned = copy_callback_state(self.key)
                if isinstance(key, HeuristicKeyFunction):
                    key = copy.copy(key)
                    key.user_key = pinned
                    private._key_fn = key
                    if getattr(private, "_aot_user_key", None) is not None:
                        vars(private)["_aot_user_key"] = pinned
                else:
                    private._key_fn = pinned
        if self.callbacks is not None:
            settings = private.settings
            callbacks = search_callbacks(settings)
            sweep = self.measurement_sweep
            # A replacement with identical state belongs to another sweep.
            # Lowering the old graph must not advance the new callbacks.
            if (
                self.callback_digest is None
                or (
                    sweep is not None
                    and _MeasurementCallbacks.sweep_for(private, callbacks) is not sweep
                )
                or callback_policy(callbacks, warn=False)[0] != self.callback_digest
            ):
                settings.autotune_config_filter, settings.autotune_benchmark_fn = (
                    copy_callback_state(self.callbacks)
                )
            if sweep is not None:
                # A pinned copy is still part of the captured sweep, even
                # if the application has since installed another callback.
                private._aot_measurement_callbacks = _MeasurementCallbacks(
                    search_callbacks(settings), sweep
                )


def _constant_selector(source: bytes) -> bool:
    """Only drop the directory inputs if the model cannot consult them.

    A helper called from a selector may read the deployment settings
    indirectly. Even the top level of the file runs at import time.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return all(
        isinstance(
            node,
            (
                ast.Module,
                ast.FunctionDef,
                ast.arguments,
                ast.arg,
                ast.Return,
                ast.Constant,
                ast.List,
                ast.Tuple,
                ast.Dict,
                ast.Load,
                ast.Pass,
            ),
        )
        for node in ast.walk(tree)
    )


def captured_selection(
    kernel: Kernel, output_spec: dict[str, object]
) -> _CapturedSelection | None:
    digest = output_spec.get(CONFIGS_AND_SETTINGS)
    if not isinstance(digest, str):
        return None
    if digest.startswith(_OPAQUE_SEARCH):
        return _CapturedSelection(None, None, None)
    if digest.removeprefix(_FOR_ONE_COMPILE).startswith(_SELECTION):
        selection = _selections[kernel][digest]
        # FX must carry the original constant through lowering. Rebuilding
        # it from its string value would lose the capture's sweep whenever
        # two equal graphs are pending in different sweeps.
        if isinstance(digest, _MeasurementDigest):
            return dataclasses.replace(selection, measurement_sweep=digest.sweep)
        return selection
    # The graph was captured without a search callback. A binding from
    # before its removal, or a callback installed since, cannot answer it.
    if (
        not digest.startswith(_FOR_ONE_COMPILE)
        and kernel._fixed_config_kind() is None
        and (
            kernel._has_callback_selection
            or any(fn is not None for fn in search_callbacks(kernel.settings))
        )
    ):
        return _CapturedSelection(None, None, (None, None))
    return None


def configs_and_settings(kernel: Kernel, args: tuple[object, ...] = ()) -> str:
    """The digest of ``kernel`` for a call that is captured now.

    A process that cannot search (HELION_DISALLOW_AUTOTUNING) needs to find
    the code of an earlier one. Key a search by its filter and timer together,
    an AOT selection by its model and user key. Other unknown settings count
    only by presence (KNOWN_GAPS.md, caches-miss-an-edited-function-of-the-settings).
    """
    if kernel._has_a_set_config():
        # A binding may hold an explicit choice of the application.
        return _FOR_ONE_COMPILE + uuid.uuid4().hex
    is_fixed = kernel._fixed_config_kind() is not None

    def setting(name: str) -> object:
        value = getattr(kernel.settings, name)
        if callable(value):
            if is_fixed or name in ("autotune_config_filter", "autotune_benchmark_fn"):
                return None
            return _UNKNOWN
        try:
            return _described(value, unknown=_UNKNOWN)
        except RecursionError:
            return _UNKNOWN

    names = [field.name for field in dataclasses.fields(kernel.settings)]
    check = None if is_fixed else keyable_accuracy_check(kernel.settings)
    policy = kernel.cute_structural_policy
    once = False
    try:
        configs = _described(kernel.configs)
    except (_NotDescribed, RecursionError):
        once = True
        configs = None
    settings = {name: setting(name) for name in names if name not in _SETTINGS_LEFT_OUT}
    parts = [
        helion_key(),
        configs,
        None if policy is None else policy.identity(),
        settings,
        None if check is None else check.cache_policy(),
        # An AOT kernel's own config compiles in another way under the default search
        # (``ConfigSpec.unversioned_aot_bundle``).
        runs_default_search(kernel.settings.autotuner_fn),
        [*_autotune_search_acf_cache_policy(kernel.settings.autotune_search_acf)],
    ]
    captured = None
    if not is_fixed and _captures_heuristic(kernel) and not should_skip_cache():
        try:
            captured = _CapturedHeuristic.capture(kernel, args)
        except (OSError, RuntimeError, AssertionError):
            # A fake device can have no hardware here, or a plain selector
            # may need to apply its usual fallback for an unreadable file.
            once = True

    left_out = _VARIABLES_LEFT_OUT
    selection = None
    sweep = None
    if captured is not None:
        key = kernel._key_fn
        # An aot_kernel passes the flattened user key to its selector.
        # A plain kernel with the same key passes its original args.
        user_key = getattr(kernel, "_aot_user_key", None)
        if isinstance(key, HeuristicKeyFunction):
            key = key.user_key
        pinned = None
        key_digest = None
        if user_key is not None and user_key is not key:
            once = True
        elif key is not None:
            key_digest, snapshot = callback_policy(key, capture=True)
            if key_digest is None:
                once = True
            else:
                pinned = snapshot
        model = captured.model
        parts.append(
            (
                kernel.name,
                captured.mode,
                user_key is not None,
                key_digest,
                None if model is None else hashlib.sha256(model[1]).hexdigest(),
            )
        )
        if captured.mode == "compile":
            # A standalone export writes to a particular directory.
            parts.append(
                (
                    str(captured.data_dir),
                    str(Path(kernel.__code__.co_filename).resolve()),
                    None if model is None else str(model[0]),
                )
            )
        else:
            # Both installed and fallback models can move between machines.
            # A hand-written selector can explicitly consult its location.
            if model is not None and any(
                name in model[1]
                for name in (
                    b"__file__",
                    b"__name__",
                    b"__spec__",
                    b"__loader__",
                    b"__cached__",
                )
            ):
                parts.append(str(model[0]))
            # A key can reach the environment through an imported helper.
            if key is None and (model is None or _constant_selector(model[1])):
                left_out = left_out.union(
                    ("HELION_AOT_DATA_DIR", "HELION_HEURISTIC_DIR", "HELION_AOT_MODE")
                )
        selection = _CapturedSelection(captured, pinned, None, key_digest)
    elif not is_fixed:
        callbacks = search_callbacks(kernel.settings)
        if os.environ.get(AOT_MODE_ENV, "").lower() in ("collect", "measure"):
            sweep = _MeasurementCallbacks.sweep_for(kernel, callbacks)
        if any(fn is not None for fn in callbacks):
            digest, functions = callback_policy(callbacks, capture=True)
            if digest is None:
                return _OPAQUE_SEARCH + uuid.uuid4().hex
            parts.append(digest)
            selection = _CapturedSelection(None, None, functions, digest)
    parts.append(
        sorted(
            (name, value)
            for name, value in os.environ.items()
            if name.startswith(_CODEGEN_VARIABLES) and name not in left_out
        )
    )
    digest = (
        uuid.uuid4().hex if once else hashlib.sha256(repr(parts).encode()).hexdigest()
    )
    if selection is not None:
        digest = _SELECTION + digest
    if once:
        digest = _FOR_ONE_COMPILE + digest
    if selection is not None:
        _selections.setdefault(kernel, {}).setdefault(digest, selection)
        if sweep is not None:
            measured = _MeasurementDigest(digest)
            measured.sweep = sweep
            return measured
    return digest


def is_for_one_compile(output_spec: dict[str, object]) -> bool:
    """Whether no other process finds the code of the call with ``output_spec``."""
    digest = str(output_spec.get(CONFIGS_AND_SETTINGS))
    return digest.startswith(_FOR_ONE_COMPILE)


def _described(value: object, unknown: object = None) -> object:
    """``value`` as plain data, alike in every process and other data for another value.

    Part of a config, it has to be of a type that is known here, or this raises
    ``_NotDescribed``: a filter gets the config as it is, and can read more of a list of
    the user's own class than its items.  Part of a setting (``unknown`` is given), it may
    be of a subclass as well, which Helion reads as the base class, and a value of any
    other type is ``unknown``."""
    kind = type(value)
    name = f"{kind.__module__}.{kind.__qualname__}"
    # Helion reads a number by its __index__: the user's own, but in an int.
    reads_index = hasattr(kind, "__index__") and not issubclass(kind, int)

    def is_a(*kinds: type) -> bool:
        # (By its type: isinstance() believes what an object says of itself.)
        return kind in kinds or (
            unknown is not None and not reads_index and issubclass(kind, kinds)
        )

    if kind in (types.NoneType, bool, int, str, torch.dtype):
        return value
    if is_a(float) or (
        issubclass(kind, (np.number, np.bool_, np.character))
        and kind.__module__ == "numpy"
    ):
        # By its bits: one NaN prints as another.
        array = np.asarray(value)
        return name, str(array.dtype), array.tobytes()
    if (
        issubclass(kind, enum.Enum)
        and issubclass(kind, (int, str, RefMode))
        and not reads_index
    ):
        member = cast("enum.Enum", value)
        return f"{name}.{member.name}", _described(member.value, unknown)
    if kind is Config:
        # In any order of its options.
        options = cast("Config", value).config.items()
        options = sorted(options, key=operator.itemgetter(0))
        return name, [(option, _described(v, unknown)) for option, v in options]
    if is_a(str):
        return name, str.__str__(cast("str", value))
    if is_a(int):
        return name, int.__index__(cast("int", value))
    if is_a(list, tuple, torch.Size):
        items = cast("list[object]", value)
        return name, [_described(item, unknown) for item in items]
    if is_a(dict, OrderedDict, Mapping):
        pairs = dict(cast("Mapping[object, object]", value)).items()
        return name, [
            (_described(k, unknown), _described(v, unknown)) for k, v in pairs
        ]
    if unknown is None:
        raise _NotDescribed
    return unknown
