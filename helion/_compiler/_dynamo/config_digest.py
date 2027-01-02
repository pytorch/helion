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

from collections import OrderedDict
from collections.abc import Mapping
import dataclasses
import enum
import hashlib
import operator
import os
import types
from typing import TYPE_CHECKING
from typing import cast
import uuid

import numpy as np
import torch

from ...autotuner.accuracy import keyable_accuracy_check
from ...autotuner.base_cache import helion_key
from ...autotuner.base_search import _autotune_search_acf_cache_policy
from ...runtime.config import Config
from ...runtime.ref_mode import RefMode
from ...runtime.settings import runs_default_search

if TYPE_CHECKING:
    from ...runtime.kernel import Kernel

# The digest's place in the spec, and what it starts with where no other process may find
# the code.
CONFIGS_AND_SETTINGS = "_configs_and_settings"
_FOR_ONE_COMPILE = "for one compile: "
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


class _NotDescribed(Exception):
    """``_described`` does not know a value."""


def configs_and_settings(kernel: Kernel) -> str:
    """The digest of ``kernel`` for a call that is captured now.

    What a search finds is not in it: the next process would not find the code of this
    one.  Of a value among the settings that ``_described`` does not know, such as a
    function, it has only that there is one, as nothing tells whether it has changed
    (KNOWN_GAPS.md, caches-miss-an-edited-function-of-the-settings).  Not a digest of its
    own: a process that may not search (HELION_DISALLOW_AUTOTUNING) has to find the code
    of an earlier one.

    In two cases it is another digest each time, so that every process compiles what calls
    the kernel:

    - The application has set another config than the kernel's own.  Whether the compiled
      function runs that one depends on the binding that the lowering finds.
    - ``_described`` does not know an option of one of the kernel's configs."""
    is_fixed = kernel._fixed_config_kind() is not None

    def setting(name: str) -> object:
        value = getattr(kernel.settings, name)
        # Nothing calls the functions of a kernel with a fixed config.
        if callable(value):
            return None if is_fixed else _UNKNOWN
        try:
            return _described(value, unknown=_UNKNOWN)
        except RecursionError:
            return _UNKNOWN

    names = [field.name for field in dataclasses.fields(kernel.settings)]
    check = None if is_fixed else keyable_accuracy_check(kernel.settings)
    policy = kernel.cute_structural_policy
    try:
        configs = _described(kernel.configs)
    except (_NotDescribed, RecursionError):
        configs = None
    if configs is None or kernel._has_a_set_config():
        return _FOR_ONE_COMPILE + uuid.uuid4().hex
    parts = [
        helion_key(),
        configs,
        None if policy is None else policy.identity(),
        {name: setting(name) for name in names if name not in _SETTINGS_LEFT_OUT},
        None if check is None else check.cache_policy(),
        # An AOT kernel's own config compiles in another way under the default search
        # (``ConfigSpec.unversioned_aot_bundle``).
        runs_default_search(kernel.settings.autotuner_fn),
        [*_autotune_search_acf_cache_policy(kernel.settings.autotune_search_acf)],
        sorted(
            (name, value)
            for name, value in os.environ.items()
            if name.startswith(_CODEGEN_VARIABLES) and name not in _VARIABLES_LEFT_OUT
        ),
    ]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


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
