from __future__ import annotations

import contextlib
import dataclasses
import errno
import functools
import gc
from itertools import count
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import re
import signal
import subprocess
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import weakref

import pytest
import torch
from torch.utils._pytree import _deregister_pytree_node
from torch.utils._pytree import register_dataclass
from torch.utils._pytree import register_pytree_node

import helion
from helion._compiler.backend_registry import get_backend
from helion._process_state import temporary_cache_directory
from helion._process_state import variable_here
from helion._testing import pairwise
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner import AccuracyCheck
from helion.autotuner import benchmark_job
from helion.autotuner import benchmark_provider as benchmark_provider_module
from helion.autotuner import config_generation
from helion.autotuner.accuracy import Range
from helion.autotuner.accuracy import RoundoffLimits
from helion.autotuner.accuracy import TimeLimit
from helion.autotuner.accuracy import _chunked_assert_close
from helion.autotuner.accuracy import assert_close
from helion.autotuner.accuracy import entirely_nan
from helion.autotuner.accuracy import float_distance
from helion.autotuner.accuracy import in_float64
from helion.autotuner.accuracy import relative_l2_disagreement
from helion.autotuner.accuracy import roundoff_limits
from helion.autotuner.accuracy import same_values
from helion.autotuner.accuracy import shake
from helion.autotuner.accuracy import step_toward_zero
from helion.autotuner.accuracy import widened
from helion.autotuner.benchmark_prelude import PreludeRefused
from helion.autotuner.benchmark_provider import _MAX_REFERENCE_BASELINE_ATTEMPTS
from helion.autotuner.benchmark_provider import _MAX_SAMPLED_BASELINE_ATTEMPTS
from helion.autotuner.benchmark_provider import _MAX_SAMPLED_BASELINE_DRAWS
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import _BaselineAttemptFailure
from helion.autotuner.compiler_coverage import CompilerCoverageGroup
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.handoff_evaluation import _assert_exact
from helion.autotuner.logger import HINT_BUCKET_REFUSAL
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.precompile_future import PrecompileFuture
from helion.autotuner.precompile_future import RemoteError
from helion.autotuner.precompile_future import SerializedCompiledFunction
from helion.autotuner.precompile_future import _PrecompileWorkerUnkillable
from helion.autotuner.precompile_future import _run_kernel_in_subprocess_spawn
from helion.autotuner.process_utils import SupervisedWorker
import helion.language as hl
from helion.runtime.precompile_shim import already_compiled
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_backend
from helion.runtime.triton.launcher import HIP_DISPATCH_REFUSED

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

# The modes of a config that ``_Spec.normalized_config`` cannot normalize, and
# what each raises.  The first five are the errors that
# ``ConfigGeneration.transfer_seed`` takes for a seed the spec cannot hold: a
# spec refuses a config with ``InvalidConfig``; a fragment that cannot read a
# value raises its own error.  The last is none of those: a filter can write a
# value that raises any error (a spec divides by the threads of a ``num_warps``
# of zero).
_NORMALIZATION_ERRORS: dict[str, type[Exception]] = {
    "malformed": helion.exc.InvalidConfig,
    "unreadable-type": TypeError,
    "unreadable-value": ValueError,
    "unreadable-key": KeyError,
    "unreadable-form": AssertionError,
    "divides-by-zero": ZeroDivisionError,
}


class _Spec:
    """A config spec whose execution default may be promoted beyond the
    autotuning reference config."""

    def __init__(self, reference: dict[str, Any], execution: dict[str, Any]) -> None:
        self._reference = reference
        self._execution = execution
        self.backend = SimpleNamespace(
            classify_autotune_exception=lambda error: "skip",
            autotune_config_is_viable=lambda spec, config: (
                config.config.get("mode") != "unviable"
            ),
        )
        # The keys that the compile drops from a config (``normalized_config``).
        self.dropped_keys: frozenset[str] = frozenset()

    def create_config_generation(self, **options: object) -> Any:
        # As a real spec: from the class the tests patch.
        return config_generation.ConfigGeneration(
            self,  # pyrefly: ignore[bad-argument-type]
            **options,  # pyrefly: ignore[bad-argument-type]
        )

    def normalized_config(self, config: helion.Config) -> helion.Config:
        # As a real spec: the copy that the compile takes before any render.
        error = _NORMALIZATION_ERRORS.get(config.config.get("mode"))
        if error is not None:
            raise error(f"{config.config} cannot be normalized")
        return helion.Config(
            **{
                key: value
                for key, value in config.config.items()
                if key not in self.dropped_keys
            }
        )

    def autotune_reference_config(self) -> helion.Config:
        return helion.Config(**self._reference)

    def default_config(self) -> helion.Config:
        return helion.Config(**self._execution)

    def shrink_block_sizes_once(self, config: helion.Config) -> helion.Config | None:
        sizes = list(config.config["block_sizes"])
        if max(sizes) <= 1:
            return None
        sizes[sizes.index(max(sizes))] //= 2
        return helion.Config(**dict(config.config, block_sizes=sizes))

    def halve_block_sizes(self, config: helion.Config) -> helion.Config | None:
        sizes = config.config["block_sizes"]
        if max(sizes) <= 1:
            return None
        halved = [max(size // 2, 1) for size in sizes]
        return helion.Config(**dict(config.config, block_sizes=halved))


def _cannot_launch(config: helion.Config) -> None:
    raise RuntimeError(f"{config.config} cannot run")


def _provider(
    spec: _Spec, runs: Any, value: Any = None, compiles: Any = None
) -> tuple[LocalBenchmarkProvider, list[helion.Config], list[str]]:
    """A provider around ``spec``; a compiled config runs ``runs(config)``:
    True adds one to the input (``value(config)`` when given); False fails
    in the launch, the call of the compiled function's ``_launcher`` (a
    config the device rejects); an error it returns is raised by the
    compiled function itself, as a statement of host code raises.  A
    config ``compiles(config)`` refuses raises ``InvalidConfig`` at compile
    time, as the backends do."""
    compiled: list[helion.Config] = []
    warnings: list[str] = []

    def compile_config(config: helion.Config, allow_print: bool = False) -> object:
        compiled.append(config)
        if compiles is not None and not compiles(config):
            raise helion.exc.InvalidConfig(
                f"{config.config} is refused at compile time"
            )

        def run(x: torch.Tensor, *, _launcher: Any = _cannot_launch) -> torch.Tensor:
            ran = runs(config)
            if isinstance(ran, Exception):
                raise ran
            if not ran:
                _launcher(config)
            return x + (1 if value is None else value(config))

        return run

    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        compile_config=compile_config,
        host_function=SimpleNamespace(rng_seed_slot_count=0),
        takes_other_floats=True,
        # The baseline runs poison the device's cached memory first (CUDA only).
        env=SimpleNamespace(process_group_name=None, device=torch.device("cpu")),
        format_kernel_decorator=lambda config, settings: f"@helion.kernel({config})",
        maybe_log_repro=lambda *args, **kwargs: None,
        written_arg_indices=lambda args: frozenset(),
        possibly_written_arg_indices=lambda args: frozenset(),
    )
    provider.config_spec = spec  # pyrefly: ignore[bad-assignment]
    # The baseline runs poison the device's cached memory when the accuracy
    # check is on; the fake provider's kernels are plain Python, compiled
    # in-process only (no precompile pool, see _pool_provider).
    provider.settings = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        autotune_accuracy_check=False,
        autotune_precompile=None,
        # (what the sampled baseline's generation and filter read)
        autotune_config_overrides={},
        autotune_search_acf=[],
        disable_autotuner_heuristics=False,
        autotune_config_filter=None,
        # (what tells rounding errors from a wrong config)
        autotune_baseline_accuracy_check_fn=None,
        autotune_baseline_atol=None,
        autotune_baseline_rtol=None,
    )
    provider.args = (torch.zeros(4),)
    provider.log = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        warning=warnings.append,
        error=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
    )
    return provider, compiled, warnings


@pytest.mark.parametrize("alias", [False, True])
def test_baseline_backs_off_before_launching_an_earlier_fault(alias: bool) -> None:
    reference = {"block_sizes": [64]}
    spec = _Spec(reference, reference)
    ran = []
    provider, compiled, _warnings = _provider(
        spec, lambda config: ran.append(config) or True
    )
    faults = benchmark_provider_module._FaultedKernels()
    if alias:
        faults.sources.add("fault")
        spec.backend.generated_source_hash = lambda _fn: (
            "fault" if compiled[-1].block_sizes == [64] else "other"
        )
    else:
        faults.configs.add(helion.Config(**reference))
    provider._faulted = faults.next_stage()
    output, _args = provider._compute_reference_baseline()
    assert torch.equal(output, torch.ones(4))
    assert [c.block_sizes for c in ran] == [[32]]
    assert [c.block_sizes for c in compiled] == ([[64], [32]] if alias else [[32]])


def test_the_execution_default_produces_the_baseline_when_promoted() -> None:
    # The fast candidates share the promoted default's arithmetic: its output
    # is the baseline, once the conservative reference (run second) agrees.
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, warnings = _provider(
        spec, lambda config: True, lambda c: 1.0 if c.config["mode"] == "simt" else 1.01
    )
    # (So are the arguments that its host code wrote. The reference writes none.)
    compile_config = provider.kernel.compile_config

    def writes(config: helion.Config, **options: Any) -> Any:
        run = compile_config(config, **options)
        if config.config["mode"] == "simt":
            return run
        return lambda x, **launcher: run(x.add_(0), **launcher)

    provider.kernel.compile_config = writes
    output, args = provider._compute_reference_baseline()
    assert [c.config["mode"] for c in compiled] == ["mma", "simt"]
    assert torch.equal(output, torch.full((4,), 1.01)) and not warnings
    assert args[0] is not provider.args[0]
    assert provider._host_writes == {0}


def test_a_promoted_default_disagreeing_with_the_reference_is_refused() -> None:
    # The accuracy check judges every candidate against the baseline; a
    # promoted default whose lowering is wrong would reject the right
    # candidates and keep the wrong ones, so the search is refused, naming
    # both configs (full_gla's dqkg at 9534981b9: the tcgen05 default
    # dropped dk's intra-chunk dot and a wrong winner shipped).
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda config: True, lambda c: 1.0 if c.config["mode"] == "simt" else 2.0
    )
    try:
        provider._compute_reference_baseline()
    except helion.exc.AutotuneError as error:
        message = str(error)
    else:
        raise AssertionError("the disagreement was not refused")
    assert [c.config["mode"] for c in compiled] == ["mma", "simt"]
    assert "disagree on the kernel's outputs" in message
    assert "relative L2 difference 5.000e-01" in message
    assert "Execution default: @helion.kernel(" in message
    assert "Autotuning reference config: @helion.kernel(" in message
    assert "mode='mma'" in message and "mode='simt'" in message
    # The remedy that works: this comparison runs with the accuracy check off too.
    assert "autotune_baseline_fn" in message
    assert "HELION_AUTOTUNE_ACCURACY_CHECK" not in message


def _sum_in_order(rows: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    total = torch.zeros_like(rows[:, 0])
    for column in rows[:, order].unbind(1):
        total = total + column
    return total


def _sum_of_centered(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    # Rounding errors alone, about 1e-6: the order of the additions decides them.
    return _sum_in_order(x - x.mean(-1, True), order)


def _rounding_provider(
    first: Any, second: Any, args: tuple[Any, ...], eager: Any = None
) -> tuple[LocalBenchmarkProvider, list[helion.Config]]:
    """A provider whose execution default runs ``first`` and whose reference config runs
    ``second`` on ``args``, for a kernel whose own Python is ``eager`` (``first``)."""
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, _warnings = _provider(spec, lambda config: True)

    def compile_config(config: helion.Config, allow_print: bool = False) -> object:
        compiled.append(config)
        return first if config.config["mode"] == "mma" else second

    provider.kernel.compile_config = compile_config  # pyrefly: ignore[bad-assignment]
    provider.kernel.run_ref_beside_config = (  # pyrefly: ignore[bad-assignment]
        lambda args, config: (eager or first)(*args)
    )
    provider.args = args
    return provider, compiled


_FORWARD = torch.arange(64)


def _centered_rows(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(256, 64, generator=generator).to(dtype)


def _lost(x: torch.Tensor, scale: float) -> torch.Tensor:
    """The sum in another order, less a part of its third term."""
    return _sum_of_centered(x, _FORWARD.flip(0)) - scale * x[:, 3].float()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_two_configs_may_differ_by_rounding_errors(dtype: torch.dtype) -> None:
    rows = _centered_rows(dtype)
    first = _sum_of_centered(rows.float(), _FORWARD)
    second = _sum_of_centered(rows.float(), _FORWARD.flip(0))
    assert first.abs().max() < 1e-4
    assert relative_l2_disagreement(first, second, 0.05) is not None

    provider, compiled = _rounding_provider(
        lambda x: _sum_of_centered(x.float(), _FORWARD),
        lambda x: _sum_of_centered(x.float(), _FORWARD.flip(0)),
        (rows,),
    )
    output, args = provider._compute_reference_baseline()
    # The first run's output, on the inputs as they are.
    assert torch.equal(output, first)
    assert torch.equal(args[0], rows)
    assert provider._last_baseline_config == provider.config_spec.default_config()
    modes = [config.config["mode"] for config in compiled]
    # Of each config: the same inputs and four steps.
    assert modes == ["mma", "simt", *["mma"] * 5, *["simt"] * 5]


def _refuses(
    right: Any, wrong: Any, *args: Any, default_is_wrong: bool = False
) -> list[helion.Config]:
    """The configs that a search of the kernel ``right`` ran before it was refused, where
    one of its configs gives ``wrong``."""
    pair = (wrong, right) if default_is_wrong else (right, wrong)
    provider, compiled = _rounding_provider(*pair, args, eager=right)
    with pytest.raises(helion.exc.AutotuneError, match="disagree on the kernel's"):
        provider._compute_reference_baseline()
    return compiled


def _forward(x: torch.Tensor) -> torch.Tensor:
    return _sum_of_centered(x.float(), _FORWARD)


@pytest.mark.parametrize("scale", [1.0, 1e-3])
@pytest.mark.parametrize("default_is_wrong", [False, True])
def test_a_wrong_sum_is_no_rounding_error(scale: float, default_is_wrong: bool) -> None:
    # Also not where the check of the candidates lets it pass: a thousandth of one term
    # is below its 1e-2.
    wrong = functools.partial(_lost, scale=scale)
    _refuses(_forward, wrong, _centered_rows(), default_is_wrong=default_is_wrong)


def test_rounding_errors_that_no_candidate_could_match_keep_the_limit() -> None:
    # They are about 0.1, and a candidate may be 1e-2 away from the reference.
    rows = _centered_rows() * 1e6
    assert _forward(rows).abs().max() > 0.02
    _refuses(_forward, lambda x: _sum_of_centered(x, _FORWARD.flip(0)), rows)


def test_two_wrong_sums_are_no_rounding_errors() -> None:
    # Each has the errors of numbers that are 100 times as large.
    provider, _compiled = _rounding_provider(
        lambda x: _forward(x * 100),
        lambda x: _forward(x * -100.1),
        (_centered_rows(),),
        _forward,
    )
    with pytest.raises(helion.exc.AutotuneError, match="disagree on the kernel's"):
        provider._compute_reference_baseline()


@pytest.mark.parametrize("default_is_wrong", [False, True])
def test_one_wrong_row_is_no_rounding_error(default_is_wrong: bool) -> None:
    # Among 65,536 rows its error is less than the norm of the others' errors.
    rows = _centered_rows().repeat(256, 1)

    def wrong(x: torch.Tensor) -> torch.Tensor:
        total = _sum_of_centered(x, _FORWARD.flip(0))
        total[17] += 2e-4
        return total

    _refuses(_forward, wrong, rows, default_is_wrong=default_is_wrong)


@pytest.mark.parametrize("default_is_wrong", [False, True])
def test_a_small_error_in_every_row_is_no_rounding_error(
    default_is_wrong: bool,
) -> None:
    # Eight times the errors of the right sum are less than its largest one tells.
    rows = _centered_rows().repeat(256, 1)
    error = 8 * float(_sum_of_centered(rows, _FORWARD).square().mean().sqrt())
    _refuses(
        _forward,
        lambda x: _sum_of_centered(x, _FORWARD.flip(0)) + error,
        rows,
        default_is_wrong=default_is_wrong,
    )


@pytest.mark.parametrize(("value", "larger"), [(0.3, 1.0), (0.1, 3.0)])
def test_a_value_as_small_as_the_rounding_errors_keeps_its_limit(
    value: float, larger: float
) -> None:
    rows = _centered_rows().repeat(16, 1)
    value *= float(_forward(rows).square().mean().sqrt())

    def fn(x: torch.Tensor, order: torch.Tensor = _FORWARD) -> torch.Tensor:
        return _sum_of_centered(x, order) + value

    # The one config loses it, and may have larger errors.
    _refuses(fn, lambda x: _sum_of_centered(x * larger, _FORWARD.flip(0)), rows)


def test_a_sum_in_a_small_type_is_no_rounding_error() -> None:
    def wrong(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        total = torch.zeros_like(x[:, 0]).bfloat16()
        for column in (x - x.mean(-1, True)).unbind(1):
            total = (total + column).bfloat16()
        return total.float()

    _refuses(_forward, wrong, (_centered_rows() * 1e-2).bfloat16())


_VALUES = {
    "a power": lambda x, y: x.abs() ** 16,
    # Exact, and as small as a rounding step of the inputs.
    "a difference": torch.sub,
    # Those that such a step changes completely, for bf16 or at every scale.
    "sin": lambda x, y: torch.sin(200 * x),
    "sin of a logarithm": lambda x, y: torch.sin(1000 * torch.log(x.abs() + 1e-3)),
    "sin of a difference": lambda x, y: torch.sin(1e6 * (x - y)),
    "times the type's epsilon": lambda x, y: (
        torch.sin(1000 * torch.log(x.abs() + 1e-3)) * torch.finfo(x.dtype).eps
    ),
    "beside rounding errors": lambda x, y: (
        torch.sin(300 * x) * (x > 0.05) + x - x.mean(-1, True)
    ),
}


# Each value in both a type where a rounding step of the inputs is as small as the errors
# and one where it is large, and with the wrong config on either side: the two are not
# treated alike.
@pytest.mark.parametrize(
    ("kind", "dtype", "default_is_wrong"),
    pairwise(
        kind=list(_VALUES),
        dtype=[torch.float32, torch.bfloat16],
        default_is_wrong=[False, True],
    ),
)
def test_a_small_value_is_no_rounding_error(
    kind: str, dtype: torch.dtype, default_is_wrong: bool
) -> None:
    x = _centered_rows(dtype)
    y = torch.nextafter(x, torch.zeros_like(x))

    def fn(x: torch.Tensor, y: torch.Tensor, columns: int = 64) -> torch.Tensor:
        return _VALUES[kind](x.float(), y.float())[:, :columns].sum(-1) * 1e-4

    # The one config loses a quarter of each row.
    lossy = functools.partial(fn, columns=48)
    if kind == "a power":
        lossy = lambda x, y: fn(x, y) * 1.06  # noqa: E731
    _refuses(
        fn,
        lossy,
        x * 0.2 if kind == "a power" else x,
        y,
        default_is_wrong=default_is_wrong,
    )


@dataclasses.dataclass
class _Held:
    total: torch.Tensor


def test_a_tensor_that_a_dataclass_holds_keeps_its_limit() -> None:
    def writes(factor: float) -> Any:
        def fn(held: _Held, x: torch.Tensor) -> None:
            held.total.copy_(x[:, 0] * factor)

        return fn

    _refuses(writes(1.0), writes(1.5), _Held(torch.zeros(256)), _centered_rows())


@pytest.mark.parametrize("beside", ["an index", "one output more"])
def test_other_differences_are_no_rounding_errors(beside: str) -> None:
    def fn(x: torch.Tensor, order: torch.Tensor) -> tuple[torch.Tensor, ...]:
        total = _sum_of_centered(x, order)
        if beside == "an index":
            return total, torch.tensor(10**6 + (order is _FORWARD))
        return (total,) if order is _FORWARD else (total, total)

    backward = _FORWARD.flip(0)
    _refuses(lambda x: fn(x, _FORWARD), lambda x: fn(x, backward), _centered_rows())


def _rows_that_cancel() -> torch.Tensor:
    """1,000 rows.  The sums of four of them are rounding errors."""
    # (The bits of randn depend on the CPU.)
    generator = torch.Generator().manual_seed(0)
    rows = torch.randint(-(2**20), 2**20, (1000, 64), generator=generator) / 300_000
    rows[10:14, -1] -= _sum_in_order(rows[10:14], _FORWARD)
    return rows


# What a kernel stores of its sums.
_DECISIONS = {
    "a sign": lambda total: total > 0,
    # (A step of 1/128 changes nearly all of them, by many.)
    "a rounded number": lambda total: (total * 1e5).round().int(),
    # Of 0, -9 and the sum: the second is never the largest.
    "an index": lambda total: torch.stack([total * 0, total * 0 - 9, total]).argmax(0),
}


def _decision(kind: str, backward: bool = False, wrong: str = "") -> Any:
    def fn(x: torch.Tensor) -> torch.Tensor:
        total = _sum_in_order(x, _FORWARD.flip(0) if backward else _FORWARD)
        if wrong == "one sum":
            total[total.argmax()] *= -1
        out = _DECISIONS[kind](total)
        if wrong == "between":
            out[10] = 1
        return out

    return fn


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("kind", list(_DECISIONS))
def test_a_decision_may_differ_by_rounding(kind: str, swap: bool) -> None:
    rows = _rows_that_cancel()
    first, second = (_decision(kind, backward=b) for b in (swap, not swap))
    assert not torch.equal(first(rows), second(rows))
    provider, compiled = _rounding_provider(first, second, (rows,))
    output, args = provider._compute_reference_baseline()
    assert torch.equal(output, first(rows))
    assert torch.equal(args[0], rows)
    # The same inputs for both. Seven more runs of the default, and one of the other.
    modes = [config.config["mode"] for config in compiled]
    assert modes == ["mma", "simt", *["mma"] * 7, "simt"]
    wrong = _decision(kind, backward=not swap, wrong="one sum")
    for default_is_wrong in (False, True):
        _refuses(first, wrong, rows, default_is_wrong=default_is_wrong)
    # Wrong numbers beside it, so small that a candidate may have them.
    _refuses(lambda x: (first(x), x * 1e-4), lambda x: (second(x), x * 1.1e-4), rows)


def test_the_range_of_an_output() -> None:
    def limit(*runs: list[int], dtype: torch.dtype = torch.int8) -> Range | None:
        first, *others = (torch.tensor(run, dtype=dtype) for run in runs)
        found = Range.of(first)
        for run in others:
            found.add(run)
        return found.limit()

    assert limit([1, 2, 3], [1, 2, 3]) is None
    # Either of two values, and any between more.
    found = limit([5, 5, 5, 5], [5, 9, 9, 1], [5, 5, 7, 9], [5, 9, 5, 5])
    assert found is not None
    for value, allowed in {
        5: [1, 1, 1, 1],
        6: [0, 0, 1, 1],
        9: [0, 1, 1, 1],
        1: [0, 0, 0, 1],
        10: [0, 0, 0, 0],
        0: [0, 0, 0, 0],
    }.items():
        assert found.allows(torch.full((4,), value)).tolist() == allowed, value
    # Half of a bool tensor has to be left.
    some, most = [1, 1, 0, 0], [1, 1, 1, 0]
    assert limit([0] * 4, some, dtype=torch.bool) is not None
    assert limit([0] * 4, most, dtype=torch.bool) is None
    assert limit([0] * 4, most) is not None


def test_an_index_is_one_of_two_numbers() -> None:
    wrong = _decision("an index", backward=True, wrong="between")
    _refuses(_decision("an index"), wrong, _rows_that_cancel())


def test_signs_of_rounding_errors_are_no_decision() -> None:
    # Any sign would pass, also that of a wrong sum.
    first, second = (
        lambda x, order=order: _sum_of_centered(x, order) > 0
        for order in (_FORWARD, _FORWARD.flip(0))
    )
    _refuses(first, second, _centered_rows())


@pytest.mark.parametrize("config", ["the default", "the reference"])
def test_a_decision_that_changes_by_itself_has_no_range(config: str) -> None:
    runs = count()

    def races(x: torch.Tensor) -> torch.Tensor:
        # (from the second run on)
        return _decision("a sign")(x) ^ ((torch.arange(1000) == 11) & (next(runs) > 0))

    right, backward = _decision("a sign"), _decision("a sign", backward=True)
    rows = _rows_that_cancel()
    assert right(rows)[11] != backward(rows)[11]
    if config == "the default":
        # (One run tells.)
        assert len(_refuses(races, backward, rows)) == 3
    else:
        _refuses(right, lambda x: backward(x) ^ (right(x) ^ races(x)), rows)


def test_floats_alone_take_no_more_run() -> None:
    # (An index that the kernel only reads stays as it is.)
    args = _centered_rows(), torch.arange(4)
    provider, compiled = _rounding_provider(
        lambda x, index: x, lambda x, index: x, args
    )
    provider.mutated_arg_indices = []
    provider._baseline_output, provider._baseline_post_args = args[0], args
    provider._ranges_from = provider.config_spec.default_config()
    assert not provider._allow_ranges()
    assert not compiled


def test_a_kernel_that_floats_steer_runs_on_no_other_floats() -> None:
    def fn(x: torch.Tensor, bits: torch.Tensor, backward: bool = False) -> torch.Tensor:
        return _decision("a sign", backward)(x)

    rows = _rows_that_cancel()
    for bits, takes, runs in (
        (rows.int(), True, 10),
        (rows.int(), False, 2),
        # (They move with x.)
        (rows.view(torch.int32), True, 2),
    ):
        backward = functools.partial(fn, backward=True)
        provider, compiled = _rounding_provider(fn, backward, (rows, bits))
        provider.kernel.takes_other_floats = takes
        refused = pytest.raises(helion.exc.AutotuneError, match="disagree on the")
        with refused if runs == 2 else contextlib.nullcontext():
            provider._compute_reference_baseline()
        assert len(compiled) == runs


@pytest.mark.parametrize("in_worker", [False, True])
def test_a_candidate_may_differ_by_rounding(
    monkeypatch: pytest.MonkeyPatch, in_worker: bool
) -> None:
    def writes(**how: Any) -> Any:
        def fn(
            x: torch.Tensor, out: torch.Tensor, index: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            out.copy_(_decision("a sign", **how)(x))
            return _decision("a rounded number", **how)(x), x.bfloat16(), x[:, 0] > 0

        return fn

    def arguments() -> tuple[torch.Tensor, ...]:
        out = torch.zeros(1000, dtype=torch.bool)
        return _rows_that_cancel(), out, torch.arange(4)

    provider, _compiled = _rounding_provider(writes(), writes(), arguments())
    provider.settings = Settings(autotune_precompile=None)
    provider._effective_atol = provider._effective_rtol = 0.01
    provider._scale_atol = True
    provider._output_shape_block_indices = ()
    provider._autotune_metrics = Mock()
    baseline, mutated, post_args = provider._compute_baseline()
    provider._baseline_output, provider._baseline_post_args = baseline, post_args
    provider.mutated_arg_indices = mutated
    load = Mock(return_value=post_args)
    monkeypatch.setattr(
        benchmark_provider_module, "_load_uncached_baseline_output", load
    )
    if in_worker:
        # (They are in its file alone.)
        provider._baseline_post_args = None
    assert mutated == [1]

    def run(job: benchmark_job.AccuracyCheckJob, timeout: float) -> Any:
        # (as the worker gets it)
        roundoff = pickle.loads(pickle.dumps(job.roundoff))
        try:
            job._check(output, baseline, roundoff.outputs)
            job._check(args, post_args, roundoff.args)
        except AssertionError:
            return benchmark_job.AccuracyCheckResult(ok=False)
        return benchmark_job.AccuracyCheckResult(ok=True)

    monkeypatch.setattr(benchmark_provider_module, "_serialize_compiled_fn", Mock())
    monkeypatch.setattr(provider, "_subprocess_accuracy_check_enabled", lambda: True)
    monkeypatch.setattr(provider, "_get_benchmark_worker", lambda: Mock(run=run))
    provider._precompile_args_path = provider._precompile_baseline_path = "here"
    provider._precompile_baseline_post_args_path = "here"

    def passes() -> bool:
        if in_worker:
            result = provider._run_subprocess_accuracy_check_job(Mock())
            assert result is not None
            return result.ok
        return provider._validate_against_baseline(helion.Config(), output, args)

    searching = []
    compile_config = provider.kernel.compile_config

    outputs: list[weakref.ref[torch.Tensor]] = []
    left = []

    def counting_compile(config: helion.Config, allow_print: bool) -> object:
        searching.append(benchmark_provider_module._SEARCHING_CANDIDATES.get())

        def run(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            output = compile_config(config, allow_print)(*args)
            outputs.extend(map(weakref.ref, output))
            return output

        return run

    provider.kernel.compile_config = counting_compile
    poison = Mock()
    freed = Mock(
        side_effect=lambda: left.append(sum(ref() is not None for ref in outputs))
    )
    for owner, name, value in (
        (benchmark_provider_module, "poison_cached_device_memory", poison),
        (benchmark_provider_module, "synchronize_device", Mock()),
        (torch.cuda, "empty_cache", freed),
    ):
        monkeypatch.setattr(owner, name, value)

    # The first that fails looks for the ranges, in seven runs.
    for how, ok, runs in (
        ({}, True, 0),
        ({"backward": True}, True, 7),
        ({"backward": True, "wrong": "one sum"}, False, 7),
        ({"backward": True}, True, 7),
    ):
        args = arguments()
        output = writes(**how)(*args)
        assert passes() is ok
        assert poison.call_count == runs
        assert searching == [True] * runs
        # Nothing of these runs is left where their memory is freed.
        assert left == [0] * (runs > 0)
    output = output[0].long(), *output[1:]
    assert not passes()
    roundoff = provider._roundoff
    assert roundoff.outputs is not None and roundoff.outputs[1] == (1, 2**-8)
    # Only what changes has a range.
    assert sorted(roundoff.outputs) == [0, 1]
    assert roundoff.args is not None and [*roundoff.args] == [1]
    if in_worker:
        # (not into the memory of the GPU, which the worker takes)
        load.assert_called_with("here", "cpu")


def test_each_run_on_other_floats_frees_the_clones_of_the_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = {"block_sizes": [8]}
    provider, _, _ = _provider(_Spec(cfg, cfg), lambda config: True)
    record = _Record(_rows_that_cancel())
    record.callback = lambda: record
    provider.args = (record.tensor, record.callback)
    sign = _decision("a sign")
    provider.kernel.compile_config = lambda *args, **kwargs: (
        lambda x, callback: (x, sign(x))
    )
    alive = _clones_alive_at_each_clone(
        monkeypatch,
        lambda: provider._integer_ranges(
            helion.Config(),
            {1: sign(record.tensor)},
            lambda output, args: dict(enumerate(output)),
        ),
    )
    assert alive == [0] * 7


def test_an_output_that_changes_from_run_to_run_is_no_rounding_error() -> None:
    generator = torch.Generator().manual_seed(1)

    def races(x: torch.Tensor) -> torch.Tensor:
        total = _sum_of_centered(x, _FORWARD.flip(0))
        return total + 1e-6 * (torch.rand(total.shape, generator=generator) < 0.01)

    compiled = _refuses(_forward, races, _centered_rows())
    # Told by the first of its runs.
    assert [c.config["mode"] for c in compiled][-2:] == ["mma", "simt"]


def test_an_output_that_a_step_makes_infinite_is_no_rounding_error() -> None:
    rows = _centered_rows()
    rows[:, 0] = 0.7

    def fn(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        total = _sum_of_centered(x, order)
        # (What runs in float64 has no such error.)
        stepped = (x[:, 0] < 0.7) & (total.dtype == torch.float32)
        return total + torch.where(stepped, math.inf, 0.0)

    _refuses(lambda x: fn(x, _FORWARD), lambda x: fn(x, _FORWARD.flip(0)), rows)


@pytest.mark.parametrize(
    ("message", "raised"),
    [
        ("out of memory", helion.exc.AutotuneError),
        # The device may be in a bad state.
        (
            "CUDA error: an illegal instruction was encountered",
            helion.exc.InvalidConfig,
        ),
    ],
)
def test_a_run_that_fails_shows_no_rounding_errors(
    message: str, raised: type[Exception]
) -> None:
    runs: list[torch.Tensor] = []

    def once(x: torch.Tensor) -> torch.Tensor:
        runs.append(x)
        if len(runs) > 1:
            raise RuntimeError(message)
        return _sum_of_centered(x, _FORWARD)

    provider, _compiled = _rounding_provider(
        once,
        lambda x: _sum_of_centered(x, _FORWARD.flip(0)),
        (_centered_rows(),),
        eager=_forward,
    )
    with pytest.raises(raised):
        provider._compute_reference_baseline()
    assert len(runs) == 2


@pytest.mark.parametrize("why", ["ranks", "own check"])
def test_searches_that_do_not_look_for_rounding_errors(why: str) -> None:
    rows = _centered_rows()
    backward = functools.partial(_sum_of_centered, order=_FORWARD.flip(0))
    provider, compiled = _rounding_provider(_forward, backward, (rows,))
    spec = provider.config_spec
    first = spec.default_config(), (_forward(rows), (rows,))
    second = spec.autotune_reference_config(), (backward(rows), (rows,))
    assert provider._differ_by_rounding(first, second)
    compiled.clear()
    if why == "ranks":
        provider.kernel.env.process_group_name = "group"  # pyrefly: ignore[read-only]
    else:
        provider.settings.autotune_baseline_accuracy_check_fn = assert_close
    assert not provider._differ_by_rounding(first, second)
    assert not compiled


def test_products_of_the_inputs_that_cancel_are_rounding_errors() -> None:
    # In fp32 the products round, too: the float64 run has to start at the inputs.
    def fn(x: torch.Tensor, order: torch.Tensor = _FORWARD) -> torch.Tensor:
        return _sum_in_order(x * 3, order) - _sum_in_order(x, order) * 3

    rows = _centered_rows()
    backward = functools.partial(fn, order=_FORWARD.flip(0))
    assert relative_l2_disagreement(fn(rows), backward(rows), 0.05) is not None
    provider, _compiled = _rounding_provider(fn, backward, (rows,))
    output, _args = provider._compute_reference_baseline()
    assert torch.equal(output, fn(rows))


def test_a_kernel_without_an_eager_run_keeps_its_limit() -> None:
    def fails(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    provider, _compiled = _rounding_provider(
        _forward,
        lambda x: _sum_of_centered(x, _FORWARD.flip(0)),
        (_centered_rows(),),
        eager=fails,
    )
    with pytest.raises(helion.exc.AutotuneError, match="disagree on the kernel's"):
        provider._compute_reference_baseline()


def test_an_eager_run_that_takes_too_long_shows_no_rounding_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(benchmark_provider_module, "_EAGER_SECONDS", 0.0)
    _refuses(
        _forward, lambda x: _sum_of_centered(x, _FORWARD.flip(0)), _centered_rows()
    )


@pytest.mark.parametrize("kind", ["integers", "zeros"])
def test_inputs_that_do_not_move_show_no_rounding_errors(kind: str) -> None:
    rows = _centered_rows()
    given = (rows * 100).to(torch.int32) if kind == "integers" else rows * 0

    def fn(x: torch.Tensor, order: torch.Tensor = _FORWARD) -> torch.Tensor:
        # (A constant of the kernel.)
        numbers = rows if torch.empty(1).dtype == torch.float32 else rows.double()
        return _sum_of_centered(numbers, order) + x[:, 0] * 0

    _refuses(fn, functools.partial(fn, order=_FORWARD.flip(0)), given)


def test_rounding_errors_beside_infinities() -> None:
    # Row 5 is NaN in both outputs and in each run on moved inputs, too.
    rows = _centered_rows()
    rows[5, 7], rows[6] = math.inf, 0.0
    provider, _compiled = _rounding_provider(
        lambda x: _sum_of_centered(x, _FORWARD),
        lambda x: _sum_of_centered(x, _FORWARD.flip(0)),
        (rows,),
    )
    output, _args = provider._compute_reference_baseline()
    assert isinstance(output, torch.Tensor)
    assert output[5].isnan() and output[6] == 0


def test_the_distance_of_two_tensors() -> None:
    a = torch.tensor([3.0, 1.0, math.nan, math.inf])
    b = torch.tensor([0.0, 5.0, math.nan, math.inf])
    assert float_distance(a, b) == (5.0, 4.0)
    assert float_distance(a.to(torch.complex64), a + 2j) == (4.0, 2.0)
    assert float_distance(a, a) == (0.0, 0.0)
    assert float_distance(a, a.nan_to_num()) == (math.inf, math.inf)
    assert float_distance(a[3:], -a[3:]) == (math.inf, math.inf)
    # Alone: its finite numbers, of the types of one byte and in float64 as well.
    assert float_distance(torch.tensor([3.0, -4.0, math.nan, math.inf])) == (5.0, 4.0)
    assert float_distance(torch.tensor([3.0, -4.0]).to(torch.float8_e4m3fn))[1] == 4.0
    assert float_distance(torch.tensor([2e-100], dtype=torch.float64))[1] == 2e-100
    # The squares of these are zero in fp32.
    tiny = torch.tensor([3.0, -4.0]) * 2.0**-100
    assert float_distance(tiny) == (5 * 2.0**-100, 4 * 2.0**-100)
    assert float_distance(tiny * 0) == (0.0, 0.0)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_a_step_toward_zero(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(0)
    values = (torch.randn(1000, generator=generator) * 3).to(dtype).repeat(2)
    special = torch.tensor([0, -0.0, math.inf, -math.inf, math.nan, 1, -7], dtype=dtype)
    kept, once = special.clone(), values.clone()
    # What ``expand`` repeats moves once, a transposed view as it lies.
    row, turned = values[:8].clone(), values[:24].view(4, 6).clone()
    step_toward_zero([kept, once, row.expand(5, 8), turned.t()], seed=3)
    assert same_values(kept, special)
    # (None of these is an integer.)
    moved = once != values
    assert 800 < int(moved.sum()) < 1200
    toward = torch.nextafter(values, torch.zeros_like(values))
    assert torch.equal(once, torch.where(moved, toward, values))
    # Equal numbers move alike, wherever they are, and others with another seed.
    assert torch.equal(once[:1000], once[1000:])
    assert torch.equal(row, once[:8])
    assert torch.equal(turned, once[:24].view(4, 6))
    other = values.clone()
    step_toward_zero([other], seed=4)
    assert not torch.equal(other, once)
    # An element of several tensors moves once.
    shared = values.clone()
    step_toward_zero([shared, shared, shared[:900], shared[500:]], seed=3)
    assert torch.equal(shared, once)
    for tensor in (torch.arange(4), torch.full((4,), 0.3).to(torch.float8_e4m3fn)):
        before = tensor.clone()
        step_toward_zero([tensor])
        assert torch.equal(tensor.view(torch.uint8), before.view(torch.uint8))
    # The larger step: each number in one direction, and then in the other.
    up = None
    for flip in (False, True):
        kept, shaken = special.clone(), values.clone()
        shake([kept, shaken, shaken[500:]], seed=3, flip=flip)
        assert same_values(kept, special)
        numbers = values != values.trunc()
        assert torch.equal(shaken != values, numbers)
        part = ((shaken.double() - values.double()) / values.double())[numbers].abs()
        assert part.min() > 2**-9 and part.max() < 2**-6
        grown = (shaken.abs() > values.abs())[numbers]
        assert 800 < int(grown.sum()) < 1200
        assert up is None or torch.equal(grown, ~up)
        up = grown


def test_code_in_float64() -> None:
    x = torch.randn(8, 64, generator=torch.Generator().manual_seed(0))
    half = x.bfloat16()

    def fn(x: torch.Tensor, half: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = torch.empty(8, dtype=x.dtype)
        out[:] = (x - x.mean(-1, True)).sum(-1)
        rows = half.type(torch.float32)
        assert torch.equal(rows, half.type(dtype=torch.float32))
        total = torch.zeros(8)
        total += (rows - rows.mean(-1, True)).sum(-1)
        tenths = torch.full([2], 0.1), torch.full([2], 0.1, dtype=torch.float32)
        # The code sees fp32, whatever it computes in.
        assert x.dtype == rows.dtype == out.dtype == total.dtype == torch.float32
        assert x.is_floating_point() and half.dtype == torch.bfloat16
        epsilon = torch.full([2], torch.finfo(rows.dtype).eps)
        thirds = torch.arange(8) / 3
        others = (rows * 1.1).to(half.dtype), rows > 0
        return out, total, *tenths, epsilon, *others, thirds

    small, args = fn(x, half), widened((x, half))
    with in_float64():
        wide = fn(*args)
        # (As ``hl.dot`` runs it.  A CPU has this one for no type.)
        product = torch.mm(half, half.T, out_dtype=torch.float32)
    assert [t.dtype for t in (*wide[:5], wide[7])] == [torch.float64] * 6
    assert torch.equal(product, half.double() @ half.double().T)
    for errors, exact in zip(small[:2], wide[:2], strict=True):
        assert errors.abs().max() > 1e-7
        assert exact.abs().max() < 1e-12
    # (No number of fp32 is a tenth.)
    assert wide[2].tolist() == wide[3].tolist() == [0.1] * 2
    assert torch.equal(small[4].double(), wide[4])
    # A number made of integers is rounded before it is widened.
    assert torch.equal(small[7].double(), wide[7])
    assert wide[5].dtype == torch.bfloat16
    assert torch.equal(small[6], wide[6])


# Each reaches a refusal of its own: a method that makes float64, float64 as an argument,
# two operations, the size of a number asked in two ways, the name of the type asked and
# given, the storage, and a tensor that is made ahead of any operation.
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.double(),
        lambda x: torch.zeros(8, dtype=torch.float64),
        lambda x: torch.nextafter(x, x + 1),
        lambda x: x.view(torch.int32),
        lambda x: x.element_size(),
        lambda x: x.itemsize,
        lambda x: x.type(),
        lambda x: x.type(None),
        lambda x: x.type("torch.DoubleTensor"),
        lambda x: x.untyped_storage().nbytes(),
        lambda x: x * torch.tensor(0.1),
    ],
)
def test_code_that_is_another_one_in_float64(fn: Any) -> None:
    fn(torch.ones(8))
    (wide,) = widened((torch.ones(8),))
    with pytest.raises(NotImplementedError), in_float64():
        fn(wide)


def test_widened_arguments() -> None:
    x = torch.arange(24.0).view(4, 6)
    half, number = x.bfloat16(), torch.arange(3)

    def callback(value: torch.Tensor) -> torch.Tensor:
        return value + x[1]

    args = widened((x, x, x[1], x.T, half, number, 7, _Held(x), callback))
    first, second, row, turned, *rest, held, fn = args
    assert first.dtype == torch.float64 and torch.equal(first, x.double())
    # One tensor stays one, and the others share its memory.
    assert first is second is held.total
    row[5] = -1
    assert first[1, 5] == turned[5, 1] == fn(torch.zeros(6))[5] == -1
    assert x[1, 5] == 11
    assert rest[0] is half and rest[1] is number and rest[2] == 7
    z = torch.view_as_complex(x.view(4, 3, 2).clone())
    for view in (z.conj(), z.conj().imag):
        assert widened((view,))[0].tolist() == view.tolist()
    for refused in ((x, torch.view_as_complex(x.view(4, 3, 2))), (x.double(),)):
        with pytest.raises(NotImplementedError):
            widened(refused)


def test_a_time_limit() -> None:
    with TimeLimit(60):
        assert torch.ones(2).tolist() == [1, 1]
    with pytest.raises(TimeoutError), TimeLimit(0):
        torch.ones(2)


def test_the_disagreement_names_the_smaller_reference_config_that_ran() -> None:
    # The reference config itself fails, and what disagrees is its output with
    # half the block size: a user who runs the named config sees that output.
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, _warnings = _provider(
        spec,
        lambda c: c.config["mode"] == "mma" or c.config["block_sizes"][0] == 32,
        lambda c: 1.0 if c.config["mode"] == "simt" else 2.0,
    )
    with pytest.raises(helion.exc.AutotuneError) as raised:
        provider._compute_reference_baseline()
    assert [c.config["block_sizes"][0] for c in compiled] == [64, 64, 32]
    (line,) = re.findall("Autotuning reference config: .*", str(raised.value))
    assert "[32]" in line and "[64]" not in line


def test_two_configs_that_disagree_behind_a_prelude_are_refused_as_alone() -> None:
    # The reference config runs out of memory and its half block size runs: the
    # search has two results, and which is right does not depend on the prelude.
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, _warnings = _provider(
        spec,
        lambda c: (
            torch.OutOfMemoryError("CUDA out of memory.")
            if c.config == {"block_sizes": [64], "mode": "simt"}
            else True
        ),
        lambda c: 1.0 if c.config["mode"] == "simt" else 2.0,
    )
    provider._benchmark_prelude = object()
    with pytest.raises(helion.exc.AutotuneError, match="disagree"):
        provider._kernel_baseline()
    assert [c.config["block_sizes"][0] for c in compiled] == [64, 64, 32]


def test_a_reference_that_cannot_run_leaves_the_promoted_default_unchecked() -> None:
    # The reference config and every shrink of it fail where the default ran:
    # reported, and the default's output is the baseline as before the check.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, warnings = _provider(spec, lambda c: c.config["mode"] == "mma")
    output, _args = provider._compute_reference_baseline()
    assert [c.config["mode"] for c in compiled] == ["mma"] + ["simt"] * (
        _MAX_REFERENCE_BASELINE_ATTEMPTS
    )
    assert [c.config["block_sizes"][0] for c in compiled[1:]] == [8, 4, 2, 1]
    assert torch.equal(output, torch.ones(4))
    assert "accuracy baseline unchecked" in warnings[-1]


def test_the_reference_config_backs_off_a_failing_execution_default() -> None:
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, warnings = _provider(spec, lambda c: c.config["mode"] == "simt")
    output, _args = provider._compute_reference_baseline()
    assert [c.config["mode"] for c in compiled] == ["mma", "simt"]
    assert torch.equal(output, torch.ones(4))
    assert len(warnings) == 1 and "execution default" in warnings[0]


def test_a_default_the_compiler_refuses_falls_back_to_the_reference() -> None:
    # The cute backend refuses a config at compile time with InvalidConfig
    # (a resident-storage or vector-width rule), which the candidate path
    # skips; a promoted default it refuses falls back to the reference, as
    # every other failure of the default does.
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    provider, compiled, warnings = _provider(
        spec, lambda config: True, compiles=lambda c: c.config["mode"] == "simt"
    )
    output, _args = provider._compute_reference_baseline()
    assert [c.config["mode"] for c in compiled] == ["mma", "simt"]
    assert torch.equal(output, torch.ones(4))
    assert len(warnings) == 1 and "execution default" in warnings[0]
    assert "is refused at compile time" in warnings[0]
    assert warnings[0].endswith("retrying with the autotuning reference config")


@pytest.mark.parametrize(
    "message",
    [
        # Text from existing runtimes plus both CUDA APIs' names for each
        # sticky fault must all stop the same in-process search.
        "CUDA error: an illegal instruction was encountered",
        "CUDA error: device-side assert triggered",
        "CUDA_ERROR_ASSERT",
        "cudaErrorAssert",
        "CUDA_ERROR_ILLEGAL_ADDRESS",
        "cudaErrorIllegalAddress",
        "CUDA_ERROR_ILLEGAL_INSTRUCTION",
        "cudaErrorIllegalInstruction",
        "CUDA_ERROR_MISALIGNED_ADDRESS",
        "cudaErrorMisalignedAddress",
        "CUDA_ERROR_LAUNCH_FAILED",
        "cudaErrorLaunchFailure",
    ],
)
def test_an_unrecoverable_runtime_error_from_the_default_stops_the_search(
    message: str,
) -> None:
    # A sticky device error must stop in-process tuning before any fallback.
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )

    def runs(config: helion.Config) -> bool:
        if config.config["mode"] == "mma":
            raise RuntimeError(message)
        return True

    provider, compiled, warnings = _provider(spec, runs)
    try:
        provider._compute_reference_baseline()
    except helion.exc.InvalidConfig as error:
        assert str(error).startswith("Execution default failed while computing")
        assert message in str(error.__cause__)
    else:
        raise AssertionError("the unrecoverable error was swallowed")
    assert [c.config["mode"] for c in compiled] == ["mma"] and not warnings


def test_an_unpromoted_default_runs_the_reference_once() -> None:
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(spec, lambda config: True)
    provider._compute_reference_baseline()
    assert [c.config["mode"] for c in compiled] == ["simt"]


def test_the_reference_config_still_shrinks_its_block_sizes() -> None:
    # Only the smallest block size runs: the reference backs off three times
    # after its own attempt, as before.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, warnings = _provider(
        spec, lambda c: c.config["block_sizes"][0] == 1
    )
    output, _args = provider._compute_reference_baseline()
    assert [c.config["block_sizes"][0] for c in compiled] == [8, 4, 2, 1]
    assert len(compiled) == _MAX_REFERENCE_BASELINE_ATTEMPTS
    assert torch.equal(output, torch.ones(4))
    assert warnings[-1].startswith("Using block sizes [1]")


def test_a_refused_reference_falls_back_to_a_sampled_config() -> None:
    # The compiler refuses the reference config and every shrink of it (a
    # lowering rule no block size fixes); a config sampled from the search
    # space that runs becomes the baseline instead of aborting the search.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, warnings = _provider(
        spec, lambda config: True, compiles=lambda c: c.config.get("sampled") is True
    )
    sampled = [
        helion.Config(block_sizes=[16], mode="simt"),
        helion.Config(block_sizes=[32], mode="simt", sampled=True),
    ]
    provider._sampled_baseline_configs = lambda count, tried: sampled  # pyrefly: ignore[bad-assignment]
    output, _args = provider._compute_reference_baseline()
    assert [c.config["block_sizes"][0] for c in compiled] == [8, 4, 2, 1, 16, 32]
    assert torch.equal(output, torch.ones(4))
    assert warnings[-1].startswith("Using the sampled config")
    assert "is refused at compile time" in warnings[-1]


def test_a_reference_of_too_many_programs_samples_without_shrinking() -> None:
    # ROCm refuses a launch whose grid holds 2**32 threads along x, and a
    # smaller block size only adds programs: the reference config does not
    # shrink, and a sampled config with larger blocks becomes the baseline.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )

    def runs(config: helion.Config) -> bool:
        if config.config["block_sizes"][0] < 64:
            raise helion.exc.InvalidConfig(
                f"{HIP_DISPATCH_REFUSED}16777216 programs along x of 256 threads"
            )
        return True

    provider, compiled, warnings = _provider(spec, runs)
    sampled = [helion.Config(block_sizes=[64], mode="simt")]
    provider._sampled_baseline_configs = lambda count, tried: sampled  # pyrefly: ignore[bad-assignment]
    output, _args = provider._compute_reference_baseline()
    assert [c.config["block_sizes"][0] for c in compiled] == [8, 64]
    assert torch.equal(output, torch.ones(4))
    assert warnings[-1].startswith("Using the sampled config")


@dataclasses.dataclass
class _Record:
    tensor: torch.Tensor
    callback: object = None


# The attempts of a baseline whose launch the launcher refuses at the named
# config: it and the one that follows it (two sampled configs after a refused
# reference config, for the last).
_REFUSED_ATTEMPTS = {
    "the reference config": 2,
    "the execution default": 2,
    "a sampled config": 3,
}


# Each transition for arguments without and with a cycle of their own, which
# only a collection frees.
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("refused", _REFUSED_ATTEMPTS)
def test_a_refused_launch_frees_its_arguments_before_the_next_attempt_clones(
    monkeypatch: pytest.MonkeyPatch, refused: str, cyclic: bool
) -> None:
    # The launcher refuses the launch of the reference config, of a promoted
    # execution default or of a sampled config, as
    # helion.runtime.default_launcher raises it.  With automatic collection
    # off, the clone that attempt ran on is dead when the next attempt makes
    # its own: the tracebacks that held it are dropped, _clone_args left it
    # in no cycle, and a cycle of the arguments' own (a record and a callback
    # that returns it) is collected.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"},
        {
            "block_sizes": [8],
            "mode": "mma" if refused == "the execution default" else "simt",
        },
    )
    provider, compiled, _warnings = _provider(spec, lambda config: True)

    def refuses(config: helion.Config) -> bool:
        if refused == "the execution default":
            return config.config["mode"] == "mma"
        if refused == "the reference config":
            return "sampled" not in config.config
        return config.config.get("sampled") != 2

    def compile_config(config: helion.Config, allow_print: bool = False) -> Any:
        compiled.append(config)

        def run(x: torch.Tensor, *callbacks: Callable[[], _Record]) -> torch.Tensor:
            assert all(callback().tensor is x for callback in callbacks)
            if not refuses(config):
                return x + 1
            try:
                raise RuntimeError(f"{HIP_DISPATCH_REFUSED}16777216 programs along x")
            except RuntimeError as error:
                raise helion.exc.InvalidConfig(str(error)) from error

        return run

    provider.kernel.compile_config = compile_config
    if cyclic:
        record = _Record(torch.zeros(4))
        record.callback = lambda: record
        provider.args = (record.tensor, record.callback)
    sampled = [
        helion.Config(block_sizes=[64], mode="simt", sampled=number)
        for number in (1, 2)
    ]
    provider._sampled_baseline_configs = lambda count, tried: sampled  # pyrefly: ignore[bad-assignment]
    alive = _clones_alive_at_each_clone(
        monkeypatch, provider._compute_reference_baseline
    )
    assert alive == [0] * _REFUSED_ATTEMPTS[refused]
    assert len(compiled) == _REFUSED_ATTEMPTS[refused]


def _clones_alive_at_each_clone(
    monkeypatch: pytest.MonkeyPatch,
    compute: Callable[[], object],
) -> list[int]:
    """Compute a baseline with automatic collection
    off: for each ``_clone_args`` of an attempt, how many tensors that the
    earlier attempts cloned are still alive."""
    clones: list[weakref.ref[torch.Tensor]] = []
    alive: list[int] = []
    clone_args = benchmark_provider_module._clone_args

    def counting_clone(*args: Any, **kwargs: Any) -> Any:
        alive.append(sum(clone() is not None for clone in clones))
        cloned = clone_args(*args, **kwargs)
        clones.extend(
            weakref.ref(leaf) for leaf in cloned if isinstance(leaf, torch.Tensor)
        )
        return cloned

    monkeypatch.setattr(benchmark_provider_module, "_clone_args", counting_clone)
    collecting = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        compute()
    finally:
        if collecting:
            gc.enable()
    return alive


@pytest.mark.parametrize("failing", ["run", "synchronization"])
def test_a_shrink_retry_frees_the_failed_attempts_arguments_before_it_clones(
    monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    # The retry's own frame holds the attempt's clone too, and the output of
    # a run whose synchronization failed, which is that clone for an
    # in-place kernel: neither is alive when the next attempt clones.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda c: failing != "run" or c.config["block_sizes"][0] == 1
    )
    if failing == "synchronization":

        def compile_in_place(config: helion.Config, allow_print: bool = False) -> Any:
            compiled.append(config)
            return lambda x: x

        def synchronize() -> None:
            if len(compiled) == 1:
                raise RuntimeError("the device reports the launch's error")

        provider.kernel.compile_config = compile_in_place
        monkeypatch.setattr(
            benchmark_provider_module, "synchronize_device", synchronize
        )
    alive = _clones_alive_at_each_clone(
        monkeypatch, provider._compute_reference_baseline
    )
    assert alive == [0] * (4 if failing == "run" else 2)


@dataclasses.dataclass(frozen=True)
class _FrozenLaunchError(RuntimeError):
    reason: str


@pytest.mark.parametrize("explicit", [False, True])
def test_a_failed_attempt_drops_the_tracebacks_it_was_raised_from(
    explicit: bool,
) -> None:
    # A launcher's refusal is an InvalidConfig raised from the launcher's own
    # error, and that error's frames hold the attempt's arguments and outputs
    # as well: each attempt that backs off drops both tracebacks.  An error
    # the caller of the autotune is handling, each one's context, keeps its.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    raised: list[BaseException] = []

    def runs(config: helion.Config) -> bool:
        if config.config["block_sizes"][0] == 1:
            return True
        try:
            raise _FrozenLaunchError("the launcher's error")
        except RuntimeError as error:
            refusal = helion.exc.InvalidConfig("a launch that cannot run")
            raised.extend((error, refusal))
            if explicit:
                raise refusal from error
            raise refusal from None

    provider, _compiled, _warnings = _provider(spec, runs)
    try:
        raise LookupError("the caller's error")
    except LookupError as handled:
        provider._compute_reference_baseline()
        assert raised[0].__context__ is handled
        assert handled.__traceback__ is not None
    assert len(raised) == 6
    assert all(error.__traceback__ is None for error in raised)


def test_shrinking_frees_cyclic_clones_and_implicit_exception_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    provider, _, _ = _provider(spec, lambda config: True)
    record = _Record(torch.zeros(4))
    record.callback = lambda: record
    provider.args = (record.tensor, record.callback)

    def compile_config(config: helion.Config, allow_print: bool = False) -> Any:
        def run(x: torch.Tensor, callback: Callable[[], _Record]) -> torch.Tensor:
            assert callback().tensor is x
            if config.block_sizes == [1]:
                return x + 1
            try:
                raise RuntimeError("launch failed")
            except RuntimeError:
                raise helion.exc.InvalidConfig("retry") from None

        return run

    provider.kernel.compile_config = compile_config
    assert _clones_alive_at_each_clone(
        monkeypatch, provider._compute_reference_baseline
    ) == [0, 0, 0, 0]


def test_registered_cyclic_pytree_releases_the_failed_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Box:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor
            self.link = self

        def flatten(self) -> tuple[list[torch.Tensor], None]:
            return [self.tensor], None

    register_pytree_node(Box, Box.flatten, lambda values, ctx: Box(values[0]))
    try:
        spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
        provider, _, _ = _provider(spec, lambda config: True)
        tensor = torch.zeros(4)
        provider.args = (tensor, Box(tensor))

        def compile_config(config: helion.Config, allow_print: bool = False) -> Any:
            def run(x: torch.Tensor, box: Box) -> torch.Tensor:
                assert box.tensor is x
                if config.block_sizes == [8]:
                    raise helion.exc.InvalidConfig("retry")
                return x + 1

            return run

        provider.kernel.compile_config = compile_config
        assert _clones_alive_at_each_clone(
            monkeypatch, provider._compute_reference_baseline
        ) == [0, 0]
    finally:
        _deregister_pytree_node(Box)


def test_successful_mutation_frees_the_first_cyclic_clone() -> None:
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    provider, _, _ = _provider(spec, lambda config: True)
    record = _Record(torch.zeros(4))
    record.callback = lambda: record
    provider.args = (record.tensor, record.callback)
    refs = []

    def mutate(x: torch.Tensor, callback: Callable[[], _Record]) -> torch.Tensor:
        refs.append(weakref.ref(x))
        assert callback().tensor is x
        x.add_(1)
        return x + 1

    provider.settings.autotune_baseline_fn = mutate
    provider.settings.autotune_baseline_accuracy_check_fn = None
    collecting = gc.isenabled()
    gc.disable()
    try:
        output, indices, post = provider._compute_baseline()
        assert indices == [0, 1]
        assert post is not None and post[0] is post[1]().tensor
        assert torch.equal(post[0], torch.ones(4))
        assert torch.equal(output, torch.full((4,), 2.0))
        assert refs[0]() is None
    finally:
        if collecting:
            gc.enable()


def test_the_functions_of_the_user_compile_to_the_cache_of_the_user() -> None:
    """Not to the temporary directory of the search.  Where one calls ``torch.compile``,
    other processes compile to the one that the environment names."""
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    provider, _, _ = _provider(spec, lambda config: True)
    variable, seen = "THE_CACHE_DIR_OF_A_BACKEND", []

    def baseline(x: torch.Tensor) -> torch.Tensor:
        seen.append(variable_here(variable))
        return x + 1

    def check(actual: object, expected: object) -> None:
        seen.append(variable_here(variable))

    provider.settings.autotune_baseline_fn = baseline
    provider.settings.autotune_baseline_accuracy_check_fn = check
    with temporary_cache_directory(variable, "helion_a_test_") as directory:
        provider._baseline_output, _, provider._baseline_post_args = (
            provider._compute_baseline()
        )
        provider._output_shape_block_indices = ()
        provider.mutated_arg_indices = ()
        assert provider._validate_against_baseline(helion.Config(), None, ())
        assert variable_here(variable) == directory
    assert seen == [None, None]


@pytest.mark.parametrize("reference_runs", [False, True])
def test_consistency_check_releases_the_reference_before_the_snapshot(
    monkeypatch: pytest.MonkeyPatch, reference_runs: bool
) -> None:
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "mma"}
    )
    provider, _, _ = _provider(
        spec, lambda c: reference_runs or c.config["mode"] == "mma"
    )
    provider.settings.autotune_baseline_fn = None
    if reference_runs:
        record = _Record(torch.zeros(4))
        record.callback = lambda: record
        provider.args = (record.tensor, record.callback)
        provider.kernel.compile_config = lambda *args, **kwargs: (
            lambda x, callback: x + 1
        )
    else:
        spec.backend.classify_autotune_exception = lambda error: "raise"
    # Comparing needs the promoted copy alive, but only that one belongs
    # beside the post-mutation snapshot.
    assert _clones_alive_at_each_clone(monkeypatch, provider._compute_baseline) == [
        0,
        1,
        1,
    ]


def test_shape_matched_retry_releases_the_failed_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    provider, _, _ = _provider(spec, lambda c: c.block_sizes == [4])
    provider._last_baseline_config = None
    provider._baseline_output = torch.ones(4)
    provider._baseline_precompile_args = None
    provider._baseline_post_args = None
    provider.mutated_arg_indices = []
    first, second = helion.Config(block_sizes=[8]), helion.Config(block_sizes=[4])
    provider._shape_matched_baseline_templates = lambda config: [first, second]

    def compute() -> None:
        ok, output = provider._compute_shape_matched_baseline(first, (4,))
        assert ok

    assert _clones_alive_at_each_clone(monkeypatch, compute) == [0, 0]


def test_the_sampled_baseline_configs_try_the_compiler_seeds_first() -> None:
    # A random point of a search space a backend mostly refuses seldom runs;
    # the compiler's seeds go first, but for one that already failed, and
    # random draws fill the rest of the ``count`` attempts.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, _compiled, _warnings = _provider(spec, lambda config: True)
    seeds = [helion.Config(block_sizes=[s], mode="simt") for s in (2, 4, 8)]
    random = helion.Config(block_sizes=[64], mode="simt")

    class _Generation:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return [(None, seed) for seed in seeds]

        def random_config(self) -> helion.Config:
            return random

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        assert list(provider._sampled_baseline_configs(4, [seeds[1]])) == [
            seeds[0],
            seeds[2],
            random,
            random,
        ]
        assert list(provider._sampled_baseline_configs(2, ())) == seeds[:2]


def test_a_failing_random_draw_keeps_the_seeds() -> None:
    # A search space the backend mostly refuses can make ``random_config``
    # give up (``InvalidConfig``): the seeds before it are still tried.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, _compiled, warnings = _provider(spec, lambda config: True)
    seeds = [helion.Config(block_sizes=[s], mode="simt") for s in (2, 4)]

    class _Generation:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return [(None, seed) for seed in seeds]

        def random_config(self) -> helion.Config:
            raise helion.exc.InvalidConfig("no valid config")

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        assert list(provider._sampled_baseline_configs(4, ())) == seeds
    assert warnings[-1].startswith("No more sampled baseline configs")


def test_a_seed_that_names_a_config_tried_before_is_not_tried_again() -> None:
    # The execution default, the reference config and the smaller block
    # sizes tried for the reference failed before the seeds: a seed that
    # names one of them is left out, also where it failed at its run and
    # would take a compile and an attempt to fail again.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "mma"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda config: config.config["mode"] == "scaled"
    )
    seeds = [
        helion.Config(block_sizes=[8], mode="mma"),
        helion.Config(block_sizes=[8], mode="simt"),
        helion.Config(block_sizes=[2], mode="simt"),
        helion.Config(block_sizes=[64], mode="scaled"),
    ]

    class _Generation:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return [(None, seed) for seed in seeds]

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        provider._compute_reference_baseline()
    assert [(c.config["mode"], c.config["block_sizes"][0]) for c in compiled] == [
        ("mma", 8),
        *(("simt", size) for size in (8, 4, 2, 1)),
        ("scaled", 64),
    ]


def test_a_seed_is_compared_with_what_was_tried_as_the_compile_takes_both() -> None:
    # A filter can add a key that the compile drops (``prefetch_indexing``
    # on a kernel without ``hl.prefetch``).  A seed that then differs from a
    # smaller block size of the reference only by that key is the config
    # that failed: it is left out, and takes no compile and no attempt.  The
    # configs tried are compared as the spec normalizes them as well: the
    # reference here carries a key of its own that the compile drops.  A
    # config whose normalization raises is compared as it is, whatever the
    # error (a filter can write a value that a fragment cannot read, or one
    # that the spec divides by): two equal ones are one candidate, whose
    # compile raises the same error in its attempt.  One that cannot be
    # keyed either (a value that is a set or a bytearray) is a candidate of
    # its own, and two equal ones are two.  The seed behind them all gives
    # the baseline.
    reference = {"block_sizes": [8], "mode": "simt", "hint": 1}
    spec = _Spec(reference, reference)
    spec.dropped_keys = frozenset({"prefetch", "hint"})
    provider, compiled, warnings = _provider(
        spec, lambda config: config.config["mode"] == "scaled"
    )
    compile_as_given = provider.kernel.compile_config

    def compile_config(config: helion.Config, allow_print: bool = False) -> object:
        # Raises the normalization's error, as ``BoundKernel.compile_config``
        # does; the stub below it records and compiles the config as given.
        function = compile_as_given(config, allow_print)
        spec.normalized_config(config)
        return function

    provider.kernel.compile_config = compile_config
    provider.settings.autotune_config_filter = lambda config: helion.Config(
        **dict(config.config, prefetch=[1])
    )
    seeds = [
        helion.Config(block_sizes=[4], mode="simt"),
        *(
            helion.Config(block_sizes=[2], mode=mode)
            for mode in _NORMALIZATION_ERRORS
            for _ in range(2)
        ),
        helion.Config(block_sizes=[16], mode="malformed", marks={1}),
        helion.Config(block_sizes=[16], mode="malformed", marks={1}),
        helion.Config(block_sizes=[32], mode="malformed", marks=bytearray(b"m")),
        helion.Config(block_sizes=[64], mode="scaled"),
    ]

    class _Generation:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return [(None, seed) for seed in seeds]

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        output, _args = provider._compute_reference_baseline()
    assert [(c.config["mode"], c.config["block_sizes"][0]) for c in compiled] == [
        *(("simt", size) for size in (8, 4, 2, 1)),
        *((mode, 2) for mode in _NORMALIZATION_ERRORS),
        ("malformed", 16),
        ("malformed", 16),
        ("malformed", 32),
        ("scaled", 64),
    ]
    assert all("prefetch" in c.config for c in compiled[4:])
    # Each of them failed in its attempt, at its compile.
    assert [
        warning.split(" failed (")[0]
        for warning in warnings
        if "cannot be normalized" in warning
    ] == [f"Sampled baseline config {config}" for config in compiled[4:-1]]
    assert torch.equal(output, torch.ones(4))


def test_a_sampled_baseline_config_passes_the_searchs_filter_and_screen() -> None:
    # A seed or a draw is a candidate of the search: the user's
    # ``autotune_config_filter`` sees it before it is compiled and may drop
    # it or rewrite it ("skipped entirely (no compilation, no
    # benchmarking)", the setting says of a config the filter drops), and
    # the backend's screen can rule it out, as for every candidate.  A
    # filter rules out what must not run on the machine.
    reference = {"block_sizes": [1], "mode": "simt"}
    spec = _Spec(reference, reference)
    provider, compiled, _warnings = _provider(
        spec, lambda config: True, compiles=lambda c: c.config["mode"] == "scaled"
    )
    seen: list[str] = []

    def config_filter(config: helion.Config) -> helion.Config | None:
        seen.append(config.config["mode"])
        if config.config["mode"] == "hangs":
            return None
        if config.config["mode"] == "rewritten":
            return helion.Config(**dict(config.config, mode="warp"))
        return config

    provider.settings.autotune_config_filter = config_filter
    seeds = [
        helion.Config(block_sizes=[16], mode="hangs"),
        helion.Config(block_sizes=[32], mode="rewritten"),
        # (what the filter makes of the seed before it: one candidate)
        helion.Config(block_sizes=[32], mode="warp"),
        helion.Config(block_sizes=[64], mode="unviable"),
    ]
    draws = iter(
        [
            helion.Config(block_sizes=[128], mode="hangs"),
            helion.Config(block_sizes=[256], mode="scaled"),
        ]
    )

    class _Generation:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return [(None, seed) for seed in seeds]

        def random_config(self) -> helion.Config:
            return next(draws)

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        output, _args = provider._compute_reference_baseline()
    assert torch.equal(output, torch.ones(4))
    assert seen == ["hangs", "rewritten", "warp", "unviable", "hangs", "scaled"]
    assert [(c.config["mode"], c.config["block_sizes"][0]) for c in compiled] == [
        ("simt", 1),
        ("warp", 32),
        ("scaled", 256),
    ]


def test_a_dropped_seed_is_none_of_the_count_and_a_dropped_draw_is_one() -> None:
    # The baseline asks for a number of configs in all
    # (``_MAX_SAMPLED_BASELINE_DRAWS``).  A seed that the filter or the
    # screen drops, or that repeats a config, is none of them: the seeds are
    # a list that ends.  A draw is one of them also where the filter drops
    # it, so a filter that takes no draw ends the configs after the count.
    reference = {"block_sizes": [1], "mode": "simt"}
    spec = _Spec(reference, reference)
    provider, _compiled, _warnings = _provider(spec, lambda config: True)
    provider.settings.autotune_config_filter = lambda config: (
        None if config.config["mode"] == "hangs" else config
    )
    seeds = [
        helion.Config(block_sizes=[16], mode="hangs"),
        helion.Config(block_sizes=[32], mode="warp"),
        helion.Config(block_sizes=[32], mode="warp"),
        helion.Config(block_sizes=[64], mode="unviable"),
        helion.Config(block_sizes=[128], mode="warp"),
    ]
    drawn: list[helion.Config] = []

    class _Generation:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return [(None, seed) for seed in seeds]

        def random_config(self) -> helion.Config:
            # (every other draw is one that the first filter drops)
            mode = "hangs" if len(drawn) % 2 == 0 else "scaled"
            drawn.append(helion.Config(block_sizes=[256 + len(drawn)], mode=mode))
            return drawn[-1]

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        # Two seeds are candidates, and four draws make the six: two of the
        # draws are dropped and no fifth is made for them.
        configs = list(provider._sampled_baseline_configs(6, ()))
        assert configs == [seeds[1], seeds[4], drawn[1], drawn[3]]
        assert len(drawn) == 4
        # The count ends the seeds as well, before any draw.
        assert list(provider._sampled_baseline_configs(1, ())) == [seeds[1]]
        assert len(drawn) == 4
        # A filter that takes no draw: the seeds, then the count runs out.
        provider.settings.autotune_config_filter = lambda config: (
            config if config.config["mode"] == "warp" else None
        )
        assert list(provider._sampled_baseline_configs(6, ())) == [seeds[1], seeds[4]]
        assert len(drawn) == 8


def test_the_sampled_baseline_generation_takes_the_options_a_search_passes() -> None:
    # The four options that ``PopulationBasedSearch`` builds its generation
    # with, by value: the config overrides, the advanced-controls files, the
    # process group and the coverage switch.  A setting that is empty is
    # passed as None, as the search passes it.
    reference = {"block_sizes": [1], "mode": "simt"}
    provider, _compiled, _warnings = _provider(
        _Spec(reference, reference), lambda config: True
    )
    built: list[dict[str, object]] = []

    class _Generation:
        def __init__(self, spec: object, **options: object) -> None:
            built.append(options)

        def seed_flat_config_pairs(self) -> list[tuple[object, helion.Config]]:
            return []

        def random_config(self) -> helion.Config:
            raise helion.exc.InvalidConfig("no valid config")

    with patch("helion.autotuner.config_generation.ConfigGeneration", _Generation):
        assert list(provider._sampled_baseline_configs(4, ())) == []
        provider.settings.autotune_config_overrides = {"mode": "warp"}
        provider.settings.autotune_search_acf = ["first.acf", "second.acf"]
        provider.settings.disable_autotuner_heuristics = True
        provider.kernel.env.process_group_name = "group"
        assert list(provider._sampled_baseline_configs(4, ())) == []
    assert built == [
        {
            "overrides": None,
            "advanced_controls_files": None,
            "process_group_name": None,
            "compiler_coverage_enabled": True,
        },
        {
            "overrides": {"mode": "warp"},
            "advanced_controls_files": ["first.acf", "second.acf"],
            "process_group_name": "group",
            "compiler_coverage_enabled": False,
        },
    ]


def test_the_sampled_baseline_configs_come_from_the_generation_a_search_builds() -> (
    None
):
    # The seeds and the draws come from a generation built with what a search
    # builds its own with (``PopulationBasedSearch``): under the search's
    # config overrides, so the baseline runs no config the user's overrides
    # exclude, and with the compiler's coverage choices frozen where
    # ``disable_autotuner_heuristics`` freezes them for the search.  The
    # backend's screen passes every config here: it has a test of its own
    # (above), and a backend's real screen may ask its device (Metal's reads
    # the GPU's core count).
    backend = get_backend(_get_backend())
    with (
        cpu_target(),
        patch.object(backend, "autotune_config_is_viable", return_value=True),
    ):
        spec = ConfigSpec(
            backend=backend,
            target_device_capability=(10, 0),
            user_defined_tunables={
                "selected": EnumFragment(("a", "b", "c", "d")),
                "fixed": EnumFragment(("x", "y")),
                "covered": EnumFragment(("legacy", "new")),
            },
        )
        spec.register_compiler_coverage_group(
            CompilerCoverageGroup(
                "covered", 1, "covered", ("legacy", "new"), "legacy", ()
            )
        )
        spec.compiler_seed_configs = [
            helion.Config(selected="c", fixed="x"),
            helion.Config(selected="b", fixed="x"),
        ]
        provider = object.__new__(LocalBenchmarkProvider)
        provider.config_spec = spec
        provider.kernel = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
            env=SimpleNamespace(process_group_name=None)
        )
        provider.settings = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
            autotune_config_overrides={},
            autotune_search_acf=[],
            disable_autotuner_heuristics=False,
            autotune_config_filter=None,
        )
        provider.log = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
            warning=lambda *args, **kwargs: None, debug=lambda *args, **kwargs: None
        )

        def sampled(
            **options: object,
        ) -> tuple[list[helion.Config], list[helion.Config]]:
            """The sampled baseline's eight configs, and the seeds and six
            draws of a generation that a search of ``options`` builds."""
            random.seed(11)
            configs = list(provider._sampled_baseline_configs(8, ()))
            generation = spec.create_config_generation(
                **{  # pyrefly: ignore[bad-argument-type]
                    "overrides": None,
                    "advanced_controls_files": None,
                    "process_group_name": None,
                    **options,
                }
            )
            random.seed(11)
            return configs, [
                *(config for _flat, config in generation.seed_flat_config_pairs()),
                *(generation.random_config() for _ in range(6)),
            ]

        # Without overrides: the plain generation's seeds and draws.
        configs, expected = sampled()
        assert configs == expected
        assert [config["selected"] for config in configs[:2]] == ["c", "b"]
        assert {config["fixed"] for config in configs} == {"x", "y"}
        assert {config["covered"] for config in configs} == {"legacy", "new"}
        provider.settings.autotune_config_overrides = {"fixed": "y"}
        configs, expected = sampled(overrides={"fixed": "y"})
        assert configs == expected
        assert [config["fixed"] for config in configs] == ["y"] * 8
        assert [config["selected"] for config in configs[:2]] == ["c", "b"]
        provider.settings.autotune_config_overrides = {}
        provider.settings.disable_autotuner_heuristics = True
        configs, expected = sampled(compiler_coverage_enabled=False)
        assert configs == expected
        assert {config["covered"] for config in configs} == {"legacy"}
        assert len({config["selected"] for config in configs}) > 1


def test_a_refused_reference_without_a_running_sample_raises() -> None:
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda config: True, compiles=lambda c: False
    )
    provider._sampled_baseline_configs = lambda count, tried: [  # pyrefly: ignore[bad-assignment]
        helion.Config(block_sizes=[16], mode="simt")
    ]
    try:
        provider._compute_reference_baseline()
    except helion.exc.InvalidConfig as error:
        assert str(error).startswith("Autotuning reference config failed")
    else:
        raise AssertionError("the refused reference was not reported")
    assert [c.config["block_sizes"][0] for c in compiled] == [8, 4, 2, 1, 16]


def test_an_unrecoverable_error_from_a_sampled_config_stops_the_search() -> None:
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )

    def runs(config: helion.Config) -> bool:
        if config.config.get("sampled"):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return True

    provider, _compiled, _warnings = _provider(
        spec, runs, compiles=lambda c: c.config.get("sampled") is True
    )
    provider._sampled_baseline_configs = lambda count, tried: [  # pyrefly: ignore[bad-assignment]
        helion.Config(block_sizes=[16], mode="simt", sampled=True)
    ]
    try:
        provider._compute_reference_baseline()
    except helion.exc.InvalidConfig as error:
        assert "illegal memory access" in str(error.__cause__)
    else:
        raise AssertionError("the unrecoverable error was swallowed")


def test_samples_that_reach_the_compiler_still_count() -> None:
    # A sample the compiler accepts counts whether or not it then runs, and
    # one refused at compile time does not: the baseline gives up after
    # _MAX_SAMPLED_BASELINE_ATTEMPTS accepted samples, however many refused
    # ones come between them.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda config: False, compiles=lambda c: c.config.get("accepted") is True
    )
    provider._sampled_baseline_configs = lambda count, tried: (  # pyrefly: ignore[bad-assignment]
        helion.Config(block_sizes=[16 + index], mode="simt", accepted=index % 2 == 1)
        for index in range(count)
    )
    with pytest.raises(
        helion.exc.InvalidConfig, match="Autotuning reference config failed"
    ):
        provider._compute_reference_baseline()
    sampled = compiled[_MAX_REFERENCE_BASELINE_ATTEMPTS:]
    assert len(sampled) == 2 * _MAX_SAMPLED_BASELINE_ATTEMPTS
    accepted = [c.config["accepted"] for c in sampled]
    assert accepted.count(True) == _MAX_SAMPLED_BASELINE_ATTEMPTS


@helion.kernel(backend="cute", static_shapes=True)
def _add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + 1
    return out


@functools.cache
def _bound_add_one() -> Any:
    """``_add_one`` bound on CPU (``cpu_bind``): a real cute config spec."""
    with cpu_target():
        return cpu_bind(_add_one, (torch.zeros(64),))


def _refusing_provider(
    refused: int,
) -> tuple[LocalBenchmarkProvider, list[helion.Config]]:
    """A provider of ``_add_one`` bound on CPU, with its real config spec --
    the reference config, its shrinks, the random configs the baseline
    samples, the cute backend's classification -- whose code generation
    refuses the first ``refused`` configs it sees with
    ``BackendUnsupported``, as the cute backend's does; a config it
    accepts compiles to a stand-in of the kernel, which runs on CPU.
    Returns the provider and the configs code generation saw."""
    bound = _bound_add_one()
    generated: list[helion.Config] = []

    def compile_config(config: helion.Config, allow_print: bool = False) -> object:
        generated.append(config)
        if len(generated) <= refused:
            raise helion.exc.BackendUnsupported(
                "cute", "a barrier its lane loop cannot place"
            )
        return lambda x: x + 1

    provider = object.__new__(LocalBenchmarkProvider)
    provider.kernel = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        compile_config=compile_config,
        env=bound.env,
        format_kernel_decorator=bound.format_kernel_decorator,
        maybe_log_repro=bound.maybe_log_repro,
        written_arg_indices=bound.written_arg_indices,
    )
    provider.config_spec = bound.config_spec
    provider.settings = bound.settings
    provider.args = (torch.zeros(64),)
    provider.log = _Log()  # pyrefly: ignore[bad-assignment]
    return provider, generated


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("refused_samples", [2, _MAX_SAMPLED_BASELINE_ATTEMPTS + 2])
def test_samples_refused_in_code_generation_do_not_count(refused_samples: int) -> None:
    # var_mean_3b8a231721ed_1918a7da's BatchNorm: the cute backend refuses
    # its reference config, the shrinks and 87% of its random configs in
    # code generation, so all eight samples were refused in 30% of cold
    # compiles.  A refused sample reaches no compiler and does not count:
    # here the reference, its three shrinks and the first samples are
    # refused, and the next sample is the baseline.  The samples are the
    # compiler's seeds first, then random configs drawn one at a time as
    # they are tried (``_sampled_baseline_configs``): two refusals stay
    # among the seeds, ten reach the random draws.
    refused = _MAX_REFERENCE_BASELINE_ATTEMPTS + refused_samples
    provider, generated = _refusing_provider(refused)
    with cpu_target():
        seeds = [
            config
            for _, config in ConfigGeneration(
                provider.config_spec
            ).seed_flat_config_pairs()
        ]
    with (
        cpu_target(),
        patch.object(
            ConfigGeneration,
            "random_config",
            autospec=True,
            side_effect=ConfigGeneration.random_config,
        ) as draws,
    ):
        output, _args = provider._compute_reference_baseline()
    assert len(generated) == refused + 1
    assert [c.config["block_sizes"] for c in generated[:4]] == [[32], [16], [8], [4]]
    sampled = generated[_MAX_REFERENCE_BASELINE_ATTEMPTS:]
    assert sampled[: len(seeds)] == seeds[: len(sampled)]
    assert draws.call_count == max(0, len(sampled) - len(seeds))
    assert torch.equal(output, torch.ones(64))
    assert provider.log.warnings[-1].startswith(  # pyrefly: ignore[missing-attribute]
        f"Using the sampled config {generated[-1]}"
    )


@skipUnlessBackends(["cute"])
def test_a_kernel_refused_at_every_sample_still_raises() -> None:
    # The draws are bounded: a kernel the backend refuses everywhere reports
    # the reference's refusal after _MAX_SAMPLED_BASELINE_DRAWS samples.
    provider, generated = _refusing_provider(refused=1000)
    with (
        cpu_target(),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        provider._compute_reference_baseline()
    assert len(generated) == (
        _MAX_REFERENCE_BASELINE_ATTEMPTS + _MAX_SAMPLED_BASELINE_DRAWS
    )
    assert isinstance(raised.value.__cause__, helion.exc.BackendUnsupported)


def test_a_sample_counts_unless_every_rank_refused_it() -> None:
    # The ranks of a distributed search draw the same samples (each draw
    # syncs a seed between them), so they count each alike, or one would
    # draw on alone.  Here this rank's code generation refuses every sample
    # and the peer's run fails them: every rank counts them, and gives up
    # after eight.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda config: True, compiles=lambda c: False
    )
    provider._sampled_baseline_configs = lambda count, tried: (  # pyrefly: ignore[bad-assignment]
        helion.Config(block_sizes=[16 + index], mode="simt") for index in range(count)
    )
    agreed: list[object] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        agreed.append(obj)
        return [obj, (False, False)]

    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        pytest.raises(
            helion.exc.InvalidConfig, match="Autotuning reference config failed"
        ),
    ):
        provider._compute_reference_baseline()
    assert agreed == [(False, True)] * _MAX_SAMPLED_BASELINE_ATTEMPTS
    assert len(compiled) == (
        _MAX_REFERENCE_BASELINE_ATTEMPTS + _MAX_SAMPLED_BASELINE_ATTEMPTS
    )


def test_a_sample_that_ran_on_one_rank_only_is_not_the_baseline() -> None:
    # A sample is the baseline where it ran on every rank: the first runs
    # here but fails on the peer, and every rank goes on to the second.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, warnings = _provider(
        spec, lambda config: True, compiles=lambda c: c.config.get("sampled") is True
    )
    sampled = [
        helion.Config(block_sizes=[16], mode="simt", sampled=True),
        helion.Config(block_sizes=[32], mode="simt", sampled=True),
    ]
    provider._sampled_baseline_configs = lambda count, tried: sampled  # pyrefly: ignore[bad-assignment]
    peer = iter([(False, False), (True, False)])

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        return [obj, next(peer)]

    with patch.object(
        benchmark_provider_module, "all_gather_object", all_gather_object
    ):
        output, _args = provider._compute_reference_baseline()
    assert [c.config["block_sizes"][0] for c in compiled] == [8, 4, 2, 1, 16, 32]
    assert torch.equal(output, torch.ones(4))
    assert warnings[-2] == f"Sampled baseline config {sampled[0]} failed on a peer rank"
    assert warnings[-1].startswith(f"Using the sampled config {sampled[1]}")


@pytest.mark.parametrize("cyclic", [False, True])
def test_a_sample_a_peer_rank_failed_frees_its_arguments_before_the_next_clones(
    monkeypatch: pytest.MonkeyPatch, cyclic: bool
) -> None:
    # The first sample runs here and fails on the peer.  With automatic
    # collection off, the clone it ran on is dead when the second sample
    # makes its own, with a cycle of the arguments' own too (a record and a
    # callback that returns it).
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(spec, lambda config: True)

    def compile_config(config: helion.Config, allow_print: bool = False) -> Any:
        compiled.append(config)
        if "sampled" not in config.config:
            raise helion.exc.InvalidConfig(f"{config.config} is refused")
        return lambda x, *callbacks: x + 1

    provider.kernel.compile_config = compile_config
    if cyclic:
        record = _Record(torch.zeros(4))
        record.callback = lambda: record
        provider.args = (record.tensor, record.callback)
    sampled = [
        helion.Config(block_sizes=[64], mode="simt", sampled=number)
        for number in (1, 2)
    ]
    provider._sampled_baseline_configs = lambda count, tried: sampled  # pyrefly: ignore[bad-assignment]
    peer = iter([(False, False), (True, False)])

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        return [obj, next(peer)]

    monkeypatch.setattr(
        benchmark_provider_module, "all_gather_object", all_gather_object
    )
    alive = _clones_alive_at_each_clone(
        monkeypatch, provider._compute_reference_baseline
    )
    assert alive == [0, 0]
    assert len(compiled) == _MAX_REFERENCE_BASELINE_ATTEMPTS + 2


@pytest.mark.parametrize("refused_samples", [0, 12])
def test_a_sample_refused_in_code_generation_is_not_collected(
    monkeypatch: pytest.MonkeyPatch, refused_samples: int
) -> None:
    # A sample that code generation refuses cloned no arguments, and most of
    # the _MAX_SAMPLED_BASELINE_DRAWS draws can be such refusals, each
    # cheaper than a collection of the process.  So the baseline collects
    # once, after the reference config, however many refused samples come
    # before the one that runs.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [8], "mode": "simt"}
    )
    provider, compiled, _warnings = _provider(
        spec, lambda config: True, compiles=lambda c: c.config.get("accepted") is True
    )
    provider._sampled_baseline_configs = lambda count, tried: (  # pyrefly: ignore[bad-assignment]
        helion.Config(
            block_sizes=[16 + index], mode="simt", accepted=index == refused_samples
        )
        for index in range(count)
    )
    collections: list[None] = []

    def collect() -> int:
        collections.append(None)
        return 0

    monkeypatch.setattr(gc, "collect", collect)
    provider._compute_reference_baseline()
    assert len(compiled) == _MAX_REFERENCE_BASELINE_ATTEMPTS + refused_samples + 1
    assert len(collections) == 1


def _whole_baseline(
    runs: Any,
    classification: str | None,
    host: Callable[..., object] | None = None,
    *,
    compiles: Any = None,
    execution: dict[str, Any] | None = None,
) -> tuple[Callable[[], object], list[helion.Config]]:
    """``_compute_baseline`` of a provider whose reference config has block
    size 8 and is the execution default unless ``execution`` is another,
    with one sampled config of 16, whose backend classifies every error as
    ``classification`` (None: it leaves the error to the Triton
    classification), and the configs it compiles.  With ``host`` every
    config compiles to that function."""
    reference = {"block_sizes": [8]}
    spec = _Spec(reference, reference if execution is None else execution)
    spec.backend = SimpleNamespace(
        classify_autotune_exception=lambda error: classification
    )
    provider, compiled, _warnings = _provider(spec, runs, compiles=compiles)
    if host is not None:

        def compile_config(config: helion.Config, allow_print: bool = False) -> object:
            compiled.append(config)
            return host

        provider.kernel.compile_config = compile_config  # pyrefly: ignore[missing-attribute]
    provider._sampled_baseline_configs = lambda count, tried: [  # pyrefly: ignore[bad-assignment]
        helion.Config(block_sizes=[16])
    ]
    provider.settings = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        autotune_accuracy_check=False,
        autotune_precompile=None,
        autotune_baseline_fn=None,
        autotune_baseline_accuracy_check_fn=None,
    )
    return provider._compute_baseline, compiled


def _blocks(compiled: list[helion.Config]) -> list[int]:
    return [config.config["block_sizes"][0] for config in compiled]


@pytest.mark.parametrize(
    ("classification", "attempts"), [(None, [8]), ("warn", [8, 4, 2, 1, 16])]
)
def test_the_kernels_own_error_for_the_arguments_is_raised_as_it_is(
    classification: str | None, attempts: list[int]
) -> None:
    # A statement of the host function that raises for the call's arguments
    # (a failed assert of the kernel) is no config's failure: reported as
    # one, the first call of an autotuned kernel raised InvalidConfig with
    # the advice to set a baseline function where every later call raises
    # the assert.  The attempts stay those of any failure: one where the
    # error is classified as a bug (Triton), the shrinks and the sampled
    # configs where the backend backs every error off (CuTe); the error
    # raised is the first attempt's.
    errors: list[Exception] = []

    def runs(config: helion.Config) -> Exception:
        errors.append(AssertionError("n must not be negative"))
        return errors[-1]

    baseline, compiled = _whole_baseline(runs, classification)
    with pytest.raises(AssertionError, match="n must not be negative") as raised:
        baseline()
    assert raised.value is errors[0]
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    # The errors are collected for the baseline only.
    assert baseline.__self__._kernel_errors is None  # pyrefly: ignore[missing-attribute]
    assert _blocks(compiled) == attempts


@pytest.mark.parametrize("classification", [None, "warn"])
def test_a_config_laid_out_for_a_smaller_bucket_is_a_configs_failure(
    classification: str | None,
) -> None:
    # The host code of a config whose layout was sized from the hints of a
    # smaller power-of-2 bucket refuses the call's arguments (the guard of
    # `emit_hint_bucket_guard`): the config's failure, which the binding of
    # the arguments does not have.  Reported as `InvalidConfig`, the search's
    # failure is what `BoundKernel.autotune` answers by searching on that
    # binding; raised as the kernel's own error, it ended the call.
    def runs(config: helion.Config) -> Exception:
        return RuntimeError(
            "CuTe kernel compiled for x.size(2) in the power-of-2 bucket 16: "
            f"{HINT_BUCKET_REFUSAL}; call the Kernel itself (not the compiled "
            "config) so it rebinds"
        )

    baseline, compiled = _whole_baseline(runs, classification)
    with pytest.raises(helion.exc.InvalidConfig) as raised:
        baseline()
    assert HINT_BUCKET_REFUSAL in str(raised.value.__cause__)
    # The attempts of a config's failure: the shrinks of the reference
    # config, then the sampled config.
    assert _blocks(compiled) == [8, 4, 2, 1, 16]


def _refusing_launcher(*args: object) -> None:
    raise AssertionError("the launcher refuses the config")


def _require_positive(n: int) -> None:
    if n <= 0:
        raise ValueError("n must be positive")


def _launch_twice(launcher: Any, x: torch.Tensor) -> None:
    launcher(x)
    launcher(x)


@pytest.mark.parametrize("through_a_helper", [False, True])
def test_an_error_of_a_launch_is_a_configs_failure(through_a_helper: bool) -> None:
    # A launch is a call of the host function's `_launcher`, by the host
    # function or by a helper that it hands the launcher to (the CuTe
    # backend's host code has such helpers): what it raises (a compile
    # error, a limit of the device) is the config's, as before, though the
    # same error raised by the host code is the kernel's.
    def host(x: torch.Tensor, *, _launcher: Any = _refusing_launcher) -> torch.Tensor:
        if through_a_helper:
            _launch_twice(_launcher, x)
        else:
            _launcher(x)
        return x + 1

    baseline, compiled = _whole_baseline(None, None, host)
    with pytest.raises(
        helion.exc.InvalidConfig,
        match="Autotuning reference config failed while computing baseline",
    ) as raised:
        baseline()
    assert isinstance(raised.value.__cause__, AssertionError)
    assert _blocks(compiled) == [8]


def test_an_error_of_a_host_call_that_is_no_launch_is_the_kernels_own() -> None:
    # Python that a host statement calls (a helper of the kernel, a torch
    # function written in Python) raises below the host function's frame,
    # but in no launch.
    def host(x: torch.Tensor, *, _launcher: Any = _refusing_launcher) -> torch.Tensor:
        _require_positive(0)
        return x + 1

    baseline, compiled = _whole_baseline(None, None, host)
    with pytest.raises(ValueError, match="n must be positive"):
        baseline()
    assert _blocks(compiled) == [8]


def test_a_call_of_a_function_without_a_launcher_may_be_a_launch() -> None:
    # A compiled function with no `_launcher` to tell a launch by (an
    # external kernel's): an error from a call it makes stays the config's.
    def host(x: torch.Tensor) -> torch.Tensor:
        _require_positive(0)
        return x + 1

    baseline, compiled = _whole_baseline(None, None, host)
    with pytest.raises(
        helion.exc.InvalidConfig,
        match="Autotuning reference config failed while computing baseline",
    ) as raised:
        baseline()
    assert isinstance(raised.value.__cause__, ValueError)
    assert _blocks(compiled) == [8]


def _refused_assert(config: helion.Config) -> Exception:
    return AssertionError(f"n must not be negative ({config.config['block_sizes'][0]})")


def test_a_sampled_configs_own_error_is_raised_after_a_refused_reference() -> None:
    # The compiler refuses the reference config and every shrink of it, and
    # the sampled config that compiles raises the kernel's own error.  The
    # sampled configs run without the back-off: their errors are looked at
    # too, and the reference's refusal is not what the call is told.
    baseline, compiled = _whole_baseline(
        _refused_assert,
        "warn",
        compiles=lambda config: config.config["block_sizes"][0] == 16,
    )
    with pytest.raises(AssertionError, match=r"n must not be negative \(16\)"):
        baseline()
    assert _blocks(compiled) == [8, 4, 2, 1, 16]


def test_a_promoted_defaults_own_error_is_raised_when_no_config_runs() -> None:
    # The execution default raises the kernel's own error, and the compiler
    # refuses the reference config it falls back to and the sampled one.
    baseline, compiled = _whole_baseline(
        _refused_assert,
        "warn",
        compiles=lambda config: config.config["block_sizes"][0] == 64,
        execution={"block_sizes": [64]},
    )
    with pytest.raises(AssertionError, match=r"n must not be negative \(64\)"):
        baseline()
    assert _blocks(compiled) == [64, 8, 4, 2, 1, 16]


def test_an_unrecoverable_error_after_the_kernels_own_keeps_its_report() -> None:
    # The device may be in a bad state: that is what the call is told, also
    # after an attempt that raised the kernel's own error.
    def runs(config: helion.Config) -> Exception:
        if config.config["block_sizes"][0] == 64:
            return AssertionError("n must not be negative")
        return RuntimeError("CUDA error: an illegal memory access was encountered")

    baseline, compiled = _whole_baseline(runs, None, execution={"block_sizes": [64]})
    with pytest.raises(
        helion.exc.InvalidConfig,
        match="Autotuning reference config failed while computing baseline",
    ) as raised:
        baseline()
    assert "illegal memory access" in str(raised.value.__cause__)
    assert _blocks(compiled) == [64, 8]


@pytest.mark.parametrize("where", ["the copies", "the run"])
@pytest.mark.parametrize("behind", [True, False])
def test_a_baseline_that_runs_out_of_memory_refuses_its_prelude(
    monkeypatch: pytest.MonkeyPatch, where: str, behind: bool
) -> None:
    """The compiler refuses the reference config, and the config sampled in its
    place has no memory for its copies of the arguments, or runs out in the driver.
    The baseline's error is that of the reference config. Behind a prelude, whose
    arguments take memory too, it says that the kernel may be tuned alone."""

    def runs(config: helion.Config) -> bool:
        raise RuntimeError("Triton Error [CUDA]: out of memory")

    def no_memory(*args: object) -> None:
        raise torch.OutOfMemoryError("CUDA out of memory.")

    reference = {"block_sizes": [8], "mode": "simt"}
    provider, _compiled, _warnings = _provider(
        _Spec(reference, reference), runs, compiles=lambda c: "sampled" in c.config
    )
    sampled = [helion.Config(block_sizes=[32], mode="simt", sampled=True)]
    provider._sampled_baseline_configs = lambda count, tried: sampled  # pyrefly: ignore[bad-assignment]
    provider._benchmark_prelude = cast("Any", object()) if behind else None
    if where == "the copies":
        monkeypatch.setattr(benchmark_provider_module, "_clone_args", no_memory)
    expected = PreludeRefused if behind else helion.exc.InvalidConfig
    with pytest.raises(expected) as raised:
        provider._kernel_baseline()
    assert type(raised.value) is expected


def test_a_baseline_that_leaves_the_device_in_a_bad_state_keeps_its_report() -> None:
    """Behind a prelude too, after an attempt that ran out of memory: another search
    would run on that device."""

    def runs(config: helion.Config) -> bool:
        if config.config["block_sizes"][0] == 64:
            raise torch.OutOfMemoryError("CUDA out of memory.")
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [64], "mode": "simt"}
    )
    provider, _compiled, _warnings = _provider(spec, runs)
    provider._benchmark_prelude = cast("Any", object())
    with pytest.raises(helion.exc.InvalidConfig) as raised:
        provider._kernel_baseline()
    assert "illegal memory access" in str(raised.value.__cause__)


@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        # Out of memory in an allocation of the host code: a smaller config
        # may fit, and the autotuner's own copies of the arguments count.
        (torch.OutOfMemoryError("CUDA out of memory."), [8, 4, 2, 1, 16]),
        # The device may be in a bad state.
        (RuntimeError("CUDA error: an illegal memory access was encountered"), [8]),
    ],
)
def test_a_device_failure_of_a_host_statement_is_a_configs_failure(
    error: Exception, attempts: list[int]
) -> None:
    baseline, compiled = _whole_baseline(lambda config: error, None)
    with pytest.raises(
        helion.exc.InvalidConfig,
        match="Autotuning reference config failed while computing baseline",
    ) as raised:
        baseline()
    assert raised.value.__cause__ is error
    assert _blocks(compiled) == attempts


def test_a_reference_failing_with_the_kernels_own_error_keeps_the_default() -> None:
    # A host statement that raises under the reference config where the
    # promoted default ran reads the config (a tunable): the default's output
    # stays the baseline, unchecked, as for every reference that cannot run.
    spec = _Spec(
        {"block_sizes": [8], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    spec.backend = SimpleNamespace(classify_autotune_exception=lambda error: None)
    provider, compiled, warnings = _provider(
        spec,
        lambda c: c.config["mode"] == "mma" or AssertionError("the tunable is small"),
    )
    provider.settings = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        autotune_accuracy_check=False,
        autotune_precompile=None,
        autotune_baseline_fn=None,
        autotune_baseline_accuracy_check_fn=None,
    )
    output, _mutated, _post_args = provider._compute_baseline()
    assert [c.config["mode"] for c in compiled] == ["mma", "simt"]
    assert torch.equal(output, torch.ones(4))
    assert "accuracy baseline unchecked" in warnings[-1]


def test_a_baseline_holding_only_nans_is_warned_about() -> None:
    # The accuracy check counts a NaN that matches a NaN as accurate: a
    # baseline config that produces only NaNs (an overflow, say) passes every
    # candidate that does too.  A partly NaN output is the kernel's own result
    # (a sqrt of negative inputs); a custom accuracy check, or none, does not
    # match NaNs this way.
    spec = _Spec(
        {"block_sizes": [64], "mode": "simt"}, {"block_sizes": [64], "mode": "simt"}
    )

    def nan_warnings(value: object, **settings: object) -> list[str]:
        provider, _compiled, warnings = _provider(
            spec, lambda config: True, lambda config: value
        )
        provider.settings = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
            **{
                "autotune_accuracy_check": True,
                "autotune_precompile": None,
                "autotune_baseline_fn": None,
                "autotune_baseline_accuracy_check_fn": None,
                "autotune_baseline_atol": None,
                "autotune_baseline_rtol": None,
                **settings,
            }
        )
        provider._compute_baseline()
        return [warning for warning in warnings if "NaN" in warning]

    (warning,) = nan_warnings(math.nan)
    assert warning.startswith("Every element of the accuracy baseline's output is NaN.")
    assert nan_warnings(torch.tensor([math.nan, 0.0, math.nan, 0.0])) == []
    assert nan_warnings(math.nan, autotune_accuracy_check=False) == []
    assert (
        nan_warnings(math.nan, autotune_baseline_accuracy_check_fn=lambda a, b: None)
        == []
    )

    def fill_with_nan(x: torch.Tensor) -> None:
        # A baseline that writes its result into an argument.
        x.fill_(math.nan)

    (warning,) = nan_warnings(0.0, autotune_baseline_fn=fill_with_nan)
    assert warning.startswith(
        "Every element of the accuracy baseline's argument 0 is NaN."
    )


def _baseline_of(kernel: Any, *args: torch.Tensor) -> tuple[list[int], list[str]]:
    """The mutated-argument indices and the warnings of the baseline run of
    ``kernel`` on ``args``, under the default accuracy check."""
    (_output, mutated_arg_idxs, _post_args), warnings = _compute_baseline_of(
        args, kernel=kernel
    )
    return list(mutated_arg_idxs), warnings


def _compute_baseline_of(
    args: tuple[Any, ...], *, kernel: Any = None, baseline_fn: Any = None
) -> tuple[Any, list[str]]:
    provider, _compiled, warnings = _provider(
        _Spec({"block_sizes": [64]}, {"block_sizes": [64]}), lambda config: True
    )
    provider.kernel.compile_config = (  # pyrefly: ignore[missing-attribute]
        lambda config, allow_print=False: kernel
    )
    provider.args = args
    provider.settings = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        autotune_accuracy_check=True,
        autotune_precompile=None,
        autotune_baseline_fn=baseline_fn,
        autotune_baseline_accuracy_check_fn=None,
        autotune_baseline_atol=None,
        autotune_baseline_rtol=None,
    )
    return provider._compute_baseline(), warnings


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_roundoff_requires_both_limits(dtype: torch.dtype) -> None:
    expected = torch.ones(32, 256, dtype=dtype).T
    expected[0, :3] = torch.tensor([torch.nan, torch.inf, 16], dtype=dtype)
    actual = expected.clone()
    actual[-1, -1] += 1 / 32
    check = functools.partial(
        assert_close, actual, expected, 0.01, 0.01, atol_scale="rms"
    )
    with pytest.raises(AssertionError):
        check()
    # The final chunk alone exceeds unit roundoff. The norm is global.
    limits = roundoff_limits(expected)
    _chunked_assert_close(actual, expected, 0.01, 0.01, 511, "rms", limits[0])
    actual[:, 1:] += 1 / 32
    with pytest.raises(AssertionError):
        check(roundoff=limits)
    actual.copy_(expected)
    for value in (0, 2, -1, torch.nan, torch.inf):
        actual[-1, -1] = value
        with pytest.raises(AssertionError):
            check(roundoff=limits)
    actual.copy_(expected)
    actual[0, 1] = -torch.inf
    with pytest.raises(AssertionError):
        check(roundoff=limits)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_roundoff_uses_one_ulp_at_the_peak_with_a_cap(dtype: torch.dtype) -> None:
    expected = torch.ones(1 << 17, dtype=dtype)
    actual = expected.clone()
    actual[0] += 1 / 32
    check = functools.partial(
        assert_close, actual, expected, 0.01, 0.01, atol_scale="rms"
    )
    # At 1 the excess over 0.02 exceeds one ULP in either format.
    with pytest.raises(AssertionError):
        check(roundoff=roundoff_limits(expected))
    actual[-1] = expected[-1] = 16
    check(roundoff=roundoff_limits(expected))
    # At 128 the excess fits an ULP but exceeds eight times scaled atol.
    actual[-1] = expected[-1] = 128
    actual[0] = 1 + 7 / 64
    with pytest.raises(AssertionError):
        check(roundoff=roundoff_limits(expected))


def test_roundoff_rejects_one_misplaced_row() -> None:
    expected = torch.ones(1 << 17, 2, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0] = 0
    actual[1] = 2
    # Relative L2 is only 1/256. The peak catches the wrong destination.
    with pytest.raises(AssertionError):
        assert_close(actual, expected, 0.01, 0.01, roundoff=roundoff_limits(expected))


def test_roundoff_is_per_leaf() -> None:
    ref = torch.ones(32, dtype=torch.bfloat16)
    expected = (ref, ref, torch.arange(3))
    noisy = ref.clone()
    noisy[0] = 1.25
    actual = (noisy, *expected[1:])
    limits = roundoff_limits(expected, actual)
    assert set(limits) == {0, 1}
    check = functools.partial(
        assert_close, expected=expected, atol=0.01, rtol=0.01, roundoff=limits
    )
    check(actual)
    with pytest.raises(AssertionError):
        check((noisy, noisy, expected[2]))
    with pytest.raises(AssertionError):
        check((noisy, ref, expected[2] + 1))
    noisy[0] = 2
    with pytest.raises(AssertionError):
        check(actual)


def test_calibration_also_measures_variation_within_the_static_limits() -> None:
    ref = torch.ones(32, dtype=torch.bfloat16)
    ref[0] = 0.5
    repeat = ref.clone()
    repeat[0] += 5 / 256
    # Both errors are below their static bounds but exceed half of them.
    excess, l2 = roundoff_limits(ref, repeat)[0]
    assert excess == pytest.approx(2 * (5 / 256 - 0.015) * 128)
    assert l2 == pytest.approx(2 * (5 / 256) / 31.25**0.5)


def test_calibration_stays_below_the_error_of_all_zeros() -> None:
    ref = torch.ones(32, dtype=torch.bfloat16)
    limits = roundoff_limits(ref, ref * 1.25)
    assert limits == {0: (2 * (0.25 - 0.02) * 128, 0.5)}
    with pytest.raises(AssertionError):
        assert_close(torch.zeros_like(ref), ref, 0.01, 0.01, roundoff=limits)
    assert roundoff_limits(ref, ref * 0.5) == roundoff_limits(ref)
    assert roundoff_limits(ref, torch.zeros_like(ref)) == roundoff_limits(ref)


def test_roundoff_staged_worker_keeps_argument_positions() -> None:
    ref = (torch.ones(2048, dtype=torch.bfloat16),) * 2
    limits = RoundoffLimits(args=roundoff_limits(ref, slots=[1]))
    job = benchmark_job.AccuracyCheckJob(
        Mock(), "", "", 0.01, 0.01, scale_atol=True, roundoff=limits
    )
    changed = ref[0].clone()
    changed[0] += 3 / 128
    with patch.object(benchmark_job, "_staged_post_args", return_value=ref):
        with pytest.raises(AssertionError):
            job._check_post_args((changed, ref[1]), "", torch.device("cpu"))
        job._check_post_args((ref[0], changed), "", torch.device("cpu"))


def test_roundoff_repeat_uses_fresh_arguments_and_respects_overrides() -> None:
    cfg = {"block_sizes": [8]}
    provider, _, _ = _provider(_Spec(cfg, cfg), lambda config: True)
    original = torch.zeros(32, dtype=torch.bfloat16)
    provider.args = (original,)
    provider._last_baseline_config = helion.Config()
    provider.settings = Settings(autotune_accuracy_check=True)
    baseline = torch.ones_like(original)
    clones = []

    def run(x: torch.Tensor) -> torch.Tensor:
        clones.append(weakref.ref(x))
        if len(clones) == 2:
            raise torch.OutOfMemoryError
        if len(clones) == 3:
            raise _FrozenLaunchError("Triton Error [CUDA]: out of memory")
        return x.fill_(1.25)

    with (
        patch.object(
            provider, "_kernel_baseline", return_value=(baseline, (baseline,))
        ),
        patch.object(provider.kernel, "compile_config", return_value=run),
        patch.object(provider, "_precompile_pool_enabled", return_value=True),
        patch.object(provider, "_run_baseline_precompile") as precompile,
    ):
        for field, value in (
            ("autotune_baseline_atol", 0.01),
            ("autotune_baseline_rtol", 0.01),
            ("autotune_baseline_accuracy_check_fn", Mock()),
            ("autotune_accuracy_check", False),
        ):
            with patch.object(provider.settings, field, value):
                provider._compute_baseline()
            assert provider._roundoff == RoundoffLimits()
        for owner, field, value in (
            (provider.kernel.host_function, "rng_seed_slot_count", 1),
            (provider, "_output_shape_block_indices", (0,)),
        ):
            with patch.object(owner, field, value):
                provider._compute_baseline()
            assert provider._roundoff.outputs == {0: (1, 2**-8)}
        assert not clones
        provider._compute_baseline()
        limits = provider._roundoff
        assert limits.args == limits.outputs == {0: (2 * (0.25 - 0.02) * 128, 0.5)}
        for _ in range(2):
            provider._compute_baseline()
            limits = provider._roundoff
            assert limits.args == limits.outputs == {0: (1, 2**-8)}
        precompile.assert_not_called()
        assert not original.any() and all(ref() is None for ref in clones)


@pytest.mark.parametrize("measures", [False, True])
@pytest.mark.parametrize("writes", [False, True])
def test_the_repeat_and_what_follows_it_see_no_cyclic_clone(
    monkeypatch: pytest.MonkeyPatch, writes: bool, measures: bool
) -> None:
    cfg = {"block_sizes": [8]}
    provider, _, _ = _provider(_Spec(cfg, cfg), lambda config: True)
    provider.settings = Settings(autotune_precompile=None)
    record = _Record(torch.zeros(4, dtype=torch.bfloat16))
    record.callback = lambda: record
    provider.args = (record.tensor, record.callback)
    clones = []

    def run(x: torch.Tensor, callback: object) -> torch.Tensor:
        clones.append(weakref.ref(x))
        if writes:
            x.add_(1)
        return x + 1

    def limits(expected: object, repeat: object = None, *slots: Any) -> Any:
        if repeat is not None and not measures:
            raise torch.OutOfMemoryError
        return roundoff_limits(expected, repeat, *slots)

    monkeypatch.setattr(benchmark_provider_module, "roundoff_limits", limits)
    provider.kernel.compile_config = lambda *args, **kwargs: run
    alive = _clones_alive_at_each_clone(monkeypatch, provider._compute_baseline)
    # The run, the snapshot of what it wrote, and the repeat beside that.
    assert alive == [0, 1, int(writes)]
    assert [clone() for clone in clones] == [None, None]


def test_an_input_holding_nans_is_compared_but_not_warned_about() -> None:
    # torch.equal counts a NaN unequal to itself, so an input holding a NaN
    # counts as written and is compared, a NaN matching a NaN: a read-only
    # one costs a clone per run, and an output buffer the baseline rewrites
    # with the values it held is checked.  Neither holds NaNs only, so
    # neither draws the warning about NaN baselines.
    values = [math.nan, 1.0, math.nan, 2.0]

    def rewrite(out: torch.Tensor) -> None:
        out.copy_(torch.tensor(values))

    for kernel in (lambda x: torch.zeros(4), rewrite):
        mutated, warnings = _baseline_of(kernel, torch.tensor(values))
        assert mutated == [0]
        assert not [warning for warning in warnings if "NaN" in warning]


@pytest.mark.parametrize("inference", [False, True])
def test_a_host_write_of_the_values_that_were_there_counts(inference: bool) -> None:
    # An output that holds the baseline's result keeps its values. The write moves
    # its version counter, which a copy made in inference mode does not have.
    def compute_then_copy(x: torch.Tensor, out: torch.Tensor) -> None:
        out.copy_(x * 2)

    with torch.inference_mode(inference):
        x = torch.arange(4.0)
        assert _baseline_of(compute_then_copy, x, x * 2)[0] == [1]


def test_an_argument_of_nans_only_is_compared_and_warned_about() -> None:
    # Values cannot tell a read-only input of NaNs from an output the
    # baseline filled with NaNs (an overflow writing over a NaN prefill): it
    # is compared, so a candidate writing zeros there fails, and the warning
    # about NaN baselines names it.
    def fill(out: torch.Tensor) -> None:
        out.fill_(math.nan)

    mutated, warnings = _baseline_of(fill, torch.full((4,), math.nan))
    assert mutated == [0]
    assert [warning for warning in warnings if "argument 0 is NaN" in warning]


def test_a_written_conjugate_view_argument_is_mutated() -> None:
    # The baseline runs on a resolved clone of the caller's conjugate view.
    def write(z: torch.Tensor) -> None:
        z.copy_(torch.tensor([3 + 4j]))

    mutated, _warnings = _baseline_of(write, torch.tensor([1 + 2j]).conj())
    assert mutated == [0]


def test_a_flattened_argument_is_named_by_its_position() -> None:
    # The mutated-argument indices count the leaves of the flattened
    # arguments, one per tensor of a list; the warning names the argument.
    provider, _compiled, _warnings = _provider(
        _Spec({"block_sizes": [64]}, {"block_sizes": [64]}), lambda config: True
    )
    provider.args = (torch.zeros(4), [torch.zeros(2), (torch.zeros(2),)], 2.0)
    assert provider._flattened_argument_names() == [
        "argument 0",
        "argument 1[0]",
        "argument 1[1][0]",
        "argument 2",
    ]


def test_a_nested_output_of_nans_only_is_named_by_its_path() -> None:
    def nested(x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return torch.zeros(2), [torch.zeros(2), torch.full((2,), math.nan)]

    _mutated, warnings = _baseline_of(nested, torch.zeros(2))
    assert [warning for warning in warnings if "baseline's output[1][1] is" in warning]


@dataclasses.dataclass
class _Keyless:
    """A pytree node type registered without keys: ``tree_flatten`` takes it,
    ``tree_flatten_with_path`` raises for it."""

    value: torch.Tensor


def test_a_pytree_node_without_keys_is_named_by_its_leaf_index() -> None:
    # The warning about NaN baselines builds names only for the leaves it
    # reports, and names a leaf of such a node by its index: a baseline
    # holding one autotunes, where the paths of every leaf crashed it.
    register_pytree_node(
        _Keyless,
        lambda node: ([node.value], None),
        lambda values, _context: _Keyless(values[0]),
    )
    try:
        _mutated, warnings = _baseline_of(
            lambda x: _Keyless(torch.zeros(2)), torch.zeros(2)
        )
        assert not [warning for warning in warnings if "NaN" in warning]
        _mutated, warnings = _baseline_of(
            lambda x: _Keyless(torch.full((2,), math.nan)), torch.zeros(2)
        )
        assert [w for w in warnings if "baseline's output leaf 0 is NaN" in w]

        def fill(node: _Keyless) -> None:
            node.value.fill_(math.nan)

        mutated, warnings = _baseline_of(fill, _Keyless(torch.zeros(2)))
        assert mutated == [0]
        assert [w for w in warnings if "baseline's argument 0 leaf 0 is NaN" in w]
    finally:
        _deregister_pytree_node(_Keyless)


@dataclasses.dataclass
class _State:
    scratch: torch.Tensor | None
    out: torch.Tensor


@pytest.mark.parametrize("keys", [True, False])
def test_a_written_field_is_found_beside_a_new_entry(keys: bool) -> None:
    """A pytree node type can name its children and leave out those that are None, or
    name none of them."""
    if keys:
        register_dataclass(_State)
    else:
        register_pytree_node(
            _State,
            lambda state: ([state.out], None),
            lambda children, _context: _State(None, children[0]),
        )

    def baseline(state: _State, log: list[object]) -> None:
        state.out.fill_(1.0)
        if keys:
            state.scratch = torch.zeros(2)
        else:
            log.append([])

    try:
        args = (_State(None, torch.zeros(2)), [torch.zeros(2)])
        (_output, mutated, (state, log)), _warnings = _compute_baseline_of(
            args, baseline_fn=baseline
        )
    finally:
        _deregister_pytree_node(_State)
    assert mutated == [0]
    assert state.scratch is None and state.out.tolist() == [1.0, 1.0]
    assert len(log) == 1


def test_a_written_fp4_argument_is_mutated() -> None:
    # torch.equal has no fp4 kernel: its error counted the argument
    # unchanged, so an fp4 argument written in place went unchecked.
    def write(packed: torch.Tensor) -> None:
        packed.view(torch.uint8).add_(1)

    packed = torch.zeros(4, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    mutated, _warnings = _baseline_of(write, packed)
    assert mutated == [0]
    mutated, _warnings = _baseline_of(lambda x: torch.zeros(4), packed)
    assert mutated == []


class _Log:
    """The provider's logger, keeping the warnings."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def __call__(self, *msg: object, **kwargs: object) -> None:
        pass

    def warning(self, *msg: object, **kwargs: object) -> None:
        self.warnings.append(" ".join(map(str, msg)))

    def debug(self, *msg: object, **kwargs: object) -> None:
        pass

    def error(self, *msg: object, **kwargs: object) -> None:
        pass


def _pool_provider(
    spec: _Spec,
    *,
    pool: bool = True,
    compiled: list[int] | None = None,
    args: tuple[object, ...] | None = None,
    classify: Callable[[Exception], str] = lambda error: "raise",
    refused: int = 0,
    launch: Callable[[int], None] = lambda size: None,
    process_group_name: str | None = None,
    **settings: Any,
) -> tuple[LocalBenchmarkProvider, list[int], _Log]:
    """A provider of ``args`` (four zeros by default) built as a search
    builds it, its constructor computing the accuracy baseline, on a backend
    with a precompile pool (``pool``) whose classifier is ``classify``, by
    default raising every error: only the precompile's own back-off
    applies.  A config adds its largest
    block size to the input; returns the block sizes that ran in-process,
    and adds those compiled to ``compiled``.  A compiled config is a plain
    callable, which reaches no Triton launch a fork precompile could
    intercept.  Code generation refuses the first ``refused`` configs with
    ``InvalidConfig``.  ``launch`` gets the block size of each run and can fail it."""
    ran: list[int] = []
    log = _Log()
    generated = 0

    def compile_config(config: helion.Config, allow_print: bool = False) -> object:
        nonlocal generated
        generated += 1
        if generated <= refused:
            raise helion.exc.InvalidConfig(f"{config.config} is refused here")
        size = max(config.config["block_sizes"])
        if compiled is not None:
            compiled.append(size)

        def run(x: torch.Tensor, *callbacks: Callable[[], _Record]) -> torch.Tensor:
            assert all(callback().tensor is x for callback in callbacks)
            launch(size)
            ran.append(size)
            return x + size

        return run

    spec.backend = SimpleNamespace(  # pyrefly: ignore[bad-assignment]
        supports_precompile=lambda: pool,
        classify_autotune_exception=classify,
    )
    provider_settings = Settings(
        autotune_accuracy_check=False,
        autotune_log_level=logging.CRITICAL,
        **settings,
    )
    kernel = SimpleNamespace(
        compile_config=compile_config,
        settings=provider_settings,
        env=SimpleNamespace(
            process_group_name=process_group_name, device=torch.device("cpu")
        ),
        format_kernel_decorator=lambda config, settings: f"@helion.kernel({config})",
        maybe_log_repro=lambda *args, **kwargs: None,
        written_arg_indices=lambda args: frozenset(),
        possibly_written_arg_indices=lambda args: frozenset(),
        takes_launcher=True,
    )
    provider = LocalBenchmarkProvider(
        kernel=kernel,  # pyrefly: ignore[bad-argument-type]
        settings=provider_settings,
        config_spec=spec,  # pyrefly: ignore[bad-argument-type]
        args=(torch.zeros(4),) if args is None else args,
        log=log,  # pyrefly: ignore[bad-argument-type]
        autotune_metrics=AutotuneMetrics(),
    )
    return provider, ran, log


def _compile_forever(compilers: str) -> None:
    """A precompile stuck as Triton is on ptxas, waiting on a compiler
    process -- one that ignores SIGTERM, so only the SIGKILL of the
    precompile's whole process group ends it.  Records the compiler's pid
    in the directory ``compilers``."""
    # The fork inherits the test runner's signal handlers; a compile has none.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    compiler = subprocess.Popen(["sh", "-c", "trap '' TERM; exec sleep 60"])
    Path(compilers, str(compiler.pid)).touch()
    compiler.wait()


def _exited(pid: int, timeout: float = 10.0) -> bool:
    """Whether process ``pid`` is gone, or a zombie awaiting its reaper,
    within ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            # Gone before the open, or between the open and the read.
            return True
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


def _skip_precompile(**kwargs: Any) -> PrecompileFuture:
    """``PrecompileFuture.create`` for a precompile that finished at once."""
    return PrecompileFuture.skip(kwargs["ctx"], kwargs["config"], True)


def test_a_baseline_compile_past_the_deadline_backs_off() -> None:
    # The observed hang: ptxas ran for two hours on the default config of an
    # hl.rand kernel (block size 32) in the baseline's in-process compile,
    # which no deadline reached.  Precompiled under the candidates' deadline
    # instead, the config is killed along with the compiler it started and
    # never compiles or runs in-process; the reference backs off to block
    # size 16, which becomes the baseline, and the search can start.
    precompiled: list[int] = []
    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with tempfile.TemporaryDirectory() as compilers:

        def precompiler(*args: object, **kwargs: object) -> Callable[[], object]:
            config = args[2]
            assert isinstance(config, helion.Config)
            size = max(config.config["block_sizes"])
            precompiled.append(size)
            if size >= 32:
                return functools.partial(_compile_forever, compilers)
            # Only the hung compile needs a real fork. Even `lambda: True`
            # can miss the two-second deadline starting a child under load.
            return already_compiled

        with patch(
            "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
            side_effect=precompiler,
        ):
            provider, ran, log = _pool_provider(
                spec,
                compiled=compiled,
                autotune_precompile="fork",
                autotune_compile_timeout=2,
            )
        try:
            assert precompiled == [32, 16], precompiled
            # Each attempt compiles once: the run reuses its precompile's
            # compiled config.
            assert compiled == [32, 16]
            assert ran == [16]
            assert torch.equal(provider._baseline_output, torch.full((4,), 16.0))
            # The compiler the killed precompile started is gone too (on a
            # loaded host the deadline may come before the fork started it).
            pids = [int(name) for name in os.listdir(compilers)]
            assert len(pids) <= 1 and all(_exited(pid) for pid in pids)
        finally:
            provider.cleanup()
    (backoff,) = [w for w in log.warnings if "retrying the baseline" in w]
    assert "block_sizes=[32]" in backoff
    assert re.search(
        r"compile exceeded autotune_compile_timeout=2s "
        r"\(HELION_AUTOTUNE_COMPILE_TIMEOUT\) in the precompile subprocess, "
        r"killed after \d+\.\ds\); retrying the baseline with block sizes \[16\]$",
        backoff,
    ), backoff
    assert log.warnings[-1].startswith("Using block sizes [16] for the accuracy")


def _die_from_a_signal() -> None:
    """A fork precompile's compile that kills the child, as an LLVM or MLIR
    abort or a segfault in the backend compiler would."""
    os.kill(os.getpid(), signal.SIGKILL)


def _assert_failed_precompile_backs_off(
    reason: str, dies: Callable[[], object] = _die_from_a_signal
) -> None:
    """The reference backs off from block size 32, whose fork precompile
    kills its child (or fails as ``dies`` does), to 16, with ``reason`` in
    its warning; the crashed config never compiles or runs in-process
    again."""
    precompiled: list[int] = []
    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )

    def precompiler(*args: object, **kwargs: object) -> Callable[[], object]:
        config = args[2]
        assert isinstance(config, helion.Config)
        size = max(config.config["block_sizes"])
        precompiled.append(size)
        return dies if size >= 32 else lambda: True

    with patch(
        "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
        side_effect=precompiler,
    ):
        provider, ran, log = _pool_provider(
            spec, compiled=compiled, autotune_precompile="fork"
        )
    try:
        assert precompiled == [32, 16]
        assert compiled == [32, 16] and ran == [16]
        assert torch.equal(provider._baseline_output, torch.full((4,), 16.0))
    finally:
        provider.cleanup()
    (backoff,) = [w for w in log.warnings if "retrying the baseline" in w]
    assert f"({reason}); retrying the baseline with block sizes [16]" in backoff, (
        backoff
    )


def test_a_baseline_precompile_that_dies_from_a_signal_backs_off() -> None:
    # A child that dies from a signal before writing a result crashed in
    # the backend compiler, which an in-process compile would repeat in
    # this process, ending the autotune: the attempt fails instead, and the
    # reference backs off to block size 16 as past the deadline.
    # The signal's description is the platform's: "Killed", or "Killed: 9".
    killed = signal.strsignal(signal.SIGKILL)
    _assert_failed_precompile_backs_off(
        f"the precompile subprocess died from signal 9 ({killed}) before "
        "reporting a result"
    )


def _raise_value_error() -> None:
    raise ValueError("does not compile")


def test_a_failed_baseline_precompile_whose_result_is_unreadable_backs_off() -> None:
    # The child failed and reported why, and this process cannot read the
    # report (no descriptor left, say): the error may be one that an
    # in-process compile or run must not repeat, so the attempt fails
    # rather than go on as after a compile error the child reported.
    load = pickle.load
    reads: list[object] = []

    def unreadable_once(file: Any) -> object:
        # Only a precompile's result, and only the first one read.
        if os.path.basename(file.name).startswith("result_"):
            reads.append(file)
            if len(reads) == 1:
                raise OSError(errno.EMFILE, "Too many open files")
        return load(file)

    with patch("helion.autotuner.precompile_future.pickle.load", unreadable_once):
        _assert_failed_precompile_backs_off(
            "the precompile subprocess's result could not be read: "
            "[Errno 24] Too many open files",
            _raise_value_error,
        )


def _exit_with_a_status() -> None:
    os._exit(1)


def test_a_baseline_precompile_that_exits_without_a_result_backs_off() -> None:
    # A child that fails without a result, by the backend compiler's exit
    # or with a result it could not write, reported nothing: what the
    # compile does in this process is as unknown as after a signal.
    _assert_failed_precompile_backs_off(
        "the precompile subprocess exited before reporting a result (exit status 1)",
        _exit_with_a_status,
    )


def _back_off_with_sigchld_ignored() -> None:
    """Fork target: exits 0 when the reference backs off as well in a
    process that ignores SIGCHLD. The supervisor reports the signal."""
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        # The kernel runs on CPU, and a forked process cannot synchronize
        # the CUDA device that an earlier test initialized in its parent.
        with patch.object(benchmark_provider_module, "synchronize_device"):
            killed = signal.strsignal(signal.SIGKILL)
            _assert_failed_precompile_backs_off(
                f"the precompile subprocess died from signal 9 ({killed}) before "
                "reporting a result"
            )
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)


@pytest.mark.skipif(
    "fork" not in mp.get_all_start_methods(),
    reason="requires the fork start method",
)
def test_a_baseline_precompile_that_dies_backs_off_where_sigchld_is_ignored() -> None:
    # The supervisor owns the exit status, so this gets the same
    # diagnostic as a search with the default SIGCHLD disposition.
    process = mp.get_context("fork").Process(target=_back_off_with_sigchld_ignored)
    process.start()
    process.join(120)
    if process.is_alive():
        process.kill()
        process.join(60)
    assert process.exitcode == 0


def test_every_rank_backs_off_when_a_peer_rank_hits_the_deadline() -> None:
    # Ranks agree on the deadline as they do on a candidate's precompile: a
    # rank whose precompile finished still backs off when a peer's was
    # killed, so no rank runs a config its peers gave up.  The execution
    # default is killed on the peer and the reference takes over.  Each
    # attempt has two collectives: on its code generation, then on its
    # precompile.
    gathered: list[object] = []
    killed = (
        "compile exceeded autotune_compile_timeout=60s "
        "(HELION_AUTOTUNE_COMPILE_TIMEOUT) in the precompile subprocess, "
        "killed after 61.0s"
    )

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        peer = _BaselineAttemptFailure(killed, back_off=True, timed_out=True)
        return [obj, peer if len(gathered) == 2 else None]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
    ):
        provider, ran, log = _pool_provider(
            spec, autotune_precompile="fork", autotune_compile_timeout=60
        )
    try:
        assert gathered == [None] * 4
        assert ran == [32]
        assert torch.equal(provider._baseline_output, torch.full((4,), 32.0))
    finally:
        provider.cleanup()
    (fallback,) = log.warnings
    assert f"(on a peer rank, {killed})" in fallback
    assert fallback.endswith("retrying with the autotuning reference config")


def test_every_rank_fails_an_attempt_a_peer_rank_failed_before_its_run() -> None:
    # A rank-local failure ahead of the run -- an out-of-memory error on the
    # precompile's copy of the arguments, say -- fails the attempt on every
    # rank, as a killed precompile does: a rank that went on to clone the
    # arguments for the run (a rendezvous for symmetric memory) would wait
    # for the peer that gave the attempt up.  A failure a smaller config may
    # avoid backs every rank off; the execution default here, which falls
    # back to the reference.
    gathered: list[object] = []
    oom = _BaselineAttemptFailure(
        "OutOfMemoryError: CUDA out of memory",
        back_off=True,
        timed_out=False,
    )

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        # The execution default's precompile.
        return [obj, oom if len(gathered) == 2 else None]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
    ):
        provider, ran, log = _pool_provider(spec, autotune_precompile="fork")
    try:
        assert gathered == [None] * 4
        assert ran == [32]
    finally:
        provider.cleanup()
    (fallback,) = log.warnings
    assert "(on a peer rank, OutOfMemoryError: CUDA out of memory)" in fallback


def test_every_rank_stops_on_a_failure_a_peer_rank_cannot_back_off() -> None:
    # A peer's failure no config avoids (a bug) stops this rank's search too,
    # although its own precompile finished.
    peer = _BaselineAttemptFailure(
        "RuntimeError: a bug in the backend",
        back_off=False,
        timed_out=False,
    )
    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(
            benchmark_provider_module,
            "all_gather_object",
            lambda obj, process_group_name=None: [obj, peer],
        ),
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(spec, compiled=compiled, autotune_precompile="fork")
    assert (
        str(raised.value.__cause__)
        == "on a peer rank, RuntimeError: a bug in the backend"
    )
    assert compiled == [32]


def test_a_failed_baseline_removes_its_precompile_directory() -> None:
    # The baseline's attempts make the precompile directory (for their result
    # files); a provider whose construction raised has no caller to clean it
    # up, and the directory stayed until garbage collection (a
    # ResourceWarning).
    peer = _BaselineAttemptFailure(
        "RuntimeError: a bug in the backend", back_off=False, timed_out=False
    )
    made: list[tempfile.TemporaryDirectory[str]] = []
    make = tempfile.TemporaryDirectory

    def record(*args: Any, **kwargs: Any) -> tempfile.TemporaryDirectory[str]:
        made.append(make(*args, **kwargs))
        return made[-1]

    gathered: list[object] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        # The peer fails the reference after its precompile.
        return [obj, peer if len(gathered) == 2 else None]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
        patch.object(tempfile, "TemporaryDirectory", side_effect=record),
        pytest.raises(helion.exc.InvalidConfig),
    ):
        _pool_provider(spec, autotune_precompile="fork")
    assert made
    assert not [d.name for d in made if os.path.exists(d.name)]


def test_a_rank_shares_its_failed_baseline_precompile_with_its_peers() -> None:
    # This rank's precompile raises (an out-of-memory error, say): the rank
    # tells its peers how the attempt failed, so they fail it alike.
    gathered: list[object] = []
    creates = iter([RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")])

    def create(**kwargs: Any) -> PrecompileFuture:
        error = next(creates, None)
        if error is not None:
            raise error
        return _skip_precompile(**kwargs)

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        return [obj, None]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=create),
    ):
        provider, ran, _log = _pool_provider(spec, autotune_precompile="fork")
    try:
        assert gathered == [
            None,
            _BaselineAttemptFailure(
                "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
                # The provider's classifier raises every error.
                back_off=False,
                timed_out=False,
            ),
            None,
            None,
        ]
        assert ran == [32]
    finally:
        provider.cleanup()


def test_a_peer_ranks_failed_code_generation_keeps_this_rank_from_precompiling() -> (
    None
):
    # The ranks agree on an attempt's code generation before any of them
    # precompiles: the precompile's copy of the arguments rendezvouses
    # symmetric-memory tensors, a collective a peer whose code generation
    # failed would not join.  The execution default fails on the peer here:
    # this rank neither precompiles it nor copies its arguments for it, and
    # falls back to the reference with the peer.
    gathered: list[object] = []
    peer = _BaselineAttemptFailure(
        "InvalidConfig: too many registers",
        back_off=True,
        timed_out=False,
    )

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        return [obj, peer if len(gathered) == 1 else None]

    create = Mock(side_effect=_skip_precompile)
    reference = {"block_sizes": [32], "mode": "simt"}
    spec = _Spec(reference, {"block_sizes": [32], "mode": "mma"})
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", create),
        patch.object(
            benchmark_provider_module,
            "_clone_args",
            wraps=benchmark_provider_module._clone_args,
        ) as clone_args,
    ):
        provider, ran, log = _pool_provider(spec, autotune_precompile="fork")
    try:
        (precompiled,) = create.call_args_list
        assert precompiled.kwargs["config"] == helion.Config(**reference)
        # The reference's precompile copy and run clone, then the baseline's
        # copy of the arguments its run left.
        assert clone_args.call_count == 3
        assert gathered == [None] * 3 and ran == [32]
    finally:
        provider.cleanup()
    (fallback,) = log.warnings
    assert "(on a peer rank, InvalidConfig: too many registers)" in fallback


def test_samples_every_rank_refused_in_its_own_words_do_not_count() -> None:
    # With a precompile pool the ranks share how code generation went: a
    # rank whose refusal is worded otherwise than rank 0's fails the attempt
    # with rank 0's (``on_a_peer``), and its own refusal still leaves the
    # sample uncounted.  Both ranks refuse the reference, its three shrinks
    # and ten samples; the eleventh sample is the baseline.
    refused = _MAX_REFERENCE_BASELINE_ATTEMPTS + _MAX_SAMPLED_BASELINE_ATTEMPTS + 2
    peer_refusal = _BaselineAttemptFailure(
        "BackendUnsupported: Backend 'triton' does not support: rank 0's words",
        back_off=True,
    )
    peer_refused = False
    agreed: list[object] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        nonlocal peer_refused
        if obj is None or isinstance(obj, _BaselineAttemptFailure):
            # Code generation (or the precompile) went on rank 0 as here, its
            # refusals in other words; rank 0's failure, first, is shared.
            peer_refused = obj is not None
            return [peer_refusal if peer_refused else None, obj]
        agreed.append(obj)
        return [(not peer_refused, peer_refused), obj]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
        patch.object(
            LocalBenchmarkProvider,
            "_sampled_baseline_configs",
            lambda self, count, tried: (
                helion.Config(block_sizes=[64 + index], mode="simt")
                for index in range(count)
            ),
        ),
    ):
        provider, ran, _log = _pool_provider(
            spec,
            classify=lambda error: "warn",
            refused=refused,
            autotune_precompile="fork",
        )
    try:
        samples = refused - _MAX_REFERENCE_BASELINE_ATTEMPTS
        assert agreed == [(False, True)] * samples + [(True, False)]
        assert ran == [64 + samples]
    finally:
        provider.cleanup()


@pytest.mark.parametrize(
    ("here", "on_the_peer"),
    [(True, False), (False, True), (True, True)],
    ids=["here", "on-the-peer", "on-every-rank"],
)
def test_a_compile_error_a_precompile_reports_on_some_ranks_backs_them_all_off(
    here: bool, on_the_peer: bool
) -> None:
    # A precompile that reports a compile error leaves the attempt to its
    # run, which repeats the compile in-process and reports the error, as
    # without a precompile -- where every rank's precompile reports one.
    # Where a peer's finished, the rank whose compile failed would give the
    # run up while its peers launch it and wait for it: every rank backs
    # off, here the execution default to the reference.
    error = RuntimeError("out of resources: shared memory")
    gathered: list[object] = []
    reported = _BaselineAttemptFailure(
        f"RuntimeError: {error}",
        # The provider's classifier raises every error.
        back_off=False,
        timed_out=False,
        reported=True,
    )
    creates = iter([error if here else None])

    def create(**kwargs: Any) -> PrecompileFuture:
        failed = next(creates, None)
        if failed is None:
            return _skip_precompile(**kwargs)
        return PrecompileFuture.skip(
            kwargs["ctx"], kwargs["config"], False, prepare_error=failed
        )

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        # The execution default's precompile.
        return [obj, reported if on_the_peer and len(gathered) == 2 else None]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "mma"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=create),
    ):
        provider, ran, log = _pool_provider(spec, autotune_precompile="fork")
    try:
        assert gathered[1] == (reported if here else None)
        if here and on_the_peer:
            # The default ran, then the reference, which agrees with it.
            assert ran == [32, 32] and log.warnings == []
            return
        assert ran == [32]
    finally:
        provider.cleanup()
    (fallback,) = log.warnings
    assert f"({'on a peer rank, ' * on_the_peer}RuntimeError: {error})" in fallback
    assert fallback.endswith("retrying with the autotuning reference config")


@pytest.mark.parametrize(
    ("classification", "back_off"), [("debug", True), ("raise", False)]
)
def test_a_precompile_childs_error_backs_off_as_the_child_classified_it(
    classification: str, back_off: bool
) -> None:
    # The child's error arrives as a stand-in of its class, which no type
    # rule matches.  Classified here, an OutOfResources error whose message
    # the expected-error pattern misses reads as a bug, so a rank reporting
    # it and a rank with a real bug count as alike, and the attempt goes to
    # their runs, which decide apart (one backs off, the other stops).
    error = RemoteError(
        exc_type="OutOfResources",
        exc_module="triton.runtime.errors",
        message="out of resource: registers, Required: 70000, Hardware limit: 65536",
        traceback=None,
        classification=classification,
    ).to_exception()
    provider = SimpleNamespace(
        config_spec=SimpleNamespace(
            backend=SimpleNamespace(classify_autotune_exception=lambda error: None)
        )
    )
    assert (
        LocalBenchmarkProvider._can_back_off_baseline(provider, error)  # pyrefly: ignore[bad-argument-type]
        is back_off
    )


@pytest.mark.parametrize("severe_here", [True, False], ids=["here", "on-the-peer"])
def test_compile_errors_the_ranks_classify_apart_stop_every_rank(
    severe_here: bool,
) -> None:
    # Every rank's precompile reported a compile error, but the ranks would
    # handle theirs apart: one a smaller config may avoid (out of resources),
    # the other a bug.  Left to its run, each rank would decide alone -- one
    # backing off into the next attempt's collectives, the other stopping --
    # and the search would hang: every rank stops, here at the reference.
    bug = RuntimeError("a bug in the backend")
    resources = RuntimeError("out of resources: shared memory")
    here, peer_error = (bug, resources) if severe_here else (resources, bug)
    peer = _BaselineAttemptFailure(
        f"RuntimeError: {peer_error}",
        back_off=severe_here,
        timed_out=False,
        reported=True,
    )
    creates = iter([here])

    def create(**kwargs: Any) -> PrecompileFuture:
        failed = next(creates, None)
        if failed is None:
            return _skip_precompile(**kwargs)
        return PrecompileFuture.skip(
            kwargs["ctx"], kwargs["config"], False, prepare_error=failed
        )

    gathered: list[object] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        # The reference's precompile.
        return [obj, peer if len(gathered) == 2 else None]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=create),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(
            spec,
            classify=lambda error: "raise" if error is bug else "warn",
            autotune_precompile="fork",
        )
    assert gathered[1] == peer._replace(
        reason=f"RuntimeError: {here}", back_off=not severe_here
    )
    assert str(raised.value.__cause__) == (
        "RuntimeError: a bug in the backend"
        if severe_here
        else "on a peer rank, RuntimeError: a bug in the backend"
    )


def _timed_out_precompile(**kwargs: Any) -> PrecompileFuture:
    """``PrecompileFuture.create`` for a precompile killed at a 60 s deadline,
    without the wait."""
    future = PrecompileFuture.skip(kwargs["ctx"], kwargs["config"], False)
    future.timeout = 60
    future.failure_reason = "timeout"
    return future


@pytest.mark.parametrize("mode", ["fork", "spawn"])
def test_precompile_releases_cyclic_copies_before_shrink_and_run(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    record = _Record(torch.zeros(4))
    record.callback = lambda: record

    def create(**kwargs: Any) -> PrecompileFuture:
        if kwargs["config"].block_sizes == [8]:
            return _timed_out_precompile(**kwargs)
        return _skip_precompile(**kwargs)

    monkeypatch.setattr(PrecompileFuture, "create", staticmethod(create))
    monkeypatch.setattr(LocalBenchmarkProvider, "_save_kernel_args", lambda *args: None)

    def compute() -> None:
        provider, ran, _log = _pool_provider(
            spec, args=(record.tensor, record.callback), autotune_precompile=mode
        )
        try:
            assert ran == [4]
        finally:
            provider.cleanup()

    alive = _clones_alive_at_each_clone(monkeypatch, compute)
    # A fork clones per precompile, a spawn writes the arguments once.
    # The run's clone stays alive while taking the final snapshot.
    assert alive == ([0, 0, 0, 1] if mode == "fork" else [0, 0, 1])


def test_the_compile_ahead_frees_its_copies_before_the_launch_makes_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only the collector frees a record whose callback returns the record.
    record = _Record(torch.zeros(4))
    record.callback = lambda: record
    config = helion.Config(block_sizes=[8])
    provider, ran, _ = _pool_provider(
        _Spec(config.config, config.config),
        args=(record.tensor, record.callback),
        autotune_precompile=None,
    )
    provider.mutated_arg_indices = [0]
    monkeypatch.setattr(benchmark_provider_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(benchmark_provider_module, "synchronize_device", lambda: None)
    compiles = iter([RuntimeError("PassManager::run failed"), None])
    monkeypatch.setattr(
        benchmark_provider_module, "_triton_compile", lambda *args: next(compiles)
    )
    monkeypatch.setattr(
        provider, "_validate_against_baseline", lambda *args: False, raising=False
    )
    provider.settings.autotune_accuracy_check = True
    fn = provider.kernel.compile_config(config)
    ran.clear()
    alive = _clones_alive_at_each_clone(
        monkeypatch, lambda: [provider._benchmark_function(config, fn) for _ in "ab"]
    )
    # The step's for a config that fails to compile, then the step's and the launch's.
    assert (ran, alive) == ([8], [0, 0, 0])


def test_failed_spawn_save_releases_the_shape_matched_copy(tmp_path: Path) -> None:
    config = helion.Config(block_sizes=[8])
    record = _Record(torch.zeros(4))
    record.callback = lambda: record
    spec = _Spec(config.config, config.config)
    provider, _, _ = _pool_provider(
        spec, args=(record.tensor, record.callback), autotune_precompile=None
    )
    provider.settings.autotune_precompile = "spawn"
    provider._precompile_args_path = provider._precompile_baseline_path = str(
        tmp_path / "args.pt"
    )
    provider._subprocess_benchmark_enabled = lambda: True
    provider._shape_matched_baseline_templates = lambda cfg: [cfg]
    refs = []

    def no_space(args: Any, path: str) -> None:
        refs.append(weakref.ref(args[0]))
        raise OSError(errno.ENOSPC, "no space")

    provider._save_kernel_args = no_space
    collecting = gc.isenabled()
    gc.disable()
    try:
        assert (
            provider._compute_shape_matched_baseline_in_worker(
                config, (8,), str(tmp_path / "out.pt")
            )
            is False
        )
        assert refs[0]() is None
    finally:
        if collecting:
            gc.enable()
        provider.cleanup()


@pytest.mark.parametrize("check", ["worker", "in_process", "fallback"])
def test_unconfirmed_spawn_in_shape_matched_accuracy_check_aborts_search(
    tmp_path: Path,
    check: str,
) -> None:
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    provider, ran, _ = _pool_provider(spec, autotune_precompile=None)
    candidate = helion.Config(block_sizes=[4])
    failure = _PrecompileWorkerUnkillable("compiler remained alive")
    try:
        provider.settings.autotune_precompile = "spawn"
        provider.settings.autotune_accuracy_check = True
        provider.settings.autotune_ignore_errors = True
        provider._precompile_args_path = str(tmp_path / "args.pt")
        provider._precompile_baseline_path = str(tmp_path / "baseline.pt")
        provider._output_shape_block_indices = (0,)
        provider._primary_baseline_shape_key = (8,)
        provider._subprocess_benchmark_enabled = lambda: check != "in_process"
        if check == "fallback":
            provider.settings.autotune_baseline_accuracy_check_fn = Mock()
        provider._shape_matched_baseline_templates = lambda config: [config]
        spec.backend.output_block_sizes = lambda spec, cfg, indices: (
            cfg.block_sizes,
            {},
        )
        with (
            patch.object(provider, "_timeout_retry_repetitions", return_value=None),
            patch.object(provider, "_run_candidate_benchmark_job", return_value=1.0),
            patch.object(
                provider, "_run_baseline_precompile", side_effect=failure
            ) as precompile,
            patch.object(provider, "_get_benchmark_worker") as worker,
            pytest.raises(_PrecompileWorkerUnkillable) as caught,
        ):
            provider._benchmark_function(candidate, lambda x: x)
        assert caught.value is failure
        assert precompile.call_count == 1 and precompile.call_args.args[0] == candidate
        assert ran == [8]
        worker.assert_not_called()
        assert provider._autotune_metrics.num_worker_failures == 0
        assert provider._autotune_metrics.num_compile_failures == 0
    finally:
        provider.cleanup()


def test_fork_preparation_preserves_the_callers_exception() -> None:
    spec = _Spec({"block_sizes": [8]}, {"block_sizes": [8]})
    try:
        raise LookupError("caller")
    except LookupError as handled:
        provider, _, _ = _pool_provider(spec, autotune_precompile="fork")
        try:
            assert handled.__traceback__ is not None
        finally:
            provider.cleanup()


def test_a_reference_past_the_deadline_halves_all_of_its_block_sizes() -> None:
    # Each attempt past the deadline waits it out, so the next one has a tile of a
    # fourth of the elements. Halved one at a time, four attempts would end at [8, 16].
    spec = _Spec({"block_sizes": [32, 32]}, {"block_sizes": [32, 32]})
    tried = []

    def create(**kwargs: Any) -> PrecompileFuture:
        tried.append(kwargs["config"].block_sizes)
        if tried[-1] == [4, 4]:
            return _skip_precompile(**kwargs)
        return _timed_out_precompile(**kwargs)

    with patch.object(PrecompileFuture, "create", side_effect=create):
        provider, ran, _log = _pool_provider(
            spec, autotune_precompile="fork", autotune_compile_timeout=60
        )
    try:
        assert tried == [[32, 32], [16, 16], [8, 8], [4, 4]] and ran == [4]
    finally:
        provider.cleanup()


def _on_two_ranks(build: Callable[[int], Any]) -> list[Any]:
    """What ``build(rank)`` gives, or raises, on two ranks. They are threads whose
    gathers meet, so each has to gather as often as the other."""
    meet = threading.Barrier(2, timeout=30)
    slots: list[object] = [None, None]
    results: list[Any] = [None, None]
    own = threading.local()

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        slots[own.rank] = obj
        meet.wait()
        gathered = [*slots]
        meet.wait()
        return gathered

    def run(rank: int) -> None:
        own.rank = rank
        try:
            results[rank] = build(rank)
        except Exception as e:
            results[rank] = e

    module = benchmark_provider_module
    with (
        patch.object(module, "all_gather_object", all_gather_object),
        patch.object(module.dist, "is_initialized", lambda: True),
    ):
        ranks = [threading.Thread(target=run, args=(rank,)) for rank in range(2)]
        for thread in ranks:
            thread.start()
        for thread in ranks:
            thread.join()
    return results


@pytest.mark.parametrize("precompile", ["fork", None])
def test_every_rank_backs_off_when_a_launch_fails_on_one_rank(
    precompile: str | None,
) -> None:
    # With a pool the first compile times out and halves both block sizes.
    # Either way the first launch runs out of memory on one rank. A retry
    # on that rank alone would gather with a peer done with the baseline.
    size = 32 if precompile else 16
    spec = _Spec({"block_sizes": [size, size]}, {"block_sizes": [size, size]})

    def create(**kwargs: Any) -> PrecompileFuture:
        if kwargs["config"].block_sizes == [32, 32]:
            return _timed_out_precompile(**kwargs)
        return _skip_precompile(**kwargs)

    def build(rank: int) -> tuple[LocalBenchmarkProvider, list[int], _Log]:
        attempts = 0

        def launch(size: int) -> None:
            nonlocal attempts
            attempts += 1
            if rank == 0 and attempts == 1:
                raise torch.OutOfMemoryError("CUDA out of memory")

        return _pool_provider(
            spec,
            classify=lambda error: "skip",
            launch=launch,
            process_group_name="ring",
            autotune_precompile=precompile,
            autotune_compile_timeout=60,
        )

    with patch.object(PrecompileFuture, "create", side_effect=create):
        ranks = _on_two_ranks(build)
    for rank, result in enumerate(ranks):
        assert not isinstance(result, Exception), result
        provider, ran, log = result
        try:
            assert ran == ([16] if rank == 0 else [16, 16])
            assert provider._last_baseline_config.block_sizes == [8, 16]
            assert ("on a peer rank" in log.warnings[-2]) is (rank == 1)
        finally:
            provider.cleanup()


@pytest.mark.parametrize("precompile", ["fork", None])
def test_every_rank_leaves_a_default_that_one_rank_cannot_launch(
    precompile: str | None,
) -> None:
    # The execution default has no smaller config. Else one rank would judge the
    # candidates by the reference config, and the other by the default.
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )

    def build(rank: int) -> tuple[LocalBenchmarkProvider, list[int], _Log]:
        def launch(size: int) -> None:
            if rank == 0 and size == 64:
                raise torch.OutOfMemoryError("CUDA out of memory")

        return _pool_provider(
            spec,
            classify=lambda error: "skip",
            launch=launch,
            process_group_name="ring",
            autotune_precompile=precompile,
        )

    with patch.object(PrecompileFuture, "create", side_effect=_skip_precompile):
        ranks = _on_two_ranks(build)
    for rank, result in enumerate(ranks):
        assert not isinstance(result, Exception), result
        provider, ran, log = result
        try:
            assert ran == ([32] if rank == 0 else [64, 32])
            assert provider._last_baseline_config.block_sizes == [32]
            assert ("on a peer rank" in log.warnings[-1]) is (rank == 1)
        finally:
            provider.cleanup()


def test_every_rank_stops_when_one_cannot_copy_the_arguments() -> None:
    # A smaller config copies the same arguments. No rank launches the kernel alone.
    spec = _Spec({"block_sizes": [32, 32]}, {"block_sizes": [32, 32]})
    clone, left = benchmark_provider_module._clone_args, threading.local()
    ran: list[int] = []

    def clone_args(*args: Any, **kwargs: Any) -> Any:
        left.copies -= 1
        if left.copies < 0:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return clone(*args, **kwargs)

    def build(rank: int) -> object:
        # The first copy is the precompile's.
        left.copies = 1 if rank == 0 else 2
        return _pool_provider(
            spec,
            classify=lambda error: "skip",
            launch=ran.append,
            process_group_name="ring",
            autotune_precompile="fork",
        )

    with (
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
        patch.object(benchmark_provider_module, "_clone_args", clone_args),
    ):
        own, on_the_peer = _on_two_ranks(build)
    assert isinstance(own, torch.OutOfMemoryError) and not ran
    assert isinstance(on_the_peer, helion.exc.AutotuneError)
    assert str(on_the_peer) == "on a peer rank, OutOfMemoryError: CUDA out of memory"


def test_a_reference_whose_compile_crashes_halves_one_block_size() -> None:
    # Only a compile past the deadline costs all of it. After any other failure, the
    # next config is the largest of the smaller ones.
    spec = _Spec({"block_sizes": [32, 32]}, {"block_sizes": [32, 32]})
    tried = []

    def create(**kwargs: Any) -> PrecompileFuture:
        tried.append(kwargs["config"].block_sizes)
        if tried[-1] == [32, 32]:
            return _timed_out_precompile(**kwargs)
        if tried[-1] == [16, 16]:
            crashed = PrecompileFuture.skip(kwargs["ctx"], kwargs["config"], False)
            crashed.died_without_result = True
            crashed.exit_signal = signal.SIGSEGV
            return crashed
        return _skip_precompile(**kwargs)

    with patch.object(PrecompileFuture, "create", side_effect=create):
        provider, ran, _log = _pool_provider(
            spec, autotune_precompile="fork", autotune_compile_timeout=60
        )
    try:
        assert tried == [[32, 32], [16, 16], [8, 16]] and ran == [16]
    finally:
        provider.cleanup()


def test_a_reference_past_the_deadline_at_every_block_size_tries_no_samples() -> None:
    # Every block size of the reference compiled past the deadline: a
    # sampled config is no likelier to compile in time, and each would wait
    # out the deadline again, so the search stops at once, its error naming
    # the setting to raise.
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    compiled: list[int] = []
    with (
        patch.object(PrecompileFuture, "create", side_effect=_timed_out_precompile),
        patch.object(
            LocalBenchmarkProvider,
            "_sampled_baseline_configs",
            side_effect=AssertionError("sampled a baseline config"),
        ),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(
            spec,
            compiled=compiled,
            autotune_precompile="fork",
            autotune_compile_timeout=60,
        )
    assert compiled == [32, 16, 8, 4]
    assert (
        "A compile past autotune_compile_timeout=60s was killed: set "
        "HELION_AUTOTUNE_COMPILE_TIMEOUT higher if the kernel's compile needs longer."
    ) in str(raised.value)
    assert "compile exceeded autotune_compile_timeout=60s" in str(
        raised.value.__cause__
    )


@pytest.mark.parametrize(
    ("precompile", "pool"),
    [(None, True), ("fork", False)],
    ids=["precompile-off", "backend-without-a-pool"],
)
def test_without_a_precompile_pool_the_baseline_compiles_in_process(
    precompile: str | None, pool: bool
) -> None:
    # Precompilation off, or a backend without a precompile pool (CuTe: its
    # DSL compiles at the first call, which candidates make in the benchmark
    # worker under its compile deadline): the baseline compiles and runs in
    # this process as before, without a subprocess or a deadline.
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    create = Mock(side_effect=_skip_precompile)
    with patch.object(PrecompileFuture, "create", create):
        provider, ran, log = _pool_provider(
            spec, pool=pool, autotune_precompile=precompile
        )
    try:
        create.assert_not_called()
        assert ran == [32] and not log.warnings
    finally:
        provider.cleanup()


def test_a_kernel_that_writes_no_argument_keeps_no_copy_of_them() -> None:
    # The arguments as the baseline left them serve the accuracy check of
    # the ones it wrote.  A provider keeps none for a kernel that writes
    # none: they were the baseline's whole clone, held for the search.
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    provider, ran, _log = _pool_provider(spec, pool=False, autotune_precompile=None)
    try:
        assert ran == [32]
        assert list(provider.mutated_arg_indices) == []
        assert provider._baseline_post_args is None
    finally:
        provider.cleanup()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_worker_snapshot_is_restored_only_for_a_local_check(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
        torch.add(x, y, out=out)

    x = torch.ones(3, 17, dtype=dtype).t()
    y = torch.ones(3, dtype=dtype)
    out = torch.zeros_like(x)
    provider, _, _ = _pool_provider(
        _Spec({"block_sizes": [8]}, {"block_sizes": [8]}),
        args=(x, y, out),
        pool=False,
        autotune_baseline_fn=write,
    )
    try:
        provider.settings.autotune_accuracy_check = True
        # Exercise the CUDA provider's lifetime on CPU tensors.
        provider.kernel.env.device = torch.device("cuda")
        assert list(provider.mutated_arg_indices) == [2]
        assert provider._baseline_post_args is not None
        copies = [weakref.ref(arg) for arg in provider._baseline_post_args]
        with (
            patch.object(provider, "_subprocess_benchmark_enabled", return_value=True),
            patch.object(torch.cuda, "empty_cache") as release,
        ):
            provider.setup()
        release.assert_called_once()
        assert all(ref() is None for ref in copies)
        assert provider._precompile_baseline_post_args_path is not None

        config = helion.Config(block_sizes=[8])
        args = (x, y, x + y)
        monkeypatch.setenv("CHECK_INPUT_ACCURACY", "0")
        assert provider._validate_against_baseline(config, None, args)
        assert provider._baseline_post_args is None
        monkeypatch.setenv("CHECK_INPUT_ACCURACY", "1")
        assert provider._validate_against_baseline(config, None, args)
        restored = provider._baseline_post_args
        assert restored is not None
        restored_ref = weakref.ref(restored[2])
        del restored
        for changed in (args[0], args[2]):
            changed[-1, -1] += 1
            assert not provider._validate_against_baseline(config, None, args)
            changed[-1, -1] -= 1
        assert provider._baseline_post_args is not None
        assert provider._baseline_post_args[2] is restored_ref()
    finally:
        provider.cleanup()
    # Collect the failed comparisons' traceback cycles. A process-wide
    # loader cache would still hold the snapshot.
    gc.collect()
    assert restored_ref() is None


def test_worker_snapshot_shared_by_shape_matched_baselines_stays_local() -> None:
    def write(x: torch.Tensor) -> None:
        x.add_(1)

    provider, _, _ = _pool_provider(
        _Spec({"block_sizes": [8]}, {"block_sizes": [8]}),
        pool=False,
        autotune_baseline_fn=write,
    )
    try:
        provider.settings.autotune_accuracy_check = True
        provider.kernel.env.device = torch.device("cuda")
        provider._output_shape_block_indices = (0,)
        snapshot = provider._baseline_post_args
        assert snapshot is not None
        with patch.object(provider, "_subprocess_benchmark_enabled", return_value=True):
            provider.setup()
        assert provider._precompile_baseline_post_args_path is not None
        assert provider._baseline_post_args is snapshot
    finally:
        provider.cleanup()


def test_a_read_only_cyclic_baseline_leaves_no_clone_after_construction() -> None:
    record = _Record(torch.zeros(4))
    record.callback = lambda: record
    refs = []

    def read(x: torch.Tensor, callback: Callable[[], _Record]) -> torch.Tensor:
        refs.append(weakref.ref(x))
        assert x is callback().tensor
        return x + 1

    collecting = gc.isenabled()
    gc.disable()
    try:
        provider, _, _ = _pool_provider(
            _Spec({"block_sizes": [8]}, {"block_sizes": [8]}),
            args=(record.tensor, record.callback),
            pool=False,
            autotune_baseline_fn=read,
        )
        try:
            assert provider._baseline_post_args is None
            assert refs[0]() is None
        finally:
            provider.cleanup()
    finally:
        if collecting:
            gc.enable()


def test_a_spawned_baseline_precompile_loads_the_arguments_as_cloned() -> None:
    # Triton and CuTe specialize on a pointer's alignment.  The attempt runs on
    # a clone of the arguments, which gives a lone contiguous view such as
    # x[1:5] a storage without the rest of x, as far from 32 bytes as the view
    # (a clone on other devices starts at such a multiple), while the candidates'
    # arguments file keeps all of x.  The spawned precompile loads a file of the
    # clone: where the two differ, the child would compile another
    # specialization than the run's, which the run would then
    # compile in-process without the deadline.  The file is written once for
    # all attempts -- the promoted default's and the reference's here -- and
    # removed with the baseline computed (a full copy of the arguments, in
    # host memory on a tmpfs), and setup() writes the candidates' file as
    # before.
    loaded: list[tuple[str, torch.Tensor]] = []

    def create(**kwargs: Any) -> PrecompileFuture:
        path = kwargs["args_path"]
        loaded.append((path, *torch.load(path)))
        return _skip_precompile(**kwargs)

    view = torch.arange(8.0)[1:5]
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "mma"}
    )
    with (
        patch.object(PrecompileFuture, "create", side_effect=create),
        patch.object(
            LocalBenchmarkProvider,
            "_save_kernel_args",
            autospec=True,
            side_effect=LocalBenchmarkProvider._save_kernel_args,
        ) as save_kernel_args,
    ):
        provider, ran, _log = _pool_provider(
            spec,
            args=(view,),
            autotune_precompile="spawn",
            autotune_benchmark_subprocess=False,
        )
    try:
        assert ran == [32, 32]
        (path, clone), (again, _) = loaded
        assert again == path and save_kernel_args.call_count == 1
        assert torch.equal(clone, view) and clone.storage_offset() == 1
        assert clone.data_ptr() % 32 == view.data_ptr() % 32
        assert clone.untyped_storage().nbytes() == view.nbytes + 4
        assert not os.path.exists(path)
        assert provider._baseline_precompile_args is None
        provider.setup()
        assert provider._precompile_args_path is not None
        (candidates,) = torch.load(provider._precompile_args_path)
        assert torch.equal(candidates, view) and candidates.storage_offset() == 1
        assert candidates.untyped_storage().nbytes() == view.untyped_storage().nbytes()
    finally:
        provider.cleanup()


@pytest.mark.parametrize("group", [None, "ranks"])
def test_a_failed_arguments_file_is_not_retried_within_a_baseline(
    group: str | None,
) -> None:
    # Copying the arguments for the file rendezvouses symmetric-memory
    # tensors: a rank whose copy or write raised (a full disk, say) must not
    # try again on a later attempt, where its peers, which wrote theirs,
    # would not join the copy's rendezvous.  The rank's spawned precompiles
    # are skipped instead.
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    provider, _ran, _log = _pool_provider(spec)
    try:
        provider.kernel.env.process_group_name = group
        with (
            patch.object(
                provider,
                "_save_kernel_args",
                side_effect=OSError(errno.ENOSPC, "No space left on device"),
            ) as save_kernel_args,
            patch.object(
                benchmark_provider_module,
                "_clone_args",
                wraps=benchmark_provider_module._clone_args,
            ) as clone_args,
        ):
            with pytest.raises(OSError, match="No space left on device"):
                provider._baseline_precompile_args_path()
            assert provider._baseline_precompile_args_path() is None
            assert save_kernel_args.call_count == clone_args.call_count == 1
        # For the next shape, peers that wrote a file drop it and will
        # copy again. Without peers a failed write stays cached.
        provider._drop_baseline_precompile_args()
        path = provider._baseline_precompile_args_path()
        if group is None:
            assert path is None
        else:
            assert path is not None and os.path.isfile(path)
    finally:
        provider.cleanup()


def test_a_spawned_baseline_precompile_without_its_arguments_file_is_skipped() -> None:
    # Arguments the file cannot hold leave the baseline's spawned precompile
    # out, and the attempt compiles in-process, as before the baseline had
    # a precompile.  The provider remembers the failed write without the
    # error, whose traceback would keep a copy of the arguments alive, and
    # does not try it again.
    create = Mock(side_effect=_skip_precompile)
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(PrecompileFuture, "create", create),
        patch.object(
            LocalBenchmarkProvider,
            "_save_kernel_args",
            return_value=TypeError("cannot pickle 'generator' object"),
        ) as save_kernel_args,
    ):
        provider, ran, _log = _pool_provider(
            spec, autotune_precompile="spawn", autotune_benchmark_subprocess=False
        )
        try:
            create.assert_not_called()
            assert ran == [32]
            assert provider._baseline_precompile_args is False
            assert provider._baseline_precompile_args_path() is None
            save_kernel_args.assert_called_once()
        finally:
            provider.cleanup()


def test_an_unrecoverable_error_from_the_baseline_precompile_stops_the_search() -> None:
    # A fork precompile runs the host code to find the launch, as a
    # candidate's does, and raises an unrecoverable runtime error from it:
    # the device may be in a bad state.  The attempt fails with it at once --
    # before the ranks' collective on the precompile (the one on code
    # generation came first), and with no argument clone of its own or run
    # in-process -- and the search stops with the error naming the config it
    # failed, as for an attempt that ran.
    error = RuntimeError("CUDA error: an illegal memory access was encountered")
    gathered: list[object] = []
    compiled: list[int] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        return [obj]

    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(
            benchmark_provider_module,
            "_clone_args",
            wraps=benchmark_provider_module._clone_args,
        ) as clone_args,
        patch(
            "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
            side_effect=error,
        ),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(spec, compiled=compiled, autotune_precompile="fork")
    assert raised.value.__cause__ is error
    assert compiled == [32] and gathered == [None]
    # The one copy is the precompile's, for the host code it ran.
    assert clone_args.call_count == 1


def test_an_unrecoverable_error_from_a_spawned_baseline_precompile_stops_the_search() -> (
    None
):
    # A spawned precompile runs the kernel and synchronizes, so its child can
    # report an illegal memory access.  It happened on the child's device
    # context, not this process's, so the rank shares it with its peers (here
    # one whose precompile finished): the attempt fails on every rank and
    # every rank stops, where a rank that stopped alone would leave its peers
    # waiting in the collective.  No rank clones the arguments for a run in
    # its process, which would repeat the error there.  The child is the
    # spawned one's, started by a fork to save the interpreter's start.
    fn_spec = SerializedCompiledFunction(
        function_name="call",
        source_code=(
            "def call(*args):\n"
            "    raise RuntimeError("
            "'CUDA error: an illegal memory access was encountered')\n"
        ),
        filename="<spawned baseline precompile>",
        module_name=None,
    )

    def create(**kwargs: Any) -> PrecompileFuture:
        process = SupervisedWorker(
            "fork",
            target=_run_kernel_in_subprocess_spawn,
            args=(fn_spec, kwargs["args_path"], kwargs["result_path"], "@test"),
        )
        return PrecompileFuture(
            ctx=kwargs["ctx"],
            config=kwargs["config"],
            process=process,
            timeout=30,
            result_path=kwargs["result_path"],
        )

    gathered: list[object] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        return [obj, None]

    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        patch.object(PrecompileFuture, "create", side_effect=create),
        patch("helion.autotuner.precompile_future.synchronize_device"),
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(
            benchmark_provider_module,
            "_clone_args",
            wraps=benchmark_provider_module._clone_args,
        ) as clone_args,
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(
            spec,
            compiled=compiled,
            autotune_precompile="spawn",
            autotune_benchmark_subprocess=False,
        )
    assert "illegal memory access" in str(raised.value.__cause__)
    assert compiled == [32]
    # The one copy is the spawned precompile's arguments file.
    assert clone_args.call_count == 1
    # Code generation went well; the precompile's failure is shared.
    no_failure, shared = gathered
    assert no_failure is None
    assert isinstance(shared, _BaselineAttemptFailure)
    assert not shared.back_off and "illegal memory access" in shared.reason


def test_every_rank_stops_on_an_unrecoverable_error_a_peers_precompile_reports() -> (
    None
):
    # The peer side of the test above: a peer's spawned precompile reported
    # an illegal memory access for the execution default, whose own
    # precompile finished here.  This rank stops too -- it does not fall back
    # to the reference config, which would leave the peer alone -- without
    # cloning the arguments for a run.
    peer = _BaselineAttemptFailure(
        "RuntimeError: CUDA error: an illegal memory access was encountered",
        back_off=False,
    )
    gathered: list[object] = []

    def all_gather_object(
        obj: object, process_group_name: str | None = None
    ) -> list[object]:
        gathered.append(obj)
        # The execution default's precompile.
        return [obj, peer if len(gathered) == 2 else None]

    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", all_gather_object),
        patch.object(PrecompileFuture, "create", side_effect=_skip_precompile),
        patch.object(
            benchmark_provider_module,
            "_clone_args",
            wraps=benchmark_provider_module._clone_args,
        ) as clone_args,
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Execution default failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(spec, compiled=compiled, autotune_precompile="fork")
    assert str(raised.value.__cause__) == f"on a peer rank, {peer.reason}"
    assert compiled == [64]
    assert gathered == [None, None]
    # The fork precompile's copy of the arguments, and no run's.
    assert clone_args.call_count == 1


def _child_compile_error(*args: object, **kwargs: object) -> Callable[[], None]:
    """``_prepare_precompiler_for_fork`` for a config whose compile fails in
    the fork child with an error the classifier does not expect."""

    def compile_in_child() -> None:
        raise RuntimeError("unsupported op")

    return compile_in_child


@pytest.mark.parametrize(
    ("precompile", "prepare"),
    [
        # The compiled config reaches no Triton launch to intercept, as the
        # stand-ins of the promoted-default tests in test_autotuner_accuracy.
        ("fork", None),
        ("fork", _child_compile_error),
        # A nested function cannot be serialized for a spawned precompile.
        ("spawn", None),
    ],
    ids=["no-launch-to-intercept", "compile-error-in-the-child", "cannot-serialize"],
)
def test_a_failed_baseline_precompile_reports_nothing(
    precompile: str, prepare: Callable[..., Callable[[], None]] | None
) -> None:
    # The attempt's run that follows reports a failure the precompile
    # shares, so the precompile reports nothing: it only tells whether the
    # compile finished, outran the deadline or crashed.  Reporting it there
    # too would warn, with a traceback, about a callable that reaches no
    # launch, and report a compile error twice.
    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        contextlib.nullcontext()
        if prepare is None
        else patch(
            "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
            side_effect=prepare,
        )
    ):
        provider, ran, log = _pool_provider(
            spec,
            compiled=compiled,
            autotune_precompile=precompile,
            autotune_benchmark_subprocess=False,
        )
    try:
        assert compiled == [32] and ran == [32]
        assert log.warnings == []
    finally:
        provider.cleanup()


@contextlib.contextmanager
def _baseline_precompile_start_raises(
    error: Exception, *, in_supervisor: bool = False
) -> Iterator[None]:
    """A fork precompile of the baseline whose process start raises
    ``error``."""
    with (
        patch(
            "helion.autotuner.precompile_future._prepare_precompiler_for_fork",
            side_effect=lambda *args, **kwargs: lambda: None,
        ),
        patch("helion.autotuner.process_utils._fork_worker", side_effect=error)
        if in_supervisor
        else patch.object(PrecompileFuture, "start", side_effect=error),
        patch(
            "helion.autotuner.process_utils._supports_group_pidfds", return_value=False
        ),
    ):
        yield


@pytest.mark.parametrize("peer", [False, True])
def test_unconfirmed_spawn_stops_baseline_fallback_on_all_ranks(peer: bool) -> None:
    failure = _PrecompileWorkerUnkillable("unconfirmed exit")
    gathered = []

    def gather(obj: object, process_group_name: str | None) -> list[object]:
        gathered.append(obj)
        if peer and len(gathered) == 2:
            return [obj, _BaselineAttemptFailure.of(failure, False)]
        return [obj, None]

    compiled: list[int] = []
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [64], "mode": "mma"}
    )
    with (
        patch.object(benchmark_provider_module, "all_gather_object", gather),
        patch.object(
            LocalBenchmarkProvider,
            "_run_baseline_precompile",
            side_effect=None if peer else failure,
            return_value=(None, None),
        ),
        pytest.raises(_PrecompileWorkerUnkillable, match="unconfirmed exit"),
    ):
        _pool_provider(
            spec,
            compiled=compiled,
            autotune_precompile="spawn",
            autotune_benchmark_subprocess=False,
            autotune_ignore_errors=True,
        )
    assert compiled == [64]
    assert len(gathered) == 2
    if not peer:
        assert gathered[1] == _BaselineAttemptFailure.of(failure, False)


@pytest.mark.parametrize("in_supervisor", [False, True])
def test_a_baseline_precompile_the_system_cannot_start_compiles_in_process(
    in_supervisor: bool,
) -> None:
    # A fork the system refuses (no memory or process slots for it) leaves
    # the attempt to compile in-process without the deadline.
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with _baseline_precompile_start_raises(
        OSError(errno.EAGAIN, "Resource temporarily unavailable"),
        in_supervisor=in_supervisor,
    ):
        provider, ran, log = _pool_provider(spec, autotune_precompile="fork")
    try:
        assert ran == [32] and log.warnings == []
    finally:
        provider.cleanup()


def test_another_error_of_the_baseline_precompile_fails_the_attempt() -> None:
    # Any other error from the precompile path is the attempt's failure,
    # rather than turning the deadline off unnoticed.
    error = RuntimeError("a bug in the precompile path")
    spec = _Spec(
        {"block_sizes": [32], "mode": "simt"}, {"block_sizes": [32], "mode": "simt"}
    )
    with (
        _baseline_precompile_start_raises(error),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="Autotuning reference config failed while computing baseline",
        ) as raised,
    ):
        _pool_provider(spec, autotune_precompile="fork")
    assert raised.value.__cause__ is error


class TestNanAccuracy(unittest.TestCase):
    """``accuracy.assert_close`` on outputs that legitimately contain NaNs (CPU)."""

    @staticmethod
    def _values(dtype: torch.dtype) -> torch.Tensor:
        # A sqrt of half-negative inputs, as an equation-of-state kernel
        # produces on random data: NaN in about half of the outputs.
        generator = torch.Generator().manual_seed(0)
        return torch.randn(4096, generator=generator).sqrt().to(dtype)

    def test_matching_nans_pass_and_one_sided_nans_fail(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            expected = self._values(dtype)
            self.assertTrue(bool(torch.isnan(expected).any()))
            actual = expected.clone()
            assert_close(actual, expected, atol=1e-2, rtol=1e-2)
            # The chunked comparison large outputs take.
            _chunked_assert_close(actual, expected, atol=1e-2, rtol=1e-2, chunk_size=64)
            finite = int(torch.isfinite(expected).nonzero()[0])
            actual[finite] = float("nan")
            with self.assertRaisesRegex(AssertionError, "Tensor-likes are not close"):
                assert_close(actual, expected, atol=1e-2, rtol=1e-2)
            with self.assertRaisesRegex(AssertionError, "Tensor-likes are not close"):
                _chunked_assert_close(
                    actual, expected, atol=1e-2, rtol=1e-2, chunk_size=64
                )
            # An AccuracyCheck compares as the default check does, under each
            # of its scalings (the rms and the peak skip the NaNs).
            for scale in (None, "rms", "peak"):
                check = AccuracyCheck(atol=1e-2, rtol=1e-2, atol_scale=scale)
                check(expected.clone(), expected)
                with self.assertRaisesRegex(
                    AssertionError, "Tensor-likes are not close"
                ):
                    check(actual, expected)

    def test_matching_scalar_nans_pass_and_one_sided_ones_fail(self) -> None:
        # Scalar leaves, such as the ConstExpr floats a handoff bundle stores
        # as plain floats, which handoff_evaluation._check_result compares.
        values = torch.arange(4.0)
        assert_close(math.nan, math.nan, atol=1e-2, rtol=1e-2)
        assert_close(
            (values.clone(), math.nan), (values, math.nan), atol=1e-2, rtol=1e-2
        )
        for actual, expected in ((math.nan, 1.0), (1.0, math.nan)):
            with self.assertRaisesRegex(AssertionError, "Scalars are not close"):
                assert_close(actual, expected, atol=1e-2, rtol=1e-2)
            with self.assertRaisesRegex(AssertionError, "Scalars are not close"):
                assert_close(
                    (values.clone(), actual), (values, expected), atol=1e-2, rtol=1e-2
                )

    def test_a_nan_in_one_part_of_a_complex_value_hides_no_error(self) -> None:
        # torch.testing matches two complex values whenever either part of
        # each is a NaN: NaN+1j against NaN+999j, or against 1+NaNj.  The
        # parts compare as numbers of their own, as tensors and as scalars.
        nan = math.nan
        assert_close(
            torch.tensor([complex(nan, 1.0)]),
            torch.tensor([complex(nan, 1.0)]),
            atol=0.0,
            rtol=0.0,
        )
        assert_close(complex(nan, 1.0), complex(nan, 1.0), atol=0.0, rtol=0.0)
        for other in (complex(nan, 999.0), complex(1.0, nan)):
            with self.assertRaisesRegex(AssertionError, "differ in a part"):
                assert_close(
                    torch.tensor([complex(nan, 1.0)]),
                    torch.tensor([other]),
                    atol=0.0,
                    rtol=0.0,
                )
            with self.assertRaisesRegex(AssertionError, "are not equal"):
                assert_close(complex(nan, 1.0), other, atol=0.0, rtol=0.0)
        # The error names the first such value.
        with self.assertRaisesRegex(
            AssertionError,
            r"first at flat index 1: actual \(nan\+1j\), expected \(nan\+999j\)",
        ):
            assert_close(
                torch.tensor([1 + 1j, complex(nan, 1.0)]),
                torch.tensor([1 + 1j, complex(nan, 999.0)]),
                atol=0.0,
                rtol=0.0,
            )
        # Leaves on two devices fail as a mismatch, not with the RuntimeError
        # of a mask built across them.
        with self.assertRaisesRegex(AssertionError, "device"):
            assert_close(
                torch.tensor([complex(nan, 1.0)]),
                torch.tensor([complex(nan, 1.0)], device=torch.device("meta")),
                atol=0.0,
                rtol=0.0,
            )
        conjugate = torch.tensor([complex(nan, 1.0)]).conj()
        assert_close(conjugate, conjugate.resolve_conj(), atol=0.0, rtol=0.0)
        # The handoff's exact check of the inputs the reference leaves
        # unchanged compares the parts the same way.
        _assert_exact(
            torch.tensor([complex(nan, 1.0)]), torch.tensor([complex(nan, 1.0)])
        )
        for other in (complex(nan, 999.0), complex(1.0, nan)):
            with self.assertRaisesRegex(AssertionError, "are not equal"):
                _assert_exact(torch.tensor([complex(nan, 1.0)]), torch.tensor([other]))

    def test_a_complex_leaf_keeps_its_dtype_shape_and_tolerances(self) -> None:
        # Complex leaves stay complex: the real tensor of a reference's parts
        # does not pass for it, rtol applies to the magnitude, and the atol
        # floor is not scaled by the reference's RMS (only floating-point
        # leaves' is).
        for scaled in (False, True):
            with self.assertRaisesRegex(AssertionError, "shape mismatch"):
                assert_close(
                    torch.tensor([[1.0, 2.0]]),
                    torch.tensor([1 + 2j]),
                    atol=0.01,
                    rtol=0.01,
                    scale_atol_by_expected_rms=scaled,
                )
        assert_close(
            torch.tensor([1000 + 0.5j]),
            torch.tensor([1000 + 0.001j]),
            atol=0.01,
            rtol=0.01,
        )
        expected = torch.full((8,), 100 + 100j)
        with self.assertRaisesRegex(AssertionError, "are not close"):
            assert_close(
                expected + 0.5,
                expected,
                atol=0.01,
                rtol=0.0,
                scale_atol_by_expected_rms=True,
            )

    def test_entirely_nan_reads_a_number_first_without_a_copy(self) -> None:
        # A finite first element should spare even the first chunk.
        expanded = torch.ones(1, 4096).expand(4096, 4096)
        with patch(
            "helion.autotuner.accuracy._flat_chunks", side_effect=AssertionError
        ):
            self.assertFalse(entirely_nan(expanded))
        self.assertTrue(entirely_nan(torch.full((1, 4), math.nan).expand(4, 4)))

    def test_same_values_compares_fp4_by_its_bytes(self) -> None:
        # torch.equal has no fp4 kernel, which the handoff bundle's check of
        # unchanged inputs raised on.
        packed = torch.arange(4, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        self.assertTrue(same_values(packed.clone(), packed))
        changed = packed.view(torch.uint8).add(1).view(torch.float4_e2m1fn_x2)
        self.assertFalse(same_values(changed, packed))

    def test_entirely_nan(self) -> None:
        # The accuracy baseline is warned about when a tensor of it holds NaNs
        # only (see LocalBenchmarkProvider._warn_about_nan_baseline).
        nans = torch.full((10,), math.nan)
        self.assertTrue(entirely_nan(nans, chunk_size=3))
        nans[-1] = 0.0
        self.assertFalse(entirely_nan(nans, chunk_size=3))
        self.assertFalse(entirely_nan(torch.empty(0)))
        self.assertFalse(entirely_nan(torch.zeros(4, dtype=torch.int32)))
        strided = torch.full((8, 6), math.nan).t()
        self.assertTrue(entirely_nan(strided, chunk_size=16))
        strided[5, 7] = 0.0
        self.assertFalse(entirely_nan(strided, chunk_size=16))

    def test_same_values_matches_a_nan_to_a_nan(self) -> None:
        # The handoff bundle's check of the inputs a kernel left unchanged:
        # torch.equal counts a NaN unequal to itself.
        for dtype in (torch.float32, torch.bfloat16, torch.complex64):
            values = torch.tensor([1.0, math.nan, -0.0], dtype=torch.float32).to(dtype)
            self.assertTrue(same_values(values.clone(), values))
            changed = values.clone()
            changed[0] = 2.0
            self.assertFalse(same_values(changed, values))
            moved = values.clone()
            moved[1], moved[2] = 0.0, math.nan
            self.assertFalse(same_values(moved, values))
        # Once a NaN makes torch.equal fail, the bytes decide.
        signed = torch.tensor([math.nan, 0.0])
        self.assertFalse(same_values(signed * torch.tensor([1.0, -1.0]), signed))
        nans = torch.full((3,), math.nan).to(torch.float8_e4m3fn)
        self.assertTrue(same_values(nans.clone(), nans))
        self.assertTrue(same_values(torch.arange(3), torch.arange(3)))
        self.assertFalse(same_values(torch.arange(3), torch.arange(1, 4)))

    def test_same_values_resolves_conjugate_and_negative_views(self) -> None:
        # The baseline runs on resolved clones of the caller's arguments, and
        # a conjugate view's bytes cannot be read unresolved (view_as_real
        # raises).
        values = torch.tensor([complex(math.nan, 2.0), 3 - 4j])
        conjugate = values.conj()
        self.assertTrue(same_values(conjugate.resolve_conj(), conjugate))
        self.assertFalse(same_values(torch.zeros_like(values), conjugate))
        negative = conjugate.imag
        self.assertTrue(same_values(negative.resolve_neg(), negative))
        self.assertFalse(same_values(negative.resolve_neg() + 1, negative))
