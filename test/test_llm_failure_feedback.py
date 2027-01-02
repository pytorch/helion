from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmark_provider import _concise_failure_reason
from helion.autotuner.benchmark_provider import _first_failure_reason
from helion.autotuner.benchmark_worker import BenchmarkCompileTimeout
from helion.autotuner.benchmark_worker import BenchmarkSubprocessError
from helion.autotuner.benchmark_worker import BenchmarkTimeout
from helion.autotuner.llm.feedback import failed_benchmark_results
from helion.autotuner.llm.feedback import summarize_failed_configs_for_llm
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.precompile_future import RemoteError
import helion.language as hl
from helion.runtime.config import Config

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


def _dummy_fn(*args: object) -> object:
    return args


class _FakeOutOfResources(RuntimeError):
    pass


_FakeOutOfResources.__name__ = "OutOfResources"


class _FakeCompilationError(RuntimeError):
    pass


_FakeCompilationError.__name__ = "CompilationError"


class _UnprintableError(RuntimeError):
    def __str__(self) -> str:
        raise ValueError("cannot format")


def test_concise_failure_reason_formats_common_errors() -> None:
    assert _concise_failure_reason(None) is None
    assert _concise_failure_reason("   \n  ") is None
    assert _concise_failure_reason(TimeoutError()) == "TimeoutError"

    smem = _FakeOutOfResources(
        "out of resource: shared memory, Required: 294912, Hardware limit: 232448."
    )
    assert _concise_failure_reason(smem) == (
        "OutOfResources: out of resource: shared memory, "
        "Required: 294912, Hardware limit: 232448."
    )

    triton_err = _FakeCompilationError(
        "at 12:4:\ndef kernel():\n    pass\nValueError: unsupported op"
    )
    assert (
        _concise_failure_reason(triton_err)
        == "CompilationError: ValueError: unsupported op"
    )

    tb_str = (
        "Traceback (most recent call last):\n"
        '  File "kernel.py", line 10, in run\n'
        "RuntimeError: CUDA out of memory"
    )
    assert _concise_failure_reason(tb_str) == "RuntimeError: CUDA out of memory"

    assert_close = AssertionError(
        "Tensor-likes are not close!\n\n"
        "Mismatched elements: 1024 / 1024 (100.0%)\n"
        "Greatest absolute difference: 0.25 at index (0, 0) (up to 0.01 allowed)"
    )
    reason = _concise_failure_reason(assert_close)
    assert reason is not None
    assert reason.startswith("AssertionError: Tensor-likes are not close!")
    assert "Greatest absolute difference: 0.25" in reason

    remote = RemoteError(
        exc_type="OutOfResources",
        exc_module="triton.runtime.errors",
        message="out of resource: tensor memory, Required: 1024, Hardware limit: 512",
        traceback="",
        classification="triton_expected",
    ).to_exception()
    assert _concise_failure_reason(remote) == (
        "OutOfResources: out of resource: tensor memory, "
        "Required: 1024, Hardware limit: 512"
    )

    unprintable = _concise_failure_reason(_UnprintableError())
    assert unprintable is not None
    assert unprintable.startswith("_UnprintableError: ")

    long_reason = _concise_failure_reason(RuntimeError("x" * 300), limit=80)
    assert long_reason is not None
    assert len(long_reason) == 80
    assert long_reason.endswith("...")


def test_failed_benchmark_results_excludes_non_failures() -> None:
    cfg = Config(block_sizes=[64])
    results = [
        BenchmarkResult(cfg, _dummy_fn, 1.0, "ok", 0.1),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "skipped", None),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "filtered", None),
        BenchmarkResult(cfg, _dummy_fn, 1.0, "deduplicated", None),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "error", 0.2),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "timeout", 5.0),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "accuracy_error", 0.3),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "source_rejected", 0.1),
        BenchmarkResult(cfg, _dummy_fn, math.inf, "peer_compilation_fail", None),
    ]
    failed = failed_benchmark_results(results)
    assert [r.status for r in failed] == [
        "error",
        "timeout",
        "accuracy_error",
        "source_rejected",
        "peer_compilation_fail",
    ]


def test_summarize_failed_configs_groups_and_formats_reasons() -> None:
    default: dict[str, object] = {"block_sizes": [64], "num_stages": 2, "num_warps": 4}
    results = [
        BenchmarkResult(
            Config(block_sizes=[256], num_stages=4, num_warps=4),
            _dummy_fn,
            math.inf,
            "error",
            0.42,
            failure_reason="OutOfResources: out of resource: shared memory, Required: 294912, Hardware limit: 232448",
        ),
        BenchmarkResult(
            Config(block_sizes=[256], num_stages=4, num_warps=4),
            _dummy_fn,
            math.inf,
            "error",
            0.42,
            failure_reason="OutOfResources: out of resource: shared memory, Required: 294912, Hardware limit: 232448",
        ),
        BenchmarkResult(
            Config(block_sizes=[96], num_stages=2, num_warps=4),
            _dummy_fn,
            math.inf,
            "error",
            None,
            failure_reason="InvalidConfig: block_sizes must be power of 2",
        ),
        BenchmarkResult(
            Config(block_sizes=[128], num_stages=3, num_warps=4),
            _dummy_fn,
            math.inf,
            "accuracy_error",
            0.31,
            failure_reason="Tensor-likes are not close! Greatest absolute difference: 0.25",
        ),
        BenchmarkResult(
            Config(block_sizes=[64], num_stages=5, num_warps=8),
            _dummy_fn,
            math.inf,
            "timeout",
            30.0,
            failure_reason="BenchmarkCompileTimeout: compile exceeded 30s",
        ),
        BenchmarkResult(
            Config(block_sizes=[32], num_stages=2, num_warps=4),
            _dummy_fn,
            math.inf,
            "error",
            None,
        ),
        BenchmarkResult(
            Config(block_sizes=[16], num_stages=2, num_warps=4),
            _dummy_fn,
            math.inf,
            "peer_compilation_fail",
            None,
        ),
    ]

    summary = summarize_failed_configs_for_llm(results, default)
    lines = summary.splitlines()
    assert lines[0] == (
        "  Counts: OutOfResources=2, InvalidConfig=1, "
        "accuracy_error=1, error=1, peer_compilation_fail=1, timeout=1"
    )
    # 1 counts header + capped at 5 unique sample lines
    assert len(lines) == 6
    assert (
        "  OutOfResources (out of resource: shared memory, Required: 294912, "
        "Hardware limit: 232448) [compile=0.42s]: "
    ) in lines[1]
    assert "OutOfResources (OutOfResources:" not in lines[1]
    assert "  InvalidConfig (block_sizes must be power of 2): " in lines[2]
    assert (
        "  accuracy_error (Tensor-likes are not close! "
        "Greatest absolute difference: 0.25) [compile=0.31s]: "
    ) in lines[3]
    assert (
        "  timeout (BenchmarkCompileTimeout: compile exceeded 30s) [compile=30.00s]: "
    ) in lines[4]
    assert lines[5].startswith("  error: ")


@helion.kernel(autotune_effort="none")
def _add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + 1
    return out


def _make_provider(
    kernel: BoundKernel,
    args: tuple[object, ...],
    settings: helion.Settings | None = None,
) -> LocalBenchmarkProvider:
    effective_settings = settings or kernel.settings
    with (
        patch.object(
            LocalBenchmarkProvider, "_compute_baseline", return_value=(None, (), None)
        ),
        patch.object(
            LocalBenchmarkProvider,
            "_compute_output_shape_block_indices",
            return_value=(),
        ),
    ):
        return LocalBenchmarkProvider(
            kernel,
            effective_settings,
            kernel.config_spec,
            args,
            AutotuningLogger(effective_settings),
            AutotuneMetrics(),
        )


def test_local_provider_records_failure_reasons_across_paths() -> None:
    x = torch.zeros(16)
    bound = _add_one.bind((x,))
    provider = _make_provider(
        bound,
        (x,),
        helion.Settings(
            autotune_precompile=None,
            autotune_accuracy_check=True,
            autotune_ignore_errors=True,
        ),
    )

    cfg_invalid = Config(block_sizes=[16])
    cfg_smem = Config(block_sizes=[32])
    cfg_timeout = Config(block_sizes=[64])
    cfg_acc = Config(block_sizes=[128])

    def fake_compile_config(cfg: Config, **kwargs: object) -> object:
        if cfg == cfg_invalid:
            raise exc.InvalidConfig("bad block size")
        return _dummy_fn

    def fake_benchmark_fn(cfg: Config, fn: object, **kwargs: object) -> float:
        if cfg == cfg_smem:
            provider._record_compile_failure(
                cfg, _FakeOutOfResources("out of resource: shared memory")
            )
            return math.inf
        if cfg == cfg_timeout:
            provider._record_compile_timeout(
                cfg, BenchmarkCompileTimeout("compile exceeded 10s")
            )
            return math.inf
        if cfg == cfg_acc:
            provider._record_accuracy_failure(
                cfg,
                "Tensor-likes are not close!\nGreatest absolute difference: 0.5",
            )
            return math.inf
        return 1.0

    with (
        patch.object(bound, "compile_config", side_effect=fake_compile_config),
        patch.object(provider, "_benchmark_function", side_effect=fake_benchmark_fn),
    ):
        results = provider.benchmark(
            [cfg_invalid, cfg_smem, cfg_timeout, cfg_acc],
            raise_if_no_viable_config=False,
        )

    assert results[0].status == "error"
    assert results[0].failure_reason == "InvalidConfig: bad block size"

    assert results[1].status == "error"
    assert results[1].failure_reason == "OutOfResources: out of resource: shared memory"

    assert results[2].status == "timeout"
    assert results[2].failure_reason == "BenchmarkCompileTimeout: compile exceeded 10s"

    assert results[3].failure_reason == (
        "Tensor-likes are not close! Greatest absolute difference: 0.5"
    )


def test_local_provider_subprocess_and_inprocess_accuracy_capture_reason() -> None:
    x = torch.zeros(16)
    bound = _add_one.bind((x,))
    provider = _make_provider(bound, (x,))
    cfg = Config(block_sizes=[16])

    # In-process _validate_against_baseline captures AssertionError
    provider._baseline_output = torch.ones(16)
    provider._last_benchmark_failure_error = None
    assert not provider._validate_against_baseline(cfg, torch.zeros(16), (x,))
    reason = _concise_failure_reason(provider._last_benchmark_failure_error)
    assert reason is not None
    assert reason.startswith("AssertionError: ")

    # Subprocess BenchmarkTimeout and BenchmarkSubprocessError capture error
    provider.settings = helion.Settings(
        autotune_accuracy_check=True, autotune_ignore_errors=True
    )
    with patch.object(
        provider,
        "_run_subprocess_benchmark_job",
        side_effect=BenchmarkTimeout("kernel timed out after 5s"),
    ):
        provider._last_benchmark_failure_error = None
        assert provider._benchmark_function_subprocess(cfg, _dummy_fn) == math.inf
        assert (
            _concise_failure_reason(provider._last_benchmark_failure_error)
            == "BenchmarkTimeout: kernel timed out after 5s"
        )

    with (
        patch.object(
            provider, "_run_subprocess_benchmark_job", return_value=(1.0, None)
        ),
        patch.object(
            provider,
            "_run_subprocess_accuracy_check_job",
            return_value=SimpleNamespace(
                ok=False, message="Tensor-likes are not close!\nMax diff: 0.75"
            ),
        ),
    ):
        provider._last_benchmark_failure_error = None
        assert provider._benchmark_function_subprocess(cfg, _dummy_fn) == math.inf
        assert (
            _concise_failure_reason(provider._last_benchmark_failure_error)
            == "Tensor-likes are not close! Max diff: 0.75"
        )

    with (
        patch.object(
            provider, "_run_subprocess_benchmark_job", return_value=(1.0, None)
        ),
        patch.object(
            provider,
            "_run_subprocess_accuracy_check_job",
            side_effect=BenchmarkSubprocessError("worker crashed"),
        ),
    ):
        provider._last_benchmark_failure_error = None
        assert provider._benchmark_function_subprocess(cfg, _dummy_fn) == math.inf
        assert (
            _concise_failure_reason(provider._last_benchmark_failure_error)
            == "BenchmarkSubprocessError: worker crashed"
        )


def test_first_failure_reason_and_multishape_child_failure() -> None:
    cfg = Config(block_sizes=[64])
    ok_res = BenchmarkResult(cfg, _dummy_fn, 1.0, "ok", 0.1)
    err_res = BenchmarkResult(
        cfg, _dummy_fn, math.inf, "error", 0.2, failure_reason="OutOfResources: smem"
    )
    acc_res = BenchmarkResult(
        cfg, _dummy_fn, math.inf, "accuracy_error", 0.2, failure_reason="max diff 0.5"
    )
    to_res = BenchmarkResult(
        cfg,
        _dummy_fn,
        math.inf,
        "timeout",
        5.0,
        failure_reason="BenchmarkTimeout: timed out",
    )

    assert _first_failure_reason([ok_res, ok_res], "ok") is None
    assert _first_failure_reason([ok_res, err_res, acc_res], "error") == "max diff 0.5"
    assert _first_failure_reason([ok_res, err_res], "error") == "OutOfResources: smem"
    assert (
        _first_failure_reason([err_res, to_res], "timeout")
        == "BenchmarkTimeout: timed out"
    )

    # _benchmark_child records failure_reason for skippable child exceptions
    provider = object.__new__(MultiShapeBenchmarkProvider)
    provider.log = SimpleNamespace(debug=lambda msg: None)  # type: ignore[assignment]
    child = SimpleNamespace(
        config_spec=SimpleNamespace(backend=None),
        benchmark=lambda *a, **kw: (_ for _ in ()).throw(
            exc.InvalidConfig("shape incompatible")
        ),
    )
    child_results = provider._benchmark_child(
        child,  # type: ignore[arg-type]
        [cfg],
        desc="test",
        case_index=0,
    )
    assert len(child_results) == 1
    assert child_results[0].status == "error"
    assert child_results[0].failure_reason == "InvalidConfig: shape incompatible"
