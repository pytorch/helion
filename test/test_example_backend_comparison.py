from __future__ import annotations

import ast
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import weakref

from benchmarks.cute import compare_example_backends as compare
from benchmarks.cute import compare_linattn_backends as linattn
from benchmarks.cute import compare_matmul_backends as matmul
from benchmarks.cute import example_abab_verify as abab
from benchmarks.cute import example_baselines as baselines
from benchmarks.cute import example_case_bench as case_bench
from benchmarks.cute import example_cases as cases
from benchmarks.cute.example_report import aggregate
from benchmarks.cute.example_report import report_results
import pytest
import torch
import torch._dynamo.exc

import helion
from helion._testing import EXAMPLES_PACKAGE
from helion._testing import import_example
from helion.autotuner.metrics import AutotuneMetrics

pytestmark = pytest.mark.cpu_only


def test_catalog_covers_example_kernel_modules():
    root = Path(__file__).resolve().parents[1] / "examples"
    kernel_modules = set()
    for path in root.rglob("*.py"):
        if "distributed" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        if any(
            isinstance(node, ast.FunctionDef)
            and any("kernel" in ast.unparse(d) for d in node.decorator_list)
            for node in ast.walk(tree)
        ):
            kernel_modules.add(".".join(path.relative_to(root).with_suffix("").parts))
    assert kernel_modules - set(cases.MODULES) == set()
    assert len(cases.MODULES) == len(set(cases.MODULES))
    assert all(len(shapes) == 3 for _, shapes in cases.CHECKS.values())


def test_extra_workloads_follow_the_three_of_checks():
    assert set(cases.EXTRA_CHECKS) <= set(cases.CHECKS)
    for module, extra in cases.EXTRA_CHECKS.items():
        assert cases.shape_count(module) == 3 + len(extra)
    assert cases.shape_count("add") == 3
    assert cases.shape_count("linear.example_kda") == len(cases.LINEAR_SHAPES)


def test_live_example_kernels_are_found_under_the_examples_package():
    module = import_example("add")
    found = baselines.live_example_kernels()
    assert found["examples.add.add"] is module.add


def test_collection_restores_example_recorder():
    import helion._testing as testing

    original = testing.run_example

    def check(rows, cols):
        return testing.run_example(torch.add, torch.add, (torch.ones(2), torch.ones(2)))

    with patch(
        "helion._testing.import_example", return_value=SimpleNamespace(check=check)
    ):
        result = cases.collect("add", 0)
    assert testing.run_example is original
    assert result[0].name == "00_forward"
    assert result[0].kernels == {"helion": torch.add}

    def broken(rows, cols):
        raise ValueError("fixture failed")

    with (
        patch(
            "helion._testing.import_example", return_value=SimpleNamespace(check=broken)
        ),
        pytest.raises(ValueError, match="fixture failed"),
    ):
        cases.collect("add", 0)
    assert testing.run_example is original


def test_complete_int4_and_splitk_catalogues_without_optional_imports():
    for module, name, expected in (
        ("int4_gemm", "00_forward", {"quack", "quack.compile"}),
        (
            "matmul_split_k",
            "01_forward",
            {"quack", "quack.compile", "quack.split_k", "quack.split_k.compile"},
        ),
    ):
        case = cases.Case(module, name, (), {}, {"aten": torch.add})
        assert expected <= baselines.baseline_factories(case).keys()


def test_quack_jagged_bmm_baseline_is_offered_at_every_d():
    # quack's varlen-M gemm read back 95.7% mismatched at the D=32 workload
    # and passed at D=64 and D=128: the candidate stays in every inventory, so
    # the D=32 mismatch is a recorded baseline failure, not a hidden one.
    offsets = torch.tensor([0, 3, 5])
    for features in (32, 64, 128):
        case = cases.Case(
            "jagged_dense_bmm",
            "00_forward",
            (
                offsets,
                torch.ones(5, features),
                torch.ones(2, features, 16),
                torch.ones(2, 16),
            ),
            {},
            {"aten": torch.add},
        )
        factories = baselines.baseline_factories(case)
        assert {
            "quack.grouped_mm",
            "aten.grouped_mm",
            "aten.padded_bmm",
            "compile.padded_bmm",
        } <= factories.keys(), features


@pytest.mark.parametrize(
    ("error", "invalidated"),
    [
        (
            RuntimeError(
                "CUDA error: operation failed due to a previous error during capture"
            ),
            True,
        ),
        (
            RuntimeError(
                "Cannot copy between CPU and CUDA tensors during CUDA graph capture"
            ),
            True,
        ),
        (
            RuntimeError(
                "CUDA error: operation not permitted when stream is capturing"
            ),
            True,
        ),
        (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"), False),
        (ValueError("expected a contiguous tensor"), False),
        # Naming the capture is not one of CUDA's three messages.
        (RuntimeError("captured output has the wrong shape"), False),
    ],
)
def test_only_a_host_synchronization_makes_a_call_uncapturable(error, invalidated):
    # ``measure`` downgrades a baseline to eager-only timings only when CUDA
    # reports the capture itself invalidated; a failure that would fail
    # eagerly too stays a graph error the worker fails on.
    assert baselines.capture_invalidated(error) is invalidated


def test_a_previous_capture_error_is_classified_by_its_chained_cause():
    # CUDA reports "a previous error during capture" after any failure inside
    # the capture; the failure itself is chained to it and is what the record
    # names and ``measure`` classifies.
    previous = "CUDA error: operation failed due to a previous error during capture"
    oom = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
    error = RuntimeError(previous)
    error.__context__ = oom
    assert baselines.capture_cause(error) is oom
    assert baselines.capture_invalidated(error) is False
    error.__cause__ = RuntimeError("operation not permitted when stream is capturing")
    assert baselines.capture_cause(error) is error.__cause__
    assert baselines.capture_invalidated(error) is True
    # Unchained, the report itself is the host synchronization's symptom.
    bare = RuntimeError(previous)
    assert baselines.capture_cause(bare) is bare
    assert baselines.capture_invalidated(bare) is True


def test_backward_callable_uses_identical_upstream_gradients():
    x = torch.randn(3, 4, requires_grad=True)
    case = cases.Case("test", "01_backward", (x,), {}, {}, mode="backward")
    direct = baselines.make_callable(lambda value: value.square(), case)
    different_layout = baselines.make_callable(
        lambda value: value.square().t().contiguous().t(), case
    )
    torch.testing.assert_close(direct()[0], different_layout()[0])


def test_collection_mirrors_run_example_comparison_policy():
    import helion._testing as testing

    def check(rows, cols):
        x = torch.ones(2, requires_grad=True)
        testing.run_example(
            torch.square, torch.square, (x,), bwd=True, bwd_relative_l2=0.02
        )
        testing.run_example(
            torch.add,
            torch.add,
            (torch.ones(2), torch.ones(2)),
            atol=0.01,
            max_mismatch_pct=0.002,
            max_mismatched_abs_diff=1.5,
        )

    with patch(
        "helion._testing.import_example", return_value=SimpleNamespace(check=check)
    ):
        bwd, fwd = cases.collect("add", 0)
    assert (bwd.mode, bwd.check, bwd.rtol, bwd.atol) == (
        "backward",
        "relative_l2",
        0.02,
        0.0,
    )
    assert (fwd.check, fwd.rtol, fwd.atol) == ("mismatch_budget", 1e-2, 0.01)
    assert (fwd.max_mismatch_pct, fwd.max_mismatched_abs_diff) == (0.002, 1.5)


def test_relative_l2_check_uses_the_run_example_helper():
    expected = torch.ones(4, 4)
    case = cases.Case(
        "test", "00_forward", (expected,), {}, {}, check="relative_l2", rtol=0.3
    )
    # One element off by 1.0 is a 25% relative L2 error, within budget even
    # though an elementwise check at this rtol would reject it ...
    actual = expected.clone()
    actual[0, 0] = 2.0
    baselines.assert_correct(actual, expected, case)
    # ... and a larger miss is reported by helion._testing's shared helper, so
    # the catalog and run_example judge gradients identically.
    with pytest.raises(AssertionError, match="relative L2 error .* exceeds"):
        baselines.assert_correct(actual * 2, expected, case)


@pytest.mark.parametrize(
    "check", ["close", "relative_l2", "mismatch_budget", "dropout"]
)
def test_output_shape_and_dtype_are_checked_before_numeric_comparison(check):
    expected = torch.ones(2, 3, dtype=torch.bfloat16)
    case = cases.Case(
        "test",
        "00_forward",
        (0.0, expected, 123),
        {},
        {},
        check=check,
        max_mismatch_pct=0.01,
    )
    baselines.assert_correct(expected.clone(), expected, case)
    with pytest.raises(AssertionError):
        baselines.assert_correct(expected.float(), expected, case)
    with pytest.raises(AssertionError):
        baselines.assert_correct(expected.flatten(), expected, case)


def cpu_worker(monkeypatch, tmp_path, case, provider, impl, *, measure, batched, cold):
    """Run ``compare.worker`` on a CPU case with its CUDA timers replaced."""
    import helion.autotuner.metrics as metrics

    monkeypatch.setattr(cases, "collect", lambda module, shape: [case])
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU fixture")
    monkeypatch.setattr(metrics, "register_post_autotune_hook", lambda callback: None)
    monkeypatch.setattr(baselines, "active_kernel_configs", list)
    monkeypatch.setattr(baselines, "measure", measure)
    monkeypatch.setattr(baselines, "measure_batched", batched)
    monkeypatch.setattr(baselines, "measure_cold", cold)
    args = SimpleNamespace(
        module="test",
        shape=0,
        case="00_forward",
        provider=provider,
        impl=impl,
        seed=7,
        repetitions=1,
        output=tmp_path / f"{provider}-{impl}.json",
    )
    compare.worker(args)
    return json.loads(args.output.read_text())


def captured(fn, repetitions, expected, case, *, output_dtype):
    return {"graph_capturable": True, "graph_correctness": "pass", "graph_ms": 1.0}


def batched(fn, repetitions, calls, expected, case, *, output_dtype):
    return {"graph_calls_ms": 1.0, "graph_long_ms": 1.0, "graph_long_calls": calls}


def cold(fn, repetitions):
    return {"bench_ms": 1.0}


@torch.no_grad()
def test_worker_records_and_enforces_the_selected_output_contract(
    monkeypatch, tmp_path
):
    case = cases.Case(
        "test",
        "00_forward",
        (torch.ones(2, 3, dtype=torch.bfloat16),),
        {"helion": lambda value: value.clone()},
        {"aten": lambda value: value.float()},
        output_dtypes={"cute:helion": torch.bfloat16},
        reference_note="Test fixture: FP32 reference with BF16 kernel output.",
    )

    def measure(fn, repetitions, expected, case, *, output_dtype):
        # Exercise the propagated contract; no CUDA timer runs in this CPU test.
        assert output_dtype == torch.bfloat16
        baselines.assert_correct(fn(), expected, case, output_dtype=output_dtype)
        return captured(fn, repetitions, expected, case, output_dtype=output_dtype)

    def measure_batched(fn, repetitions, calls, expected, case, *, output_dtype):
        assert output_dtype == torch.bfloat16
        return batched(
            fn, repetitions, calls, expected, case, output_dtype=output_dtype
        )

    result = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "cute",
        "helion",
        measure=measure,
        batched=measure_batched,
        cold=cold,
    )
    assert result["status"] == "ok", result.get("error")
    assert result["output_contract"] == {
        "shape": [2, 3],
        "dtype": "torch.bfloat16",
    }
    assert result["reference_output"]["dtype"] == "torch.float32"
    assert result["output"]["dtype"] == "torch.bfloat16"
    assert result["post_measurement_output"] == result["output"]
    assert result["reference_note"] == case.reference_note

    # The declaration belongs only to cute:helion, not every implementation.
    rejected = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "triton",
        "helion",
        measure=measure,
        batched=measure_batched,
        cold=cold,
    )
    assert rejected["status"] == "error"
    assert "eager_correctness" not in rejected
    assert rejected["output"]["dtype"] == "torch.bfloat16"
    assert rejected["output_contract"]["dtype"] == "torch.float32"


@torch.no_grad()
def test_worker_judges_an_implementation_by_its_own_tolerance(monkeypatch, tmp_path):
    # A baseline the catalogue allows a looser bound (``tolerances`` keyed
    # like ``output_dtypes``) is checked at that bound and records it; the
    # Helion kernel off by the same amount is held to the case's bound.
    case = cases.Case(
        "test",
        "00_forward",
        (torch.zeros(4),),
        {"helion": lambda value: value + 0.25},
        {"aten": lambda value: value.clone(), "loose": lambda value: value + 0.25},
        rtol=0.0,
        atol=0.1,
        tolerances={"baselines:loose": (0.0, 0.5)},
        auto_compile=False,
    )

    def measure(fn, repetitions, expected, case, *, output_dtype):
        baselines.assert_correct(fn(), expected, case, output_dtype=output_dtype)
        return captured(fn, repetitions, expected, case, output_dtype=output_dtype)

    loose = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "baselines",
        "loose",
        measure=measure,
        batched=batched,
        cold=cold,
    )
    assert loose["status"] == "ok", loose.get("error")
    assert (loose["rtol"], loose["atol"]) == (0.0, 0.5)
    strict = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "cute",
        "helion",
        measure=measure,
        batched=batched,
        cold=cold,
    )
    assert strict["status"] == "error" and "eager_correctness" not in strict
    assert (strict["rtol"], strict["atol"]) == (0.0, 0.1)


@torch.no_grad()
def test_worker_keeps_the_eager_timing_of_a_host_syncing_baseline(
    monkeypatch, tmp_path
):
    case = cases.Case(
        "test",
        "00_forward",
        (torch.ones(2, 3),),
        {"helion": lambda value: value.clone()},
        {"aten": lambda value: value.clone()},
        auto_compile=False,
    )

    def uncaptured(fn, repetitions, expected, case, *, output_dtype):
        return {
            "event_ms": 0.7,
            "graph_capturable": False,
            "graph_ms": None,
            "graph_error": "RuntimeError: operation failed during capture",
        }

    def never(*args, **kwargs):
        raise AssertionError("an uncapturable call must not be captured again")

    result = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "baselines",
        "aten",
        measure=uncaptured,
        batched=never,
        cold=never,
    )
    assert result["status"] == "ok", result.get("error")
    assert result["graph_capturable"] is False
    assert result["graph_ms"] is None and result["event_ms"] == 0.7
    assert "graph_calls_ms" not in result and "bench_ms" not in result
    assert result["eager_correctness"] == "pass"
    assert result["post_measurement_correctness"] == "pass"

    # A Helion kernel that cannot be captured is a failure, not an eager-only
    # record.
    def failed(*args, **kwargs):
        return {"graph_calls_error": "RuntimeError: capture", "bench_error": "same"}

    result = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "cute",
        "helion",
        measure=uncaptured,
        batched=failed,
        cold=failed,
    )
    assert result["status"] == "error"
    assert "CUDA graph measurement or correctness failed" in result["error"]
    assert result["graph_capturable"] is False


@torch.no_grad()
def test_worker_fails_a_job_whose_batched_graph_failed(monkeypatch, tmp_path):
    case = cases.Case(
        "test",
        "00_forward",
        (torch.ones(2, 3),),
        {"helion": lambda value: value.clone()},
        {"aten": lambda value: value.clone()},
        auto_compile=False,
    )

    # ``measure_batched`` times the graph of GRAPH_CALLS calls before it
    # captures and checks the grown one: a record whose grown graph failed
    # still has the first time, on which the report would compare the row.
    def grown_failed(fn, repetitions, calls, expected, case, *, output_dtype):
        return {"graph_calls_ms": 1.0, "graph_calls_error": "AssertionError: wrong"}

    for provider, impl in (("cute", "helion"), ("baselines", "aten")):
        result = cpu_worker(
            monkeypatch,
            tmp_path,
            case,
            provider,
            impl,
            measure=captured,
            batched=grown_failed,
            cold=cold,
        )
        assert result["status"] == "error"
        assert "A batched CUDA graph failed: AssertionError: wrong" in result["error"]
        assert result["graph_correctness"] == "pass"
        assert result["graph_calls_ms"] == 1.0


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ImportError("No module named 'quack'"), "baseline_unavailable"),
        (
            torch._dynamo.exc.Unsupported("Dynamic control flow is not supported"),
            "baseline_unavailable",
        ),
        (
            torch._dynamo.exc.UserError(
                torch._dynamo.exc.UserErrorType.DYNAMIC_CONTROL_FLOW,
                "Could not guard on data-dependent expression u1 > u0",
            ),
            "baseline_unavailable",
        ),
        (
            RuntimeError("No available kernel. Aborting execution."),
            "baseline_unavailable",
        ),
        (RuntimeError("CUDA error: an illegal memory access"), "error"),
        (AssertionError("Tensor-likes are not close!"), "error"),
    ],
)
@torch.no_grad()
def test_worker_marks_baselines_this_machine_cannot_provide(
    monkeypatch, tmp_path, error, status
):
    def failing(value):
        raise error

    case = cases.Case(
        "test",
        "00_forward",
        (torch.ones(2),),
        {"helion": failing},
        {"aten": lambda value: value.clone(), "quack": failing},
        auto_compile=False,
    )
    result = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "baselines",
        "quack",
        measure=captured,
        batched=batched,
        cold=cold,
    )
    assert result["status"] == status
    assert type(error).__name__ in result["error"]
    # The same exception from a Helion kernel, or from the reference every
    # implementation is checked against, is a failure of the cell.
    result = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "cute",
        "helion",
        measure=captured,
        batched=batched,
        cold=cold,
    )
    assert result["status"] == "error"
    case.baselines = {"aten": failing}
    result = cpu_worker(
        monkeypatch,
        tmp_path,
        case,
        "baselines",
        "aten",
        measure=captured,
        batched=batched,
        cold=cold,
    )
    assert result["status"] == "error"


@torch.enable_grad()
def test_grpo_reference_promotion_does_not_waive_output_dtypes(monkeypatch):
    # Place the original catalogue inputs on CPU; do not replace its reference
    # or invoke either Helion kernel in this test.
    monkeypatch.setattr(
        cases,
        "rand",
        lambda *shape, dtype=torch.float32, grad=False: torch.randn(
            *shape, dtype=dtype, requires_grad=grad
        ),
    )
    for name in ("ones", "randint"):
        original = getattr(torch, name)
        monkeypatch.setattr(
            torch,
            name,
            lambda *args, original=original, **kwargs: original(
                *args, **{**kwargs, "device": torch.device("cpu")}
            ),
        )
    forward, backward = cases.collect("grpo_loss", 0)
    expected = baselines.make_callable(
        next(iter(forward.baselines.values())), forward
    )()
    assert all(value.dtype == torch.float32 for value in expected)
    baselines.assert_correct(expected, expected, forward)
    with pytest.raises(AssertionError):
        baselines.assert_correct(
            tuple(value.bfloat16() for value in expected), expected, forward
        )
    (gradient,) = baselines.make_callable(
        next(iter(backward.baselines.values())), backward
    )()
    assert gradient.dtype == torch.bfloat16
    assert "Only reference logits" in forward.reference_note
    assert backward.reference_note == forward.reference_note
    assert forward.output_dtypes == backward.output_dtypes == {}


def test_worker_environment_removes_inherited_budget_and_config(monkeypatch, tmp_path):
    monkeypatch.setenv("HELION_AUTOTUNE_BUDGET_SECONDS", "1")
    monkeypatch.setenv("HELION_AUTOTUNE_CONFIG_OVERRIDES", '{"block_sizes": [1]}')
    monkeypatch.setenv("HELION_AUTOTUNE_EFFORT", "none")
    monkeypatch.delenv("HELION_BENCHMARK_GRAPH_WARMUP", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    env = compare.worker_environment("2", "cute", tmp_path, 1234)
    # "2" is nvidia-smi's index: CUDA has to number the devices as it does.
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["HELION_AUTOTUNE_EFFORT"] == "full"
    assert env["HELION_FORCE_AUTOTUNE"] == "1"
    assert env["HELION_AUTOTUNE_RANDOM_SEED"] == "1234"
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert "HELION_AUTOTUNE_BUDGET_SECONDS" not in env
    assert "HELION_AUTOTUNE_CONFIG_OVERRIDES" not in env
    assert "HELION_BENCHMARK_GRAPH_WARMUP" not in env
    assert env["HELION_CACHE_DIR"] == str(tmp_path / "helion")
    assert compare.graph_state_regime().startswith("steady:")
    # The documented opt-out of the graph dispatch warm-up is the one HELION_*
    # variable the workers inherit, and the run record names the regime.
    monkeypatch.setenv("HELION_BENCHMARK_GRAPH_WARMUP", "0")
    env = compare.worker_environment("2", "cute", tmp_path, 1234)
    assert env["HELION_BENCHMARK_GRAPH_WARMUP"] == "0"
    assert compare.graph_state_regime().startswith("fast:")
    monkeypatch.setenv("HELION_BENCHMARK_GRAPH_WARMUP", "maybe")
    with pytest.raises(ValueError, match="HELION_BENCHMARK_GRAPH_WARMUP"):
        compare.graph_state_regime()  # the driver fails fast, with the name


def test_graph_state_warmup_reports_the_first_timed_readings_state(monkeypatch):
    # The record field describes the state of the process's first timed
    # reading; a warm-up that failed first and succeeded before a later
    # measurement is reported as such rather than overwritten.
    from helion.autotuner import benchmarking

    notes = iter(["failed: RuntimeError: busy", benchmarking._GRAPH_WARMUP_NOTE])
    monkeypatch.setattr(benchmarking, "steady_graph_dispatch", lambda: next(notes))
    monkeypatch.setattr(baselines, "_graph_state_note", None)
    assert baselines.graph_state_warmup() == "failed: RuntimeError: busy"
    assert baselines.graph_state_warmup() == (
        f"failed: RuntimeError: busy; then {benchmarking._GRAPH_WARMUP_NOTE}"
    )
    monkeypatch.setattr(
        benchmarking, "steady_graph_dispatch", lambda: benchmarking._GRAPH_WARMUP_NOTE
    )
    assert baselines.graph_state_warmup() == (
        f"failed: RuntimeError: busy; then {benchmarking._GRAPH_WARMUP_NOTE}"
    )
    monkeypatch.setattr(baselines, "_graph_state_note", None)
    assert baselines.graph_state_warmup() == benchmarking._GRAPH_WARMUP_NOTE
    assert baselines.graph_state_warmup() == benchmarking._GRAPH_WARMUP_NOTE


def test_live_example_kernels_ignores_partially_initialized_kernels():
    add = import_example("add")
    empty = object.__new__(helion.Kernel)
    partial = object.__new__(helion.Kernel)
    partial.fn = add.add.fn
    found = baselines.live_example_kernels()
    assert found["examples.add.add"] is add.add
    assert all(obj is not empty and obj is not partial for obj in found.values())


def test_live_example_kernels_passes_over_a_kernel_without_a_module():
    # Any kernel alive in the process is looked at, another test's included:
    # one of a function without a module is no example's.
    def nameless(x):
        return x

    nameless.__module__ = None  # type: ignore[assignment]
    kernel = helion.kernel(nameless)
    add = import_example("add")
    found = baselines.live_example_kernels()
    assert found["examples.add.add"] is add.add
    assert all(value is not kernel for value in found.values())


def test_live_example_kernels_finds_the_linear_attention_engine():
    # The linear examples define no kernel of their own.
    import_example("linear.example_kda")
    found = baselines.live_example_kernels()
    engine = "examples.linear.linear_attention_engine"
    assert f"{engine}.recurrent_step_fused" in found


def test_live_example_kernels_passes_over_dead_weakref_proxies(monkeypatch):
    # Every object of the process is looked at, and every global of an
    # example module; a proxy whose referent is gone raises ReferenceError on
    # any access, its ``__class__`` included.
    class Plain:
        pass

    class Called:
        def __call__(self):
            pass

    referents = [Plain(), Called()]
    proxies = [weakref.proxy(referent) for referent in referents]
    del referents
    assert [type(proxy) for proxy in proxies] == list(weakref.ProxyTypes)
    add = import_example("add")
    monkeypatch.setattr(add, "dead_proxy", proxies[1], raising=False)
    assert baselines.live_example_kernels()["examples.add.add"] is add.add


@pytest.mark.parametrize(
    ("backend", "body", "other"),
    [
        ("triton", "_nvfp4_gemv_bf16in_triton_body", "_nvfp4_gemv_bf16in_body"),
        ("cute", "_nvfp4_gemv_bf16in_body", "_nvfp4_gemv_bf16in_triton_body"),
    ],
)
def test_live_example_kernels_builds_cached_factories(
    monkeypatch, backend, body, other
):
    # nvfp4_gemv builds its kernels in cached factories, the Triton ones in
    # factories that take the backend; a pin can only name a kernel that
    # exists, so the one the example launches under the backend of the
    # process is there before the first call.
    monkeypatch.setenv("HELION_BACKEND", backend)
    example = import_example("nvfp4_gemv")
    kernels = baselines.live_example_kernels()
    # (No GPU: the example goes as far as calling its kernel.)
    monkeypatch.setattr(helion.Kernel, "__call__", lambda self, *args: None)

    def run_pinned(name):
        stubs = {found: SimpleNamespace(configs=None) for found in kernels}
        pin = [f'{name}={{"block_sizes": [16]}}']
        applied = case_bench.pin_configs(SimpleNamespace(pin_from=None, pin=pin), stubs)
        # (``name@2``: this process may hold the Triton body's kernel of
        # another backend too, from the other case of this test.)
        assert {found.split("@")[0] for found in applied[name]} == {
            f"examples.nvfp4_gemv.{name}"
        }
        with case_bench.pinned_kernels_run(applied, kernels):
            example.nvfp4_gemv_bf16in(
                torch.zeros(1, 8, dtype=torch.uint8),
                torch.zeros(16, dtype=torch.bfloat16),
                torch.zeros(example.swizzled_scale_numel(1, 1), dtype=torch.uint8),
            )

    run_pinned(body)
    # The other backend's kernel was built as well and the example never
    # launches it: a pin for it would change nothing, and is rejected.
    with pytest.raises(SystemExit, match=f"Pin '{other}' .* did not run"):
        run_pinned(other)


def cpu_case_bench(monkeypatch, tmp_path, case, kernels, *argv):
    """Run ``case_bench.main`` on a CPU case with its CUDA timers replaced;
    ``kernels`` stands for the example kernels found in the process."""
    output = tmp_path / "result.json"
    command = "example_case_bench.py --module add --shape 0 --no-graph --json"
    monkeypatch.setattr(sys, "argv", [*command.split(), str(output), *argv])
    # main() configures the environment of its process: of a copy, here.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(cases, "collect", lambda module, shape: [case])
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(case_bench, "example_kernels", lambda module: kernels)
    monkeypatch.setattr(baselines, "_event_ms", lambda fn: 1.0)
    monkeypatch.setattr(baselines, "active_kernel_configs", list)
    case_bench.main()
    return json.loads(output.read_text())


@torch.no_grad()
def test_case_bench_judges_an_implementation_by_its_own_tolerance(
    monkeypatch, tmp_path
):
    # As the comparison worker does: the baseline the catalogue allows a
    # looser bound passes at that bound, and the Helion kernel off by the
    # same amount is held to the case's.
    case = cases.Case(
        "test",
        "00_forward",
        (torch.zeros(4),),
        {"helion": lambda value: value + 0.25},
        {"aten": lambda value: value.clone(), "loose": lambda value: value + 0.25},
        rtol=0.0,
        atol=0.1,
        tolerances={"baselines:loose": (0.0, 0.5)},
        auto_compile=False,
    )
    loose = cpu_case_bench(
        monkeypatch, tmp_path, case, {}, "--provider", "baselines", "--impl", "loose"
    )
    assert loose["eager_correctness"] == "pass"
    with pytest.raises(AssertionError):
        cpu_case_bench(monkeypatch, tmp_path, case, {}, "--provider", "cute")


@torch.no_grad()
@pytest.mark.parametrize("enter", ["call", "bind"])
def test_case_bench_stops_when_a_pin_reached_no_kernel_the_case_ran(
    monkeypatch, tmp_path, enter
):
    # The example built two kernels and the case launches one of them (as
    # nvfp4_gemv does per backend): a pin for the other is accepted, since
    # the kernel exists, and would leave the timed kernel as it was. What the
    # case launches is what it enters, by a call or (autodiff) by ``bind``:
    # nothing is kept in ``_bound_kernels`` here, as for a kernel whose
    # bindings are made afresh, and the reference's use of the other kernel
    # does not count.
    def launched(value):
        return value

    def idle(value):
        return value

    kernels = {
        f"examples.add.{fn.__name__}": helion.kernel(fn) for fn in (launched, idle)
    }
    monkeypatch.setattr(helion.Kernel, "__call__", lambda self, value: value.clone())
    monkeypatch.setattr(helion.Kernel, "bind", lambda self, args: torch.clone)
    entries = {
        "call": lambda kernel, value: kernel(value),
        "bind": lambda kernel, value: kernel.bind((value,))(value),
    }
    candidate, reference = (
        functools.partial(entries[enter], kernel) for kernel in kernels.values()
    )
    case = cases.Case(
        "test",
        "00_forward",
        (torch.zeros(4),),
        {"helion": candidate},
        {"aten": reference},
    )
    config = '{"block_sizes": [16]}'
    with pytest.raises(SystemExit, match="Pin 'idle' .* did not run"):
        cpu_case_bench(monkeypatch, tmp_path, case, kernels, "--pin", f"idle={config}")
    assert not (tmp_path / "result.json").exists()
    result = cpu_case_bench(
        monkeypatch, tmp_path, case, kernels, "--pin", f"launched={config}"
    )
    assert result["mode"] == "pinned" and result["eager_correctness"] == "pass"
    assert kernels["examples.add.launched"].configs == [helion.Config(block_sizes=[16])]
    assert not any(kernel._bound_kernels for kernel in kernels.values())


def test_pins_that_reach_one_kernel_all_apply():
    # A kernel can be named twice: by its bare and its full name, or as
    # ``name`` and ``name@2`` by a record of two kernels of one function
    # (each entry matches both). It takes the distinct configs of every pin
    # that reaches it, whatever the order of the pins.
    def pinned(*pin):
        kernels = {
            name: SimpleNamespace(configs=None)
            for name in ("examples.add.add", "examples.add.add@2")
        }
        applied = case_bench.pin_configs(
            SimpleNamespace(pin_from=None, pin=list(pin)), kernels
        )
        assert all(matches == list(kernels) for matches in applied.values())
        (configs, same) = (kernel.configs for kernel in kernels.values())
        assert configs == same
        return configs, list(applied)

    small, large = (helion.Config(block_sizes=[size]) for size in (16, 32))
    assert pinned(
        'add={"block_sizes": [16]}',
        'examples.add.add@2={"block_sizes": [32]}',
        'examples.add.add={"block_sizes": [16]}',
    ) == ([small, large], ["add", "examples.add.add@2", "examples.add.add"])
    assert pinned(
        'examples.add.add={"block_sizes": [32]}', 'add={"block_sizes": [16]}'
    ) == ([large, small], ["examples.add.add", "add"])
    # One name given twice with one config is one config: with two, the
    # kernel would search among them instead of running the pin as given.
    repeated = 'add={"block_sizes": [16]}'
    assert pinned(repeated, repeated) == ([small], ["add"])


def search_record(kernel, config):
    """One search as the sweep worker's ``autotunes`` records it."""
    return AutotuneMetrics(kernel_name=kernel, selected_config=config).to_dict()


def test_pin_from_applies_the_winners_a_sweep_record_names(tmp_path):
    import_example("add")
    import_example("rms_norm")
    # The names the tool finds its kernels under, with stand-ins for the
    # kernels: a pin replaces a kernel's configs for the life of the process.
    kernels = {
        name: SimpleNamespace(configs=None) for name in baselines.live_example_kernels()
    }
    add, fwd, bwd = (
        kernels[f"examples.{name}"]
        for name in ("add.add", "rms_norm.rms_norm_fwd", "rms_norm.rms_norm_bwd")
    )
    record = tmp_path / "00007.json"

    def pin_from(contents, pin=()):
        compare.write_json(record, contents)
        args = SimpleNamespace(pin_from=record, pin=list(pin))
        case_bench.pin_configs(args, kernels)

    small, medium, large = ({"block_sizes": [size]} for size in (16, 32, 64))
    # A sweep job's record names each search's winner as a dict under the
    # bare function name. This backward job searched the forward kernel once
    # and the backward kernel for two specializations, one of them twice;
    # a search that selected nothing pins nothing.
    pin_from(
        {
            "bound_kernels": [],
            "autotunes": [
                search_record("rms_norm_fwd", small),
                search_record("rms_norm_bwd", medium),
                search_record("rms_norm_bwd", large),
                search_record("rms_norm_bwd", medium),
                search_record("rms_norm_bwd", None),
            ],
        }
    )
    assert fwd.configs == [helion.Config(**small)]
    assert bwd.configs == [helion.Config(**medium), helion.Config(**large)]
    assert add.configs is None

    # A record that lists the kernels it bound pins what they ran, as the
    # JSON text ``active_kernel_configs`` writes; its searches are not added.
    # Two kernels built from one function share that function's pins.
    pin_from(
        {
            "bound_kernels": [
                {
                    "kernel": f"examples.add.add{suffix}",
                    "backend": "cute",
                    "configs": [helion.Config(**config).to_json(), None],
                }
                for suffix, config in (("", large), ("@2", medium))
            ],
            "autotunes": [search_record("add", small)],
        },
        # Some saved records name a kernel by its function's module
        # (``helion._testing.examples.<module>.<fn>``); ``--pin`` takes that.
        pin=[f"{EXAMPLES_PACKAGE}.rms_norm.rms_norm_fwd={json.dumps(medium)}"],
    )
    assert add.configs == [helion.Config(**large), helion.Config(**medium)]
    assert fwd.configs == [helion.Config(**medium)]

    with pytest.raises(SystemExit, match="pinned no kernel"):
        pin_from({"bound_kernels": [], "autotunes": []})


def test_a_kernel_takes_the_pins_of_every_name_it_goes_by(tmp_path, capsys):
    import_example("add")
    import_example("linear.example_kda")
    add_name = "examples.add.add"
    step_name = f"{baselines.LINEAR_ENGINE_IDENTITY}.recurrent_step_fused"
    kernels = {
        name: SimpleNamespace(configs=None) for name in baselines.live_example_kernels()
    }
    small, large = ({"block_sizes": [size]} for size in (16, 64))
    # A record that names its kernels by their functions' modules: an example
    # is loaded as ``helion._testing.examples.<module>``, and the kernels the
    # examples/linear scripts call are the engine's.
    record = tmp_path / "00003.json"
    compare.write_json(
        record,
        {
            "bound_kernels": [
                {"kernel": name, "backend": "cute", "configs": [json.dumps(small)]}
                for name in (
                    f"{EXAMPLES_PACKAGE}.add.add",
                    f"{baselines.LINEAR_ENGINE_MODULE}.recurrent_step_fused",
                )
            ]
        },
    )
    # ``--pin`` adds a config to the record's, whichever name it gives the
    # kernel, and stderr lists the configs the kernel was left with.
    spellings = (add_name, f"{EXAMPLES_PACKAGE}.add.add", "add.add", "add", "add@2")
    for spelling in spellings:
        for kernel in kernels.values():
            kernel.configs = None
        pin = [f"{spelling}={json.dumps(large)}"]
        case_bench.pin_configs(SimpleNamespace(pin_from=record, pin=pin), kernels)
        assert kernels[add_name].configs == [
            helion.Config(**small),
            helion.Config(**large),
        ]
        assert kernels[step_name].configs == [helion.Config(**small)]
        pinned = capsys.readouterr().err.splitlines()
        assert [line for line in pinned if line.startswith(f"pinned {add_name}:")] == [
            f"pinned {add_name}: {json.dumps(config)}" for config in (small, large)
        ]
    # The engine's module names the engine alone: no ``add`` is there.
    with pytest.raises(ValueError, match="matches nothing"):
        pin = [f"{baselines.LINEAR_ENGINE_MODULE}.add={json.dumps(large)}"]
        case_bench.pin_configs(SimpleNamespace(pin_from=None, pin=pin), kernels)


@torch.no_grad()
def test_case_bench_pins_a_sweep_records_winner_and_scans_for_no_baseline(
    monkeypatch, tmp_path
):
    def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in helion.language.tile(out.size()):
            out[tile] = x[tile] + y[tile]
        return out

    kernel = helion.kernel(add)
    kernels = {"examples.add.add": kernel}
    monkeypatch.setattr(helion.Kernel, "__call__", lambda self, x, y: x + y)
    case = cases.Case(
        "add",
        "00_forward",
        (torch.ones(2, 3), torch.ones(2, 3)),
        {"helion": lambda x, y: kernel(x, y)},
        {"aten": torch.add},
    )
    # A sweep job's record, as taken while it listed no bound kernel.
    winner = {"block_sizes": [128]}
    sweep = tmp_path / "00002.json"
    compare.write_json(
        sweep, {"bound_kernels": [], "autotunes": [search_record("add", winner)]}
    )
    result = cpu_case_bench(
        monkeypatch, tmp_path, case, kernels, "--pin-from", str(sweep)
    )
    assert result["mode"] == "pinned" and result["eager_correctness"] == "pass"
    assert kernel.configs == [helion.Config(**winner)]

    # A baseline's reading looks for no Helion kernel; the tool takes its
    # command line as an argument.
    scans = []
    monkeypatch.setattr(
        case_bench, "example_kernels", lambda module: scans.append(module) or kernels
    )
    output = tmp_path / "baseline.json"
    command = "--module add --shape 0 --no-graph --provider baselines --impl aten"
    case_bench.main([*command.split(), "--json", str(output)])
    assert json.loads(output.read_text())["eager_correctness"] == "pass"
    assert not scans
    case_bench.main(["--module", "add", "--shape", "0", "--no-graph"])
    assert scans == ["add"]


def abab_argv(tmp_path, *argv):
    # An empty --gpu: a reading this file fails to replace finds no device.
    return [
        *("--gpu", "", "--module", "add", "--shape", "0"),
        *("--a", "cute:helion", "--b", "baselines:aten", "--rounds", "2"),
        *("--output", str(tmp_path / "abab.jsonl"), *argv),
    ]


def test_abab_fails_without_a_reading_of_both_sides(monkeypatch, tmp_path, capsys):
    traceback = "Traceback (most recent call last):\nRuntimeError: no kernels\n"
    crashed = {"returncode": 1, "stderr_tail": traceback}
    uncaptured = {"returncode": 0, "graph_calls_error": "RuntimeError: sync"}
    outcome = {}

    def timed(ms):
        return {"returncode": 0, "graph_long_ms": ms, "graph_state_warmup": "steady"}

    def run_side(args, side, spec, pin_from):
        return {"side": side, "spec": spec, **outcome[side]}

    monkeypatch.setattr(abab, "run_side", run_side)

    def summary():
        return json.loads((tmp_path / "abab.jsonl").read_text().splitlines()[-1])

    outcome.update(a=crashed, b=uncaptured)
    with pytest.raises(SystemExit) as failed:
        abab.main(abab_argv(tmp_path))
    assert failed.value.code == (
        "FAILED: no ratio: a cute:helion has no reading (exit status 1: "
        "RuntimeError: no kernels); b baselines:aten has no reading "
        "(graph_calls_error: RuntimeError: sync)"
    )
    assert summary() == {
        "summary": True,
        "error": failed.value.code.removeprefix("FAILED: "),
        "readings_a": [],
        "readings_b": [],
    }
    assert "FAILED reading of a cute:helion" in capsys.readouterr().err

    # One side's readings are not a ratio either.
    outcome.update(a=timed(1.0), b=crashed)
    with pytest.raises(SystemExit, match="b baselines:aten has no reading"):
        abab.main(abab_argv(tmp_path))
    assert summary()["readings_a"] == [1.0, 1.0]
    assert "ratio" not in summary()

    outcome.update(a=timed(1.0), b=timed(2.0))
    abab.main(abab_argv(tmp_path))
    assert summary()["ratio"] == 2.0
    assert "error" not in summary()


def test_abab_compares_the_grown_graphs_alone(monkeypatch, tmp_path, capsys):
    # ``measure_batched`` times the --graph-calls graph before it captures and
    # checks the grown one. A record whose grown graph failed still has the
    # first time, which is no reading: not the quantity the other side's
    # median is of, and of a call whose longer graph may have been wrong.
    # Whatever a record timed, its ``graph_calls_error`` leaves it out, and
    # so does the ``graph_error`` of a single-call graph that failed its
    # output check, after which the tool still times the batched graphs.
    long = {"graph_calls_ms": 1.25, "graph_long_ms": 1.0, "graph_long_calls": 256}
    error = {"graph_calls_error": "AssertionError: not close"}
    short = {"graph_calls_ms": 0.5, **error}
    single = {**long, "graph_error": "AssertionError: single call not close"}
    slower = {**long, "graph_long_ms": 2.0}
    records = {"a": [long, short, {**long, **error}, single], "b": [slower] * 4}

    def run_side(args, side, spec, pin_from):
        state = {"returncode": 0, "graph_state_warmup": "steady"}
        return {"side": side, "spec": spec, **state, **records[side].pop(0)}

    monkeypatch.setattr(abab, "run_side", run_side)
    abab.main(abab_argv(tmp_path, "--rounds", "4"))
    summary = json.loads((tmp_path / "abab.jsonl").read_text().splitlines()[-1])
    assert summary["field"] == "graph_long_ms"
    assert (summary["readings_a"], summary["readings_b"]) == ([1.0], [2.0] * 4)
    assert summary["ratio"] == 2.0 and not summary["balanced"]
    reported = capsys.readouterr().err
    failed = "FAILED reading of a cute:helion: "
    assert reported.count(f"{failed}graph_calls_error: AssertionError: not close") == 2
    assert f"{failed}graph_error: AssertionError: single call not close" in reported
    assert "unbalanced readings (1 vs 4)" in reported

    records.update(a=[short, short], b=[long, long])
    with pytest.raises(SystemExit) as no_ratio:
        abab.main(abab_argv(tmp_path))
    assert no_ratio.value.code == (
        "FAILED: no ratio: a cute:helion has no reading "
        "(graph_calls_error: AssertionError: not close)"
    )


def test_abab_readings_are_case_bench_runs_of_the_named_records(
    monkeypatch, tmp_path, capsys
):
    record = tmp_path / "raw" / "00002.json"
    record.parent.mkdir()
    record.write_text("{}")
    # The readings run from the repository root: a relative record is
    # resolved here, and a missing one fails before any reading starts.
    monkeypatch.chdir(tmp_path)
    args = abab.parse_args(abab_argv(tmp_path, "--a-pin-from", "raw/00002.json"))
    assert args.a_pin_from == record.resolve()
    assert args.b_pin_from is None
    with pytest.raises(SystemExit):
        abab.parse_args(abab_argv(tmp_path, "--b-pin-from", "raw/missing.json"))
    assert "--b-pin-from: no file" in capsys.readouterr().err
    # ``--a-pin`` is not this tool's flag, nor a short form of --a-pin-from.
    with pytest.raises(SystemExit):
        abab.parse_args(abab_argv(tmp_path, "--a-pin", "raw/00002.json"))
    assert "unrecognized arguments: --a-pin" in capsys.readouterr().err
    # Nor does the tool a reading runs take ``--pin-f`` for its --pin-from.
    with pytest.raises(SystemExit):
        case_bench.parse_args(["--module", "add", "--shape", "0", "--pin-f", "x.json"])
    assert "unrecognized arguments: --pin-f" in capsys.readouterr().err
    # A reading is the time of a batched graph, which the tool a reading runs
    # times from two calls on: fewer would fail every reading of the run.
    with pytest.raises(SystemExit):
        abab.parse_args(abab_argv(tmp_path, "--graph-calls", "1"))
    assert "--graph-calls must be at least 2" in capsys.readouterr().err

    monkeypatch.setenv("HELION_FORCE_AUTOTUNE", "1")

    def run(command, *, env, cwd, capture_output, text):
        assert command[:2] == [sys.executable, str(abab.BENCH)]
        child = case_bench.parse_args(command[2:])
        assert (child.module, child.shape, child.case) == ("add", 0, "00_forward")
        assert (child.provider, child.impl) == ("cute", "helion")
        assert (child.pin_from, child.graph_calls) == (record.resolve(), 16)
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert "HELION_FORCE_AUTOTUNE" not in env
        child.json.write_text(
            json.dumps({"graph_calls_error": "RuntimeError: sync", "event_ms": 1.0})
        )
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(abab.subprocess, "run", run)
    reading = abab.run_side(args, "a", args.a, args.a_pin_from)
    assert reading["pin_from"] == str(record.resolve())
    assert reading["graph_long_ms"] is None
    assert abab.failure(reading) == "graph_calls_error: RuntimeError: sync"
    assert abab.failure({"returncode": 0}) == "its result has no graph_long_ms"


def test_pins_match_a_kernel_recorded_with_a_duplicate_suffix(tmp_path):
    # ``name@2`` marks a second kernel built from one function; which of the
    # two gets the suffix depends on the collector's order, so a pin read
    # from a record that named ``name@2`` must still apply.
    record = tmp_path / "record.json"
    record.write_text(
        json.dumps(
            {
                "bound_kernels": [
                    {
                        "kernel": "examples.attention.attention@2",
                        "configs": ['{"block_sizes": [16]}', None],
                    }
                ]
            }
        )
    )
    kernels = {
        name: SimpleNamespace(configs=None)
        for name in (
            "examples.attention.attention",
            "examples.attention.attention@2",
            "examples.attention.other",
        )
    }
    case_bench.pin_configs(SimpleNamespace(pin_from=record, pin=[]), kernels)
    for name in ("examples.attention.attention", "examples.attention.attention@2"):
        assert kernels[name].configs == [helion.Config(block_sizes=[16])]
    assert kernels["examples.attention.other"].configs is None
    with pytest.raises(ValueError, match="matches nothing"):
        case_bench.pin_configs(
            SimpleNamespace(pin_from=None, pin=['missing@2={"block_sizes": [8]}']),
            kernels,
        )


def fixture_records(providers=compare.PROVIDERS):
    """A complete run of ``providers`` over three shapes: cute 1.0 ms, triton
    2.0 ms, baselines 1.5 ms on every shape."""
    run = {
        "schema": compare.SCHEMA,
        "status": "complete",
        "modules": ["add"],
        "providers": list(providers),
        "shapes": [0, 1, 2],
    }
    records = []
    for shape in run["shapes"]:
        records.append(
            {
                "module": "add",
                "shape": shape,
                "provider": "inventory",
                "status": "ok",
                "cases": [{"name": "00_forward"}],
            }
        )
        for provider, latency in (("cute", 1.0), ("triton", 2.0), ("baselines", 1.5)):
            if provider not in providers:
                continue
            records.append(
                {
                    "module": "add",
                    "case": "00_forward",
                    "shape": shape,
                    "provider": provider,
                    "impl": provider,
                    "status": "ok",
                    "graph_ms": latency,
                    "graph_state_warmup": "16 eager launches on side streams",
                    "eager_correctness": "pass",
                    "graph_correctness": "pass",
                    "post_measurement_correctness": "pass",
                }
            )
    return run, records


def test_report_names_the_graph_dispatch_state_and_marks_disagreement():
    from benchmarks.cute.example_report import graph_state_lines

    run, records = fixture_records()
    data = aggregate(run, records)
    assert data["graph_states"] == {"16 eager launches on side streams": 9}
    (line,) = graph_state_lines(data["graph_states"])
    assert line.startswith("Graph dispatch state of all 9 measured records: 16 eager")
    # A record from before the field existed, and one whose warm-up failed:
    # the run's readings are no longer all comparable, and the report says so
    # instead of averaging across regimes.
    del records[1]["graph_state_warmup"]
    records[2]["graph_state_warmup"] = "failed: RuntimeError: busy"
    data = aggregate(run, records)
    assert data["graph_states"] == {
        "16 eager launches on side streams": 7,
        "failed: RuntimeError: busy": 1,
        "unrecorded": 1,
    }
    (line,) = graph_state_lines(data["graph_states"])
    assert line.startswith("WARNING: the measured records disagree")
    assert "unrecorded (1)" in line and "failed: RuntimeError: busy (1)" in line


def test_higher_is_better_and_incomplete_shapes_are_not_dropped():
    run, records = fixture_records()
    variant = aggregate(run, records)["variants"][0]
    assert variant["cute_vs_triton"] == pytest.approx(2)
    assert variant["cute_vs_best"] == pytest.approx(1.5)
    records[-1].update(status="error", error="missing optional package")
    result = aggregate(run, records)
    assert result["variants"][0]["status"] == "incomplete"
    assert result["variants"][0]["valid_shapes"] == 2
    assert result["failures"] == [records[-1]]


def test_eager_only_baselines_are_listed_not_ranked():
    run, records = fixture_records()
    eager_only = {
        "module": "add",
        "case": "00_forward",
        "shape": 0,
        "provider": "baselines",
        "impl": "aten.loop",
        "status": "ok",
        "graph_capturable": False,
        "graph_ms": None,
        "event_ms": 0.9,
        "eager_correctness": "pass",
        "post_measurement_correctness": "pass",
    }
    data = aggregate(run, [*records, eager_only])
    assert data["uncapturable"] == [eager_only] and data["failures"] == []
    shape0 = data["shapes"][0]
    assert (shape0["baselines_ms"], shape0["baselines_impl"]) == (1.5, "baselines")
    assert data["variants"][0]["status"] == "ok"
    # Helion kernels are never eager-only, and an eager-only record still has
    # to have passed its eager checks.
    with pytest.raises(ValueError, match="not captured"):
        aggregate(run, [*records, {**eager_only, "provider": "cute", "impl": "h2"}])
    with pytest.raises(ValueError, match="missing correctness"):
        aggregate(run, [*records, {**eager_only, "eager_correctness": "failed"}])


def test_completeness_and_speedups_follow_the_runs_providers():
    # A run restricted to ``--providers cute,baselines`` has no Triton
    # records by design: its shape rows are complete and ranked against the
    # baselines, and the Triton speedup is not reported rather than N/A.
    run, records = fixture_records(["cute", "baselines"])
    data = aggregate(run, records)
    assert data["ratios"] == ["cute_vs_best"]
    for row in data["shapes"]:
        assert row["status"] == "ok" and "triton_ms" not in row
        assert row["cute_vs_best"] == pytest.approx(1.5)
        assert "cute_vs_triton" not in row
    (variant,) = data["variants"]
    assert variant["status"] == "ok" and variant["valid_shapes"] == 3
    assert variant["cute_vs_best"] == pytest.approx(1.5)
    assert "cute_vs_triton" not in variant
    # A record from a provider the run did not request is a corrupt run.
    _, (_, triton, *_) = fixture_records(["triton"])
    with pytest.raises(ValueError, match="did not request"):
        aggregate(run, [*records, triton])
    # Without baselines the best compared implementation is Triton's.
    run, records = fixture_records(["cute", "triton"])
    (variant,) = aggregate(run, records)["variants"]
    assert (variant["cute_vs_triton"], variant["cute_vs_best"]) == (2.0, 2.0)
    # A run without CuTe compares nothing against CuTe: rows are complete
    # and carry their latencies, no speedup is defined.
    run, records = fixture_records(["triton", "baselines"])
    data = aggregate(run, records)
    assert data["ratios"] == []
    assert all(row["status"] == "ok" for row in data["shapes"])
    assert data["variants"] == [
        {
            "variant": "add/00_forward",
            "valid_shapes": 3,
            "requested_shapes": 3,
            "status": "ok",
        }
    ]
    # A results.json from before the field compared exactly PROVIDERS, so it
    # reports as a run of them.
    run, records = fixture_records()
    expected = aggregate(run, records)
    del run["providers"]
    assert aggregate(run, records) == expected
    assert expected["ratios"] == ["cute_vs_triton", "cute_vs_best"]


@pytest.mark.parametrize("corruption", ["nan", "zero", "correctness", "duplicate"])
def test_invalid_results_are_rejected(corruption):
    run, records = fixture_records()
    if corruption == "nan":
        records[-1]["graph_ms"] = float("nan")
    elif corruption == "zero":
        records[-1]["graph_ms"] = 0
    elif corruption == "correctness":
        records[-1]["graph_correctness"] = "failed"
    else:
        records.append(copy.deepcopy(records[-1]))
    with pytest.raises(ValueError):
        aggregate(run, records)


@pytest.mark.parametrize(
    "providers",
    [compare.PROVIDERS, ("cute", "baselines"), ("baselines",)],
    ids=["all", "cute-baselines", "baselines-only"],
)
def test_report_reads_pinned_results_and_generates_matplotlib_chart(
    providers, tmp_path
):
    pytest.importorskip("matplotlib")
    run, records = fixture_records(providers)
    run["jobs"] = []
    for index, record in enumerate(records):
        path = tmp_path / f"{index}.json"
        content = json.dumps(record).encode()
        path.write_bytes(content)
        run["jobs"].append(
            {"path": path.name, "sha256": hashlib.sha256(content).hexdigest()}
        )
    source = tmp_path / "results.json"
    source.write_text(json.dumps(run))
    report_results(source, tmp_path / "report")
    report = (tmp_path / "report/report.md").read_text()
    measured = 3 * len(providers)
    assert (
        f"Graph dispatch state of all {measured} measured records: 16 eager" in report
    )
    assert "0 baseline jobs synchronize with the host" in report
    table = [line for line in report.splitlines() if line.startswith("| add/")]
    if "cute" in providers:
        # The chart and the table carry one column per reported speedup.
        png = tmp_path / "report/speedups.png"
        assert png.read_bytes().startswith(b"\x89PNG")
        assert "higher is better" in report
        assert ("vs Triton" in report) is ("triton" in providers)
        assert table == [
            "| add/00_forward | 3/3 | 2.000× | 1.500× |"
            if "triton" in providers
            else "| add/00_forward | 3/3 | 1.500× |"
        ]
    else:
        assert not (tmp_path / "report/speedups.png").exists()
        assert "no CuTe speedups are reported" in report
        assert table == ["| add/00_forward | 3/3 |"]
    assert json.loads((tmp_path / "report/uncapturable.json").read_text()) == []
    (tmp_path / "0.json").write_text("{}")
    with pytest.raises(ValueError, match="hash changed"):
        report_results(source, tmp_path / "invalid")


def test_failed_module_inventories_remain_visible():
    run, records = fixture_records()
    run["modules"].append("exp")
    records.extend(
        {
            "module": "exp",
            "shape": shape,
            "provider": "inventory",
            "status": "error",
            "error": "fixture unavailable",
        }
        for shape in run["shapes"]
    )
    result = aggregate(run, records)
    missing = next(
        row for row in result["variants"] if row["variant"].startswith("exp/")
    )
    assert missing["status"] == "incomplete" and missing["valid_shapes"] == 0
    assert len(result["inventory"]) == 6
    assert sum(row["status"] == "ok" for row in result["inventory"]) == 3
    assert len(result["failures"]) == 3


def test_provenance_records_power_limit_and_software(monkeypatch):
    monkeypatch.setattr(
        compare.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout="GPU-123, NVIDIA B200, 750.00, 580.0\n"
        ),
    )
    monkeypatch.setattr(
        compare.importlib.metadata, "version", lambda package: f"{package}-test"
    )
    result = compare.provenance("2")
    assert result["gpu_properties"] == {
        "uuid": "GPU-123",
        "name": "NVIDIA B200",
        "power_limit_w": 750.0,
        "driver_version": "580.0",
    }
    assert result["software"]["torch"] == "torch-test"
    assert result["software"]["quack-kernels"] == "quack-kernels-test"


def test_run_restricts_jobs_to_requested_cases(monkeypatch, tmp_path):
    from benchmarks.cute import compare_attention_backends

    launched = []

    def fake_run(command, **kwargs):
        assert "worker" not in command
        return SimpleNamespace(returncode=1, stdout="")

    def fake_popen(command, **kwargs):
        option = dict(zip(command[3::2], command[4::2], strict=False))
        result = {
            "module": option["--module"],
            "shape": int(option["--shape"]),
            "case": option["--case"],
            "provider": option["--provider"],
            "impl": option["--impl"],
            "status": "ok",
        }
        if option["--provider"] == "inventory":
            result["cases"] = [
                {"name": name, "kernels": ["helion"], "baselines": ["aten"]}
                for name in ("00_forward", "01_backward")
            ]
        else:
            launched.append((option["--case"], option["--provider"]))
        # The worker gets the GPU that was checked, by UUID: CUDA's index
        # need not be nvidia-smi's "0".
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-0"
        if option["--provider"] == "triton":
            # Killed while it wrote its result: a round that failed, not the
            # end of the run.
            Path(option["--output"]).write_text(json.dumps(result)[:9])
            return SimpleNamespace(
                returncode=-9, pid=-1, wait=lambda: reaped.append("reaped")
            )
        Path(option["--output"]).write_text(json.dumps(result))
        assert kwargs["start_new_session"]
        return SimpleNamespace(
            returncode=0, pid=-1, wait=lambda: reaped.append("reaped")
        )

    reaped = []
    checked = []

    def fake_check(gpu, **kwargs):
        checked.append(gpu)
        return "GPU-0"

    monkeypatch.setattr(compare.subprocess, "run", fake_run)
    monkeypatch.setattr(compare.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        compare, "_wait_unreaped", lambda process: reaped.append("exited")
    )
    monkeypatch.setattr(compare.os, "killpg", lambda pid, sig: reaped.append(pid))
    monkeypatch.setattr(compare, "check_gpu_idle", fake_check)
    monkeypatch.setattr(compare, "provenance", lambda gpu: {})
    monkeypatch.setattr(
        compare_attention_backends, "_git_source_snapshot", lambda *args: None
    )
    args = SimpleNamespace(
        modules="add",
        shapes="0",
        cases="01_backward",
        providers="",
        impls="",
        seed=1,
        gpu="0",
        repetitions=1,
        output=tmp_path / "run",
    )
    monkeypatch.delenv("HELION_BENCHMARK_GRAPH_WARMUP", raising=False)
    compare.run(args)
    record = json.loads((tmp_path / "run" / "results.json").read_text())
    assert record["status"] == "complete"
    assert record["cases"] == ["01_backward"]
    assert record["providers"] == ["cute", "triton", "baselines"]
    assert record["impls"] is None
    assert record["graph_state"].startswith("steady:")
    assert "graph_state" in record["timer"]
    assert sorted(launched) == [
        ("01_backward", "baselines"),
        ("01_backward", "cute"),
        ("01_backward", "triton"),
    ]
    # Every worker's session (inventory included) is ended, and the worker
    # reaped behind the signal: its process id names the group until then.
    assert reaped == ["exited", -1, "reaped"] * 4
    # --gpu names the GPU once; every later check is of the recorded UUID.
    assert checked == ["0", "GPU-0", "GPU-0", "GPU-0", "GPU-0"]
    statuses = [job["status"] for job in record["jobs"]]
    assert statuses.count("process_error") == 1
    (failed,) = (job for job in record["jobs"] if job["status"] == "process_error")
    result = json.loads((tmp_path / "run" / failed["path"]).read_text())
    assert (result["provider"], result["returncode"]) == ("triton", -9)


def test_run_filters_jobs_and_marks_a_crashed_baseline_unavailable(
    monkeypatch, tmp_path
):
    from benchmarks.cute import compare_attention_backends

    launched = []
    inventory = {"status": "ok"}

    def fake_popen(command, **kwargs):
        option = dict(zip(command[3::2], command[4::2], strict=False))
        result = {
            "module": option["--module"],
            "shape": int(option["--shape"]),
            "case": option["--case"],
            "provider": option["--provider"],
            "impl": option["--impl"],
            "status": "ok",
        }
        returncode = 0
        if option["--provider"] == "inventory":
            result["status"] = inventory["status"]
            result["cases"] = [
                {
                    "name": "01_backward",
                    "kernels": ["helion", "helion_fast"],
                    "baselines": ["aten", "torch.compile"],
                }
            ]
        else:
            launched.append((option["--provider"], option["--impl"]))
            # A worker that dies writes no record.
            returncode = -11 if option["--impl"] in {"aten", "helion"} else 0
        if returncode == 0:
            Path(option["--output"]).write_text(json.dumps(result))
        return SimpleNamespace(returncode=returncode, pid=-1, wait=lambda: 0)

    monkeypatch.setattr(
        compare.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1)
    )
    monkeypatch.setattr(compare.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(compare, "_wait_unreaped", lambda process: None)
    monkeypatch.setattr(compare.os, "killpg", lambda pid, sig: None)
    monkeypatch.setattr(compare, "check_gpu_idle", lambda gpu, **kwargs: "GPU-0")
    monkeypatch.setattr(compare, "provenance", lambda gpu: {})
    monkeypatch.setattr(
        compare_attention_backends, "_git_source_snapshot", lambda *args: None
    )
    monkeypatch.delenv("HELION_BENCHMARK_GRAPH_WARMUP", raising=False)
    args = SimpleNamespace(
        modules="add",
        shapes="0",
        cases="",
        providers="baselines,cute",
        impls="aten,helion,torch.compile",
        seed=1,
        gpu="0",
        repetitions=1,
        output=tmp_path / "run",
    )
    compare.run(args)
    record = json.loads((tmp_path / "run" / "results.json").read_text())
    assert record["providers"] == ["baselines", "cute"]
    assert record["impls"] == ["aten", "helion", "torch.compile"]
    assert sorted(launched) == [
        ("baselines", "aten"),
        ("baselines", "torch.compile"),
        ("cute", "helion"),
    ]
    statuses = {}
    for job in record["jobs"][1:]:
        row = json.loads((tmp_path / "run" / job["path"]).read_text())
        statuses[(row["provider"], row["impl"])] = (
            job["status"],
            row.get("returncode"),
        )
    # A dead baseline worker is a baseline this machine cannot provide; a
    # dead Helion worker is a failure.
    assert statuses == {
        ("baselines", "aten"): ("baseline_unavailable", -11),
        ("baselines", "torch.compile"): ("ok", None),
        ("cute", "helion"): ("process_error", -11),
    }
    args.providers, args.output = "quack", tmp_path / "rejected"
    with pytest.raises(ValueError, match="--providers"):
        compare.run(args)
    # An implementation name no requested case offers is refused after the
    # inventories, before any job runs.
    args.providers, args.impls = "baselines,cute", "aten,helion_fastest"
    args.output = tmp_path / "rejected_impl"
    launched.clear()
    with pytest.raises(ValueError, match=r"--impls .*\['helion_fastest'\]"):
        compare.run(args)
    assert launched == []
    # So is a name the requested providers never draw: a baseline under
    # `--providers cute` would otherwise pass validation and launch nothing.
    args.providers, args.impls = "cute", "aten"
    args.output = tmp_path / "rejected_provider_impl"
    with pytest.raises(ValueError, match=r"--impls .*\['aten'\]"):
        compare.run(args)
    assert launched == []
    # With every inventory failed there is nothing to check --impls against;
    # the run completes with the inventory failures recorded.
    inventory["status"] = "error"
    args.output = tmp_path / "no_inventory"
    compare.run(args)
    record = json.loads((args.output / "results.json").read_text())
    assert record["status"] == "complete"
    assert [job["status"] for job in record["jobs"]] == ["error"]
    assert launched == []


def test_gpu_idle_check_waits_out_a_departing_process(monkeypatch):
    apps = iter(["GPU-0, 123\n", ""])

    def fake_run(command, **kwargs):
        if "--query-gpu=uuid" in command:
            return SimpleNamespace(stdout="GPU-0\n")
        return SimpleNamespace(stdout=next(apps))

    monkeypatch.setattr(compare.subprocess, "run", fake_run)
    monkeypatch.setattr(compare.time, "sleep", lambda seconds: None)
    assert compare.check_gpu_idle("0", grace_seconds=30.0) == "GPU-0"
    apps = iter(["GPU-0, 123\n"] * 2)
    with pytest.raises(RuntimeError, match="busy"):
        compare.check_gpu_idle("0", grace_seconds=5.0)


def _linattn_job(impl: str, status: str, ms: float | None, **fields: object) -> dict:
    job = {"variant": "vanilla", "shape": "s0", "impl": impl, "status": status}
    if ms is not None:
        job.update(fwd_ms=ms, fb_ms=3 * ms, fwd_error=0.0, bwd_errors={})
    return {**job, **fields}


def _linattn_record(**fields: object) -> dict:
    return {
        "variants": ["vanilla"],
        "shapes": {"s0": [8, 8, 1024, 64, 64]},
        "impls": ["helion-cute", "helion-triton", "aten-chunked"],
        "abab": 2,
        "effort": "full",
        "status": "complete",
        "source_commit": "0" * 40,
        "timer": "timer",
        "gpu_properties": {"name": "GPU"},
        **fields,
    }


def test_linattn_summary_keeps_failed_rounds_out_of_the_ranking():
    """A cell with a failed round is marked, whichever round failed, and
    neither sets the best baseline nor gets a ratio."""
    jobs = [
        _linattn_job("helion-cute", "ok", 1.0),
        _linattn_job("helion-cute", "ok", 1.0),
        _linattn_job("helion-triton", "error", None),
        _linattn_job("helion-triton", "ok", 0.5),
        # Wrong numbers, with timings: the fastest one must not win.
        _linattn_job("aten-chunked", "numerics", 0.1, fwd_error="nan"),
        _linattn_job("aten-chunked", "process_error", None),
    ]
    record = _linattn_record()
    summary = linattn.summarize(record, jobs)
    (row,) = summary["rows"]
    statuses = {impl: cell["status"] for impl, cell in row["impls"].items()}
    assert statuses == {
        "helion-cute": "ok",
        "helion-triton": "error",
        "aten-chunked": "numerics",
    }
    assert row["impls"]["aten-chunked"]["fwd_error"] == "nan"
    assert (row["best_fwd_ms"], row["ratio_fwd_ms"]) == (None, None)
    assert (summary["geomean_fwd"], summary["geomean_fb"]) == (None, None)
    text = linattn.markdown(record, summary)
    assert "| 1.000 | 0.500! | 0.100! | n/a | n/a |" in text
    # With the failed baselines gone the remaining one ranks.
    jobs[2] = _linattn_job("helion-triton", "ok", 0.5)
    (row,) = linattn.summarize(record, jobs)["rows"]
    assert (row["best_fwd_ms"], row["ratio_fwd_ms"]) == ("helion-triton", 0.5)
    # A failing helion-cute gets no ratio either.
    jobs[0] = _linattn_job("helion-cute", "error", None)
    (row,) = linattn.summarize(record, jobs)["rows"]
    assert row["impls"]["helion-cute"]["status"] == "error"
    assert (row["best_fwd_ms"], row["ratio_fwd_ms"]) == ("helion-triton", None)


def test_linattn_report_marks_an_interrupted_run():
    """A run that stopped early says so, and a cell with fewer rounds than
    asked for is not `ok`."""
    record = _linattn_record(status="running")
    jobs = [
        _linattn_job("helion-cute", "ok", 1.0),
        _linattn_job("helion-cute", "ok", 1.0),
        _linattn_job("helion-triton", "ok", 2.0),
    ]
    summary = linattn.summarize(record, jobs)
    (row,) = summary["rows"]
    assert row["impls"]["helion-triton"]["status"] == "incomplete"
    assert row["impls"]["aten-chunked"]["status"] == "missing"
    assert row["ratio_fwd_ms"] is None
    text = linattn.markdown(record, summary)
    assert "**The run did not finish** (status `running`)" in text
    assert "| 1.000 | 2.000! | missing |" in text
    assert "did not finish" not in linattn.markdown(_linattn_record(), summary)


def test_linattn_errors_are_json_numbers_or_text():
    assert linattn.json_error(0.25) == 0.25
    assert linattn.json_error(float("nan")) == "nan"
    assert linattn.json_error(float("inf")) == "inf"
    assert linattn.worst_error([0.5, 2.0, 1.0]) == 2.0
    assert linattn.worst_error([0.5, "nan", 3.0]) == "nan"
    assert linattn.worst_error([]) is None
    # The result file takes them (write_json refuses a NaN number).
    compare.json.dumps({"fwd_error": linattn.json_error(float("nan"))}, allow_nan=False)


def test_linattn_gpu_node_cpus(monkeypatch, tmp_path):
    """The CPUs of the GPU's NUMA node, read from sysfs; None where it names
    none."""
    props = SimpleNamespace(pci_domain_id=9, pci_bus_id=6, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    device = tmp_path / "bus/pci/devices/0009:06:00.0"
    device.mkdir(parents=True)
    for node, cpulist in ((0, "0-3,8,10-11\n"), (1, "\n")):
        directory = tmp_path / f"devices/system/node/node{node}"
        directory.mkdir(parents=True)
        (directory / "cpulist").write_text(cpulist)
    assert linattn.gpu_node_cpus(0, tmp_path) is None  # no numa_node file
    (device / "numa_node").write_text("0\n")
    assert linattn.gpu_node_cpus(0, tmp_path) == {0, 1, 2, 3, 8, 10, 11}
    (device / "numa_node").write_text("1\n")  # a node without CPUs
    assert linattn.gpu_node_cpus(0, tmp_path) is None
    (device / "numa_node").write_text("-1\n")  # the host names no node
    assert linattn.gpu_node_cpus(0, tmp_path) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux CPU affinity")
def test_matmul_timing_cpus(monkeypatch):
    """The matmul comparison restricts its process to the CPUs of the GPU's
    node that it is allowed to run on, and records what the request came
    to."""
    allowed = os.sched_getaffinity(0)
    first, outside = min(allowed), max(allowed) + 1
    restricted: list[set[int]] = []
    monkeypatch.setattr(linattn, "restrict_threads", restricted.append)

    def request(timing_cpus: str, node: set[int] | None) -> list[int] | None:
        monkeypatch.setattr(linattn, "gpu_node_cpus", lambda device: node)
        args = SimpleNamespace(timing_cpus=timing_cpus)
        matmul._restrict_timing_cpus(args)
        return args.timing_cpu_list

    assert request("gpu-node", {first, outside}) == [first]
    assert restricted == [{first}]
    # The host names no node for the GPU, or none of its CPUs is allowed.
    assert request("gpu-node", None) is None
    assert request("gpu-node", {outside}) is None
    assert request("inherit", {first}) is None
    assert len(restricted) == 1
    assert os.sched_getaffinity(0) == allowed


def test_matmul_do_bench_records_every_event_on_one_stream():
    """The matmul comparison's timing loop is do_bench's (an estimate of five
    flushed calls, the warmup, then flush, event, call, event per sample),
    and it asks for the current stream once: no stream object per record."""
    log: list[str] = []
    now = [0.0]
    stream, cache = object(), object()
    streams_fetched: list[object] = []

    class FakeEvent:
        def __init__(self, enable_timing: bool) -> None:
            assert enable_timing
            self.at = float("nan")

        def record(self, on: object) -> None:
            assert on is stream
            log.append("record")
            self.at = now[0]

        def elapsed_time(self, end: FakeEvent) -> float:
            return end.at - self.at

    class Interface:
        Event = FakeEvent

        def synchronize(self) -> None:
            log.append("sync")

        def current_stream(self) -> object:
            streams_fetched.append(stream)
            return stream

    class Driver:
        def get_device_interface(self) -> Interface:
            return Interface()

        def get_empty_cache_for_benchmark(self) -> object:
            return cache

        def clear_cache(self, flushed: object) -> None:
            assert flushed is cache
            log.append("clear")
            now[0] += 1.0

    # The first call, five for the estimate and four of warmup take 0.5 ms
    # each; the three timed ones 0.5, 0.5 and 2 ms.
    durations = iter([0.5] * 12 + [2.0])

    def fn() -> None:
        log.append("fn")
        now[0] += next(durations)

    # Five flushed calls take 7.5 ms: 1.5 ms per call, so 4 warmup calls
    # and 3 samples. Their mean is 1 ms (the median and the minimum 0.5).
    mean = matmul._do_bench(fn, warmup_ms=6, rep_ms=5, driver=Driver())
    assert mean == 1.0
    assert streams_fetched == [stream]
    sample = ["clear", "record", "fn", "record"]
    assert log == [
        "fn",
        "sync",
        "record",
        *["clear", "fn"] * 5,
        "record",
        "sync",
        *["fn"] * 4,
        *sample * 3,
        "sync",
    ]


def test_matmul_main_restricts_only_the_processes_that_launch(monkeypatch, capsys):
    """The matmul comparison restricts the processes whose launches are
    timed or profiled (one implementation, the Nsight Compute target, the
    diagnostic sweep). The parent of `--impl all` and a mode that prints a
    command need no CUDA device, and the profiled child is told the choice."""
    restricted: list[str] = []
    monkeypatch.setattr(
        matmul, "_restrict_timing_cpus", lambda args: restricted.append(args.impl)
    )
    for runner in (
        "_run_impl",
        "_run_all",
        "_run_helion_two_cta_ncu_target",
        "_run_helion_two_cta_diagnostic_sweep",
    ):
        # Each runner reports what was restricted by the time it starts.
        monkeypatch.setattr(matmul, runner, lambda args: {"restricted": [*restricted]})

    def run(*argv: str) -> dict[str, object]:
        restricted.clear()
        monkeypatch.setattr(
            sys, "argv", ["compare_matmul_backends.py", *argv, "--json"]
        )
        matmul.main()
        return json.loads(capsys.readouterr().out)

    assert run("--impl", "aten") == {"restricted": ["aten"]}
    assert run("--helion-two-cta-ncu-target") == {"restricted": ["all"]}
    assert run("--helion-two-cta-diagnostic-sweep") == {"restricted": ["all"]}
    assert run("--impl", "all") == {"restricted": []}
    command = run(
        "--helion-two-cta-ncu-report", "--ncu-command-only", "--timing-cpus", "inherit"
    )["command"]
    assert restricted == []
    assert isinstance(command, list)
    assert command[command.index("--timing-cpus") + 1] == "inherit"


# The shapes: a general one, then one row (M = 1), one column (N = 1, where
# the bias is a single element), one K slice, and a bias of two elements
# that are each other's negatives. Reversing an input along its first
# dimension leaves the singleton ones as they were, and reversing and
# negating it leaves that bias.
@pytest.mark.parametrize(
    "m, n, k", [(4, 6, 5), (1, 6, 5), (4, 1, 5), (4, 6, 1), (4, 2, 5)]
)
def test_matmul_input_check_names_the_input_a_call_prepared_ahead(m, n, k):
    """The matmul comparison's input check passes a call that reads its
    inputs when it is called, and names the input of which a call uses
    values it took while it was prepared; the inputs keep their values."""
    args = SimpleNamespace(epilogue="bias_residual_gelu")
    dtype = torch.float32
    generator = torch.Generator().manual_seed(0)
    inputs = (
        torch.randn(m, k, generator=generator),
        torch.randn(k, n, generator=generator),
        torch.randn(n, generator=generator),
        torch.randn(m, n, generator=generator),
    )
    if n == 2:
        inputs[2].copy_(torch.tensor([1.0, -1.0]))
    prepared_values = [tensor.clone() for tensor in inputs]
    expected = matmul._matmul_expected(args, *inputs, dtype)

    def reads_its_inputs() -> torch.Tensor:
        return matmul._matmul_expected(args, *inputs, dtype)

    matmul._check_reads_call_inputs(
        args, "reads", reads_its_inputs, inputs, expected, dtype
    )
    for index, name in enumerate(("a", "b", "bias", "residual")):
        # As the quack-direct wrapper once took half the residual ahead of
        # its timed call: this call reads one input from an earlier copy.
        operands = list(inputs)
        operands[index] = prepared_values[index]

        def prepared_ahead(operands: list[torch.Tensor] = operands) -> torch.Tensor:
            return matmul._matmul_expected(args, *operands, dtype)

        with pytest.raises(AssertionError, match=f"`{name}` made after"):
            matmul._check_reads_call_inputs(
                args, "prepared", prepared_ahead, inputs, expected, dtype
            )
    for tensor, prepared in zip(inputs, prepared_values, strict=True):
        assert torch.equal(tensor, prepared)


def test_matmul_input_check_names_an_input_inside_the_gate_tolerance():
    """A call that leaves out an input which is smaller than the gate's
    tolerance passes the gate on the prepared values. The check moves the
    input until no result can pass against both references, so the call is
    named all the same."""
    args = SimpleNamespace(epilogue="bias")
    dtype = torch.bfloat16
    a = torch.eye(2, dtype=dtype)
    b = torch.eye(2, dtype=dtype)
    bias = torch.full((2,), 0.375, dtype=dtype)
    expected = matmul._matmul_expected(args, a, b, bias, None, dtype)

    def without_bias() -> torch.Tensor:
        return a @ b

    matmul._check_close(without_bias(), expected, dtype)
    with pytest.raises(AssertionError, match="`bias` made after"):
        matmul._check_reads_call_inputs(
            args, "no bias", without_bias, (a, b, bias, None), expected, dtype
        )
    matmul._check_reads_call_inputs(
        args,
        "reads",
        lambda: matmul._matmul_expected(args, a, b, bias, None, dtype),
        (a, b, bias, None),
        expected,
        dtype,
    )
    assert torch.equal(bias, torch.full((2,), 0.375, dtype=dtype))


def test_matmul_input_check_moves_an_input_behind_an_activation_both_ways():
    """A product that ReLU holds at zero stays there when the input moves
    the wrong way, whatever the input's size: the check moves it the other
    way too, and then tells the call that reads it from the one that does
    not."""
    args = SimpleNamespace(epilogue="relu")
    dtype = torch.bfloat16
    # relu(-0.5) = 0. Reversed and negated: relu(0.5), inside the gate's two
    # tolerances; `a` moved up: -16.5, -128.5, -1024.5, all zero.
    a = torch.full((1, 128), 0.125, dtype=dtype)
    b = torch.full((128, 1), -0.03125, dtype=dtype)
    prepared = a.clone()
    expected = matmul._matmul_expected(args, a, b, None, None, dtype)
    assert expected.item() == 0.0
    matmul._check_reads_call_inputs(
        args,
        "reads",
        lambda: matmul._matmul_expected(args, a, b, None, None, dtype),
        (a, b, None, None),
        expected,
        dtype,
    )
    with pytest.raises(AssertionError, match="`a` made after"):
        matmul._check_reads_call_inputs(
            args,
            "prepared",
            lambda: matmul._matmul_expected(args, prepared, b, None, None, dtype),
            (a, b, None, None),
            expected,
            dtype,
        )
    assert torch.equal(a, prepared)


def test_matmul_input_check_refuses_an_input_the_reference_does_not_read():
    """An input that no change makes visible in the reference cannot be
    checked (here a bias handed to a problem without one): that is reported
    as the check's own error, and no call is blamed for it."""
    args = SimpleNamespace(epilogue="none")
    dtype = torch.float32
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(3, 4, generator=generator)
    b = torch.randn(4, 2, generator=generator)
    bias = torch.randn(2, generator=generator)
    prepared = bias.clone()
    expected = matmul._matmul_expected(args, a, b, bias, None, dtype)
    with pytest.raises(RuntimeError, match="no change of `bias` moves the reference"):
        matmul._check_reads_call_inputs(
            args,
            "reads",
            lambda: matmul._matmul_expected(args, a, b, bias, None, dtype),
            (a, b, bias, None),
            expected,
            dtype,
        )
    assert torch.equal(bias, prepared)


# The precision a process may have set: the default, TF32 allowed (what the
# harness's aten baseline sets), and bf16 allowed as well.
@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_matmul_reference_is_strict_fp32(precision):
    """The matmul comparison's reference is computed with TF32 off, also in
    a process that has allowed it, and leaves the precision as it was."""
    seen: list[tuple[str, bool]] = []

    class Operand:
        def __matmul__(self, other: object) -> torch.Tensor:
            seen.append(
                (
                    torch.get_float32_matmul_precision(),
                    torch.backends.cuda.matmul.allow_tf32,
                )
            )
            return torch.zeros(2, 2)

    args = SimpleNamespace(epilogue="none")
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        matmul._matmul_expected(args, Operand(), Operand(), None, None, torch.float32)
        assert seen == [("highest", False)]
        assert torch.get_float32_matmul_precision() == precision
    finally:
        torch.set_float32_matmul_precision(before)


def test_matmul_fixed_config_has_tcgen05_fields_for_cute_only(monkeypatch):
    """`--helion-force-config 1` builds a tcgen05 config for the CuTe
    backend; helion-triton, which `--impl all` hands the same arguments,
    gets the fields that are not tcgen05's."""
    monkeypatch.setattr(sys, "argv", ["compare_matmul_backends.py"])
    args = matmul.parse_args()
    args.helion_backend = "cute"
    cute = matmul._make_helion_config_from_args(args).config
    args.helion_backend = "triton"
    triton = matmul._make_helion_config_from_args(args).config
    assert cute["tcgen05_cluster_m"] == args.helion_cluster_m
    assert not [key for key in triton if key.startswith("tcgen05_")]
    assert triton == {
        key: value for key, value in cute.items() if not key.startswith("tcgen05_")
    }
    assert triton["block_sizes"] == [128, 256, 128]


def test_matmul_fp8_gate_rejects_a_nan_result():
    """The fp8 gate of the matmul comparison compares a relative error with
    its limit; a NaN in the result must not pass as within it."""
    expected = torch.tensor([1.0, -2.0, 4.0])
    fp8 = torch.float8_e4m3fn
    matmul._check_close(expected * 1.02, expected, fp8)
    with pytest.raises(AssertionError, match="fp8 mismatch"):
        matmul._check_close(expected * 1.5, expected, fp8)
    with pytest.raises(AssertionError, match="fp8 mismatch"):
        matmul._check_close(torch.tensor([1.0, float("nan"), 4.0]), expected, fp8)


def test_linattn_report_names_jobs_that_kept_their_affinity():
    """A job that asked for the GPU's node and timed with the inherited
    affinity is counted in the summary and named in the header."""
    record = _linattn_record(sustain_ms=2000, timing_cpus="gpu-node")
    bound = _linattn_job(
        "helion-cute", "ok", 1.0, timing_cpus="gpu-node", timing_cpu_list=[0, 1]
    )
    loose = _linattn_job(
        "helion-triton", "ok", 2.0, timing_cpus="gpu-node", timing_cpu_list=None
    )
    summary = linattn.summarize(record, [bound, loose])
    assert summary["timing_cpus_not_applied"] == 1
    header = linattn.markdown(record, summary).splitlines()[0]
    assert "timing_cpus=gpu-node (inherited affinity in 1 jobs" in header
    summary = linattn.summarize(record, [bound])
    assert summary["timing_cpus_not_applied"] == 0
    header = linattn.markdown(record, summary).splitlines()[0]
    assert "sustain_ms=2000, timing_cpus=gpu-node, commit=" in header
    # A record from before the option: nothing asked for, nothing to name.
    old = _linattn_record()
    summary = linattn.summarize(old, [_linattn_job("helion-cute", "ok", 1.0)])
    assert (summary["timing_cpus"], summary["timing_cpus_not_applied"]) == (
        "inherit",
        0,
    )
    assert summary["timer"] == "timer"  # says which statistic the cells rank
