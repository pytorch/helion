"""Checks of the TritonBench harness helpers in benchmarks/run.py."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import types
from types import SimpleNamespace
from typing import Callable
from typing import Iterator

from benchmarks import run as benchmark_run
import pytest
import torch

from helion._testing import import_example

pytestmark = pytest.mark.cpu_only


def test_ragged_attention_uses_operator_alpha(monkeypatch: pytest.MonkeyPatch) -> None:
    jagged_hstu_attn = import_example("jagged_hstu_attn")

    def capture(*, alpha: float, **kwargs: object) -> torch.Tensor:
        return torch.tensor(alpha)

    monkeypatch.setattr(jagged_hstu_attn, "_helion_jagged_attention_kernel", capture)
    x = torch.zeros(4, 1, 16)
    args = (x, x, x, torch.tensor([0, 4]), None, 4)
    wrapper = jagged_hstu_attn.ragged_attention_tritonbench
    assert wrapper(SimpleNamespace(alpha=1 / 16), *args, 1.0)().item() == 1 / 16
    assert wrapper(None, *args)().item() == 1 / 256


def test_rope_backward_compares_shared_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.ModuleType("fake_tritonbench_rope")
    module.LlamaRotaryEmbedding = object  # pyrefly: ignore [missing-attribute]
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Operator:
        """The pinned TritonBench's rope operator: no prepare_input, new
        upstream gradients in every implementation's benchmark method, and a
        backward through torch.autograd.grad."""

        def _save_for_backward(self, q: torch.Tensor, k: torch.Tensor) -> None:
            self.q, self.k = q, k
            self.dq = torch.randn_like(q)
            self.dk = torch.randn_like(k)

        def get_bwd_fn(
            self, fwd_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]]
        ) -> Callable[[], tuple[torch.Tensor, ...]]:
            q_out, k_out = fwd_fn()
            return lambda: torch.autograd.grad(
                (q_out, k_out), (self.q, self.k), (self.dq, self.dk)
            )

    Operator.__module__ = module.__name__
    benchmark_run.patch_rope_tritonbench_inputs("rope", Operator)
    op = Operator()
    # Not leaves, like TritonBench's (transposed, then made contiguous).
    q = torch.randn(4, 3, requires_grad=True) * 1
    k = torch.randn(2, 3, requires_grad=True) * 1
    # The implementations of one input share its upstream gradients.
    op._save_for_backward(q, k)
    dq, dk = op.dq, op.dk
    op._save_for_backward(q, k)
    assert op.dq is dq and op.dk is dk
    rotate_q, rotate_k = torch.randn(4, 3), torch.randn(2, 3)
    bwd_fn = op.get_bwd_fn(lambda: (q * rotate_q, k * rotate_k))
    # The timed closure stores the gradients in .grad of the tensors it
    # returns, which TritonBench's accuracy check compares. Its NaN probe
    # fills those tensors unless they are leaves that require grad: views of
    # q and k that are.
    tensors = bwd_fn()
    assert [t.data_ptr() for t in tensors] == [q.data_ptr(), k.data_ptr()]
    torch.testing.assert_close(tensors[0].grad, dq * rotate_q)
    torch.testing.assert_close(tensors[1].grad, dk * rotate_k)
    for t in tensors:  # BenchmarkOperator.accuracy's probe
        if not (t.is_leaf and t.requires_grad):
            t.data.fill_(float("nan"))
    assert not q.isnan().any() and not k.isnan().any()
    # The next input draws its own.
    op._save_for_backward(torch.randn(4, 3, requires_grad=True) * 1, k)
    assert op.dq is not dq


def test_times_backward() -> None:
    def times_backward(mode: str = "fwd", **flags: bool) -> bool:
        # The pinned TritonBench's parser: --mode and three of the mode flags.
        tb_args = {"bwd": False, "fwd_bwd": False, "fwd_no_grad": False, **flags}
        return benchmark_run.times_backward(SimpleNamespace(mode=mode, **tb_args))

    assert not times_backward()
    assert times_backward("bwd")
    assert times_backward("fwd_bwd")
    assert times_backward("fwd,bwd")
    assert not times_backward("fwd,fwd_no_grad")
    # A mode flag replaces every mode of --mode.
    assert times_backward(bwd=True)
    assert times_backward(fwd_bwd=True)
    assert not times_backward("bwd", fwd_no_grad=True)
    assert not times_backward("bwd", fwd=True)


def test_skip_first_inputs_per_kernel_mapping() -> None:
    class Operator:
        def get_input_iter(self) -> Iterator[int]:
            yield from range(5)

    class Derived(Operator):  # inherits get_input_iter
        pass

    def inputs(cls: type[Operator]) -> list[int]:
        return list(cls().get_input_iter())

    benchmark_run.skip_first_tritonbench_inputs(Operator, 1)
    assert inputs(Operator) == [1, 2, 3, 4]
    # A subclass that inherits the wrapped method keeps its own count.
    benchmark_run.skip_first_tritonbench_inputs(Derived, 0)
    assert inputs(Derived) == [0, 1, 2, 3, 4]
    benchmark_run.skip_first_tritonbench_inputs(Derived, 2)
    assert inputs(Derived) == [2, 3, 4]
    # Kernel mappings that share a class each set their own count.
    assert inputs(Operator) == [1, 2, 3, 4]
    benchmark_run.skip_first_tritonbench_inputs(Operator, 2)
    assert inputs(Operator) == [2, 3, 4]
    benchmark_run.skip_first_tritonbench_inputs(Operator, 0)
    assert inputs(Operator) == [0, 1, 2, 3, 4]
    assert inputs(Derived) == [2, 3, 4]


def test_unsupported_hardware_reason() -> None:
    assert benchmark_run.unsupported_hardware_reason({}) is None
    mapping = benchmark_run.KERNEL_MAPPINGS["blackwell_attentions"]
    args = benchmark_run.kernel_operator_args(mapping)
    assert args["min_cuda_capability"] == (10, 0)
    reason = benchmark_run.unsupported_hardware_reason(args)
    if torch.version.cuda is None or not torch.cuda.is_available():
        assert reason is not None
        assert "compute capability 10.0" in reason
    else:
        supported = torch.cuda.get_device_capability() >= (10, 0)
        assert (reason is None) == supported


def test_benchmark_ci_listing_of_an_unsupported_kernel(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    kernel = "blackwell_attentions"
    args = benchmark_run.kernel_operator_args(benchmark_run.KERNEL_MAPPINGS[kernel])
    if benchmark_run.unsupported_hardware_reason(args) is None:
        pytest.skip("this device runs the kernel")
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--list-impls-for-benchmark-ci", "--op", kernel]
    )
    with pytest.raises(SystemExit) as exit_info:
        benchmark_run.main()
    assert exit_info.value.code == 0
    # Benchmark CI's `grep "^$kernel:"` finds the line, and the empty list
    # takes its skip branch.
    assert capsys.readouterr().out.splitlines() == [f"{kernel}: impls= baseline="]


def test_backward_only_through_bwd_kernels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for route in (["--bwd"], ["--fwd-bwd"], ["--mode", "bwd"], ["--mode=fwd,fwd_bwd"]):
        monkeypatch.setattr(sys, "argv", ["run.py", "--op", "softmax", *route])
        with pytest.raises(SystemExit) as exit_info:
            benchmark_run.main()
        assert exit_info.value.code == 1
        assert "use the -bwd suffix" in capsys.readouterr().err
    mode_args = benchmark_run.tritonbench_mode_args
    assert not benchmark_run.times_backward(mode_args(["--op", "x", "--fwd"]))
    assert not benchmark_run.times_backward(
        mode_args(["--fwd-no-grad", "--mode", "bwd"])
    )


LINUX = sys.platform.startswith("linux")


def test_non_graph_timing_is_settled_and_pinned() -> None:
    affinity = os.sched_getaffinity(0) if LINUX else set()
    timed_on: list[set[int]] = []

    class Operator:
        use_cuda_graphs = False
        device = "cuda"
        mode = SimpleNamespace(value="bwd")
        example_inputs = ()

        def get_grad_to_none(self, args: object) -> None:
            return None

        def _measure_latency(
            self,
            fn: Callable[[], object],
            warmup: int | None,
            rep: int | None,
            repcnt: int | None,
        ) -> str:
            timed_on.append(os.sched_getaffinity(0) if LINUX else set())
            return "timed"

    calls: list[None] = []
    benchmark_run.stabilize_non_graph_timing(Operator, 0.01, pin_threads=True)
    operator = Operator()
    fn = lambda: calls.append(None)  # noqa: E731
    assert operator._measure_latency(fn, None, None, None) == "timed"
    # The first call (where Helion autotunes) plus at least one settle call.
    settled = len(calls)
    assert settled >= 2
    if LINUX:
        # Timed inside one L3 domain, and the affinity is restored after.
        assert timed_on[0] <= affinity
        assert os.sched_getaffinity(0) == affinity
    # Graph timing is left alone, and so are forward timings and devices it
    # was not checked on.
    operator.use_cuda_graphs = True
    assert operator._measure_latency(fn, None, None, None) == "timed"
    operator.use_cuda_graphs = False
    operator.mode = SimpleNamespace(value="fwd")
    assert operator._measure_latency(fn, None, None, None) == "timed"
    operator.mode = SimpleNamespace(value="bwd")
    operator.device = "tpu"
    assert operator._measure_latency(fn, None, None, None) == "timed"
    assert len(calls) == settled


def test_slow_calls_are_not_settled() -> None:
    calls: list[None] = []

    def slow() -> None:
        calls.append(None)
        time.sleep(2 * benchmark_run.SLOW_CALL_SECONDS)

    # Two slow calls end the settle period, which would otherwise last 60 s.
    benchmark_run.settle(slow, None, 60.0)
    assert len(calls) == 2


def test_settle_seconds_must_be_a_duration() -> None:
    assert benchmark_run.settle_seconds_arg("0") == 0.0
    assert benchmark_run.settle_seconds_arg("1.5") == 1.5
    # A NaN deadline is never reached, and neither is an infinite one.
    for text in ("nan", "inf", "-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            benchmark_run.settle_seconds_arg(text)


@pytest.mark.skipif(not LINUX, reason="Linux CPU affinity")
def test_threads_in_one_l3_domain_restores_affinities() -> None:
    before = os.sched_getaffinity(0)
    stop = threading.Event()
    worker = threading.Thread(target=stop.wait)
    worker.start()
    try:
        assert worker.native_id is not None
        worker_before = os.sched_getaffinity(worker.native_id)
        with benchmark_run.threads_in_one_l3_domain():
            inside = os.sched_getaffinity(0)
            assert inside <= before
            # Every thread of the process shares the domain, and threads
            # started inside get the caller's CPUs back afterwards.
            assert os.sched_getaffinity(worker.native_id) == inside
            late = threading.Thread(target=stop.wait)
            late.start()
        assert late.native_id is not None
        assert os.sched_getaffinity(0) == before
        assert os.sched_getaffinity(worker.native_id) == worker_before
        assert os.sched_getaffinity(late.native_id) == before
        stop.set()
        late.join()
    finally:
        stop.set()
        worker.join()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graphs")
@pytest.mark.skipif(
    not hasattr(torch.autograd.graph, "set_override_stale_capture_stream"),
    reason="PyTorch before 2.13 has no stale capture stream check",
)
def test_backward_graph_capture() -> None:
    # TritonBench records a backward's autograd graph on the default stream and
    # captures the backward on a side stream; with the override the replayed
    # graph recomputes the gradients, and the setting is restored afterwards.
    assert benchmark_run.backward_graph_capture_error("cuda") is None
    assert not torch._C._override_stale_capture_stream()
