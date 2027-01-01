from __future__ import annotations

import contextlib
import gc
import sys
from unittest import mock
import weakref

from benchmarks.cute import example_baselines as baselines
import pytest
import torch

from helion.autotuner import benchmarking
import helion.runtime as runtime
from helion.runtime.cute import launch_caches

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def mock_graph_timer(monkeypatch):
    """Install the CPU-only CUDA shell; each test owns its graph and events."""
    pytest.importorskip("triton")

    def install(capture, record, synchronize):
        class Stream:
            def wait_stream(self, other):
                pass

            def synchronize(self):
                synchronize()

        class Event:
            def __init__(self, *, enable_timing, external):
                assert enable_timing and external

            def record(self):
                record()

            def elapsed_time(self, other):
                return 3.0

        monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
        # (an NVIDIA build, whatever the host's: the GPU-only graph timer
        # refuses HIP)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(benchmarking, "steady_graph_dispatch", lambda: None)
        monkeypatch.setattr(torch.cuda, "Stream", Stream)
        monkeypatch.setattr(
            torch.cuda, "stream", lambda stream: contextlib.nullcontext()
        )
        monkeypatch.setattr(torch.cuda, "current_stream", Stream)
        monkeypatch.setattr(torch.cuda, "set_stream", lambda stream: None)
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(runtime, "cute_cuda_graph", capture)

    return install


def test_the_gpu_only_graph_timer_refuses_hip(monkeypatch):
    """Graph captures time on ROCm, but not the GPU-only graph timer: the
    flush of its ``replay`` regime does nothing on HIP and its events inside
    the graph need ROCm 7.0, so its callers (rotating input banks, the
    handoff evaluation) keep the refusal they had."""
    pytest.importorskip("triton")
    monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    with pytest.raises(RuntimeError, match="graph timer is NVIDIA-only"):
        benchmarking.do_bench_cuda_graph(lambda: None)


@pytest.mark.parametrize("mode", [None, "replay", "off"])
@pytest.mark.parametrize("pre_warmed", [False, True])
def test_graph_prelude_order_reset_and_output_lifetime(
    monkeypatch, mock_graph_timer, mode, pre_warmed
):
    """Two distinct outputs survive replay; reset precedes each callback."""
    pytest.importorskip("triton")
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", "0")
    events = []
    outputs = []
    phase = "setup"
    value = 0

    class Output:
        pass

    class Graph:
        def reset(self):
            captured = [ref for where, ref in outputs if where == "capture"]
            assert all(ref() is not None for ref in captured)
            assert events[-1][1] == "sync"
            events.append((phase, "graph_reset"))

        def replay(self):
            gc.collect()
            captured = [ref for where, ref in outputs if where == "capture"]
            assert len(captured) == 2
            assert all(ref() is not None for ref in captured)

    def callback(name):
        nonlocal value
        assert value == 0, "reset must run separately before primer and timed callback"
        value += 1
        events.append((phase, name))
        result = Output()
        outputs.append((phase, weakref.ref(result)))
        return result

    def reset():
        nonlocal value
        value = 0
        events.append((phase, "reset"))

    def change_phase(name):
        nonlocal phase
        phase = name

    monkeypatch.setattr(
        benchmarking,
        "_make_l2_cache_clearer",
        lambda: lambda: events.append((phase, "clear")),
    )
    mock_graph_timer(
        lambda **kwargs: contextlib.nullcontext(Graph()),
        lambda: events.append((phase, "event")),
        lambda: events.append((phase, "sync")),
    )
    kwargs = {} if mode is None else {"l2_flush_mode": mode}
    assert (
        benchmarking.do_bench_cuda_graph(
            lambda: callback("timed"),
            pre_timing=lambda: callback("prime"),
            reset=reset,
            phase=change_phase,
            fixed_repetitions=2,
            pre_warmed=pre_warmed,
            **kwargs,
        )
        == 3.0
    )
    expected = ["reset"]
    if mode != "off":
        expected.append("clear")
    expected.extend(["prime", "reset", "event", "timed", "event"])
    assert [event for where, event in events if where == "capture"] == expected
    assert events[-1] == ("measure", "graph_reset")
    setup_calls = [
        event for where, event in events if where == "setup" and event != "sync"
    ]
    assert setup_calls == (
        ["reset", "event", "event"]
        if pre_warmed
        else ["reset", "prime", "reset", "timed", "event", "event"]
    )


@pytest.mark.parametrize(
    "helper",
    [
        "single",
        "batched",
        "dispatch warm-up",
        "a call that raises",
        "catalogue",
        "the graph timer's callback raises",
        "the ROCm timer's callback raises",
    ],
)
def test_a_captures_warm_up_call_waits_for_the_callers_stream(monkeypatch, helper):
    """A capture first runs its function once on a side stream. The caller
    may still be writing the function's inputs on the current stream, and a
    side stream does not wait for it by itself: the side stream waits for
    the current one, the call runs on the side stream, and the current
    stream waits for the side one. The two timers that set up on a side
    stream of their own (``do_bench_cuda_graph``, the ROCm cold-cache timer)
    leave no work of a callback that raises behind either."""
    order = []
    entered = []

    class Stream:
        def wait_stream(self, other):
            order.append((names[self], "waits for", names[other]))

        def synchronize(self):
            order.append((names[self], "synchronized"))

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

    @contextlib.contextmanager
    def on_stream(stream):
        entered.append(stream)
        try:
            yield
        finally:
            entered.pop()

    class Graph:
        def replay(self):
            order.append("replay")

    current = Stream()
    names = {current: "current"}

    def side_stream(device=None):
        stream = Stream()
        names[stream] = "side"
        return stream

    monkeypatch.setattr(benchmarking, "steady_graph_dispatch", lambda: "steady")
    # (an NVIDIA build, whatever the host's: every capture takes a new stream
    # where ROCm keeps one a device, and the GPU-only graph timer refuses HIP)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "Stream", side_stream)
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: order.append("sync")
    )
    monkeypatch.setattr(
        runtime, "cute_cuda_graph", lambda **kwargs: contextlib.nullcontext(Graph())
    )

    def call():
        # where a call runs: the stream entered, else the current one
        return ("call on", names[entered[-1]] if entered else "current")

    def fn():
        order.append(call())
        return torch.zeros(2)

    def failing():
        fn()
        raise RuntimeError("the warm-up call failed")

    warm_up = [
        ("side", "waits for", "current"),
        ("call on", "side"),
        ("current", "waits for", "side"),
        "sync",
    ]
    if helper == "single":
        replay = benchmarking._make_cudagraph_replay(fn)
        assert order == [*warm_up, ("call on", "current"), "sync"]
        replay()
        assert order[-1] == "replay"
    elif helper == "batched":
        replay = benchmarking._make_batched_cudagraph_replay(fn, lambda: None, 2)
        assert order == [*warm_up, *[("call on", "current")] * 2, "sync"]
        replay()
        assert order[-1] == "replay"
        # the flush-only graph of a batch runs no function, and warms none up
        # (its capture stream waits for the current one all the same)
        order.clear()
        benchmarking._make_batched_cudagraph_replay(None, lambda: None, 2)
        assert order == [("side", "waits for", "current"), "sync", "sync"]
    elif helper == "dispatch warm-up":
        # the eager launches before the first timed graph go the same way;
        # the launch is ``x * 2``, recorded where the multiply runs
        multiply = torch.Tensor.__mul__

        def recorded_multiply(self, other):
            order.append(call())
            return multiply(self, other)

        monkeypatch.setattr(torch.Tensor, "__mul__", recorded_multiply)
        kept = benchmarking._graph_warmup_launch(torch.ones(4))
        assert torch.equal(kept, torch.full((4,), 2.0))
        assert order == warm_up
    elif helper == "a call that raises":
        # what the call queued on the side stream before it raised must end
        # before the caller's next work: the current stream waits for it all
        # the same, and the capture is not made
        with pytest.raises(RuntimeError, match="the warm-up call failed"):
            benchmarking._make_cudagraph_replay(failing)
        assert order == warm_up[:3]
    elif helper == "catalogue":
        # the catalogue harness's own capture warms its function up the same
        # way (benchmarks/cute/example_baselines.py)
        monkeypatch.setattr(baselines, "_graph_state_note", None)
        monkeypatch.setattr(
            torch.autograd.graph, "set_override_stale_capture_stream", lambda on: None
        )
        monkeypatch.setattr(baselines, "assert_correct", lambda *args, **kwargs: None)
        monkeypatch.setattr(baselines, "_event_ms", lambda replay: 1.0)
        result = baselines.measure_batched(fn, 1, 2, None, None, sustain_ms=0.0)
        assert "graph_calls_error" not in result
        assert order[: len(warm_up) + 3] == [
            *warm_up,
            *[("call on", "current")] * 2,
            "sync",
        ]
    elif helper == "the graph timer's callback raises":
        # the timer warms its callbacks up on a side stream that it waits for
        # itself, also when one of them raises behind work that it queued
        pytest.importorskip("triton")
        monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
        monkeypatch.setattr(torch.cuda, "Event", Event)
        with pytest.raises(RuntimeError, match="the warm-up call failed"):
            benchmarking.do_bench_cuda_graph(failing, l2_flush_mode="off")
        assert order == [*warm_up[:2], ("side", "synchronized")]
    else:
        # the ROCm cold-cache timer runs on a side stream throughout
        # (benchmarks/rocm_utils.py). TritonBench is an optional dependency
        # that the timer imports two names of before it starts
        rocm_utils = pytest.importorskip("benchmarks.rocm_utils")
        do_bench = "tritonbench.components.do_bench"
        for name in (
            "tritonbench",
            "tritonbench.components",
            do_bench,
            f"{do_bench}.common",
            f"{do_bench}.utils",
        ):
            monkeypatch.setitem(sys.modules, name, mock.MagicMock())
        with pytest.raises(RuntimeError, match="the warm-up call failed"):
            rocm_utils.do_bench_cudagraph_with_cache_clear(
                failing, skip_cache_clearing=True
            )
        assert order == warm_up[:3]


def test_graph_timer_rejects_per_call_bank_flush_before_capture(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(benchmarking, "steady_graph_dispatch", lambda: None)
    with pytest.raises(ValueError, match="replay or off"):
        benchmarking.do_bench_cuda_graph(lambda: None, l2_flush_mode="call")


@pytest.mark.parametrize("fails", ["begin", "body", "end", "interrupted end"])
def test_capture_that_raises_leaves_the_callers_stream_current(
    monkeypatch, mock_graph_timer, fails
):
    """``torch.cuda.graph`` enters its capture stream ahead of the capture's
    begin and skips its stream exit when the begin or the end raises (an
    invalidated capture). ``cute_cuda_graph`` puts the caller's stream back,
    so the timer that captures through it leaves it current: a benchmark
    worker would otherwise run every later job on the failed job's stream.
    That holds for whatever is raised, an interrupt of the end included."""
    current = ["caller's"]
    raised = KeyboardInterrupt if fails == "interrupted end" else RuntimeError

    class Graph:
        def reset(self):
            pass

    class TorchGraph:
        def __init__(self, graph, *, stream, **options):
            self.stream = stream

        def __enter__(self):
            current.append(self.stream)
            if fails == "begin":
                raise RuntimeError("capture_begin failed")

        def __exit__(self, *exc_info):
            if fails in ("end", "interrupted end"):
                raise raised("operation failed due to a previous error during capture")
            # the capture ended: the capture stream's context exits
            current.pop()

    def fn():
        if fails == "body" and len(current) > 1:
            raise RuntimeError("the captured call failed")

    mock_graph_timer(launch_caches.cute_cuda_graph, lambda: None, lambda: None)
    monkeypatch.setattr(launch_caches, "CuteCUDAGraph", Graph)
    # (no hook of a real capture ahead of one whose stream is a stand-in:
    # it would make driver calls on the devices the process has used)
    monkeypatch.setattr(launch_caches, "_BEFORE_CAPTURE", [])
    monkeypatch.setattr(torch.cuda, "graph", TorchGraph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current[-1])
    monkeypatch.setattr(torch.cuda, "set_stream", current.append)
    with pytest.raises(raised, match="capture|captured call"):
        benchmarking.do_bench_cuda_graph(
            fn, pre_warmed=True, l2_flush_mode="off", fixed_repetitions=1
        )
    assert current[-1] == "caller's"
    assert launch_caches.ACTIVE_CUDA_GRAPH.get() is None


def test_capture_whose_stream_read_raises_marks_no_graph_as_captured(monkeypatch):
    """``cute_cuda_graph`` reads the caller's stream, to put it back after a
    capture that raises, before it names its graph as the one being
    captured: where that read raises (an interrupt, a broken device) no
    capture began, and no later launch of the context may read as inside
    one."""

    class Graph:
        pass

    def current_stream():
        raise RuntimeError("the device is gone")

    monkeypatch.setattr(launch_caches, "CuteCUDAGraph", Graph)
    # (as above: the hooks read the stream too, on a real device)
    monkeypatch.setattr(launch_caches, "_BEFORE_CAPTURE", [])
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    assert launch_caches.ACTIVE_CUDA_GRAPH.get() is None
    with (
        pytest.raises(RuntimeError, match="the device is gone"),
        launch_caches.cute_cuda_graph(),
    ):
        raise AssertionError("the capture's body must not run")
    assert launch_caches.ACTIVE_CUDA_GRAPH.get() is None


@pytest.mark.parametrize(
    "failure", ["capture_body", "capture_end", "replay", "measure"]
)
def test_graph_resources_reset_after_failures(mock_graph_timer, failure):
    """Cleanup follows capture exit and synchronization, with outputs still live."""
    pytest.importorskip("triton")
    captured = []
    events = []

    class Output:
        pass

    class Graph:
        def replay(self):
            raise RuntimeError("replay")

        def reset(self):
            assert events[-1] == "sync"
            assert "capture_exit" in events
            assert all(ref() is not None for ref in captured)
            events.append("reset")

    @contextlib.contextmanager
    def capture(**kwargs):
        try:
            yield Graph()
            if failure == "capture_end":
                raise RuntimeError(failure)
        finally:
            events.append("capture_exit")

    def callback(*, timed=False):
        if timed and failure == "capture_body":
            raise RuntimeError(failure)
        output = Output()
        captured.append(weakref.ref(output))
        return output

    def phase(name):
        if name == "measure" and failure == "measure":
            raise RuntimeError(failure)

    mock_graph_timer(capture, lambda: None, lambda: events.append("sync"))
    with pytest.raises(RuntimeError, match=failure):
        benchmarking.do_bench_cuda_graph(
            lambda: callback(timed=True),
            pre_timing=callback,
            phase=phase,
            pre_warmed=True,
            l2_flush_mode="off",
            fixed_repetitions=1,
        )
    assert events[-1] == "reset"
    assert len(captured) == (1 if failure == "capture_body" else 2)
