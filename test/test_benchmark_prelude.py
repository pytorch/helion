"""A search's candidates timed behind the kernels that run before them
(``helion.autotuner.benchmark_prelude``): the sequence and its preludes, the
timers' treatment of a prelude, and the plumbing from ``timed_behind`` to
the benchmark worker's job. Without a device: compiled functions, the Triton
driver, the event clock and the trace are stand-ins."""

from __future__ import annotations

import functools
import importlib.util
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion import exc
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing.benchmark_timers import TIMER_SETTINGS
from helion._testing.benchmark_timers import LoggedPrelude
from helion._testing.benchmark_timers import stand_in_event_timer
from helion._testing.benchmark_timers import stand_in_trace
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner import benchmark_job
from helion.autotuner import benchmark_provider
from helion.autotuner import benchmarking
from helion.autotuner import pattern_search
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import KernelSequence
from helion.autotuner.benchmark_prelude import LoadedPrelude
from helion.autotuner.benchmark_prelude import PreludeFailed
from helion.autotuner.benchmark_prelude import PreludeOutput
from helion.autotuner.benchmark_prelude import PreludeRefused
from helion.autotuner.benchmark_prelude import PreludeSearchFailed
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_prelude import PreludeUnsupported
from helion.autotuner.benchmark_prelude import active_prelude
from helion.autotuner.benchmark_prelude import load_prelude
from helion.autotuner.benchmark_prelude import read_prelude_and_args
from helion.autotuner.benchmark_prelude import timed_behind
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_worker import BenchmarkSubprocessError
from helion.autotuner.local_cache import _hash_search_policy
from helion.autotuner.local_cache import _search_policy_hash
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
import helion.language as hl
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    import types

pytestmark = pytest.mark.cpu_only

_KERNELS = """
import torch


def scale(x, factor):
    return x * factor


def fill(buffer, value):
    buffer.fill_(value)
    return buffer


def pair(x):
    return x + 1, x + 2


def total(*tensors):
    return sum(t.sum() for t in tensors)
"""


@pytest.fixture
def kernels(tmp_path: Path) -> types.ModuleType:
    """Stand-ins for compiled kernel functions, in a module with a file: the
    benchmark worker loads a function from its module's source."""
    path = tmp_path / "prelude_kernels.py"
    path.write_text(_KERNELS)
    spec = importlib.util.spec_from_file_location("_test_prelude_kernels", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def _sequence(kernels: types.ModuleType) -> tuple[KernelSequence, dict[str, object]]:
    """Three calls of a sequence: ``scale`` makes a tensor, ``fill`` writes
    a buffer the caller owns and returns it, ``pair`` makes two more."""
    x = torch.arange(12.0).reshape(3, 4)
    buffer = torch.empty(4)
    sequence = KernelSequence()
    scaled = kernels.scale(x, 2.0)
    sequence.record(kernels.scale, (x, 2.0), scaled)
    filled = kernels.fill(buffer, 3.0)
    sequence.record(kernels.fill, (buffer, 3.0), filled)
    pairs = kernels.pair(scaled[0])
    sequence.record(kernels.pair, (scaled[0],), pairs)
    return sequence, {"x": x, "buffer": buffer, "scaled": scaled, "pairs": pairs}


def test_a_sequence_stands_arguments_for_the_outputs_they_view(
    kernels: types.ModuleType,
) -> None:
    sequence, tensors = _sequence(kernels)
    scaled, buffer, x = tensors["scaled"], tensors["buffer"], tensors["x"]
    assert len(sequence) == 3
    # An argument that views an earlier call's output is that output with
    # the argument's view; a later output of the same call is its own leaf.
    prelude = sequence.prelude(
        (scaled.view(4, 3)[1:], tensors["pairs"][1], buffer, x, 7)
    )
    assert prelude.args[0] == PreludeOutput(0, 0, (3, 3), (3, 1), 3)
    assert prelude.args[1] == PreludeOutput(2, 1, (4,), (1,), 0)
    # The caller's own tensors stay themselves: the buffer a step filled
    # and returned is the caller's buffer, not that step's output.
    assert prelude.args[2] is buffer and prelude.args[3] is x and prelude.args[4] == 7
    # So do they among the steps' arguments, and a step's argument that an
    # earlier step made is a stand-in too.
    assert [step.fn for step in prelude.steps] == [
        kernels.scale,
        kernels.fill,
        kernels.pair,
    ]
    assert prelude.steps[0].args == (x, 2.0)
    assert prelude.steps[1].args[0] is buffer
    assert prelude.steps[2].args == (PreludeOutput(0, 0, (4,), (1,), 0),)
    # An argument that reads an output as another dtype has no stand-in:
    # the kernel about to be called gets no prelude.
    with pytest.raises(PreludeUnsupported, match=r"float32 output .* as torch\.int32"):
        sequence.prelude((scaled.view(torch.int32),))
    # (asking changed nothing: the calls so far can all be replayed)
    assert len(sequence.prelude((x,)).steps) == 3


def test_no_call_gets_a_prelude_after_one_that_cannot_be_replayed(
    kernels: types.ModuleType,
) -> None:
    """A call that read an earlier output as another dtype ran on that
    output; replayed, it would run on the copy it was given, and whatever
    it wrote there the later calls would never see. The sequence makes no
    prelude from then on, also for a call that reads other tensors."""
    x = torch.arange(4.0)
    sequence = KernelSequence()
    made = kernels.scale(x, 2.0)
    sequence.record(kernels.scale, (x, 2.0), made)
    bits = made.view(torch.int32)
    # the call writes the output through its view: zeros, in the sequence
    sequence.record(kernels.fill, (bits, 0), kernels.fill(bits, 0))
    assert torch.equal(made, torch.zeros(4))
    for args in ((made,), (x,), ()):
        with pytest.raises(
            PreludeUnsupported,
            match=r"an earlier kernel call read the torch\.float32 output .* "
            r"as torch\.int32",
        ):
            sequence.prelude(args)
    # (the sequence still takes calls: a harness records every call)
    sequence.record(kernels.total, (made,), kernels.total(made))
    assert len(sequence) == 3


def test_an_output_held_by_a_callback_has_no_stand_in(
    kernels: types.ModuleType,
) -> None:
    """A callback among the arguments is one pytree leaf, and the tensors
    in its closure cells and defaults are not: an earlier output held there
    would be replayed as the copy the call was given."""
    x = torch.arange(4.0)
    sequence = KernelSequence()
    made = kernels.scale(x, 2.0)
    sequence.record(kernels.scale, (x, 2.0), made)

    def epilogue(value: torch.Tensor, bias: torch.Tensor = made) -> torch.Tensor:
        return value + bias

    def reads_the_input(value: torch.Tensor) -> torch.Tensor:
        return value + x

    with pytest.raises(PreludeUnsupported, match="a callback or a record"):
        sequence.prelude((x, epilogue))
    # A callback that holds only the caller's own tensors is itself.
    prelude = sequence.prelude((made, reads_the_input))
    assert prelude.args[1] is reads_the_input
    assert prelude.args[0] == PreludeOutput(0, 0, (4,), (1,), 0)
    assert prelude.args[0].dtype == torch.float32
    # So it is when the same output is also an argument of its own: the
    # argument would become a stand-in for what the earlier call makes anew,
    # and the callback would still hold the copy.
    with pytest.raises(PreludeUnsupported, match="a callback or a record"):
        sequence.prelude((made, epilogue))
    # Recorded, such a call ends the preludes of the calls after it.
    sequence.record(kernels.total, (made, epilogue), None)
    with pytest.raises(PreludeUnsupported, match="an earlier kernel call's arguments"):
        sequence.prelude((x,))


def test_a_prelude_knows_whether_its_timed_call_is_a_searchs() -> None:
    """The worker runs every candidate on the prelude's arguments: a search
    takes a prelude only for the call it specialized its candidates on."""
    x = torch.zeros(3, 4)
    step = PreludeStep(len, ((),))
    made = PreludeOutput(0, 0, (4, 3), (3, 1), 0, torch.float32)
    prelude = BenchmarkPrelude((step,), (made, x, 2, len, [x[0]]))
    theirs = torch.ones(4, 3)
    assert prelude.mismatch((theirs, torch.ones(3, 4), 2, len, [x[1]])) is None
    # (a stand-in made without a dtype stands for any)
    undated = BenchmarkPrelude((step,), (PreludeOutput(0, 0, (4, 3), (3, 1), 0),))
    assert undated.mismatch((theirs.double(),)) is None

    def differs(*args: object) -> str:
        reason = prelude.mismatch(args)
        assert reason is not None
        return reason

    assert "another structure" in differs(theirs, x, 2, len)
    assert "another structure" in differs(theirs, x, 2, len, [x[0], x[1]])
    assert "tensor leaf 0" in differs(theirs.t(), x, 2, len, [x[0]])
    assert "tensor leaf 0" in differs(theirs.double(), x, 2, len, [x[0]])
    assert "tensor leaf 1" in differs(theirs, x[:, :2], 2, len, [x[0]])
    assert "leaf 1 is a tensor" in differs(theirs, 5, 2, len, [x[0]])
    assert "leaf 2 is no tensor" in differs(theirs, x, x, len, [x[0]])
    assert "leaf 2 is 2, the search's 3" in differs(theirs, x, 3, len, [x[0]])
    assert "leaf 3" in differs(theirs, x, 2, "len", [x[0]])


def test_a_prelude_makes_its_calls_in_order_and_hands_on_what_they_made(
    kernels: types.ModuleType,
) -> None:
    sequence, tensors = _sequence(kernels)
    scaled, buffer, x = tensors["scaled"], tensors["buffer"], tensors["x"]
    prelude = sequence.prelude((scaled.view(4, 3)[1:], tensors["pairs"][1], buffer))
    loaded = prelude.loaded()
    assert len(loaded) == 3 and loaded.args is None
    timed = loaded.timed(kernels.total)
    with pytest.raises(AssertionError, match="has not run"):
        timed()
    # The work runs on the caller's tensors as they are now: every run makes
    # the outputs anew from them, and the timed call reads the new ones.
    buffer.zero_()
    x.mul_(10.0)
    loaded.run()
    first = loaded.args
    assert first is not None and first[2] is buffer
    assert torch.equal(buffer, torch.full((4,), 3.0))
    assert torch.equal(first[0], (x * 2.0).view(4, 3)[1:])
    assert torch.equal(first[1], (x * 2.0)[0] + 2)
    assert first[0].untyped_storage().data_ptr() != scaled.untyped_storage().data_ptr()
    assert float(timed()) == float(first[0].sum() + first[1].sum() + 12.0)
    loaded.run()
    assert loaded.args is not first
    assert loaded.args[0].untyped_storage().data_ptr() != (
        first[0].untyped_storage().data_ptr()
    )


def test_a_prelude_copy_runs_the_same_work_on_copies_of_the_callers_tensors(
    kernels: types.ModuleType,
) -> None:
    sequence, tensors = _sequence(kernels)
    buffer, x = tensors["buffer"], tensors["x"]
    loaded = sequence.prelude(
        (tensors["scaled"].view(4, 3)[1:], tensors["pairs"][1], buffer)
    ).loaded()
    copy = loaded.copy()
    originals = {t.untyped_storage().data_ptr() for t in loaded.caller_tensors()}
    copied = copy.caller_tensors()
    # (x for the first step, the buffer the second fills and the timed call
    # reads)
    assert len(originals) == 2
    assert originals.isdisjoint(t.untyped_storage().data_ptr() for t in copied)
    loaded.run()
    copy.run()
    assert loaded.args is not None and copy.args is not None
    for own, other in zip(loaded.args, copy.args, strict=True):
        assert torch.equal(own, other)
    # The buffer the second step fills is the one the timed call reads, in
    # the copy as in the original; the original's buffer is left alone.
    buffer.zero_()
    copy.run()
    assert copy.args[2].untyped_storage().data_ptr() in {
        t.untyped_storage().data_ptr() for t in copied
    }
    assert torch.equal(copy.args[2], torch.full((4,), 3.0))
    assert torch.equal(buffer, torch.zeros(4))
    x.mul_(10.0)
    copy.run()
    assert torch.equal(
        copy.args[0], (torch.arange(12.0).reshape(3, 4) * 2.0).view(4, 3)[1:]
    )


def test_a_prelude_copy_copies_what_a_callback_captures(
    kernels: types.ModuleType,
) -> None:
    # An epilogue's operand captured in a closure is an operand of the step
    # too: the copy reads its own clone of it, which shares storage with the
    # copy of the same tensor among the plain arguments.
    bias = torch.arange(4.0)

    def epilogue(t: torch.Tensor) -> torch.Tensor:
        return t + bias

    loaded = LoadedPrelude([(kernels.total, (bias, epilogue))], [])
    copy = loaded.copy()
    (plain, callback) = copy._steps[0][1]
    assert callback is not epilogue
    (cell,) = callback.__closure__
    clone = cell.cell_contents
    assert clone.untyped_storage().data_ptr() != bias.untyped_storage().data_ptr()
    assert clone.untyped_storage().data_ptr() == plain.untyped_storage().data_ptr()
    assert torch.equal(clone, bias)
    assert {t.untyped_storage().data_ptr() for t in loaded.caller_tensors()} == {
        bias.untyped_storage().data_ptr()
    }


def test_a_saved_prelude_runs_alike_where_it_is_loaded(
    kernels: types.ModuleType, tmp_path: Path
) -> None:
    """The benchmark worker loads the steps' functions from their modules'
    source and all arguments from one tree: tensors that share storage
    across the steps and the timed call still share it."""
    sequence, tensors = _sequence(kernels)
    prelude = sequence.prelude((tensors["scaled"][1:], tensors["buffer"], tensors["x"]))
    path = str(tmp_path / "prelude.pt")
    prelude.save(path)
    loaded = load_prelude(path)
    assert load_prelude(path) is loaded
    assert len(loaded) == 3
    # (a stand-in crosses as what it was, the dtype it notes included)
    made, crossed = prelude.args[0], loaded._args[0]
    assert crossed is not made and crossed == made and hash(crossed) == hash(made)
    assert repr(crossed) == repr(made) and crossed.dtype == torch.float32
    loaded.run()
    args = loaded.args
    assert args is not None
    assert torch.equal(args[0], (tensors["x"] * 2.0)[1:])
    steps = loaded._steps
    # (the functions are the worker's copies, not this process's)
    assert steps[0][0] is not kernels.scale and steps[0][0].__name__ == "scale"

    def storage(tensor: torch.Tensor) -> int:
        return tensor.untyped_storage().data_ptr()

    assert storage(args[1]) == storage(steps[1][1][0])
    assert storage(args[2]) == storage(steps[0][1][0])
    assert storage(args[2]) != storage(tensors["x"])
    assert float(loaded.timed(kernels.total)()) == float(
        (tensors["x"] * 2.0)[1:].sum() + 12.0 + tensors["x"].sum()
    )


def test_tuner_binds_returned_views_while_the_worker_replays_the_producer(
    kernels: types.ModuleType, tmp_path: Path
) -> None:
    sequence, tensors = _sequence(kernels)
    view = tensors["scaled"][1:].T
    args = ({"view": view, "pair": tensors["pairs"][1]}, tensors["buffer"])
    prelude = sequence.prelude(args)
    path = str(tmp_path / "tuner.pt")
    prelude.save(path, search_args=args)
    work, binding = read_prelude_and_args(path)

    # Binding the next kernel needs actual tensors, including a non-contiguous
    # view at an offset. The buffer the caller supplied still aliases its
    # place in the step that wrote it.
    inputs, buffer = binding
    assert isinstance(inputs, dict) and isinstance(buffer, torch.Tensor)
    torch.testing.assert_close(inputs["view"], view, check_stride=True)
    assert inputs["view"].storage_offset() == view.storage_offset()
    torch.testing.assert_close(inputs["pair"], tensors["pairs"][1])
    assert buffer is work.steps[1].args[0]
    assert work.mismatch(binding) is None
    assert work.fingerprint() == prelude.fingerprint()

    # Replaying reads the new output, even if the tuner overwrote its copy.
    inputs["view"].zero_()
    replay = work.loaded()
    replay.run()
    assert replay.args is not None and isinstance(replay.args[0], dict)
    torch.testing.assert_close(replay.args[0]["view"], view, check_stride=True)


@helion.kernel(autotune_effort="none", static_shapes=True)
def _doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * 2.0
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("ref mode compiles no module")
def test_a_compiled_kernels_step_keys_the_cache_alike_after_a_reload() -> None:
    # helion.inductor times a kernel behind the call before it as a step that
    # runs that call's compiled module (``bound.compile_config``). The search
    # caches its winner under the step's fingerprint, so the fingerprint must
    # name the module by its code alone: the same kernel at the same config,
    # compiled again in another process (here: a fresh bind, which cpu_bind
    # makes outside the kernel's caches, and a module loaded afresh from
    # PyCodeCache), keys the same.
    x = torch.randn(256, 64)

    def step() -> tuple[object, str | None]:
        with cpu_target():
            bound = cpu_bind(_doubled, (x,))
            with (
                patch.object(bound.env.backend, "setup_compile_cache_dir"),
                patch.object(bound.env.backend, "after_compile"),
            ):
                compiled = bound.compile_config(
                    bound.config_spec.default_config(), allow_print=False
                )
        prelude = BenchmarkPrelude((PreludeStep(compiled, (x,)),), ())
        return compiled, prelude.fingerprint()

    first, key = step()
    assert key is not None
    PyCodeCache.cache_clear()
    again, key_again = step()
    assert again is not first
    assert key_again == key


def test_a_prelude_that_cannot_cross_says_so(tmp_path: Path) -> None:
    def local(x: torch.Tensor) -> torch.Tensor:
        return x

    prelude = BenchmarkPrelude((PreludeStep(local, (torch.ones(2),)),), ())
    with pytest.raises(PreludeUnsupported, match="cannot reach the benchmark worker"):
        prelude.save(str(tmp_path / "prelude.pt"))


def test_the_prelude_regime_setting_takes_flush_or_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELION_AUTOTUNE_PRELUDE_REGIME", raising=False)
    assert Settings().autotune_prelude_regime == "flush"
    monkeypatch.setenv("HELION_AUTOTUNE_PRELUDE_REGIME", "cycle")
    assert Settings().autotune_prelude_regime == "cycle"
    with pytest.raises(ValueError, match="flush, cycle"):
        Settings(autotune_prelude_regime="cycles")


def test_timed_behind_names_a_prelude_inside_its_block_only() -> None:
    prelude = BenchmarkPrelude((PreludeStep(len, ((),)),), ())
    assert active_prelude() is None
    with timed_behind(prelude):
        assert active_prelude() is prelude
        # None and a prelude without steps name nothing.
        with timed_behind(None):
            assert active_prelude() is None
        with timed_behind(BenchmarkPrelude((), (1,))):
            assert active_prelude() is None
        # The first kernel of a sequence that runs from a CUDA graph has a
        # prelude without steps, which names it: its candidates are replayed
        # from a graph as the later kernels' are.
        first = BenchmarkPrelude((), (1,), replayed=True)
        with timed_behind(first):
            assert active_prelude() is first
        assert first.loaded().empty and first.loaded().replayed
        assert not prelude.loaded().empty
        assert active_prelude() is prelude
    assert active_prelude() is None
    with pytest.raises(RuntimeError, match="boom"), timed_behind(prelude):
        raise RuntimeError("boom")
    assert active_prelude() is None


@pytest.fixture
def event_timer(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """``do_bench`` on a stand-in Triton driver: the log receives every
    flush, release of pinned lines, event record and synchronization."""
    return stand_in_event_timer(monkeypatch, sweep="release")


def test_do_bench_runs_the_prelude_between_the_flush_and_each_timed_call(
    event_timer: list[str],
) -> None:
    def call() -> None:
        event_timer.append("call")

    def bench(**kwargs: object) -> list[str]:
        event_timer.clear()
        assert benchmarking.do_bench(
            call, fixed_repetitions=2, pre_warmed=True, return_mode="median", **kwargs
        ) == pytest.approx(2.0)
        return list(event_timer)

    # Timed alone, as before the prelude existed: flush, then the call
    # between its two events.
    alone = ["sync", *["flush", "event", "call", "event"] * 2, "sync"]
    assert bench() == alone
    assert bench(prelude=None) == alone
    # Behind a prelude the window first displaces the lines earlier windows
    # pinned, and the work follows every flush, outside the events.
    behind = [
        "sync",
        "release",
        *["flush", "prelude", "event", "call", "event"] * 2,
        "sync",
    ]
    assert bench(prelude=LoggedPrelude(event_timer)) == behind
    assert bench(prelude=LoggedPrelude(event_timer), l2_flush_mode="call") == behind


def test_a_long_first_launch_behind_a_prelude_is_not_its_own_sample(
    event_timer: list[str],
) -> None:
    """With ``probe_long_kernel`` a first flushed launch longer than the
    windows is the window's one sample. Behind a prelude that launch holds
    the work, so one more flushed call is timed between its own events."""

    def bench(**kwargs: object) -> list[str]:
        event_timer.clear()
        # every event pair reads 2 ms: longer than both windows
        assert benchmarking.do_bench(
            lambda: event_timer.append("call"),
            warmup=1,
            rep=1,
            probe_long_kernel=True,
            pre_warmed=True,
            return_mode="median",
            **kwargs,
        ) == pytest.approx(2.0)
        return list(event_timer)

    probe = ["event", "flush", "call", "event", "sync"]
    assert bench() == ["sync", *probe]
    assert bench(prelude=LoggedPrelude(event_timer)) == [
        "sync",
        "release",
        *["event", "flush", "prelude", "call", "event", "sync"],
        *["flush", "prelude", "event", "call", "event"],
        "sync",
    ]


def test_do_bench_refuses_a_prelude_through_a_graph_replay(
    event_timer: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replay runs the call on the arguments of its capture, and the
    prelude's work makes new ones before every call."""
    monkeypatch.setattr(
        benchmarking,
        "_maybe_cudagraph_replay",
        lambda fn, **_: lambda: fn(),
    )
    with pytest.raises(ValueError, match="CUDA graph replays"):
        benchmarking.do_bench(
            lambda: None,
            fixed_repetitions=1,
            pre_warmed=True,
            prelude=LoggedPrelude(event_timer),
        )
    assert "prelude" not in event_timer and "release" not in event_timer


def test_a_call_of_several_kernels_runs_eagerly_behind_a_prelude(
    event_timer: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call that launches several kernels (a split-K workspace schedule's
    producer and reducer) is timed as a graph replay alone; behind a prelude
    it runs eagerly, on the arguments the prelude's work has just made,
    instead of raising as an asked-for replay does."""
    replays: list[object] = []

    def replay_of(fn: object) -> object:
        replays.append(fn)
        return lambda: None

    monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
    monkeypatch.setattr(benchmarking, "_make_cudagraph_replay", replay_of)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    def host() -> None:
        event_timer.append("call")

    host._helion_cute_launches = 2  # pyrefly: ignore
    assert benchmarking._maybe_cudagraph_replay(host, replay_launches=True) is not host
    replays.clear()
    benchmarking.do_bench(
        host, fixed_repetitions=1, pre_warmed=True, prelude=LoggedPrelude(event_timer)
    )
    assert replays == []
    assert event_timer[-6:] == ["flush", "prelude", "event", "call", "event", "sync"]


@pytest.mark.parametrize("regime", ["off", "replay"])
def test_do_bench_refuses_a_prelude_in_a_regime_without_a_flush_per_call(
    event_timer: list[str], regime: str
) -> None:
    with pytest.raises(ValueError, match="flushes L2 before every timed call"):
        benchmarking.do_bench(
            lambda: None,
            fixed_repetitions=1,
            pre_warmed=True,
            l2_flush_mode=regime,
            prelude=LoggedPrelude(event_timer),
        )
    # (and a backward benchmark, whose state the prelude would not reset:
    # the regime is not what is wrong there)
    with pytest.raises(ValueError, match="forward benchmark, not of a backward"):
        benchmarking.do_bench(
            lambda: None,
            fixed_repetitions=1,
            pre_warmed=True,
            grad_to_none=[torch.ones(1)],
            prelude=LoggedPrelude(event_timer),
        )


def test_events_behind_a_flushs_markers_without_an_after_are_foreign_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[flush, marker] twice learns the flush's events; events behind each
    marker are another process's work unless the caller issued them there
    (``after``), and the flush is then learned with them counted apart."""
    marker = benchmarking._TRACE_MARKER
    device = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(benchmarking, "_trace_marker", lambda: None)

    def trace(*names: str) -> None:
        monkeypatch.setattr(
            benchmarking,
            "_cuda_kernel_events",
            lambda run: [SimpleNamespace(name=name) for name in names],
        )

    trace("f", "f", marker, "f", "f", marker)
    assert benchmarking._traced_flush_events(lambda: None, device) == (2, 0, 6)
    trace("f", "f", marker, "x", "f", "f", marker, "x")
    assert benchmarking._traced_flush_events(lambda: None, device) == (0, 0, 8)
    assert benchmarking._traced_flush_events(
        lambda: None, device, after=lambda: None
    ) == (2, 1, 8)


def test_a_traced_window_behind_a_prelude_reads_the_candidates_kernels_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trace of a window behind a prelude is [flush, work, marker, call]
    per call. The events before a marker are learned for the prelude, apart
    from the flush's own footprint, and a sample is the span of the kernels
    after the marker: the candidate's."""
    trace = stand_in_trace(monkeypatch)
    log, launch, device, flush = trace.log, trace.launch, trace.device, trace.flush
    traced = benchmarking._cuda_kernel_events

    class Work:
        def run(self) -> None:
            # two kernels, each far longer than the candidate's
            log.append(("producer", 500_000))
            log.append(("producer", 300_000))

    def window(clear_cache: Callable[[], None], prelude: object) -> object:
        return benchmarking._do_bench_kernel_durations(
            launch("candidate", 7_000),
            clear_cache,
            device,
            warmup=0,
            rep=1,
            quantiles=None,
            return_mode="median",
            fixed_repetitions=3,
            prelude=prelude,
        )

    work = Work()
    behind = functools.partial(benchmarking._flush_then_prelude, flush, work)
    assert window(behind, work) == pytest.approx(0.007)
    assert benchmarking._prelude_flush_traces[work] == 3
    # The flush alone keeps its own footprint, learned apart.
    assert benchmarking._flush_trace is None
    assert window(flush, None) == pytest.approx(0.007)
    assert benchmarking._flush_trace == 1
    # The footprint of a prelude is learned once: a second window traces
    # its own calls only.
    sessions: list[int] = []
    monkeypatch.setattr(
        benchmarking,
        "_cuda_kernel_events",
        lambda run: sessions.append(1) or traced(run),
    )
    assert window(behind, work) == pytest.approx(0.007)
    assert len(sessions) == 1

    # A search's traced candidate window releases the pinned lines itself
    # when it is timed alone; behind a prelude ``do_bench`` has done so.
    released: list[object] = []
    monkeypatch.setattr(benchmarking, "_release_l2_pins", released.append)

    def candidate_window(clear_cache: Callable[[], None], prelude: object) -> object:
        return benchmarking._traced_candidate_window(
            launch("candidate", 7_000),
            clear_cache,
            device,
            flush_buffer="buffer",
            warmup=0,
            rep=1,
            quantiles=None,
            return_mode="median",
            fixed_repetitions=3,
            process_group_name=None,
            prelude=prelude,
        )

    assert candidate_window(flush, None) == pytest.approx(0.007)
    assert released == ["buffer"]
    assert candidate_window(behind, work) == pytest.approx(0.007)
    assert released == ["buffer"]


def test_a_traced_window_behind_a_sequence_reads_from_the_end_of_its_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behind a sequence's work (``KernelSequenceWork``, what the benchmark
    worker loads) a window is [flush, marker, work, call] per call, and a
    sample runs from the end of the work's last kernel to the end of the
    call's: the launch gap after the work counts, and a call launched as a
    dependent, which starts under the work's tail, adds only what runs past
    the work's end. Under the old reading both calls read their own 7 us.
    A dependent that slows the work's last kernel pays for it: its sample
    starts where that kernel alone ends (its start plus its duration alone,
    the median of the runs of the work alone that close the session), so it
    ranks by the sequence's span. A drift of the work between sessions does
    not enter the samples. A call behind a run of the work shorter than
    alone may read zero or less: its sample stands, and only a window whose
    samples' median, or the statistic it is read by, is zero or less has no
    reading."""
    pytest.importorskip("triton")
    # (name, gap after the previous kernel's end in ns, negative under it,
    # duration in ns)
    log: list[tuple[str, int, int]] = []

    def launch(name: str, nanoseconds: int, gap: int = 10) -> Callable[[], None]:
        return lambda: log.append((name, gap, nanoseconds))

    def traced(run: Callable[[], None]) -> list[benchmarking._TraceEvent]:
        log.clear()
        run()
        events, end = [], 0
        for name, gap, nanoseconds in log:
            start = end + gap
            events.append(benchmarking._TraceEvent(name, start, start + nanoseconds))
            end = max(end, start + nanoseconds)
        return events

    monkeypatch.setattr(benchmarking, "_kernel_timer_preconditions", lambda group: True)
    monkeypatch.setattr(benchmarking, "_flush_trace", None)
    monkeypatch.setattr(
        benchmarking, "_trace_marker", launch(benchmarking._TRACE_MARKER, 1)
    )
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", traced)
    event = SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 1.0)
    device = SimpleNamespace(
        Event=lambda enable_timing: event, synchronize=lambda: None
    )
    flush = launch("flush", 1_000_000)

    class Work(benchmarking.KernelSequenceWork):
        def run(self) -> None:
            log.append(("producer", 10, 500_000))
            log.append(("producer", 10, 300_000))

    def window(
        candidate: Callable[[], None],
        prelude: object,
        return_mode: str = "median",
        **kwargs: object,
    ) -> object:
        # (the flush alone: the work runs after the marker)
        return benchmarking._do_bench_kernel_durations(
            candidate,
            flush,
            device,
            warmup=0,
            rep=1,
            quantiles=None,
            return_mode=return_mode,
            fixed_repetitions=3,
            prelude=prelude,  # pyrefly: ignore[bad-argument-type]
            **kwargs,  # pyrefly: ignore[bad-argument-type]
        )

    work = Work()
    plain = launch("candidate", 7_000, gap=1_000)
    assert window(plain, work) == pytest.approx(0.008)
    assert benchmarking._sequence_work_traces[work] == 2
    # the plain flush's footprint, shared with every other window
    assert benchmarking._flush_trace == 1
    dependent = launch("candidate", 7_000, gap=-2_000)
    assert window(dependent, work) == pytest.approx(0.005)

    def slowing() -> None:
        # A dependent whose early start slows the work's last kernel by 5 us:
        # it starts 6 us under that slowed tail and ends 5 us past it.  From
        # the work's end it would read 5 us, ahead of the plain call's 8,
        # although the sequence takes 2 us longer than the plain one's.
        name, gap, nanoseconds = log[-1]
        log[-1] = (name, gap, nanoseconds + 5_000)
        log.append(("candidate", -6_000, 11_000))

    assert window(slowing, work) == pytest.approx(0.010)

    class Drifting(benchmarking.KernelSequenceWork):
        """Work that runs ``scale`` times its first speed."""

        def __init__(self) -> None:
            self.scale = 1.0

        def run(self) -> None:
            log.append(("producer", 10, round(500_000 * self.scale)))
            log.append(("producer", 10, round(300_000 * self.scale)))

    def delaying() -> None:
        # A dependent that delays the work's last kernel by 2 us, starting 2
        # us under the slowed tail and ending 7 us past it: the sequence ends
        # 1 us later than the plain launch's, so it reads 1 us more.
        name, gap, nanoseconds = log[-1]
        log[-1] = (name, gap, nanoseconds + 2_000)
        log.append(("candidate", -2_000, 9_000))

    # Every session takes the span of the work alone from its own runs,
    # so a drift of the work between windows does not enter the samples. A
    # span learned in the first window would charge the plain launch the 8 us
    # its work slowed by in the second (16 us), and would read the dependent
    # 2 us faster than the plain launch in the third, whose work runs faster
    # (7 us: from the delayed end of the work, before the learned span).
    drifting = Drifting()
    assert window(plain, drifting) == pytest.approx(0.008)
    drifting.scale = 1.01
    assert window(plain, drifting) == pytest.approx(0.008)
    drifting.scale = 0.99
    assert window(plain, drifting) == pytest.approx(0.008)
    assert window(delaying, drifting) == pytest.approx(0.009)

    class Settling(benchmarking.KernelSequenceWork):
        """Work whose last kernel runs ``extra`` ns longer from the fourth
        run of a session on: the runs of the work alone, which close the
        session, read it longer than the three timed calls' work did."""

        def __init__(self, extra: int) -> None:
            self.extra = extra

        def run(self) -> None:
            runs = sum(1 for name, _gap, _ns in log if name == "producer") // 2
            log.append(("producer", 10, 500_000))
            log.append(("producer", 10, 300_000 + (self.extra if runs >= 3 else 0)))

    # The alone runs read the last kernel 2 us longer: the plain launch reads
    # 2 us less (6 us), as every call of the window does, so the dependent
    # that slows the work still ranks behind it (5 us longer: 3 against 5 us,
    # whose sequence ends 2 us later). With 12 us longer every call reads -4
    # us: the window has no reading rather than the fastest.
    assert window(plain, Settling(2_000)) == pytest.approx(0.006)
    assert window(plain, Settling(5_000)) == pytest.approx(0.003)
    assert window(slowing, Settling(5_000)) == pytest.approx(0.005)
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="zero or less"):
        window(plain, Settling(12_000), unreadable_reads_infinite=False)

    class Varying(benchmarking.KernelSequenceWork):
        """Work whose last kernel runs ``shifts`` ns longer than alone in the
        three timed calls of a session, and as long as alone in the runs
        alone that close it: a long GEMM's spread from call to call."""

        def __init__(self, *shifts: int) -> None:
            self.shifts = shifts

        def run(self) -> None:
            runs = sum(1 for name, _gap, _ns in log if name == "producer") // 2
            shift = self.shifts[runs] if runs < 3 else 0
            log.append(("producer", 10, 500_000))
            log.append(("producer", 10, 300_000 + shift))

    # A 3 us call 1 us behind work whose last kernel varies by 5 us: behind
    # the short run it reads -1 us, which left the window without a reading.
    # Its sample stands beside the others' 9 and 4 us, and the window reads
    # their median, 4 us.
    short = launch("candidate", 3_000, gap=1_000)
    jittering = Varying(-5_000, 5_000, 0)
    assert window(short, jittering, return_mode="all") == pytest.approx(
        [-0.001, 0.009, 0.004]
    )
    assert window(short, jittering) == pytest.approx(0.004)
    # (a dependent that slows the work pays for it there too: 5, 15, 10 us)
    assert window(slowing, jittering) == pytest.approx(0.010)
    # Behind a run 20 us short the call reads -16 us beside 4 and 4: the
    # median reads 4 us, but the mean (-2.67 us) and the minimum would rank
    # as the fastest, so a window read by them has no reading.
    lopsided = Varying(-20_000, 0, 0)
    assert window(short, lopsided) == pytest.approx(0.004)
    for mode in ("mean", "min"):
        with pytest.raises(benchmarking.KernelTraceUnreadable, match="zero or less"):
            window(short, lopsided, return_mode=mode, unreadable_reads_infinite=False)
    # A window whose calls launch nothing past the work has no reading, and
    # neither has one whose calls end inside the work's tail: they add
    # nothing to the span, and their own end minus the work's reads -0.15 ms.
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="could not split"):
        window(lambda: None, work, unreadable_reads_infinite=False)
    with pytest.raises(
        benchmarking.KernelTraceUnreadable, match="ended inside its work's tail"
    ):
        window(
            launch("candidate", 100_000, gap=-250_000),
            work,
            unreadable_reads_infinite=False,
        )

    # do_bench hands the trace timer the flush alone behind such work, and
    # the work with the flush behind any other prelude.
    runtime = pytest.importorskip("triton.runtime")
    flushes: list[object] = []
    monkeypatch.setattr(
        runtime.driver,
        "_active",
        SimpleNamespace(
            get_device_interface=lambda: device,
            get_empty_cache_for_benchmark=lambda: "buffer",
            clear_cache=lambda buffer: None,
        ),
    )
    monkeypatch.setattr(benchmarking, "_release_l2_pins", lambda buffer: None)
    # (the stand-in flush buffer is a name: a window's release reads it)
    monkeypatch.setattr(benchmarking, "_window_release_buffer", lambda buffer: buffer)
    monkeypatch.delenv("HELION_BENCHMARK_CUDAGRAPH", raising=False)

    def recorded(
        fn: object, clear_cache: object, di: object, **kwargs: object
    ) -> float:
        flushes.append(clear_cache)
        return 1.0

    monkeypatch.setattr(benchmarking, "_do_bench_kernel_durations", recorded)
    for prelude in (work, LoggedPrelude([])):
        benchmarking.do_bench(
            lambda: None,
            fixed_repetitions=1,
            pre_warmed=True,
            l2_flush_mode="kernel",
            prelude=prelude,  # pyrefly: ignore[bad-argument-type]
        )
    alone, behind = flushes
    # (the flush is the driver's clear_cache on its buffer)
    assert isinstance(alone, functools.partial) and alone.args == ("buffer",)
    assert isinstance(behind, functools.partial)
    assert behind.func is benchmarking._flush_then_prelude


def test_a_window_behind_a_replayed_sequence_reads_between_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behind the work of a sequence that runs from a CUDA graph
    (``KernelSequenceWork.replayed``) a window is not traced: it captures a
    graph of flushed batches of the work and the call and one of the work
    alone, into one memory pool, replays the two in turn between CUDA
    events, and reads the difference over a batch's calls, which is what
    the call adds to the device's time of the sequence, the launch gap
    behind the work included. Launched from the host in turn, as behind any
    other sequence's work, a call behind work that the device finishes
    before the host has queued the call reads the host's launch path as
    well: here 50 us on top of a 7 us call, as a 2 to 5 us kernel of a
    better-benchmark port read 40 to 65 us behind the port's earlier
    kernels. A call that cannot be captured behind work that can has no
    reading; work that is not replayed has no such reading at all, with the
    reason for whoever asks; and a fault of the device during a capture is
    no capture failure."""
    pytest.importorskip("triton")
    # (name, gap after the previous kernels' end in ns, negative under it,
    # duration in ns)
    log: list[tuple[str, int, int]] = []
    # What the host adds between two launches it issues in turn, and what
    # the device leaves between two kernels of a replayed graph.
    host_gap, device_gap = 50_000, 100
    # Where the device's queue ends, in ns: a launch outside a capture
    # moves it, and an event reads it.
    device = [0]
    capturing: list[bool] = []

    def issue(launches: list[tuple[str, int, int]]) -> None:
        log.extend(launches)
        if not capturing:
            for _name, gap, nanoseconds in launches:
                device[0] = max(device[0], device[0] + gap + nanoseconds)

    def launch(name: str, nanoseconds: int) -> Callable[[], None]:
        return lambda: issue([(name, host_gap, nanoseconds)])

    def traced(run: Callable[[], None]) -> list[benchmarking._TraceEvent]:
        log.clear()
        run()
        events, end = [], 0
        for name, gap, nanoseconds in log:
            start = end + gap
            events.append(benchmarking._TraceEvent(name, start, start + nanoseconds))
            end = max(end, start + nanoseconds)
        return events

    # (the function, its calls, the pool and the stream of each capture)
    captures: list[tuple[object, int, object, object]] = []
    # (captures to let pass first, the device's fault at the next one)
    faults: list[tuple[int, BaseException]] = []

    def replay_of(
        fn: Callable[[], object] | None,
        clear_cache: Callable[[], None] | None = None,
        calls: int = 1,
        *,
        keep_outputs: bool = False,
        pool: object = None,
        stream: object = None,
    ) -> Callable[[], None]:
        """A capture records the launches of ``calls`` x [flush, ``fn``]
        (one call of ``fn`` without a flush) and runs none; its replay
        issues them ``device_gap`` apart (a kernel that starts under the
        one before it keeps its overlap). A launch named ``syncing`` cannot
        be captured."""
        if faults:
            ahead, fault = faults.pop()
            if ahead:
                faults.append((ahead - 1, fault))
            else:
                raise fault
        mark = len(log)
        capturing.append(True)
        try:
            for _ in range(calls):
                if clear_cache is not None:
                    clear_cache()
                if fn is not None:
                    fn()
        finally:
            capturing.pop()
            launches = log[mark:]
            del log[mark:]
        if any(name == "syncing" for name, _gap, _ns in launches):
            raise RuntimeError("the call synchronizes with the host")
        captures.append((fn, calls, pool, stream))
        return lambda: issue(
            [
                (name, min(gap, device_gap), nanoseconds)
                for name, gap, nanoseconds in launches
            ]
        )

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            self.at = 0

        def record(self) -> None:
            self.at = device[0]

        def elapsed_time(self, end: Event) -> float:
            return (end.at - self.at) / 1e6

    monkeypatch.setattr(benchmarking, "_kernel_timer_preconditions", lambda group: True)
    monkeypatch.setattr(benchmarking, "_flush_trace", None)
    monkeypatch.setattr(
        benchmarking, "_trace_marker", launch(benchmarking._TRACE_MARKER, 1)
    )
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", traced)
    monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
    monkeypatch.setattr(benchmarking, "_make_cudagraph_replay", replay_of)
    monkeypatch.setattr(benchmarking, "_make_batched_cudagraph_replay", replay_of)
    monkeypatch.setattr(benchmarking, "_capture_stream", lambda: "stream")
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "pool")
    monkeypatch.setattr(
        benchmarking, "_make_l2_cache_clearer", lambda: launch("flush", 40_000)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    # (the worker's question times a replay of the work between events)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.delenv(benchmarking._BENCHMARK_CUDAGRAPH_ENV, raising=False)
    # (the stand-in device's events step as a CUDA device's do, whatever
    # this build's devices are)
    monkeypatch.setattr(
        benchmarking, "event_tick_us", lambda: benchmarking.CUDA_EVENT_TICK_US
    )
    timer = SimpleNamespace(Event=Event, synchronize=lambda: None)
    flush = launch("flush", 40_000)

    class Work(benchmarking.KernelSequenceWork):
        replayed = True

        def __init__(self, *kernels: tuple[str, int, int]) -> None:
            self.kernels = kernels or (
                ("producer", host_gap, 3_000),
                ("producer", host_gap, 2_000),
            )

        def run(self) -> None:
            issue(list(self.kernels))

    def window(
        candidate: Callable[[], None], prelude: object, **kwargs: object
    ) -> object:
        return benchmarking._do_bench_kernel_durations(
            candidate,
            flush,
            timer,
            **{  # pyrefly: ignore[bad-argument-type]
                "warmup": 1,
                "rep": 50,
                "quantiles": None,
                "return_mode": "median",
                "fixed_repetitions": None,
                "prelude": prelude,
                **kwargs,
            },
        )

    work = Work()
    candidate = launch("candidate", 7_000)
    # The call's 7 us and the device's gap, not the host's 50 us.
    assert window(candidate, work) == pytest.approx(0.0071)
    # The work's events are learned once, from a replay of it. Each window
    # captures a batch of two calls to size its batches by, then the batch
    # of the work and the call and the batch of the work alone, all three
    # into one pool on one stream, and keeps none. A [flush, work, call]
    # takes 52.4 us here, so 64 calls a batch let three pairs fit 50 ms.
    assert benchmarking._sequence_work_traces[work] == 2
    assert [calls for _fn, calls, _pool, _stream in captures] == [1, 2, 64, 64]
    assert captures[0][0] == work.run and captures[3][0] == work.run
    assert captures[1][0] is captures[2][0] is not work.run
    assert {capture[2:] for capture in captures[1:]} == {("pool", "stream")}
    # The window: a replay of each graph for its first replay's costs, one
    # pair of replays for the millisecond of warm-up, then seven pairs
    # that are read, each the batch with the call and then the work alone.
    batch = ["flush", "producer", "producer"]
    with_call, alone = [*batch, "candidate"] * 64, batch * 64
    assert [name for name, _gap, _ns in log[-9 * len(with_call + alone) :]] == (
        with_call + alone
    ) * 9
    assert {gap for _name, gap, _ns in log[-len(alone) :]} == {device_gap}
    assert window(launch("candidate", 9_000), work) == pytest.approx(0.0091)
    assert len(captures) == 7 and captures[4][0] is not captures[1][0]
    # A call that starts under the work's tail (a programmatic dependent)
    # adds what it ends past the work: its overlap is in the reading.
    dependent = lambda: issue([("candidate", -500, 7_000)])  # noqa: E731
    assert window(dependent, work) == pytest.approx(0.0065)
    # A window of a fixed count of calls (the retry of a config whose window
    # timed out) sizes nothing: its batches hold that many calls, and one
    # pair times them, without a warm-up (the call ran in the batch's first
    # replay and in the pair).
    long = Work(("producer", host_gap, 600_000))
    taken = len(captures)
    assert window(candidate, long, fixed_repetitions=3) == pytest.approx(0.0071)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [1, 3, 3]
    assert sum(name == "candidate" for name, _gap, _ns in log) == 3 + 3
    # More calls than a batch holds are whole pairs of the largest batch
    # that divides them: 100 calls in two pairs of 50.
    taken = len(captures)
    timed = len(log)
    assert window(candidate, long, fixed_repetitions=100) == pytest.approx(0.0071)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [50, 50]
    assert sum(name == "candidate" for name, _gap, _ns in log[timed:]) == 50 + 100
    # A sized window behind a sequence too long for three pairs of batches
    # at the trace clock's step (647 us a call here: 12 calls would fit). A
    # batch of the work alone says what the call adds, and a call this
    # short still gets the calls that bring a sample's step to the trace
    # clock's, 62 of the 1.95 us of a CUDA event, in fewer pairs: one for
    # the warm-up and one that is read.
    assert benchmarking._sequence_batch_min_calls() == 62
    assert benchmarking._sequence_batch_min_calls(7.1) == 62
    taken = len(captures)
    timed = len(log)
    assert window(candidate, long) == pytest.approx(0.0071)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [2, 2, 62, 62]
    assert captures[taken + 1][0] == long.run
    assert sum(name == "candidate" for name, _gap, _ns in log[timed:]) == (
        2 * 2 + 62 + 2 * 62
    )
    # A long call needs no step that fine: one under 0.15% of what it adds
    # is under the floor of a search's tie rule (five calls for 300 us,
    # one for 5 ms), so it keeps the calls that fit, or those five.
    assert benchmarking._SEQUENCE_STEP_SHARE * pattern_search._TIE_TICKS < (
        pattern_search._TIE_FLOOR
    )
    assert benchmarking._sequence_batch_min_calls(300.1) == 5
    assert benchmarking._sequence_batch_min_calls(5000.0) == 1
    slow = launch("candidate", 300_000)
    taken = len(captures)
    assert window(slow, long) == pytest.approx(0.3001)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [2, 2, 8, 8]
    longer = Work(("producer", host_gap, 3_000_000))
    taken = len(captures)
    assert window(slow, longer) == pytest.approx(0.3001)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [1, 2, 2, 5, 5]
    # A call that outlasts both windows is timed once a batch; under the
    # long-kernel probe the two first batches are its sample, and nothing
    # more is captured or replayed.
    slowest = launch("candidate", 60_000_000)
    taken = len(captures)
    timed = len(log)
    assert window(slowest, work) == pytest.approx(60.0001)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [2, 2, 1, 1]
    assert sum(name == "candidate" for name, _gap, _ns in log[timed:]) == 2 * 2 + 3
    taken = len(captures)
    timed = len(log)
    assert window(slowest, work, probe_long_kernel=True) == pytest.approx(60.0001)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [2, 2]
    assert sum(name == "candidate" for name, _gap, _ns in log[timed:]) == 2 * 2
    # A search does not settle on windows of replays behind work of more
    # than 25 ms a flushed replay: its worker's probe has a reason (the
    # search then keeps CUDA events for every candidate, where a rule by
    # candidate would refuse its fastest members and read the slower
    # ones). The question is the search's, asked once: a window does not
    # ask it again, so a worker that replaces the one that was asked, and
    # reads the work a little longer, still times the candidates.
    asked = Work(("producer", host_gap, 24_900_000))
    assert benchmarking.prelude_trace_unready_reason(asked, settling=True) is None
    replacement = Work(("producer", host_gap, 25_100_000))
    assert benchmarking.prelude_trace_unready_reason(replacement) is None
    for added in (7_000, 200_000, 700_000):
        call = launch("candidate", added)
        assert window(call, replacement, probe_long_kernel=True) == pytest.approx(
            (added + 100) / 1e6
        )
    for nanoseconds in (25_100_000, 60_000_000, 250_000_000):
        slowest_work = Work(("producer", host_gap, nanoseconds))
        reason = benchmarking.prelude_trace_unready_reason(slowest_work, settling=True)
        assert reason is not None and "too long for windows of replays" in reason
        assert f"one replay of it takes {nanoseconds / 1e6:.1f} ms" in reason
    # The bound follows the worker's timeout to a job, 25 ms of work per
    # 30 s, which keeps the longest window near a third of the timeout: a
    # worker with 5 s refuses work of 20 ms, whose windows of 62 calls a
    # batch would outlast it, and one with 90 s takes work of 60 ms.
    settle = benchmarking.prelude_trace_unready_reason
    reason = settle(asked, settling=True, timeout_s=5.0)
    assert reason is not None and "behind work of at most 4 ms" in reason
    assert settle(asked, settling=True, timeout_s=30.0) is None
    sixty = Work(("producer", host_gap, 60_000_000))
    assert settle(sixty, settling=True, timeout_s=90.0) is None
    # Behind work under that bound a short call has its 62 calls a batch,
    # also where one [flush, work, call] outlasts the windows (its first
    # batches read it too coarsely to stand for it).
    slow_work = Work(("producer", host_gap, 20_000_000))
    taken = len(captures)
    assert window(candidate, slow_work, probe_long_kernel=True, rep=10) == (
        pytest.approx(0.0071)
    )
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [
        1,
        2,
        2,
        62,
        62,
    ]
    # ... and a call that the first batches read finely enough has theirs.
    long_call = launch("candidate", 700_000)
    taken = len(captures)
    assert window(long_call, slow_work, probe_long_kernel=True, rep=10) == (
        pytest.approx(0.7001)
    )
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [2, 2]
    # Inside a block that sweeps behind every flush, a graph holds no
    # flush: a batch is the flush (and the sweep) from the host ahead of
    # every replay of a graph of one call, and reads the same.
    monkeypatch.setattr(benchmarking, "_flush_sweep_trace", None)
    taken = len(captures)
    with benchmarking.l2_flush_sweep(True):
        assert window(candidate, work) == pytest.approx(0.0071)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [1, 1, 1, 1]
    assert {gap for name, gap, _ns in log if name == "flush"} == {host_gap}
    assert {gap for name, gap, _ns in log if name == "candidate"} == {device_gap}
    # A call that the work alone outlasts reads zero or less and is no
    # reading: one that ends 2 us under the work's end.
    under = lambda: issue([("candidate", -5_000, 3_000)])  # noqa: E731
    assert window(under, work) == float("inf")
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="read zero or less"):
        window(under, work, unreadable_reads_infinite=False)

    # A sequence's first (or only) kernel runs behind work that is no call. Nothing
    # is captured to learn that work's events, and the window's batches are
    # the flushed calls and the flushes: the call's 7 us and the device's
    # gap behind the flush, as a replay of the sequence runs it.
    class First(Work):
        empty = True

        def run(self) -> None:
            pass

    first = First()
    taken = len(captures)
    assert window(candidate, first) == pytest.approx(0.0071)
    assert benchmarking._sequence_work_traces[first] == 0
    assert benchmarking.prelude_trace_unready_reason(first) is None
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [2, 64, 64]
    assert [name for name, _gap, _ns in log[-64 * 3 :]] == (
        ["flush", "candidate"] * 64 + ["flush"] * 64
    )
    # Where the flush is launched from the host (a block that sweeps), the
    # batch without the call is the flushes alone: no graph of nothing.
    taken = len(captures)
    with benchmarking.l2_flush_sweep(True):
        assert window(candidate, first) == pytest.approx(0.0071)
    assert [calls for _fn, calls, _pool, _stream in captures[taken:]] == [1, 1]
    # A reading of zero or less is none here either.
    assert window(lambda: issue([("candidate", -5_000, 3_000)]), first) == float("inf")

    # A call that cannot be captured behind work that replays has no reading:
    # launched from the host it would read on another scale than its rivals.
    syncing = launch("syncing", 7_000)
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="could not capture"):
        window(syncing, work, unreadable_reads_infinite=False)
    assert window(syncing, work) == float("inf")
    # A fault of the device during a capture is not the capture's: an
    # allocation that failed (PyTorch's, or the driver's at the graph's
    # instantiation) and an error that leaves the context unusable
    # propagate as themselves, for the job to fail by: from each of the
    # window's three captures, and from the capture that learns the work's
    # events.
    for fault in (
        torch.OutOfMemoryError("CUDA out of memory"),
        RuntimeError("CUDA error: out of memory"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
    ):
        for ahead in (0, 1, 2):
            faults.append((ahead, fault))
            with pytest.raises(type(fault), match="illegal memory|out of memory"):
                window(candidate, work)
            assert not faults
        faults.append((0, fault))
        with pytest.raises(type(fault), match="illegal memory|out of memory"):
            benchmarking.prelude_trace_unready_reason(Work())

    # Work that cannot be captured has no reading of this kind: not for the
    # first window behind it, which asks the caller for CUDA events, and not
    # for any later one, and the benchmark worker's question has the reason.
    stuck = Work(("syncing", host_gap, 3_000))
    taken = len(captures)
    assert window(candidate, stuck) is None
    reason = benchmarking.prelude_trace_unready_reason(stuck)
    assert reason is not None and "does not replay from one here" in reason
    assert "the call synchronizes with the host" in reason
    assert window(candidate, stuck) is None
    assert len(captures) == taken and stuck not in benchmarking._sequence_work_traces
    # Neither has the work of a process without CUDA graphs, or with the
    # timers' graphs turned off: no capture is tried.
    monkeypatch.setattr(
        benchmarking, "_cudagraph_unavailable_reason", lambda: "no graphs here"
    )
    assert window(candidate, work) is None
    assert "no graphs here" in str(benchmarking.prelude_trace_unready_reason(work))
    monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
    monkeypatch.setenv(benchmarking._BENCHMARK_CUDAGRAPH_ENV, "0")
    assert window(candidate, work) is None
    assert "turns CUDA graph benchmarking off" in str(
        benchmarking.prelude_trace_unready_reason(work)
    )
    monkeypatch.delenv(benchmarking._BENCHMARK_CUDAGRAPH_ENV)
    assert window(candidate, work) == pytest.approx(0.0071)
    # A sequence that is launched call by call is traced, whatever the
    # process can capture: its reading holds the host's gap.
    called = Work()
    called.replayed = False
    taken = len(captures)
    assert window(
        candidate, called, warmup=0, rep=1, fixed_repetitions=3
    ) == pytest.approx(0.057)
    assert len(captures) == taken
    assert benchmarking.prelude_trace_unready_reason(called) is None


def test_a_sequence_says_that_it_runs_from_a_graph(
    kernels: types.ModuleType, tmp_path: Path
) -> None:
    """``KernelSequence(replayed=True)`` is a harness's word that it runs
    the sequence as replays of one CUDA graph. Its preludes carry it to the
    work the benchmark worker loads, which the trace timer asks, and to the
    cache key: the readings are another timer's than those of a sequence
    launched call by call, whose key stays what it was."""
    x = torch.arange(12.0).reshape(3, 4)
    preludes = {}
    for replayed in (False, True):
        sequence = KernelSequence(replayed=replayed)
        scaled = kernels.scale(x, 2.0)
        sequence.record(kernels.scale, (x, 2.0), scaled)
        prelude = preludes[replayed] = sequence.prelude((scaled,))
        assert prelude.replayed is replayed
        loaded = prelude.loaded()
        assert isinstance(loaded, benchmarking.KernelSequenceWork)
        assert loaded.replayed is replayed and loaded.copy().replayed is replayed
        path = str(tmp_path / f"prelude_{replayed}.pt")
        prelude.save(path)
        assert load_prelude(path).replayed is replayed
    assert KernelSequence().prelude((x,)).replayed is False
    called, replayed = (preludes[key].fingerprint() for key in (False, True))
    assert called is not None and replayed is not None and called != replayed
    # (the key of a sequence launched call by call does not name the word)
    plain = BenchmarkPrelude(preludes[False].steps, preludes[False].args)
    assert plain.fingerprint() == called


def test_sequence_work_that_differs_from_run_to_run_has_no_trace_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The events of a sequence's work after the marker are learned once
    per prelude; work whose two runs differ has no trace reading."""
    pytest.importorskip("triton")
    log: list[str] = []

    def traced(run: Callable[[], None]) -> list[benchmarking._TraceEvent]:
        log.clear()
        run()
        return [
            benchmarking._TraceEvent(name, index, index + 1)
            for index, name in enumerate(log)
        ]

    monkeypatch.setattr(
        benchmarking, "_trace_marker", lambda: log.append(benchmarking._TRACE_MARKER)
    )
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", traced)
    monkeypatch.setattr(
        benchmarking, "_make_l2_cache_clearer", lambda: lambda: log.append("flush")
    )
    monkeypatch.setattr(benchmarking, "_flush_trace", None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class Work(benchmarking.KernelSequenceWork):
        def __init__(self, launches: list[int]) -> None:
            self.launches = launches

        def run(self) -> None:
            log.extend(["producer"] * self.launches.pop(0))

    steady = Work([2, 2])
    assert benchmarking.prelude_trace_unready_reason(steady) is None
    assert benchmarking._sequence_work_traces[steady] == 2
    assert steady not in benchmarking._prelude_flush_traces
    # (learned once: a second question traces nothing)
    assert benchmarking.prelude_trace_unready_reason(steady) is None
    varying = Work([2, 3])
    reason = benchmarking.prelude_trace_unready_reason(varying)
    assert reason is not None and "not the same" in reason
    assert benchmarking._sequence_work_traces[varying] == -1


def test_the_worker_loads_a_sequence_s_work() -> None:
    """The benchmark worker's prelude is the kernel calls before the
    candidate in its sequence, so the trace timer reads candidates behind
    it from the end of that work; better-benchmark's ``ReleaseL2Pins``
    (the sweep its cold timer runs behind) is no such work."""
    assert issubclass(benchmark_job.LoadedPrelude, benchmarking.KernelSequenceWork)
    assert not issubclass(LoggedPrelude, benchmarking.KernelSequenceWork)


def test_work_that_differs_from_run_to_run_has_no_trace_reading(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The trace finds a candidate's kernels by the number of events the
    flush and the work issue before its marker. Work whose runs differ has
    no such number: the worker asks before a traced window and gives no
    reading, where ``do_bench`` alone would fall back to CUDA events."""
    pytest.importorskip("triton")
    log: list[str] = []

    def traced(run: Callable[[], None]) -> list[benchmarking._TraceEvent]:
        log.clear()
        run()
        return [
            benchmarking._TraceEvent(name, index, index + 1)
            for index, name in enumerate(log)
        ]

    monkeypatch.setattr(
        benchmarking, "_trace_marker", lambda: log.append(benchmarking._TRACE_MARKER)
    )
    monkeypatch.setattr(benchmarking, "_cuda_kernel_events", traced)
    monkeypatch.setattr(
        benchmarking, "_make_l2_cache_clearer", lambda: lambda: log.append("flush")
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class Work:
        def __init__(self, launches: list[int]) -> None:
            self.launches = launches

        def run(self) -> None:
            log.extend(["producer"] * self.launches.pop(0))

    steady = Work([2, 2])
    assert benchmarking.prelude_trace_unready_reason(steady) is None
    assert benchmarking._prelude_flush_traces[steady] == 3
    # (learned once: a second question traces nothing)
    assert benchmarking.prelude_trace_unready_reason(steady) is None
    varying = Work([2, 3])
    with caplog.at_level("WARNING", logger=benchmarking.__name__):
        reason = benchmarking.prelude_trace_unready_reason(varying)
    assert reason is not None and "not the same" in reason
    assert benchmarking._prelude_flush_traces[varying] == 0
    # The warning is the prelude's: its windows have no trace reading (the
    # flush's own says that windows are timed with CUDA events instead).
    (warning,) = caplog.messages
    assert "9 events" in warning and "have no trace reading" in warning
    caplog.clear()
    monkeypatch.setattr(benchmarking, "_flush_trace", None)
    foreign = iter([1, 2])
    with caplog.at_level("WARNING", logger=benchmarking.__name__):
        assert (
            benchmarking._learn_flush_trace(
                lambda: log.extend(["flush"] * next(foreign)), torch.cuda
            )
            == 0
        )
    (warning,) = caplog.messages
    assert "5 events for two flushed markers" in warning
    assert "timing per-call flushed with CUDA events" in warning


def _job_stand_ins(
    monkeypatch: pytest.MonkeyPatch, fn: Callable[..., object], args: tuple
) -> list[dict[str, object]]:
    """A ``BenchmarkJob`` whose compiled function, arguments and timer are
    stand-ins; returns what the timer was called with."""
    calls: list[dict[str, object]] = []

    def bench(call: Callable[[], object], **kwargs: object) -> float:
        calls.append({"call": call, "result": call(), **kwargs})
        return 5.0

    monkeypatch.setattr(benchmark_job, "_load_compiled_fn_for_worker", lambda spec: fn)
    monkeypatch.setattr(benchmark_job, "_unload_compiled_fn", lambda fn: None)
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: args)
    monkeypatch.setattr(benchmark_job, "steady_graph_dispatch", lambda **kwargs: None)
    monkeypatch.setattr(benchmark_job, "synchronize_device", lambda: None)
    monkeypatch.setattr(benchmark_job, "do_bench", bench)
    for name in TIMER_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    return calls


def test_a_benchmark_job_times_its_candidate_behind_the_saved_prelude(
    monkeypatch: pytest.MonkeyPatch, kernels: types.ModuleType, tmp_path: Path
) -> None:
    sequence, tensors = _sequence(kernels)
    trusted = (tensors["scaled"], tensors["buffer"])
    path = str(tmp_path / "job_prelude.pt")
    sequence.prelude(trusted).save(path)
    seen: list[tuple[int, ...]] = []

    def candidate(scaled: torch.Tensor, buffer: torch.Tensor) -> float:
        seen.append(tuple(t.untyped_storage().data_ptr() for t in (scaled, buffer)))
        return float(scaled.sum() + buffer.sum())

    calls = _job_stand_ins(monkeypatch, candidate, trusted)
    expected = float((tensors["x"] * 2.0).sum() + 12.0)

    # Without a prelude the job is the job it was: the candidate on the
    # trusted arguments, and a timer that is told of no prelude.
    assert benchmark_job.BenchmarkJob(None, "unused")() == 5.0
    (alone,) = calls
    assert "prelude" not in alone
    assert isinstance(alone["call"], functools.partial)
    assert alone["call"].args == trusted and alone["result"] == expected
    trusted_storages = tuple(t.untyped_storage().data_ptr() for t in trusted)
    assert seen == [trusted_storages] * 2

    # Behind one, the candidate takes what the prelude's work leaves it,
    # and the timer gets the prelude to run behind every flush.
    calls.clear()
    seen.clear()
    assert benchmark_job.BenchmarkJob(None, "unused", prelude_path=path)() == 5.0
    (behind,) = calls
    prelude = behind["prelude"]
    assert prelude is load_prelude(path) and behind["result"] == expected
    assert len(seen) == 2 and seen[0] == seen[1]
    assert set(seen[0]).isdisjoint(trusted_storages)
    prelude.run()
    assert behind["call"]() == expected
    assert seen[-1][0] != seen[0][0]


def test_a_benchmark_job_in_the_cycle_regime_times_its_candidate_in_cycles(
    monkeypatch: pytest.MonkeyPatch, kernels: types.ModuleType, tmp_path: Path
) -> None:
    sequence, tensors = _sequence(kernels)
    trusted = (tensors["scaled"], tensors["buffer"])
    path = str(tmp_path / "cycle_prelude.pt")
    sequence.prelude(trusted).save(path)
    cycles: list[tuple[object, ...]] = []

    def time_cycles(
        fn: object,
        prelude: object,
        *,
        rep: float,
        warmup: int,
        fixed_repetitions: int | None,
    ) -> float:
        cycles.append((fn, prelude, rep, warmup, fixed_repetitions))
        return 3.0

    def candidate(scaled: torch.Tensor, buffer: torch.Tensor) -> float:
        return float(scaled.sum() + buffer.sum())

    calls = _job_stand_ins(monkeypatch, candidate, trusted)
    monkeypatch.setattr(benchmark_job, "time_sequence_cycles", time_cycles)
    job = benchmark_job.BenchmarkJob(
        None,
        "unused",
        warmup=2,
        rep=40,
        fixed_repetitions=3,
        prelude_path=path,
        prelude_regime="cycle",
    )
    assert job() == 3.0
    assert cycles == [(candidate, load_prelude(path), 40, 2, 3)] and calls == []
    # Without a prelude the regime names nothing: the job times its
    # candidate as it always did.
    assert benchmark_job.BenchmarkJob(None, "unused", prelude_regime="cycle")() == 5.0
    assert len(cycles) == 1 and len(calls) == 1


def test_a_prelude_that_fails_before_the_candidate_runs_says_so(
    monkeypatch: pytest.MonkeyPatch, kernels: types.ModuleType, tmp_path: Path
) -> None:
    """The prelude's own failure, in the worker: its file does not load, or
    a step raises on its first run. The candidate was not called."""
    called: list[int] = []
    _job_stand_ins(monkeypatch, lambda *args: called.append(1), ())
    missing = str(tmp_path / "no_prelude.pt")
    with pytest.raises(PreludeFailed, match="before the candidate's first call"):
        benchmark_job.BenchmarkJob(None, "unused", prelude_path=missing)()
    # (``total`` of a number: a step that raises)
    path = str(tmp_path / "failing_prelude.pt")
    BenchmarkPrelude((PreludeStep(kernels.total, (3,)),), ()).save(path)
    with pytest.raises(PreludeFailed, match="AttributeError"):
        benchmark_job.BenchmarkJob(None, "unused", prelude_path=path)()
    assert not called


def test_a_traced_job_behind_work_the_trace_cannot_split_gives_no_reading(
    monkeypatch: pytest.MonkeyPatch, kernels: types.ModuleType, tmp_path: Path
) -> None:
    sequence, tensors = _sequence(kernels)
    path = str(tmp_path / "untraced_prelude.pt")
    sequence.prelude((tensors["scaled"],)).save(path)
    calls = _job_stand_ins(monkeypatch, lambda scaled: None, ())
    asked: list[object] = []
    monkeypatch.setattr(benchmark_job, "kernel_timer_unready_reason", lambda: None)
    monkeypatch.setattr(
        benchmark_job,
        "prelude_trace_unready_reason",
        lambda prelude: asked.append(prelude) or "its work differs",
    )
    # The final selection's ``kernel`` window, and a search's traced one.
    with pytest.raises(RuntimeError, match="unavailable .*: its work differs"):
        benchmark_job.BenchmarkJob(
            None, "unused", prelude_path=path, l2_flush_mode="kernel"
        )()
    with pytest.raises(benchmarking.KernelTraceUnreadable, match="its work differs"):
        benchmark_job.BenchmarkJob(
            None, "unused", prelude_path=path, trace_kernel_durations=True
        )()
    assert asked == [load_prelude(path)] * 2 and not calls
    # An event window does not ask, and a job without a prelude never does.
    asked.clear()
    assert benchmark_job.BenchmarkJob(None, "unused", prelude_path=path)() == 5.0
    monkeypatch.setattr(benchmark_job, "load_trusted_kernel_args", lambda path: (1,))
    assert benchmark_job.BenchmarkJob(None, "unused", l2_flush_mode="kernel")() == 5.0
    assert not asked


def test_the_workers_trace_probe_asks_about_the_prelude_too(
    monkeypatch: pytest.MonkeyPatch, kernels: types.ModuleType, tmp_path: Path
) -> None:
    """The search asks the worker once whether it can time from the trace,
    before it moves its candidates there and before its final selection
    labels its windows ``kernel``. Behind a prelude the answer covers the
    prelude's work: a search whose prelude cannot be traced stays on CUDA
    events instead of asking for windows that give no reading. The probe
    asks as the search that chooses its timer (``settling``: whether a
    replayed sequence's work is short enough for windows of replays is
    decided there, once)."""
    sequence, tensors = _sequence(kernels)
    path = str(tmp_path / "probed_prelude.pt")
    sequence.prelude((tensors["scaled"],)).save(path)
    asked: list[object] = []
    settled: list[bool] = []

    timeouts: list[float | None] = []

    def reason(
        prelude: object, *, settling: bool = False, timeout_s: float | None = None
    ) -> str:
        asked.append(prelude)
        settled.append(settling)
        timeouts.append(timeout_s)
        return "its work differs"

    monkeypatch.setattr(benchmark_job, "kernel_timer_unready_reason", lambda: None)
    monkeypatch.setattr(benchmark_job, "prelude_trace_unready_reason", reason)
    assert benchmark_job.KernelTimerProbeJob()() is None
    assert not asked
    assert benchmark_job.KernelTimerProbeJob(prelude_path=path)() == "its work differs"
    assert asked == [load_prelude(path)] and asked[0].args is not None
    assert settled == [True] and timeouts == [None]
    probe = benchmark_job.KernelTimerProbeJob(prelude_path=path, timeout_s=5.0)
    assert probe() == "its work differs"
    assert timeouts == [None, 5.0]
    del asked[1:]
    # (a worker that cannot trace at all says so first)
    monkeypatch.setattr(benchmark_job, "kernel_timer_unready_reason", lambda: "held")
    assert benchmark_job.KernelTimerProbeJob(prelude_path=path)() == "held"
    assert len(asked) == 1


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"l2_flush_mode": "replay"}, "flushes L2 before every timed call"),
        ({"l2_flush_mode": "off"}, "flushes L2 before every timed call"),
        ({"use_wall_clock": True}, "CUDA event or trace timer"),
    ],
)
def test_a_benchmark_job_refuses_a_prelude_it_cannot_time(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, object], message: str
) -> None:
    _job_stand_ins(monkeypatch, lambda: None, ())
    job = benchmark_job.BenchmarkJob(None, "unused", prelude_path="unused", **fields)
    with pytest.raises(ValueError, match=message):
        job()


def _provider(
    monkeypatch: pytest.MonkeyPatch, **settings: object
) -> LocalBenchmarkProvider:
    """A provider as its constructor finds it when it checks a prelude: the
    built-in worker on a CUDA kernel of a backend with the default timers."""
    provider = object.__new__(LocalBenchmarkProvider)
    provider.settings = Settings(**settings)
    provider.args = ()
    provider._benchmark_prelude = BenchmarkPrelude((PreludeStep(len, ((),)),), ())
    provider._input_bank_count = provider.settings.autotune_benchmark_input_banks
    provider.config_spec = SimpleNamespace(
        backend=SimpleNamespace(
            get_do_bench=lambda: None,
            prefers_wall_clock_bench=lambda: False,
            default_final_selection_regime=lambda: "kernel",
        ),
        cute_flash_search_enabled=False,
    )
    provider.kernel = SimpleNamespace(
        env=SimpleNamespace(device=torch.device("cuda")),
        supports_subprocess_benchmark=lambda: True,
    )
    for name in TIMER_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    # (an NVIDIA build, whatever build runs the test)
    monkeypatch.setattr(torch.version, "hip", None)
    return provider


def test_a_provider_takes_a_prelude_with_the_default_worker_and_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _provider(monkeypatch)._check_benchmark_prelude()
    # The trace-timed final selection of a backend, and one on CUDA events.
    provider = _provider(monkeypatch)
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", "1")
    assert benchmarking.final_selection_l2_flush_mode("kernel") == "call"
    provider._check_benchmark_prelude()


def test_a_provider_refuses_a_prelude_without_a_step_in_the_cycle_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cycle timer captures the prelude's work, and a prelude without a
    step (the only kernel of a sequence that runs from a CUDA graph) has
    none: its capture would be an empty graph, and the reading one of
    back-to-back calls.  With a step, or in the flush regime, it is taken."""
    provider = _provider(monkeypatch, autotune_prelude_regime="cycle")
    provider._check_benchmark_prelude()
    provider._benchmark_prelude = BenchmarkPrelude((), (), replayed=True)
    with pytest.raises(PreludeRefused, match="without a step"):
        provider._check_benchmark_prelude()
    provider = _provider(monkeypatch, autotune_prelude_regime="flush")
    provider._benchmark_prelude = BenchmarkPrelude((), (), replayed=True)
    provider._check_benchmark_prelude()


@pytest.mark.parametrize(
    "variable,value",
    [
        ("HELION_AUTOTUNE_L2_FLUSH", "0"),
        ("HELION_AUTOTUNE_L2_FLUSH", "replay"),
        ("HELION_AUTOTUNE_FINAL_L2_FLUSH", "replay"),
        ("HELION_AUTOTUNE_TARGET_REGIME", "0"),
    ],
)
def test_a_provider_refuses_a_prelude_in_a_regime_without_a_flush_per_call(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    provider = _provider(monkeypatch)
    monkeypatch.setenv(variable, value)
    with pytest.raises(PreludeRefused, match="must flush per call"):
        provider._check_benchmark_prelude()


@pytest.mark.parametrize(
    "settings",
    [
        {"autotune_benchmark_subprocess": False},
        {"autotune_benchmark_fn": lambda fns, repeat, desc=None: [0.0] * len(fns)},
        {"autotune_benchmark_input_banks": 2},
    ],
)
def test_a_provider_refuses_a_prelude_it_would_time_outside_the_worker(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, object]
) -> None:
    provider = _provider(monkeypatch, **settings)
    with pytest.raises(PreludeRefused, match="built-in benchmark worker"):
        provider._check_benchmark_prelude()


def test_a_provider_refuses_a_prelude_where_its_timers_do_not_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another device than an NVIDIA one, a search whose refinement times
    in this process, and candidates timed as CUDA graph replays."""
    provider = _provider(monkeypatch)
    provider.kernel.env.device = torch.device("cpu")
    # a PreludeRefused is still the InvalidAPIUsage it was
    with pytest.raises(exc.InvalidAPIUsage, match="NVIDIA device"):
        provider._check_benchmark_prelude()
    provider = _provider(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    with pytest.raises(PreludeRefused, match="NVIDIA device"):
        provider._check_benchmark_prelude()
    provider = _provider(monkeypatch)
    provider.config_spec.cute_flash_search_enabled = True
    with pytest.raises(PreludeRefused, match="in-process refinement"):
        provider._check_benchmark_prelude()
    provider = _provider(monkeypatch)
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    with pytest.raises(PreludeRefused, match="HELION_BENCHMARK_CUDAGRAPH"):
        provider._check_benchmark_prelude()
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "0")
    provider._check_benchmark_prelude()


def test_a_provider_refuses_a_prelude_of_another_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A block that covers another kernel's search, or arguments that are
    not given as the compiled function takes them (a default left out)."""
    provider = _provider(monkeypatch)
    provider._benchmark_prelude = BenchmarkPrelude(
        (PreludeStep(len, ((),)),), (torch.zeros(2, 3),)
    )
    provider.args = (torch.zeros(2, 3),)
    provider._check_benchmark_prelude()
    for args in ((torch.zeros(3, 2),), (torch.zeros(2, 3), 1.0)):
        provider.args = args
        with pytest.raises(PreludeRefused, match="not of this search's call"):
            provider._check_benchmark_prelude()


def test_a_wrapper_the_worker_cannot_load_costs_one_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a prelude such a wrapper turns the worker off and the search
    goes on in this process. Behind a prelude only the worker can time, so
    the candidate is rejected and the worker stays for the others."""
    provider = _provider(monkeypatch)
    provider._precompile_args_path = "unused"
    provider._subprocess_wrapper_unloadable = False
    provider.mutated_arg_indices = []
    provider._subprocess_benchmark_uses_wall_clock = lambda: False
    provider._probe_long_kernel = lambda: False
    provider._worker_compile_timeout = lambda: 30
    disabled: list[object] = []
    provider._disable_unloadable_benchmark_worker = disabled.append

    def unloadable(job: object, **kwargs: object) -> float:
        raise benchmark_job.CompiledFunctionLoadError("ImportError: no module")

    provider._get_benchmark_worker = lambda: SimpleNamespace(run=unloadable)
    monkeypatch.setattr(benchmark_provider, "_serialize_compiled_fn", lambda fn: fn)
    with pytest.raises(benchmark_job.CompiledFunctionLoadError):
        provider._run_subprocess_benchmark_job(len, warmup=1, rep=50)
    assert not disabled
    provider._benchmark_prelude = None
    assert provider._run_subprocess_benchmark_job(len, warmup=1, rep=50) is None
    assert len(disabled) == 1


def test_a_candidate_whose_prelude_failed_has_no_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(monkeypatch)
    warnings: list[str] = []
    provider.log = SimpleNamespace(warning=warnings.append)
    provider._autotune_metrics = SimpleNamespace(
        num_worker_failures=0, num_compile_failures=0, num_configs_tested=3
    )
    provider._worker_failure_config_ids = []
    provider._timeout_retry_repetitions = lambda config, source_hash: None

    def failed(config: object, fn: object) -> float:
        raise PreludeFailed("the benchmark prelude failed: boom")

    assert provider.prelude_failure_cascade() is None
    provider._run_candidate_benchmark_job = failed
    assert provider._benchmark_function_subprocess("config", len) == float("inf")
    assert warnings == ["No reading of 'config': the benchmark prelude failed: boom"]
    # the prelude's failure is not a compile failure of the config
    assert provider._autotune_metrics.num_worker_failures == 1
    assert provider._autotune_metrics.num_compile_failures == 0
    # a search that ends without a config says the prelude took this reading
    assert provider.prelude_failure_cascade() == (
        "1 of the 3 tested configs had no reading because of the benchmark "
        "prelude they were timed behind"
    )


_OUT_OF_MEMORY = torch.OutOfMemoryError("CUDA out of memory.")
# An error of the driver in CuTe, which this process cannot restore.
_OF_THE_DRIVER = BenchmarkSubprocessError(
    "DSLCudaRuntimeError: CUDA out of memory error."
)


def _fails_in(
    monkeypatch: pytest.MonkeyPatch, phase: str, error: Exception
) -> tuple[LocalBenchmarkProvider, Mock]:
    """A provider behind a prelude, and a candidate whose ``phase`` raises
    ``error``. (The check runs in this process where the worker cannot run it.)"""
    fails, runs = Mock(side_effect=error), Mock(side_effect=AssertionError)
    provider = _provider(monkeypatch)
    provider.kernel.env.process_group_name = None
    provider.mutated_arg_indices = [0] if phase == "copies here" else []
    for name in ("_report_worker_exception", "_record_compile_failure"):
        setattr(provider, name, Mock())
    provider.log = Mock()
    provider._record_worker_failure = Mock()
    provider._timeout_retry_repetitions = lambda config, source_hash: None
    provider._run_candidate_benchmark_job = (
        fails if phase == "benchmark" else lambda config, fn: 1.0
    )
    provider._run_subprocess_accuracy_check_job = (
        fails if phase == "accuracy check" else lambda fn, config: None
    )
    monkeypatch.setattr(
        benchmark_provider, "poison_cached_device_memory", lambda *a, **k: None
    )
    monkeypatch.setattr(benchmark_provider, "_clone_args", fails)
    return provider, fails if phase == "check here" else runs


@pytest.mark.parametrize(
    "phase, error, behind, taken",
    [
        ("benchmark", _OUT_OF_MEMORY, True, 1),
        ("benchmark", _OF_THE_DRIVER, True, 1),
        ("accuracy check", _OUT_OF_MEMORY, True, 1),
        ("accuracy check", _OF_THE_DRIVER, True, 1),
        ("check here", _OUT_OF_MEMORY, True, 1),
        ("copies here", _OUT_OF_MEMORY, True, 1),
        ("benchmark", _OUT_OF_MEMORY, False, 0),
        ("benchmark", RuntimeError("an invalid config"), True, 0),
    ],
)
def test_a_candidate_out_of_memory_behind_a_prelude_has_no_reading(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    error: Exception,
    behind: bool,
    taken: int,
) -> None:
    """The prelude's arguments take memory in the benchmark worker too: alone the
    candidate may fit."""
    provider, candidate = _fails_in(monkeypatch, phase, error)
    if not behind:
        provider._benchmark_prelude = None
    result = provider._benchmark_function_subprocess("config", candidate)
    assert result == float("inf")
    assert provider._prelude_failures == taken


def test_copies_that_have_no_memory_end_a_search_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, candidate = _fails_in(monkeypatch, "copies here", _OUT_OF_MEMORY)
    provider._benchmark_prelude = None
    with pytest.raises(torch.OutOfMemoryError):
        provider._benchmark_function_subprocess("config", candidate)


@pytest.mark.parametrize("took_readings", [False, True])
def test_a_search_the_prelude_took_readings_from_fails_as_such(
    took_readings: bool,
) -> None:
    """A search that ends without a config raises ``PreludeSearchFailed``
    (a ``NoConfigFound``) when the prelude took readings from it, so that a
    caller can tune the kernel alone; otherwise the ``NoConfigFound`` of a
    kernel without a working config, as alone."""

    def no_config() -> object:
        raise exc.NoConfigFound

    settings = Settings(autotune_log=False, autotune_log_details=False)
    search = object.__new__(BaseSearch)
    search.settings = settings
    search.log = AutotuningLogger(settings)
    search.args = ()
    search.kernel = Mock()
    search.kernel.get_cached_path.return_value = None
    search.benchmark_provider = Mock()
    search.benchmark_provider.compile_deadline_cascade.return_value = None
    detail = "2 of the 3 tested configs had no reading because of the prelude"
    search.benchmark_provider.prelude_failure_cascade.return_value = (
        detail if took_readings else None
    )
    search._prepare = Mock()
    search._autotune_metrics = AutotuneMetrics()
    search._finalize_autotune_metrics = Mock()
    search._autotune = no_config
    with pytest.raises(exc.NoConfigFound) as raised:
        search.autotune()
    assert isinstance(raised.value, PreludeSearchFailed) is took_readings
    assert (detail in str(raised.value)) is took_readings


def test_a_provider_hands_its_preludes_file_to_every_worker_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs: list[benchmark_job.BenchmarkJob] = []
    provider = _provider(monkeypatch)
    provider._precompile_args_path = "unused"
    provider._subprocess_wrapper_unloadable = False
    provider.mutated_arg_indices = []
    provider._subprocess_benchmark_uses_wall_clock = lambda: False
    provider._probe_long_kernel = lambda: False
    provider._worker_compile_timeout = lambda: 30
    provider._get_benchmark_worker = lambda: SimpleNamespace(
        run=lambda job, **kwargs: jobs.append(job) or 4.0
    )
    monkeypatch.setattr(benchmark_provider, "_serialize_compiled_fn", lambda fn: fn)
    # No prelude (the class's default, as outside ``timed_behind``): the job
    # names none.
    assert provider._run_subprocess_benchmark_job(len, warmup=1, rep=50) == 4.0
    provider._prelude_path = "prelude.pt"
    provider._run_subprocess_benchmark_job(
        len, warmup=1, rep=50, l2_flush_mode="kernel"
    )
    assert [job.prelude_path for job in jobs] == [None, "prelude.pt"]
    # and the search's regime behind it
    assert [job.prelude_regime for job in jobs] == ["flush", "flush"]
    provider.settings = Settings(autotune_prelude_regime="cycle")
    provider._run_subprocess_benchmark_job(len, warmup=1, rep=50)
    assert jobs[-1].prelude_regime == "cycle"
    # Its finalists share the prelude's tensors: no private copies.
    provider._benchmark_prelude = BenchmarkPrelude((PreludeStep(len, ((),)),), ())
    provider._private_argument_copies_disabled = False
    assert not provider.private_argument_copies_affordable(4)


def test_a_search_behind_a_prelude_reads_in_the_worker(
    kernels: types.ModuleType,
) -> None:
    prelude = BenchmarkPrelude((PreludeStep(len, ((),)),), ())
    search = object.__new__(PopulationBasedSearch)
    search._input_bank_count = 1
    assert search._benchmark_prelude is None
    search._benchmark_prelude = prelude
    assert search._final_rebenchmark_use_isolated()
    # It runs inside the block it was made in, on the built-in provider:
    # the provider it makes there is the one that carries the prelude.
    search._prepared = False
    search._benchmark_provider_cls = LocalBenchmarkProvider
    with pytest.raises(exc.InvalidAPIUsage, match="block it was made in"):
        search._prepare()
    search._benchmark_provider_cls = object
    with (
        timed_behind(prelude),
        pytest.raises(exc.InvalidAPIUsage, match="built-in benchmark provider"),
    ):
        search._prepare()
    # (and a search made outside any block does not run inside one)
    outside = object.__new__(PopulationBasedSearch)
    outside._prepared = False
    with (
        timed_behind(prelude),
        pytest.raises(exc.InvalidAPIUsage, match="block it was made in"),
    ):
        outside._prepare()
    # Its members are never timed by this process's mirrored sweeps.
    search.benchmark_provider = SimpleNamespace()
    search.settings = Settings()
    with pytest.raises(exc.AutotuneError, match="behind a benchmark prelude"):
        search.mirrored_rebenchmark([object(), object()], desc="refinement")

    def policy(
        prelude: BenchmarkPrelude | None, regime: str = "flush"
    ) -> tuple[str, bool]:
        stand_in = SimpleNamespace(
            settings=Settings(
                autotune_prelude_regime=regime, autotune_accuracy_check=True
            ),
            _benchmark_provider_cls=LocalBenchmarkProvider,
            _benchmark_prelude=prelude,
            _search_policy_cacheable=True,
        )
        key = _search_policy_hash(stand_in, cute_flash_search_enabled=False)
        return key, stand_in._search_policy_cacheable

    # A search without a prelude uses the checked one-bank key.
    # One behind a prelude whose function has no source to
    # name it by (a builtin) gets a key of its own each time and stays out
    # of the automatic cache.
    checked = _hash_search_policy(
        b"helion.accuracy.default.v1\0" + _hash_search_policy(b"").encode()
    )
    assert policy(None) == (checked, True)
    assert policy(prelude)[0] != policy(None)[0]
    assert policy(prelude)[0] != policy(prelude)[0]
    assert not policy(prelude)[1]
    # Behind a step with a source, the key names the step's code and the
    # layout of the arguments, which buffers they share included: the same
    # work, with other tensors of the same layout, finds the same key and
    # stays in the cache; other work, or other layouts, another key.
    x, y = torch.ones(4, 3), torch.ones(4, 3)

    def behind(step_fn: object, *step_args: object, timed: tuple = ()) -> str:
        key, cacheable = policy(
            BenchmarkPrelude((PreludeStep(step_fn, step_args),), timed)
        )
        assert cacheable
        return key

    key = behind(kernels.scale, x, 2.0, timed=(PreludeOutput(0, 0, (4, 3), (3, 1), 0),))
    assert key not in (policy(None)[0], policy(prelude)[0])
    # The cycle regime's winners have keys of their own behind the same
    # work; a search without a prelude keeps its key in either regime.
    cycle_key, cacheable = policy(
        BenchmarkPrelude(
            (PreludeStep(kernels.scale, (x, 2.0)),),
            (PreludeOutput(0, 0, (4, 3), (3, 1), 0),),
        ),
        "cycle",
    )
    assert cacheable and cycle_key != key
    assert policy(None, "cycle") == policy(None)
    assert key == behind(
        kernels.scale,
        torch.zeros(4, 3),
        2.0,
        timed=(PreludeOutput(0, 0, (4, 3), (3, 1), 0),),
    )
    assert key != behind(
        kernels.pair, x, timed=(PreludeOutput(0, 0, (4, 3), (3, 1), 0),)
    )
    assert key != behind(
        kernels.scale, x.t(), 2.0, timed=(PreludeOutput(0, 0, (4, 3), (3, 1), 0),)
    )
    assert behind(kernels.total, x, y, timed=(x,)) != behind(
        kernels.total, x, x, timed=(x,)
    )
    # Another function of the same module with the same layouts is other
    # work, and so is an equal view of the output at another offset.
    assert key != behind(
        kernels.fill, x, 2.0, timed=(PreludeOutput(0, 0, (4, 3), (3, 1), 0),)
    )
    assert key != behind(
        kernels.scale, x, 2.0, timed=(PreludeOutput(0, 0, (4, 3), (3, 1), 3),)
    )
    # A callback, or any argument but a tensor or a plain value, gives the
    # work no identity (two callbacks would share their type's name): such a
    # prelude stays out of the automatic cache.
    assert not policy(BenchmarkPrelude((PreludeStep(kernels.scale, (x, len)),), ()))[1]
    assert behind(kernels.scale, x, torch.float32, timed=(x,)) != behind(
        kernels.scale, x, torch.bfloat16, timed=(x,)
    )


@pytest.mark.parametrize("l2_flush_mode", ["call", "replay"])
def test_a_call_of_several_kernels_runs_eagerly_on_the_event_timers(
    event_timer: list[str], monkeypatch: pytest.MonkeyPatch, l2_flush_mode: str
) -> None:
    """The event timers read a graph replay on another scale than the eager
    calls of a candidate's rivals (a short replay batched with its launch
    latency subtracted; the ``replay`` regime's burst unflushed), so a call
    that launches several kernels is replayed only for the trace and
    ``kernel`` windows; elsewhere it runs eagerly, as its rivals do."""
    replays: list[object] = []

    def replay_of(fn: object) -> object:
        replays.append(fn)
        return lambda: None

    monkeypatch.setattr(benchmarking, "_cudagraph_unavailable_reason", lambda: None)
    monkeypatch.setattr(benchmarking, "_make_cudagraph_replay", replay_of)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    def host() -> None:
        event_timer.append("call")

    host._helion_cute_launches = 2  # pyrefly: ignore
    benchmarking.do_bench(
        host, fixed_repetitions=1, pre_warmed=True, l2_flush_mode=l2_flush_mode
    )
    assert replays == []
    assert "call" in event_timer
