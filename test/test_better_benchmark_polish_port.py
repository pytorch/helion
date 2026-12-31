"""The cache-hint polish on a port of the harness
(``benchmarks/cute/better_benchmark/polish.py``: ``PortBench``,
``output_check``, ``polished``), its step in ``autotune.py`` and its section
of the report."""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import itertools
import json
import sys
from typing import TYPE_CHECKING
from typing import Any

from benchmarks.cute.better_benchmark import common
from benchmarks.cute.better_benchmark import polish
from benchmarks.cute.better_benchmark import report
import pytest
import torch

import helion
from helion._compiler.cute.autotune.search_surface import cute_store_policy_choices
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import codegen_skip_reason
from helion.autotuner.cold_windows import Window
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path
    import types

pytestmark = pytest.mark.cpu_only

LOAD, STORE = polish.LOAD_KEY, polish.STORE_KEY
STANDARD, SWEPT = polish.STANDARD, polish.SWEPT


def _tensors_of(value: object) -> list[object]:
    """Stands in for ``common.flatten_outputs``, which needs the
    better-benchmark checkout: the calls below return a tensor or a tuple."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


# -- readings ------------------------------------------------------------------


def windows(*medians: float, step: float = 0.5) -> list[Window]:
    """Windows with these medians, whose clock showed steps of ``step``."""
    return [Window(us, (us - step, us, us + step), step) for us in medians]


def test_a_reading_is_the_medians_of_two_captures_windows() -> None:
    reading = polish._reading(windows(80.0, 82.0, 81.0, 83.0), windows(78.0, 76.0))
    assert (reading.incumbent_us, reading.candidate_us) == (81.5, 77.0)
    assert reading.gain == 1 - 77.0 / 81.5
    # the smallest step the clock showed in a window of either side, over
    # the incumbent's time
    assert reading.resolution == 0.5 / 81.5
    assert polish._reading(windows(80.0, step=2.0), windows(79.0)).resolution == (
        0.5 / 80.0
    )
    # (the clock's step, not the samples': these lie 1e-5 us apart)
    noisy = [Window(80.0, (80.0, 80.00001), 0.25)]
    assert polish._reading(noisy, windows(79.0, step=2.0)).resolution == 0.25 / 80.0
    # windows whose clock showed no step resolve nothing
    assert (
        polish._reading(windows(80.0, step=0.0), windows(79.0, step=0.0)).resolution
        == 0.0
    )
    # windows that are no times are no reading
    with pytest.raises(polish.ReadingError, match="not a reading: -1.0 us"):
        polish._reading(windows(-1.0), windows(79.0))


class FakeTimer:
    """Stands in for ``ColdWindows``: a capture is its number, and a reading
    gives the first capture windows of 80 us and the second of 76."""

    def __init__(self) -> None:
        self.captured: list[object] = []
        self.read: list[tuple[int, int]] = []
        self.fails = False

    def capture(self, fn: Callable[[], object]) -> int:
        self.captured.append(fn)
        return len(self.captured)

    def reading(self, first: int, second: int) -> tuple[list[Window], list[Window]]:
        if self.fails:
            raise RuntimeError("CUDA error: an illegal memory access\nwas encountered")
        self.read.append((first, second))
        return windows(80.0, 80.0), windows(76.0, 76.0)


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> polish.PortBench:
    """A ``PortBench`` without a GPU: no inputs, and fake timers."""
    monkeypatch.setattr(common, "make_inputs", lambda *args, **kwargs: ["inputs"])
    kernels = {"k": {"decorator": "@helion.kernel()", "config": "{}"}}
    made = polish.PortBench("r", "s", "cute", kernels)
    made.timers = {STANDARD: FakeTimer(), SWEPT: FakeTimer()}  # type: ignore[dict-item]
    return made


def fake_port() -> polish._Port:
    return polish._Port(argparse.Namespace(forward=lambda inputs: inputs), {})  # type: ignore[arg-type]


def test_a_port_keeps_one_capture_per_regime_and_fresh_readings_take_new_ones(
    bench: polish.PortBench,
) -> None:
    incumbent, candidate = fake_port(), fake_port()
    timer = bench.timers[STANDARD]
    assert isinstance(timer, FakeTimer)
    # the incumbent leads: its capture first, its windows the 80 us ones
    first = bench.reading(STANDARD, incumbent, candidate, lead="incumbent", fresh=False)
    assert (first.incumbent_us, first.candidate_us) == (80.0, 76.0)
    assert timer.read == [(1, 2)] and len(timer.captured) == 2
    # the same captures again
    bench.reading(STANDARD, incumbent, candidate, lead="incumbent", fresh=False)
    assert timer.read[-1] == (1, 2) and len(timer.captured) == 2
    # fresh: two new captures, which the ports do not keep; the candidate
    # leads, and the windows of the first capture read are its own
    second = bench.reading(STANDARD, incumbent, candidate, lead="candidate", fresh=True)
    assert timer.read[-1] == (4, 3) and len(timer.captured) == 4
    assert (second.incumbent_us, second.candidate_us) == (76.0, 80.0)
    assert incumbent.captures == {STANDARD: 1} and candidate.captures == {STANDARD: 2}
    # a port against itself: its standing capture and a new one
    itself = bench.self_reading(STANDARD, incumbent)
    assert timer.read[-1] == (1, 5) and itself.incumbent_us == 80.0
    # the other regime has captures of its own
    swept = bench.timers[SWEPT]
    assert isinstance(swept, FakeTimer)
    bench.reading(SWEPT, incumbent, candidate, lead="incumbent", fresh=False)
    assert swept.read == [(1, 2)] and len(timer.captured) == 5
    assert incumbent.captures == {STANDARD: 1, SWEPT: 1}
    # a captured call runs the port on the bench's one set of inputs
    assert timer.captured[0]() == ["inputs"]


def test_a_replay_that_fails_is_a_reading_that_could_not_be_taken(
    bench: polish.PortBench,
) -> None:
    timer = bench.timers[STANDARD]
    assert isinstance(timer, FakeTimer)
    timer.fails = True
    with pytest.raises(
        polish.ReadingError,
        match="^RuntimeError: CUDA error: an illegal memory access$",
    ):
        bench.reading(STANDARD, fake_port(), fake_port(), lead="incumbent", fresh=False)


def test_the_samples_and_the_output_check_are_made_when_first_needed(
    bench: polish.PortBench,
) -> None:
    """A port that turns out to have no two kernels with a move is built and
    bound, and costs no more: the samples are sized at the first reading and
    the searched port's outputs are taken at the first output check."""
    searched, candidate = fake_port(), fake_port()
    bench.searched_port = searched
    timers = bench.timers
    bench.timers = {}
    started: list[polish._Port] = []

    def start(port: polish._Port) -> None:
        started.append(port)
        bench.timers = timers

    bench.start = start  # type: ignore[method-assign]
    made: list[object] = []

    def make(module: object) -> Callable[[object], dict[str, Any]]:
        made.append(module)
        return lambda moved: {"checked": moved is candidate.module}

    bench.make_output_check = make  # type: ignore[assignment]
    assert started == [] and made == []
    # the first reading sizes the samples on the searched port, once
    bench.reading(STANDARD, searched, candidate, lead="incumbent", fresh=False)
    bench.self_reading(SWEPT, searched)
    assert started == [searched]
    # the first check takes the searched port's outputs, once
    assert bench.check(searched, candidate) == {"checked": True}
    assert bench.check(searched, candidate) == {"checked": True}
    assert made == [searched.module]


def test_a_config_that_does_not_build_is_its_moves_error_and_a_broken_harness_is_not(
    bench: polish.PortBench, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*args: object, **kwargs: object) -> object:
        raise RuntimeError("the kernel refuses the config\nTraceback ...")

    # what a config's build raises is that config's
    monkeypatch.setattr(common, "load_port", refused)
    with pytest.raises(
        polish.BuildError, match="^RuntimeError: the kernel refuses the config$"
    ):
        bench.build({"k": {}})

    # a decorator that cannot be written is not: the polish ends as an error
    def unwritable(name: str, config: object) -> str:
        raise TypeError("format_kernel_decorator() takes 2 arguments")

    monkeypatch.setattr(bench, "decorator", unwritable)
    with pytest.raises(TypeError, match="takes 2 arguments"):
        bench.build({"k": {"block_sizes": [8]}})


def test_a_port_that_is_still_held_is_not_built_a_second_time(
    bench: polish.PortBench, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[dict[str, str]] = []

    def load_port(repro_id: str, backend: str, pinned: dict[str, str]) -> object:
        loaded.append(dict(pinned))
        return argparse.Namespace(k=object(), forward=lambda inputs: inputs)

    monkeypatch.setattr(common, "load_port", load_port)
    monkeypatch.setattr(common, "port_kernels", lambda module: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        bench, "decorator", lambda name, config: f"@pinned({sorted(config.items())})"
    )
    searched = bench.build({"k": {}})
    assert bench.searched_port is searched and len(loaded) == 1
    # the rule's own build of the searched picks is that port: its first
    # incumbent is the port the samples are sized on
    assert bench.build({"k": {}}) is searched and len(loaded) == 1
    moved = bench.build({"k": {"block_sizes": [8]}})
    assert moved is not searched and len(loaded) == 2
    assert moved.module.k is not searched.module.k
    # held (an incumbent), it is the same port, with its captures
    moved.captures[STANDARD] = bench._forward(moved)  # type: ignore[assignment]
    assert bench.build({"k": {"block_sizes": [8]}}) is moved and len(loaded) == 2
    # dropped (a candidate the rule rejected), it is gone with the collection
    # a build starts with, though its capture still refers to it: the port
    # is put together again, around the kernel the bench kept, and has no
    # capture
    kernel = moved.module.k
    del moved
    again = bench.build({"k": {"block_sizes": [8]}})
    assert len(loaded) == 3 and again.captures == {} and again.module.k is kernel


# -- the output check ----------------------------------------------------------


class FakeOutputs:
    """Ports whose ``forward`` returns given outputs, as ``output_check``
    asks for them: on fresh inputs, on memory filled with a byte."""

    def __init__(self) -> None:
        self.outputs: dict[str, Callable[[int], Any]] = {}
        self.calls: list[tuple[str, int | None]] = []

    def port(self, name: str, outputs: Callable[[int], Any]) -> types.ModuleType:
        self.outputs[name] = outputs
        return argparse.Namespace(name=name)  # type: ignore[return-value]

    def forward(self, port: types.ModuleType, byte: int | None) -> Any:
        self.calls.append((port.name, byte))
        count = sum(call[0] == port.name for call in self.calls)
        return self.outputs[port.name](count)


@pytest.fixture
def outputs(monkeypatch: pytest.MonkeyPatch) -> FakeOutputs:
    monkeypatch.setattr(common, "flatten_outputs", _tensors_of)
    return FakeOutputs()


def test_two_outputs_differ_where_a_bit_does() -> None:
    values = torch.tensor([0.0, 1.5, -2.0, float("nan")])
    assert polish._differing(values, values.clone()) == 0
    # a signed zero: the same value, another bit
    negated = values.clone()
    negated[0] = -0.0
    assert bool(negated[0] == values[0]) and polish._differing(values, negated) == 1
    # a NaN is a NaN of the same bits only
    payload = values.clone()
    payload.view(torch.int32)[3] += 1
    assert bool(torch.isnan(payload[3])) and polish._differing(values, payload) == 1
    # the last bit of one element
    off = values.clone()
    off.view(torch.int32)[1] += 1
    assert polish._differing(values, off) == 1
    # a complex element differs when either part does, also beside a NaN
    z = torch.tensor([complex(float("nan"), 1.0), complex(2.0, -0.0)])
    other = torch.tensor([complex(float("nan"), 2.0), complex(2.0, 0.0)])
    assert polish._differing(z, z.clone()) == 0 and polish._differing(z, other) == 2
    # a conjugate view against its resolved copy: the same bits
    conjugated = torch.tensor([1 + 2j]).conj()
    assert polish._differing(conjugated, conjugated.resolve_conj()) == 0
    # one-byte floats: 0x00 is 0.0 and 0x80 is -0.0 in both formats
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        small = torch.tensor([0, 56, 200], dtype=torch.uint8).view(dtype)
        assert polish._differing(small, small.clone()) == 0
        signed = torch.tensor([128, 56, 200], dtype=torch.uint8).view(dtype)
        assert polish._differing(small, signed) == 1
    # halves and doubles, integers and booleans, and views that are not
    # contiguous
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        typed = torch.tensor([0.0, 1.0], dtype=dtype)
        assert polish._differing(typed, typed.clone()) == 0
        assert polish._differing(typed, torch.tensor([-0.0, 1.0], dtype=dtype)) == 1
    counts = torch.arange(6).reshape(2, 3)
    assert polish._differing(counts.t(), counts.t().clone()) == 0
    assert polish._differing(counts, counts + (counts == 4)) == 1
    grid = torch.arange(6.0).reshape(2, 3)
    assert polish._differing(grid.t(), grid.t().contiguous()) == 0
    assert polish._differing(counts > 2, counts > 3) == 1
    # another shape or dtype: every element
    assert polish._differing(values, values[:2]) == 4
    assert polish._differing(values, values.double()) == 4


def test_a_moved_port_must_repeat_the_outputs_the_searched_port_repeats(
    outputs: FakeOutputs,
) -> None:
    values = torch.arange(8.0)
    indices = torch.arange(8)
    # the second output comes out of an unordered accumulation: its last
    # bits differ from call to call
    searched = outputs.port(
        "searched", lambda count: (values.clone(), values + 1e-6 * count, indices)
    )
    noted: list[Any] = []

    def pick_check(actual: Any) -> dict[str, Any]:
        noted.append(actual)
        return {"eager_allclose_warning": "output 1: drift"}

    check = polish.output_check(outputs.forward, searched, pick_check)
    assert outputs.calls == [("searched", None)] * 2
    same = outputs.port(
        "same", lambda count: (values.clone(), values + 3e-6, indices.clone())
    )
    assert check(same) == {
        "bit_equal": [0, 2],
        "checked": [1],
        "written": True,
        "eager_allclose_warning": "output 1: drift",
    }
    # the output that does not repeat went to the pick's check
    assert len(noted) == 1 and outputs.calls[-1] == ("same", None)
    # one element of a repeated output differs
    off = values.clone()
    off[3] += 1e-6
    moved = outputs.port("moved", lambda count: (off, values, indices))
    with pytest.raises(polish.OutputCheckError) as failed:
        check(moved)
    assert str(failed.value) == (
        "output 0 differs from the searched picks' in 1 of 8 elements"
    )
    assert failed.value.details == {
        "check": "bit equality",
        "output": 0,
        "elements": 1,
        "of": 8,
    }
    assert len(noted) == 1
    # a signed zero is the same value and another bit
    signed = values.clone()
    signed[0] = -0.0
    port = outputs.port("signed", lambda count: (signed, values, indices))
    with pytest.raises(
        polish.OutputCheckError, match="output 0 differs .* in 1 of 8 elements"
    ):
        check(port)
    # another shape, another dtype, another count of outputs
    for wrong, text in [
        ((values[:4], values, indices), "output 0 differs .* in 8 of 8 elements"),
        ((values, values, indices.float()), "output 2 differs .* in 8 of 8 elements"),
        ((values, values), "2 outputs, the searched picks have 3"),
    ]:
        port = outputs.port("wrong", lambda count, wrong=wrong: wrong)
        with pytest.raises(polish.OutputCheckError, match=text):
            check(port)
    # NaNs in the same places are the same output
    nans = values.clone()
    nans[2] = float("nan")
    repeating = outputs.port("nans", lambda count: nans.clone())
    assert polish.output_check(outputs.forward, repeating, pick_check)(repeating) == {
        "bit_equal": [0],
        "checked": [],
        "written": True,
    }


def test_the_picks_check_and_the_written_check_fail_a_moved_port(
    outputs: FakeOutputs,
) -> None:
    values = torch.arange(8.0)
    drifting = outputs.port("searched", lambda count: values + 1e-6 * count)

    def refuses(actual: Any) -> dict[str, Any]:
        raise common.ExactMismatch("output 0: 3 of 8 elements differ")

    check = polish.output_check(outputs.forward, drifting, refuses)
    with pytest.raises(polish.OutputCheckError) as failed:
        check(drifting)
    assert str(failed.value) == "output 0: 3 of 8 elements differ"
    assert failed.value.details == {"check": "the pick's"}
    # An element that follows the fill of the memory it was allocated in
    # was never written: the second call, on the other fill, shows it.
    first, second = values.clone(), values.clone()
    first.view(torch.uint8)[:4] = common.POISON_BYTE
    second.view(torch.uint8)[:4] = common.POISON_RECHECK_BYTE
    filled = iter([values, values, first, second])
    unwritten = outputs.port("unwritten", lambda count: next(filled))
    check = polish.output_check(outputs.forward, unwritten, refuses)
    with pytest.raises(polish.OutputCheckError) as failed:
        check(unwritten)
    assert "1 of 8 elements were never written" in str(failed.value)
    assert failed.value.details == {"check": "written"}
    assert outputs.calls[-2:] == [
        ("unwritten", None),
        ("unwritten", common.POISON_RECHECK_BYTE),
    ]


# -- decorators ----------------------------------------------------------------


@skipUnlessBackends(["cute"])
@skipIfRefEagerMark("ref eager mode binds no config spec")
def test_a_moved_config_is_pinned_by_the_decorator_its_kernel_formats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if reason := codegen_skip_reason(_get_backend()):
        pytest.skip(reason)

    @helion.kernel(static_shapes=True)
    def scale(x: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
        return out

    monkeypatch.setattr(common, "make_inputs", lambda *args, **kwargs: [])
    with cpu_render_target():
        bound = scale.bind((torch.zeros(2048, 1024),))
        spec = bound.config_spec
        pick = spec.normalized_config(
            {
                **spec.autotune_reference_config().config,
                "cute_vector_widths": [4, 4],
            }
        )
        searched = bound.format_kernel_decorator(pick, bound.settings)
        record = {"decorator": searched, "config": pick.to_json()}
        made = polish.PortBench("r", "s", "cute", {"scale": record})
        made.bounds = {"scale": bound}
        config = made.searched["scale"]
        assert config == json.loads(pick.to_json()) and config[LOAD] == [""]
        # the searched config: the record's decorator, to the letter
        assert made.decorator("scale", dict(config)) == searched
        namespace = {"helion": helion, "torch": torch}

        def pinned(moved: dict[str, Any]) -> dict[str, Any]:
            """The config a moved config's decorator names, normalized as
            the kernel it makes normalizes it."""
            decorator = made.decorator("scale", moved)
            assert decorator.startswith("@helion.kernel(") and decorator != searched
            kernel = eval(decorator[1:], namespace)(scale.fn)
            rebound = kernel.bind((torch.zeros(2048, 1024),))
            from_dict = next(
                node
                for node in ast.walk(ast.parse(decorator[1:], mode="eval"))
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_dict"
            )
            named = ast.literal_eval(from_dict.args[0])
            return dict(rebound.config_spec.normalized_config(named).config)

        stored = pinned({**config, STORE: "streaming"})
        assert stored[STORE] == "streaming" and stored[LOAD] == [""]
        # A load policy on a packet load needs the hinted load forms, which
        # the search opens for a config with a policy: so does the decorator.
        hinted = pinned({**config, LOAD: ["l2_last"]})
        assert hinted[LOAD] == ["l2_last"] and hinted[STORE] == "default"
        forms = {
            key: value
            for key, value in hinted.items()
            if key.endswith("_hints") and value
        }
        assert forms and not any(
            value for key, value in config.items() if key.endswith("_hints")
        )
        code = bound.to_code(spec.normalized_config(hinted), output_origin_lines=False)
        plain = bound.to_code(pick, output_origin_lines=False)
        assert code != plain


# -- the step ------------------------------------------------------------------


def test_an_autotune_ends_with_the_polish_on_cute_in_the_port_regime() -> None:
    assert common.polishes("cute", "port", False)
    assert not common.polishes("cute", "port", True)
    assert not common.polishes("cute", "alone", False)
    assert not common.polishes("triton", "port", False)
    assert not common.polishes("triton", "alone", False)
    # no regime named: the backend's default
    assert common.polishes("cute", None, False)
    assert not common.polishes("cute", None, True)
    assert not common.polishes("triton", None, False)


def _samples(
    busy_s: float = 0.0, watched_s: float = 200.0, max_gap_s: float = 1.0
) -> dict[str, Any]:
    """The activity samples of a job, or of a polish: ``eve:7`` computed at
    100% SM for ``busy_s`` of the ``watched_s``."""
    process = {"max_sm": 100, "active_s": busy_s, "busy_s": busy_s}
    return {
        "interval_s": 1.0,
        "samples": int(watched_s),
        "unknown_samples": 0,
        "watched_s": watched_s,
        "max_gap_s": max_gap_s,
        "processes": {"eve:7": process} if busy_s else {},
    }


# What the entry of a discarded polish says (``polish.sampled_for_foreign_work``).
DISCARDED = "the polish's own activity samples: contaminated: eve:7 (100% SM, 25.0 s)"


def _kernel(name: str, version: int) -> dict[str, str]:
    """A kernel's entry of an autotune record."""
    return {
        "decorator": f"@helion.kernel(config={name!r}, version={version})",
        "config": json.dumps({"version": version}),
        "code_nosrc_sha256": f"{name}{version}",
    }


def _record(kernels: dict[str, dict[str, str]], **fields: Any) -> dict[str, Any]:
    return {
        "repro": "r",
        "shape": "s",
        "backend": "cute",
        "status": "ok",
        "kernels": kernels,
        "pin_roundtrip": dict.fromkeys(kernels, True),
        **fields,
    }


def test_a_polish_that_dies_leaves_the_searches_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_inputs(*args: object, **kwargs: object) -> list[object]:
        raise FileNotFoundError("no repro r")

    monkeypatch.setattr(common, "make_inputs", no_inputs)
    monkeypatch.setattr(common, "gpu_info", lambda: {"index": 0})
    record = _record({"j": _kernel("j", 1), "k": _kernel("k", 1)})
    out = polish.polished(
        record, expected=None, rtol=2e-2, atol=2e-2, stochastic=set(), inductor=None
    )
    log = out.pop("polish")
    # the record is the searches', and the polish says what it died of
    assert out == record and "polish" not in record
    assert log["status"] == "error" and log["gpu"] == {"index": 0}
    assert log["error"].rstrip().endswith("FileNotFoundError: no repro r")
    assert log["wall_s"] >= 0.0
    # it sampled its stretch for foreign work up to there (no sample of
    # this one could read a GPU)
    activity = log["foreign_gpu_activity"]
    assert activity["unknown_samples"] == activity["samples"] >= 1


def test_a_port_with_one_kernel_is_not_eligible_and_builds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*args: object, **kwargs: object) -> object:
        raise AssertionError("nothing is built for a port that is not eligible")

    monkeypatch.setattr(common, "make_inputs", never)
    monkeypatch.setattr(common, "gpu_info", never)
    record = _record({"k": _kernel("k", 1)})
    out = polish.polished(
        record, expected=None, rtol=2e-2, atol=2e-2, stochastic=set(), inductor=None
    )
    log = out.pop("polish")
    assert out == record and log["status"] == "not eligible"
    assert log["reason"].startswith(
        "1 kernel(s); the polish takes ports with at least 2"
    )
    assert log["wall_s"] >= 0.0 and "error" not in log


class StubStep:
    """The step without a GPU: a ``PortBench`` that builds nothing, a rule
    that decides what it is told to, and the harness's checks of a rebuilt
    port as recorders."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # what the rule returns: the kernels it moved (to version 2), and
        # its status
        self.moves: list[str] = []
        self.status = "polished"
        # what the rebuilt polished port's round trip and check say
        self.roundtrip_fails: list[str] = []
        self.check_error: Exception | None = None
        self.benches: list[Any] = []
        self.rebuilt: list[dict[str, str]] = []
        # what ran while the polish's own activity sampling was on, and
        # what its samples say (nothing else computed, unless a test says
        # otherwise; None: made without the sampling)
        self.watched: list[str] = []
        self.watching = False
        self.activity: dict[str, Any] | None = _samples()
        step = self

        @contextlib.contextmanager
        def watch(log: dict[str, Any]) -> Iterator[None]:
            step.watching = True
            try:
                yield
            finally:
                step.watching = False
                log["foreign_gpu_activity"] = copy.deepcopy(step.activity)

        def saw(what: str) -> None:
            if step.watching:
                step.watched.append(what)

        class Bench:
            def __init__(
                self, repro_id: str, shape: str, backend: str, kernels: Any
            ) -> None:
                self.kernels = kernels
                self.searched = {
                    name: json.loads(kernel["config"])
                    for name, kernel in kernels.items()
                }
                self.bounds = {
                    name: argparse.Namespace(_config=config)
                    for name, config in self.searched.items()
                }
                self.calls = 7
                self.make_output_check = None
                self.built: list[Any] = []
                step.benches.append(self)

            def build(self, configs: Any) -> Any:
                saw("build")
                self.built.append(copy.deepcopy(configs))
                return argparse.Namespace(module=argparse.Namespace(configs=configs))

        def rule(hints: Any, configs: Any, bench: Any, **options: Any) -> Any:
            saw("rule")
            moved = {name: dict(config) for name, config in configs.items()}
            for name in step.moves:
                moved[name] = {"version": 2}
            log = {
                "status": step.status,
                "accepted": [
                    {"move": f"{name}: loads -> first"} for name in step.moves
                ],
                "wall_s": 1.0,
            }
            return (moved if step.status == "polished" else dict(configs)), log

        def rebuilt_kernels(module: Any) -> dict[str, dict[str, str]]:
            # (a kernel bound again formats its decorator anew: not
            # necessarily the text its record holds)
            return {
                name: _kernel(name, config["version"])
                | {"decorator": f"@rebuilt({name!r}, {config['version']})"}
                for name, config in module.configs.items()
            }

        def round_trip(module: Any, kernels: Any) -> dict[str, bool]:
            # (the searched picks rebuild to their code; a port rebuilt from
            # recorded decorators, ``load_port``'s, may not)
            rebuilt = hasattr(module, "pinned")
            return {
                name: not (rebuilt and name in step.roundtrip_fails) for name in kernels
            }

        def load_port(repro_id: str, backend: str, pinned: Any = None) -> Any:
            saw("round trip")
            step.rebuilt.append(dict(pinned))
            return argparse.Namespace(pinned=pinned)

        def notes(actual: Any, expected: Any, **judged: Any) -> dict[str, Any]:
            if step.check_error is not None:
                raise step.check_error
            return {"eager_allclose_warning": "output 0: drift"}

        monkeypatch.setattr(polish, "PortBench", Bench)
        monkeypatch.setattr(polish, "polish", rule)
        monkeypatch.setattr(polish, "launch_order", lambda module, inputs: ["a", "b"])
        monkeypatch.setattr(
            polish, "bound_hints", lambda name, bound, pick: polish.KernelHints(name)
        )
        monkeypatch.setattr(common, "gpu_info", lambda: {"index": 0})
        monkeypatch.setattr(common, "watch_foreign_gpu_activity", watch)
        monkeypatch.setattr(common, "make_inputs", lambda *args, **kwargs: [])
        monkeypatch.setattr(common, "pin_roundtrip", round_trip)
        monkeypatch.setattr(common, "bound_kernel_records", rebuilt_kernels)
        monkeypatch.setattr(common, "load_port", load_port)
        monkeypatch.setattr(
            common, "forward_on_poisoned_memory", lambda port, *args: "outputs"
        )
        monkeypatch.setattr(common, "check_written", lambda outputs, rerun: None)
        monkeypatch.setattr(common, "pick_check_notes", notes)

    def polished(self, record: dict[str, Any]) -> dict[str, Any]:
        return polish.polished(
            record, expected=None, rtol=2e-2, atol=2e-2, stochastic=set(), inductor=None
        )


@pytest.fixture
def step(monkeypatch: pytest.MonkeyPatch) -> StubStep:
    return StubStep(monkeypatch)


def test_a_polished_record_holds_the_moved_kernels_and_the_searches_others(
    step: StubStep,
) -> None:
    searched = {"a": _kernel("a", 1), "b": _kernel("b", 1)}
    record = _record(searched)
    step.moves = ["a"]
    out = step.polished(record)
    log = out["polish"]
    assert log["status"] == "polished" and log["order"] == ["a", "b"]
    assert log["gpu"] == {"index": 0} and log["calls"] == 7
    # the moved kernel's entry is the rebuilt polished one; the other is the
    # searches' own, not the rebuilt copy of it
    assert out["kernels"] == {
        "a": _kernel("a", 2) | {"decorator": "@rebuilt('a', 2)"},
        "b": searched["b"],
    }
    assert log["searched_kernels"] == {"a": searched["a"]}
    # the port that was rebuilt and checked as a pick is, is the one the
    # record holds: the moved kernel's polished decorator beside the
    # searches' decorator of the other (not the one it formats when bound
    # again), with its round trip and what the check noted
    assert step.rebuilt == [{"a": "@rebuilt('a', 2)", "b": searched["b"]["decorator"]}]
    assert out["pin_roundtrip"] == {"a": True, "b": True}
    assert log["final_check"] == {"eager_allclose_warning": "output 0: drift"}
    assert record == _record(searched) and "replaces" not in log
    # a polish that accepted nothing leaves the record the searches'
    step.status, step.moves = "unchanged", []
    out = step.polished(record)
    assert out["polish"]["status"] == "unchanged" and out["kernels"] == searched
    assert "searched_kernels" not in out["polish"] and len(step.rebuilt) == 1


# A polished port that does not pass a pick's checks is not recorded: the
# searches' picks stand, and the entry says what failed.
@pytest.mark.parametrize(
    ("failure", "text"),
    [
        ("round trip", "the polished decorators generate different code: {'a': False"),
        ("check", "ExactMismatch: output 0: 3 of 8 elements differ"),
    ],
)
def test_a_polished_port_that_fails_a_picks_checks_leaves_the_searches_picks(
    step: StubStep, failure: str, text: str
) -> None:
    searched = {"a": _kernel("a", 1), "b": _kernel("b", 1)}
    step.moves = ["a"]
    if failure == "check":
        step.check_error = common.ExactMismatch("output 0: 3 of 8 elements differ")
    else:
        step.roundtrip_fails = ["a"]
    out = step.polished(_record(searched))
    log = out["polish"]
    assert log["status"] == "error" and text in log["error"]
    assert out["kernels"] == searched and "searched_kernels" not in log
    assert out["pin_roundtrip"] == {"a": True, "b": True}


def test_a_record_that_was_polished_is_polished_from_its_searches_picks(
    step: StubStep,
) -> None:
    searched = {"a": _kernel("a", 1), "b": _kernel("b", 1)}
    earlier = {
        "status": "polished",
        "accepted": [{"move": "a: loads -> first"}],
        "searched_kernels": {"a": searched["a"]},
    }
    polished = _record({"a": _kernel("a", 2), "b": searched["b"]}, polish=earlier)
    assert polish.searched_record(polished) == _record(searched)
    assert polish.searched_record(_record(searched)) == _record(searched)
    # the second polish starts from the searches' picks and says what it
    # replaces; where it accepts nothing, the record is the searches' again
    step.status = "unchanged"
    out = step.polished(polished)
    assert step.benches[-1].kernels == searched
    assert out["kernels"] == searched and out["polish"]["status"] == "unchanged"
    assert out["polish"]["replaces"] == ["a: loads -> first"]
    # where it moves another kernel, what it keeps as searched is the
    # searches' entry, not the first polish's
    step.status, step.moves = "polished", ["b"]
    out = step.polished(polished)
    assert out["kernels"] == {
        "a": searched["a"],
        "b": _kernel("b", 2) | {"decorator": "@rebuilt('b', 2)"},
    }
    assert out["polish"]["searched_kernels"] == {"b": searched["b"]}
    # an earlier polish that moved nothing is replaced without a word
    unchanged = _record(searched, polish={"status": "unchanged", "accepted": []})
    assert "replaces" not in step.polished(unchanged)["polish"]


def test_the_polish_samples_its_own_stretch_for_foreign_work(step: StubStep) -> None:
    searched = {"a": _kernel("a", 1), "b": _kernel("b", 1)}
    # the searched picks' build, the rule and the polished port's build and
    # round trip all run inside the entry's own sampling, wherever the step
    # runs: at the end of an autotune or in a job of its own
    step.moves = ["a"]
    log = step.polished(_record(searched))["polish"]
    assert log["status"] == "polished"
    assert step.watched == ["build", "rule", "build", "round trip"]
    assert log["foreign_gpu_activity"] == _samples()
    # a polish that fails holds its samples as well
    step.watched.clear()
    step.roundtrip_fails = ["a"]
    log = step.polished(_record(searched))["polish"]
    assert log["status"] == "error" and step.watched[-1] == "round trip"
    assert log["foreign_gpu_activity"] == _samples()
    # a port that is not eligible is not polished, and nothing is sampled
    step.watched.clear()
    log = step.polished(_record({"a": searched["a"]}))["polish"]
    assert log["status"] == "not eligible" and "foreign_gpu_activity" not in log
    assert step.watched == []


def test_a_polish_that_foreign_work_reached_is_discarded(step: StubStep) -> None:
    searched = {"a": _kernel("a", 1), "b": _kernel("b", 1)}
    # A job of 3,000 s that nothing else computed during ...
    record = _record(
        searched, foreign_gpu_activity=_samples(watched_s=3000.0), wall_s=3000.0
    )
    assert common.activity_issue(record) is None
    # ... but for 25 s of another process's work during the 250 s of its
    # polish, which had accepted a move.
    step.moves = ["a"]
    step.activity = _samples(busy_s=25.0, watched_s=250.0)
    out = step.polished(record)
    log = out["polish"]
    # The polish is discarded: the record holds the searches' picks and
    # their round trip, as before the polish.
    assert log["status"] == "discarded" and log["discarded"] == "polished"
    assert out["kernels"] == searched
    # (the record's own round trip, not the polished port's, which reads
    # the same here)
    assert out["pin_roundtrip"] is record["pin_roundtrip"]
    assert "searched_kernels" not in log
    assert polish.searched_record(out) == record
    # The entry says why, and keeps its samples and what the rule accepted.
    assert log["reason"] == DISCARDED
    assert log["foreign_gpu_activity"] == step.activity
    assert [move["move"] for move in log["accepted"]] == ["a: loads -> first"]
    # The record counts as its job's samples say, and is in none of the
    # report's lists of records left out; the report names the port under
    # the polish's own heading.
    for include_unsampled in (False, True):
        assert common.activity_issue(out, include_unsampled) is None
        assert report.activity_list(out, include_unsampled) is None
    found = report.cache_hint_polishes([out])
    assert found["records"] == {"cute": {"discarded": 1}}
    assert found["discarded"] == {"r__s__cute": DISCARDED} and not found["polished"]
    # a job that foreign work spoiled is left out as before, polish or not
    spoiled = step.polished({**record, "foreign_gpu_activity": _samples(busy_s=150.0)})
    assert spoiled["polish"]["status"] == "discarded"
    assert common.activity_issue(spoiled).startswith("contaminated: eve:7")

    # A polish that accepted nothing read its moves under the same work:
    # discarded as well.
    step.status, step.moves = "unchanged", []
    out = step.polished(record)
    assert out["polish"]["status"] == "discarded"
    assert out["polish"]["discarded"] == "unchanged" and out["kernels"] == searched
    # 9 s are under what a polish's seconds allow (10 s): the polish stands.
    step.status, step.moves = "polished", ["a"]
    step.activity = _samples(busy_s=9.0, watched_s=250.0)
    out = step.polished(record)
    assert out["polish"]["status"] == "polished" and "reason" not in out["polish"]
    assert out["kernels"]["a"] != searched["a"]
    assert out["polish"]["searched_kernels"] == {"a": searched["a"]}
    # Samples that do not cover the polish cannot vouch for it either.
    step.activity = _samples(watched_s=250.0, max_gap_s=100.0)
    out = step.polished(record)
    assert out["polish"]["status"] == "discarded" and out["kernels"] == searched
    assert out["polish"]["reason"] == (
        "the polish's own activity samples: 100 s without a sample"
    )
    # Made without the sampling (BB_FOREIGN_ACTIVITY=0), nothing speaks
    # against it.
    step.activity = None
    out = step.polished(record)
    assert out["polish"]["status"] == "polished"
    assert out["polish"]["foreign_gpu_activity"] is None
    # A polish that failed is an error, whatever its samples say: one whose
    # rule ended in an error, and one that died behind it.
    step.activity = _samples(busy_s=25.0, watched_s=250.0)
    step.status, step.moves = "error", []
    out = step.polished(record)
    assert out["polish"]["status"] == "error" and "discarded" not in out["polish"]
    step.status, step.moves, step.roundtrip_fails = "polished", ["a"], ["a"]
    out = step.polished(record)
    assert out["polish"]["status"] == "error" and "discarded" not in out["polish"]
    assert out["kernels"] == searched


@pytest.mark.parametrize(
    ("status", "exit_status"),
    [("polished", None), ("unchanged", None), ("discarded", 1), ("error", 1)],
)
def test_polish_py_writes_the_record_and_exits_by_what_became_of_the_polish(
    status: str,
    exit_status: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    searched = {"a": _kernel("a", 1), "b": _kernel("b", 1)}
    entry = {
        "status": status,
        # what the rule accepted (in a stand-in's entry, whatever its status)
        "accepted": [{"move": "a: loads -> first"}],
        "wall_s": 1.0,
        "reason": "why",
    }

    def polished(record: dict[str, Any], **judged: object) -> dict[str, Any]:
        assert judged["expected"] == "eager's outputs" and judged["budget_s"] == 30.0
        return {**record, "polish": dict(entry)}

    repro = argparse.Namespace(Repro=lambda: lambda *inputs: "eager's outputs")
    monkeypatch.setattr(polish, "polished", polished)
    monkeypatch.setattr(common, "autotune_record", lambda *point: _record(searched))
    monkeypatch.setattr(common, "load_repro_module", lambda repro_id: repro)
    monkeypatch.setattr(common, "make_inputs", lambda *args, **kwargs: [])
    monkeypatch.setattr(common, "stochastic_outputs", lambda *args: set())
    monkeypatch.setattr(common, "inductor_outputs", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    out = tmp_path / "polished" / "r__s__cute.json"
    argv = ["polish.py", "r", "--shape", "s", "--configs-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(out), "--budget-s", "30"])
    if exit_status is None:
        polish.main()
        printed = capsys.readouterr()
    else:
        # (a polish that failed, or that foreign work reached: the record
        # written holds the searches' picks, and the exit status says so)
        with pytest.raises(SystemExit) as exited:
            polish.main()
        assert exited.value.code == exit_status
        printed = capsys.readouterr()
        assert "why\n" in printed.err
    # the line it prints names the moves the record holds: none of those a
    # discarded polish had accepted
    moves = "['a: loads -> first']"
    if status == "discarded":
        moves = f"none (discarded: {moves})"
    assert f"{status} r s: {moves} in 1.0 s -> {out}\n" in printed.out
    written = json.loads(out.read_text())
    assert written["kernels"] == searched and written["polish"]["status"] == status
    assert written["polish"]["from"] == str(
        common.config_record_path(tmp_path, "r", "s", "cute")
    )


def test_a_polish_counts_with_the_activity_of_its_own_stretch() -> None:
    def activity(busy_s: float, watched_s: float = 200.0) -> dict[str, Any]:
        process = {"max_sm": 100, "active_s": busy_s, "busy_s": busy_s}
        return {
            "interval_s": 1.0,
            "samples": int(watched_s),
            "unknown_samples": 0,
            "watched_s": watched_s,
            "max_gap_s": 1.0,
            "processes": {"eve:7": process} if busy_s else {},
        }

    kernels = {"a": _kernel("a", 2), "b": _kernel("b", 1)}
    clean = _record(kernels, foreign_gpu_activity=activity(0.0), wall_s=200.0)
    assert common.activity_issue(clean) is None

    def with_polish(status: str, busy_s: float | None) -> dict[str, Any]:
        log: dict[str, Any] = {"status": status, "wall_s": 200.0}
        if busy_s is not None:
            log["foreign_gpu_activity"] = activity(busy_s)
        return {**clean, "polish": log}

    # another process computed on the GPU while the polish read the moves
    # that the record now holds
    issue = common.activity_issue(with_polish("polished", 150.0))
    assert issue is not None
    assert issue.startswith("its cache-hint polish: contaminated: eve:7")
    assert common.activity_issue(with_polish("polished", 0.0)) is None
    # a polish that moved nothing picked nothing
    assert common.activity_issue(with_polish("unchanged", 150.0)) is None
    assert common.activity_issue(with_polish("unchanged", None)) is None
    # the autotune's own contamination comes first
    both = {**with_polish("polished", 150.0), "foreign_gpu_activity": activity(150.0)}
    assert common.activity_issue(both).startswith("contaminated: eve:7")

    # 25 s of foreign work, all of it during the polish at the end of a
    # 3,000 s autotune: under the share of the job that an autotune record
    # allows (30 s), over what the polish's 250 s allow (10 s). The polish is
    # judged by its own stretch, as the same polish run by itself is.
    job = _record(kernels, foreign_gpu_activity=activity(25.0, 3000.0), wall_s=3000.0)
    assert common.activity_issue(job) is None
    inline = {"status": "polished", "foreign_gpu_activity": activity(25.0, 250.0)}
    issue = common.activity_issue({**job, "polish": inline})
    assert issue is not None
    assert issue.startswith("its cache-hint polish: contaminated: eve:7")
    alone = {**clean, "polish": {**inline, "from": "run/configs/r__s__cute.json"}}
    assert common.activity_issue(alone) == issue
    # 9 s during the polish are under what either allows
    brief = {"status": "polished", "foreign_gpu_activity": activity(9.0, 250.0)}
    assert common.activity_issue({**job, "polish": brief}) is None

    # the report lists such a record among those left out, with the polish
    # as the reason: contaminated, or not sampled throughout
    kind, processes = report.polish_activity(with_polish("polished", 150.0))
    assert kind == "contaminated" and len(processes) == 1
    assert processes[0].startswith("during its cache-hint polish: eve:7 (100% SM")
    gap = with_polish("polished", 0.0)
    gap["polish"]["foreign_gpu_activity"]["max_gap_s"] = 1e4
    uncovered = ("uncovered", ["its cache-hint polish: 10000 s without a sample"])
    assert report.polish_activity(gap) == uncovered
    for standing in (
        with_polish("polished", 0.0),
        with_polish("unchanged", 150.0),
        with_polish("unchanged", None),
        clean,
    ):
        assert report.polish_activity(standing) is None
        assert report.activity_list(standing, False) is None
    assert report.activity_list(with_polish("polished", 150.0), False) == (
        kind,
        processes,
    )
    assert report.activity_list(gap, False) == uncovered

    # a polish made without the sampling (BB_FOREIGN_ACTIVITY=0; an entry
    # that names no samples at all reads the same) makes its record one
    # without activity samples, as a record made so is: left out unless such
    # records are counted, and listed with them, not with the records whose
    # samples miss their jobs
    unsampled = {
        **clean,
        "polish": {"status": "polished", "foreign_gpu_activity": None},
    }
    for made_without in (unsampled, with_polish("polished", None)):
        assert common.activity_issue(made_without) == (
            "its cache-hint polish: no activity samples"
        )
        assert common.activity_issue(made_without, include_unsampled=True) is None
        assert report.polish_activity(made_without) == ("unsampled", [])
        assert report.activity_list(made_without, False) == ("unsampled", [])
        assert report.activity_list(made_without, True) == ("unsampled", [])


def test_the_reports_activity_lists_say_what_is_counted() -> None:
    def activity(busy_s: float = 0.0, max_gap_s: float = 1.0) -> dict[str, Any]:
        process = {"max_sm": 100, "active_s": busy_s, "busy_s": busy_s}
        return {
            "interval_s": 1.0,
            "samples": 200,
            "unknown_samples": 0,
            "watched_s": 200.0,
            "max_gap_s": max_gap_s,
            "processes": {"eve:7": process} if busy_s else {},
        }

    # what a job's samples, and a polish's, can say
    samples: dict[str, dict[str, Any]] = {
        "clean": {"foreign_gpu_activity": activity()},
        "contaminated": {"foreign_gpu_activity": activity(busy_s=150.0)},
        "unsampled": {"foreign_gpu_activity": None},
        "uncovered": {"foreign_gpu_activity": activity(max_gap_s=1e4)},
    }
    polishes: dict[str, dict[str, Any] | None] = {
        "none": None,
        "moved nothing": {"status": "unchanged", **samples["contaminated"]},
        **{name: {"status": "polished", **said} for name, said in samples.items()},
    }
    kernels = {"a": _kernel("a", 2), "b": _kernel("b", 1)}
    listed: dict[tuple[str, str, bool], str | None] = {}
    for (job, said), (polish_name, polish_log) in itertools.product(
        samples.items(), polishes.items()
    ):
        record = _record(kernels, wall_s=200.0, **said)
        if polish_log is not None:
            record["polish"] = polish_log
        for include_unsampled in (False, True):
            entry = report.activity_list(record, include_unsampled)
            where = None if entry is None else entry[0]
            listed[job, polish_name, include_unsampled] = where
            # The lists and the aggregates agree: a record counts when it is
            # in no list, or in the unsampled one while such records count.
            counted = where is None or (where == "unsampled" and include_unsampled)
            issue = common.activity_issue(record, include_unsampled)
            assert counted == (issue is None), (job, polish_name, include_unsampled)
            if entry is not None and where != "unsampled":
                # the reason names the polish exactly when it is the polish's
                assert all("cache-hint polish" in why for why in entry[1]) == (
                    job not in ("contaminated", "uncovered")
                )
    # A record's own samples sort it first, whatever its polish's say ...
    for polish_name in polishes:
        for include_unsampled in (False, True):
            assert listed["contaminated", polish_name, include_unsampled] == (
                "contaminated"
            )
            assert listed["uncovered", polish_name, include_unsampled] == "uncovered"
        assert listed["unsampled", polish_name, False] == "unsampled"
    # ... and where they leave it standing, or it counts without samples
    # (--include-unsampled), its polish's do, if the polish moved a kernel.
    for job, include_unsampled in (
        ("clean", False),
        ("clean", True),
        ("unsampled", True),
    ):
        standing = "unsampled" if job == "unsampled" else None
        assert listed[job, "none", include_unsampled] == standing
        assert listed[job, "moved nothing", include_unsampled] == standing
        assert listed[job, "clean", include_unsampled] == standing
        assert listed[job, "contaminated", include_unsampled] == "contaminated"
        assert listed[job, "unsampled", include_unsampled] == "unsampled"
        assert listed[job, "uncovered", include_unsampled] == "uncovered"


# -- the report ----------------------------------------------------------------


def autotuned(point: str, backend: str = "cute", **fields: Any) -> dict[str, Any]:
    return {"repro": point, "shape": "s", "backend": backend, **fields}


def accepted(move: str, *gains: float) -> dict[str, Any]:
    return {
        "move": move,
        "readings": [{"gain": gain} for gain in gains],
        "margins": {STANDARD: 0.01, SWEPT: 0.012},
    }


def test_the_report_tells_a_polished_record_from_a_searched_one() -> None:
    first = accepted("add: loads -> l1_l2_first", 0.0555, 0.056, 0.0635)
    both = accepted(
        "combined: norm: loads -> first + rows: loads -> l2_last", 0.026, 0.024, 0.022
    )
    failure = {
        "move": "rows: store -> streaming",
        "error": "output 1 differs from the searched picks' in 3 of 4096 elements",
    }
    records = [
        autotuned("p1", polish={"status": "polished", "accepted": [first, both]}),
        autotuned(
            "p2",
            polish={
                "status": "unchanged",
                "accepted": [],
                "output_check_failures": [failure],
                # a move that did not build, one that could not be read and
                # one that a reading rejected
                "stages": [
                    {
                        "pass": 1,
                        "kernel": "rows",
                        "moves": [
                            {
                                "move": "rows: loads -> l2_last",
                                "decision": polish.ERROR_BUILD,
                                "error": "InvalidConfig: no such policy",
                            },
                            {
                                "move": "rows: loads -> first",
                                "decision": polish.ERROR_TIMING,
                                "error": "RuntimeError: CUDA error",
                            },
                            {
                                "move": "rows: loads -> last",
                                "decision": polish.REJECTED_FIRST,
                            },
                        ],
                    }
                ],
            },
        ),
        autotuned("p3", polish={"status": "not eligible", "reason": "1 kernel(s)"}),
        autotuned(
            "p4",
            polish={"status": "error", "error": "Traceback ...\nRuntimeError: boom\n"},
        ),
        autotuned("p5", polish={"status": "error", "reason": "the replay failed"}),
        # made before the step, or with --no-polish
        autotuned("p6"),
        autotuned(
            "p7", provisional=True, polish={"status": "polished", "accepted": []}
        ),
        autotuned("p1", "triton"),
        # a polish that another process's work reached: the moves it had
        # accepted are not the record's
        autotuned(
            "p8",
            polish={
                "status": "discarded",
                "discarded": "polished",
                "reason": DISCARDED,
                "accepted": [first],
            },
        ),
    ]
    assert [report.polish_status(record) for record in records] == [
        "polished",
        "unchanged",
        "not eligible",
        "error",
        "error",
        "searched",
        "polished",
        "searched",
        "discarded",
    ]
    found = report.cache_hint_polishes(records)
    assert found == {
        "records": {
            "cute": {
                "polished": 1,
                "unchanged": 1,
                "not eligible": 1,
                "error": 2,
                "searched": 1,
                "discarded": 1,
            },
            "triton": {"searched": 1},
        },
        "discarded": {"p8__s__cute": DISCARDED},
        "polished": {
            "p1__s__cute": [
                {
                    "move": first["move"],
                    "gains": [0.0555, 0.056, 0.0635],
                    "margins": first["margins"],
                },
                {
                    "move": both["move"],
                    "gains": [0.026, 0.024, 0.022],
                    "margins": both["margins"],
                },
            ]
        },
        "errors": {
            "p4__s__cute": "RuntimeError: boom",
            "p5__s__cute": "the replay failed",
        },
        "output_check_failures": {
            "p2__s__cute": [f"rows: store -> streaming: {failure['error']}"]
        },
        "move_errors": {
            "p2__s__cute": [
                "rows: loads -> l2_last: error: build: InvalidConfig: no such policy",
                "rows: loads -> first: error: timing: RuntimeError: CUDA error",
            ]
        },
    }
    text = "\n".join(report.cache_hint_polish_lines(found))
    assert "Moves that did not build or could not be read" in text
    assert "- p2__s__cute: rows: loads -> l2_last: error: build: InvalidConfig" in text
    assert "## Cache-hint polish" in text
    assert (
        "- cute: 1 record(s) `discarded`, 2 record(s) `error`, 1 record(s) "
        "`not eligible`, 1 record(s) `polished`, 1 record(s) `searched`, "
        "1 record(s) `unchanged`." in text
    )
    assert "- triton: 1 record(s) `searched`." in text
    assert "- p1__s__cute: add: loads -> l1_l2_first (+5.55% / +5.60% / +6.35%)" in text
    assert "- p1__s__cute: combined: norm: loads -> first + rows: loads" in text
    # a discarded polish under its own heading, and its moves not among the
    # polished ports'
    assert "Polishes discarded: another process computed on the GPU" in text
    assert f"- p8__s__cute: {DISCARDED}" in text
    assert "- p8__s__cute: add: loads" not in text
    assert "- p4__s__cute: RuntimeError: boom" in text
    assert "- p2__s__cute: rows: store -> streaming: output 1 differs" in text
    # a run without a polish has no such section
    assert report.cache_hint_polish_lines(report.cache_hint_polishes([])) == []
    searched_only = report.cache_hint_polishes(
        [autotuned("p6"), autotuned("p1", "triton")]
    )
    assert searched_only["records"] == {
        "cute": {"searched": 1},
        "triton": {"searched": 1},
    }
    assert report.cache_hint_polish_lines(searched_only) == []


# -- a port on a GPU -----------------------------------------------------------

_TWO_KERNEL_PORT = "addmul_000000000001"
_TWO_KERNEL_PORT_SOURCE = '''"""A two-kernel port: a sum, then its double."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
    return out


@helion.kernel(static_shapes=True)
def double(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    return (double(add(inputs[0], inputs[1])),)
'''


@pytest.mark.slow
@pytest.mark.cuda
@skipIfNotCUDA()
@skipUnlessBackends(["cute"])
@skipIfRefEagerMark("ref eager mode binds no config spec")
def test_the_polish_of_a_two_kernel_port_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / f"{_TWO_KERNEL_PORT}.py").write_text(_TWO_KERNEL_PORT_SOURCE)
    monkeypatch.setattr(common, "KERNELS_DIR", tmp_path)
    monkeypatch.setattr(common, "flatten_outputs", _tensors_of)
    # 32 MB each
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2048, 4096, generator=generator).to(DEVICE)
    y = torch.randn(2048, 4096, generator=generator).to(DEVICE)
    monkeypatch.setattr(
        common, "make_inputs", lambda *args, **kwargs: [x.clone(), y.clone()]
    )
    expected = ((x + y) * 2.0,)
    # The searches' record: every kernel pinned to its reference config at
    # vectors of four elements, whose 16-byte packet stores take a policy.
    monkeypatch.setenv("HELION_AUTOTUNE_EFFORT", "none")
    default = common.load_port(_TWO_KERNEL_PORT, "cute")
    with torch.no_grad():
        default.forward([x, y])
    decorators = {}
    store_choices = {}
    for name, kernel in common.port_kernels(default).items():
        bound = common._bound_kernel(name, kernel)
        spec = bound.config_spec
        pick = spec.normalized_config(
            {**spec.autotune_reference_config().config, "cute_vector_widths": [4, 4]}
        )
        decorators[name] = bound.format_kernel_decorator(pick, bound.settings)
        store_choices[name] = list(cute_store_policy_choices(bound.config_spec))
    searched = common.load_port(_TWO_KERNEL_PORT, "cute", pinned=decorators)
    with torch.no_grad():
        assert torch.equal(searched.forward([x, y])[0], expected[0])
    record = {
        "repro": _TWO_KERNEL_PORT,
        "shape": "s",
        "backend": "cute",
        "regime": "port",
        "status": "ok",
        "kernels": common.bound_kernel_records(searched),
        "pin_roundtrip": {"add": True, "double": True},
    }
    # as at the end of an autotune: inside the job's activity sampling
    monkeypatch.delenv("BB_FOREIGN_ACTIVITY", raising=False)
    job: dict[str, Any] = {}
    with common.watch_foreign_gpu_activity(job):
        out = polish.polished(
            record,
            expected=expected,
            rtol=2e-2,
            atol=2e-2,
            stochastic=set(),
            inductor=None,
            budget_s=60.0,
        )
    log = out["polish"]
    # What the rule ended with. Had another process computed on this GPU
    # meanwhile, or nvidia-smi not told, the polish is discarded behind the
    # rule and the record holds the searches' picks; the entry holds the
    # rule's log all the same.
    ended = log.get("discarded", log["status"])
    assert ended in ("polished", "unchanged"), log.get("error")
    assert log["order"] == ["add", "double"] and log["calls"] >= 1
    # the polish's samples are those the job's sampling took during it, and
    # cover the polish where the job's cover the job without a failed one
    own, whole = log["foreign_gpu_activity"], job["foreign_gpu_activity"]
    assert 1 <= own["samples"] <= whole["samples"]
    assert 0.0 < own["watched_s"] <= whole["watched_s"]
    if whole["unknown_samples"] == 0 and common.activity_coverage_issue(job) is None:
        assert common.activity_coverage_issue(log) is None
    # both kernels load and store 32 MB, and have a store policy to move:
    # the streaming store on every target, and the evict-last one where the
    # target has its descriptor (an SM103 device under CUDA 13)
    for name, loads in (("add", ["x", "y"]), ("double", ["x"])):
        hints = log["kernels"][name]
        assert [load["tensor"] for load in hints["loads"]] == loads
        assert [store["nbytes"] for store in hints["stores"]] == [32 << 20]
        assert hints["store_choices"][:2] == ["default", "streaming"]
        assert hints["store_choices"] == store_choices[name]
        assert not hints["skipped"]
    # the spread of the searched picks, in both regimes
    first = log["spreads"][0]
    assert first["after"] == "the searched picks"
    assert first[STANDARD]["in_force"] > 0.0 and first[SWEPT]["in_force"] > 0.0
    moves = [move for stage in log["stages"] for move in stage["moves"]]
    # a store move among the candidates, read or cut by the budget
    store = next(move for move in moves if move["move"] == "add: store -> streaming")
    assert store["key"] == STORE and store["decision"] != polish.ERROR_BUILD
    read = [move for move in moves if move.get("readings")]
    assert read and all(
        reading["incumbent_us"] > 0.0 and reading["candidate_us"] > 0.0
        for move in read
        for reading in move["readings"]
    )
    assert log["output_check_failures"] == []
    # the moves the rule accepted: three readings each, and outputs equal
    # bit for bit
    assert bool(log["accepted"]) == (ended == "polished")
    for move in log["accepted"]:
        assert [reading["regime"] for reading in move["readings"]] == [
            STANDARD,
            STANDARD,
            SWEPT,
        ]
        assert move["output_check"] == {
            "bit_equal": [0],
            "checked": [],
            "written": True,
        }
    kernels = out["kernels"]
    if log["status"] != "polished":
        # nothing accepted, or a polish that was discarded: the searches'
        # picks
        assert log["status"] in ("unchanged", "discarded")
        assert kernels == record["kernels"] and "searched_kernels" not in log
        return
    moved = sorted(log["searched_kernels"])
    assert moved and log["searched_kernels"] == {
        name: record["kernels"][name] for name in moved
    }
    for name in kernels:
        assert (kernels[name] != record["kernels"][name]) == (name in moved)
    # the polished record pins a port that computes the same
    assert all(out["pin_roundtrip"].values())
    polished = common.load_port(
        _TWO_KERNEL_PORT,
        "cute",
        pinned={name: kernel["decorator"] for name, kernel in kernels.items()},
    )
    with torch.no_grad():
        assert torch.equal(polished.forward([x, y])[0], expected[0])
    assert all(common.pin_roundtrip(polished, kernels).values())
