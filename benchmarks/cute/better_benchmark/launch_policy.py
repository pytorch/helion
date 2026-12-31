"""How the kernels of a tuned port launch behind one another, chosen by the
port's own time.

A search times a candidate by its own run time (README, "How a port is
tuned"), which cannot see how a kernel launches behind the kernel before it:
a programmatic dependent launch (``cute_pdl``) hides part of a kernel's
launch behind its predecessor's tail, a kernel whose wait is deferred
(``cute_pdl_defer_wait``) reads and computes while a predecessor that writes
none of its operands still runs, and a dependent's CTAs can pack onto the
SMs its primary left idle unless its shared memory is padded
(``cute_pdl_spread``). In a search these knobs tie, and a pick has them or
not by the tie; in the port they are worth microseconds either way.

So once every kernel of a port is tuned, ``choose`` times the port itself,
the way ``bench.py`` times ``cold_us`` (the autotuner's ``interleaved_bench``:
the port's ``forward`` replayed from a CUDA graph behind an L2 flush), with
its kernels in each of a few launch forms and keeps the fastest:

- the picks as the searches left them (``TUNED``);
- every kernel in one form (``FORMS``): launched plainly, launched as a
  dependent with the pad, or as a dependent without it;
- from the fastest of those (the picks, unless one form for every kernel
  gains ``MIN_GAIN`` on them), one kernel at a time in each other form, a
  step taken when it gains as much again.

A reading is the mean of the medians of a comparison's forward-order and
reverse-order rounds, which alternate (``common.order_balanced``, as the
bench reads ``cold_us``). A variant replaces the picks only when it reads faster than
them by more than ``MIN_GAIN`` in a final comparison of the two; a port
stays as tuned otherwise. Nothing else of a pick changes: the forms set the dependent
launch keys of a kernel's config and no other key. A kernel keeps its pick
in every variant when its config does not name ``cute_pdl``, or names a key
of a family that owns its dependent launch (``shaped_kernels``: a tcgen05
key, whose kernels place their own waits and whose searches time the knob
back to back; the paired attention kernels' capture policy), and a port
that launches one kernel has nothing to choose.

The forms act between the kernels of one captured graph (the deferred wait
only there), so every variant is captured into a CUDA graph and replayed
once before it is timed; one that does not capture is left out with its
error, and with the timer's graph replay turned off
(``HELION_BENCHMARK_CUDAGRAPH=0``) nothing is chosen. The timer captures
graphs of its own, and it is asked to raise where it cannot
(``interleaved_bench``'s ``require_cudagraph``): a comparison that raises
leaves the picks in place, with the error in the record.
``autotune.py`` then judges the chosen forms by their graph replay.

Readings are the variants' in one process on one set of inputs: every
variant reads the same tensors at the same addresses, so the comparison is
of the launch forms alone, and it is not the bench's timing of the port.
"""

from __future__ import annotations

import statistics
import traceback
from typing import TYPE_CHECKING
from typing import Any

from benchmarks.cute.better_benchmark import common
import torch

import helion
from helion.autotuner import benchmarking
from helion.runtime.settings import _env_get_bool

if TYPE_CHECKING:
    from collections.abc import Callable
    import types

# The dependent-launch keys of a CuTe config that a form sets (None: the key
# is left out, which is its default).
FORMS: dict[str, dict[str, object]] = {
    "plain": {
        "cute_pdl": False,
        "cute_pdl_release": None,
        "cute_pdl_spread": None,
        "cute_pdl_defer_wait": None,
    },
    "dependent": {
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_pdl_defer_wait": True,
    },
    "dependent_unpadded": {
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": False,
        "cute_pdl_defer_wait": True,
    },
}
# The variant that is the searches' picks.
TUNED = "tuned"
# What a variant has to gain on the picks, as a share of their time, to
# replace them: two readings of one port in one process differ by a few
# tenths of a percent, and the forms move a port by 1 to 14%.
MIN_GAIN = 0.01
# Timed rounds of a comparison (an even number: the variants run in forward
# order in even rounds and in reverse order in odd ones) and the samples of
# each variant in a round.
ROUNDS = 4
REPEAT = 100


# A pick that names one of these keeps its launch keys: the paired attention
# kernels' capture policy, and (by prefix) the tcgen05 family, whose
# kernels place their own waits and releases under ``cute_pdl``.
OWN_LAUNCH_KEY = "cute_pdl_capture_overlap"
OWN_LAUNCH_PREFIX = "tcgen05_"


class ComparisonFailed(RuntimeError):
    """A comparison whose timer raised: it could not replay a variant from a
    CUDA graph, or failed while timing."""


def shaped_kernels(port: types.ModuleType) -> list[str]:
    """The kernels of a tuned port whose dependent launch a form can set:
    those whose pick names ``cute_pdl`` and no key of a family that owns its
    dependent launch (``OWN_LAUNCH_KEY``, ``OWN_LAUNCH_PREFIX``; a tcgen05
    config names ``cute_pdl`` too)."""
    names = []
    for name, kernel in common.port_kernels(port).items():
        config = common._bound_kernel(name, kernel)._config.config
        if "cute_pdl" in config and not any(
            key == OWN_LAUNCH_KEY or key.startswith(OWN_LAUNCH_PREFIX) for key in config
        ):
            names.append(name)
    return names


def graph_replay_enabled() -> bool:
    """Whether the timer replays its calls from CUDA graphs when asked to
    (``interleaved_bench``'s ``default_cudagraph``):
    ``HELION_BENCHMARK_CUDAGRAPH=0`` turns that off, and the timer then runs
    every call eagerly."""
    return _env_get_bool(benchmarking._BENCHMARK_CUDAGRAPH_ENV, default=True)


def replays(call: Callable[[], object]) -> None:
    """Capture ``call`` into a CUDA graph and replay it once, as the timer
    will; raises where the capture or the replay does. (The timer falls
    back to eager calls for a function it cannot capture, and an eager call
    is not what the forms are about.)"""
    graph, _outputs = common.capture_graph(call)
    graph.replay()
    torch.cuda.synchronize()


def decorators_of(port: types.ModuleType, forms: dict[str, str]) -> dict[str, str]:
    """The decorators of a tuned port's kernels with the kernels of ``forms``
    (kernel name -> form name) in those forms."""
    decorators = {}
    for name, kernel in common.port_kernels(port).items():
        bound = common._bound_kernel(name, kernel)
        config = dict(bound._config.config)
        for key, value in FORMS[forms[name]].items() if name in forms else ():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        decorators[name] = bound.format_kernel_decorator(
            helion.Config.from_dict(config), bound.settings
        )
    return decorators


def gains(medians: dict[str, float], name: str, over: str, min_gain: float) -> bool:
    """Whether the variant ``name`` reads faster than ``over`` by more than
    ``min_gain`` of ``over``'s time: the one rule of every step. Both
    readings have to be timings (``common.is_timing``: the timer reads
    infinity for a call none of whose flush-subtracted samples stayed
    positive), so a variant gains nothing on a reading that is none, and no
    reading that is none gains."""
    reading, base = medians[name], medians[over]
    return (
        common.is_timing(reading)
        and common.is_timing(base)
        and reading < base * (1.0 - min_gain)
    )


def _time(
    calls: dict[str, Callable[[], object]], rounds: int, repeat: int
) -> dict[str, list[float]]:
    """``cold_us`` of each call, one reading per round, the calls in forward
    order in even rounds and in reverse order in odd ones.

    Every call is timed as the replay of a CUDA graph or the round raises
    (``require_cudagraph``): the timer captures its own graphs, and without
    that it would time a call whose capture fails eagerly, beside the
    others' replays. The garbage collector is paused meanwhile, as for
    ``common.capture_graph``: a collection during a capture can invalidate
    it."""
    readings: dict[str, list[float]] = {name: [] for name in calls}
    names = list(calls)
    for index in range(rounds):
        order = names if index % 2 == 0 else names[::-1]
        with common.gc_paused():
            timed = benchmarking.interleaved_bench(
                [calls[name] for name in order],
                repeat=repeat,
                require_cudagraph=True,
                # As bench.py's cold_us, whatever HELION_AUTOTUNE_L2_FLUSH says.
                l2_flush_mode="call",
            )
        for name, ms in zip(order, timed, strict=True):
            readings[name].append(ms * 1e3)
    return readings


def choose(
    port: types.ModuleType,
    repro_id: str,
    shape: str,
    backend: str,
    launches: int,
    *,
    rounds: int = ROUNDS,
    repeat: int = REPEAT,
    min_gain: float = MIN_GAIN,
) -> dict[str, Any]:
    """Time the tuned ``port`` (``forward`` has run: every kernel is bound to
    its pick) in its launch forms and say which to keep.

    Returns the record of the choice: ``status`` (``chosen``: a variant
    replaces the picks; ``kept``: the picks stay; ``not applicable``, with a
    ``reason``), the variants timed (``variants``: per variant its kernels'
    forms, its readings of each comparison and their median, or the error
    that kept it out), the comparisons in the order they ran (``steps``),
    ``chosen``, where a final comparison ran the variant it held against the
    picks (``candidate``) with its ``gain`` on them there (None where one of
    the two readings is no timing), and for a replacement its
    ``decorators``. ``launches`` is the number of kernel calls the port's
    ``forward`` made."""
    record: dict[str, Any] = {
        "status": "not applicable",
        "forms": FORMS,
        "min_gain": min_gain,
        "rounds": rounds,
        "repeat": repeat,
    }
    if common.helion_backend(backend) != "cute":
        record["reason"] = "the dependent-launch forms are the CuTe backend's"
        return record
    if launches < 2:
        record["reason"] = "the port launches one kernel: nothing runs behind another"
        return record
    shaped = shaped_kernels(port)
    if not shaped:
        record["reason"] = "no kernel's pick names cute_pdl"
        return record
    if not graph_replay_enabled():
        record["reason"] = (
            "HELION_BENCHMARK_CUDAGRAPH turns the timer's graph replay off: "
            "the forms act between the kernels of one captured graph"
        )
        return record
    record["kernels"] = shaped
    inputs = common.make_inputs(repro_id, shape)
    variants: dict[str, dict[str, Any]] = {}
    calls: dict[str, Callable[[], object]] = {}
    decorators: dict[str, dict[str, str]] = {}

    def add(name: str, forms: dict[str, str]) -> bool:
        """Build the variant ``name``; False when it is another variant's
        decorators again or does not build."""
        variants[name] = {"kernels": forms}
        wanted = decorators_of(port, forms)
        twin = next((n for n, d in decorators.items() if d == wanted), None)
        if twin is not None:
            variants[name]["same_as"] = twin
            return False
        try:
            module = common.load_port(repro_id, backend, pinned=wanted)

            def call(module: types.ModuleType = module) -> object:
                with torch.no_grad():
                    return module.forward(inputs)

            call()
            torch.cuda.synchronize()
            replays(call)
        except Exception:
            variants[name]["error"] = traceback.format_exc()[-2000:]
            return False
        decorators[name] = wanted
        calls[name] = call
        return True

    steps: list[dict[str, Any]] = []

    def compare(names: list[str], what: str) -> dict[str, float]:
        timed = {name: calls[name] for name in names}
        try:
            readings = _time(timed, rounds, repeat)
        except Exception as error:
            raise ComparisonFailed(what) from error
        # (the rounds alternate the variants' order: a reading is balanced
        # over the two, as the bench's ``cold_us`` is)
        medians = {
            name: common.order_balanced(values, statistics.median)[0]
            for name, values in readings.items()
        }
        for name, values in readings.items():
            variants[name].setdefault("cold_us", {})[what] = values
        steps.append({"step": what, "median_us": medians})
        return medians

    # The picks are the port as it stands: its kernels are bound and warm.
    variants[TUNED] = {"kernels": {}}
    decorators[TUNED] = decorators_of(port, {})

    def tuned_call() -> object:
        with torch.no_grad():
            return port.forward(inputs)

    try:
        replays(tuned_call)
    except Exception:
        record["reason"] = "the tuned port does not replay from a CUDA graph"
        record["error"] = traceback.format_exc()[-2000:]
        return record
    calls[TUNED] = tuned_call
    record["variants"] = variants
    record["steps"] = steps
    record["chosen"] = TUNED
    record["status"] = "kept"
    try:
        uniform = [TUNED] + [
            form for form in FORMS if add(form, dict.fromkeys(shaped, form))
        ]
        medians = compare(uniform, "uniform")
        best = min(medians, key=medians.__getitem__)
        if not gains(medians, best, TUNED, min_gain):
            best = TUNED
        # One kernel at a time in each other form, from the fastest so far.
        for kernel in shaped if len(shaped) > 1 else ():
            base = dict(variants[best]["kernels"])
            if not base:
                # (the picks: forms kernel by kernel are named from scratch)
                trials = [(f"{kernel}={form}", {kernel: form}) for form in FORMS]
            else:
                trials = [
                    (f"{best}+{kernel}={form}", {**base, kernel: form})
                    for form in FORMS
                    if form != base.get(kernel)
                ]
            built = [name for name, forms in trials if add(name, forms)]
            if not built:
                continue
            medians = compare([best, *built], f"kernel {kernel}")
            fastest = min(built, key=medians.__getitem__)
            if gains(medians, fastest, best, min_gain):
                best = fastest
        if best != TUNED:
            medians = compare([TUNED, best], "final")
            record["candidate"] = best
            record["gain"] = (
                1.0 - medians[best] / medians[TUNED]
                if all(common.is_timing(medians[name]) for name in (best, TUNED))
                else None
            )
            if gains(medians, best, TUNED, min_gain):
                record["status"] = "chosen"
                record["chosen"] = best
                record["decorators"] = decorators[best]
    except ComparisonFailed:
        # A comparison that could not be timed (a variant whose capture
        # failed in the timer, which then raises): the picks stay.
        record["error"] = traceback.format_exc()[-2000:]
    return record
