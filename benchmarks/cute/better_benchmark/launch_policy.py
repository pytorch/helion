"""How the kernels of a tuned port launch behind one another, chosen by the
port's own time.

A search times a candidate by what it adds behind the port's earlier
kernels (README, "How a port is tuned"), and four knobs act on what lies
between two kernels: a programmatic dependent launch (``cute_pdl``) hides
part of a kernel's launch behind its predecessor's tail, a kernel whose
wait is deferred (``cute_pdl_defer_wait``) reads and computes while a
predecessor that writes none of its operands still runs, a kernel that
leaves the kernels it is independent of (``cute_pdl_detach``: neither
writes what the other reads or writes) is launched by the kernel it does
depend on and runs beside them, and a dependent's CTAs can pack onto the
SMs its primary left idle unless its shared memory is padded
(``cute_pdl_spread``). A search sees part of that: its windows replay
the earlier kernels and the candidate from one CUDA graph, so what a
candidate's own launch gains behind them is in its reading. It does not
see what a kernel's launch is worth to the kernels behind it (a first
kernel has nothing before it and ties; a kernel that releases its
dependents early reads a tick slower itself), nor a form of several
kernels at once, and a short kernel's readings repeat to more than these
knobs move it. So a pick still has them or not by a tie in part; in the
port they are worth microseconds either way.

So once every kernel of a port is tuned, ``choose`` times the port itself,
the way ``bench.py`` times ``cold_us`` (the autotuner's ``interleaved_bench``:
the port's ``forward`` replayed from a CUDA graph behind an L2 flush), with
its kernels in each of a few launch forms and keeps the fastest:

- the picks as it finds them (``TUNED``): the searches', with the cache
  hints ``cache_policy`` chose where ``autotune.py`` ran that first;
- every kernel in one form (``FORMS``): launched plainly, launched as a
  dependent with the deferred wait, the detachment and the pad, or as that
  without the pad;
- from the fastest of those (the picks, unless one form for every kernel
  gains ``MIN_GAIN`` on them), one kernel at a time in each other form and,
  where that fastest is a form for every kernel, as its search left it, a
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

The comparisons are ``choose_forms``, which takes the forms as a ``Family``:
``cache_policy`` chooses the cache hints a port's kernels keep with the same
steps, ahead of the launch forms.
"""

from __future__ import annotations

import contextlib
import dataclasses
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
        "cute_pdl_detach": None,
    },
    "dependent": {
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_pdl_defer_wait": True,
        "cute_pdl_detach": True,
    },
    "dependent_unpadded": {
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": False,
        "cute_pdl_defer_wait": True,
        "cute_pdl_detach": True,
    },
}
# The variant that is the searches' picks.
TUNED = "tuned"
# What a variant has to gain on the picks, as a share of their time, to
# replace them. It is below what one process resolves (the same port in
# four slots of one process read up to 4% apart: README, Timers), so a
# choice near it does not repeat; ``cache_policy.MIN_GAIN`` says why that
# pass asks for 5%, as the grid forms do in their final comparison.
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


@dataclasses.dataclass(frozen=True)
class Family:
    """The forms of one kind that ``choose_forms`` times a tuned port in:
    what a record lists as its ``forms``, the kernels of a port that a form
    can set (``shaped_kernels``), the decorators of the port with some
    kernels in a form each (``decorators_of``), and why a port has nothing
    to choose: on another backend (``foreign``), without a kernel a form
    can set (``unshaped``), with the timer's graph replay turned off
    (``no_replay``).

    ``sweep``: the comparisons displace, after every flush, the L2 lines
    that earlier calls loaded or stored with an evict-last hint
    (``helion.autotuner.benchmarking.l2_flush_sweep``). Such lines outlive
    the flush, so a variant that pins its loads reads part of its operands
    warm from its own earlier call, which no model gives it: a family whose
    forms add pins is timed with the sweep, so that a form is chosen for
    what its kernels share within one call."""

    forms: dict[str, Any]
    shaped_kernels: Callable[[types.ModuleType], list[str]]
    decorators_of: Callable[[types.ModuleType, dict[str, str]], dict[str, str]]
    foreign: str
    unshaped: str
    no_replay: str
    sweep: bool = False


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
    its pick) in its launch forms and say which to keep (``choose_forms``
    has the record)."""
    family = Family(
        FORMS,
        shaped_kernels,
        decorators_of,
        foreign="the dependent-launch forms are the CuTe backend's",
        unshaped="no kernel's pick names cute_pdl",
        no_replay=(
            "HELION_BENCHMARK_CUDAGRAPH turns the timer's graph replay off: "
            "the forms act between the kernels of one captured graph"
        ),
    )
    return choose_forms(
        family,
        port,
        repro_id,
        shape,
        backend,
        launches,
        rounds=rounds,
        repeat=repeat,
        min_gain=min_gain,
    )


def choose_forms(
    family: Family,
    port: types.ModuleType,
    repro_id: str,
    shape: str,
    backend: str,
    launches: int,
    *,
    rounds: int = ROUNDS,
    repeat: int = REPEAT,
    min_gain: float = MIN_GAIN,
    final_gain: float | None = None,
) -> dict[str, Any]:
    """Time the tuned ``port`` (``forward`` has run: every kernel is bound to
    its pick) in the forms of ``family`` and say which to keep.

    A step is taken when it gains ``min_gain``, and the variant the steps
    end on replaces the picks when it gains ``final_gain`` on them in the
    final comparison (``min_gain`` where none is given; the record names it
    where it is another).

    Returns the record of the choice: ``status`` (``chosen``: a variant
    replaces the picks; ``kept``: the picks stay; ``not applicable``, with a
    ``reason``), the variants timed (``variants``: per variant its kernels'
    forms, its readings of each comparison and their median, or the error
    that kept it out, or the earlier variant with the same decorators it
    was timed as, ``same_as``), the comparisons in the order they ran
    (``steps``), ``chosen``, where a final comparison ran the variant it
    held against the picks (``candidate``) with its ``gain`` on them there,
    for a replacement its ``decorators``, and ``sweep`` where the
    comparisons swept the pinned lines out after every flush
    (``Family.sweep``, or a sweep that the caller has entered).
    ``launches`` is the number of kernel calls the port's ``forward``
    made."""
    forms_of = family.forms
    decorators_of = family.decorators_of
    record: dict[str, Any] = {
        "status": "not applicable",
        "forms": forms_of,
        "min_gain": min_gain,
        "rounds": rounds,
        "repeat": repeat,
    }
    if final_gain is None:
        final_gain = min_gain
    else:
        record["final_gain"] = final_gain
    if family.sweep or benchmarking.l2_flush_sweep_enabled():
        record["sweep"] = True
    if common.helion_backend(backend) != "cute":
        record["reason"] = family.foreign
        return record
    if launches < 2:
        record["reason"] = "the port launches one kernel: nothing runs behind another"
        return record
    shaped = family.shaped_kernels(port)
    if not shaped:
        record["reason"] = family.unshaped
        return record
    if not graph_replay_enabled():
        record["reason"] = family.no_replay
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
            # (a family without the sweep is timed as its caller says: an
            # enclosing ``l2_flush_sweep`` block stays in force)
            with (
                benchmarking.l2_flush_sweep(True)
                if family.sweep
                else contextlib.nullcontext()
            ):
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
        # A round without a positive sample reads infinite (the timer's flush
        # subtraction). ``gains`` takes no step on a median that is none,
        # but a median can hide one such round: the comparison is then still
        # one in which a variant was not timed, and it fails.
        unread = sorted(
            name
            for name, values in readings.items()
            if not all(common.is_timing(value) for value in values)
        )
        if unread:
            raise ComparisonFailed(f"{what}: no timing for {unread}")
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
            form for form in forms_of if add(form, dict.fromkeys(shaped, form))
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
                trials = [(f"{kernel}={form}", {kernel: form}) for form in forms_of]
            else:
                trials = [
                    (f"{best}+{kernel}={form}", {**base, kernel: form})
                    for form in forms_of
                    if form != base.get(kernel)
                ]
                if kernel in base:
                    # ... and as the searches left it: one form for every
                    # kernel may win by what it does to the others.
                    as_picked = {k: form for k, form in base.items() if k != kernel}
                    trials.append((f"{best}+{kernel}={TUNED}", as_picked))
            built = [name for name, forms in trials if add(name, forms)]
            # (a trial that is a variant timed before, the picks for one,
            # is compared under that variant's name)
            built += [
                twin
                for name, _forms in trials
                if (twin := variants[name].get("same_as")) in calls
                and twin != best
                and twin not in built
            ]
            if not built:
                continue
            medians = compare([best, *built], f"kernel {kernel}")
            fastest = min(built, key=medians.__getitem__)
            if gains(medians, fastest, best, min_gain):
                best = fastest
        if best != TUNED:
            medians = compare([TUNED, best], "final")
            record["candidate"] = best
            # (every reading of a comparison is a timing: ``compare``
            # raises otherwise)
            record["gain"] = 1.0 - medians[best] / medians[TUNED]
            # (the rule of the steps: a reading exactly at the threshold is
            # no gain of more than it)
            if gains(medians, best, TUNED, final_gain):
                record["status"] = "chosen"
                record["chosen"] = best
                record["decorators"] = decorators[best]
    except ComparisonFailed:
        # A comparison that could not be timed (a variant whose capture
        # failed in the timer, which then raises): the picks stay.
        record["error"] = traceback.format_exc()[-2000:]
    return record
