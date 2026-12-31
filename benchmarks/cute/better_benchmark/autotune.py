"""Cold full autotune of one Helion port on one backend, in this process.

Runs the port's ``forward`` once on the repro's inputs, which autotunes every
Helion kernel it calls (in call order, each on its real arguments), then
records each kernel's winning ``@helion.kernel(...)`` decorator. A kernel
that the port runs behind earlier kernels is tuned behind them
(``--regime port``, the CuTe backend's default; ``common.kernels_in_sequence``;
Triton ports default to ``alone``, ``common.default_regime``): the search
runs those kernels, at the configs they were just tuned to, between the L2
flush and every timed call of a candidate, so the candidate finds its
operands as the port's earlier kernels leave them and is timed alone from
there. The port's first kernel is timed alone after a flush, but for the
kernel of a port of one kernel whose search takes a prelude without a step
(``common._only_kernel_refusal``: a CuTe search in the default regimes),
which is timed as the bench replays the port, from a CUDA graph of flushed
calls. ``--regime alone`` times every kernel alone after a flush, as every
autotune did before; the record names the regime and, per kernel, how its
search was timed and why (``regime``, ``regimes``). The record is
checked by rebuilding the kernels from those decorators and comparing their
generated code and outputs, which is how ``bench.py`` pins them later. That
call of the pinned port starts from poisoned memory, and a pick that leaves
part of an output unwritten fails the record (``common.check_written``): the
search's own calls left the allocator's free blocks full of right results.
The record holds two digests of each kernel's code (``common.code_digests``):
of the whole text (``code_sha256``) and of the text without the comments
that quote the port's source (``code_nosrc_sha256``), which is the one the
kernel is pinned by, so a comment in the port or a line added above a kernel
leaves the record standing.

On the CuTe backend in the port regime two steps follow the searches, each
on the port's own time, which no search of one kernel reads. The first
chooses the port's forms in three passes, each from the port as the pass
before left it: the cache hints its kernels keep (``cache_policy.py``;
``--cache-policy tuned`` skips it), its launch forms (``launch_policy.py``;
``--launch-policy tuned`` skips it: the tuned port is timed with its kernels
launched plainly or as programmatic dependents) and, with both of those, its
grid forms (``grid_policy.py``; ``--grid-policy tuned`` skips it). Where a
variant beats the picks, the record's ``kernels`` are those of the port
built in the chosen forms (the searches' picks stay under
``tuned_kernels``), the forms' graph replay is judged (against eager
PyTorch and the forms' own eager call, and with ``common.check_written``, as
``bench.py`` judges the replay it times), and the record's round trip
(above) and ``errors_vs_eager`` are that port's. The record's
``cache_policy``, ``launch_policy`` and ``grid_policy`` entries name the
choices.

The autotune then ends with the polish of
the port's cache hints (``polish.py``; ``--no-polish`` skips it): the
searches read one kernel's time each, and a cache hint also decides what the
port's other kernels find in L2. The record gets a ``polish`` entry, and the
kernels a move was accepted for hold the polished decorator and digests in
``kernels`` (the searches' entries stay under ``polish.searched_kernels``).
A polish that accepts nothing, that fails, or that another process's work on
the GPU reached (it is discarded; the record still counts as the job's
samples say) leaves the searches' picks. The polish runs behind the three
passes and the round trip, on the record as they left it: where a variant
replaced the picks, what the polish starts from, keeps under
``polish.searched_kernels`` and falls back to are the kernels in the chosen
forms, and a move changes a cache policy of such a kernel and no launch key.

Run it through ``campaign.py``, which gives every job a fresh process, a
random seed (a fresh one, or with ``--seeds-from`` the one another run's
autotune of the port had: the record's ``seed_from`` names that run), private
cache directories and a file for the search's per-config log; standalone::

    python benchmarks/cute/better_benchmark/autotune.py \\
        var_mean_004f9a9ea198 --backend cute --output /tmp/cfg.json

``--backend cute_fast_math`` (or ``triton_fast_math``) autotunes the port's
fast-math mode: the process runs with ``HELION_FAST_MATH=1``, so every kernel
is built, searched and pinned under Helion's ``fast_math`` setting, and the
record is that mode's (its ``backend`` carries the suffix, as its file's name
does, and ``fast_math`` says what the kernels were built with, in either
mode).

Either way the autotune is cold: ``HELION_FORCE_AUTOTUNE=1`` unless the
environment sets it (an empty value sets nothing), so no config comes from
Helion's autotune cache. It is a full search (``HELION_AUTOTUNE_EFFORT=full``)
unless the environment names another effort: ``common.load_port`` runs an
unpinned port's default configs when neither variable asks for a search, so
the script names the effort also where the cache is allowed
(``HELION_FORCE_AUTOTUNE=0``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback
from typing import TYPE_CHECKING
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    # A cold autotune: no config from Helion's autotune cache. And a search
    # also when the environment allows the cache: load_port runs an unpinned
    # port's default configs unless an effort or the force is set. An empty
    # value sets neither, for load_port as for Helion's settings.
    for name, value in (
        ("HELION_FORCE_AUTOTUNE", "1"),
        ("HELION_AUTOTUNE_EFFORT", "full"),
    ):
        if not os.environ.get(name, "").strip():
            os.environ[name] = value

from benchmarks.cute.better_benchmark import cache_policy
from benchmarks.cute.better_benchmark import common
from benchmarks.cute.better_benchmark import grid_policy
from benchmarks.cute.better_benchmark import launch_policy
from benchmarks.cute.better_benchmark import polish
import torch

from helion.autotuner.metrics import register_post_autotune_hook

if TYPE_CHECKING:
    import types


def check(
    actual: object, expected: object, args: argparse.Namespace, record: dict[str, Any]
) -> None:
    """Structure and exact outputs must match eager; float drift beyond the
    loose tolerance is recorded (bench.py runs the anchored gate). An integer
    or boolean output that the default Inductor compile's does not reproduce
    either must equal Inductor's instead (``common.pick_check_notes``), which
    the record says (``exact_vs_inductor``): the only case in which this job
    compiles the repro with Inductor."""
    notes = common.pick_check_notes(
        actual,
        expected,
        rtol=args.rtol,
        atol=args.atol,
        stochastic=args.stochastic,
        inductor=args.inductor,
    )
    if "eager_allclose_warning" in notes:
        record.setdefault("eager_allclose_warnings", []).append(
            notes["eager_allclose_warning"]
        )
    if "exact_vs_inductor" in notes:
        record["exact_vs_inductor"] = notes["exact_vs_inductor"]


def new_record(
    repro_id: str, shape: str, backend: str, regime: str | None = None
) -> dict[str, Any]:
    """The record of an autotune as it starts: its port, how its searches
    time their candidates (``regime``, ``common.REGIMES``; None: the
    backend's default, ``common.default_regime``), the job's
    HELION_* environment (``env``: the search's random seed among it, which
    ``common.record_seed`` reads back, and the file of its per-config log)
    and, under ``campaign.py --seeds-from``, the run whose autotune of this
    port had that seed (``seed_from``, from ``common.SEED_FROM``)."""
    record: dict[str, Any] = {
        "repro": repro_id,
        "shape": shape,
        "backend": backend,
        "regime": regime or common.default_regime(backend),
        "status": "error",
        # The mode the port's kernels are built and searched in: Helion's
        # fast_math setting, on under a fast-math backend name.
        "fast_math": common.builds_with_fast_math(backend),
        "env": {k: v for k, v in os.environ.items() if k.startswith("HELION_")},
        "gpu": common.gpu_info(),
        "versions": common.versions(),
    }
    if common.SEED_FROM in os.environ:
        record["seed_from"] = os.environ[common.SEED_FROM]
    return record


def searched_regimes(
    regimes: dict[str, dict[str, Any]], autotunes: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """``regimes`` (``common.kernels_in_sequence``) with what each kernel's
    search says of itself: ``prelude_steps``, the earlier kernel calls its
    final selection ran between the flush and every timed call (0: it timed
    the kernel alone, or as the only kernel of the port's CUDA graph;
    absent: no search ran, or none with a final selection).

    Every search is held to the kernel call it ran in (``port_call`` in its
    metrics, from ``common.searching_call``: the port's name for the kernel,
    the call's regime and the calls before it), not to the kernel's first
    call: a kernel called with a second signature searches again, behind
    more calls. A search that ran another number of earlier calls than its
    call was given was not tuned in the regime the record claims, which is
    an error. The entry of a kernel keeps its first such search's count."""
    for metrics in autotunes:
        call = metrics.get("port_call")
        selection = metrics.get("final_selection")
        if call is None or selection is None:
            continue
        steps = selection.get("prelude_steps", 0)
        expected = call["behind"] if call["regime"] == "port" else 0
        if steps != expected:
            raise RuntimeError(
                f"{call['kernel']} was to be tuned behind {expected} earlier "
                f"kernel call(s); its search ran {steps}"
            )
        regimes[call["kernel"]].setdefault("prelude_steps", steps)
    return regimes


def run(args: argparse.Namespace) -> dict[str, Any]:
    shape = args.shape or common.default_shape(args.repro_id)
    record = new_record(args.repro_id, shape, args.backend, args.regime)
    regime = record["regime"]
    # Who chose to tune every kernel alone, for the record's reasons.
    alone_reason = (
        "--regime alone"
        if args.regime == "alone"
        else f"the {args.backend} backend's default regime"
    )
    started = time.monotonic()
    try:
        torch.cuda.set_device(0)
        autotunes: list[dict[str, Any]] = []
        # (a search runs inside the kernel call that started it, which
        # ``common.kernels_in_sequence`` names)
        register_post_autotune_hook(
            lambda m: autotunes.append(
                {**m.to_dict(), "port_call": common.searching_call.get()}
            )
        )
        instance = common.load_repro_module(args.repro_id).Repro()
        with torch.no_grad():
            expected = instance(*common.make_inputs(args.repro_id, shape))
        args.stochastic = common.stochastic_outputs(args.repro_id, shape, instance)
        args.inductor = common.inductor_outputs(args.repro_id, shape, instance)
        port = common.load_port(args.repro_id, args.backend)
        tuned_at = time.monotonic()
        regimes: dict[str, dict[str, Any]] = {}
        launched: list[str] = []
        with (
            torch.no_grad(),
            common.kernels_in_sequence(port, regime, regimes, alone_reason, launched),
        ):
            actual = port.forward(common.make_inputs(args.repro_id, shape))
            torch.cuda.synchronize()
        record["autotune_s"] = round(time.monotonic() - tuned_at, 1)
        record["autotunes"] = autotunes
        record["regimes"] = searched_regimes(regimes, autotunes)
        record["errors_vs_eager"] = common.output_errors(actual, expected)
        check(actual, expected, args, record)
        kernels = common.bound_kernel_records(port)
        record["kernels"] = kernels
        # A kernel of the port's module that forward bound without going
        # through its name there (an alias taken at import, a closure) ran
        # outside the wrappers.
        unfollowed = sorted(
            name
            for name in common.port_kernels(port)
            if name in kernels and name not in regimes
        )
        if unfollowed and regime == "port":
            # The kernels after it were tuned behind preludes that lack its
            # calls, and their entries count the calls before them wrongly.
            raise RuntimeError(
                f"forward ran {unfollowed} other than through their names in "
                "the port's module, so the harness could not follow them: the "
                "port regime needs every kernel call (PORTING.md)"
            )
        # What no search's timer sees, chosen by the port's own time: the
        # cache hints its kernels keep (``cache_policy``), then how the
        # kernels launch behind one another (``launch_policy``), then
        # whether kernels that run side by side walk their tiles in order
        # and pin their loads (``grid_policy``), each from the port as the
        # choice before it left it.
        passes: list[tuple[str, Any, str, str]] = []
        if regime == "port" and args.cache_policy == "port":
            passes.append(
                (
                    "cache_policy",
                    cache_policy.choose,
                    "cache-hint forms",
                    "--cache-policy tuned leaves these forms out",
                )
            )
        if regime == "port" and args.launch_policy == "port":
            passes.append(
                (
                    "launch_policy",
                    launch_policy.choose,
                    "launch forms",
                    "--launch-policy tuned keeps the picks' launch keys",
                )
            )
        # The grid forms pin loads and take the pad away: a port asked to
        # keep its searches' hints or their launch keys gets no grid forms.
        if (
            regime == "port"
            and args.grid_policy == "port"
            and args.cache_policy == "port"
            and args.launch_policy == "port"
        ):
            passes.append(
                (
                    "grid_policy",
                    grid_policy.choose,
                    "grid forms",
                    "--grid-policy tuned leaves these forms out",
                )
            )
        for key, choose, forms, opt_out in passes:
            policy = choose(port, args.repro_id, shape, args.backend, len(launched))
            chosen = policy.pop("decorators", None)
            record[key] = policy
            if chosen is None:
                continue
            # The searches' picks stay in the record beside the kernels
            # the port is pinned to, which are read off the port built
            # from the chosen decorators as the picks were off theirs.
            record.setdefault("tuned_kernels", kernels)
            port = common.load_port(args.repro_id, args.backend, pinned=chosen)
            eager = common.forward_on_poisoned_memory(port, args.repro_id, shape)
            kernels = common.bound_kernel_records(port)
            record["kernels"] = kernels
            # The launch forms act in a captured graph, the deferred wait
            # only there, and the round trip below runs eager calls: judge
            # the replay of the chosen forms too, which is what the
            # bench times. Against eager PyTorch like the eager outputs,
            # and against the forms' own eager call with the tolerance
            # enforced: integer and boolean outputs element for element,
            # float outputs within the eager check's tolerance (one that
            # contended float atomics add into comes out in scheduling
            # order, which a replay need not share with an eager call).

            def replay(
                byte: int = common.POISON_BYTE, port: types.ModuleType = port
            ) -> object:
                with torch.no_grad():
                    return common.replay_on_poisoned_memory(
                        port.forward,
                        common.make_inputs(args.repro_id, shape),
                        lambda: common.make_inputs(args.repro_id, shape),
                        byte,
                    )

            replayed = replay()
            # Every element has to be the replay's own, as the bench asks
            # of the replay it times: the comparisons below take two NaNs
            # for equal, and the fill of a float output is one (an element
            # the replay left unwritten where the eager outputs hold a
            # NaN), and they skip a stochastic output.
            common.check_written(replayed, replay)
            # The record's kernels are the chosen forms' now, and so are
            # its errors: those of the replay that was judged.
            record["errors_vs_eager"] = common.output_errors(replayed, expected)
            check(replayed, expected, args, record)
            try:
                common.check_outputs(
                    replayed,
                    eager,
                    rtol=args.rtol,
                    atol=args.atol,
                    stochastic=args.stochastic,
                )
            except AssertionError as error:
                raise RuntimeError(
                    f"the chosen {forms} ({policy['chosen']}) return "
                    "other outputs from their CUDA graph replay than from "
                    f"their eager call: {error}; {opt_out}"
                ) from error
        # Round trip: rebuild from the recorded decorators, as bench.py will.
        record["pin_roundtrip"] = common.pinned_round_trip(
            args.repro_id,
            shape,
            args.backend,
            kernels,
            lambda again: check(again, expected, args, record),
        )
        if not all(record["pin_roundtrip"].values()):
            raise RuntimeError(
                f"pinned decorators generate different code: {record['pin_roundtrip']}"
            )
        record["status"] = "ok"
        if common.polishes(args.backend, regime, args.no_polish):
            # The record stays ok whatever becomes of the polish: it keeps
            # the searches' picks unless a move was accepted and checked,
            # and nothing else computed on the GPU meanwhile. (The polish
            # samples its own stretch of this job for foreign work, inside
            # the job's sampling, and discards itself when those samples
            # speak against it: polish.sampled_for_foreign_work.)
            record = polish.polished(
                record,
                expected=expected,
                rtol=args.rtol,
                atol=args.atol,
                stochastic=args.stochastic,
                inductor=args.inductor,
            )
    except Exception:
        record["error"] = traceback.format_exc()
    finally:
        record["wall_s"] = round(time.monotonic() - started, 1)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repro_id")
    parser.add_argument(
        "--shape",
        default=None,
        help="shape hash (default: the repro's selection.json point, else its first)",
    )
    parser.add_argument(
        "--backend",
        required=True,
        choices=common.PORT_BACKENDS,
        help="the Helion backend; with the suffix _fast_math, the port's "
        "fast-math mode on it (every kernel built with Helion's fast_math "
        "setting), which has a record of its own",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument(
        "--regime",
        choices=common.REGIMES,
        default=None,
        help="how the searches time their candidates: 'port' times a kernel "
        "that runs behind earlier kernels of its port behind those kernels "
        "(the L2 state the port runs it in); 'alone' times every kernel alone "
        "after an L2 flush, as autotunes did before the regime existed "
        "(default: port for --backend cute, alone for triton, whose "
        "event-timed searches were not measured in the port regime)",
    )
    parser.add_argument(
        "--cache-policy",
        choices=("port", "tuned"),
        default="port",
        help="which cache hints a port's kernels keep: 'port' times the tuned "
        "port with its kernels' load and store hints taken away in a few "
        "forms and keeps the fastest (the port regime only; cache_policy.py); "
        "'tuned' leaves that pass out, and the grid forms, which pin loads "
        "(the polish behind the passes still moves cache hints: --no-polish)",
    )
    parser.add_argument(
        "--launch-policy",
        choices=("port", "tuned"),
        default="port",
        help="how a port's kernels launch behind one another: 'port' times "
        "the tuned port in a few dependent-launch forms and keeps the fastest "
        "(the port regime only; launch_policy.py); 'tuned' keeps the launch "
        "keys the searches picked, as the port regime did before, and leaves "
        "out the grid forms, which set launch keys",
    )
    parser.add_argument(
        "--grid-policy",
        choices=("port", "tuned"),
        default="port",
        help="whether a port's kernels that run side by side walk their tiles "
        "from persistent CTAs and pin their loads: 'port' times the tuned "
        "port in those forms where a kernel is launched to detach and keeps "
        "the fastest (the port regime only; grid_policy.py); 'tuned' leaves "
        "that pass out (the polish behind the passes still moves cache "
        "hints: --no-polish)",
    )
    parser.add_argument(
        "--no-polish",
        action="store_true",
        help="end with the searches and the port's cache, launch and grid "
        "forms: no polish of the cache hints on the port's own time "
        "(polish.py; it runs on the CuTe backend, a port's fast-math mode "
        "included, in the port regime)",
    )
    args = parser.parse_args()
    if common.fast_math_mode(args.backend):
        # For the whole job: the searches' workers and the record's ``env``
        # see the setting that ``load_port`` builds the kernels with.
        os.environ["HELION_FAST_MATH"] = "1"
    activity: dict[str, Any] = {}
    with common.watch_foreign_gpu_activity(activity):
        record = run(args)
    record.update(activity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(args.output, record)
    print(f"{record['status']} {args.repro_id} {args.backend} -> {args.output}")
    if record["status"] != "ok":
        print(record.get("error", ""), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
