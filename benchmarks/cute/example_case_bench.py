"""Time one example-catalogue case with a pinned, default, or autotuned config.

Companion to ``compare_example_backends.py``: the same inputs, references,
tolerances and CUDA-graph timer, but one (module, shape, case, provider, impl)
per process so configs can be pinned independently per implementation.

  python benchmarks/cute/example_case_bench.py --module rope --shape 2 \
      --case 00_forward --provider cute --mode default
  python benchmarks/cute/example_case_bench.py --module rope --shape 2 \
      --case 00_forward --provider cute --pin-from <sweep raw record>.json
  python benchmarks/cute/example_case_bench.py --module rope --shape 2 \
      --case 00_forward --provider triton --mode autotune --effort full
  python benchmarks/cute/example_case_bench.py --module rope --shape 2 \
      --case 00_forward --provider baselines --impl torch.compile
  python benchmarks/cute/example_case_bench.py --module paged_attention \
      --shape 3 --provider cute --mode default --drop-configs

``--pin KERNEL=JSON`` pins one Helion kernel to a config. KERNEL is the name
``bound_kernels`` gives it (``examples.<module>.<fn>``, or
``examples.linear.linear_attention_engine.<fn>`` for a kernel of the
linear-attention examples) or any dotted suffix of that, down to the bare
function name; the module's own name (``helion._testing.examples.<module>.<fn>``,
``helion.experimental.linear_attention.<fn>``), under which some saved records
list a kernel, names the same kernel.
``--pin-from`` takes a saved record (a ``raw/NNNNN.json`` of
``compare_example_backends.py run`` or this tool's ``--json``) and pins every
kernel it lists: to the configs its ``bound_kernels`` ran, else to the winners
of its searches (``autotunes[*].selected_config``). Pins apply under
``--provider cute`` and ``triton``, where one that reached no kernel the case
ran stops the run. HELION_BACKEND is set from ``--provider`` before the
example is imported.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # A flag this tool does not have is an error, not a prefix of one it has.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--module", required=True)
    parser.add_argument(
        "--shape",
        required=True,
        type=int,
        help="Shape index of the module (see example_cases.shape_count)",
    )
    parser.add_argument("--case", default="00_forward")
    parser.add_argument(
        "--provider", default="cute", choices=["cute", "triton", "baselines"]
    )
    parser.add_argument(
        "--impl", default="helion", help="Kernel name or baseline name in the case"
    )
    parser.add_argument(
        "--mode",
        default="default",
        choices=["default", "autotune", "pinned"],
        help="default: autotune_effort='none', so a kernel runs the config "
        "or configs the example gives it and, without one, the config_spec "
        "default; autotune: fresh search; pinned: use --pin/--pin-from "
        "(implied when either is given)",
    )
    parser.add_argument("--effort", default="full", help="Autotune effort")
    parser.add_argument("--seed", type=int, default=None, help="Autotune seed")
    parser.add_argument(
        "--drop-configs",
        action="store_true",
        help="Clear the configs= lists of the example's decorators "
        "(examples/paged_attention.py lists four), so that --mode default "
        "runs the config_spec default instead of one of them; --mode "
        "autotune sets the lists aside by itself and searches the whole "
        "space with or without this flag",
    )
    parser.add_argument("--pin", action="append", default=[], metavar="KERNEL=JSON")
    parser.add_argument("--pin-from", type=Path, default=None)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument(
        "--kernel-profile",
        action="store_true",
        help="Also run torch.profiler over --reps eager calls and report the "
        "median per-call sum of GPU kernel durations as kernel_us (with a "
        "per-kernel breakdown on stderr)",
    )
    parser.add_argument(
        "--graph-calls",
        type=int,
        default=0,
        help="Also time one CUDA graph holding this many back-to-back calls "
        "(graph_calls_ms) and, when one replay takes < 400 us, a graph grown "
        "until it does (graph_long_ms; event times are quantized to 1.953 us)",
    )
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument(
        "--no-bench",
        action="store_true",
        help="Skip the cold-L2 interleaved_bench measurement (bench_ms)",
    )
    parser.add_argument("--print-code", action="store_true")
    parser.add_argument("--json", type=Path, default=None, help="Write result here")
    return parser.parse_args(argv)


def configure_environment(args: argparse.Namespace) -> None:
    backend = args.provider if args.provider in {"cute", "triton"} else "triton"
    os.environ["HELION_BACKEND"] = backend
    os.environ.setdefault("HELION_BENCHMARK_CUDAGRAPH", "1")
    os.environ.pop("HELION_FORCE_AUTOTUNE", None)
    if args.pin or args.pin_from is not None:
        args.mode = "pinned"
    if args.mode == "autotune":
        os.environ["HELION_AUTOTUNE_EFFORT"] = args.effort
        os.environ["HELION_FORCE_AUTOTUNE"] = "1"
        # Same regime as the catalogue's autotunes: a flush, then a
        # back-to-back batch of calls, like the harness's 16-call graph.
        os.environ.setdefault("HELION_AUTOTUNE_L2_FLUSH", "replay")
        if args.seed is not None:
            os.environ["HELION_AUTOTUNE_RANDOM_SEED"] = str(args.seed)
    else:
        # Construct kernels with a real effort so the CuTe structural policy is
        # the one the autotuner would use; the config is pinned afterwards.
        os.environ.setdefault("HELION_AUTOTUNE_EFFORT", "full")
    if args.print_code:
        os.environ["HELION_PRINT_OUTPUT_CODE"] = "1"


def example_kernels(module: str) -> dict[str, Any]:
    from benchmarks.cute.example_baselines import live_example_kernels

    found = live_example_kernels()
    if not found:
        raise RuntimeError(f"No Helion kernels imported for examples/{module}.py")
    return found


def pin_identity(name: str) -> str:
    """The identity ``live_example_kernels`` gives the kernel a pin names.

    Saved records also list a kernel under its function's module:
    ``helion._testing.examples.<module>.<fn>`` for an example and
    ``helion.experimental.linear_attention.<fn>`` for the engine of the
    linear-attention examples. Other names are returned as they are."""
    from benchmarks.cute.example_baselines import LINEAR_ENGINE_IDENTITY
    from benchmarks.cute.example_baselines import LINEAR_ENGINE_MODULE

    from helion._testing import EXAMPLES_PACKAGE

    for module, identity in (
        (EXAMPLES_PACKAGE, "examples"),
        (LINEAR_ENGINE_MODULE, LINEAR_ENGINE_IDENTITY),
    ):
        if name.startswith(f"{module}."):
            return identity + name.removeprefix(module)
    return name


def pin_configs(
    args: argparse.Namespace, kernels: dict[str, Any]
) -> dict[str, list[str]]:
    """Pin the kernels that ``--pin``/``--pin-from`` name; returns, per pin,
    the kernels it reached (for ``pinned_kernels_run``)."""
    import helion

    # A record lists one config per bound kernel (specialization); a backward
    # case binds the same kernel several times (forward, each gradient) with
    # configs that need not be valid for each other's specialization, so every
    # distinct config is pinned and Helion's finite search picks per binding.
    pins: dict[str, list[dict]] = {}
    if args.pin_from is not None:
        record = json.loads(args.pin_from.read_text())
        for bound in record.get("bound_kernels") or []:
            distinct = list(dict.fromkeys(c for c in bound["configs"] if c))
            if distinct:
                pins[bound["kernel"]] = [json.loads(c) for c in distinct]
        if not pins:
            # A sweep record that lists no kernel still has the winner of
            # each search it ran, as a dict under the bare function name.
            for search in record.get("autotunes") or []:
                if search.get("selected_config") is not None:
                    pins.setdefault(search["kernel_name"], []).append(
                        search["selected_config"]
                    )
    for item in args.pin:
        name, _, text = item.partition("=")
        pins.setdefault(name, []).append(json.loads(text))
    applied: dict[str, list[str]] = {}
    # Several pins can reach one kernel (its bare and its full name, ``name``
    # and ``name@2`` of one record): it takes the distinct configs of all.
    reached: dict[str, list[dict]] = {}
    for name, configs in pins.items():
        # ``name@2`` marks a second kernel built from the same function; every
        # kernel of that function takes the pin, and a pin read from a record
        # that named the kernel ``name@2`` (which kernel gets the suffix
        # depends on the collector's order) applies the same way. A pin
        # names a function by its identity or by a dotted suffix of it, down
        # to the bare function name of an ``autotunes`` entry.
        base = pin_identity(name.split("@")[0])
        matches = [
            k
            for k in kernels
            if (function := k.split("@")[0]) == base or function.endswith(f".{base}")
        ]
        if not matches:
            raise ValueError(f"Pin {name!r} matches nothing among {list(kernels)}")
        applied[name] = matches
        for match in matches:
            distinct = reached.setdefault(match, [])
            for config in configs:
                if config not in distinct:
                    distinct.append(config)
    for match, configs in reached.items():
        kernels[match].configs = [helion.Config(**c) for c in configs]
        for config in configs:
            print(f"pinned {match}: {json.dumps(config)}", file=sys.stderr)
    if not applied:
        raise SystemExit(
            "--mode pinned pinned no kernel: the record has no bound_kernels "
            "configs and no autotunes winner, and no --pin was given (a full "
            "autotune would run instead)"
        )
    return applied


@contextlib.contextmanager
def pinned_kernels_run(
    applied: dict[str, list[str]], kernels: dict[str, Any]
) -> Iterator[None]:
    """Stop when a pin reached none of the kernels used in the block: the
    candidate's preparation and first call.

    A pin can only name a kernel that exists, so ``live_example_kernels``
    builds every cached factory of the example before the first call, the
    ones the example does not use under this backend included
    (examples/nvfp4_gemv.py launches its Triton bodies under Triton and its
    CuTe bodies under CuTe). A pin for such a kernel is accepted and changes
    nothing: the case launches another kernel, with that kernel's own config.

    The kernels used are the ones entered in the block, by a call or by
    ``bind`` (autodiff binds). A kernel's ``_bound_kernels`` do not tell: a
    binding that is made afresh for every call is not kept there, and one of
    the reference's call is. The answer comes after the first call, so a
    launched kernel without a pin or a config of its own has run its autotune
    search by then.
    """
    if not applied:
        yield
        return
    import helion

    used: dict[int, object] = {}

    def recording(enter: Callable) -> Callable:
        def record(kernel: object, /, *args: object, **kwargs: object) -> object:
            used[id(kernel)] = kernel
            return enter(kernel, *args, **kwargs)

        return record

    with (
        patch.object(helion.Kernel, "__call__", recording(helion.Kernel.__call__)),
        patch.object(helion.Kernel, "bind", recording(helion.Kernel.bind)),
    ):
        yield
    ran = sorted(name for name, kernel in kernels.items() if id(kernel) in used)
    for name, matches in applied.items():
        if not set(ran).intersection(matches):
            raise SystemExit(
                f"Pin {name!r} was applied to {matches}, which the case did "
                f"not run (it ran {ran}): the timing would not be of the "
                "pinned config"
            )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_environment(args)
    from benchmarks.cute import example_baselines as baseline
    from benchmarks.cute.example_cases import collect
    from benchmarks.cute.example_cases import shape_count
    import torch
    from torch.utils._pytree import tree_map_only

    if not 0 <= args.shape < shape_count(args.module):
        raise SystemExit(
            f"--shape {args.shape} out of range: {args.module} has "
            f"{shape_count(args.module)} shapes"
        )
    torch.cuda.set_device(0)
    cases = collect(args.module, args.shape)
    case = next(c for c in cases if c.name == args.case)
    case = case.for_impl(args.provider, args.impl)
    torch.set_grad_enabled(case.mode == "backward")
    # Only a Helion reading scans the process for the example's kernels.
    kernels: dict[str, Any] = {}
    applied: dict[str, list[str]] = {}
    if args.provider in {"cute", "triton"}:
        kernels = example_kernels(args.module)
        if args.drop_configs:
            for kernel in kernels.values():
                kernel.configs = []
        if args.mode == "pinned":
            applied = pin_configs(args, kernels)
        elif args.mode == "default":
            for kernel in kernels.values():
                kernel.settings.autotune_effort = "none"
    expected = baseline.make_callable(next(iter(case.baselines.values())), case)()
    expected = tree_map_only(torch.Tensor, lambda t: t.detach().clone(), expected)
    output_dtype = case.output_dtypes.get(f"{args.provider}:{args.impl}")
    if args.provider == "baselines":
        candidate = baseline.baseline_factories(case)[args.impl]()
        if isinstance(candidate, baseline.PreparedCandidate):
            print(f"baseline details: {candidate.details}", file=sys.stderr)
            candidate = candidate.fn
    else:
        candidate = case.kernels[args.impl]
    with pinned_kernels_run(applied, kernels):
        call = baseline.make_callable(candidate, case)
        started = time.monotonic()
        actual = call()
        torch.cuda.synchronize()
        first_call_s = time.monotonic() - started
    baseline.assert_correct(actual, expected, case, output_dtype=output_dtype)
    result: dict[str, Any] = {
        "module": args.module,
        "shape": args.shape,
        "case": args.case,
        "provider": args.provider,
        "impl": args.impl,
        "mode": args.mode,
        "description": case.description,
        "first_call_seconds": first_call_s,
        "eager_correctness": "pass",
    }
    if args.no_graph:
        # Eager readings only: no graph is timed, so the graph dispatch
        # warm-up is not run and the record says so.
        result["graph_state_warmup"] = "not run (--no-graph: eager readings only)"
        torch.cuda.synchronize()
        runs = [baseline._event_ms(call) for _ in range(args.reps)]
        result.update(event_ms=statistics.median(runs), event_runs_ms=runs)
    else:
        # Every timed reading of this process, the 16-call graph included,
        # is taken in the steady dispatch state (``graph_state_warmup`` in
        # the record; HELION_BENCHMARK_GRAPH_WARMUP=0 measures the fast one).
        result["graph_state_warmup"] = baseline.graph_state_warmup()
        result.update(
            baseline.measure(
                call,
                args.reps,
                expected,
                case,
                output_dtype=output_dtype,
                graph_nodes=args.kernel_profile,
            )
        )
    if args.kernel_profile:
        result.update(baseline.kernel_profile(call, max(args.reps, 20)))
    # A call the CUDA graph capture rejected (``graph_capturable`` False, a
    # host synchronization) is not captured again for the batched and cold
    # readings: a second capture fails the same way, and the comparison
    # worker keeps such a baseline eager-only. Its ``event_ms`` stands.
    graph = not args.no_graph and result["graph_capturable"]
    if args.graph_calls > 1 and graph:
        result.update(
            baseline.measure_batched(
                call,
                args.reps,
                args.graph_calls,
                expected,
                case,
                output_dtype=output_dtype,
            )
        )
    if graph and not args.no_bench:
        # Secondary: the autotuner's cold-L2 regime (bench_ms).
        result.update(baseline.measure_cold(call, args.reps))
    if args.provider in {"cute", "triton"}:
        result["bound_kernels"] = baseline.active_kernel_configs()
        for bound in result["bound_kernels"]:
            for config in bound["configs"]:
                print(f"config {bound['kernel']}: {config}", file=sys.stderr)
    summary = {
        k: v
        for k, v in result.items()
        if k
        in {
            "bench_ms",
            "bench_error",
            "event_ms",
            "graph_capturable",
            "graph_ms",
            "graph_error",
            "graph_calls_ms",
            "graph_long_ms",
            "graph_long_calls",
            "graph_calls_error",
            "kernel_us",
            "first_call_seconds",
        }
    }
    print(
        f"RESULT {args.module}/{args.case}/s{args.shape} {args.provider}:{args.impl} "
        f"[{args.mode}] {json.dumps(summary)}"
    )
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
