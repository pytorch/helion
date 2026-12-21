"""Time the packed MXFP8 GEMM of ``pretuned_kernels/mxfp8_gemm_cute`` against
``torch._scaled_mm`` (cuBLASLt) and DeepGEMM's ``fp8_gemm_nt``: one (M, N, K)
shape and one Helion config per process.

The timer follows tritonbench's cold-L2 graph timer, which
``pretuned_kernels/mxfp8_gemm*`` report with, at one graph length for every
implementation: a CUDA graph of ``--graph-calls`` (L2 clear, call) pairs,
less a graph of as many clears, per call. Thousands of calls per reading are
what a kernel of a few microseconds needs (a pair of CUDA events around one
replay reads in steps of about 2 us on a B200), and the length has to be the
same for all. tritonbench sizes each implementation's graph from an eager
estimate, which includes the host's time in the call, so two implementations
whose launches cost the host differently are timed on graphs of different
lengths, and the reading depends on the length: on a B200 at 8 x 8192 x 1280
the same kernel read 7.0 us at 250 calls, 7.8 us at 1000, 6.5 us at 2000 and
5.5 us from 8000 on. The default of 8000 calls is where the readings settle.
The implementations take turns replaying (``balanced_order``), each beside a
replay of the clears, so drift hits every side equally; the record keeps
every round. ``--published-rounds`` adds readings of the timer as published
(``pretuned_kernels/_bench.bench_cudagraph``, its own lengths) for
reference; only they need tritonbench (see
``.github/workflows/benchmark_pretuned.yml``).

  # the shipped per-shape table
  python benchmarks/cute/mxfp8_gemm_bench.py --shape 8,8192,1280 --mode pretuned \
      --json out.json
  # a cold full search (a fresh seed, no cached result read), which writes the
  # config it selects
  python benchmarks/cute/mxfp8_gemm_bench.py --shape 8,8192,1280 --mode autotune \
      --seed 1234 --config-out picked.json --json autotune.json
  # that config, pinned, in a process of its own
  python benchmarks/cute/mxfp8_gemm_bench.py --shape 8,8192,1280 --mode pinned \
      --config-file picked.json --json after.json

Every implementation computes on input sets of its own (``--rotate-inputs N``
of them, called in turn inside the graph): a load that asks L2 to keep its
lines (an evict-last hint) reads them warm from a replay of the same tensors,
which the L2 clear does not undo, and would warm another implementation's
reads of them as well. ``--impls`` names the implementations to build and
time. ``HELION_DEEPGEMM_ROOT`` names a built DeepGEMM checkout; without one
(and without an installed ``deep_gemm``) the DeepGEMM column is left out.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from types import ModuleType

    import helion

REPO_ROOT = Path(__file__).resolve().parents[2]
ENTRY = REPO_ROOT / "pretuned_kernels" / "mxfp8_gemm_cute" / "mxfp8_gemm_cute.py"
BENCH = REPO_ROOT / "pretuned_kernels" / "_bench.py"
IMPLEMENTATIONS = ("helion", "torch", "deepgemm")


def parse_shape(value: str) -> tuple[int, int, int]:
    parts = tuple(int(part) for part in value.split(","))
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("a shape is M,N,K")
    return parts[0], parts[1], parts[2]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", required=True, type=parse_shape, help="M,N,K")
    parser.add_argument(
        "--mode",
        default="pretuned",
        choices=["pretuned", "pinned", "default", "autotune"],
        help="pretuned: the shipped per-shape table; pinned: --config-file; "
        "default: the backend's default config; autotune: a cold search",
    )
    parser.add_argument("--config-file", type=Path, help="JSON config (pinned)")
    parser.add_argument("--config-out", type=Path, help="Write the config used")
    parser.add_argument("--effort", default="full", help="Autotune effort")
    parser.add_argument("--seed", type=int, help="Autotune random seed")
    parser.add_argument(
        "--impls",
        default=",".join(IMPLEMENTATIONS),
        help="Comma-separated subset of " + ", ".join(IMPLEMENTATIONS),
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument(
        "--graph-calls",
        type=int,
        default=8000,
        help="Calls per timed graph, the same for every implementation",
    )
    parser.add_argument(
        "--published-rounds",
        type=int,
        default=0,
        help="Readings of the published timer (its own graph lengths) to add",
    )
    parser.add_argument("--rotate-inputs", type=int, default=1)
    parser.add_argument("--thermal-warmup-ms", type=int, default=2000)
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--print-code", action="store_true")
    parser.add_argument("--json", type=Path, help="Write the record here")
    args = parser.parse_args(argv)
    if args.mode == "pinned" and args.config_file is None:
        parser.error("--mode pinned needs --config-file")
    args.impls = tuple(dict.fromkeys(args.impls.split(",")))
    unknown = set(args.impls) - set(IMPLEMENTATIONS)
    if unknown:
        parser.error(f"unknown implementations: {sorted(unknown)}")
    if args.mode != "pretuned" and "helion" not in args.impls:
        parser.error(f"--mode {args.mode} is a Helion config: --impls needs helion")
    if args.config_out is not None and "helion" not in args.impls:
        parser.error("--config-out writes Helion's config: --impls needs helion")
    for option in ("rounds", "graph_calls", "rotate_inputs"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be at least 1")
    if args.published_rounds < 0:
        parser.error("--published-rounds must not be negative")
    return args


def configure_environment(args: argparse.Namespace) -> None:
    """Before helion is imported: the search's settings, and none of the
    caller's that would replace the config the mode names. An inherited
    effort of ``none`` would run the shipped table's kernel at its default
    config; ``HELION_SKIP_CACHE`` or an ``HELION_AOT_MODE`` of collection or
    measurement would search instead of reading the table; and a table in
    ``HELION_HEURISTIC_DIR`` is found ahead of the shipped one."""
    os.environ.pop("HELION_FORCE_AUTOTUNE", None)
    os.environ.pop("HELION_AUTOTUNE_EFFORT", None)
    if args.mode == "pretuned":
        for name in ("HELION_SKIP_CACHE", "HELION_AOT_MODE", "HELION_HEURISTIC_DIR"):
            os.environ.pop(name, None)
    # Candidates are a few microseconds: time them as graph replays, each
    # behind an L2 clear, as this benchmark does.
    os.environ.setdefault("HELION_BENCHMARK_CUDAGRAPH", "1")
    if args.mode == "autotune":
        os.environ["HELION_FORCE_AUTOTUNE"] = "1"
        os.environ["HELION_AUTOTUNE_EFFORT"] = args.effort
        if args.seed is not None:
            os.environ["HELION_AUTOTUNE_RANDOM_SEED"] = str(args.seed)
    if args.print_code:
        os.environ["HELION_PRINT_OUTPUT_CODE"] = "1"


def gpu_state() -> dict[str, str]:
    """What nvidia-smi says of the visible GPU, for the record."""
    fields = "index,name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    proc = subprocess.run(
        [
            "nvidia-smi",
            f"--id={visible}",
            f"--query-gpu={fields}",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    values = [value.strip() for value in proc.stdout.strip().split(",")]
    return dict(zip(fields.split(","), values, strict=False))


def git_revision(root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def rotating(calls: list[Callable[[], object]]) -> Callable[[], None]:
    """One call that runs an implementation's input sets in turn, so that no
    two consecutive calls of a captured graph read the same tensors."""
    position = 0

    def call() -> None:
        nonlocal position
        calls[position % len(calls)]()
        position += 1

    return call


def equal_length_rounds(
    calls: Sequence[Callable[[], object]],
    graph_calls: int,
    rounds: int,
    order: Callable[[int, int], tuple[int, ...]],
) -> list[list[float]]:
    """Per call, ``rounds`` cold-L2 readings in microseconds: a replay of a
    graph of ``graph_calls`` (L2 clear, call) pairs less a replay of a graph
    of as many clears, per pair. Every call's graph has the same length."""
    import torch
    import triton

    cache = triton.runtime.driver.active.get_empty_cache_for_benchmark()  # pyrefly: ignore[missing-attribute]

    def capture(call: Callable[[], object] | None) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(graph_calls):
                cache.zero_()
                if call is not None:
                    call()
        torch.cuda.synchronize()
        return graph

    def replay_ms(graph: torch.cuda.CUDAGraph) -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    readings: list[list[float]] = [[] for _ in calls]
    with torch.cuda.stream(torch.cuda.Stream()):
        cache.zero_()
        for call in calls:
            call()
        torch.cuda.synchronize()
        clears = capture(None)
        graphs = [capture(call) for call in calls]
        for graph in (clears, *graphs):
            graph.replay()
        torch.cuda.synchronize()
        for sample in range(rounds):
            for index in order(sample, len(calls)):
                clear_ms = replay_ms(clears)
                total_ms = replay_ms(graphs[index])
                readings[index].append((total_ms - clear_ms) * 1000 / graph_calls)
    return readings


def build_kernel(args: argparse.Namespace, entry: ModuleType) -> helion.Kernel:
    import helion

    if args.mode == "pretuned":
        return entry.mxfp8_gemm_cute
    settings: dict[str, Any] = {
        "backend": "cute",
        "static_shapes": True,
        "ignore_warnings": [helion.exc.TensorOperationInWrapper],
    }
    if args.mode == "pinned":
        settings["config"] = helion.Config(**json.loads(args.config_file.read_text()))
    elif args.mode == "default":
        settings["autotune_effort"] = "none"
    else:
        settings["autotune_effort"] = args.effort
    return helion.kernel(entry.mxfp8_gemm_cute.fn, **settings)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_environment(args)
    import torch

    import helion
    from helion._testing import import_path
    from helion.autotuner.benchmarking import steady_graph_dispatch

    entry = import_path(ENTRY)
    bench = import_path(BENCH)
    kernel = build_kernel(args, entry)
    m, n, k = args.shape
    record: dict[str, Any] = {
        "shape": [m, n, k],
        "mode": args.mode,
        "impls": list(args.impls),
        "rounds": args.rounds,
        "graph_calls": args.graph_calls,
        "rotate_inputs": args.rotate_inputs,
        "seed": args.seed,
        "effort": args.effort if args.mode == "autotune" else None,
        "helion_revision": git_revision(REPO_ROOT),
        "helion_file": helion.__file__,
        "torch": torch.__version__,
        "gpu_before": gpu_state(),
        "argv": list(sys.argv),
    }

    # Input sets of its own for every implementation.
    sets = {
        name: [
            entry.make_inputs(m, n, k, seed=index * args.rotate_inputs + turn)
            for turn in range(args.rotate_inputs)
        ]
        for index, name in enumerate(args.impls)
    }
    calls: dict[str, list[Callable[[], object]]] = {}
    if "helion" in args.impls:
        first_args = sets["helion"][0][0]
        torch.cuda.synchronize()
        started = time.monotonic()
        if args.mode == "autotune":
            kernel.autotune(first_args, force=True)
        first_result = kernel(*first_args)
        torch.cuda.synchronize()
        record["first_call_s"] = time.monotonic() - started
        torch.testing.assert_close(
            first_result,
            entry.reference_mxfp8_gemm(
                first_args[0], first_args[1], *sets["helion"][0][1]
            ),
            atol=2e-2,
            rtol=1.6e-2,
        )
        used = kernel.bind(first_args)._implicit_config()
        assert used is not None, "the first call leaves the kernel with a config"
        record["config"] = json.loads(used.to_json())
        calls["helion"] = [
            lambda kernel_args=kernel_args: kernel(*kernel_args)
            for kernel_args, _ in sets["helion"]
        ]
    for name in args.impls:
        if name == "helion":
            continue
        built = [
            call
            for kernel_args, unpacked in sets[name]
            for _, call in entry.baselines(kernel_args, unpacked, only=(name,))
        ]
        if built:
            calls[name] = built
    record["missing"] = [name for name in args.impls if name not in calls]
    if not calls:
        raise SystemExit(
            f"none of the implementations asked for is available: {args.impls}"
        )
    for name, built in calls.items():
        for call, (kernel_args, unpacked) in zip(built, sets[name], strict=True):
            torch.testing.assert_close(
                call(),
                entry.reference_mxfp8_gemm(kernel_args[0], kernel_args[1], *unpacked),
                atol=2e-2,
                rtol=1.6e-2,
            )
    # Only a config whose results passed the checks is written.
    if args.config_out is not None:
        args.config_out.parent.mkdir(parents=True, exist_ok=True)
        args.config_out.write_text(json.dumps(record["config"], indent=1) + "\n")

    if not args.no_timing:
        names = list(calls)
        timed = [rotating(calls[name]) for name in names]
        # A fresh process replays graphs with shorter gaps between their
        # kernels until it has launched on a few side streams: reach the
        # state every later graph runs in before the first one is timed.
        record["graph_dispatch"] = steady_graph_dispatch()
        bench.thermal_warmup(args.thermal_warmup_ms)
        rounds = dict(
            zip(
                names,
                equal_length_rounds(
                    timed, args.graph_calls, args.rounds, bench.balanced_order
                ),
                strict=True,
            )
        )
        if args.published_rounds:
            published: dict[str, list[float]] = {name: [] for name in names}
            for sample in range(args.published_rounds):
                for index in bench.balanced_order(sample, len(names)):
                    reading = bench.bench_cudagraph(timed[index], rep=100)
                    published[names[index]].append(reading * 1000)
            record["published_rounds_us"] = published
            record["published_median_us"] = {
                name: statistics.median(values) for name, values in published.items()
            }
        record["rounds_us"] = rounds
        record["median_us"] = {
            name: statistics.median(values) for name, values in rounds.items()
        }
        record["min_us"] = {name: min(values) for name, values in rounds.items()}
        helion_us = record["median_us"].get("helion")
        if helion_us is not None:
            record["ratio"] = {
                name: value / helion_us
                for name, value in record["median_us"].items()
                if name != "helion"
            }
        record["gpu_after"] = gpu_state()
        cells = "  ".join(f"{name} {record['median_us'][name]:.2f}us" for name in names)
        print(f"{m}x{n}x{k}: {cells}  ratios {record.get('ratio')}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
