"""Compare the non-distributed examples with ATen, Triton, CuTe and baselines.

Run ``--help`` for the CLI. Optional baseline packages are used when installed;
their failures remain in the result. Each implementation gets a fresh process
and private compiler caches. FULL searches have no time or generation budget.
This is a comparison tool, not the historical hillclimb qualification protocol.

Record statuses: ``ok`` (measured and correct; a baseline that synchronizes
with the host carries ``graph_capturable: false`` with its eager ``event_ms``
only and ``graph_ms: null``), ``error`` (a failed computation, correctness
check or measurement; the traceback is in ``error``), ``reference_error`` (the
case's reference produced NaN values, so no implementation could be
checked), ``baseline_unavailable`` (a baseline that cannot run here: missing
optional package, no library kernel for these inputs, no fullgraph
``torch.compile`` of a data-dependent reference, or a baseline worker that died
with ``returncode``), ``process_error`` (a Helion or inventory worker that
died) and ``skipped`` (an inventory for a shape index the module does not
define).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from datetime import timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA = "example-backend-comparison-v1"
# A single-call CUDA-graph replay carries the graph launch latency quantized
# to ~2 us steps, so kernels under a few tens of microseconds all read alike.
# The primary latency is the per-call time of one graph holding this many
# back-to-back calls, measured after a sustained pre-run so a power-capped GPU
# sits at its steady clock (readings then agree to ~0.3% across processes,
# while the L2-flushing cold bench swings 6-12% with the clock state). The
# single-call replay time and the autotuner's cold bench stay as diagnostics.
GRAPH_CALLS = 16
# The providers a run compares; a worker additionally accepts "inventory".
PROVIDERS = ("cute", "triton", "baselines")


def _case_impls(case: dict[str, Any], provider: str) -> list[str]:
    """The implementation names a case offers under ``provider``."""
    return case["baselines"] if provider == "baselines" else case["kernels"]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def worker(args: argparse.Namespace) -> None:
    from benchmarks.cute import example_baselines as baseline
    from benchmarks.cute.example_cases import collect
    from benchmarks.cute.example_cases import shape_count
    import torch
    from torch.utils._pytree import tree_leaves
    from torch.utils._pytree import tree_map_only

    from helion.autotuner.metrics import register_post_autotune_hook

    result: dict[str, Any] = {
        "module": args.module,
        "shape": args.shape,
        "case": args.case,
        "provider": args.provider,
        "impl": args.impl,
        "status": "error",
        "autotune_seed": args.seed,
    }
    started = time.monotonic()
    try:
        torch.cuda.set_device(0)
        if args.provider == "inventory" and args.shape >= shape_count(args.module):
            result.update(status="skipped", cases=[])
            return
        cases = collect(args.module, args.shape)
        if args.provider == "inventory":
            result.update(
                status="ok",
                cases=[
                    {
                        "name": case.name,
                        "kernels": list(case.kernels),
                        "baselines": list(baseline.baseline_factories(case)),
                    }
                    for case in cases
                ],
            )
            return
        case = next(case for case in cases if case.name == args.case)
        case = case.for_impl(args.provider, args.impl)
        torch.set_grad_enabled(case.mode == "backward")
        result.update(
            input_seed=20260911 + args.shape,
            args=baseline.metadata(case.args),
            captured_inputs=baseline.captured_metadata(case.kernels),
            description=case.description,
            mode=case.mode,
            rtol=case.rtol,
            atol=case.atol,
            check=case.check,
            device=torch.cuda.get_device_name(0),
        )
        reference_name, reference_fn = next(iter(case.baselines.items()))
        expected = baseline.make_callable(reference_fn, case)()
        expected = tree_map_only(torch.Tensor, lambda t: t.detach().clone(), expected)
        if any(
            isinstance(leaf, torch.Tensor) and torch.isnan(leaf).any()
            for leaf in tree_leaves(expected)
        ):
            # Every provider of this cell would otherwise fail its accuracy
            # check against a NaN; name the reference instead.
            result["status"] = "reference_error"
            raise RuntimeError(
                f"The reference baseline {reference_name!r} produced NaN values; "
                "no provider can be checked against it"
            )
        output_dtype = case.output_dtypes.get(f"{args.provider}:{args.impl}")
        result.update(
            reference_output=baseline.metadata(expected),
            output_contract=baseline.output_contract(
                expected, output_dtype=output_dtype
            ),
            reference_note=case.reference_note,
        )
        autotunes: list[dict[str, Any]] = []
        register_post_autotune_hook(lambda metrics: autotunes.append(metrics.to_dict()))
        try:
            candidate = (
                baseline.baseline_factories(case)[args.impl]()
                if args.provider == "baselines"
                else case.kernels[args.impl]
            )
            if isinstance(candidate, baseline.PreparedCandidate):
                result["baseline_config"] = candidate.details
                candidate = candidate.fn
            call = baseline.make_callable(candidate, case)
            actual = call()
        except Exception as error:
            if args.provider == "baselines" and baseline.baseline_unavailable(error):
                result["status"] = "baseline_unavailable"
            raise
        result["output"] = baseline.metadata(actual)
        baseline.assert_correct(actual, expected, case, output_dtype=output_dtype)
        result["eager_correctness"] = "pass"
        result.update(
            baseline.measure(
                call, args.repetitions, expected, case, output_dtype=output_dtype
            )
        )
        # A baseline that synchronizes with the host cannot be replayed from
        # a CUDA graph: its record keeps the eager ``event_ms`` only and is
        # not compared with graph timings. Helion kernels must capture.
        eager_only = args.provider == "baselines" and not result["graph_capturable"]
        if not eager_only:
            result.update(
                baseline.measure_batched(
                    call,
                    args.repetitions,
                    GRAPH_CALLS,
                    expected,
                    case,
                    output_dtype=output_dtype,
                )
            )
            result.update(baseline.measure_cold(call, args.repetitions))
        actual = call()
        result["post_measurement_output"] = baseline.metadata(actual)
        baseline.assert_correct(actual, expected, case, output_dtype=output_dtype)
        result["post_measurement_correctness"] = "pass"
        result["autotunes"] = autotunes
        result["bound_kernels"] = baseline.active_kernel_configs()
        if args.provider in {"cute", "triton"} and any(
            kernel["backend"] != args.provider for kernel in result["bound_kernels"]
        ):
            raise RuntimeError("An example used a different Helion backend")
        if not eager_only and result.get("graph_correctness") != "pass":
            raise RuntimeError("CUDA graph measurement or correctness failed")
        # A batched graph that failed (its capture, or the output check of
        # the graph of GRAPH_CALLS calls or of the grown one) fails the job
        # as the single-call graph does. The record can still hold
        # ``graph_calls_ms``: the report would compare the whole row on that
        # field, or on ``bench_ms`` where the record has none.
        if result.get("graph_calls_error"):
            raise RuntimeError(
                f"A batched CUDA graph failed: {result['graph_calls_error']}"
            )
        result["status"] = "ok"
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        result["wall_seconds"] = time.monotonic() - started
        write_json(args.output, result)


# The documented opt-out of the graph dispatch warm-up (``graph_state_regime``)
# is the one HELION_* variable a sweep's workers inherit from the driver.
GRAPH_WARMUP_ENV = "HELION_BENCHMARK_GRAPH_WARMUP"


def graph_state_regime() -> str:
    """The CUDA graph dispatch state every job's readings are taken in (the
    per-job ``graph_state_warmup`` note records what actually ran); see
    ``example_baselines.graph_state_warmup``.  In the steady state each
    kernel node of a Helion-launched kernel costs ~0.35-0.4 us more than in a
    fresh process while torch's cuBLAS kernels barely change, so the
    ``cute_vs_*`` ratios of sub-10 us units read a few percent lower than in
    sweeps taken before the warm-up existed; compare sweeps of one regime.
    ``HELION_BENCHMARK_GRAPH_WARMUP=0`` in the driver's environment reaches
    the workers and measures the fast state instead."""
    from helion.runtime.settings import _env_get_bool

    if _env_get_bool(GRAPH_WARMUP_ENV, default=True):
        return (
            "steady: every timed reading after helion.autotuner.benchmarking."
            "steady_graph_dispatch (16 eager launches on side streams, the state "
            "any long-running PyTorch process runs in and the autotuner ranks in); "
            "Helion-launched kernel nodes read ~0.35-0.4 us slower per node than "
            "in a fresh process, torch's cuBLAS kernels barely"
        )
    return (
        f"fast: {GRAPH_WARMUP_ENV}=0, no warm-up; each job's first graphs replay "
        "in a fresh process's fast dispatch state and later ones may not"
    )


def worker_environment(
    gpu: str, provider: str, cache: Path, seed: int
) -> dict[str, str]:
    # Do not inherit an unrelated experiment's search budget, forced config,
    # kernel overrides, or backend setting. Optional package paths still work.
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("HELION_")
    }
    if GRAPH_WARMUP_ENV in os.environ:
        env[GRAPH_WARMUP_ENV] = os.environ[GRAPH_WARMUP_ENV]
    env.update(
        # ``gpu`` is the UUID the idle check resolved, or an index of
        # nvidia-smi's, which CUDA shares at best in this order.
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=gpu,
        HELION_BACKEND=provider if provider in {"cute", "triton"} else "triton",
        HELION_AUTOTUNE_EFFORT="full",
        HELION_FORCE_AUTOTUNE="1",
        HELION_AUTOTUNE_RANDOM_SEED=str(seed),
        HELION_BENCHMARK_CUDAGRAPH="1",
        # The catalogue times a 16-call back-to-back graph after an L2 flush;
        # the autotuner's "replay" mode measures candidates the same way.
        HELION_AUTOTUNE_L2_FLUSH="replay",
        HELION_CACHE_DIR=str(cache / "helion"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        CUTE_DSL_CACHE_DIR=str(cache / "cute"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        QUACK_CACHE_DIR=str(cache / "quack"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]),
    )
    return env


def check_gpu_idle(gpu: str, *, grace_seconds: float = 0.0) -> str:
    """Refuse to start a new worker while another GPU process is present."""
    query = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    uuids = query.stdout.strip().splitlines()
    if len(uuids) != 1:
        raise ValueError("--gpu must identify exactly one physical GPU")
    uuid = uuids[0]
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if any(
        line.split(",", 1)[0].strip() == uuid for line in processes.stdout.splitlines()
    ):
        if grace_seconds > 0:
            # A just-reaped worker's CUDA context can take a moment to go.
            time.sleep(min(grace_seconds, 5.0))
            return check_gpu_idle(gpu, grace_seconds=grace_seconds - 5.0)
        raise RuntimeError(f"GPU {gpu} is busy; existing results have been preserved")
    return uuid


def provenance(gpu: str) -> dict[str, Any]:
    import torch

    query = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=uuid,name,power.limit,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    uuid, name, power, driver = next(
        csv.reader(query.stdout.splitlines(), skipinitialspace=True)
    )
    versions = {"python": sys.version.split()[0], "cuda_runtime": torch.version.cuda}
    for package in ("torch", "triton", "nvidia-cutlass-dsl", "quack-kernels"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "gpu_properties": {
            "uuid": uuid,
            "name": name,
            "power_limit_w": float(power),
            "driver_version": driver,
        },
        "software": versions,
    }


def _require_default_sigchld() -> None:
    """Refuse to run workers with ``SIGCHLD`` ignored or handled (an ignored
    one is inherited from the process that started the driver): the system,
    or the handler, can then reap a worker before its session is signalled,
    which ``_wait_unreaped`` rests on."""
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise RuntimeError(
            "the comparison ends each worker's session before it reaps the "
            "worker, which needs the default SIGCHLD disposition"
        )


def _wait_unreaped(process: subprocess.Popen[bytes]) -> None:
    """Wait until ``process`` has exited and leave it unreaped.  A worker
    leads its session, so its process id names the group for as long as it
    is taken: until the worker is reaped (``process.wait()``) a signal to
    the group reaches its descendants and nobody else's processes.  With
    the default ``SIGCHLD`` (``_require_default_sigchld``) nothing else
    reaps it."""
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)


def run(args: argparse.Namespace) -> None:
    _require_default_sigchld()
    from benchmarks.cute.compare_attention_backends import _git_source_snapshot
    from benchmarks.cute.compare_attention_backends import _git_worktree_root_matches
    from benchmarks.cute.example_cases import MODULES

    modules = args.modules.split(",") if args.modules else MODULES
    if set(modules) - set(MODULES):
        raise ValueError(f"Unknown example modules: {set(modules) - set(MODULES)}")
    if len(set(modules)) != len(modules):
        raise ValueError("Duplicate example modules")
    shapes = [int(value) for value in args.shapes.split(",")]
    if not shapes or len(set(shapes)) != len(shapes) or min(shapes) < 0:
        raise ValueError("Shapes must be distinct non-negative workload indices")
    cases = set(args.cases.split(",")) if args.cases else set()
    providers = args.providers.split(",") if args.providers else list(PROVIDERS)
    if set(providers) - set(PROVIDERS) or len(set(providers)) != len(providers):
        raise ValueError(f"--providers must name distinct providers in {PROVIDERS}")
    impls = set(args.impls.split(",")) if args.impls else set()
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "raw"
    raw.mkdir()
    source = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source.stdout.strip()
        if source.returncode == 0 and _git_worktree_root_matches(REPO_ROOT)
        else None,
        "source_snapshot": _git_source_snapshot(
            REPO_ROOT, ("helion", "examples", "benchmarks/cute")
        ),
        "modules": modules,
        "cases": sorted(cases) or None,
        "providers": providers,
        "impls": sorted(impls) or None,
        "shapes": shapes,
        "gpu": args.gpu,
        # The previous holder of the GPU may have just exited: wait out its
        # departing CUDA context as ``execute`` does before each worker.
        "gpu_uuid": check_gpu_idle(args.gpu, grace_seconds=30.0),
        "effort": "full",
        "budget_seconds": None,
        "repetitions": args.repetitions,
        "autotune_seed": seed,
        **provenance(args.gpu),
        "timer": (
            f"graph_calls_ms: per-call time of one CUDA graph of {GRAPH_CALLS} "
            "back-to-back calls after a 500 ms sustained pre-run, median of "
            "max(--repetitions, 7) "
            "do_bench(warmup=10, rep=50, return_mode=median) readings; also bench_ms "
            "(helion.autotuner.benchmarking.interleaved_bench, L2 flushed before every "
            "call) and graph_ms (one call); graph_long_ms (primary where present): "
            "the same reading of a graph grown by powers of two until one replay "
            "takes >= 400 us (event times are quantized to 1.953 us), with "
            "graph_long_calls; every reading is taken in the CUDA graph dispatch "
            "state named by graph_state"
        ),
        "graph_calls": GRAPH_CALLS,
        "autotune_regime": "HELION_AUTOTUNE_L2_FLUSH=replay (flush, then a back-to-back batch)",
        "graph_state": graph_state_regime(),
        "jobs": [],
    }

    def execute(
        module: str, shape: int, provider: str, case: str = "", impl: str = ""
    ) -> dict[str, Any]:
        # By UUID, like the worker below: the GPU that was recorded at the
        # start, whatever nvidia-smi's index means by now.
        check_gpu_idle(record["gpu_uuid"], grace_seconds=30.0)
        index = len(record["jobs"])
        worker_seed = (seed + index) % (1 << 63)
        output = raw / f"{index:05d}.json"
        log = raw / f"{index:05d}.log"
        with tempfile.TemporaryDirectory(prefix="hbench-") as directory:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "worker",
                "--module",
                module,
                "--shape",
                str(shape),
                "--provider",
                provider,
                "--case",
                case,
                "--impl",
                impl,
                "--output",
                str(output),
                "--repetitions",
                str(args.repetitions),
                "--seed",
                str(worker_seed),
            ]
            with log.open("w") as stream:
                process = subprocess.Popen(
                    command,
                    # CUDA's index need not be nvidia-smi's (``--gpu``).
                    env=worker_environment(
                        record["gpu_uuid"], provider, Path(directory), worker_seed
                    ),
                    cwd=REPO_ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    _wait_unreaped(process)
                finally:
                    # The autotuner's benchmark subprocess can outlive its
                    # worker; end the whole session before the next GPU check,
                    # and reap the worker behind the signal.
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            try:
                result = json.loads(output.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                # No file, or a truncated one: the worker was killed while it
                # wrote it.
                result = None
            unreadable = result is None
            if result is None:
                result = {
                    "module": module,
                    "shape": shape,
                    "provider": provider,
                    "case": case,
                    "impl": impl,
                    "status": "process_error",
                }
            if process.returncode or unreadable:
                # The worker's own record wins when it wrote one before dying
                # (a correctness ``error`` is a finding, not an unavailable
                # baseline); only a worker that left no readable record is
                # classified here.  A baseline worker that dies without a record (a
                # host-side reference backward that segfaults, an optional
                # package's compile pool that aborts) is a baseline this
                # machine cannot provide.
                if result["status"] == "process_error":
                    result["status"] = (
                        "baseline_unavailable"
                        if provider == "baselines"
                        else "process_error"
                    )
                result["returncode"] = process.returncode
                write_json(output, result)
        record["jobs"].append(
            {
                "path": str(output.relative_to(args.output)),
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "log": str(log.relative_to(args.output)),
                "status": result["status"],
                "autotune_seed": worker_seed,
            }
        )
        write_json(args.output / "results.json", record)
        print(
            f"{module}/{case}/shape{shape} {provider}:{impl}: {result['status']}",
            flush=True,
        )
        return result

    try:
        inventories = {
            (module, shape): execute(module, shape, "inventory")
            for module in modules
            for shape in shapes
        }
        # The implementation names exist only in the inventories: a name no
        # requested case offers under the requested providers (a baseline
        # under `--providers cute`) is a misspelling, not an empty run.  With
        # every inventory failed there is nothing to check against; the run
        # completes with the failures recorded.
        offered = {
            name
            for inventory in inventories.values()
            if inventory["status"] == "ok"
            for case in inventory["cases"]
            if not cases or case["name"] in cases
            for provider in providers
            for name in _case_impls(case, provider)
        }
        if offered and impls - offered:
            raise ValueError(
                "--impls names no implementation of the requested cases and "
                f"providers: {sorted(impls - offered)}"
            )
        for (module, shape), inventory in inventories.items():
            if inventory["status"] != "ok":
                continue
            for case in inventory["cases"]:
                if cases and case["name"] not in cases:
                    continue
                jobs = [
                    (provider, name)
                    for provider in providers
                    for name in _case_impls(case, provider)
                    if not impls or name in impls
                ]
                random.Random(seed + shape).shuffle(jobs)
                for provider, name in jobs:
                    execute(module, shape, provider, case["name"], name)
        record["status"] = "complete"
    finally:
        write_json(args.output / "results.json", record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser(
        "list", help="List supported example modules without running kernels"
    )
    runner = commands.add_parser(
        "run", help="Run an uncapped FULL comparison on one GPU"
    )
    runner.add_argument("--gpu", required=True)
    runner.add_argument(
        "--seed", type=int, help="Run seed; default: a fresh random seed"
    )
    runner.add_argument(
        "--modules", default="", help="Comma-separated module names; default: all"
    )
    runner.add_argument("--shapes", default="0,1,2")
    runner.add_argument(
        "--cases",
        default="",
        help="Comma-separated case names (e.g. 01_backward); default: all",
    )
    runner.add_argument(
        "--providers",
        default="",
        help=f"Comma-separated providers among {', '.join(PROVIDERS)}; default: all",
    )
    runner.add_argument(
        "--impls",
        default="",
        help="Comma-separated implementation names (e.g. helion,aten); default: all",
    )
    runner.add_argument("--output", required=True, type=Path)
    runner.add_argument("--repetitions", type=int, default=5)
    child = commands.add_parser("worker", help=argparse.SUPPRESS)
    child.add_argument("--module", required=True)
    child.add_argument("--seed", type=int, required=True)
    child.add_argument("--shape", required=True, type=int)
    child.add_argument(
        "--provider",
        required=True,
        choices=["inventory", *PROVIDERS],
    )
    child.add_argument("--case", default="")
    child.add_argument("--impl", default="")
    child.add_argument("--output", required=True, type=Path)
    child.add_argument("--repetitions", type=int, default=5)
    report = commands.add_parser(
        "report", help="Create CSV, Markdown and a matplotlib bar chart"
    )
    report.add_argument("--input", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "list":
        from benchmarks.cute.example_cases import MODULES

        print("\n".join(MODULES))
    elif args.action == "report":
        from benchmarks.cute.example_report import report_results

        report_results(args.input, args.output)
    else:
        if args.seed is not None and not 0 <= args.seed < (1 << 63):
            parser.error("--seed must be in [0, 2**63)")
        if args.repetitions < 1:
            parser.error("--repetitions must be positive")
        args.output = args.output.resolve()
        (worker if args.action == "worker" else run)(args)


if __name__ == "__main__":
    main()
