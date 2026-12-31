"""Compare SM120 prefill kernels, optionally gating against a saved run."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import geometric_mean

from .cases import Attention
from .cases import Linear
from .cases import cases

SCHEMA_VERSION = 1
SLOWDOWN = 1.15


def protocol() -> str:
    """Do not mistake a workload, reference or timing change for a regression."""
    folder = Path(__file__).resolve().parent
    root = folder.parents[1]
    sources = [*sorted(folder.glob("*.py")), folder.parent / "_bench.py"]
    for op in ("gemm", "gate_up"):
        name = f"int4_int8_{op}_cute"
        sources.append(folder.parent / name / f"{name}.py")
    digest = sha256()
    for source in sources:
        digest.update(str(source.relative_to(root)).encode() + b"\0")
        digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def dashboard(report: dict) -> list[dict]:
    """Aggregate like pretuned_kernels/run.py, keeping unlike references separate."""
    groups: dict[str, list[float]] = {}
    for row in report["results"]:
        name = row["name"]
        family = name.rsplit("_", 2)[0]
        groups.setdefault(family, []).append(row["speedup"])
    return [
        {
            "kernel": f"et_{family}",
            "device": report["environment"]["device"],
            "compute_capability": "sm120",
            "cudagraph": True,
            "total": len(values),
            "helion_wins": sum(v > 1 for v in values),
            "best_speedup": max(values),
            "geomean": geometric_mean(values),
        }
        for family, values in sorted(groups.items())
    ]


def _number(value: object, *, positive: bool) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def timings(report: dict, quick: bool, environment: dict) -> dict[str, float]:
    """Reject incompatible or partial baselines rather than gating a subset."""
    if (
        type(report["schema_version"]) is not int
        or report["schema_version"] != SCHEMA_VERSION
        or report["quick"] is not quick
        or report["environment"] != environment
        or report["regressions"] != []
    ):
        raise ValueError("incompatible schema, mode, environment or failed baseline")
    expected = {case.name: case.config for case in cases(quick)}
    measured = {}
    for row in report["results"]:
        name = row["name"]
        if name in measured or name not in expected or row["config"] != expected[name]:
            raise ValueError(f"duplicate or incompatible case: {name}")
        for key in ("helion_us", "reference_us", "speedup", "relative_l2", "max_abs"):
            if not _number(row[key], positive=key not in ("relative_l2", "max_abs")):
                raise ValueError(f"{name}: invalid {key}: {row[key]}")
        measured[name] = row["helion_us"]
    if missing := expected.keys() - measured.keys():
        raise ValueError(f"missing cases: {sorted(missing)}")
    return measured


def regressions(current: dict[str, float], baseline: dict[str, float]) -> list[str]:
    return [
        f"{name}: {us:.3f} us vs {baseline[name]:.3f} us ({us / baseline[name] - 1:+.1%})"
        for name, us in current.items()
        if us / baseline[name] > SLOWDOWN
    ]


def measure(case: Attention | Linear, quick: bool) -> dict:
    from pretuned_kernels import _bench

    from .workloads import attention
    from .workloads import check
    from .workloads import linear

    print(f"{case.name}: compiling and checking...", flush=True)
    trial = attention(case) if isinstance(case, Attention) else linear(case)
    # Retain the calls, inputs and outputs until after timing. Validate the
    # exact graphs being measured, not just the eager warm-up launches.
    candidate, output = _bench.capture_cuda_graph(trial.candidate)
    reference, comparison = _bench.capture_cuda_graph(trial.reference)
    candidate.replay()
    reference.replay()
    expected = trial.expected
    relative, maximum = check(output, expected, case)
    if (
        isinstance(case, Attention)
        and case.segmented
        and not (case.sliding or case.nvfp4)
    ):
        if output[:, -1].count_nonzero():
            raise ValueError(f"{case.name}: nonzero output for skipped decode row")
        expected = expected[:, :-1]  # FlashAttention packs only the active rows.
    check(comparison, expected, case, reference=True)
    _bench.thermal_warmup(50 if quick else 200)
    candidate_ms, reference_ms = _bench.bench_pre_captured_cudagraphs(
        [candidate.replay, reference.replay], rep=32 if quick else 100
    )
    speedup = reference_ms / candidate_ms
    print(
        f"  {candidate_ms * 1000:.2f} vs {reference_ms * 1000:.2f} us, {speedup:.3f}x, relative L2 {relative:.4g}",
        flush=True,
    )
    return {
        "name": case.name,
        "config": case.config,
        "reference": "flash_varlen" if isinstance(case, Attention) else "bf16_linear",
        "helion_us": candidate_ms * 1000,
        "reference_us": reference_ms * 1000,
        "speedup": speedup,
        "relative_l2": relative,
        "max_abs": maximum,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--dashboard", type=Path, help="New local pretuned-bench.json")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick and args.dashboard:
        parser.error("only full runs produce dashboard data")
    outputs = [path for path in (args.output, args.dashboard) if path]
    if len({path.resolve() for path in outputs}) != len(outputs) or any(
        path.exists() or path.is_symlink() for path in outputs
    ):
        parser.error("provide new, distinct output files")

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        parser.error("this suite requires a CUDA SM120 GPU")
    torch.set_float32_matmul_precision("highest")
    environment = {
        "device": torch.cuda.get_device_name(),
        "capability": "12.0",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cutlass": version("nvidia-cutlass-dsl"),
        "protocol": protocol(),
    }
    if args.baseline:
        baseline = timings(
            json.loads(args.baseline.read_text()), args.quick, environment
        )
    report = {
        "schema_version": SCHEMA_VERSION,
        "environment": environment,
        "quick": args.quick,
        "results": [measure(case, args.quick) for case in cases(args.quick)],
        "regressions": [],
    }
    current = timings(report, args.quick, environment)
    if args.baseline:
        report["regressions"] = regressions(current, baseline)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    if args.dashboard and not report["regressions"]:
        with args.dashboard.open("x") as out:
            json.dump(dashboard(report), out, indent=2, allow_nan=False)
            out.write("\n")
    for regression in report["regressions"]:
        print(f"REGRESSION: {regression}")
    return int(bool(report["regressions"]))


if __name__ == "__main__":
    raise SystemExit(main())
