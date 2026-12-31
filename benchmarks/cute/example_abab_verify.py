"""Interleaved A/B/A/B timing of two implementations of one catalogue case.

Each reading is a fresh ``example_case_bench.py`` process on the same GPU, so
thermal drift hits both sides equally and configs never share a process.

  python benchmarks/cute/example_abab_verify.py --gpu 4 --module rope --shape 2 \
      --case 00_forward --rounds 4 --output abab_rope_s2.jsonl \
      --a cute:helion --a-pin-from after/raw/00002.json \
      --b triton:helion --b-pin-from after/raw/00004.json

``--a`` / ``--b`` are ``provider:impl``; ``--a-pin-from`` / ``--b-pin-from``
pin Helion kernels from saved records, as ``example_case_bench.py --pin-from``
does (baselines need no pin; a Helion side without one runs as
``example_case_bench.py --mode default`` does: each kernel at the config or
configs its example gives it, among several of which every reading searches,
else at its config_spec default). The JSONL
output has one line per reading and a final ``summary`` line with the median
of each side and ``ratio = median_b / median_a`` (>1 means A is faster), on
the catalogue's primary latency (``graph_long_ms``: the sustained per-call
time of a CUDA graph of at least ``--graph-calls`` calls, grown until one
replay takes 400 us); the other timings are recorded too. A reading with a
failed graph (``graph_error`` of the single-call graph, ``graph_calls_error``
of the batched ones) is reported and left out, whatever it timed: the medians
of both sides are of ``graph_long_ms`` alone, of readings whose graphs all
passed their output checks. Without a reading of both sides there is no
ratio: the summary line carries an ``error`` instead and the exit status is 1.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "benchmarks" / "cute" / "example_case_bench.py"


def run_side(
    args: argparse.Namespace, side: str, spec: str, pin_from: Path | None
) -> dict:
    provider, _, impl = spec.partition(":")
    with tempfile.TemporaryDirectory(prefix="abab-") as directory:
        out = Path(directory) / "result.json"
        command = [
            sys.executable,
            str(BENCH),
            "--module",
            args.module,
            "--shape",
            str(args.shape),
            "--case",
            args.case,
            "--provider",
            provider,
            "--impl",
            impl or "helion",
            "--reps",
            str(args.reps),
            "--graph-calls",
            str(args.graph_calls),
            "--json",
            str(out),
        ]
        if pin_from is not None:
            command += ["--pin-from", str(pin_from)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("HELION_")}
        # The graph dispatch warm-up opt-out is the one HELION_* variable the
        # readings inherit (both sides alike; the summary reports each side's
        # recorded state).
        if "HELION_BENCHMARK_GRAPH_WARMUP" in os.environ:
            env["HELION_BENCHMARK_GRAPH_WARMUP"] = os.environ[
                "HELION_BENCHMARK_GRAPH_WARMUP"
            ]
        env.update(
            CUDA_VISIBLE_DEVICES=args.gpu,
            HELION_CACHE_DIR=str(Path(directory) / "helion"),
            PYTHONPATH=os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]),
        )
        started = time.monotonic()
        proc = subprocess.run(
            command, env=env, cwd=REPO_ROOT, capture_output=True, text=True
        )
        record = {
            "side": side,
            "spec": spec,
            "pin_from": str(pin_from) if pin_from else None,
            "returncode": proc.returncode,
            "wall_seconds": time.monotonic() - started,
        }
        if out.exists():
            data = json.loads(out.read_text())
            record.update(
                bench_ms=data.get("bench_ms"),
                bench_error=data.get("bench_error"),
                graph_ms=data.get("graph_ms"),
                graph_calls_ms=data.get("graph_calls_ms"),
                graph_long_ms=data.get("graph_long_ms"),
                graph_long_calls=data.get("graph_long_calls"),
                graph_state_warmup=data.get("graph_state_warmup"),
                event_ms=data.get("event_ms"),
                graph_error=data.get("graph_error"),
                graph_calls_error=data.get("graph_calls_error"),
                bound_kernels=data.get("bound_kernels"),
            )
        else:
            record["stderr_tail"] = proc.stderr[-2000:]
        return record


# Where a reading's record names a CUDA graph that failed: one of the batched
# graphs, or the single-call graph (a capture that failed, or an output check).
GRAPH_ERRORS = ("graph_calls_error", "graph_error")


def sustained_ms(record: dict) -> float | None:
    """The reading of a record: its ``graph_long_ms``, unless one of its
    graphs failed. Such a record can still hold timings.
    ``example_case_bench.py`` goes on to the batched graphs after a
    single-call graph that failed its output check, or whose capture failed
    though a graph can hold the call (the sweep's worker fails such a job).
    And ``measure_batched`` times the ``--graph-calls`` graph before it
    captures and checks the grown one, which leaves ``graph_calls_ms`` alone:
    another quantity than the other side's ``graph_long_ms`` (the catalogue's
    report compares one field per row, ``example_report.latency_field``)."""
    if any(record.get(field) for field in GRAPH_ERRORS):
        return None
    return record.get("graph_long_ms")


def failure(record: dict) -> str:
    """Why a reading's record has no sustained graph latency to compare."""
    if "stderr_tail" in record:
        lines = record["stderr_tail"].strip().splitlines()
        cause = lines[-1] if lines else "no output on stderr"
        return f"exit status {record['returncode']}: {cause}"
    for field in GRAPH_ERRORS:
        if record.get(field):
            return f"{field}: {record[field]}"
    return "its result has no graph_long_ms"


def record_path(text: str) -> Path:
    """A saved record to pin from, absolute: the readings run from the
    repository root, and a missing record fails before the first of them."""
    path = Path(text).resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no file {path}")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # A flag this tool does not have is an error, not a prefix of one it has
    # (``--a-pin`` is not ``--a-pin-from``): every run that parses uses a GPU.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--shape", required=True, type=int)
    parser.add_argument("--case", default="00_forward")
    parser.add_argument("--a", required=True, help="provider:impl, e.g. cute:helion")
    parser.add_argument("--b", required=True, help="provider:impl")
    parser.add_argument("--a-pin-from", type=record_path, default=None)
    parser.add_argument("--b-pin-from", type=record_path, default=None)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--graph-calls",
        type=int,
        default=16,
        help="Minimum calls per CUDA graph for the sustained per-call timing, "
        "at least 2 (graph_calls_ms; graph_long_ms grows it until a replay "
        "takes 400 us)",
    )
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.graph_calls < 2:
        # ``example_case_bench.py`` times the batched graphs from two calls
        # on: below that no record has a ``graph_long_ms``.
        parser.error(
            "--graph-calls must be at least 2: a reading times a batched graph"
        )
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    readings: dict[str, list[float]] = {"a": [], "b": []}
    last_failure: dict[str, str] = {}
    graph_states: dict[str, list[str | None]] = {"a": [], "b": []}
    with args.output.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "header": True,
                    "module": args.module,
                    "shape": args.shape,
                    "case": args.case,
                    "gpu": args.gpu,
                    "a": args.a,
                    "b": args.b,
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            + "\n"
        )
        for _ in range(args.rounds):
            for side, spec, pin in (
                ("a", args.a, args.a_pin_from),
                ("b", args.b, args.b_pin_from),
            ):
                record = run_side(args, side, spec, pin)
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                reading = sustained_ms(record)
                if reading is not None:
                    readings[side].append(reading)
                    graph_states[side].append(record.get("graph_state_warmup"))
                print(
                    f"{side} {spec}: bench_ms={record.get('bench_ms')} "
                    f"graph_calls_ms={record.get('graph_calls_ms')} "
                    f"graph_long_ms={record.get('graph_long_ms')} "
                    f"({record.get('graph_long_calls')} calls) "
                    f"rc={record['returncode']}",
                    flush=True,
                )
                if reading is None:
                    last_failure[side] = failure(record)
                    print(
                        f"FAILED reading of {side} {spec}: {last_failure[side]}",
                        file=sys.stderr,
                        flush=True,
                    )
        summary: dict[str, object] = {"summary": True}
        if readings["a"] and readings["b"]:
            med_a = statistics.median(readings["a"])
            med_b = statistics.median(readings["b"])
            states = {
                side: sorted({str(state) for state in graph_states[side]})
                for side in ("a", "b")
            }
            summary.update(
                field="graph_long_ms",
                median_a_ms=med_a,
                median_b_ms=med_b,
                ratio=med_b / med_a,
                readings_a=readings["a"],
                readings_b=readings["b"],
                balanced=len(readings["a"]) == len(readings["b"]),
                graph_state_a=states["a"],
                graph_state_b=states["b"],
            )
            if states["a"] != states["b"] or len(states["a"]) != 1:
                # Readings taken in different graph dispatch states are not
                # comparable (a fresh process's fast state reads Helion
                # kernels ~0.35 us per node faster than the steady one).
                print(
                    "WARNING: the sides' graph dispatch states differ: "
                    f"a={states['a']} b={states['b']}; the ratio mixes regimes",
                    file=sys.stderr,
                )
            if len(readings["a"]) != len(readings["b"]):
                print(
                    f"WARNING: unbalanced readings ({len(readings['a'])} vs "
                    f"{len(readings['b'])}): a side failed in some rounds",
                    file=sys.stderr,
                )
        else:
            summary.update(
                error="no ratio: "
                + "; ".join(
                    f"{side} {spec} has no reading"
                    + (f" ({last_failure[side]})" if side in last_failure else "")
                    for side, spec in (("a", args.a), ("b", args.b))
                    if not readings[side]
                ),
                readings_a=readings["a"],
                readings_b=readings["b"],
            )
        stream.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))
    if "error" in summary:
        raise SystemExit(f"FAILED: {summary['error']}")


if __name__ == "__main__":
    main()
