"""Time one better-benchmark port under several autotune records, in turns.

    python verify_port.py REPRO --worktree WT --output out.json \\
        --variant lfbo=RUN/jobs/lfbo-full/bb__REPRO/record.json \\
        --variant staged=RUN/jobs/sd-100/bb__REPRO/record.json

A search compares its candidates with its own timers; whether the config it
returns is as fast as another search's is a question for the harness the
ports are benchmarked with. For each variant (an ``autotune.py`` record),
``better_benchmark/bench.py`` times the port pinned to that record's
decorators, next to the memcopy proxy, in a process of its own; the variants
take turns for ``--repeats`` rounds, in rotating order, so drift of the GPU's
clock falls on all of them alike. The output keeps every bench record's
readings (``cold_us``, ``bb_us``, ``kernel_us``) per variant and round.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repro_id")
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variant", action="append", required=True, metavar="NAME=RECORD"
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--bench-timeout-s", type=float, default=900)
    args = parser.parse_args()
    variants = [item.split("=", 1) for item in args.variant]
    bench = args.worktree / "benchmarks/cute/better_benchmark/bench.py"
    # The benches pin their kernels: nothing of the calling job's search
    # (its tuner, its logs, its forced autotune) may reach them.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HELION_AUTOTUNE", "HELION_FORCE", "AUTOTUNE_STUDY"))
    }
    result: dict[str, Any] = {"repro": args.repro_id, "rounds": []}
    failures = 0
    with tempfile.TemporaryDirectory() as scratch:
        for repeat in range(args.repeats):
            order = (
                variants[repeat % len(variants) :] + variants[: repeat % len(variants)]
            )
            for name, record_path in order:
                record = json.loads(Path(record_path).read_text())
                configs = Path(scratch) / f"{name}-{repeat}"
                configs.mkdir()
                shutil.copy(
                    record_path,
                    configs / f"{args.repro_id}__{record['shape']}__cute.json",
                )
                out = configs / "bench.json"
                started = time.time()
                entry: dict[str, Any] = {"variant": name, "repeat": repeat}
                try:
                    done = subprocess.run(
                        [
                            sys.executable,
                            str(bench),
                            args.repro_id,
                            "--shape",
                            record["shape"],
                            "--configs-dir",
                            str(configs),
                            "--output",
                            str(out),
                            "--impls",
                            "helion_cute,memcopy",
                        ],
                        cwd=args.worktree,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=args.bench_timeout_s,
                    )
                    entry["returncode"] = done.returncode
                    if done.returncode != 0:
                        entry["stderr"] = done.stderr[-3000:]
                except subprocess.TimeoutExpired:
                    entry["returncode"] = "timeout"
                entry["seconds"] = time.time() - started
                if out.exists():
                    impls = json.loads(out.read_text()).get("impls", {})
                    for impl in ("helion_cute", "memcopy"):
                        info = impls.get(impl, {})
                        entry[impl] = {
                            key: info.get(key)
                            for key in ("cold_us", "bb_us", "kernel_us", "error")
                            if key in info
                        }
                if "cold_us" not in entry.get("helion_cute", {}):
                    failures += 1
                result["rounds"].append(entry)
                print(
                    f"{name} round {repeat}: "
                    f"{entry.get('helion_cute', {}).get('cold_us')} us",
                    flush=True,
                )
    args.output.write_text(json.dumps(result, indent=1))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
