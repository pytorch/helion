"""Autotune every Helion kernel of one example-catalogue workload.

    python run_example.py --module softmax --shape 1 --json out.json

Calls each Helion implementation of every case of
``benchmarks.cute.example_cases.collect(module, shape)`` once on the CuTe
backend, which autotunes the kernels it runs, and checks the result against
the case's reference. ``example_case_bench.py`` does this for one named
implementation and then times it; the study wants every kernel's search and
no timing afterwards.

The environment selects the search (``HELION_AUTOTUNER``,
``HELION_AUTOTUNE_EFFORT``, the seed); the autotune is cold
(``HELION_FORCE_AUTOTUNE=1``) and uses the catalogue's regime (one L2 flush,
then a batch of back-to-back calls) unless the environment names another.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--module", required=True)
    parser.add_argument("--shape", required=True, type=int)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument(
        "--modes",
        default="forward",
        help="comma-separated case modes to run (forward, backward)",
    )
    args = parser.parse_args()
    os.environ["HELION_BACKEND"] = "cute"
    os.environ.setdefault("HELION_BENCHMARK_CUDAGRAPH", "1")
    os.environ.setdefault("HELION_FORCE_AUTOTUNE", "1")
    os.environ.setdefault("HELION_AUTOTUNE_L2_FLUSH", "replay")

    from benchmarks.cute import example_baselines as baseline
    from benchmarks.cute.example_cases import collect
    import torch
    from torch.utils._pytree import tree_map_only

    torch.cuda.set_device(0)
    modes = set(args.modes.split(","))
    record: dict[str, Any] = {"module": args.module, "shape": args.shape, "cases": []}
    failures = 0
    for case in collect(args.module, args.shape):
        if case.mode not in modes:
            continue
        torch.set_grad_enabled(case.mode == "backward")
        reference = baseline.make_callable(next(iter(case.baselines.values())), case)
        expected = tree_map_only(
            torch.Tensor, lambda t: t.detach().clone(), reference()
        )
        for impl, kernel in case.kernels.items():
            entry: dict[str, Any] = {"case": case.name, "impl": impl}
            started = time.monotonic()
            try:
                actual = baseline.make_callable(kernel, case)()
                torch.cuda.synchronize()
                baseline.assert_correct(
                    actual,
                    expected,
                    case.for_impl("cute", impl),
                    output_dtype=case.output_dtypes.get(f"cute:{impl}"),
                )
                entry["status"] = "ok"
            except Exception:
                failures += 1
                entry["status"] = "error"
                entry["error"] = traceback.format_exc()[-4000:]
            entry["seconds"] = time.monotonic() - started
            record["cases"].append(entry)
            print(f"{entry['status']} {args.module}/{case.name}/{impl}", flush=True)
    record["bound_kernels"] = baseline.active_kernel_configs()
    args.json.write_text(json.dumps(record, indent=1, default=str))
    if failures or not record["cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
