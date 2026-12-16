"""Compile one better-benchmark point with helion.inductor at one autotune effort.

Usage::

    python benchmarks/cute/config_model/run_point.py REPRO_ID --effort none|quick|full \
        --out OUT.json [--shape S] [--seed0] [--log-details] [--no-inductor]

Cold caches (private Inductor and Helion cache directories next to ``--out``),
``HELION_FORCE_AUTOTUNE=1``. Records the first call's wall time (compile and
tuning), the compiled graph's time (``do_bench``, ms), stock Inductor's time
with coordinate descent for reference, and each kernel's cached config. Every
search is logged (``HELION_AUTOTUNE_LOG`` under the record's ``work_dir``);
``--log-details`` adds the dataset record with the kernels' features, which
``offline_eval.py`` trains on. ``--seed0`` makes each kernel's first compiler
seed its default at effort none, where no heuristic promoted one.

The Helion tree is the checkout this script is in (also for the tuner
process), so a worktree that nothing edits runs a fixed version.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from helion import Config
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.device_ir import DeviceIR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repro_id")
    p.add_argument("--effort", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shape", default=None)
    p.add_argument("--no-inductor", action="store_true")
    p.add_argument("--log-details", action="store_true")
    p.add_argument(
        "--seed0",
        action="store_true",
        help="at effort none, use each kernel's first compiler seed as its default "
        "(what the seed heuristics propose) where no heuristic promoted one",
    )
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(
        tempfile.mkdtemp(prefix=f"run_{args.repro_id}_{args.effort}_", dir=out.parent)
    )
    os.environ["HELION_CACHE_DIR"] = str(work / "helion")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(work / "inductor")
    os.environ["HELION_FORCE_AUTOTUNE"] = "1"
    os.environ["HELION_AUTOTUNE_EFFORT"] = args.effort
    os.environ["HELION_AUTOTUNE_LOG"] = str(work / "autotune")
    if args.log_details:
        # The .meta.jsonl dataset record (kernel features, configs by id).
        os.environ["HELION_AUTOTUNE_LOG_DETAILS"] = "1"
    tree = str(Path(__file__).resolve().parents[3])
    sys.path.insert(0, tree)
    # The tuner subprocess imports Helion too.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (tree, os.environ.get("PYTHONPATH", "")) if p
    )

    import torch
    from triton.testing import do_bench

    if args.seed0:
        import helion._compiler.autotuner_heuristics as ah

        orig = ah.compiler_seed_configs

        def first_seed_default(
            env: CompileEnvironment, device_ir: DeviceIR
        ) -> list[Config]:
            configs = orig(env, device_ir)
            if env.config_spec.compiler_default_config is None and configs:
                env.config_spec.compiler_default_config = configs[0]
            return configs

        for mod in list(sys.modules.values()):
            if mod is not None and getattr(mod, "compiler_seed_configs", None) is orig:
                setattr(mod, "compiler_seed_configs", first_seed_default)  # noqa: B010

    from benchmarks.cute.better_benchmark import common

    shape = args.shape or common.default_shape(args.repro_id)
    instance = common.load_repro_module(args.repro_id).Repro()
    inputs = common.make_inputs(args.repro_id, shape, seed=0)
    record: dict = {
        "repro": args.repro_id,
        "shape": shape,
        "effort": args.effort,
        "seed0": args.seed0,
    }

    with torch.no_grad():
        expected = instance(*inputs)
        compiled = common.compile_inductor(
            args.repro_id, shape, instance, impl="inductor_helion"
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        got = compiled(*inputs)
        torch.cuda.synchronize()
        record["first_call_s"] = time.perf_counter() - t0
        exp_l, got_l = common.flatten_outputs(expected), common.flatten_outputs(got)
        record["max_abs_err"] = max(
            (
                float((a.float() - b.float()).abs().max())
                for a, b in zip(exp_l, got_l, strict=True)
                if a.is_floating_point() and a.numel()
            ),
            default=0.0,
        )
        record["helion_ms"] = do_bench(lambda: compiled(*inputs), warmup=50, rep=300)
        if not args.no_inductor:
            ind = common.compile_inductor(
                args.repro_id, shape, instance, impl="inductor_cd"
            )
            ind(*inputs)
            record["inductor_cd_ms"] = do_bench(
                lambda: ind(*inputs), warmup=50, rep=300
            )

    configs = []
    for f in sorted((work / "helion").rglob("*.best_config")):
        configs.append({"file": f.name, "config": f.read_text()})
    record["configs"] = configs
    record["work_dir"] = str(work)
    out.write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "configs"}))


if __name__ == "__main__":
    main()
