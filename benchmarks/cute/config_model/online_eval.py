"""Online evaluation: compile a better-benchmark point with helion.inductor, each
kernel's config chosen by ConfigModelSearch (a model-guided search of its config
space: the model's first choice untimed for top_k=0, the fastest of its best
top_k timed otherwise), and time the compiled graph.

Usage::

    python benchmarks/cute/config_model/online_eval.py REPRO --model M.json \
        --top-k K --out OUT.json

The search runs in this process (``helion.inductor``'s tuner process is off),
where a ``ConfigModelSearch`` with ``top_k`` is registered.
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
    from collections.abc import Sequence

    from helion import Config
    from helion.autotuner.base_search import _AutotunableKernel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repro_id")
    p.add_argument("--model", required=True)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--shape", default=None)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(
        tempfile.mkdtemp(
            prefix=f"online_{args.repro_id}_k{args.top_k}_", dir=out.parent
        )
    )
    os.environ["HELION_CACHE_DIR"] = str(work / "helion")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(work / "inductor")
    os.environ["HELION_FORCE_AUTOTUNE"] = "1"
    os.environ["HELION_AUTOTUNE_EFFORT"] = "quick"
    os.environ["HELION_AUTOTUNER"] = "ConfigModelSearchTopK"
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    import torch
    from triton.testing import do_bench

    from helion.autotuner import search_algorithms
    from helion.autotuner.config_model.model import ConfigModel
    from helion.autotuner.config_model.search import ConfigModelSearch
    import helion.inductor.config as helion_inductor_config

    model = ConfigModel.load(args.model)
    chosen: list[str] = []

    class ConfigModelSearchTopK(ConfigModelSearch):
        def __init__(
            self,
            kernel: _AutotunableKernel,
            args_: Sequence[object],
            **kwargs: object,
        ) -> None:
            super().__init__(kernel, args_, model=model, top_k=args.top_k)

        def _autotune(self) -> Config:
            t0 = time.perf_counter()
            config = super()._autotune()
            chosen.append(f"{time.perf_counter() - t0:.2f}s {config}")
            return config

    search_algorithms["ConfigModelSearchTopK"] = ConfigModelSearchTopK
    # Search in this process, where the class above is registered.
    helion_inductor_config.tune_in_subprocess = False

    from benchmarks.cute.better_benchmark import common

    shape = args.shape or common.default_shape(args.repro_id)
    instance = common.load_repro_module(args.repro_id).Repro()
    inputs = common.make_inputs(args.repro_id, shape, seed=0)
    record: dict = {
        "repro": args.repro_id,
        "shape": shape,
        "top_k": args.top_k,
        "model": args.model,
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
    record["chosen"] = chosen
    record["work_dir"] = str(work)
    out.write_text(json.dumps(record, indent=1))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
