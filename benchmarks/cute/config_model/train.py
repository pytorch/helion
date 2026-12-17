"""Train a config model on logged quick searches and save it as JSON.

Trains on every searched kernel of RUNS_DIR (``run_point.py --log-details``
records, as ``offline_eval.py`` reads them) but the ``--exclude``d repros,
and writes the model with what it was trained on in its ``training``
record. The model Helion ships for the CuTe backend
(``helion/autotuner/config_model/models/cute.json``) is written this way::

    python benchmarks/cute/config_model/train.py RUNS_DIR \
        --out helion/autotuner/config_model/models/cute.json \
        [--exclude REPRO ...] [--kind gbt|tree] [--note TEXT]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.cute.config_model.offline_eval import load

from helion._compiler.backend_registry import get_backend
from helion.autotuner.config_model.model import ConfigModel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs")
    p.add_argument("--out", required=True)
    p.add_argument("--kind", default="gbt")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--note", default="", help="what the training data is")
    args = p.parse_args()
    kernels = load(Path(args.runs))
    unknown = set(args.exclude) - set(kernels)
    if unknown:
        p.error(f"--exclude names repros RUNS_DIR has no search of: {sorted(unknown)}")
    repros = sorted(r for r in kernels if r not in args.exclude)
    model = ConfigModel.fit(
        [kernels[r][0] for r in repros],
        kind=args.kind,
        surface=get_backend("cute").config_spec_extension(),
    )
    model.training.update(
        {"note": args.note, "repros": repros, "excluded": sorted(args.exclude)}
    )
    model.save(args.out)
    print(
        f"{args.out}: {model.training['kernels']} kernels, "
        f"{model.training['configs']} configs, "
        f"{len(model.ensemble.trees)} trees"
    )


if __name__ == "__main__":
    main()
