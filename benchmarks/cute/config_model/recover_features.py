"""Recompute kernel features for logged searches on CPU.

For each run_point.py work dir (autotune.meta.jsonl + helion/*.best_config),
rebind each record's kernel source on CPU with the shapes/strides/dtypes of
the Helion cache key and compute kernel_features with this checkout's Helion.
Writes the log base <workdir>/autotune_v<N> (.meta.jsonl with the
recomputed features, .csv linked to the original).

Usage: python benchmarks/cute/config_model/recover_features.py WORKDIR...
"""

from __future__ import annotations

import ast
import importlib.util
from itertools import starmap
import json
from pathlib import Path
import re
import sys
import tempfile
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import helion
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_model.features import FEATURES_VERSION
from helion.autotuner.config_model.features import kernel_features

_TENSOR = re.compile(
    r"\(torch\.(\w+), torch\.Size\(\[([0-9, ]*)\]\), \(([0-9, ]*)\), frozenset\(\)\)"
)
_HEADER = "import math\nimport torch\nimport helion\nimport helion.language as hl\nimport helion.inductor.tuner\n\n"


def _layouts(key: str) -> list[tuple[str, list[int], list[int]]]:
    out = []
    for dtype, shape, stride in _TENSOR.findall(key):
        ints = lambda s: [int(x) for x in s.replace(" ", "").split(",") if x]  # noqa: E731
        out.append((dtype, ints(shape), ints(stride)))
    return out


def _arg(dtype: str, shape: list[int], stride: list[int]) -> torch.Tensor:
    dt = getattr(torch, dtype)
    span = (
        1 + sum((s - 1) * st for s, st in zip(shape, stride, strict=True))
        if shape
        else 1
    )
    base = torch.zeros(max(span, 1), dtype=dt)
    return torch.as_strided(base, shape, stride)


def _load_kernel(source: str, tmp: Path, name: str) -> helion.Kernel[object]:
    path = tmp / f"{name}.py"
    path.write_text(_HEADER + source)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    fn_name = next(
        n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
    )
    kernel = getattr(module, fn_name)
    assert isinstance(kernel, helion.Kernel)
    return kernel


def recover(workdir: Path, tmp: Path) -> dict[str, object]:
    keys = []
    for f in sorted((workdir / "helion").glob("*.best_config")):
        record = json.loads(f.read_text())
        keys.append(record["key"]["fields"]["specialization_key"])
    out: dict[str, object] = {}
    meta = workdir / "autotune.meta.jsonl"
    if not meta.exists():
        return out
    for i, line in enumerate(meta.read_text().splitlines()):
        record = json.loads(line)
        run_id = record["run_id"]
        if run_id in out:
            continue
        shapes, dtypes = record["input_shapes"], record["dtypes"]
        if isinstance(shapes, str):
            shapes = ast.literal_eval(shapes)
        if isinstance(dtypes, str):
            dtypes = ast.literal_eval(dtypes)
        shapes = [list(s) for s in shapes]
        dtypes = [d.removeprefix("torch.") for d in dtypes]
        match = None
        for key in keys:
            layouts = _layouts(key)
            if [t[1] for t in layouts] == shapes and [t[0] for t in layouts] == dtypes:
                match = layouts
                break
        if match is None:
            print(f"  {run_id}: no cache key matches", file=sys.stderr)
            continue
        try:
            kernel = _load_kernel(record["kernel_source"], tmp, f"k_{workdir.name}_{i}")
            args = tuple(starmap(_arg, match))
            bound = cpu_bind(kernel, args, capability=(10, 3), num_sm=152)
            host_function = bound.host_function
            assert host_function is not None
            with bound.env:
                features = kernel_features(host_function.device_ir, bound.env)
            features["inputs"] = [
                {"shape": s, "stride": st, "storage_offset": 0, "dtype": f"torch.{d}"}
                for d, s, st in match
            ]
            out[run_id] = features
        except Exception:  # report and go on with the other kernels
            print(f"  {run_id}: failed", file=sys.stderr)
            traceback.print_exc()
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for d in sys.argv[1:]:
            workdir = Path(d)
            features = recover(workdir, Path(tmp))
            # A log base whose records carry the recomputed features:
            # autotune_v<N>.meta.jsonl beside a link to the CSV.
            base = workdir / f"autotune_v{FEATURES_VERSION}"
            lines = []
            for line in (workdir / "autotune.meta.jsonl").read_text().splitlines():
                record = json.loads(line)
                if record["run_id"] in features:
                    record["kernel_features"] = features[record["run_id"]]
                    lines.append(json.dumps(record) + "\n")
            base.with_suffix(".meta.jsonl").write_text("".join(lines))
            csv_link = base.with_suffix(".csv")
            if not csv_link.exists():
                csv_link.symlink_to("autotune.csv")
            print(f"{workdir.name}: {len(features)} kernels -> {base.name}")


if __name__ == "__main__":
    main()
