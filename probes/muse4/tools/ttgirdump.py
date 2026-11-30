"""ttgirdump.py TREE OUTDIR KEY [KEY...]: compile (no launch) each cgcheck builder case and keep its Triton artifacts.

As /home/eche/local/fin/cgcheck/cgdump.py (same builders, fake process group, plain symmetric buffers), then
Helion's autotuner compile-only path (benchmark_provider._triton_compile) with TRITON_CACHE_DIR=OUTDIR/_cache/<case>;
copies <case>.ttgir / .ptx / .json next to the generated <case>.py. Needs a GPU (compile only)."""
from __future__ import annotations

import glob
import os
import shutil
import sys
import time
import traceback

tree, outdir, *keys = sys.argv[1:]
tree = os.path.realpath(tree)
sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p, "pretuned_kernels"))]
sys.path.insert(0, tree)
sys.path.insert(1, "/home/eche/local/fin/cgcheck")
os.makedirs(outdir, exist_ok=True)
os.environ.setdefault("PYTHONHASHSEED", "0")

import helion  # noqa: E402
import builders  # noqa: E402
from helion.autotuner.benchmark_provider import _triton_compile  # noqa: E402
from triton import knobs  # noqa: E402
import torch  # noqa: E402
import torch.distributed.distributed_c10d as c10d  # noqa: E402


def _fake_remote(t, group_name):
    # Compile only: every rank's copy is this tensor (codegen sees shapes, dtypes and strides; nothing launches).
    return [t] * c10d._resolve_process_group(group_name).size()


_fake_remote.default = torch.ops.symm_mem.get_remote_tensors.default  # Helion's tracer matches the overload
_REAL_REMOTE = torch.ops.symm_mem.get_remote_tensors


class _host_remote:
    # The fake only while the compiled host code runs: Helion's tracer must see the real op (else the ranks'
    # copies alias in its dependency analysis).
    def __enter__(self):
        torch.ops.symm_mem.get_remote_tensors = _fake_remote

    def __exit__(self, *exc):
        torch.ops.symm_mem.get_remote_tensors = _REAL_REMOTE

for key in keys:
    ctx = builders.Ctx(tree)
    try:
        for label, kernel, args, config in builders.REGISTRY[key](ctx):
            name = f"{key}__{label}"
            t0 = time.time()
            cache = os.path.join(outdir, "_cache", name)
            shutil.rmtree(cache, ignore_errors=True)
            os.makedirs(cache)
            knobs.cache.dir = cache
            try:
                if not isinstance(config, helion.Config):
                    config = helion.Config(**dict(config))
                bound = kernel.bind(args)
                code = bound.to_triton_code(config)
                open(os.path.join(outdir, name + ".py"), "w").write(code)
                fn = bound.compile_config(config, allow_print=False)
                with _host_remote():
                    err = _triton_compile(fn, args, config, bound)
                if err is not None:
                    raise err
                got = []
                for ext in ("ttgir", "ptx", "json"):
                    for f in glob.glob(os.path.join(cache, "*", f"*.{ext}")):
                        if os.path.basename(f).startswith("__grp__"):
                            continue
                        shutil.copy(f, os.path.join(outdir, f"{name}.{ext}"))
                        got.append(ext)
                print(f"OK {name} ({time.time() - t0:.1f}s) {sorted(set(got))}", flush=True)
            except Exception:
                open(os.path.join(outdir, name + ".err"), "w").write(traceback.format_exc())
                print(f"FAIL {name} ({time.time() - t0:.1f}s): {traceback.format_exc().splitlines()[-1][:200]}", flush=True)
    finally:
        ctx.close()
