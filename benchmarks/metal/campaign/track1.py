"""Track 1 of the campaign: the frozen operator suite of
``benchmarks/run_metal.py`` (``benchmarks/metal/manifest.py``), measured with
the campaign's protocol (``protocol.py``).

Operator math, inputs, references, tolerances and providers are the
benchmark's own (``benchmarks.metal.*`` in this checkout); this module only
drives them:

  tune  KERNEL:INDEX   bind Helion once (HELION_AUTOTUNE_EFFORT, cache in
                       HELION_CACHE_DIR), record configs and wall time;
  time  KERNEL:INDEX   check every provider (two sentinels), count
                       dispatches, then time with paired blocks, from the
                       tune phase's configs only (a Helion search is a
                       failure): the disk cache, or for a kernel with a
                       function-valued parameter (matmul's epilogue lambda)
                       the config the tune record names, from a tune of the
                       same code, inputs and autotune settings -- the
                       campaign's selection, whatever the cache key makes of
                       the function (a code object's address once leaked
                       into it, which differs from process to process).

A cell is ``KERNEL:INDEX`` (a manifest case) or ``KERNEL:@P1=V1,P2=V2`` (a
supplementary shape outside the manifest, e.g. a fixed-(K, N) row sweep).
"""

from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import time
import types
from typing import TYPE_CHECKING
from typing import Any

import torch

from .. import harness
from .. import manifest
from ..inputs import generator
from ..inputs import input_hash
from ..providers import bind
from ..providers import helion_evidence
from ..providers import mlx_available
from ..providers import runtime_of
from . import protocol
from .protocol import Provider
from .trace import TRACE
import helion
from helion._compiler.metal import metal_jit
from helion._utils import counters
from helion.autotuner.local_cache import get_helion_cache_dir

if TYPE_CHECKING:
    from types import ModuleType


def cell_id(kernel: str, index: int | str) -> str:
    return f"{kernel}:{index}"


def resolve(kernel_name: str, index: str) -> tuple[manifest.Kernel, manifest.Case]:
    """A manifest cell (``KERNEL:INDEX``) or a supplementary one outside the
    frozen manifest (``KERNEL:@P1=V1,P2=V2``, e.g. a fixed-(K, N) row sweep),
    which keeps the kernel's dtype, tolerances and operator code."""
    if not index.startswith("@"):
        return manifest.case(kernel_name, int(index))
    kern = manifest.kernel(kernel_name)
    params = {k: int(v) for k, v in (kv.split("=") for kv in index[1:].split(","))}
    case = manifest.Case(kernel_name, -1, manifest._label(params), kern.dtype, params)
    return kern, case


class MslCapture:
    """Every MSL source ``_MetalKernel._compile`` compiles in this process."""

    def __init__(self) -> None:
        self.sources: list[tuple[str, str]] = []
        original = metal_jit._MetalKernel._compile
        capture = self

        def _compile(
            self: metal_jit._MetalKernel,
            args: tuple[object, ...],
            by_value: tuple[int, ...],
            block_dims: tuple[int, int, int],
            *,
            compensate_sums: bool = True,
        ) -> tuple[object, str]:
            library, source = original(
                self, args, by_value, block_dims, compensate_sums=compensate_sums
            )
            capture.sources.append((self._name, source))
            return library, source

        metal_jit._MetalKernel._compile = _compile  # type: ignore[method-assign]


def tune(kernel_name: str, index: str, out: Path) -> None:
    kern, case = resolve(kernel_name, index)
    op = harness.load_op(kern)
    record: dict[str, Any] = {
        "cell": cell_id(kernel_name, index),
        "phase": "tune",
        "effort": os.environ.get("HELION_AUTOTUNE_EFFORT"),
        "seed": os.environ.get("HELION_AUTOTUNE_RANDOM_SEED"),
        "source": os.environ.get("METAL_CAMPAIGN_SOURCE"),
        "thermal_start": TRACE.thermal(),
    }
    protocol.write_json(out, {**record, "status": "running"})
    host = op.inputs(case, generator(case))
    record["input_hash"] = input_hash(host)
    device: dict[str, Any] = {}
    cache0 = harness._helion_cache_files()
    t0 = time.perf_counter()
    try:
        bound = bind("helion", op, host, device)
        result = bound.call()
        bound.complete(result)
        record["status"] = "tuned"
    except Exception as error:
        record.update(status=harness.classify(error), error=harness.first_line(error))
    record["tune_s"] = time.perf_counter() - t0
    record["kernels"] = helion_evidence(op)
    record["new_cache_files"] = sorted(harness._helion_cache_files() - cache0)
    record["thermal_end"] = TRACE.thermal()
    protocol.write_json(out, record)


def config_from_repr(text: str) -> helion.Config:
    """The config a record names as ``repr(config)``, parsed, not evaluated:
    ``helion.Config(key=literal, ...)``."""
    call = ast.parse(text, mode="eval").body
    if not (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "helion.Config"
        and not call.args
        and all(kw.arg for kw in call.keywords)
    ):
        raise ValueError(f"not a helion.Config: {text[:200]}")
    return helion.Config(
        **{str(kw.arg): ast.literal_eval(kw.value) for kw in call.keywords}
    )


def cache_state() -> dict[str, tuple[int, int]]:
    """Each autotune cache entry's modification time and size, by name."""
    directory = get_helion_cache_dir()
    if not directory.exists():
        return {}
    return {
        p.name: (p.stat().st_mtime_ns, p.stat().st_size)
        for p in directory.glob("*.best_config")
    }


def tune_record_configs(
    op: ModuleType, tune_path: Path | None, input_hash_: str
) -> dict[str, Any]:
    """Configs to pin from the tune record, by kernel name: for each Helion
    kernel with a function-valued parameter default, the one config the tune
    phase selected for it (none when it recorded several different ones).
    Only a record of a finished tune of these inputs, by this checkout's
    code (the supervisor's source_state) with this process's autotune
    settings, counts."""
    if tune_path is None or not tune_path.exists():
        return {}
    record = json.loads(tune_path.read_text())
    source = os.environ.get("METAL_CAMPAIGN_SOURCE")
    if (
        record.get("status") != "tuned"
        or record.get("input_hash") != input_hash_
        or source is None
        or record.get("source") != source
        or record.get("effort") != os.environ.get("HELION_AUTOTUNE_EFFORT")
        or record.get("seed") != os.environ.get("HELION_AUTOTUNE_RANDOM_SEED")
    ):
        return {}
    pinned: dict[str, Any] = {}
    for kernel in op.HELION_KERNELS:
        params = inspect.signature(kernel.fn).parameters.values()
        if not any(isinstance(p.default, types.FunctionType) for p in params):
            continue
        reprs = {
            k["config"] for k in record.get("kernels", []) if k["kernel"] == kernel.name
        }
        if len(reprs) == 1:
            pinned[kernel.name] = config_from_repr(next(iter(reprs)))
    return pinned


def build(
    kernel_name: str,
    index: str,
    provider_names: list[str],
    aa: list[str],
    tune_path: Path | None = None,
) -> tuple[list[Provider], dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """The cell's providers, reference comparison and metadata."""
    kern, case = resolve(kernel_name, str(index))
    op = harness.load_op(kern)
    host = op.inputs(case, generator(case))
    meta: dict[str, Any] = {
        "cell": cell_id(kernel_name, index),
        "kernel": kernel_name,
        "index": index,
        "label": case.label,
        "params": case.params,
        "dtype": case.dtype,
        "input_hash": input_hash(host),
        "helion_path": str(Path(helion.__file__).parent.parent),
        # Which suite definition timed the cell (reduce tells rope's MLX arm
        # by it: mx.fast.rope from llm-4 on, composed ops before).
        "manifest_version": manifest.VERSION,
    }
    t0 = time.perf_counter()
    expected = op.reference(*host.values())
    gates = harness.check_gates(kern, op, host)
    meta["reference_s"] = time.perf_counter() - t0
    dtypes = harness.expected_dtypes(op, host)
    device: dict[str, Any] = {}
    provs: list[Provider] = []
    records: dict[str, dict[str, Any]] = {}
    for name in provider_names:
        rec: dict[str, Any] = {}
        records[name] = rec
        if runtime_of(name) == "mlx" and not mlx_available():
            rec.update(status="unsupported_provider", error="mlx missing")
            continue
        harness.release_memory()
        cache0 = cache_state() if name == "helion" else {}
        misses0 = counters["autotune"]["cache_miss"]
        try:
            bound = bind(name, op, host, device)
        except Exception as error:
            rec.update(status=harness.classify(error), error=harness.first_line(error))
            continue
        pinned: dict[str, Any] = {}
        if name == "helion":
            pinned = tune_record_configs(op, tune_path, meta["input_hash"])
            for kernel in op.HELION_KERNELS:
                if kernel.name in pinned:
                    kernel.configs = [pinned[kernel.name]]
            if pinned:
                rec["pinned_from_tune_record"] = {k: repr(v) for k, v in pinned.items()}
        rtol, atol = harness.check_tolerance(kern, op, name, case.dtype, host)

        def compare(
            host_out: object, rtol: float = rtol, atol: float = atol, name: str = name
        ) -> dict[str, Any]:
            check = harness.gated_compare(
                host_out, expected, rtol, atol, dtypes, name, gates
            )
            return vars(check)

        p = Provider(
            name=name,
            runtime=runtime_of(name),
            call=bound.call,
            complete=bound.complete,
            to_host=bound.to_host,
        )
        try:
            rec["check"] = protocol.check_provider(p, compare)
        except Exception as error:
            rec.update(status=harness.classify(error), error=harness.first_line(error))
            continue
        if name == "helion":
            kernels = helion_evidence(op)
            # Written or rewritten configs: a corrupt cache entry that is
            # re-tuned keeps its file name.
            new = {n for n, st in cache_state().items() if cache0.get(n) != st}
            source = harness._config_source(kernels, new)
            if pinned and source == "cache":
                source = "tune_record"
            evidence: dict[str, Any] = {
                "kernels": kernels,
                "config_source": source,
                "new_cache_files": sorted(new),
            }
            rec["evidence"] = evidence
            missing = {k.name for k in op.HELION_KERNELS} - {
                k["kernel"] for k in kernels
            }
            other = sorted({k["backend"] for k in kernels} - {"metal"})
            if not kernels or missing or other:
                rec.update(
                    status="runtime_error", error=f"not all on Metal: {missing} {other}"
                )
                continue
            # A search that writes nothing (a cache it may not read or write)
            # leaves the files alone: the autotuner's miss counter sees it.
            evidence["cache_misses"] = counters["autotune"]["cache_miss"] - misses0
            if evidence["cache_misses"] or source not in ("cache", "tune_record"):
                rec.update(
                    status="retuned",
                    error="Helion tuned during the timing phase (no cached config)",
                )
                continue
        if not rec["check"]["passed"]:
            rec.update(status="failed_correctness", error=_reason(rec["check"]))
            continue
        try:
            rec["dispatch"] = protocol.count_dispatches(p)
        except Exception as error:
            rec.update(status=harness.classify(error), error=harness.first_line(error))
            continue
        rec["status"] = "ok"
        provs.append(p)
    for name in aa:
        base = next((p for p in provs if p.name == name), None)
        if base is not None:
            provs.append(
                Provider(
                    name=f"{name}_aa",
                    runtime=base.runtime,
                    call=base.call,
                    complete=base.complete,
                    to_host=base.to_host,
                    alias_of=name,
                )
            )
    return provs, records, meta, device


def _reason(check: dict[str, Any]) -> str:
    for key in ("unpoisoned", "poison_nan", "poison_finite"):
        c = check.get(key) or {}
        if not c.get("passed"):
            return f"{key}: {c.get('reason')}"
    return "?"


def time_cell(
    kernel_name: str, index: str, out: Path, provider_names: list[str], aa: list[str]
) -> None:
    capture = MslCapture()
    record: dict[str, Any] = {
        "cell": cell_id(kernel_name, index),
        "phase": "time",
        "protocol": protocol.PROTOCOL,
        "thermal_start": TRACE.thermal(),
        "memory_free_pct_start": protocol.memory_free_pct(),
        "status": "running",
    }
    protocol.write_json(out, record)
    # The tune record lives beside the config cache the cell replays
    # (TRACK/helion_cache -> TRACK/tune), also for a later session that
    # writes its records to another directory.
    tune_path = Path(os.environ.get("HELION_CACHE_DIR", "")).parent / "tune" / out.name
    if not tune_path.exists():
        tune_path = out.parent.parent / "tune" / out.name
    provs, records, meta, device = build(
        kernel_name, index, provider_names, aa, tune_path
    )
    record.update(meta)
    record["providers"] = records
    msl_dir = out.parent / "msl" / meta["cell"].replace(":", "__")
    seen = []
    for name, source in capture.sources:
        digest = protocol.sha256_text(source)
        path = msl_dir / f"{name}_{digest[:12]}.metal"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
        seen.append(
            {
                "kernel": name,
                "sha256": digest,
                "lowering": protocol.lowering_of(source),
                "path": str(path),
            }
        )
    record["msl_compiled"] = seen
    compiled_before_timing = len(capture.sources)
    have = {p.name for p in provs}
    if "helion" not in have:
        record["status"] = records.get("helion", {}).get("status", "no_helion")
        protocol.write_json(out, record)
        return
    if len(have) < 2:
        record["status"] = "no_baseline"
        protocol.write_json(out, record)
        return
    torch.compiler.set_stance("fail_on_recompile")
    try:
        timing = protocol.time_providers(provs, baseline_order_seed=meta["cell"])
    finally:
        torch.compiler.set_stance("default")
    record["timing"] = timing
    record["msl_compiled_during_timing"] = len(capture.sources) - compiled_before_timing
    record["cb_dropped"], record["names_dropped"] = protocol.Trace.dropped()
    record["thermal_end"] = TRACE.thermal()
    record["memory_free_pct_end"] = protocol.memory_free_pct()
    if record["msl_compiled_during_timing"]:
        record["status"] = "compiled_during_timing"
    else:
        record["status"] = protocol.timing_status(timing)
    protocol.write_json(out, record)


def run(phase: str, cell: str, out: Path) -> None:
    """The worker entry point (``worker.py``): ``phase`` of ``cell`` -> ``out``."""
    kernel_name, index = cell.split(":", 1)
    if phase == "tune":
        tune(kernel_name, index, out)
    else:
        providers = os.environ.get(
            "METAL_CAMPAIGN_PROVIDERS", "helion,mlx,mlx_compile"
        ).split(",")
        aa = [x for x in os.environ.get("METAL_CAMPAIGN_AA", "").split(",") if x]
        time_cell(kernel_name, index, out, providers, aa)
