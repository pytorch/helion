#!/usr/bin/env python3
"""Run every pretuned kernel's benchmark sweep and emit aggregate metrics as JSON.

Drives the nightly pretuned-kernel dashboard pipeline. Each registered kernel
module defines a ``main()`` that benchmarks its checked-in Helion heuristic
against one or more reference baselines and returns aggregate metrics::

    {"helion_wins": .., "total": .., "geomean": .., "best_speedup": ..,
     "baselines": {"name": {..}}}

This script runs each ``main()`` and writes a JSON list of per-kernel records
that ``.github/dashboard/build_pretuned_dashboard_data.py`` aggregates for the
dashboard's Pretuned tab. A kernel that crashes (e.g. no heuristic for the
current GPU) is recorded with an ``error`` field so the rest of the sweep still
reports.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from types import ModuleType

PRETUNED_KERNELS_DIR = Path(__file__).resolve().parent
REPO_ROOT = PRETUNED_KERNELS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from helion._hardware import get_hardware_info  # noqa: E402  (needs the sys.path setup)

# Module file stem == kernel name; the module lives in pretuned_kernels/<name>/,
# megakernels/<name>/ or a model-family folder megakernels/<family>/.  Ordered
# cheap-to-expensive so a partial run (e.g. timeout) still captures the quick
# kernels.
KERNELS = [
    "vector_add",
    "rope",
    "rms_norm",
    "layer_norm",
    "sum_cute",
    "row_amax_cute",
    "vector_norm_cute",
    "l2_normalize_cute",
    "logsumexp_cute",
    "group_norm_cute",
    "instance_norm_cute",
    "weight_norm_cute",
    "mask_padded_routes_cute",
    "shared_expert_gate_cute",
    "pointwise_cute",
    "rms_norm_fwd_cute",
    "softmax",
    "bmm_cute",
    "matmul_cute",
    "addmm_cute",
    "baddbmm_cute",
    "addmv_cute",
    "chunk_bmm_cute",
    "scaled_mm",
    "scale_mm_cute",
    "nvfp4_gemv",
    "nvfp4_gemv_cute",
    "mxfp8_gemm",
    "mxfp8_gemm_cute",
    # MXFP4 dense GEMM; its heuristic is for ROCm gfx950 (MI350X) alone.
    "mxfp4_gemm",
    # SM120 (RTX 50xx) CuTe native plans; their heuristics are for sm120 alone.
    "mxfp8_gemm_sm120",
    "nvfp4_gemm_sm120",
    "w4a8_gemm_sm120",
    "nvfp4_kv_attention_sm120",
    # RTX 50-series (sm120) CuTe: int4 x int8 prefill linears.
    "int4_int8_gemm_cute",
    "int4_int8_gate_up_cute",
    # RTX 50-series (sm120) CuTe: prefill attention over a BF16 KV pool.
    "bf16_kv_prefill_attention_cute",
    # B200 tcgen05 register-fragment epilogues.
    "projection_rotary",
    "interleaved_swiglu",
    "cross_entropy",
    # B200 CuTe: the norm backward kernels of examples/, at TritonBench's inputs.
    "layer_norm_bwd_cute",
    "rms_norm_bwd_cute",
    # B200 CuTe: gather_gemv of examples/, at TritonBench's inputs.
    "gather_gemv_cute",
    # Ported from vLLM (vllm/kernels/helion/ops); torch-native baselines.
    "silu_mul_fp8",
    "dynamic_per_token_scaled_fp8_quant",
    "per_token_group_fp8_quant",
    "rms_norm_dynamic_per_token_quant",
    "rms_norm_per_block_quant",
    "silu_and_mul_per_block_quant",
    "fused_qk_norm_rope",
    # Pretuned model regions. Each backend has its own dashboard row.
    "kda_decode",
    "qwen3_decode_layer",
    "qwen3_decode_layer_bf16",
    "qwen3_30b_a3b_moe",
    "llama32_1b_decode_layer_bf16",
    "gemma4_a4b_moe",
    "gemma4_a4b_moe_cute",
    "gpt_oss_moe",
    "flash_mla",
    "flash_mla_cute",
    "deepseek_v3_moe_nvfp4",
    # External grouped references compile substantial CuTe/DeepGEMM code.
    "grouped_gemm",
    "grouped_gemm_deepgemm",
    # GB300 CuTe: Dist-MoE's kernels of pretuned_kernels/dist_moe/kernels, at the
    # bindings its benchmark cells ran; eager PyTorch baselines.
    "dist_moe",
]

# Map a compute capability (heuristic file suffix) to a hardware alias (gfx950
# also covers MI355X). Each benchmark job passes its alias with --hardware.
_HARDWARE_BY_COMPUTE = {
    "sm90": "h100",
    "sm100": "b200",
    "sm103": "gb300",
    "gfx950": "mi350x",
}


def _kernel_directory(name: str) -> Path:
    megakernel = PRETUNED_KERNELS_DIR / "megakernels" / name
    if megakernel.is_dir():
        return megakernel
    # Model-family folders (megakernels/qwen3_8b/) hold several kernels' modules.
    family = sorted((PRETUNED_KERNELS_DIR / "megakernels").glob(f"*/{name}.py"))
    return family[0].parent if family else PRETUNED_KERNELS_DIR / name


def parse_kernel_names(value: str) -> list[str]:
    """Parse the comma-separated kernel input used by CLI and CI dispatches."""
    return [name.strip() for name in value.split(",") if name.strip()]


def grouped_reference_requirements(value: str) -> dict[str, bool]:
    """Return which external grouped references a selected sweep requires."""
    selected = set(parse_kernel_names(value))
    return {
        "cutlass": not selected or "grouped_gemm" in selected,
        "deepgemm": not selected or "grouped_gemm_deepgemm" in selected,
    }


def _supported_hardware(name: str) -> set[str]:
    """Hardware a kernel is pretuned for, inferred from its checked-in heuristics.

    Each ``_helion_aot_<name>_cuda_sm<NN>.py`` or
    ``_helion_aot_<name>_rocm_gfx<arch>.py`` file declares a compute capability
    the kernel ships a config for; map those to hardware aliases. This is the
    single source of truth -- no per-kernel declaration to keep in sync.
    """
    hardware = set()
    for path in _kernel_directory(name).glob(f"_helion_aot_{name}_*.py"):
        # ``cuda_``/``rocm_`` must follow ``<name>_`` directly, so a sibling
        # kernel sharing the prefix (``<name>_bf16``) is not counted. ROCm
        # heuristics are named after the base arch; a legacy name with target
        # features (``gfx950:sramecc+:xnack-``) loads only on a GPU with exactly
        # those features, so it does not count.
        match = re.fullmatch(
            rf"_helion_aot_{re.escape(name)}_(?:cuda_(sm\d+)|rocm_(gfx[0-9a-f]+))\.py",
            path.name,
        )
        if match:
            compute = match.group(1) or match.group(2)
            hardware.add(_HARDWARE_BY_COMPUTE.get(compute, compute))
    return hardware


def _import_kernel_module(name: str) -> ModuleType:
    # Flat private module name (no dotted parent package, which Helion's
    # global-scope resolution would try to import) that avoids clashing with
    # examples/<name>.py.
    module_name = f"_helion_pretuned_run_{name}"
    file_path = _kernel_directory(name) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so Helion can resolve kernels that reference
    # module-level globals (global_scope_origin does sys.modules[__name__]).
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _compute_capability() -> str:
    # The runtime's GPU identity (on ROCm the arch, not torch's "sm95" for
    # gfx950), so the runner agrees with the AOT heuristic lookup. The ROCm
    # report may carry target features ("gfx950:sramecc+:xnack-").
    return get_hardware_info().compute_capability.split(":")[0]


def run_kernel(name: str, current_hardware: str) -> dict:
    record: dict[str, object] = {"kernel": name}
    # Only benchmark a kernel on the hardware its checked-in heuristics target.
    supported = sorted(_supported_hardware(name))
    record["pretuned_hardware"] = supported
    if current_hardware not in supported:
        record["skipped"] = (
            f"pretuned for {supported}; current hardware is {current_hardware}"
        )
        print(f"Skipping {name}: {record['skipped']}")
        return record
    try:
        module = _import_kernel_module(name)
        # main(verbose=True) prints the per-shape table (relayed to CI logs) and
        # returns the metrics dict directly -- no stdout scraping.
        metrics = module.main(verbose=True)
        # main() can report a skip instead of metrics: an
        # architecture-matched device can expose fewer SMs than the
        # checked-in schedule requires (e.g. a partition), or a comparison
        # baseline can be intentionally unavailable on this platform.
        if "skipped" in metrics:
            record["skipped"] = metrics["skipped"]
            return record
        record.update(
            helion_wins=int(metrics["helion_wins"]),
            total=int(metrics["total"]),
            geomean=float(metrics["geomean"]),
            best_speedup=float(metrics["best_speedup"]),
            cudagraph=bool(module.use_cudagraph()),
        )
        # Optional per-baseline breakdown (helion vs each specific baseline),
        # for the dashboard's per-kernel dropdown.
        if metrics.get("baselines"):
            record["baselines"] = metrics["baselines"]
    except (
        Exception
    ) as exc:  # Keep going: one kernel's failure shouldn't sink the report.
        record["error"] = f"{type(exc).__name__}: {exc}"
        print(f"ERROR running {name}: {record['error']}", file=sys.stderr)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="pretuned-bench.json")
    parser.add_argument(
        "--kernels",
        default=",".join(KERNELS),
        help="Comma-separated kernel names to run (default: all).",
    )
    parser.add_argument(
        "--hardware",
        default="",
        help="Hardware alias to match against each kernel's checked-in heuristic "
        "files (default: derived from the GPU's compute capability).",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for pretuned kernel benchmarks.")

    device = torch.cuda.get_device_name()
    compute = _compute_capability()
    current_hardware = args.hardware or _HARDWARE_BY_COMPUTE.get(compute, compute)
    print(f"GPU: {device} ({compute}); hardware={current_hardware}")

    kernels = parse_kernel_names(args.kernels)
    records = []
    for name in kernels:
        print(f"\n{'=' * 60}\nBenchmarking pretuned kernel: {name}\n{'=' * 60}")
        record = run_kernel(name, current_hardware)
        record["device"] = device
        record["compute_capability"] = compute
        records.append(record)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(records, f, indent=2)
    ok = sum(1 for r in records if "geomean" in r)
    print(f"\nWrote {len(records)} kernel records ({ok} with data) to {args.output}")


if __name__ == "__main__":
    main()
