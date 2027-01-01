"""Package a confirmed autotune result for native source optimization."""

from __future__ import annotations

import ast
import dataclasses
import datetime
import json
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch.utils._pytree import tree_flatten
from torch.utils._pytree import tree_map

from .._hardware import get_hardware_info
from .._process_state import outside_of_searches
from ..language.constexpr import ConstExpr
from .accuracy import effective_fp8_accuracy
from .accuracy import is_fp8_dtype
from .accuracy import keyable_accuracy_check
from .accuracy import same_values
from .benchmark_provider import _materialize_multi_shape_config
from .benchmark_provider import _MultiShapeAutotuneArgs
from .benchmark_provider import _outside_of_the_search
from .benchmarking import do_bench_generic
from .benchmarking import synchronize_device
from .handoff_agent import HandoffAgentResult
from .handoff_agent import HandoffRequest
from .handoff_agent import run_agent_rounds
from .handoff_evaluation import HandoffEvaluation
from .handoff_evaluation import _alias_signature
from .handoff_evaluation import _artifact_path
from .handoff_evaluation import _device_context
from .handoff_evaluation import evaluate_handoff
from .handoff_inputs import _clone_inputs
from .handoff_inputs import _save_inputs
from .handoff_prompt import build_handoff_prompt

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..runtime.settings import Settings
    from .base_cache import AutotuneCacheBase
    from .base_search import BaseSearch
    from .handoff import HandoffCandidate
    from .handoff import HandoffMeasurement
    from .handoff import HandoffPoint
    from .handoff_agent import SourceAgent
    from .logger import AutotuningLogger


@dataclasses.dataclass(frozen=True)
class HandoffBundle:
    """An editable native-source workspace, independent of its original kernel.

    Construct with an existing directory to reopen a saved bundle. Source agents
    receive a :class:`HandoffRequest` and return complete replacement files keyed
    by their relative source paths; they need no Helion configuration or
    BoundKernel.
    """

    directory: Path

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads((self.directory / "manifest.json").read_text())

    @property
    def prompt(self) -> str:
        return (self.directory / "prompt.md").read_text()

    @property
    def sources(self) -> dict[str, str]:
        directory = self.directory.resolve()
        return {
            case["source"]: _artifact_path(directory, case["source"]).read_text()
            for case in self.manifest["cases"]
        }

    def evaluate(
        self,
        *,
        repetitions: int = 5,
        timeout: float = 120,
        deadline: float | None = None,
    ) -> HandoffEvaluation:
        """Validate and measure the current native sources, saving the result."""
        return evaluate_handoff(
            self.directory, repetitions=repetitions, timeout=timeout, deadline=deadline
        )

    def run_agent(
        self,
        agent: SourceAgent,
        *,
        repetitions: int = 5,
        timeout: float = 120,
    ) -> HandoffEvaluation:
        """Apply one agent proposal and evaluate it; round selection is separate."""
        paths = set(self.sources)
        request = HandoffRequest(self.prompt, self.sources, None, math.inf)
        with outside_of_searches(), _outside_of_the_search():
            replacements = agent(request)
        if not replacements or not replacements.keys() <= paths:
            raise ValueError(
                "Agent must replace one or more existing native source files"
            )
        if any(not isinstance(source, str) for source in replacements.values()):
            raise TypeError("Agent replacements must contain complete source strings")
        directory = self.directory.resolve()
        writes = [
            (_artifact_path(directory, path), source)
            for path, source in replacements.items()
        ]
        for path, source in writes:
            path.write_text(source)
        return self.evaluate(repetitions=repetitions, timeout=timeout)

    def run_agent_rounds(
        self,
        agent: SourceAgent,
        *,
        budget_seconds: float,
        repetitions: int = 5,
        timeout: float = 120,
        log: AutotuningLogger | None = None,
    ) -> HandoffAgentResult:
        """Run bounded proposals, retaining only validated, noise-separated gains.

        Set a wall-clock budget. ``agent`` receives a :class:`HandoffRequest`
        per round and returns replacement sources, or ``None`` to stop; see
        :func:`~helion.autotuner.handoff_agent.run_agent_rounds`. Sources,
        feedback, and decisions are saved under ``agent_runs/``.
        """
        return run_agent_rounds(
            self,
            agent,
            budget_seconds=budget_seconds,
            repetitions=repetitions,
            timeout=timeout,
            log=log,
        )


def _input_metadata(args: Sequence[object]) -> object:
    storage_groups: dict[object, int] = {}

    def describe(value: object) -> object:
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()._cdata
            group = storage_groups.setdefault(storage, len(storage_groups))
            return {
                "type": "Tensor",
                "shape": list(value.shape),
                "stride": list(value.stride()),
                "dtype": str(value.dtype),
                "device": str(value.device),
                "storage_offset": value.storage_offset(),
                "storage_group": group,
                "requires_grad": value.requires_grad,
            }
        if isinstance(value, float) and not math.isfinite(value):
            return {"type": "float", "value": str(value)}
        if value is None or isinstance(value, (bool, int, float, str)):
            return {"type": type(value).__name__, "value": value}
        if isinstance(value, (torch.dtype, torch.device)):
            return {"type": type(value).__name__, "value": str(value)}
        raise TypeError(f"Unsupported handoff input type: {type(value).__name__}")

    return tree_map(describe, args)


def _finite_json(value: object) -> object:
    """Represent rejected/nonfinite measurements as JSON null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite_json(item) for item in value]
    return value


def _autotune_evidence(point: HandoffPoint) -> dict[str, Any]:
    def observation(value: HandoffCandidate | HandoffMeasurement) -> dict[str, Any]:
        result = dataclasses.asdict(value)
        result["config"] = dict(result["config"])
        return result

    return cast(
        "dict[str, Any]",
        _finite_json(
            {
                "reason": point.reason,
                "config": dict(point.config),
                "progress": dataclasses.asdict(point.progress),
                "finalists": [observation(value) for value in point.finalists],
                "measurements": [observation(value) for value in point.measurements],
            }
        ),
    )


def _tolerances(
    settings: Settings,
    output: object,
    inputs: Sequence[object],
    post_args: Sequence[object],
) -> tuple[float, float]:
    # Match autotuning's FP8 rule (exact bytes under the 'bitwise' mode, one
    # dequantized ulp plus the default tolerances under 'ulp'); unchanged
    # input dtypes should not weaken the checks on an FP8 output.
    outputs, _ = tree_flatten(output)
    before, _ = tree_flatten(inputs)
    after, _ = tree_flatten(post_args)
    dtypes = {value.dtype for value in outputs if isinstance(value, torch.Tensor)}
    for original, result in zip(before, after, strict=True):
        if isinstance(original, torch.Tensor) and isinstance(result, torch.Tensor):
            lhs = (
                original.view(torch.uint8) if is_fp8_dtype(original.dtype) else original
            )
            rhs = result.view(torch.uint8) if is_fp8_dtype(result.dtype) else result
            # An unchanged input holding a NaN is unchanged.
            if not same_values(rhs, lhs):
                dtypes.add(result.dtype)
    atol, rtol = settings.autotune_baseline_atol, settings.autotune_baseline_rtol
    if (
        atol is None
        and rtol is None
        and dtypes
        and all(map(is_fp8_dtype, dtypes))
        and effective_fp8_accuracy(settings) == "bitwise"
    ):
        return 0.0, 0.0
    return atol if atol is not None else 0.01, rtol if rtol is not None else 0.01


def _accuracy(
    settings: Settings,
    output: object,
    inputs: Sequence[object],
    post_args: Sequence[object],
) -> dict[str, object]:
    """The case's elementwise tolerances from ``AccuracyCheck`` or the
    ``autotune_baseline_*`` settings (``_tolerances``). Handoff keeps this
    stricter check. The search's fp16/bf16 roundoff allowance depends on
    repeated execution of its baseline and is not exported.

    ``atol_scale`` is the check's per-tensor atol scaling (None, "rms" or
    "peak"); ``scale_atol`` repeats ``atol_scale == "rms"`` for evaluators
    that predate ``atol_scale``. They cannot apply "peak", so a bundle with a
    "peak" case is schema version 2, which they refuse.
    """
    check = keyable_accuracy_check(settings)
    if check is not None:
        atol, rtol = float(check.atol), float(check.rtol)
        atol_scale = check.atol_scale
        fp8_accuracy = check.effective_fp8_accuracy
    else:
        atol, rtol = _tolerances(settings, output, inputs, post_args)
        atol_scale = "rms" if settings.autotune_baseline_atol is None else None
        fp8_accuracy = effective_fp8_accuracy(settings)
    return {
        "atol": atol,
        "rtol": rtol,
        "atol_scale": atol_scale,
        "scale_atol": atol_scale == "rms",
        "fp8_accuracy": fp8_accuracy,
    }


def _dependencies(source: str) -> list[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return sorted(roots - sys.stdlib_module_names)


_EVALUATE_SCRIPT = '''"""Validate and benchmark this bundle's current native sources."""
import argparse
import dataclasses
import json
from pathlib import Path

from helion.autotuner import evaluate_handoff

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    result = evaluate_handoff(
        Path(__file__).resolve().parent,
        repetitions=args.repetitions,
        timeout=args.timeout,
    )
    print(json.dumps(dataclasses.asdict(result), indent=2, allow_nan=False))
    raise SystemExit(0 if result.ok else 1)
'''


def build_handoff(
    autotuner: BaseSearch | AutotuneCacheBase,
    point: HandoffPoint,
    directory: str | Path,
    *,
    reference_fn: Callable[..., object] | None = None,
    repetitions: int = 5,
    timeout: float = 120,
    timing: str | None = None,
) -> HandoffBundle:
    """Export a selected kernel, freeze its workload, and verify a native baseline.

    ``directory`` must be new. Each bound shape gets a standalone module with
    its original entrypoint. References come from ``reference_fn``, then the
    configured autotune baseline, or otherwise the confirmed original kernel.
    The confirmed original defines input mutations and output aliases; custom
    references supply output values. Evaluation needs Helion, but the
    exported kernels and agent source replacements do not.

    CUDA bundles default to GPU-only graph timing; ``timing`` can explicitly
    select a native policy. Autotuning retains its own timing policy.
    An ``AccuracyCheck`` carries into the bundle; arbitrary accuracy or
    benchmark callbacks and distributed workloads are unsupported.
    Unsupported standalone export paths raise the backend's error.
    The resulting bundle contains no BoundKernel or search object.
    """
    # Runtime imports avoid the kernel -> autotuner package import cycle.
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import OutputCodeOptions
    from .base_cache import AutotuneCacheBase

    search = (
        autotuner.autotuner if isinstance(autotuner, AutotuneCacheBase) else autotuner
    )
    multi = search.args if isinstance(search.args, _MultiShapeAutotuneArgs) else None
    cases = multi.cases if multi else ((search.kernel, tuple(search.args)),)
    if timing is not None and timing not in ("cuda_graph", "cuda_event", "wall_clock"):
        raise ValueError(f"Unsupported handoff timing mode: {timing}")
    for bound, _ in cases:
        if not isinstance(bound, BoundKernel):
            raise TypeError(
                "build_handoff requires a BoundKernel with standalone export"
            )
        if bound.env.process_group_name is not None:
            raise NotImplementedError("Distributed handoff evaluation is not supported")
        if (
            bound.settings.autotune_baseline_accuracy_check_fn is not None
            and keyable_accuracy_check(bound.settings) is None
        ):
            raise NotImplementedError(
                "Handoff supports an exact AccuracyCheck, not a subclass or "
                "other accuracy callback"
            )
        if bound.settings.autotune_benchmark_fn is not None:
            raise NotImplementedError(
                "Handoff does not support custom benchmark callbacks"
            )

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    config = (
        _materialize_multi_shape_config(search.config_spec, point.config, multi)
        if multi
        else point.config
    )
    case_metadata = []
    for index, (bound, args) in enumerate(cases):
        assert isinstance(bound, BoundKernel)
        default_timing = (
            "cuda_graph"
            if bound.env.device.type == "cuda" and torch.version.hip is None
            else "wall_clock"
            if bound.env.backend.get_do_bench() is do_bench_generic
            or bound.env.device.type not in ("cuda", "xpu")
            else "cuda_event"
        )
        case_timing = timing or default_timing
        case_dir = directory / f"case_{index}"
        case_dir.mkdir()
        # Export for this case's arguments, defaults it omits included: bools
        # and floats key one bound kernel for every value, and the export
        # follows the case's.
        with bound.env.use_runtime_arg_values(
            dict(
                zip(
                    bound.kernel.signature.parameters,
                    bound.kernel.normalize_args(*args),
                    strict=False,
                )
            )
        ):
            source = bound.to_code(
                config, options=OutputCodeOptions(allow_helion_deps=False)
            )
        (case_dir / "kernel.py").write_text(source)
        (case_dir / "original.py").write_text(source)
        inputs = tuple(
            tree_map(
                lambda value: value.value if isinstance(value, ConstExpr) else value,
                args,
                is_leaf=lambda value: isinstance(value, ConstExpr),
            )
        )
        inputs = _clone_inputs(inputs)
        # Save and compare only the arguments the standalone entry point takes;
        # it may omit ones the backend compiles in (CuTe: score/mask mods).
        entry_inputs = bound.env.backend.standalone_entry_args(bound, inputs)
        _save_inputs(entry_inputs, case_dir / "inputs.pt")
        reference = reference_fn or bound.settings.autotune_baseline_fn
        reference_kind = (
            "reference_fn" if reference_fn is not None else "autotune_baseline_fn"
        )
        post_args = _clone_inputs(inputs)
        entry_post_args = bound.env.backend.standalone_entry_args(bound, post_args)
        with _device_context(inputs), torch.no_grad():
            output = bound.compile_config(config)(*post_args)
            synchronize_device()
            alias_signature = _alias_signature((output, entry_post_args))
            if reference is None:
                reference_kind = "confirmed_original"
            else:
                reference_args = _clone_inputs(inputs)
                with outside_of_searches(), _outside_of_the_search():
                    output = reference(*reference_args)
                    synchronize_device()
        _save_inputs((output, entry_post_args), case_dir / "reference.pt")
        accuracy = _accuracy(bound.settings, output, entry_inputs, entry_post_args)
        case_metadata.append(
            {
                "source": f"case_{index}/kernel.py",
                "entrypoint": bound.kernel.name,
                "backend": bound.env.backend_name,
                "hardware": (
                    dataclasses.asdict(get_hardware_info(bound.env.device))
                    if bound.env.device.type in ("cuda", "xpu", "tpu")
                    else {
                        "device_kind": bound.env.device.type,
                        "runtime_version": torch.__version__,
                    }
                ),
                "input_metadata": _input_metadata(entry_inputs),
                "dependencies": _dependencies(source),
                "static_shapes": bound.settings.static_shapes,
                "default_dtype": str(torch.get_default_dtype()).removeprefix("torch."),
                "reference_kind": reference_kind,
                "alias_signature": alias_signature,
                "timing": case_timing,
                **accuracy,
                "inputs": f"case_{index}/inputs.pt",
                "reference": f"case_{index}/reference.pt",
            }
        )
    manifest = {
        # Version 2 marks "peak" tolerances, which version-1 evaluators would
        # misread as unscaled ones.
        "schema_version": 2
        if any(case["atol_scale"] == "peak" for case in case_metadata)
        else 1,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "objective": {
            "aggregation": multi.aggregation if multi else "geomean",
            "unit": point.objective_unit,
            "reference_latencies": point.reference_latencies,
        },
        "cases": case_metadata,
        "autotune": _autotune_evidence(point),
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (directory / "evaluate.py").write_text(_EVALUATE_SCRIPT)
    bundle = HandoffBundle(directory)
    baseline = bundle.evaluate(repetitions=repetitions, timeout=timeout)
    if not baseline.ok:
        raise RuntimeError(
            f"Standalone handoff baseline failed: {baseline.directory}/evaluation.json"
        )
    manifest["baseline_evaluation"] = dataclasses.asdict(baseline)
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (directory / "prompt.md").write_text(build_handoff_prompt(manifest))
    return bundle
