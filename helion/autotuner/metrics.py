from __future__ import annotations

import dataclasses
import functools
import hashlib
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._compiler.device_ir import DeviceIR
    from ..runtime.structural_policy import StructuralPolicy


_post_autotune_hooks: list[Callable[[AutotuneMetrics], None]] = []


def register_post_autotune_hook(hook: Callable[[AutotuneMetrics], None]) -> None:
    _post_autotune_hooks.append(hook)


def remove_post_autotune_hook(hook: Callable[[AutotuneMetrics], None]) -> None:
    _post_autotune_hooks.remove(hook)


def _run_post_autotune_hooks(metrics: AutotuneMetrics) -> None:
    for hook in _post_autotune_hooks:
        hook(metrics)


@dataclasses.dataclass
class AutotuneMetrics:
    _start_time: float = dataclasses.field(default_factory=time.perf_counter)
    num_configs_tested: int = 0
    num_compile_failures: int = 0
    num_worker_failures: int = 0
    num_accuracy_failures: int = 0
    num_unique_sources: int = 0
    num_source_deduplications: int = 0
    num_generations: int = 0
    autotune_time: float = 0.0
    best_perf_ms: float = 0.0
    kernel_name: str = ""
    kernel_source: str = ""
    input_shapes: str = ""
    dtypes: str = ""
    hardware: str = ""
    random_seed: int = 0
    search_algorithm: str = ""
    num_isolated_rebenchmark_timeouts: int = 0
    # Benchmark jobs that raised past their candidate's compile and first
    # call (the candidate's timing job from there on, its accuracy check, a
    # re-timing), and the re-timings among them, which gave no reading. The
    # job raised in the benchmark worker, or, for an accuracy check or a
    # re-timing, this process failed before the job reached it (a wrapper
    # that cannot be serialized under input banks). A candidate that raises
    # in its compile and first call counts in ``num_compile_failures`` only.
    # Two kinds of job that raised are not counted here, whatever their
    # phase (``LocalBenchmarkProvider._report_worker_exception``). One whose
    # exception this process could not restore (the CuTe DSL's CUDA runtime
    # error, one that does not pickle) arrives as a
    # ``BenchmarkSubprocessError``, like a worker that died: a candidate
    # counts in ``num_worker_failures``, and a re-timing, which keeps its
    # earlier timing, in no counter; both are warned about. One that raised
    # a sticky CUDA error, whose worker is replaced, has its own warning.
    # A multi-shape search counts the jobs of every shape's provider; its
    # re-timings run the shapes' candidate jobs again, so one that raises
    # there counts as a job and not among the re-timings.
    num_worker_job_exceptions: int = 0
    num_isolated_rebenchmark_exceptions: int = 0
    num_successful_candidate_measurements: int = 0
    selected_config: dict[str, object] | None = None
    selected_source_hash: str | None = None
    selected_source_was_measured: bool = False
    search_phase_metrics: dict[str, object] | None = None
    final_selection: dict[str, object] | None = None
    compiler_refinement: dict[str, object] | None = None

    def finalize(self) -> None:
        self.autotune_time = time.perf_counter() - self._start_time

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "kernel_name": self.kernel_name,
            "kernel_source": self.kernel_source,
            "input_shapes": self.input_shapes,
            "dtypes": self.dtypes,
            "hardware": self.hardware,
            "random_seed": self.random_seed,
            "search_algorithm": self.search_algorithm,
            "num_configs_tested": self.num_configs_tested,
            "num_compile_failures": self.num_compile_failures,
            "num_worker_failures": self.num_worker_failures,
            "num_isolated_rebenchmark_timeouts": (
                self.num_isolated_rebenchmark_timeouts
            ),
            "num_worker_job_exceptions": self.num_worker_job_exceptions,
            "num_isolated_rebenchmark_exceptions": (
                self.num_isolated_rebenchmark_exceptions
            ),
            "num_accuracy_failures": self.num_accuracy_failures,
            "num_successful_candidate_measurements": (
                self.num_successful_candidate_measurements
            ),
            "num_unique_sources": self.num_unique_sources,
            "num_source_deduplications": self.num_source_deduplications,
            "num_generations": self.num_generations,
            "autotune_time": self.autotune_time,
            "best_perf_ms": self.best_perf_ms,
            "selected_config": self.selected_config,
            "selected_source_hash": self.selected_source_hash,
            "selected_source_was_measured": self.selected_source_was_measured,
        }
        if self.search_phase_metrics is not None:
            result["search_phase_metrics"] = self.search_phase_metrics
        if self.final_selection is not None:
            result["final_selection"] = self.final_selection
        if self.compiler_refinement is not None:
            result["compiler_refinement"] = self.compiler_refinement
        return result


# Only codegen/perf-affecting settings belong in run_id; full settings stay in
# metadata. Keep sorted for a stable wire format.
_CODEGEN_SETTINGS: tuple[str, ...] = (
    "allow_warp_specialize",
    "backend",
    "debug_dtype_asserts",
    "dot_precision",
    "fast_math",
    "index_dtype",
    "pallas_collective_id",
    "pallas_interpret",
    "pallas_topk_recall_target",
    "persistent_reserved_sms",
    "static_shapes",
    "triton_do_not_specialize",
)


def _codegen_signature(settings: dict[str, object] | None) -> str:
    """Generates a stable, reproducible run_id string based on code-generation
    settings. Iterates through a fixed, sorted list of settings. Missing keys
    are marked as None. Any change to a codegen-affecting setting automatically
    changes the run_id. The complete settings are stored separately in the
    metadata.
    """
    if not settings:
        return ""
    return ", ".join(f"{name}={settings.get(name)}" for name in _CODEGEN_SETTINGS)


@dataclasses.dataclass
class KernelMetadata:
    """A metadata record containing the full context (source, shapes, dtypes, hardware,
    settings) for an autotune run computed lazily on first access. Saved as a single JSON
    line in <autotune_log>.meta.jsonl, acting as a sidecar to the configuration CSV.
    Telemetry CSV rows map many-to-one to this metadata record using run_id as the foreign
    key.
    """

    kernel_name: str = ""
    kernel_source: str = ""
    input_shapes: str = ""
    dtypes: str = ""
    hardware: str = ""
    settings: dict[str, object] | None = None
    # Derived artifact source; never part of dataclass identity or run_id.
    _device_ir: DeviceIR | None = dataclasses.field(
        default=None, repr=False, compare=False, hash=False
    )
    cute_structural_policy: StructuralPolicy | None = None
    # The kernel's ``config_model.features.kernel_features``, which a config
    # model trains on; derived, so not part of the identity either.
    kernel_features: dict[str, object] | None = dataclasses.field(
        default=None, repr=False, compare=False, hash=False
    )

    @functools.cached_property
    def run_id(self) -> str:
        """Stable content hash for joining CSV rows to sidecar metadata."""
        # _device_ir is derived from these fields, so it must stay out of identity.
        payload = (
            f"{self.kernel_source}\x00{_codegen_signature(self.settings)}\x00"
            f"{self.input_shapes}\x00{self.dtypes}\x00{self.hardware}"
        )
        if self.cute_structural_policy is not None:
            payload += (
                f"\x00cute_structural_policy:{self.cute_structural_policy.identity()}"
            )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "run_id": self.run_id,
            "kernel_name": self.kernel_name,
            "kernel_source": self.kernel_source,
            "input_shapes": self.input_shapes,
            "dtypes": self.dtypes,
            "hardware": self.hardware,
            "settings": self.settings,
            "ir_graph": self.ir_graph,
        }
        if self.cute_structural_policy is not None:
            result["cute_structural_policy"] = self.cute_structural_policy.to_dict()
        if self.kernel_features is not None:
            result["kernel_features"] = self.kernel_features
        return result

    @functools.cached_property
    def ir_graph(self) -> dict[str, object] | None:
        if self._device_ir is None:
            return None
        from ._metadata.ir_features import _has_networkx_node_link
        from ._metadata.ir_features import extract_ir_graph

        # Old/absent networkx degrades to None (extract_ir_graph would raise); a
        # missing optional dep must not drop the whole record via the end_run guard.
        if not _has_networkx_node_link():
            return None
        return extract_ir_graph(self._device_ir)
