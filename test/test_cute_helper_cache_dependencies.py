"""External compiled helper edits must invalidate the correct disk artifacts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from test.test_cute_resident_reductions_codegen import _kernel_and_arguments

from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    CuteResidentReductionHeuristic,
)
from helion._testing.cute_cache_sources import helion_imports
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_nvfp4 import bind_native
from helion._testing.cute_nvfp4 import native_config
from helion.autotuner.precompile_future import _load_compiled_fn
from helion.autotuner.precompile_future import _serialize_compiled_fn
from helion.autotuner.precompile_future import _unload_compiled_fn
from helion.runtime.cute import compile_cache
from helion.runtime.cute import launcher
from helion.runtime.cute import source_dependencies

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    files = set(source_dependencies._COMMON_DEPENDENCIES)
    for paths in source_dependencies.wrapper_dependencies().values():
        files.update(paths)
    for relative in files:
        filename = tmp_path / relative
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(f"# {relative}\ndef device_helper():\n    return 1\n")
    monkeypatch.setattr(source_dependencies, "_PACKAGE_ROOT", tmp_path)
    return tmp_path


def _kernel(kind: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        __name__="cute_kernel",
        _helion_cute_source_hash="unchanged generated wrapper and plan",
        _helion_cute_wrapper_plans=[] if kind is None else [{"kind": kind}],
    )


def _key(kernel: SimpleNamespace) -> str | None:
    plans = tuple(repr(plan) for plan in kernel._helion_cute_wrapper_plans)
    return launcher._cute_disk_cache_key(
        kernel, (), (192, 1, 1), plans, None, "--enable-tvm-ffi", 148
    )


# Selected families exercise transitive invalidation and unrelated-family
# isolation; rows vary the edited relationship or the unrelated family.
@pytest.mark.parametrize(
    "kind,edited,unrelated",
    [
        (
            "helion_paged_attention",
            "_compiler/cute/_paged_attention_reference_compute.py",
            "helion_flash",
        ),
        (
            "helion_paged_attention",
            "_compiler/cute/_paged_attention_io.py",
            "helion_flash",
        ),
        (
            "helion_paged_attention",
            "_compiler/cute/_paged_attention_partition.py",
            "helion_flash",
        ),
        (
            "helion_paged_attention",
            "_compiler/cute/_warp_mma_runtime.py",
            "helion_flash",
        ),
        (
            "block_scaled_mma",
            "_compiler/cute/block_scaled_prepare.py",
            "gathered_mma_tma",
        ),
        (
            "gathered_mma_tma",
            "_compiler/cute/gathered_mma_runtime.py",
            "block_scaled_mma",
        ),
        (
            "gathered_mma_tma",
            "_compiler/cute/gathered_mma_runtime.py",
            "tcgen05_ab_tma",
        ),
        (
            "chunk_recurrence_sm100",
            "_compiler/cute/chunk_recurrence_sm100.py",
            "chunk_recurrence_warp_dv4",
        ),
        (
            "chunk_recurrence_warp_dv4",
            "_compiler/cute/affine_recurrence_primitives.py",
            "chunk_recurrence_sm100",
        ),
        (
            "gdn_recurrence_sm100",
            "_compiler/cute/gdn_recurrence_sm100.py",
            "chunk_recurrence_sm100",
        ),
        (
            "gdn_recurrence_sm100",
            "_compiler/cute/gdn_recurrence_geometry.py",
            "chunk_recurrence_warp_dv4",
        ),
        (
            "helion_flash",
            "_compiler/cute/_flash_runtime.py",
            "chunk_recurrence_sm100",
        ),
        (
            "helion_flash",
            "_compiler/cute/_flash_alt_runtime.py",
            "helion_flash_row_mma",
        ),
        (
            "helion_flash_gated",
            "_compiler/cute/_flash_gemm_ptx.py",
            "gathered_mma_tma",
        ),
        (
            "helion_flash_row_mma",
            "_compiler/cute/_flash_row_mma_runtime.py",
            "helion_flash",
        ),
        (
            "helion_warp_mma_gemm",
            "_compiler/cute/_warp_mma_runtime.py",
            "helion_flash_row_mma",
        ),
        (
            "helion_register_subblocks",
            "_compiler/cute/device/ptx.py",
            "helion_flash",
        ),
        (
            "helion_mma_dag_tma",
            "_compiler/cute/device/ptx.py",
            "chunk_recurrence_sm100",
        ),
        (
            "chunk_recurrence_warp_dv4",
            "_compiler/cute/device/ptx.py",
            "chunk_recurrence_sm100",
        ),
        (
            "gdn_recurrence_sm100",
            "_compiler/cute/device/ptx.py",
            "helion_flash",
        ),
        (
            "block_scaled_warp_mma_sm120",
            "_compiler/cute/sm120_block_scaled_runtime.py",
            "block_scaled_mma",
        ),
    ],
)
def test_transitive_helper_changes_only_its_family(
    source_tree: Path, kind: str, edited: str, unrelated: str
) -> None:
    affected, unaffected = _kernel(kind), _kernel(unrelated)
    before = _key(affected), _key(unaffected)
    (source_tree / edited).write_text("def helper():\n    return 9\n")
    assert _key(affected) != before[0]
    assert _key(unaffected) == before[1]


def test_absolute_language_constant_changes_compiled_family_keys(
    source_tree: Path,
) -> None:
    path = source_tree / "language/_gelu_tanh_approx.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("GELU_ERF_INV_SQRT2 = 0.7071067811865476\n")
    kernels = [_kernel(kind) for kind in ("helion_flash", "tcgen05_grouped_rna")]
    unrelated = _kernel("chunk_recurrence_sm100")
    before = [_key(kernel) for kernel in kernels]
    unrelated_before = _key(unrelated)
    path.write_text("GELU_ERF_INV_SQRT2 = 0.7\n")
    assert all(_key(kernel) != key for kernel, key in zip(kernels, before, strict=True))
    assert _key(unrelated) == unrelated_before
    path.unlink()
    assert all(_key(kernel) is None for kernel in kernels)


def test_import_closure_keeps_absolute_helion_dependencies() -> None:
    assert "language/_gelu_tanh_approx.py" in helion_imports(
        "_compiler/cute/epilogue_helpers.py", prefix="_compiler/cute/"
    )


# Keep these roots independent of the registry so removing one cannot also
# remove the regression case that requires it.
@pytest.mark.parametrize(
    "edited",
    (
        "_compiler/cute/_flash_runtime.py",
        "_compiler/cute/_mlir_compat.py",
        "_compiler/cute/epilogue_helpers.py",
    ),
)
def test_grouped_mailbox_helpers_invalidate_both_conversion_families(
    source_tree: Path, edited: str
) -> None:
    rna = _kernel("tcgen05_grouped_rna")
    tma_rn = _kernel("tcgen05_grouped_tma_rn")
    unrelated = _kernel("chunk_recurrence_sm100")
    before = _key(rna), _key(tma_rn), _key(unrelated)
    path = source_tree / edited
    path.write_text("# changed shared mailbox lowering\n")
    assert _key(rna) != before[0]
    assert _key(tma_rn) != before[1]
    assert _key(unrelated) == before[2]
    path.unlink()
    assert _key(rna) is None and _key(tma_rn) is None
    assert _key(unrelated) == before[2]


@pytest.mark.parametrize(
    "edited",
    [
        relative
        for relative in source_dependencies._COMMON_DEPENDENCIES
        if relative == "runtime/cute/launcher.py"
        or relative.startswith("runtime/cute/host_wrappers/")
    ],
)
def test_wrapper_generator_edit_invalidates_all_kinds(
    source_tree: Path, edited: str
) -> None:
    # The launcher and every host wrapper emitter module write the wrapper
    # text the key does not otherwise see.
    kernels = [_kernel(None), *map(_kernel, source_dependencies.wrapper_dependencies())]
    before = list(map(_key, kernels))
    (source_tree / edited).write_text("# new wrapper generation\n")
    assert all(old != _key(kernel) for old, kernel in zip(before, kernels, strict=True))


@pytest.mark.parametrize(
    "edited",
    (
        "_compiler/cute/reduce_helpers.py",
        "_compiler/cute/cluster_helpers.py",
        "_compiler/cute/device/sync.py",
    ),
)
def test_reduction_helper_edits_invalidate_ordinary_and_wrapper_keys(
    source_tree: Path, edited: str
) -> None:
    # The generated source and plans stay identical while the compiled helper
    # changes. The pre-trace key must invalidate both ordinary and wrapper IR.
    path = source_tree / edited
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("def helper():\n    return 1\n")
    kernels = [_kernel(None), *map(_kernel, source_dependencies.wrapper_dependencies())]
    before = list(map(_key, kernels))
    assert all(key is not None for key in before)
    path.write_text("def helper():\n    return 2\n")
    after = list(map(_key, kernels))
    assert all(old != new for old, new in zip(before, after, strict=True))
    path.unlink()
    assert all(_key(kernel) is None for kernel in kernels)


@pytest.mark.parametrize("schedule", ["scalar", "resident", "pipelined"])
def test_ordinary_resident_codegen_tracks_helper_edits_and_missing_source(
    source_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    schedule: str,
) -> None:
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100a")
    kernel, args = _kernel_and_arguments("layer_norm", torch.bfloat16)
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU-only test")),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        bound = cpu_bind(kernel, args)
        host = bound.host_function
        assert host is not None
        seeds = CuteResidentReductionHeuristic.get_seed_configs(
            bound.env, host.device_ir
        )
        assert seeds
        seed = (
            type(seeds[0]).from_dict(
                seeds[0].config
                | {
                    "cute_reduction_schedule": "scalar",
                    "cute_reduction_group_rows": 1,
                    "cute_reduction_row_values": "stage",
                }
            )
            if schedule == "scalar"
            else next(
                value for value in seeds if value["cute_reduction_schedule"] == schedule
            )
        )
        source = bound.to_code(seed)
        assert ("_cute_resident_sums" in source) == (schedule != "scalar")
        module = PyCodeCache.load(source)
        backend = bound.env.backend
        backend.annotate_compiled_module(module, source, kernel.name)
        caller = getattr(module, kernel.name)
        (compiled_kernel,) = backend._compiled_kernels(caller, kernel.name)
        loaded = _load_compiled_fn(_serialize_compiled_fn(caller))
        try:
            (reloaded_kernel,) = backend._compiled_kernels(loaded, kernel.name)
            expected_kinds = () if schedule == "scalar" else ("resident_reduction",)
            assert getattr(compiled_kernel, "_helion_cute_helper_kinds", ()) == (
                expected_kinds
            )
            assert getattr(reloaded_kernel, "_helion_cute_helper_kinds", ()) == (
                expected_kinds
            )
        finally:
            _unload_compiled_fn(loaded)

    def key() -> str | None:
        return launcher._cute_disk_cache_key(
            compiled_kernel,
            (),
            (max(seed.num_threads), 1, 1),
            (),
            None,
            "--enable-tvm-ffi",
            148,
        )

    plain = _kernel(None)
    before, plain_before = key(), _key(plain)
    assert before is not None
    helper = source_tree / "_compiler/cute/resident_reduction_runtime.py"
    helper.write_text("# changed ordinary resident device helper\n")
    assert (key() != before) == (schedule != "scalar")
    assert _key(plain) == plain_before
    helper.unlink()
    assert (key() is None) == (schedule != "scalar")
    assert _key(plain) == plain_before


def test_direct_helper_cached_launcher_does_not_rehash_on_relaunch(
    source_tree: Path,
) -> None:
    kernel = _kernel(None)
    kernel._helion_cute_helper_kinds = ("resident_reduction",)
    original = source_dependencies.wrapper_source_dependencies
    with (
        patch.object(launcher, "_create_cute_wrapper", return_value=object()),
        patch.object(
            compile_cache, "wrapper_source_dependencies", wraps=original
        ) as fingerprint,
    ):
        first = launcher._get_compiled_cute_launcher(kernel, (), (256, 1, 1))
        second = launcher._get_compiled_cute_launcher(kernel, (), (256, 1, 1))
    assert first is second
    assert fingerprint.call_count == 1
    assert first._cache_key is not None


@pytest.mark.parametrize(
    "edited", source_dependencies._HELPER_KIND_DEPENDENCIES["paired_host_sum"]
)
def test_external_paired_sum_kernel_covers_all_compiled_helper_sources(
    source_tree: Path, edited: str
) -> None:
    first = _kernel(None)
    source_dependencies.set_helper_source_hash(first, "paired_host_sum")
    before = _key(first)
    assert before is not None
    (source_tree / edited).write_text("# changed paired sum implementation\n")
    second = _kernel(None)
    source_dependencies.set_helper_source_hash(second, "paired_host_sum")
    assert _key(second) != before
    assert _key(first) == before  # The already-loaded object remains unchanged.


def test_missing_paired_helper_source_disables_disk_reuse(source_tree: Path) -> None:
    (source_tree / "_compiler/cute/resident_reduction_runtime.py").unlink()
    kernel = _kernel(None)
    source_dependencies.set_helper_source_hash(kernel, "paired_host_sum")
    assert _key(kernel) is None


@pytest.mark.parametrize(
    "edited", source_dependencies._HELPER_KIND_DEPENDENCIES["single_host_sum"]
)
def test_external_single_sum_kernel_covers_all_compiled_helper_sources(
    source_tree: Path, edited: str
) -> None:
    single, paired = _kernel(None), _kernel(None)
    source_dependencies.set_helper_source_hash(single, "single_host_sum")
    source_dependencies.set_helper_source_hash(paired, "paired_host_sum")
    before = _key(single), _key(paired)
    assert all(value is not None for value in before)
    (source_tree / edited).write_text("# changed single sum dependency\n")
    changed_single, changed_paired = _kernel(None), _kernel(None)
    source_dependencies.set_helper_source_hash(changed_single, "single_host_sum")
    source_dependencies.set_helper_source_hash(changed_paired, "paired_host_sum")
    assert _key(changed_single) != before[0]
    assert (_key(changed_paired) != before[1]) == (
        edited in source_dependencies._HELPER_KIND_DEPENDENCIES["paired_host_sum"]
    )
    assert _key(single) == before[0]  # Already loaded objects retain their source.


def test_missing_single_helper_source_disables_only_single_disk_reuse(
    source_tree: Path,
) -> None:
    (source_tree / "_compiler/cute/single_sum_runtime.py").unlink()
    single, paired = _kernel(None), _kernel(None)
    source_dependencies.set_helper_source_hash(single, "single_host_sum")
    source_dependencies.set_helper_source_hash(paired, "paired_host_sum")
    assert _key(single) is None
    assert _key(paired) is not None


@pytest.mark.parametrize(
    "edited",
    [
        "_compiler/cute/block_scaled_config.py",
        "_compiler/cute/block_scaled_prepare.py",
        "_compiler/cute/block_scaled_runtime.py",
        "_compiler/cute/mxfp8_mma.py",
        "_compiler/cute/mxfp8_prepare.py",
    ],
)
def test_helper_only_edit_changes_key_without_wrapper_or_plan_change(
    source_tree: Path, edited: str
) -> None:
    scaled = _kernel("block_scaled_mma")
    gathered = _kernel("gathered_mma_tma")
    plain = _kernel(None)
    before = tuple(_key(kernel) for kernel in (scaled, gathered, plain))
    assert all(key is not None for key in before)
    (source_tree / edited).write_text("def device_helper():\n    return 2\n")
    after = tuple(_key(kernel) for kernel in (scaled, gathered, plain))
    assert before[0] != after[0]
    assert before[1:] == after[1:]


def test_generated_block_scaled_key_tracks_its_device_helpers(
    source_tree: Path,
) -> None:
    """The key of a generated block-scaled wrapper follows the helpers its
    device entry imports, and leaves another family's key alone."""
    with cpu_target():
        bound, _ = bind_native()
        cfg = native_config()
        source = bound.to_code(cfg)
        module = PyCodeCache.load(source)
        name = bound.kernel.name
        bound.env.backend.annotate_compiled_module(module, source, name)
        (marker,) = bound.env.backend._compiled_kernels(getattr(module, name), name)
    assert [p["kind"] for p in marker._helion_cute_wrapper_plans] == [
        "block_scaled_mma"
    ]
    key = _key(marker)
    assert key is not None
    unmodified = _kernel("gathered_mma_tma")
    other_key = _key(unmodified)
    for path in ("block_scaled_prepare.py", "block_scaled_runtime.py"):
        (source_tree / "_compiler/cute" / path).write_text("# edited helper")
        after = _key(marker)
        assert after is not None and after != key and _key(unmodified) == other_key
        key = after


def test_missing_required_source_disables_disk_reuse(source_tree: Path) -> None:
    unrelated = _kernel("gathered_mma_tma")
    before = _key(unrelated)
    (source_tree / "_compiler/cute/block_scaled_prepare.py").unlink()
    assert _key(_kernel("block_scaled_mma")) is None
    assert _key(unrelated) == before


def test_each_dependency_is_read_once_for_multiple_plans(source_tree: Path) -> None:
    kinds = ["block_scaled_mma", "gathered_mma_tma", "block_scaled_mma"]
    reads: list[Path] = []
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        reads.append(path)
        return original(path)

    with patch.object(Path, "read_bytes", read):
        result = source_dependencies.wrapper_source_dependencies(kinds)
    assert result is not None
    assert len(reads) == len(set(reads)) == len(result)
    assert source_tree / "_compiler/cute/block_scaled_prepare.py" in reads


def test_cached_launcher_does_not_rehash_helpers_on_relaunch(source_tree: Path) -> None:
    kernel = _kernel("block_scaled_mma")
    original = source_dependencies.wrapper_source_dependencies
    with (
        patch.object(launcher, "_create_cute_wrapper", return_value=object()),
        patch.object(
            compile_cache, "wrapper_source_dependencies", wraps=original
        ) as fingerprint,
    ):
        first = launcher._get_compiled_cute_launcher(kernel, (), (192, 1, 1))
        second = launcher._get_compiled_cute_launcher(kernel, (), (192, 1, 1))
    assert first is second
    assert fingerprint.call_count == 1


def test_source_checkout_path_does_not_enter_key(
    source_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _key(_kernel("block_scaled_mma"))
    other = tmp_path / "second-checkout"
    for relative in (
        *source_dependencies._COMMON_DEPENDENCIES,
        *source_dependencies.wrapper_dependencies()["block_scaled_mma"],
    ):
        filename = other / relative
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_bytes((source_tree / relative).read_bytes())
    monkeypatch.setattr(source_dependencies, "_PACKAGE_ROOT", other)
    assert _key(_kernel("block_scaled_mma")) == before


# ``_mlir_compat`` is a typing shim (``ir: Any = cutlass._mlir.ir``): modules
# import the ``ir`` object, not the shim, so the walk never reaches the file.
_TYPING_SHIMS = frozenset({"_compiler/cute/_mlir_compat.py"})
# Explicitly fingerprinted host analysis, not a compiled device entry. Its
# analysis imports are outside the device-declaration closure checked below.
_HOST_PLANNERS = frozenset(
    {
        "_compiler/cute/bf16_kv_attention.py",
        "_compiler/cute/kv_attention_proof.py",
        "_compiler/cute/mxfp8_mma.py",
        "_compiler/cute/mxfp8_sm120.py",
        "_compiler/cute/nvfp4_attention_sm120.py",
        "_compiler/cute/nvfp4_pool_attention.py",
        "_compiler/cute/nvfp4_pool_proof.py",
        "_compiler/cute/nvfp4_sm120.py",
        "_compiler/cute/q4_gs32_zpf16_proof.py",
        "_compiler/cute/q4_kv_attention.py",
        "_compiler/cute/sm120_block_scaled_plan.py",
        "_compiler/cute/sm120_prepared_scales.py",
        "_compiler/cute/w4a8_sm120.py",
    }
)


@pytest.mark.parametrize(
    "kind",
    [
        "chunk_recurrence_sm100",
        "chunk_recurrence_warp_dv4",
        "gdn_recurrence_sm100",
        "gathered_mma_tma",
    ],
)
def test_namespace_walk_reaches_the_declared_helper_sources(kind: str) -> None:
    """The host entry a whole-root emitter binds into the wrapper namespace
    reaches (``referenced_helper_sources``) every helper source the emitter
    declares, so the declaration is a superset check of the walk the disk
    key performs over the wrapper's globals.  ``block_scaled_mma`` keeps an
    explicit declaration: its entry is rendered and exec'd (``__module__``
    None) and its imports are function-local, so the walk cannot see them.
    """
    pytest.importorskip("cutlass")
    from helion.runtime.cute.host_wrappers import HOST_WRAPPER_EMITTERS

    emitter = HOST_WRAPPER_EMITTERS[kind]
    assert emitter.namespace is not None
    sources = source_dependencies.referenced_helper_sources(emitter.namespace({}))
    assert sources is not None
    reached = {relative for relative, _digest in sources}
    assert set(emitter.source_dependencies) - _TYPING_SHIMS <= reached


def test_helper_kinds_and_plan_kinds_are_disjoint() -> None:
    from helion.runtime.cute.host_wrappers import HOST_WRAPPER_EMITTERS

    assert not set(source_dependencies._HELPER_KIND_DEPENDENCIES) & set(
        HOST_WRAPPER_EMITTERS
    )
    table = source_dependencies.wrapper_dependencies()
    assert set(source_dependencies._HELPER_KIND_DEPENDENCIES) <= set(table)


# Every declared wrapper kind is a distinct cache contract; this is a cheap
# static-source check, not a kernel configuration or compilation grid.
@pytest.mark.parametrize("kind", sorted(source_dependencies.wrapper_dependencies()))
def test_device_dependency_declarations_are_import_closed(kind: str) -> None:
    dependencies = source_dependencies.wrapper_dependencies()[kind]
    declared = set(dependencies) | set(source_dependencies._COMMON_DEPENDENCIES)
    # This static guard covers compiler-side helpers. The runtime namespace
    # walker also follows runtime/cute modules; we avoid traversing host
    # preparation into the compiler/runtime's full analysis import graph here.
    imported = set().union(
        *(
            helion_imports(path, prefix="_compiler/cute/")
            for path in dependencies
            if path not in _HOST_PLANNERS
        )
    )
    assert imported <= declared
