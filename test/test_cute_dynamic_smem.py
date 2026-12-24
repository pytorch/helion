from __future__ import annotations

import ast
import ctypes
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute.fallback_cluster import defer_dynamic_smem_rewrite
from helion._compiler.cute.fallback_cluster import rewrite_dynamic_smem_allocations
from helion._compiler.cute.fallback_cluster import (
    rewrite_dynamic_smem_allocations_in_module,
)
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.runtime.settings import Settings

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _make_cdll_lib(rc: int, ver: int) -> SimpleNamespace:
    def _get_version(ptr: Any) -> int:
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = ver
        return rc

    return SimpleNamespace(cuDriverGetVersion=_get_version)


def _fake_device_fn(
    *,
    has_matmul_plan: bool = True,
    has_matmul_nodes: bool = False,
) -> SimpleNamespace:
    tcgen05 = SimpleNamespace(
        matmul_plan=object() if has_matmul_plan else None,
        matmul_fx_nodes={object()} if has_matmul_nodes else set(),
    )
    return SimpleNamespace(cute_state=SimpleNamespace(tcgen05=tcgen05))


def _sample_kernel_def() -> ast.FunctionDef:
    src = """
def _helion_mm():
    mbar = cute.arch.alloc_smem(cutlass.Int64, cutlass.Int32(26))
    smem_a = cute.arch.alloc_smem(cutlass.BFloat16, cute.cosize(sA_layout.outer), alignment=128)
    smem_b = cute.arch.alloc_smem(cutlass.BFloat16, cute.cosize(sB_layout.outer), 128)
    cute.arch.sync_threads()
"""
    fn_def = ast.parse(src).body[0]
    assert isinstance(fn_def, ast.FunctionDef)
    return fn_def


def test_cuda_driver_version_parses_and_handles_failures() -> None:
    cutedsl_compat.cuda_driver_version.cache_clear()
    try:
        # Missing library and missing symbol fall through to the working handle.
        with patch.object(
            ctypes,
            "CDLL",
            side_effect=[
                OSError("missing"),
                SimpleNamespace(),
                _make_cdll_lib(0, 13020),
            ],
        ):
            assert cutedsl_compat.cuda_driver_version() == (13, 2)

        for rc, ver in ((1, 13020), (0, 0)):
            cutedsl_compat.cuda_driver_version.cache_clear()
            with patch.object(ctypes, "CDLL", return_value=_make_cdll_lib(rc, ver)):
                assert cutedsl_compat.cuda_driver_version() is None
    finally:
        cutedsl_compat.cuda_driver_version.cache_clear()


@pytest.mark.parametrize(
    ("device", "driver_version", "expected"),
    [
        (torch.device("cpu"), (13, 2), False),
        (torch.device("cuda:0"), None, False),
        (torch.device("cuda:0"), (13, 2), True),
        (torch.device("cuda:0"), (13, 3), False),
    ],
)
def test_requires_dynamic_tcgen05_smem_matrix(
    device: torch.device,
    driver_version: tuple[int, int] | None,
    expected: bool,
) -> None:
    with patch.object(
        cutedsl_compat, "cuda_driver_version", return_value=driver_version
    ):
        assert cutedsl_compat.requires_dynamic_tcgen05_smem(device) is expected


def test_mock_cuda_unavailable_isolates_driver_version() -> None:
    cutedsl_compat.cuda_driver_version.cache_clear()
    try:
        with patch.object(ctypes, "CDLL", return_value=_make_cdll_lib(0, 13020)):
            assert cutedsl_compat.cuda_driver_version() == (13, 2)
            with mock_cuda_unavailable():
                assert cutedsl_compat.cuda_driver_version() is None
                assert not cutedsl_compat.requires_dynamic_tcgen05_smem(
                    torch.device("cuda:0")
                )
    finally:
        cutedsl_compat.cuda_driver_version.cache_clear()


def test_rewrite_dynamic_smem_allocations_rewrites_and_rejects_bad_form() -> None:
    for fn in (
        _fake_device_fn(has_matmul_plan=True, has_matmul_nodes=False),
        _fake_device_fn(has_matmul_plan=False, has_matmul_nodes=True),
    ):
        fn_def = _sample_kernel_def()
        with (
            CompileEnvironment(torch.device("cuda:0"), Settings(backend="cute")),
            patch.object(cutedsl_compat, "cuda_driver_version", return_value=(13, 2)),
        ):
            rewrite_dynamic_smem_allocations(fn, fn_def)  # type: ignore[arg-type]
        code = ast.unparse(fn_def)
        assert "cute.arch.alloc_smem" not in code
        assert (
            "mbar = cutlass.utils.SmemAllocator().allocate_array(cutlass.Int64, 26)"
            in code
        )
        assert (
            "smem_a = cutlass.utils.SmemAllocator().allocate_array("
            "cutlass.BFloat16, cute.cosize(sA_layout.outer), byte_alignment=128)"
        ) in code
        assert (
            "smem_b = cutlass.utils.SmemAllocator().allocate_array("
            "cutlass.BFloat16, cute.cosize(sB_layout.outer), byte_alignment=128)"
        ) in code
        assert "cute.arch.sync_threads()" in code

    bad_def = ast.parse(
        "def _bad():\n    x = cute.arch.alloc_smem(cutlass.Int64, 8, foo=1)\n"
    ).body[0]
    assert isinstance(bad_def, ast.FunctionDef)
    with (
        CompileEnvironment(torch.device("cuda:0"), Settings(backend="cute")),
        patch.object(cutedsl_compat, "cuda_driver_version", return_value=(13, 2)),
        pytest.raises(
            exc.BackendUnsupported,
            match="tcgen05 dynamic shared memory requires every allocation in allocator form",
        ),
    ):
        rewrite_dynamic_smem_allocations(_fake_device_fn(), bad_def)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("fn_kwargs", "device", "driver_ver"),
    [
        ({"has_matmul_plan": True}, torch.device("cpu"), (13, 2)),
        ({"has_matmul_plan": True}, torch.device("cuda:0"), (13, 3)),
        (
            {"has_matmul_plan": False, "has_matmul_nodes": False},
            torch.device("cuda:0"),
            (13, 2),
        ),
    ],
)
def test_rewrite_dynamic_smem_allocations_skips_when_not_applicable(
    fn_kwargs: dict[str, Any],
    device: torch.device,
    driver_ver: tuple[int, int],
) -> None:
    fn = _fake_device_fn(**fn_kwargs)
    fn_def = _sample_kernel_def()
    with (
        CompileEnvironment(device, Settings(backend="cute")),
        patch.object(cutedsl_compat, "cuda_driver_version", return_value=driver_ver),
    ):
        rewrite_dynamic_smem_allocations(fn, fn_def)  # type: ignore[arg-type]
    code = ast.unparse(fn_def)
    assert "cute.arch.alloc_smem(" in code
    assert "SmemAllocator" not in code


def test_cute_backend_render_rewrites_tcgen05_smem_by_driver_version() -> None:
    cfg = helion.Config(
        block_sizes=[256, 256, 64],
        l2_groupings=[8],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_ab_stages=6,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_warp_spec_ab_load_warps=2,
    )
    args = bf16_mm_args(4096, 8192, 2048, rhs_k_major=False, device=torch.device("cpu"))
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(args)
        with patch.object(cutedsl_compat, "cuda_driver_version", return_value=(13, 2)):
            code_13_2 = bound.to_code(cfg)
        with patch.object(cutedsl_compat, "cuda_driver_version", return_value=(13, 3)):
            code_13_3 = bound.to_code(cfg)

    assert "cute.arch.alloc_smem(" not in code_13_2
    assert "cutlass.utils.SmemAllocator().allocate_array(" in code_13_2
    assert "cute.arch.alloc_smem(" in code_13_3
    assert "SmemAllocator" not in code_13_3


def test_defer_and_module_rewrite_dynamic_smem_allocations() -> None:
    fn = _fake_device_fn()
    fn_def = _sample_kernel_def()
    module = ast.parse(
        "def _helion_grouped():\n"
        "    arena = cute.arch.alloc_smem(cutlass.Uint8, 65536, alignment=1024)\n"
    )
    with (
        CompileEnvironment(torch.device("cuda:0"), Settings(backend="cute")),
        patch.object(cutedsl_compat, "cuda_driver_version", return_value=(13, 2)),
    ):
        with defer_dynamic_smem_rewrite():
            rewrite_dynamic_smem_allocations(fn, fn_def)  # type: ignore[arg-type]
            rewrite_dynamic_smem_allocations_in_module(module)
        assert "cute.arch.alloc_smem(" in ast.unparse(fn_def)
        assert "cute.arch.alloc_smem(" in ast.unparse(module)

        rewrite_dynamic_smem_allocations_in_module(module)
    code = ast.unparse(module)
    assert "cute.arch.alloc_smem(" not in code
    assert (
        "arena = cutlass.utils.SmemAllocator().allocate_array("
        "cutlass.Uint8, 65536, byte_alignment=1024)"
    ) in code
