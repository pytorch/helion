"""Shared kernels and CPU code generation for tcgen05 AUX regressions."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import os
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import torch

from . import patch_cute_mma_support
from . import patch_target_facts
from .cute_codegen import mock_cuda_unavailable
import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Generator


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def batched_aux(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    bias: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    batches, m, k = lhs.shape
    n = rhs.shape[2]
    for bi, mi, ni in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, lhs[bi, mi, ki], rhs[bi, ki, ni])
        out[bi, mi, ni] = (acc * scale[bi, mi, ni] + bias[bi, mi, ni]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def rank_two_aux(
    lhs: torch.Tensor, rhs: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = lhs.shape
    n = rhs.shape[1]
    out = torch.empty_like(bias)
    for mi, ni in hl.tile([m, n]):
        acc = hl.zeros([mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.addmm(acc, lhs[mi, ki], rhs[ki, ni])
        out[mi, ni] = (acc + bias[mi, ni]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def rank_two_multi_aux(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    bias: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    m, k = lhs.shape
    n = rhs.shape[1]
    out = torch.empty_like(bias)
    for mi, ni in hl.tile([m, n]):
        acc = hl.zeros([mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.addmm(acc, lhs[mi, ki], rhs[ki, ni])
        out[mi, ni] = (acc * scale[mi, ni] + bias[mi, ni]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def two_residual_aux(
    lhs: torch.Tensor, rhs: torch.Tensor, r0: torch.Tensor, r1: torch.Tensor
) -> torch.Tensor:
    """Two exact-shape operands added to the accumulator."""
    m, k = lhs.shape
    n = rhs.shape[1]
    out = torch.empty_like(r0)
    for mi, ni in hl.tile([m, n]):
        acc = hl.zeros([mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.addmm(acc, lhs[mi, ki], rhs[ki, ni])
        acc = acc + r0[mi, ni].to(torch.float32)
        out[mi, ni] = (acc + r1[mi, ni].to(torch.float32)).to(out.dtype)
    return out


# The role-local tcgen05 GEMM configuration the AUX tests start from; a
# sparse base, independent of the host.
AUX_CONFIG_BASE: dict[str, Any] = {
    "block_sizes": [64, 256, 64],
    "num_warps": 8,
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 1,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
    "tcgen05_strategy": "role_local_with_scheduler",
    "tcgen05_warp_spec_scheduler_warps": 1,
    "tcgen05_warp_spec_c_input_warps": 1,
    "tcgen05_aux_load_mode": "tma",
}


def aux_config(**overrides: object) -> helion.Config:
    """:data:`AUX_CONFIG_BASE` with ``overrides`` applied."""
    values: dict[str, Any] = dict(AUX_CONFIG_BASE)
    values.update(overrides)
    return helion.Config(**values)


def aux_inputs(
    *,
    batches: int = 3,
    m: int = 128,
    n: int = 512,
    k: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.empty(shape, dtype=dtype)
        for shape in ((batches, m, k), (batches, k, n), *((batches, m, n),) * 3)
    )


def rank_two_inputs(
    count: int = 1,
    *,
    m: int = 128,
    n: int = 512,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, ...]:
    """Both operands and ``count`` tensors of the output's shape."""
    return tuple(
        torch.empty(shape, dtype=dtype)
        for shape in ((m, 128), (128, n), *((m, n),) * count)
    )


@contextmanager
def cpu_codegen() -> Generator[None, None, None]:
    """Generate tcgen05 AUX source on CPU for a 148-SM sm103 target.

    These tests inspect generated source without compiling or launching CuTe.
    ``mock_cuda_unavailable`` supplies the CPU-only device probes; the target
    facts below pin what the schedule heuristics read.  Only the compile
    environment sees the GB300 capability (the bind key keeps the host's); a
    two-sided model is a separate change.
    """
    with (
        patch_cute_mma_support(),
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA forbidden")),
        patch(
            "helion._compiler.compile_environment.target_device_capability",
            return_value=(10, 3),
        ),
        patch_target_facts(num_sm=148, smem_capacity_bytes=232448),
    ):
        yield


def rank_two_code(args: tuple[torch.Tensor, ...], config: helion.Config) -> str:
    with cpu_codegen():
        return rank_two_aux._bind_isolated(args).to_code(config)


def assert_aux_read_fence_order(code: str, *, use_tma_load: bool = False) -> int:
    """Each staged release must immediately follow a per-reader fence."""
    count = 0
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.With):
            # The enclosing statement list checks a TMA elected release.
            # Do not count its inner expression again as a direct release.
            continue
        for _, value in ast.iter_fields(node):
            if not isinstance(value, list):
                continue
            for index, statement in enumerate(value):
                if isinstance(statement, ast.With) and len(statement.body) == 1:
                    body = statement.body[0]
                else:
                    body = statement
                if not isinstance(body, ast.Expr) or not isinstance(
                    body.value, ast.Call
                ):
                    continue
                function = body.value.func
                if not (
                    isinstance(function, ast.Attribute)
                    and function.attr == "consumer_release"
                    and isinstance(function.value, ast.Name)
                    and function.value.id.startswith("tcgen05_aux_pipeline")
                ):
                    continue
                assert index >= 2
                assert ast.unparse(value[index - 1]) == "cute.arch.fence_acq_rel_cta()"
                load = value[index - 2]
                assert isinstance(load, ast.Assign)
                assert ast.unparse(load.targets[0]).startswith("tcgen05_aux_loaded_")
                assert ast.unparse(load.value).endswith(".load()")
                assert isinstance(statement, ast.With) == use_tma_load
                if isinstance(statement, ast.With):
                    assert ast.unparse(statement.items[0].context_expr) == (
                        "cute.arch.elect_one()"
                    )
                count += 1
    return count


@contextmanager
def as_sm100() -> Generator[None, None, None]:
    """CPU codegen with the flash gates forced on (no CUDA, no CuTe compile)."""
    with (
        cpu_codegen(),
        patch(
            "helion._compiler.cute.analysis.attention_match._attention_flash_supported",
            return_value=True,
        ),
        patch(
            "helion._compiler.cute.analysis.attention_match._attention_flash_gate_enabled",
            return_value=True,
        ),
    ):
        yield


@contextmanager
def flash_env(overrides: dict[str, str] | None = None) -> Generator[None, None, None]:
    """``os.environ`` without the ``HELION_CUTE_FLASH*`` channel (the flash
    resolver reads it once per binding), plus ``overrides``; everything else
    stays so the DSL and torch still find their paths."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HELION_CUTE_FLASH")}
    with patch.dict(os.environ, {**env, **(overrides or {})}, clear=True):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def epilogue_gemm(a: torch.Tensor, b: torch.Tensor, epilogue: object) -> torch.Tensor:
    """``c = epilogue(a @ b, tile)``, as ``examples/matmul.py`` writes it: the
    operands of the epilogue callable are closure captures, not arguments."""
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = epilogue(acc, (tile_m, tile_n))  # type: ignore[operator]
    return c
