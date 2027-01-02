"""Codegen and search-surface pins for the ``warp_mma`` matmul family.

CPU-only (the fake CUDA target of the module's ``cpu_render`` marker), with
the binders of ``test_cute_tcgen05_fixed_cost.py``: every test binds a kernel,
pins a config and inspects the generated CuTe source or the config surface.
The runtime numerics (sm_100 GPU) are at the end of the module.
"""

from __future__ import annotations

import ast
import contextlib
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test.test_cute_tcgen05_fixed_chain import _bind_two_output_gemm
from test.test_cute_tcgen05_fixed_chain import _kernel_body
from test.test_cute_tcgen05_fixed_chain import _two_output_gemm
from test.test_cute_tcgen05_fixed_cost import _bind_row_bias_gemm
from test.test_cute_tcgen05_fixed_cost import _closure_bias_epilogue
from test.test_cute_tcgen05_fixed_cost import _gemm_with_epilogue
from test.test_cute_tcgen05_fixed_cost import _row_bias_gemm

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import cute_warp_mma_gemm as family
from helion._compiler.cute import search_surface as cute_surface
from helion._compiler.cute.autotune.heuristics.cute_tcgen05_default import (
    CuteTcgen05DefaultTileHeuristic,
)
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.tcgen05 import search_plan
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import bind_bmm
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion._testing.cute_dependent_full_votes import dependent_dot_votes
from helion._testing.cute_launcher import MARSHALLED_STEPS
from helion._testing.cute_launcher import marshalled_launch
from helion._testing.cute_mma_dag import CPU_DEVICE
from helion._testing.cute_mma_dag import _ordinary_gemm
from helion._testing.cute_mma_dag import bind_cpu_gemm as _bind_gemm
from helion._testing.cute_mma_dag import normalize_config as _normalize
from helion._testing.cute_mma_dag import normalized_source as _source
from helion._testing.cute_mma_dag import repaired_config as _repaired
from helion._testing.cute_sass import skip_unless_nvdisasm_runs
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
from helion._testing import import_example
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl

# The B200 model with CUDA hidden, the inputs traced as ``cuda:0`` tensors
# of a 148-SM device, the reduction SMEM budget and an MMA support record
# carrying the e4m3 flag the fp8 binders consult (the family's own
# admission does not need it).
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(
        mma_support=SimpleNamespace(
            universal=True,
            warp_f16bf16=True,
            tcgen05_f16bf16=True,
            tcgen05_f8=True,
        ),
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    ),
]

FAMILY = family.WARP_MMA_FAMILY_KEY
WARPS = family.WARP_MMA_WARPS_KEY
STAGES = family.WARP_MMA_STAGES_KEY
AUX_LOAD = family.WARP_MMA_AUX_LOAD_KEY
STAGED = family.WARP_MMA_AUX_LOAD_STAGED
K_SPLIT = family.WARP_MMA_K_SPLIT_KEY
RT = "_helion_warp_mma"


def _transposed_weight_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` with the transpose in the kernel's host code."""
    m, k = x.shape
    n = w.size(0)
    y = w.T
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _function_transposed_weight_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``_transposed_weight_gemm`` with the transpose spelled ``torch.t(w)``."""
    m, k = x.shape
    n = w.size(0)
    y = torch.t(w)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _bind_gemm_k_major_b(
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    kernel_fn: Callable[..., object] = _ordinary_gemm,
) -> helion.runtime.kernel.BoundKernel:
    """A GEMM whose B is K-contiguous (the fp8 example's column-major y)."""
    m, n, k = shape
    args = (
        torch.empty((m, k), dtype=dtype, device=CPU_DEVICE),
        torch.empty((n, k), dtype=dtype, device=CPU_DEVICE).T,
    )
    return helion.kernel(kernel_fn, backend="cute", static_shapes=True).bind(args)  # type: ignore[arg-type]


def _bind_gemm_m_major_a(
    shape: tuple[int, int, int], dtype: torch.dtype, *, k_major_b: bool = False
) -> helion.runtime.kernel.BoundKernel:
    """A GEMM whose A is M-contiguous (``mat1.T @ grad_out`` of the matmul
    example's backward: the transposed view of a row-major matrix)."""
    m, n, k = shape
    a = torch.empty((k, m), dtype=dtype, device=CPU_DEVICE).T
    if k_major_b:
        b = torch.empty((n, k), dtype=dtype, device=CPU_DEVICE).T
    else:
        b = torch.empty((k, n), dtype=dtype, device=CPU_DEVICE)
    return helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True).bind(
        (a, b)
    )


def _fp8_gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(torch.float16)
    return out


def _bind_fp8_gemm(
    shape: tuple[int, int, int], *, k_major_b: bool = True
) -> helion.runtime.kernel.BoundKernel:
    m, n, k = shape
    x = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=CPU_DEVICE)
    if k_major_b:
        y = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=CPU_DEVICE).T
    else:
        y = torch.empty((k, n), dtype=torch.float8_e4m3fn, device=CPU_DEVICE)
    return helion.kernel(_fp8_gemm, backend="cute", static_shapes=True).bind((x, y))


def _f32_out_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def _relu_residual_gemm(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc + residual[tile_m, tile_n]).to(out.dtype)
    return out


def _row_scaled_gemm(
    a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """A GEMM scaled by a value a row: ``scale`` has the output's shape."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * scale[tile_m, tile_n]).to(out.dtype)
    return out


def _rank0_scaled_gemm(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * scale_a[()] * scale_b[()]).to(out.dtype)
    return out


def _extra_root_store_after(
    a: torch.Tensor, b: torch.Tensor, other: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    flag = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        flag[tile_m, tile_n] = other[tile_m, tile_n] * 2
    return out, flag


def _extra_root_store_before(
    a: torch.Tensor, b: torch.Tensor, other: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    flag = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        flag[tile_m, tile_n] = other[tile_m, tile_n] * 2
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out, flag


def _inplace_residual(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + out[tile_m, tile_n]).to(out.dtype)
    return out


def _masked_store_gemm(
    a: torch.Tensor, b: torch.Tensor, keep: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        hl.store(
            out,
            [tile_m, tile_n],
            acc.to(out.dtype),
            extra_mask=keep[tile_m, tile_n],
        )
    return out


def _store_then_add_gemm(
    a: torch.Tensor, b: torch.Tensor, first: torch.Tensor, addend: torch.Tensor
) -> torch.Tensor:
    # The second store adds ``addend`` as it is behind the first store.
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        first[tile_m, tile_n] = acc
        out[tile_m, tile_n] = acc + addend[tile_m, tile_n]
    return out


def _scalar_then_store_gemm(
    a: torch.Tensor, b: torch.Tensor, first: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    # The second store adds ``scale`` as it is ahead of the first store.
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        saved = scale[()]
        first[tile_m, tile_n] = acc
        out[tile_m, tile_n] = acc + saved
    return out


def _two_stores_gemm(
    a: torch.Tensor, b: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        first[tile_m, tile_n] = acc
        second[tile_m, tile_n] = acc + 1.0
    return second


def _store_twice_gemm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        out[tile_m, tile_n] = acc + 1.0
    return out


_GLOBAL_SCALE = torch.full((), 0.5, dtype=torch.float32, device=CPU_DEVICE)


def _global_scaled_gemm_into(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * _GLOBAL_SCALE[()]).to(out.dtype)
    return out


def _global_scaled_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * _GLOBAL_SCALE[()]).to(out.dtype)
    return out


def _sliced_output(
    a: torch.Tensor, b: torch.Tensor, full: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = full[:, :n]
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return full


def _gemm_into_first_rows(
    a: torch.Tensor, b: torch.Tensor, full: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = full[:m]
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return full


def _permuted_lhs_gemm(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    k, m = at.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=at.dtype, device=at.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, at[tile_k, tile_m].T, b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _folded_products(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """A plain product into ``out`` under the configs of ``block_m < 128``, a
    product from an accumulator of ones (no tcgen05 candidate) into
    ``other`` under the others."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    small = hl.constexpr(block_m < 128)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        if small:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
        else:
            seeded = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                seeded = torch.addmm(seeded, a[tile_m, tile_k], b[tile_k, tile_n])
            other[tile_m, tile_n] = seeded.to(other.dtype)
    return out


def _gemm_in_one_side(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """A plain product into ``out`` under the configs of ``block_m < 128``
    only: its K loop is called from the branch, not the root."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    small = hl.constexpr(block_m < 128)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        if small:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_then_k_sums(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    """A plain product into ``out``; under the configs of ``block_m >= 64``
    a second loop over the same K gives ``sums`` the row sums of ``a``."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    wide = hl.constexpr(block_m >= 64)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        if wide:
            total = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                total = total + a[tile_m, tile_k].to(torch.float32).sum(
                    -1, keepdim=True
                )
            sums[tile_m, tile_n] = total
    return out


def _cast_gemm_then_k_sums(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    """``_gemm_then_k_sums`` over an int16 ``b`` cast to ``a``'s dtype in the
    product: an operand only the register-MMA family lowers."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    wide = hl.constexpr(block_m >= 64)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n].to(a.dtype))
        out[tile_m, tile_n] = acc.to(out.dtype)
        if wide:
            total = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                total = total + a[tile_m, tile_k].to(torch.float32).sum(
                    -1, keepdim=True
                )
            sums[tile_m, tile_n] = total
    return out


def _gemm_with_a_branch_store(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """A plain GEMM whose root also stores the product into ``other`` under
    the configs of ``block_m < 128``: a branch in the root tile loop."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    small = hl.constexpr(block_m < 128)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        if small:
            other[tile_m, tile_n] = acc.to(other.dtype)
    return out


def _gemm_then_pointwise_root(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """A plain GEMM, then a second root tile loop that doubles ``other``."""
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    for tile in hl.tile(other.size()):
        other[tile] = other[tile] * 2
    return out


def _second_product_in_the_root(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """A plain GEMM, and in its root tile loop a second product of whole
    K slices from an accumulator of ones (no tcgen05 candidate) into
    ``other``: one K loop, which the root alone calls."""
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        ones = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
        seeded = torch.addmm(ones, a[tile_m, :], b[:, tile_n])
        other[tile_m, tile_n] = seeded.to(other.dtype)
    return out


def _bind(
    fn: object, *args: torch.Tensor, **settings: object
) -> helion.runtime.kernel.BoundKernel:
    return helion.kernel(fn, backend="cute", static_shapes=True, **settings).bind(args)  # pyrefly: ignore[bad-argument-type]


def _warp_config(
    block_sizes: list[int], warps: int, **overrides: object
) -> helion.Config:
    values: dict[str, object] = {
        "block_sizes": block_sizes,
        FAMILY: family.MATMUL_FAMILY_WARP_MMA,
        WARPS: warps,
    }
    values.update(overrides)
    return helion.Config(**values)


# How a config that names the family is refused for a kernel that is no
# tcgen05 kernel.
_NO_TCGEN05 = "only supported for tcgen05-enabled"


def _strict(
    bound: helion.runtime.kernel.BoundKernel, config: helion.Config
) -> dict[str, object]:
    return _normalize(bound, config, fix=False)


def _mma_node(bound: helion.runtime.kernel.BoundKernel) -> torch.fx.Node:
    """The kernel's one matmul node (``addmm``), in the graphs of the bind."""
    (node,) = (
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.target is torch.ops.aten.addmm.default
    )
    return node


def _assert_not_admitted(
    bound: helion.runtime.kernel.BoundKernel,
    reason: str,
    config: helion.Config,
    refusal: str = "not admitted",
) -> None:
    """The family is off the surface of ``bound`` for ``reason`` (a gate of
    the detector that reads no config, asked at bind), and ``config``, which
    names it, is refused (``refusal``: as a kernel the family is not admitted
    to, or as one that is no tcgen05 kernel)."""
    with bound.env, bound.host_function:
        assert not bound.config_spec._cute_tcgen05_config.warp_mma_admitted
        assert reason in str(
            family.warp_mma_body_reason(
                bound.host_function.device_ir, _mma_node(bound), separate_launches=False
            )
        )
    with pytest.raises(InvalidConfig, match=refusal):
        _strict(bound, config)


def _plan(source: str) -> dict[str, object]:
    match = re.search(r"_helion_cute_wrapper_plans = (\[.*\])", source)
    assert match, source
    plans = eval(match.group(1))
    assert len(plans) == 1, plans
    return plans[0]


# --------------------------------------------------------------------------
# Renders
# --------------------------------------------------------------------------


def test_fp8_gemm_renders_one_warp_register_mma_tiles() -> None:
    # The Helion-Triton fp8 256^3 winner's structure: 512 one-warp 16x8 tiles,
    # K staged as two 128-wide cp.async groups, mma.sync.m16n8k32 e4m3.
    bound = _bind_fp8_gemm((256, 256, 256))
    source = _source(bound, _warp_config([16, 8, 128], 1))
    kernel = _kernel_body(source)
    assert f"{RT}.mma_e4m3(" in kernel
    assert kernel.count(f"{RT}.mma_e4m3(") == 8  # 2 chunks x 4 k32 steps x 1 atom
    assert kernel.count(f"{RT}.ldmatrix_x4(") == 8  # A fragments
    assert kernel.count(f"{RT}.ldmatrix_x2(") == 8  # K-major B, one n-tile
    assert "ldmatrix_x4_trans" not in kernel
    # A: 16 rows x 128 B per chunk = 128 packets over 32 threads; B: 8 x 128 B.
    assert kernel.count(f"{RT}.cp_async_16(") == 2 * (4 + 2)
    assert kernel.count("cute.arch.cp_async_commit_group()") == 2
    assert "cute.arch.cp_async_wait_group(1)" in kernel
    assert "cute.arch.cp_async_wait_group(0)" in kernel
    assert "cute.arch.sync_warp()" in kernel and "cute.arch.barrier()" not in kernel
    assert kernel.count(f"{RT}.pack_f16x2(") == 2
    assert kernel.count(f"{RT}.stg_b32(") == 2
    assert "tcgen05" not in kernel
    assert "block=(32, 1, 1)" in source
    plan = _plan(source)
    assert plan["kind"] == family.WARP_MMA_PLAN_KIND
    assert plan["total_tiles"] == 512 and plan["threads"] == 32
    assert "lhs_idx" in plan and "rhs_idx" in plan and "out_idx" in plan


def test_fp16_bias_gemm_renders_four_warp_tiles_with_the_bias_row() -> None:
    # fp16 256^3 + bias with the measured 64x8 four-warp tile: an N-major B
    # moves through ldmatrix.trans, the bias row is loaded before the first
    # cp.async wait and added on the fp32 fragments before the fp16 pack.
    bound = _bind_row_bias_gemm((256, 256, 256), torch.float16)
    source = _source(bound, _warp_config([64, 8, 128], 4))
    kernel = _kernel_body(source)
    assert kernel.count(f"{RT}.mma_f16(") == 2 * 8  # 2 chunks x 8 k16 steps
    assert kernel.count(f"{RT}.ldmatrix_x2_trans(") == 16
    assert "cute.arch.barrier()" in kernel and "sync_warp" not in kernel
    assert "block=(128, 1, 1)" in source
    bias_load = kernel.index(f"{RT}.unpack_f16x2({RT}.ldg_b32(")
    assert bias_load < kernel.index("cute.arch.cp_async_wait_group(")
    assert re.search(r"wm_acc_0_0_0 \+ wm_v0_0_0_0", kernel), kernel
    assert kernel.count(f"{RT}.pack_f16x2(") == 2
    plan = _plan(source)
    assert plan["total_tiles"] == 128 and plan["epi_aux_count"] == 1
    assert "epi_aux0_idx" in plan


def test_batched_gemm_tiles_every_batch_separately() -> None:
    bound = bind_bmm((4, 64, 128, 128), torch.float16)
    source = _source(bound, _warp_config([1, 64, 8, 128], 4))
    kernel = _kernel_body(source)
    assert kernel.count(f"{RT}.mma_f16(") == 8
    assert "wm_pb = wm_pid // 16" in kernel
    assert _plan(source)["total_tiles"] == 64
    # The batch stride walks the operands and the output.
    assert "cutlass.Int64(wm_pb) * 16384" in kernel  # 64 x 128 fp16 A
    assert "cutlass.Int64(wm_pb) * 32768" in kernel  # 128 x 128 fp16 B


def test_two_warp_tiles_split_rows_first_and_share_b() -> None:
    bound = _bind_gemm((256, 256, 256), torch.bfloat16)
    source = _source(bound, _warp_config([32, 16, 256], 2))
    kernel = _kernel_body(source)
    assert "wm_wmi = wm_warp // 1" in kernel and "wm_wni = wm_warp % 1" in kernel
    assert kernel.count(f"{RT}.mma_bf16(") == 16 * 2  # 16 k16 steps x 2 n atoms
    assert kernel.count(f"{RT}.ldmatrix_x4_trans(") == 16  # both n-tiles per x4
    assert kernel.count("cute.arch.cp_async_commit_group()") == 1
    assert kernel.count(f"{RT}.pack_bf16x2(") == 4


def test_fp32_output_stores_pairs_without_a_pack() -> None:
    bound = _bind(
        _f32_out_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    kernel = _kernel_body(_source(bound, _warp_config([16, 8, 128], 1)))
    assert kernel.count(f"{RT}.stg_v2_f32(") == 2
    assert "pack_" not in kernel


def test_residual_relu_epilogue_runs_on_the_fragments() -> None:
    bound = _bind(
        _relu_residual_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    kernel = _kernel_body(_source(bound, _warp_config([32, 16, 128], 2)))
    # Exact-shape residual: one 4-byte pair per fragment row pair (each warp
    # owns one 16-row atom and two 8-column atoms), loaded at entry; relu
    # renders as the scalar conditional with NaN propagation.
    assert kernel.count(f"{RT}.unpack_f16x2({RT}.ldg_b32(") == 1 * 2 * 2
    assert kernel.count("if") >= 8 and "!=" in kernel
    assert "cute.where" not in kernel


def test_closure_bias_row_loads_element_by_element() -> None:
    # The matmul example's ``acc + bias[tile[1]]`` closure: the captured bias
    # row is not a bound input, so its base alignment is unprovable and the
    # row moves as single fp16 elements; the fresh output still stores pairs.
    bias = torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE)
    bound = _bind(
        _gemm_with_epilogue,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        _closure_bias_epilogue(bias),  # pyrefly: ignore[bad-argument-type]
    )
    kernel = _kernel_body(_source(bound, _warp_config([64, 8, 128], 4)))
    assert kernel.count(f"{RT}.ldg_f16_as_f32(") == 2
    assert "ldg_b32" not in kernel
    assert kernel.count(f"{RT}.stg_b32(") == 2 and "stg_f16" not in kernel


def test_two_outputs_each_get_their_chain() -> None:
    bound = _bind_two_output_gemm((256, 256, 256), torch.float16)
    source = _source(bound, _warp_config([16, 8, 128], 1))
    kernel = _kernel_body(source)
    assert "wm_o0 = " in kernel and "wm_o1 = " in kernel
    assert kernel.count(f"{RT}.stg_b32(") == 4
    assert _plan(source)["out_idx"] is not None


def _pairs(source: str) -> tuple[dict[str, object], dict[int, int]]:
    """The plan of ``source``, and the arguments that it names as moved in
    pairs: position -> the bytes of a pair."""
    plan = _plan(source)
    places = plan.get("pair_idx", [])
    widths = plan.get("pair_bytes", [])
    assert isinstance(places, list) and isinstance(widths, list)
    assert len(places) == len(widths) == len(plan.get("pair_names", []))
    return plan, dict(zip(places, widths, strict=True))


def test_the_plan_names_what_the_body_moves_in_pairs() -> None:
    """The wrapper holds a launch's pointers to the boundaries that the body
    relies on (``emit_warp_mma_gemm``). For the outputs and the auxiliary
    tensors that is the boundary of a pair, where the body moves two
    elements at a time: the plan names each such argument with the bytes of
    its pair, and none that the body moves element by element."""
    half = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    # A half-precision output: one 4-byte store of two elements.
    source = _source(
        _bind_gemm((256, 256, 256), torch.bfloat16), _warp_config([32, 16, 256], 2)
    )
    plan, pairs = _pairs(source)
    assert f"{RT}.stg_b32(" in source
    assert pairs == {plan["out_idx"]: 4}
    # An fp32 output: one 8-byte store.
    source = _source(_bind(_f32_out_gemm, half, half), _warp_config([16, 8, 128], 1))
    plan, pairs = _pairs(source)
    assert f"{RT}.stg_v2_f32(" in source
    assert pairs == {plan["out_idx"]: 8}
    # A residual of the output's shape, loaded two elements at a time.
    source = _source(
        _bind(_relu_residual_gemm, half, half, half), _warp_config([32, 16, 128], 2)
    )
    plan, pairs = _pairs(source)
    assert f"{RT}.ldg_b32(" in source
    assert pairs == {plan["out_idx"]: 4, plan["epi_aux0_idx"]: 4}
    # A bias row that the kernel is given: pairs. One that a closure holds,
    # whose base no bind proves: single elements, and the plan does not
    # name it.
    source = _source(
        _bind_row_bias_gemm((256, 256, 256), torch.float16),
        _warp_config([64, 8, 128], 4),
    )
    plan, pairs = _pairs(source)
    assert pairs == {plan["out_idx"]: 4, plan["epi_aux0_idx"]: 4}
    bias = torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE)
    source = _source(
        _bind(
            _gemm_with_epilogue,
            half,
            half,
            _closure_bias_epilogue(bias),  # pyrefly: ignore[bad-argument-type]
        ),
        _warp_config([64, 8, 128], 4),
    )
    plan, pairs = _pairs(source)
    assert f"{RT}.ldg_f16_as_f32(" in source and "ldg_b32" not in source
    assert "epi_aux0_idx" in plan and pairs == {plan["out_idx"]: 4}
    # A scale a row, a view with stride 0 along the columns, of a tensor
    # that the kernel is given: the body loads one element a row whatever
    # the base, and the plan does not name it.
    column = torch.empty((256, 1), dtype=torch.float16, device=CPU_DEVICE)
    source = _source(
        _bind(_row_scaled_gemm, half, half, column.expand(256, 256)),
        _warp_config([32, 16, 128], 2),
    )
    plan, pairs = _pairs(source)
    assert f"{RT}.ldg_f16_as_f32(" in source and "ldg_b32" not in source
    assert "epi_aux0_idx" in plan and pairs == {plan["out_idx"]: 4}
    # Two outputs: each is named.
    source = _source(
        _bind_two_output_gemm((256, 256, 256), torch.float16),
        _warp_config([16, 8, 128], 1),
    )
    plan, pairs = _pairs(source)
    assert sorted(pairs.values()) == [4, 4] and plan["out_idx"] in pairs


def _bias_gelu_aux_gemm(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    aux = torch.empty_like(out)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        pre = acc * 1.25 + bias[tile_n]
        aux[tile_m, tile_n] = pre.to(a.dtype)
        out[tile_m, tile_n] = torch.nn.functional.gelu(pre).to(a.dtype)
    return out, aux


def test_gelu_aux_epilogue_is_part_of_the_gemm() -> None:
    # The chain's Python-level elementwise helpers (``_gelu_erf``) are pure:
    # the root-loop proof admits them like the aten pointwise ops, so the
    # cuBLASLt GELU_AUX pattern (bias prefix, two outputs) takes the
    # register-MMA family at small shapes.
    bound = _bind(
        _bias_gelu_aux_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE),
    )
    source = _source(bound, _warp_config([64, 16, 64], 1))
    kernel = _kernel_body(source)
    assert "wm_o0 = " in kernel and "wm_o1 = " in kernel
    assert "gelu_erf" in source
    assert _plan(source)["out_idx"] is not None


# --------------------------------------------------------------------------
# Admission, normalization and seeds
# --------------------------------------------------------------------------


def _fragment_low(bound: helion.runtime.kernel.BoundKernel, index: int) -> int:
    with bound.env:
        spec = bound.config_spec
        return spec.block_sizes[index]._fragment(spec).low


def test_batched_m_major_a_enters_both_families() -> None:
    # ``bmm(a.transpose(1, 2), b)``: a batched M-contiguous A loads through
    # its own strides (tcgen05's (M, K, L) TensorMap view, the register
    # family's rank-3 M-major stride case), so the search records its static
    # extents and offers both families, as for a K-contiguous A.
    m_major = bind_bmm((4, 64, 128, 128), torch.float16, a_m_major=True)
    k_major = bind_bmm((4, 64, 128, 128), torch.float16)
    for bound in (m_major, k_major):
        with bound.env:
            state = bound.config_spec._cute_tcgen05_config
            assert state.search_enabled and state.warp_mma_admitted
            assert state.matmul_compile_time_static_extents == (64, 128, 128)
    with m_major.env:
        normalized = m_major.config_spec.normalized_config(
            _warp_config([1, 16, 8, 128], 1)
        )
    assert normalized.config[FAMILY] == family.MATMUL_FAMILY_WARP_MMA


def test_admitted_problems_widen_the_block_floors_to_the_mma_atom() -> None:
    assert _fragment_low(_bind_gemm((256, 256, 256), torch.float16), 0) == 16
    assert _fragment_low(_bind_gemm((256, 256, 256), torch.float16), 1) == 8
    assert _fragment_low(_bind_fp8_gemm((256, 256, 256)), 1) == 8
    assert _fragment_low(bind_bmm((4, 64, 128, 128), torch.float16), 1) == 16
    # Not admitted: a machine-filling grid, the 268M-MAC bmm, fp8 with an
    # N-major B and a dynamic-shape kernel keep the tcgen05 floors.
    assert _fragment_low(_bind_gemm((2048, 2048, 256), torch.float16), 0) == 128
    assert _fragment_low(bind_bmm((8, 256, 512, 256), torch.float16), 1) == 64
    assert _fragment_low(_bind_fp8_gemm((256, 256, 256), k_major_b=False), 1) == 16


def test_campaign_1024_class_shards_are_not_admitted() -> None:
    # The three 1024-class campaign shards have small grids (64 / 32 tiles)
    # but 268M-1.07G multiply-adds, far beyond the latency-bound regime the
    # register-MMA tiles win (measured 3-5x slower than tcgen05 there): the
    # family is not admitted, its keys never enter their search surface and
    # their tcgen05 floors are unchanged.
    for bound in (
        _bind_fp8_gemm((1024, 1024, 1024)),
        _bind_row_bias_gemm((1024, 1024, 1024), torch.float16),
        bind_bmm((8, 256, 512, 256), torch.float16),
    ):
        with bound.env:
            spec = bound.config_spec
            assert not spec._cute_tcgen05_config.warp_mma_admitted
            fields = spec.flat_config(lambda x: x.default()).config
            assert FAMILY not in fields and WARPS not in fields
            assert seeds._warp_mma_seed_configs(spec._cute_tcgen05_config) == []
    assert (
        _fragment_low(_bind_row_bias_gemm((1024, 1024, 1024), torch.float16), 0) == 64
    )
    # The three shape-0 shards are admitted.
    for bound in (
        _bind_fp8_gemm((256, 256, 256)),
        _bind_row_bias_gemm((256, 256, 256), torch.float16),
        bind_bmm((4, 64, 128, 128), torch.float16),
    ):
        with bound.env:
            assert bound.config_spec._cute_tcgen05_config.warp_mma_admitted


def test_family_keys_appear_only_where_admitted() -> None:
    admitted = _bind_gemm((256, 256, 256), torch.float16)
    with admitted.env:
        fields = admitted.config_spec.flat_config(lambda x: x.default()).config
    assert fields[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    assert fields[WARPS] == family.WARP_MMA_DEFAULT_WARPS
    full = _bind_gemm((2048, 2048, 256), torch.float16)
    with full.env:
        fields = full.config_spec.flat_config(lambda x: x.default()).config
    assert FAMILY not in fields and WARPS not in fields


@without_product_tile_default()
def test_default_config_keeps_the_tcgen05_tile() -> None:
    # The widened floors do not move the base default below the tcgen05
    # family's own floor (its 16-row floor clamps to the 64-row tile); this
    # small grid's promoted default is the 128-row pair seed.
    bound = _bind_gemm((256, 256, 256), torch.float16)
    with bound.env:
        base = bound.config_spec.autotune_reference_config().config
        config = bound.config_spec.default_config().config
    assert base["block_sizes"][0] == 64
    assert config[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    assert config["block_sizes"] == [128, 64, 64]
    assert config["tcgen05_cluster_m"] == 2


def test_tcgen05_family_clamps_rows_below_its_floor() -> None:
    # Before the family, the block floors clamped an under-sized request
    # silently (a pinned ``block_sizes=[16, 16, 32]`` ran the 64-row tile);
    # the widened search floor keeps that contract for tcgen05 configs in
    # both normalization modes.
    bound = _bind_gemm((256, 256, 256), torch.float16)
    repaired = _repaired(bound, helion.Config(block_sizes=[16, 8, 128]))
    assert repaired["block_sizes"][:2] == [64, 8]
    strict = _strict(
        bound, helion.Config(block_sizes=[16, 8, 128], **{FAMILY: "tcgen05"})
    )
    assert strict["block_sizes"][:2] == [64, 8]
    fp8 = _bind_fp8_gemm((256, 256, 256))
    strict = _strict(fp8, helion.Config(block_sizes=[16, 8, 32]))
    assert strict["block_sizes"][:2] == [64, 16]


def test_warp_mma_requests_outside_the_admitted_region_fail_closed() -> None:
    full = _bind_gemm((2048, 2048, 256), torch.float16)
    with pytest.raises(InvalidConfig, match="not admitted"):
        _strict(full, _warp_config([64, 64, 128], 4))
    repaired = _repaired(full, _warp_config([64, 64, 128], 4))
    assert (
        repaired[FAMILY] == family.MATMUL_FAMILY_TCGEN05 if FAMILY in repaired else True
    )
    # Repair drops the inert keys from a non-admitted kernel's identity.
    assert repaired.get(FAMILY, "tcgen05") == "tcgen05"


def test_warp_mma_tiles_are_repaired_or_rejected() -> None:
    bound = _bind_gemm((256, 256, 256), torch.float16)
    # 128-row tiles exceed the family's 64-row tile; the repair halves them.
    repaired = _repaired(bound, _warp_config([128, 128, 64], 4))
    assert repaired["block_sizes"] == [64, 64, 64]
    assert repaired[WARPS] == 4
    with pytest.raises(InvalidConfig, match="block_m 128"):
        _strict(bound, _warp_config([128, 128, 64], 4))
    # Eight warps cannot tile 16x8: the repair takes the largest legal count.
    repaired = _repaired(bound, _warp_config([16, 8, 128], 8))
    assert repaired[WARPS] == 1
    with pytest.raises(InvalidConfig, match="warps cannot tile"):
        _strict(bound, _warp_config([16, 8, 128], 8))
    # The K chunk must divide K in whole mma steps.
    with pytest.raises(InvalidConfig, match="block_k"):
        _strict(bound, _warp_config([16, 8, 8], 1))


def test_warp_mma_pins_the_inert_tcgen05_knobs() -> None:
    bound = _bind_gemm((256, 256, 256), torch.float16)
    a = _repaired(bound, _warp_config([32, 16, 128], 2, tcgen05_ab_stages=5))
    b = _repaired(bound, _warp_config([32, 16, 128], 2, tcgen05_ab_stages=2))
    assert a["tcgen05_ab_stages"] == b["tcgen05_ab_stages"]
    assert a["tcgen05_c_store_mode"] == b["tcgen05_c_store_mode"]


def test_warp_mma_runs_one_cta_per_tile_on_the_flat_grid() -> None:
    # The persistent program-id strategies wrap the device body in a
    # ``virtual_pid`` loop (the first cold autotune lost 28 of 816 configs to
    # it: shared memory allocated inside the loop fails to compile); the
    # family pins the flat grid and every knob of the replaced Helion grid, so
    # equal kernels share one identity.
    bound = _bind_gemm((256, 256, 256), torch.float16)
    persistent = _warp_config(
        [16, 8, 128],
        1,
        pid_type="persistent_interleaved",
        l2_groupings=[8],
        loop_orders=[[1, 0]],
        indexing=["tensor_descriptor", "pointer", "tensor_descriptor"],
        cute_min_blocks_per_mp=1,
    )
    for config in (_strict(bound, persistent), _repaired(bound, persistent)):
        assert config["pid_type"] == "flat"
        assert config["l2_groupings"] == [1]
        assert config["loop_orders"] == [[0, 1]]
        assert config["indexing"] == ["pointer"] * 3
        assert config["cute_min_blocks_per_mp"] == 0
    source = _source(bound, persistent)
    assert "virtual_pid" not in source and "_NUM_SM" not in source
    assert _plan(source)["total_tiles"] == 512
    assert source == _source(bound, _warp_config([16, 8, 128], 1))


def test_batched_family_configs_pin_the_batch_block() -> None:
    bound = bind_bmm((4, 64, 128, 128), torch.float16)
    repaired = _repaired(bound, _warp_config([2, 64, 8, 128], 4))
    assert repaired["block_sizes"][0] == 1
    with pytest.raises(InvalidConfig, match="batch block of 1"):
        _strict(bound, _warp_config([2, 64, 8, 128], 4))


def test_seeds_cover_the_measured_tiles() -> None:
    bound = _bind_row_bias_gemm((256, 256, 256), torch.float16)
    with bound.env:
        seed_configs = seeds._warp_mma_seed_configs(
            bound.config_spec._cute_tcgen05_config
        )
    tiles = sorted(
        (tuple(seed.config["block_sizes"]), seed.config[WARPS]) for seed in seed_configs
    )
    assert tiles == [
        ((16, 8, 128), 1),
        ((16, 16, 128), 1),
        ((16, 32, 128), 2),
        ((32, 16, 128), 2),
        ((32, 32, 128), 4),
        ((64, 8, 128), 4),
        ((64, 16, 128), 4),
    ], tiles
    assert all(seed.config[FAMILY] == "warp_mma" for seed in seed_configs)
    bmm = bind_bmm((4, 64, 128, 128), torch.float16)
    with bmm.env:
        seed_configs = seeds._warp_mma_seed_configs(
            bmm.config_spec._cute_tcgen05_config
        )
    tiles = sorted(tuple(seed.config["block_sizes"]) for seed in seed_configs)
    assert tiles == [
        (1, 16, 8, 128),
        (1, 16, 16, 128),
        (1, 16, 32, 128),
        (1, 32, 16, 128),
        (1, 32, 32, 128),
        (1, 64, 8, 128),
        (1, 64, 16, 128),
    ], tiles
    full = _bind_gemm((2048, 2048, 256), torch.float16)
    with full.env:
        assert seeds._warp_mma_seed_configs(full.config_spec._cute_tcgen05_config) == []
    with bound.env:
        all_seeds = seeds.autotune_seed_configs(bound.config_spec._cute_tcgen05_config)
    assert sum(seed.config.get(FAMILY) == "warp_mma" for seed in all_seeds) == 7


def test_machine_filling_renders_carry_no_family_key() -> None:
    bound = _bind_gemm((2048, 2048, 256), torch.float16)
    with bound.env:
        config = bound.config_spec.default_config()
    assert FAMILY not in config.config
    assert "warp_mma" not in bound.to_code(config)


@pytest.mark.parametrize(
    "kernel_fn", [_extra_root_store_after, _extra_root_store_before]
)
def test_root_statements_outside_the_gemm_fail_closed(kernel_fn: object) -> None:
    # The family replaces the whole device body.  A second store in the root tile loop
    # (before or after the K loop) is not part of the matched GEMM: the family is not
    # admitted (the detector's complete-root gate, asked at bind), and a config naming
    # it is refused instead of silently dropping that store.  The default (tcgen05)
    # config of the same kernel runs the rest of the tile body once per thread beside
    # its matmul.  After the K loop the tcgen05 epilogue stores ``flag`` itself, reading
    # ``other`` per subtile (``aux_tensor.tcgen05_aux_only_epilogue_stores``).  Ahead of
    # it the store lowers before the epilogue exists, with no lane coordinates for its
    # per-element store, so the kernel has no tcgen05 config and runs lane loops.
    bound = _bind(
        kernel_fn,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    with bound.env, bound.host_function:
        assert not bound.config_spec._cute_tcgen05_config.warp_mma_admitted
        mma_node = _mma_node(bound)
        assert "root tile loop may only hold the GEMM" in str(
            family.warp_mma_body_reason(
                bound.host_function.device_ir, mma_node, separate_launches=False
            )
        )
    after = kernel_fn is _extra_root_store_after
    with pytest.raises(
        InvalidConfig,
        match="not admitted" if after else "only supported for tcgen05-enabled",
    ):
        _strict(bound, _warp_config([16, 8, 128], 1))
    with bound.env:
        default = bound.config_spec.default_config()
    code = bound.to_code(default)
    assert ("tcgen05_tma_store_atom_1" in code) is after
    assert ("cute.gemm(" in code) is after


def test_admission_mirrors_the_detector_gates() -> None:
    # Kernels the detector always declines never receive the family keys or
    # its seeds (each would be a dead compile in a cold autotune).
    permuted = _bind(
        _permuted_lhs_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    # 1032-byte rows on an operand above the staging size floor: the staging
    # pass relays it through an aligned copy, so the family is admitted; with
    # the pass disabled the detector's alignment gate declines as before.
    misaligned_args = (
        torch.empty((512, 516), dtype=torch.float16, device=CPU_DEVICE)[:, :512],
        torch.empty((512, 64), dtype=torch.float16, device=CPU_DEVICE),
    )
    staged_rows = _bind(_ordinary_gemm, *misaligned_args)
    with staged_rows.env:
        assert staged_rows.config_spec._cute_tcgen05_config.warp_mma_admitted
    misaligned_rows = _bind(
        _ordinary_gemm, *misaligned_args, cute_stage_unaligned_operands=False
    )
    for bound in (permuted, misaligned_rows):
        with bound.env:
            spec = bound.config_spec
            assert not spec._cute_tcgen05_config.warp_mma_admitted
            assert FAMILY not in spec.flat_config(lambda x: x.default()).config
            assert seeds._warp_mma_seed_configs(spec._cute_tcgen05_config) == []
        with pytest.raises(InvalidConfig, match="not admitted"):
            _strict(bound, _warp_config([16, 8, 128], 1))
    assert (
        family.warp_mma_admission_reason(
            static_m=256,
            static_n=256,
            static_k=256,
            leading=1,
            dtype=torch.float16,
            lhs_major="row",
            rhs_major="row",
            num_sms=148,
            lhs_strides=(260, 1),
            rhs_strides=(256, 1),
        )
        == "A rows must be K-contiguous and 16-byte aligned"
    )
    assert (
        family.warp_mma_admission_reason(
            static_m=256,
            static_n=256,
            static_k=256,
            leading=1,
            dtype=torch.float16,
            lhs_major="row",
            rhs_major="row",
            num_sms=148,
            lhs_strides=(256, 1),
            rhs_strides=(256, 1),
            operands_permuted=True,
        )
        == "permuted operands are not supported"
    )


@pytest.mark.parametrize(
    "kernel_fn",
    [_folded_products, _gemm_then_k_sums, _gemm_in_one_side],
    ids=["folded", "k sums", "one side"],
)
def test_a_second_product_or_k_loop_is_not_admitted(kernel_fn: object) -> None:
    # The detector walks every codegen graph, a side a config folds away
    # included: a second product, a tcgen05 candidate or not, a second loop
    # over the GEMM's K, or a K loop that the root does not call declines
    # every seed of the family ("the K loop must hold exactly one dense
    # matmul", "the K reduction must be one device loop", "exactly one root
    # tile loop must call the K loop"). The tcgen05 surface stays, but for the
    # K sums: no tcgen05 config can load the elements that they add up.
    sums = kernel_fn is _gemm_then_k_sums
    bound = _bind(
        kernel_fn,
        torch.empty((256, 32), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((32, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
    )
    with bound.env:
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled is not sums
        assert not spec._cute_tcgen05_config.warp_mma_admitted
        assert seeds._warp_mma_seed_configs(spec._cute_tcgen05_config) == []
        assert not any(
            seed.get(FAMILY) == family.MATMUL_FAMILY_WARP_MMA
            for seed in spec.compiler_seed_configs
        )
    with pytest.raises(
        InvalidConfig,
        match="only supported for tcgen05-enabled" if sums else "not admitted",
    ):
        _strict(bound, _warp_config([16, 8, 32], 1))


@pytest.mark.parametrize(
    ("kernel_fn", "reason"),
    [
        (_gemm_with_a_branch_store, "may only hold the GEMM and its stores"),
        (_gemm_then_pointwise_root, "the kernel must have one root tile grid"),
        (_second_product_in_the_root, "may only hold the GEMM and its stores"),
    ],
    ids=["branch in the root", "second root", "second product in the root"],
)
def test_a_body_the_detector_declines_is_not_admitted(
    kernel_fn: object, reason: str
) -> None:
    # Each gate of the detector that reads no config, asked at bind: a
    # branch in the root tile loop, a second root tile grid without a
    # fission plan, a second product in the root. A config naming the
    # family is refused (the two-root kernel has no tcgen05 surface at all).
    bound = _bind(
        kernel_fn,
        torch.empty((256, 32), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((32, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
    )
    with bound.env, bound.host_function:
        assert not bound.config_spec._cute_tcgen05_config.warp_mma_admitted
        # The product of the K loop (``_second_product_in_the_root`` has a
        # second one in its root).
        (k_product,) = [
            node
            for info in bound.host_function.device_ir.graphs
            if isinstance(info, ForLoopGraphInfo)
            for node in info.graph.nodes
            if node.target is torch.ops.aten.addmm.default
        ]
        assert reason in str(
            family.warp_mma_body_reason(
                bound.host_function.device_ir, k_product, separate_launches=False
            )
        )
    others = [16] * (len(bound.config_spec.block_sizes) - 3)
    with pytest.raises(InvalidConfig, match="not admitted|tcgen05-enabled"):
        _strict(bound, _warp_config([16, 8, 32, *others], 1))


def _scale_then_gemm(
    x: torch.Tensor, w: torch.Tensor, staged: torch.Tensor
) -> torch.Tensor:
    """Doubles ``x`` into ``staged``, then, past a barrier, a plain GEMM of
    ``staged`` and ``w``."""
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for row, col in hl.tile([m, k]):
        staged[row, col] = x[row, col] * 2.0
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, staged[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_barrier_phases_are_read_one_launch_at_a_time() -> None:
    # Under ``pid_type="flat"`` ordered barrier phases launch one after
    # another, each its own root: as with a fission plan the body of the
    # GEMM's phase is read alone, and the other phase's root is no second
    # root tile grid.
    x = torch.empty((256, 128), dtype=torch.float16, device=CPU_DEVICE)
    bound = _bind(
        _scale_then_gemm,
        x,
        torch.empty((128, 128), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty_like(x),
    )
    with bound.env, bound.host_function:
        device_ir = bound.host_function.device_ir
        assert cute_surface._roots_launch_separately(
            CompileEnvironment.current(), device_ir
        )
        mma_node = _mma_node(bound)
        assert (
            family.warp_mma_body_reason(device_ir, mma_node, separate_launches=True)
            is None
        )
        assert "the kernel must have one root tile grid" in str(
            family.warp_mma_body_reason(device_ir, mma_node, separate_launches=False)
        )


def test_dependent_phases_launch_their_roots_separately() -> None:
    # A full-tensor vote in a consumer root makes its kernel dependent phases
    # (``dependent_phase_plan``), which a flat config without PDL launches one
    # root at a time: the body gates read the GEMM's launch alone, as with
    # barrier phases. No MMA candidate of the suite reaches it; the kernel
    # here holds the plan.
    bound = dependent_dot_votes.bind(
        (
            torch.empty((4, 16, 16), dtype=torch.bfloat16, device=CPU_DEVICE),
            torch.empty((16, 16), dtype=torch.bfloat16, device=CPU_DEVICE),
        )
    )
    with bound.env, bound.host_function:
        assert cute_env_state(bound.env).dependent_phase_plan is not None
        assert cute_surface._roots_launch_separately(
            CompileEnvironment.current(), bound.host_function.device_ir
        )


def test_a_cast_operand_beside_a_second_k_loop_binds_without_the_search() -> None:
    # A cast operand is lowered by the register-MMA family alone; beside a
    # second loop over its K the family is not admitted, so the candidate
    # leaves the search and the kernel takes the generic lowering (it bound
    # to the family, and every config failed at codegen).
    bound = _bind(
        _cast_gemm_then_k_sums,
        torch.empty((256, 32), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((32, 64), dtype=torch.int16, device=CPU_DEVICE),
        torch.empty((256, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
    )
    with bound.env:
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        assert not spec._cute_tcgen05_config.warp_mma_admitted
        default = spec.default_config()
    code = bound.to_code(default)
    assert "_helion_warp_mma" not in code and "tcgen05" not in code


def test_m_major_a_is_staged_transposed_and_read_with_ldmatrix_trans() -> None:
    # The ``mat1.T @ grad_out`` GEMM of the matmul backward: A is M-contiguous.
    # Its tile is staged as bk rows of bm elements (packets coalesced along
    # M, one k column per packet row) and the fragments come from
    # ``ldmatrix.trans`` like those of an N-contiguous B; the family is
    # admitted and seeded for it.
    bound = _bind_gemm_m_major_a((256, 256, 256), torch.float16)
    with bound.env:
        spec = bound.config_spec
        assert spec._cute_tcgen05_config.warp_mma_admitted
        assert seeds._warp_mma_seed_configs(spec._cute_tcgen05_config)
    body = _kernel_body(_source(bound, _warp_config([16, 32, 64], 2)))
    # The tile base steps along M by one element; packet rows step along K
    # by the column stride (256 elements = 512 B).
    assert "cutlass.Int64(wm_m0) * 2" in body
    assert (
        "wm_a_g + cutlass.Int64(0 + wm_prow) * 512 + cutlass.Int64(wm_pch * 16)" in body
    )
    assert (
        "wm_a_g + cutlass.Int64(64 + wm_prow) * 512 + cutlass.Int64(wm_pch * 16)"
        in body
    )
    # Both operands are N-/M-contiguous: every fragment comes through .trans.
    assert f"{RT}.ldmatrix_x4(" not in body
    # 4 chunks x 4 steps x (1 A atom + 1 B pair) per warp.
    assert body.count(f"{RT}.ldmatrix_x4_trans(") == 32
    assert "wm_arow = wm_l8 + 8 * (wm_lq // 2)" in body
    assert "wm_achunk = wm_wmi * 2 + wm_lq % 2" in body
    # Same shared footprint as the K-contiguous staging of the same tile.
    row_major = _kernel_body(
        _source(
            _bind_gemm((256, 256, 256), torch.float16), _warp_config([16, 32, 64], 2)
        )
    )
    smem = re.compile(r"alloc_smem\(cutlass.Uint8, (\d+)")
    assert smem.search(body).group(1) == smem.search(row_major).group(1) == "24576"
    # With a K-contiguous B only A goes through .trans.
    both = _kernel_body(
        _source(
            _bind_gemm_m_major_a((256, 256, 256), torch.bfloat16, k_major_b=True),
            _warp_config([32, 32, 64], 4),
        )
    )
    assert both.count(f"{RT}.ldmatrix_x4_trans(") == 16  # A: 4 chunks x 4 steps
    assert both.count(f"{RT}.ldmatrix_x4(") == 16  # B pairs
    assert f"{RT}.mma_bf16(" in both


def test_m_major_a_admission_keeps_the_e4m3_and_alignment_gates() -> None:
    def reason(**overrides: object) -> str | None:
        values: dict[str, object] = {
            "static_m": 256,
            "static_n": 256,
            "static_k": 256,
            "leading": 1,
            "dtype": torch.float16,
            "lhs_major": "col",
            "rhs_major": "row",
            "num_sms": 148,
            "lhs_strides": (1, 256),
            "rhs_strides": (256, 1),
        }
        values.update(overrides)
        return family.warp_mma_admission_reason(**values)  # pyrefly: ignore[bad-argument-type]

    assert reason() is None
    assert reason(rhs_major="col", rhs_strides=(1, 256)) is None
    assert (
        reason(dtype=torch.float8_e4m3fn, rhs_major="col", rhs_strides=(1, 256))
        == "an e4m3 A must be K-contiguous (ldmatrix.trans moves 16-bit elements)"
    )
    assert (
        reason(lhs_strides=(1, 260))
        == "an M-contiguous A needs 16-byte aligned columns"
    )
    assert reason(lhs_major=None) == "A must be K- or M-contiguous"
    # The strided-view binding of a column-major A with a misaligned column
    # stride is not admitted (no family keys, no seeds) once the staging
    # pass that would relay it through an aligned copy is disabled.
    misaligned = _bind(
        _ordinary_gemm,
        torch.empty((256, 260), dtype=torch.float16, device=CPU_DEVICE)[:, :256].T,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        cute_stage_unaligned_operands=False,
    )
    with misaligned.env:
        spec = misaligned.config_spec
        assert not spec._cute_tcgen05_config.warp_mma_admitted
        assert seeds._warp_mma_seed_configs(spec._cute_tcgen05_config) == []


def test_cast_operand_kernel_stays_fused_and_converts_in_registers() -> None:
    # bf16 x int16 at (128, 256, 128): the matmul reads ``w[k, n].to(bf16)``
    # of an int16 tile.  TMA packets cannot carry that cast to the tensor
    # core, so the tcgen05 family is withheld and the materialization pass
    # keeps the single launch: the register-MMA family is admitted, offered
    # alone, and converts the int16 packets in registers on the way to
    # shared memory (eight words per 16-byte packet, every packet of a
    # thread in flight before the first convert).
    example = import_example("bf16xint16_gemm")

    bound = _bind(
        example._bf16xint16_gemm.fn,
        torch.empty((128, 256), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 128), dtype=torch.int16, device=CPU_DEVICE),
    )
    with bound.env:
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert cute_env_state(bound.env).fission_plan is None
        assert len(bound.host_function.device_ir.graphs) == 2
        assert state.warp_mma_admitted and not state.tcgen05_family_admitted
        search = surface.optional_fragments(state, for_search=True)[FAMILY].choices
        assert tuple(search) == (family.MATMUL_FAMILY_WARP_MMA,)
        assert spec.default_config().config[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
        seed_configs = seeds._warp_mma_seed_configs(state)
        assert seed_configs
        # The operand L2 policies are no search coordinates where the family
        # runs alone; a config that carries one loses it with its other
        # inert knobs and normalizes to its plain twin.
        assert "tcgen05_l2_policy_b" not in spec._flat_fields()
        plain = dict(seed_configs[0].config)
        hinted = plain | {"tcgen05_l2_policy_b": "evict_first"}
        spec.normalize(plain)
        spec.normalize(hinted)
        assert "tcgen05_l2_policy_b" not in plain
        assert hinted == plain
        # So are the rounds of the tcgen05 pipeline's launch grid.
        key = "tcgen05_persistent_grid_rounds"
        assert key not in spec._flat_fields()
        carried = dict(seed_configs[0].config) | {key: "even"}
        spec.normalize(carried)
        assert carried == plain
    assert all(
        seed.config[FAMILY] == family.MATMUL_FAMILY_WARP_MMA for seed in seed_configs
    )
    source = _source(bound, seed_configs[0])
    body = _kernel_body(source)
    assert source.count("@cute.kernel") == 1
    assert f"{RT}.mma_bf16(" in body
    # A (bf16) still moves by cp.async; B (int16) is loaded as words and
    # converted into its swizzled slot after every packet is issued.
    assert f"{RT}.cp_async_16(wm_s_a" in body
    assert f"{RT}.cp_async_16(wm_s_b" not in body
    assert f"{RT}.ldg_v4_b32(wm_b_g" in body
    assert f"{RT}.cvt_s16x8_bf16_sts(wm_b" in body
    assert body.index(f"{RT}.ldg_v4_b32(") < body.index(f"{RT}.cvt_s16x8_bf16_sts(")
    assert body.rindex(f"{RT}.cvt_s16x8_bf16_sts(") < body.index("cp_async_wait_group")
    # An explicit tcgen05-family request fails closed with the reason.
    with bound.env, pytest.raises(InvalidConfig, match="cast matmul operand"):
        bound.config_spec.normalized_config(
            helion.Config(block_sizes=[64, 32, 128], **{FAMILY: "tcgen05"})
        )


def test_cast_operand_on_the_lhs_converts_a_packets() -> None:
    example = import_example("bf16xint16_gemm")

    bound = _bind(
        example._int16xbf16_gemm.fn,
        torch.empty((128, 256), dtype=torch.int16, device=CPU_DEVICE),
        torch.empty((256, 128), dtype=torch.bfloat16, device=CPU_DEVICE),
    )
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.tcgen05_family_admitted
        seed_configs = seeds._warp_mma_seed_configs(state)
    body = _kernel_body(_source(bound, seed_configs[0]))
    assert f"{RT}.ldg_v4_b32(wm_a_g" in body
    assert f"{RT}.cvt_s16x8_bf16_sts(wm_a" in body
    assert f"{RT}.cp_async_16(wm_s_a" not in body
    assert f"{RT}.cp_async_16(wm_s_b" in body


def test_the_repair_raises_a_tile_below_the_familys_floor() -> None:
    # A requested tile below the family's floor (8 rows, where the least is
    # 16): the fix pass's search for the largest tile that divides the
    # extent starts at the request, found none, and handed the config to
    # the tcgen05 family. That family cannot load this kernel's cast
    # operand, so the strict pass refused the fix pass's own output. The
    # request is raised to the floor first.
    example = import_example("bf16xint16_gemm")
    bound = _bind(
        example._bf16xint16_gemm.fn,
        torch.empty((64, 512), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((512, 64), dtype=torch.int16, device=CPU_DEVICE),
    )
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.tcgen05_family_admitted
    floor_m, floor_n = family.WARP_MMA_MIN_BM, family.WARP_MMA_MIN_BN
    floor_k = family.warp_mma_k_step(torch.bfloat16)
    for sizes, expected in (
        ([floor_m // 2, 64, 128], [floor_m, 64, 128]),
        ([64, floor_n // 2, 128], [64, floor_n, 128]),
        ([64, 64, floor_k // 2], [64, 64, floor_k]),
    ):
        repaired = _repaired(bound, _warp_config(sizes, 4))
        assert repaired[FAMILY] == family.MATMUL_FAMILY_WARP_MMA, sizes
        assert repaired["block_sizes"] == expected, sizes
        assert _strict(bound, helion.Config(**repaired)) == repaired


def test_cute_pdl_waits_before_the_packets_and_releases_before_the_stores() -> None:
    bound = _bind_row_bias_gemm((256, 256, 256), torch.float16)
    # (``cute_pdl`` defaults to True on the sm_90+ tcgen05 surface, which
    # the family shares; the knob-off render pins it off)
    plain = _source(bound, _warp_config([64, 8, 256], 4, cute_pdl=False))
    assert "griddepcontrol" not in plain and "'use_pdl': True" not in plain
    source = _source(bound, _warp_config([64, 8, 256], 4, cute_pdl=True))
    body = _kernel_body(source)
    assert "'use_pdl': True" in source
    assert body.count("cute.arch.griddepcontrol_wait()") == 1
    assert body.count("cute.arch.griddepcontrol_launch_dependents()") == 1
    wait = body.index("cute.arch.griddepcontrol_wait()")
    release = body.index("cute.arch.griddepcontrol_launch_dependents()")
    # The wait precedes every global access (the bias row, the operand
    # packets); the release follows the last MMA and precedes the stores.
    assert body.index("alloc_smem") < wait < body.index(f"{RT}.ldg_b32(")
    assert wait < body.index(f"{RT}.cp_async_16(")
    assert body.rindex(f"{RT}.mma_f16(") < release < body.index(f"{RT}.stg_b32(")
    # The knob survives the family's inert-knob pin.
    with bound.env:
        normalized = bound.config_spec.normalized_config(
            _warp_config([64, 8, 256], 4, cute_pdl=True)
        )
    assert normalized.config["cute_pdl"] is True
    stripped = [line for line in body.splitlines() if "griddepcontrol" not in line]
    assert "\n".join(stripped) == _kernel_body(plain)


def test_fissioned_kernel_region_renders_the_family() -> None:
    # A dynamic-shape bf16 x int16 kernel keeps the materialization fission
    # (the proof specializes the shapes the fused program would lack): an
    # operand-materialization region and a plain bf16 GEMM region (three
    # graphs).  The complete-root rule inspects the root that calls the K
    # loop; the other region keeps its own lowering, so the family is
    # admitted, seeded and renders the GEMM region.
    example = import_example("bf16xint16_gemm")

    bound = helion.kernel(
        example._bf16xint16_gemm.fn,  # pyrefly: ignore[bad-argument-type]
        backend="cute",
        static_shapes=False,
    ).bind(
        (
            torch.empty((128, 256), dtype=torch.bfloat16, device=CPU_DEVICE),
            torch.empty((256, 128), dtype=torch.int16, device=CPU_DEVICE),
        )
    )
    with bound.env:
        spec = bound.config_spec
        assert cute_env_state(bound.env).fission_plan is not None
        assert len(bound.host_function.device_ir.graphs) == 3
        assert spec._cute_tcgen05_config.warp_mma_admitted
        assert spec._cute_tcgen05_config.tcgen05_family_admitted
        seed_configs = seeds._warp_mma_seed_configs(spec._cute_tcgen05_config)
    assert seed_configs
    source = _source(bound, seed_configs[0])
    assert f"{RT}.mma_bf16(" in source
    assert f"{RT}.cvt_s16x8_bf16_sts(" not in source
    assert source.count("@cute.kernel") == 2  # the materialization region stays


def test_tile_reason_requires_powers_of_two() -> None:
    common = {"m": 256, "n": 256, "k": 256, "warps": 1, "dtype": torch.float16}
    assert family.warp_mma_tile_reason(bm=48, bn=8, bk=128, **common) == (
        "block_m 48 must be a power of two"
    )
    assert family.warp_mma_tile_reason(bm=16, bn=24, bk=128, **common) == (
        "block_n 24 must be a power of two"
    )
    assert family.warp_mma_tile_reason(bm=16, bn=8, bk=144, **common) == (
        "block_k 144 must be a power of two"
    )
    assert family.warp_mma_tile_reason(bm=16, bn=8, bk=128, **common) is None


def test_tile_reason_counts_the_ring_not_the_k_extent() -> None:
    # A 16x32 tile of K = 4096 is 393 KB staged whole; a ring holds what its
    # depth says, whatever K is.
    common = {"m": 16, "n": 4096, "k": 4096, "warps": 2, "dtype": torch.bfloat16}
    tile = {"bm": 16, "bn": 32, "bk": 128}
    assert family.warp_mma_tile_reason(**tile, **common) == (
        "16x32 tiles stage 393216 B of shared memory over K=4096"
    )
    for stages in (2, 12, 16):
        assert family.warp_mma_tile_reason(**tile, stages=stages, **common) is None
    assert family.warp_mma_tile_reason(bm=16, bn=64, bk=128, stages=12, **common) == (
        "16x64 tiles stage 245760 B of shared memory in a ring of 12 K chunks of 128"
    )
    assert family.warp_mma_tile_reason(**tile, stages=5, **common) == (
        f"{STAGES} 5 must be one of {family.WARP_MMA_STAGE_CHOICES}"
    )
    assert family.warp_mma_staged_chunks(4096, 128, 0) == 32
    assert family.warp_mma_staged_chunks(4096, 128, 12) == 12
    # A ring no shorter than the K loop is the whole K.
    assert family.warp_mma_staged_chunks(256, 128, 8) == 2
    assert family.warp_mma_tiles_resident(tiles=256, smem_bytes=98304, num_sms=148)
    assert not family.warp_mma_tiles_resident(tiles=256, smem_bytes=131072, num_sms=148)


def test_few_rows_or_columns_are_admitted_beyond_the_latency_bound() -> None:
    # One operand is small, and the other is read a few times at most: neither the SMs nor
    # the multiply-adds bound the admission of 32 rows or columns or fewer.
    def reason(
        m: int, n: int, k: int, leading: int = 1, whole_m: bool = False
    ) -> str | None:
        return family.warp_mma_admission_reason(
            static_m=m,
            static_n=n,
            static_k=k,
            leading=leading,
            whole_m=whole_m,
            dtype=torch.bfloat16,
            lhs_major="row",
            rhs_major="row",
            num_sms=152,
            lhs_strides=(k, 1),
            rhs_strides=(n, 1),
        )

    for m, n, k in ((262144, 16, 16), (65536, 32, 64), (2816, 24, 2048)):
        assert reason(m, n, k) is None, (m, n, k)
        assert reason(n, m, k) is None, (n, m, k)
    filled = "the 128x128 tiling fills the machine"
    assert reason(65536, 40, 64) == reason(40, 65536, 64) == filled
    for m, n in ((65536, 16), (16, 65536)):
        assert reason(m, n, 16, leading=4) == filled
        # Kernels of whole M tiles keep the tiles they had.
        assert reason(m, n, 16, whole_m=True) == filled
    assert reason(16, 4096, 4096, whole_m=True) is None
    # The body counts the rows and the columns in 32 bits.
    for side, admitted in (((1 << 31) - 72, True), ((1 << 31) - 64, False)):
        for m, n in ((side, 16), (16, side)):
            assert reason(m, n, 16) == (None if admitted else filled), (m, n)
    # The default stays on the tcgen05 pipeline, and a search has both.
    for m, n in ((65536, 16), (16, 65536)):
        bound = _bind(_ordinary_gemm, _bf16(m, 16), _bf16(16, n))
        with bound.env:
            spec = bound.config_spec
            assert spec._cute_tcgen05_config.warp_mma_admitted
            assert spec.default_config().config[FAMILY] == family.MATMUL_FAMILY_TCGEN05
            families = {seed.config.get(FAMILY) for seed in spec.compiler_seed_configs}
        assert family.MATMUL_FAMILY_WARP_MMA in families and len(families) > 1


def test_short_m_is_admitted_beyond_the_latency_bound() -> None:
    # One 16- or 32-row M tile: B is read once and the tcgen05 tile would be
    # at least half padding, so neither the multiply-add cap nor the whole-K
    # staging bounds the admission. 64 rows are the tcgen05 tile's.
    common = {
        "static_n": 4096,
        "static_k": 4096,
        "dtype": torch.bfloat16,
        "lhs_major": "row",
        "rhs_major": "col",
        "num_sms": 148,
        "lhs_strides": (4096, 1),
        "rhs_strides": (1, 4096),
    }
    for m in (16, 32):
        assert family.warp_mma_admission_reason(static_m=m, leading=1, **common) is None
    assert family.warp_mma_admission_reason(static_m=64, leading=1, **common) == (
        "the problem is beyond the latency-bound regime"
    )
    assert family.warp_mma_admission_reason(static_m=16, leading=4, **common) == (
        "the problem is beyond the latency-bound regime"
    )
    # The body is straight-line code over K, so the ring's K is bounded by
    # the steps it emits: 1024 of them, K = 16384 at 16 bits.
    steps = family.WARP_MMA_MAX_K_STEPS
    assert steps == 1024
    for k, admitted in ((14336, True), (16 * steps, True), (16 * steps + 16, False)):
        long = dict(common, static_k=k, lhs_strides=(k, 1), rhs_strides=(1, k))
        reason = family.warp_mma_admission_reason(static_m=32, leading=1, **long)
        assert (reason is None) is admitted, (k, reason)
        if not admitted:
            assert (
                reason == f"K={k} is more than {steps} mma steps of straight-line code"
            )
    bound = _bind_gemm_k_major_b((16, 4096, 4096), torch.bfloat16)
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.swap_ab
        fields = bound.config_spec.flat_config(lambda x: x.default()).config
        assert fields[FAMILY] == family.MATMUL_FAMILY_TCGEN05
        assert fields[STAGES] == family.WARP_MMA_DEFAULT_STAGES
        seed_configs = seeds._warp_mma_seed_configs(state)
    # No tile but 16x8 stages K = 4096 whole (196 KB, one of its 512 CTAs to
    # an SM): every seed is a ring, as deep as keeps the grid resident (148
    # SMs: 256 one-warp 16x16 CTAs sit two to an SM in 12 chunks of 128, 128
    # two-warp 16x32 CTAs one to an SM in 16), at the widest K chunk and at
    # half of it.
    # (each of them followed by its twin on two K-split warps an atom:
    # ``test_long_k_seeds_carry_a_k_split_twin``)
    rings = sorted(
        (
            tuple(seed.config["block_sizes"]),
            seed.config[WARPS],
            seed.config.get(STAGES, 0),
        )
        for seed in seed_configs
        if K_SPLIT not in seed.config
    )
    assert rings == [
        ((16, 8, 64), 1, 16),
        ((16, 8, 128), 1, 8),
        ((16, 16, 64), 1, 16),
        ((16, 16, 128), 1, 12),
        ((16, 32, 64), 2, 16),
        ((16, 32, 128), 2, 16),
    ], rings
    # This GEMM is over K-contiguous weights (``y = x @ w.T``, 8 to 48
    # tokens), which a bind-time swap would run transposed
    # (``cute_mma.tcgen05_swap_ab_preferred``): the orientation is every
    # config's and the swapped view has no register-MMA lowering, so the
    # GEMM stays plain for the family's seeds where a config's
    # ``tcgen05_swap_ab`` can run the swapped tile as its default
    # (``search_surface._config_swap_default_serves``: whole 64-column N
    # tiles and 64-deep K blocks, K up to 4096, operands that pass the
    # TensorMap proof). A longer K, a ragged N, more columns than fit one tile
    # of 128 an SM and an operand without that proof bind swapped, without the
    # family's seeds. In the family's
    # latency-bound regime the GEMM is plain with the plain default, as
    # before (``CuteTcgen05SearchPlan.warp_mma_latency_bound``).
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.swap_ab_default_preferred
        swapped = seeds._dense_swap_ab_seed_configs(state)
        assert swapped[0].config["block_sizes"] == [8, 64, 128]
        assert swapped[0].config["tcgen05_swap_ab"] is True
    for shape in ((16, 1024, 8192), (16, 1000, 4096), (16, 148 * 128, 4096)):
        swapped_bind = _bind_gemm_k_major_b(shape, torch.bfloat16)
        with swapped_bind.env:
            state = swapped_bind.config_spec._cute_tcgen05_config
            assert state.swap_ab and not state.warp_mma_admitted, shape
            assert not state.swap_ab_default_preferred
    # ``tcgen05_swap_ab`` is searched and seeded over operands that pass
    # the TensorMap proof (``surface.dense_swap_ab_search_enabled``): an A
    # one element into its storage has no config-level swapped tile
    # (its plain default would be the zero-filled base tile), and one eight
    # elements in has it.  So has a weight the kernel's host code transposes
    # (``y = w.T``, ``y = torch.t(w)``): the view keeps its input's pointer
    # (``input_view_layout``).
    m, n, k = 16, 4096, 4096
    for transposed in (_transposed_weight_gemm, _function_transposed_weight_gemm):
        linear = helion.kernel(transposed, backend="cute", static_shapes=True).bind(
            (
                torch.empty((m, k), dtype=torch.bfloat16, device=CPU_DEVICE),
                torch.empty((n, k), dtype=torch.bfloat16, device=CPU_DEVICE),
            )
        )
        with linear.env:
            state = linear.config_spec._cute_tcgen05_config
            assert state.matmul_inputs_tma_provable
            assert state.warp_mma_admitted and not state.swap_ab
            assert state.swap_ab_default_preferred
            assert seeds._warp_mma_seed_configs(state)
            assert seeds._dense_swap_ab_seed_configs(state)

    def a_from(start: int) -> torch.Tensor:
        flat = torch.empty(m * k + start, dtype=torch.bfloat16, device=CPU_DEVICE)
        return flat[start:].view(m, k)

    def b_from(start: int) -> torch.Tensor:
        flat = torch.empty(n * k + start, dtype=torch.bfloat16, device=CPU_DEVICE)
        return flat[start:].view(n, k).T

    # (without the host's copy of an unaligned operand: with it the GEMM over
    # the copy of that A passes the proof and binds plain, as for the B below)
    for a_start, plain in ((1, False), (8, True)):
        offset = helion.kernel(
            _ordinary_gemm,
            backend="cute",
            static_shapes=True,
            cute_stage_unaligned_operands=False,
        ).bind((a_from(a_start), b_from(0)))
        with offset.env:
            state = offset.config_spec._cute_tcgen05_config
            assert state.matmul_inputs_tma_provable is plain, a_start
            assert state.swap_ab is not plain, a_start
            assert state.swap_ab_default_preferred is plain
            assert bool(seeds._dense_swap_ab_seed_configs(state)) is plain
    # A B one element into its storage is copied by the host to an aligned
    # buffer, by columns (``stage_aligned_operands``): the GEMM over the copy
    # passes the proof and stays plain with the family's seeds, and the copy
    # is the K-contiguous weight that the swapped default prefers.
    staged = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True).bind(
        (a_from(0), b_from(1))
    )
    with staged.env:
        assert staged.host_function is not None
        assert "constant_pad_nd" in ast.unparse(staged.host_function.body[0])
        state = staged.config_spec._cute_tcgen05_config
        assert state.matmul_inputs_tma_provable
        assert state.warp_mma_admitted and not state.swap_ab
        assert state.swap_ab_default_preferred
    latency_bound = _bind_gemm_k_major_b((16, 4096, 512), torch.bfloat16)
    with latency_bound.env:
        state = latency_bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.swap_ab
        assert not state.swap_ab_default_preferred


def _relaid_operand_gemm(
    a: torch.Tensor, scratch: torch.Tensor, b: torch.Tensor, fresh: torch.Tensor
) -> torch.Tensor:
    # Bound with ``scratch`` the tensor ``a``: host code that gives an
    # operand another layout through a second name of it.
    m = a.size(0)
    k, n = b.size()
    scratch.set_(fresh)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _bind_relaid_operand_gemm(
    m: int, n: int, k: int
) -> helion.runtime.kernel.BoundKernel:
    def bf16(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.bfloat16, device=CPU_DEVICE)

    a = bf16(m, k)
    return _bind(_relaid_operand_gemm, a, a, bf16(k, n), bf16(m, 2 * k)[:, :k])


def test_a_partial_m_tile_needs_host_code_that_changes_no_tensor_in_place() -> None:
    # The body addresses A and B by the strides of their binding, and its
    # launch refuses a tensor of other sizes or strides
    # (launcher._validate_held_layouts): host code that gives an operand
    # another layout through a second name of the tensor ends there (the
    # layouts of KNOWN_GAPS.md,
    # static-layout-outlives-an-in-place-change-under-another-name). A
    # kernel whose host code is not proven to change no tensor in place
    # therefore keeps the whole tiles the family ran before partial ones:
    # no lowering that read the operand as it is at the launch is traded
    # for this body.
    ragged = _bind_relaid_operand_gemm(65, 128, 32)
    with ragged.env:
        state = ragged.config_spec._cute_tcgen05_config
        assert not state.host_layouts_bound and not state.warp_mma_admitted
    with pytest.raises(InvalidConfig, match="is not admitted for this kernel"):
        _source(ragged, _warp_config([32, 32, 32], 4))
    whole = _bind_relaid_operand_gemm(96, 128, 32)
    with whole.env:
        state = whole.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.host_layouts_bound
        assert all(
            96 % seed.config["block_sizes"][0] == 0
            for seed in seeds._warp_mma_seed_configs(state)
        )
    assert f"{RT}.mma_bf16(" in _source(whole, _warp_config([32, 32, 32], 4))
    with pytest.raises(InvalidConfig, match="must divide"):
        _strict(whole, _warp_config([64, 32, 32], 4))
    # the same shape without the host write runs its last 32 rows on a
    # partial tile
    plain = _bind_gemm((96, 128, 32), torch.bfloat16)
    with plain.env:
        assert plain.config_spec._cute_tcgen05_config.host_layouts_bound
    assert f"{RT}.mma_bf16(" in _source(plain, _warp_config([64, 32, 32], 4))


def test_a_partial_last_m_tile_loads_and_stores_the_rows_inside_m() -> None:
    # M need not be whole tiles, nor one whole 16-row atom: the last M tile's
    # rows past M issue no A packets (a K-contiguous A's packets are rows of
    # M) and store nothing, so a decode GEMM of 8 rows runs one 16-row tile
    # (the tcgen05 tile is 64 rows: bf16 8x4096x4096 13.3 us, cuBLAS 11.3,
    # the Helion-Triton winner, 16-row mma.sync tiles, 9.4) and 65 rows run
    # their last row on a tile of its own.
    bound = _bind_gemm((65, 128, 32), torch.bfloat16)
    with bound.env:
        assert bound.config_spec._cute_tcgen05_config.warp_mma_admitted
    source = _source(bound, _warp_config([32, 32, 32], 4))
    kernel = _kernel_body(source)
    # three M tiles (32 + 32 + 1 rows) of four N tiles
    assert "wm_pm = wm_pid // 4 % 3" in kernel
    assert _plan(source)["total_tiles"] == 12
    assert "block=(128, 1, 1)" in source
    # A: 32 rows x 64 B = 128 packets over 128 threads, one predicated issue
    assert kernel.count("wm_pin = wm_m0 + wm_prow < 65") == 1
    assert kernel.count("if wm_pin:") == 1
    assert kernel.count(f"{RT}.cp_async_16(") == 2
    # each lane stores its two rows of the tile's one 16-row atom per warp
    assert "wm_sel_0_0 = wm_row + 0 < 65" in kernel
    assert "wm_sel_0_1 = wm_row + 8 < 65" in kernel
    assert kernel.count("if wm_sel_0_0:") == 2 and kernel.count("if wm_sel_0_1:") == 2
    # whole tiles render no predicate
    whole = _kernel_body(
        _source(
            _bind_gemm((64, 128, 32), torch.bfloat16), _warp_config([32, 32, 32], 4)
        )
    )
    assert "wm_sel" not in whole and "wm_pin" not in whole
    assert "wm_pm = wm_pid // 4 % 2" in whole
    # M = 8 on a K ring: one 16-row tile, every chunk's A packets predicated
    short = _bind_gemm((8, 4096, 4096), torch.bfloat16)
    with short.env:
        state = short.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted
        tiles = sorted(
            (
                tuple(seed.config["block_sizes"]),
                seed.config[WARPS],
                seed.config.get(STAGES, 0),
            )
            for seed in seeds._warp_mma_seed_configs(state)
            if K_SPLIT not in seed.config
        )
    # (the 16-row tiles of the M = 16 GEMM: no seed tile holds an atom past M)
    assert tiles == [
        ((16, 8, 64), 1, 16),
        ((16, 8, 128), 1, 8),
        ((16, 16, 64), 1, 16),
        ((16, 16, 128), 1, 12),
        ((16, 32, 64), 2, 16),
        ((16, 32, 128), 2, 16),
    ], tiles
    source = _source(short, _warp_config([16, 32, 128], 2, **{STAGES: 12}))
    kernel = _kernel_body(source)
    assert "wm_pm = wm_pid // 128 % 1" in kernel
    assert _plan(source)["total_tiles"] == 128
    assert "wm_pin = wm_m0 + wm_prow < 8" in kernel
    assert "wm_sel_0_1 = wm_row + 8 < 8" in kernel
    # Fewer packets than threads: the flag carries the lane guard too (16
    # rows of two 16-byte chunks on two warps).
    kernel = _kernel_body(_source(bound, _warp_config([16, 32, 16], 2)))
    assert "wm_pin = wm_tidx < 32 and wm_m0 + wm_prow < 65" in kernel
    # The repair keeps a tile height the family runs (it took the largest
    # divisor of M, and left the family where there was none).
    repaired = _repaired(bound, _warp_config([64, 24, 32], 4))
    assert repaired[FAMILY] == "warp_mma"
    assert repaired["block_sizes"][0] == 64
    # N and K still divide into whole tiles and chunks, and so does the M of
    # a cast operand (register loads) and of the grouped row union.
    tile = {"bm": 32, "bn": 32, "bk": 32, "warps": 4, "dtype": torch.bfloat16}
    assert family.warp_mma_tile_reason(m=65, n=120, k=32, **tile) == (
        "tile 32x32x32 must divide the 65x120x32 problem"
    )
    assert family.warp_mma_tile_reason(m=65, n=128, k=32, **tile) is None
    for whole in ({"whole_k": True}, {"whole_m": True}):
        assert family.warp_mma_tile_reason(m=48, n=128, k=32, **tile, **whole) == (
            "tile 32x32x32 must divide the 48x128x32 problem"
        )


def test_a_gemm_of_one_row_is_offered_the_family_beside_the_tcgen05_tile() -> None:
    # A vector times a matrix runs the tcgen05 family's zero-filled 64-row
    # tile (test_cute_tcgen05_unit_extent.py; on the SIMT lowering it had
    # before that tile bf16 1x4096x4096 ran 15.0 us on GB300, against the
    # Helion-Triton mma.sync kernel's 9.5). The register-MMA family runs the
    # row as one partial 16-row tile and is offered beside it.
    bound = _bind_gemm((1, 4096, 4096), torch.bfloat16)
    eight = _bind_gemm((8, 4096, 4096), torch.bfloat16)

    def family_tiles(kernel: helion.runtime.kernel.BoundKernel) -> list[object]:
        with kernel.env:
            return sorted(
                (
                    tuple(seed.config["block_sizes"]),
                    seed.config[WARPS],
                    seed.config.get(STAGES, 0),
                )
                for seed in seeds._warp_mma_seed_configs(
                    kernel.config_spec._cute_tcgen05_config
                )
            )

    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.search_enabled and state.warp_mma_admitted
        assert state.single_row_gemm and state.tcgen05_family_admitted
        # no cast operand: K streams through the family's ring, and its
        # hinted packets carry B's L2 policy, which the search draws. A's
        # is no coordinate of the family on one row: the launcher's SASS
        # check refuses the hinted form of the one row's predicated A
        # packets. It is one of the search for the swapped tcgen05 tile,
        # whose A is the weight it streams.
        assert not facts._warp_mma_whole_k(state)
        assert surface.operand_l2_policy_search_enabled(state)
        assert surface.dense_swap_ab_search_enabled(state)
        assert surface.operand_l2_policy_search_keys(state) == (
            "tcgen05_l2_policy_a",
            "tcgen05_l2_policy_b",
        )
        swapped = [
            seed.config
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_swap_ab") is True
        ]
        assert swapped
        for seed in swapped:
            # the stream of a swapped tile is its A; its B is the one row
            assert seed.get("tcgen05_l2_policy_a") == "evict_first"
            assert seed.get("tcgen05_l2_policy_b", "none") == "none"
            unswapped = {**seed, "tcgen05_swap_ab": False}
            repair._fix_single_row_policy_a_search_config(state, unswapped)
            assert unswapped["tcgen05_l2_policy_a"] == "none"
            repair._fix_single_row_policy_a_search_config(state, seed)
            assert seed["tcgen05_l2_policy_a"] == "evict_first"
    fields = bound.config_spec._flat_fields()
    assert FAMILY in fields
    assert "tcgen05_l2_policy_b" in fields and "tcgen05_l2_policy_a" in fields
    # a config that names A's policy runs A's packets plain
    hinted = _strict(
        bound,
        _warp_config(
            [16, 32, 128],
            2,
            **{
                STAGES: 12,
                "tcgen05_l2_policy_a": "evict_last",
                "tcgen05_l2_policy_b": "evict_first",
            },
        ),
    )
    assert hinted["tcgen05_l2_policy_a"] == "none"
    assert hinted["tcgen05_l2_policy_b"] == "evict_first"
    # and no seed names it: B is the stream of a one-row tile, A not
    row = bound.config_spec._cute_tcgen05_config
    with bound.env:
        for tile in (hinted, {**hinted, "block_sizes": [16, 4096, 128]}):
            assert seeds.streamed_operand_l2_policies(row, tile) == {
                "tcgen05_l2_policy_b": "evict_first"
            }
    with eight.env:
        state = eight.config_spec._cute_tcgen05_config
        assert not state.single_row_gemm and state.tcgen05_family_admitted
    # the 16-row tiles of the 8-row GEMM
    tiles = family_tiles(bound)
    assert tiles and tiles == family_tiles(eight)
    # The promoted default is the family's widest tile, two warps over a K
    # ring (bf16 1x4096x4096 on GB300 at autotune-off: 9.5 us, against 17.2
    # for the tcgen05 family's zero-filled tile, which stays the spec's own
    # default).
    default = bound.config_spec.default_config()
    assert default.config[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
    assert default.config["block_sizes"][:2] == [16, 32]
    assert default.config[WARPS] == 2
    assert f"{RT}.mma_bf16(" in bound.to_code(default)
    own = bound.config_spec.flat_config(lambda fragment: fragment.default())
    assert own.config[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    assert own.config["block_sizes"][0] == 64
    assert RT not in bound.to_code(own)
    source = _source(bound, _warp_config([16, 32, 128], 2, **{STAGES: 12}))
    kernel = _kernel_body(source)
    # one M tile of 128 N tiles, one row inside M
    assert "wm_pm = wm_pid // 128 % 1" in kernel
    assert _plan(source)["total_tiles"] == 128
    assert "wm_pin = wm_m0 + wm_prow < 1" in kernel
    assert "wm_sel_0_0 = wm_row + 0 < 1" in kernel
    # A provided config that does not name the family is the tcgen05
    # family's, as for every GEMM both families run.
    for unnamed in ({}, {FAMILY: "tcgen05"}):
        provided = helion.Config(block_sizes=[64, 64, 64], **unnamed)
        assert _strict(bound, provided)[FAMILY] == "tcgen05"
        assert RT not in _source(bound, provided)
    # A one-row GEMM the family does not admit keeps the tcgen05 family's
    # plan without it: an N that is not whole 8-column atoms, a K that is
    # not whole mma steps.
    for shape in ((1, 4100, 4096), (1, 4096, 4104)):
        other = _bind_gemm(shape, torch.bfloat16)
        with other.env:
            state = other.config_spec._cute_tcgen05_config
            assert state.search_enabled and state.tcgen05_family_admitted
            assert not state.single_row_gemm and not state.warp_mma_admitted
    # Two rows are the tcgen05 family's as before.
    two = _bind_gemm((2, 4096, 4096), torch.bfloat16)
    with two.env:
        state = two.config_spec._cute_tcgen05_config
        assert state.search_enabled and state.tcgen05_family_admitted


def _fixed_one_row_tile_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[1, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _fixed_n_tile_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 32]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _fixed_k_tile_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=64):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _registered_n_range_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    block_n = hl.register_block_size(128, 128)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _registered_k_range_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    block_k = hl.register_block_size(8192, 8192)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _registered_m_range_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    block_m = hl.register_block_size(32, 64)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _two_k_loops_gemm(
    a: torch.Tensor, b: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.shape
    _, n = b.shape
    k2 = a2.shape[1]
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    out2 = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        acc2 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k2 in hl.tile(k2):
            acc2 = torch.addmm(acc2, a2[tile_m, tile_k2], b2[tile_k2, tile_n])
        out2[tile_m, tile_n] = acc2.to(out.dtype)
    return out, out2


def _bf16(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16, device=CPU_DEVICE)


def _a_tensor_and_a_view_of_it() -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty((1, 256), dtype=torch.float32, device=CPU_DEVICE)
    return first, first.view_as(first)


def _a_tensor_and_its_first_element() -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty((1, 256), dtype=torch.float32, device=CPU_DEVICE)
    return first, first[0, 0]


# One kernel per condition of ``warp_mma_sole_family_reason``.
@pytest.mark.parametrize(
    ("kernel_fn", "args"),
    [
        # a store in the root beside the GEMM's own
        (
            _extra_root_store_after,
            lambda: (_bf16(1, 256), _bf16(256, 256), _bf16(1, 256)),
        ),
        # a second matmul (its K of 255 is not whole mma steps)
        (
            _two_k_loops_gemm,
            lambda: (_bf16(1, 256), _bf16(256, 256), _bf16(1, 255), _bf16(255, 256)),
        ),
        # an A two bytes past its allocation, too small to be staged
        (_ordinary_gemm, lambda: (_bf16(257)[1:].view(1, 256), _bf16(256, 256))),
        # an M tile the program fixes: no config can give it the family's rows
        (_fixed_one_row_tile_gemm, lambda: (_bf16(1, 256), _bf16(256, 256))),
        # a fixed N tile, even of a width the family runs, and a fixed K
        # chunk: the family reads its tile from the config's block sizes
        (_fixed_n_tile_gemm, lambda: (_bf16(1, 256), _bf16(256, 256))),
        (_fixed_k_tile_gemm, lambda: (_bf16(1, 256), _bf16(256, 256))),
        # a tile the config sizes within a range the program registers,
        # which every config is normalized into: an N range above the
        # family's widest tile, a K range whose one chunk no tile can stage
        # (16x8 over K = 8192 is 384 KiB of shared memory), an M range above
        # the family's seeds for one row
        (_registered_n_range_gemm, lambda: (_bf16(1, 256), _bf16(256, 256))),
        (_registered_k_range_gemm, lambda: (_bf16(1, 8192), _bf16(8192, 256))),
        (_registered_m_range_gemm, lambda: (_bf16(1, 256), _bf16(256, 256))),
        # stores the family's body cannot render: one with ``extra_mask``,
        # an aux load behind a store into what it reads (the family wrote
        # the masked-off elements, and added what the first store's
        # destination held at entry), and a rank-0 load of what a store
        # writes (below)
        (
            _masked_store_gemm,
            lambda: (
                _bf16(1, 256),
                _bf16(256, 256),
                torch.empty((1, 256), dtype=torch.bool, device=CPU_DEVICE),
                _bf16(1, 256),
            ),
        ),
        (
            _store_then_add_gemm,
            lambda: (_bf16(1, 256), _bf16(256, 256), *_a_tensor_and_a_view_of_it()),
        ),
        # a rank-0 load of an element of a store's destination
        (
            _scalar_then_store_gemm,
            lambda: (
                _bf16(1, 256),
                _bf16(256, 256),
                *_a_tensor_and_its_first_element(),
            ),
        ),
    ],
    ids=[
        "root_store",
        "two_matmuls",
        "misaligned_base",
        "fixed_m_tile",
        "fixed_n_tile",
        "fixed_k_tile",
        "registered_n_range",
        "registered_k_range",
        "registered_m_range",
        "masked_store",
        "aux_load_behind_a_store",
        "rank0_load_of_a_store",
    ],
)
def test_a_one_row_gemm_the_family_cannot_run_is_not_offered_it(
    kernel_fn: object, args: Callable[[], tuple[torch.Tensor, ...]]
) -> None:
    # The family is offered for one row only where it is sure of a config
    # that runs the kernel (each of these failed to bind, or had no config
    # of the family that compiled, while it was offered on the shape
    # alone). A kernel the family declines keeps the plan it has without
    # it: the tcgen05 family's zero-filled tile, or no plan.
    bound = _bind(kernel_fn, *args())
    with bound.env:
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert not state.single_row_gemm and not state.warp_mma_admitted
        assert FAMILY not in spec._flat_fields()
        default = spec.default_config()
    assert RT not in bound.to_code(default)


def test_one_row_whose_columns_fill_the_machine_keeps_the_tcgen05_family() -> None:
    # (The family's tile would be its default, too, and was slower for some.)
    bound = _bind(_ordinary_gemm, _bf16(1, 16), _bf16(16, 65536))
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert not state.single_row_gemm and not state.warp_mma_admitted
        default = bound.config_spec.default_config()
    assert RT not in bound.to_code(default)


@pytest.mark.parametrize("default_from", ["heuristic", "no_heuristics", "other_target"])
def test_a_one_row_gemm_has_family_seeds_beside_the_tcgen05_default(
    default_from: str,
) -> None:
    # The family is offered for one row beside the tcgen05 family's
    # zero-filled tile: it has seeds that render it, and the promoted
    # default is the family's. Where the promotion does not run (heuristics
    # disabled, a device that is no promotion target) the default is the
    # spec's own, the tcgen05 family's tile.
    settings: dict[str, object] = {}
    if default_from == "no_heuristics":
        settings["disable_autotuner_heuristics"] = True
    targets = () if default_from == "other_target" else None
    with contextlib.ExitStack() as stack:
        if targets is not None:
            stack.enter_context(
                patch.object(
                    CuteTcgen05DefaultTileHeuristic, "PROMOTE_TARGETS", targets
                )
            )
        # (the smallest planned shape, an N that is ragged in 16-column
        # tiles, and the sweep's cell)
        for shape in ((1, 256, 128), (1, 1000, 1024), (1, 4096, 4096)):
            m, n, k = shape
            bound = _bind(_ordinary_gemm, _bf16(m, k), _bf16(k, n), **settings)
            with bound.env:
                state = bound.config_spec._cute_tcgen05_config
                assert state.single_row_gemm, shape
                family_seeds = seeds._warp_mma_seed_configs(state)
                assert family_seeds, shape
                default = bound.config_spec.default_config()
            if default_from == "heuristic":
                assert default.config[FAMILY] == family.MATMUL_FAMILY_WARP_MMA, shape
                assert f"{RT}.mma_bf16(" in bound.to_code(default), shape
            else:
                assert default.config.get(FAMILY, "tcgen05") == "tcgen05", shape
                assert RT not in bound.to_code(default), shape
            assert f"{RT}.mma_bf16(" in _source(bound, family_seeds[0]), shape


@pytest.mark.parametrize("held", ["bundle", "owner"])
@pytest.mark.parametrize("shape", [(1, 256, 128), (8, 4096, 4096), (65536, 16, 16)])
def test_an_unversioned_aot_bundle_keeps_the_family_to_whole_m_tiles(
    shape: tuple[int, int, int], held: str, tmp_path: Path
) -> None:
    # The family's module imports its runtime helpers, which the standalone
    # export of an unversioned AOT bundle does not take, and a GEMM of one
    # row, of a ragged M or of few columns and many rows ran the tcgen05
    # family's code before the family took those. A binding whose code such a
    # bundle may hold keeps the family to the whole M tiles it had: one made
    # for the bundle is planned so, and one that a cache takes afterwards
    # refuses the family's configs and repairs its default.
    m, n, k = shape
    one_row = m == 1
    args = (_bf16(m, k), _bf16(k, n))
    free = _bind(_ordinary_gemm, *args)
    with free.env:
        state = free.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not facts._warp_mma_whole_m(state)
        seed = seeds._warp_mma_seed_configs(state)[0]
        promoted = free.config_spec.default_config()
    assert (promoted.config.get(FAMILY) == family.MATMUL_FAMILY_WARP_MMA) == one_row
    # (the export's refusal that the rule keeps a bundle from)
    keys = [_standalone_call_key(args)]
    with pytest.raises(
        ValueError, match="unsupported Helion import.*_warp_mma_runtime"
    ):
        generate_standalone_file(
            "_ordinary_gemm", [free.to_code(seed)], "", tmp_path, dispatch_keys=keys
        )
    if held == "bundle":
        bound = _bind(_ordinary_gemm, *args, autotune_cache="AOTAutotuneCache")
        assert bound.config_spec.unversioned_aot_bundle
    else:
        bound = _bind(_ordinary_gemm, *args)
        bound.config_spec.unversioned_aot_owner = True
    spec = bound.config_spec
    assert spec.unversioned_aot_code
    with bound.env:
        state = spec._cute_tcgen05_config
        assert state.tcgen05_family_admitted and facts._warp_mma_whole_m(state)
        # (planned without the family's partial tile, or bound with it)
        assert state.warp_mma_admitted == (held == "owner")
        assert not seeds._warp_mma_seed_configs(state)
        default = spec.default_config()
    assert default.config.get(FAMILY, "tcgen05") == "tcgen05"
    with pytest.raises(InvalidConfig, match="not admitted"):
        _strict(bound, seed)
    assert _repaired(bound, seed).get(FAMILY, "tcgen05") == "tcgen05"
    if one_row:
        exported = generate_standalone_file(
            "_ordinary_gemm",
            [bound.to_code(default)],
            "",
            tmp_path,
            dispatch_keys=keys,
        )
        assert RT not in exported.read_text()


@pytest.mark.parametrize("held", ["bundle", "owner"])
def test_an_unversioned_aot_bundle_keeps_the_whole_tiles_of_the_family(
    held: str,
) -> None:
    # Whole M tiles, and a GEMM whose only family this is (a cast operand),
    # stay as they were in such a binding: the family's seeds of one warp
    # an atom and its default normalize there, as they do in a binding
    # that no bundle holds. (The K split goes with the partial tile: a
    # cast operand has neither anywhere.)
    example = import_example("bf16xint16_gemm")
    cast_args = (
        torch.empty((128, 256), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 128), dtype=torch.int16, device=CPU_DEVICE),
    )
    for fn, args in (
        (_ordinary_gemm, (_bf16(16, 4096), _bf16(4096, 4096))),
        (example._bf16xint16_gemm.fn, cast_args),
    ):
        settings: dict[str, object] = {}
        if held == "bundle":
            settings["autotune_cache"] = "AOTAutotuneCache"
        bound = _bind(fn, *args, **settings)
        free = _bind(fn, *args)
        if held == "owner":
            bound.config_spec.unversioned_aot_owner = True
        assert bound.config_spec.unversioned_aot_code
        with free.env:
            expected = [
                dict(seed.config)
                for seed in seeds._warp_mma_seed_configs(
                    free.config_spec._cute_tcgen05_config
                )
                if K_SPLIT not in seed.config
            ]
        with bound.env:
            state = bound.config_spec._cute_tcgen05_config
            assert state.warp_mma_admitted
            family_seeds = seeds._warp_mma_seed_configs(state)
            default = bound.config_spec.default_config()
        assert expected and [dict(seed.config) for seed in family_seeds] == expected
        for seed in family_seeds:
            assert _strict(bound, seed)[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
        # (the default; a binding made for the bundle has no field for the
        # K split, which is off in it)
        free_default = dict(free.config_spec.default_config().config)
        if held == "bundle":
            assert K_SPLIT not in default.config
            assert free_default.pop(K_SPLIT, 1) == 1
        assert dict(default.config) == free_default


def test_a_cache_that_takes_a_binding_leaves_the_k_split_where_its_search_laid_it() -> (
    None
):
    # An AOT cache without a structural policy takes the binding after its
    # search was built, and that search has laid its fields out: the K
    # split stays a field of it, the search decodes its points, and a point
    # with a split comes back with one warp an atom.
    args = (_bf16(16, 4096), _bf16(4096, 4096))
    bound = _bind(_ordinary_gemm, *args, cute_structural_policy=None)
    spec = bound.config_spec
    with bound.env:
        split = next(
            seed
            for seed in seeds._warp_mma_seed_configs(spec._cute_tcgen05_config)
            if seed.config.get(K_SPLIT, 1) == 2
        )
    search = LFBOTreeSearch(bound, args)
    generation = search.config_gen
    flat_default = generation.default_flat()
    flat_split = generation.flatten(spec.normalized_config(split))
    assert generation.unflatten(flat_split).config[K_SPLIT] == 2
    # (the hold of the cache's constructor, which asks for a device)
    cache = object.__new__(AOTAutotuneCache)
    cache.kernel = bound
    cache._hold_to_exported_code(bound)
    assert spec.unversioned_aot_owner and not spec.unversioned_aot_bundle
    assert K_SPLIT in spec._flat_fields()
    assert generation.unflatten(flat_default).config[K_SPLIT] == 1
    repaired = generation.unflatten(flat_split).config
    assert repaired[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
    assert repaired[K_SPLIT] == 1
    assert repaired["block_sizes"] == split.config["block_sizes"]
    with pytest.raises(InvalidConfig, match="run one warp an atom"):
        _strict(bound, split)


def test_a_one_row_gemm_whose_host_code_may_change_a_tensor_is_not_offered_the_family() -> (
    None
):
    # One row runs as a partial tile, which the family takes only where the
    # host code is proven to change no tensor in place
    # (``test_a_partial_m_tile_needs_host_code_that_changes_no_tensor_in_place``).
    # Such a kernel keeps the plan it has without the family, default
    # included.
    bound = _bind_relaid_operand_gemm(1, 4096, 4096)
    with bound.env:
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert not state.host_layouts_bound
        assert not state.single_row_gemm and not state.warp_mma_admitted
        assert FAMILY not in spec._flat_fields()
        default = spec.default_config()
    assert RT not in bound.to_code(default)


def test_a_one_row_gemm_under_forced_persistence_is_not_offered_the_family() -> None:
    # The family runs the flat grid alone, and ``autotune_force_persistent``
    # takes that pid type away: the family is not offered (planned for the
    # family alone, the kernel was left without a pid type, and its binding
    # failed), and the kernel keeps the persistent lowering it has.
    bound = _bind(
        _ordinary_gemm, _bf16(1, 256), _bf16(256, 256), autotune_force_persistent=True
    )
    with bound.env:
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert not state.single_row_gemm and not state.warp_mma_admitted
        assert set(spec.allowed_pid_types) == {
            "persistent_blocked",
            "persistent_interleaved",
        }
        default = spec.default_config()
    assert RT not in bound.to_code(default)


@pytest.mark.parametrize("impl", ["universal", "tcgen05"])
def test_a_forced_mma_implementation_keeps_one_row_off_the_family(impl: str) -> None:
    # ``HELION_CUTE_MMA_IMPL`` names the MMA implementation to use, and
    # ``tcgen05`` is such a name too (``cute_mma._choose_mma_impl`` takes it
    # where it fits the tile and the universal MMA where it does not). The
    # register-MMA family is neither: it is offered for one row under
    # "auto" alone.
    shape = (1, 256, 256)
    with patch.dict("os.environ", {"HELION_CUTE_MMA_IMPL": impl}):
        forced = _bind_gemm(shape, torch.bfloat16)
    with forced.env:
        state = forced.config_spec._cute_tcgen05_config
        assert not state.single_row_gemm and not state.warp_mma_admitted
    with patch.dict("os.environ", {"HELION_CUTE_MMA_IMPL": "auto"}):
        planned = _bind_gemm(shape, torch.bfloat16)
    with planned.env:
        assert planned.config_spec._cute_tcgen05_config.single_row_gemm


def test_a_ragged_m_needs_a_k_contiguous_a_read_as_loaded() -> None:
    # An M-contiguous A's packets hold eight rows each, a cast operand is
    # loaded in whole tiles, and the grouped row union and a kernel whose
    # host code may change a tensor in place run whole tiles: they keep M
    # in whole 16-row atoms.
    common = {
        "static_n": 128,
        "static_k": 32,
        "leading": 1,
        "dtype": torch.bfloat16,
        "rhs_major": "row",
        "num_sms": 148,
        "rhs_strides": (128, 1),
    }
    reason = (
        "M must be a multiple of 16 (only a K-contiguous A read as loaded, "
        "in a kernel whose host code is proven to change no tensor in place, "
        "runs a partial 16-row atom)"
    )
    for m in (1, 8, 65):
        assert (
            family.warp_mma_admission_reason(
                static_m=m, lhs_major="row", lhs_strides=(32, 1), **common
            )
            is None
        )
        assert (
            family.warp_mma_admission_reason(
                static_m=m, lhs_major="col", lhs_strides=(1, 72), **common
            )
            == reason
        )
        for whole in ({"whole_k": True}, {"whole_m": True}):
            assert (
                family.warp_mma_admission_reason(
                    static_m=m, lhs_major="row", lhs_strides=(32, 1), **whole, **common
                )
                == reason
            )
    assert (
        family.warp_mma_admission_reason(
            static_m=64,
            lhs_major="row",
            lhs_strides=(32, 1),
            **dict(common, static_n=60),
        )
        == "N must be a multiple of 8"
    )
    assert family.warp_mma_m_tiles(65, 32) == 3
    assert family.warp_mma_m_tiles(8, 16) == 1
    assert family.warp_mma_m_tiles(64, 32) == 2
    # Whole atoms are not whole tiles: an M-contiguous A of 80 rows runs
    # 64-row tiles, a whole one and one of a single atom, whose 16-byte
    # packets (eight rows of M each) are issued inside M and left out past
    # it. 72 rows end on a packet and halfway through a 16-row atom, and
    # are not admitted.
    eighty = _bind_gemm_m_major_a((80, 128, 64), torch.bfloat16)
    with eighty.env:
        assert eighty.config_spec._cute_tcgen05_config.warp_mma_admitted
    with _bind_gemm_m_major_a((72, 128, 64), torch.bfloat16).env as env:
        assert not env.config_spec._cute_tcgen05_config.warp_mma_admitted
    source = _source(eighty, _warp_config([64, 16, 64], 4))
    kernel = _kernel_body(source)
    assert "wm_pm = wm_pid // 8 % 2" in kernel
    assert _plan(source)["total_tiles"] == 16
    assert f"{RT}.ldmatrix_x4_trans(" in kernel
    # 64 K rows x 8 packets over 128 threads: four predicated issues
    assert kernel.count("wm_pin = wm_m0 + wm_pch * 8 < 80") == 4
    assert "wm_sel_0_0 = wm_row + 0 < 80" in kernel


def test_a_partial_m_tile_clamps_its_per_row_aux_reads() -> None:
    # An aux operand read per row (a residual tile here) is read at the
    # tile's rows inside M: a lane's rows past M read the last row (its value
    # is not stored).
    args = (
        torch.empty((72, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((64, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((72, 64), dtype=torch.bfloat16, device=CPU_DEVICE),
    )
    bound = _bind(_inplace_residual, *args)
    kernel = _kernel_body(_source(bound, _warp_config([32, 32, 64], 4)))
    assert "wm_rc_0_0 = min(wm_row + 0, cutlass.Int32(71))" in kernel
    assert "wm_rc_0_1 = min(wm_row + 8, cutlass.Int32(71))" in kernel
    assert "cutlass.Int64(wm_rc_0_0) * 128" in kernel  # 64 bf16 a row
    assert "cutlass.Int64(wm_rc_0_1) * 128" in kernel
    assert "wm_sel_0_0 = wm_row + 0 < 72" in kernel


def test_a_k_range_above_k_leaves_a_partial_tile_its_chunk_and_no_seed() -> None:
    # The K tile of an 8-column K-contiguous 16-bit B starts at 64 bytes
    # (``search_plan``'s ``narrow_k_major_b``: the tcgen05 tile's TMA rows,
    # zero-filled past K), so at K = 16 the K block's search range is
    # [32, 32].  The family reads no zero fill: it refuses that block, the
    # repair returns it to the whole K, and a search decodes the family's
    # point to that chunk.  The seeds take a K chunk of the range
    # (``seeds._warp_mma_seed_bk``), so such a GEMM has none of the
    # family's, on a partial M tile as on whole ones: a search has the
    # family by its draws.  At K = 48 the range starts at the mma step.
    bound = _bind_gemm_k_major_b((65, 8, 16), torch.bfloat16)
    assert _fragment_low(bound, 2) == 32
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted
        assert seeds._warp_mma_seed_configs(state) == []
    with pytest.raises(InvalidConfig, match="block_k 32 .* no larger than K=16"):
        _strict(bound, _warp_config([16, 8, 32], 1))
    repaired = _repaired(bound, _warp_config([16, 8, 32], 1))
    assert repaired[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
    assert repaired["block_sizes"] == [16, 8, 16]
    config = helion.Config(**repaired)
    assert _strict(bound, config) == repaired
    plan = _plan(_source(bound, config))
    # five M tiles (four whole ones and one row) of the whole K
    assert (plan["bk"], plan["total_tiles"]) == (16, 5)
    generation = bound.config_spec.create_config_generation()
    decoded = generation.unflatten(generation.flatten(config)).config
    assert decoded[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
    assert decoded["block_sizes"] == [16, 8, 16]
    longer = _bind_gemm_k_major_b((65, 8, 48), torch.bfloat16)
    assert _fragment_low(longer, 2) == 16
    with longer.env:
        tiles = sorted(
            tuple(seed.config["block_sizes"])
            for seed in seeds._warp_mma_seed_configs(
                longer.config_spec._cute_tcgen05_config
            )
        )
    assert tiles == [(16, 8, 16), (64, 8, 16)], tiles


def _n_bounded_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``_ordinary_gemm`` with N tiles the kernel bounds at 32 columns: no
    swapped one-CTA tile (64 or 128 of the swapped rows) fits them."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    block_n = hl.register_block_size(8, 32)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _k_bounded_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``_ordinary_gemm`` with K blocks the kernel fixes at 64: the swapped
    tile of the plain default is 128 deep."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    block_k = hl.register_block_size(64, 64)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _k_tile_bounded_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``_ordinary_gemm`` with K blocks the kernel bounds at 64 to 128, which
    hold the swapped tile of the plain default."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    block_k = hl.register_block_size(64, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _gemm_then_row_sums(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_ordinary_gemm`` and, behind a barrier, a phase of its own launch."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    sums = torch.empty([m], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
    hl.barrier()
    for tile_r in hl.tile(m):
        sums[tile_r] = out[tile_r, :].to(torch.float32).sum(-1)
    return out, sums


def test_a_gemm_kept_plain_has_the_swapped_tile_as_its_default() -> None:
    # The autotune-off default of a short-M GEMM over K-contiguous weights
    # that stays plain beyond the family's latency-bound regime: the swapped
    # one-CTA tile as a config's ``tcgen05_swap_ab``, the first of the
    # swapped seeds, where a bind-time swap gave it that view's default.
    # The last shape is a small grid (64 CTAs) whose K loop of 16 k-blocks
    # is too short for the bind-time swap's default to split: it stays
    # plain too, on a ring of the K loop's eight 128-deep blocks where the
    # seed's holds nine.  (Its tile of 8 rows is ``cute_product_tile``'s, on
    # 128 CTAs: 3.1 us, as with 16.  All 32 rows of 8192 columns by a K of 4096
    # in one tile, on as many CTAs, take 12.5 us, and 13.9 with 16.)
    for shape, tile, ring in (
        ((16, 4096, 4096), [8, 64, 128], None),
        ((32, 4096, 4096), [16, 64, 128], None),
        ((32, 2048, 1024), [8, 64, 128], 8),
    ):
        bound = _bind_gemm_k_major_b(shape, torch.bfloat16)
        with bound.env:
            state = bound.config_spec._cute_tcgen05_config
            assert state.swap_ab_default_preferred and not state.swap_ab, shape
            first = seeds._dense_swap_ab_seed_configs(state)[0]
        default = bound.config_spec.default_config().config
        assert default["block_sizes"] == tile, shape
        assert default["tcgen05_swap_ab"] is True
        assert default["pid_type"] == "persistent_interleaved"
        assert default["tcgen05_split_k"] == 1
        assert default[FAMILY] == family.MATMUL_FAMILY_TCGEN05
        expected = dict(first.config) | {"block_sizes": tile}
        if ring is not None:
            assert expected["tcgen05_ab_stages"] == 9 and shape[2] // tile[2] == ring
            expected["tcgen05_ab_stages"] = ring
        for key, value in expected.items():
            assert default[key] == value, (shape, key)


@without_product_tile_default()
def test_a_gemm_without_the_swapped_tile_binds_swapped() -> None:
    # The swapped seeds are built once the surface is registered, behind
    # gates of their own.  A GEMM that would have none stays with the
    # bind-time swap, as on origin/main, and is not left plain on the
    # zero-filled base tile: block sizes whose registered bounds do not hold
    # the first seed's tile, and a root beside a phase of its own launch
    # (no config-level swap there).  Bounds that hold the tile keep the GEMM
    # plain, with that tile as its default.  A GEMM whose K loop is long
    # enough for the split-K default (64 k-blocks) and whose swapped tile's
    # grid is too small for a persistent one-CTA default
    # (``TCGEN05_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION`` of the 148 SMs: 32
    # CTAs, 16 and 32) binds swapped as well: the bind-time swap's default
    # splits K 16 ways, which a config-level swap cannot, and it stays that
    # default.  The bound is of the SM count the planner reads (the seam the
    # CPU targets patch): the 128 CTAs of 16x4096x4096 fill half of 148 SMs
    # and not half of 300.
    for small, tile in (
        ((16, 1024, 4096), [16, 64, 64]),
        ((32, 512, 4096), [32, 64, 64]),
        ((32, 1024, 4096), [32, 64, 64]),
    ):
        bound = _bind_gemm_k_major_b(small, torch.bfloat16)
        with bound.env:
            state = bound.config_spec._cute_tcgen05_config
            assert state.swap_ab and not state.swap_ab_default_preferred, small
            assert not state.warp_mma_admitted
        default = bound.config_spec.default_config().config
        assert default["block_sizes"] == tile, small
        assert default["pid_type"] == "flat"
        assert default["tcgen05_split_k"] == 16
        assert "tcgen05_swap_ab" not in default
    shape = (16, 4096, 4096)
    with patch.object(search_plan, "_cuda_num_sms_or_zero", return_value=300):
        wide = _bind_gemm_k_major_b(shape, torch.bfloat16)
    with wide.env:
        state = wide.config_spec._cute_tcgen05_config
        assert state.swap_ab and not state.swap_ab_default_preferred
    for kernel_fn in (_n_bounded_gemm, _k_bounded_gemm, _gemm_then_row_sums):
        bound = _bind_gemm_k_major_b(shape, torch.bfloat16, kernel_fn)
        with bound.env:
            state = bound.config_spec._cute_tcgen05_config
            assert state.swap_ab, kernel_fn.__name__
            assert not state.swap_ab_default_preferred
            assert not state.warp_mma_admitted
    held = _bind_gemm_k_major_b(shape, torch.bfloat16, _k_tile_bounded_gemm)
    with held.env:
        state = held.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.swap_ab
        assert state.swap_ab_default_preferred
        first = seeds._dense_swap_ab_seed_configs(state)[0]
    default = held.config_spec.default_config().config
    assert default["tcgen05_swap_ab"] is True
    assert default["block_sizes"] == first.config["block_sizes"]
    # (the registered K block comes first in the kernel's block sizes)
    assert default["block_sizes"] == [128, 8, 64]


def test_a_batch_whose_extent_is_not_static_is_not_admitted() -> None:
    # The family launches a CTA per tile of every batch element and its
    # detector declines a batch extent that is not static. The search plan
    # counts such a batch as one element, which the short-M rule and the
    # multiply-add bound would both admit: seeds that fail at codegen.
    static_extent = search_plan._static_problem_extent

    def dynamic_batch(env: object, value: object) -> int | None:
        extent = static_extent(env, value)
        return None if extent == 4 else extent

    with bind_bmm((4, 64, 128, 128), torch.float16).env as env:
        assert env.config_spec._cute_tcgen05_config.warp_mma_admitted
    with patch.object(search_plan, "_static_problem_extent", dynamic_batch):
        bound = bind_bmm((4, 64, 128, 128), torch.float16)
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.search_enabled and state.matmul_leading_work_multiplier == 1
        assert not state.warp_mma_admitted
        assert seeds._warp_mma_seed_configs(state) == []


def test_the_seed_rings_count_a_batchs_tiles_as_resident_ctas() -> None:
    # A batched GEMM launches a CTA per tile of every batch element
    # (``CuteWarpMmaGemmMatch.total_tiles``), and the seed planner asks
    # whether that grid stays resident before it stages the whole K: bmm
    # (4, 64, 128, 1024) on 64x8 tiles is 64 CTAs of 144 KiB, one to an SM.
    # On a device of 32 SMs a count without the batch (16) called them
    # resident and seeded the whole K, which runs in waves.
    bound = bind_bmm((4, 64, 128, 1024), torch.float16)
    tile = {"m": 64, "n": 128, "k": 1024, "bm": 64, "bn": 8, "warps": 4}
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted
        assert state.matmul_leading_work_multiplier == 4
        whole = seeds._warp_mma_seed_rings(state, **tile, bk=128, dtype=torch.float16)
        with patch.object(state, "device_sm_count", 32):
            waves = seeds._warp_mma_seed_rings(
                state, **tile, bk=128, dtype=torch.float16
            )
        with patch.object(state, "device_sm_count", 64):
            fits = seeds._warp_mma_seed_rings(
                state, **tile, bk=128, dtype=torch.float16
            )
    assert whole == fits == [(128, 0)]
    assert waves and all(stages > 0 for _chunk, stages in waves), waves


def test_ring_kernel_refills_the_slot_behind_each_wait() -> None:
    # K = 1024 in chunks of 128 on a ring of four: four chunks at entry, the
    # fifth to eighth behind the waits of iterations 1 to 4, each into the
    # slot the chunk before that iteration's left.
    bound = _bind_gemm_k_major_b((16, 128, 1024), torch.bfloat16)
    whole = _source(bound, _warp_config([16, 32, 128], 2))
    ring = _source(bound, _warp_config([16, 32, 128], 2, **{STAGES: 4}))
    chunk = (16 + 32) * 128 * 2
    assert f"alloc_smem(cutlass.Uint8, {8 * chunk}, alignment=128)" in whole
    assert f"alloc_smem(cutlass.Uint8, {4 * chunk}, alignment=128)" in ring
    assert "wm_s_b = wm_s_a + 16384" in ring

    def waits(source: str) -> list[int]:
        return [
            int(value) for value in re.findall(r"cp_async_wait_group\((\d+)\)", source)
        ]

    assert waits(whole) == [7, 6, 5, 4, 3, 2, 1, 0]
    assert waits(ring) == [3, 2, 2, 2, 2, 2, 1, 0]
    for source in (whole, ring):
        assert source.count("cute.arch.cp_async_commit_group()") == 8
        assert source.count(f"{RT}.mma_bf16(") == 8 * 8 * 2
    body = ring[ring.index("cp_async_wait_group(3)") :]
    lines = body.splitlines()
    # behind the second wait: its barrier, then chunk 4 (K offset 4 * 128
    # elements) into slot 0 of both operands
    second = next(i for i, line in enumerate(lines) if "cp_async_wait_group(2)" in line)
    assert lines[second + 1].strip() == "cute.arch.barrier()"
    commit = next(
        i
        for i in range(second, len(lines))
        if lines[i].strip() == "cute.arch.cp_async_commit_group()"
    )
    refill = "\n".join(lines[second + 2 : commit])
    assert f"{RT}.cp_async_16(wm_s_a + 0 + " in refill and "Int64(1024 + " in refill
    assert f"{RT}.cp_async_16(wm_s_b + 0 + " in refill
    # the reads of iteration 4 are of slot 0 again
    fifth = [i for i, line in enumerate(lines) if "cp_async_wait_group(2)" in line][3]
    reads = "\n".join(lines[fifth:])
    assert f"{RT}.ldmatrix_x4(wm_s_a + 0 + " in reads


def test_ring_configs_are_normalized_and_repaired() -> None:
    bound = _bind_gemm_k_major_b((16, 128, 1024), torch.bfloat16)
    # A ring as long as the K loop is the whole-K kernel: one identity.
    assert _strict(bound, _warp_config([16, 32, 128], 2, **{STAGES: 8}))[STAGES] == 0
    assert _strict(bound, _warp_config([16, 32, 128], 2, **{STAGES: 4}))[STAGES] == 4
    with pytest.raises(InvalidConfig, match="must be one of"):
        _strict(bound, _warp_config([16, 32, 128], 2, **{STAGES: 5}))
    assert _repaired(bound, _warp_config([16, 32, 128], 2, **{STAGES: 5}))[STAGES] == 0
    # The tcgen05 family ignores the ring.
    tcgen05 = _repaired(bound, helion.Config(block_sizes=[64, 64, 128], **{STAGES: 4}))
    assert tcgen05[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    assert tcgen05[STAGES] == family.WARP_MMA_DEFAULT_STAGES
    long = _bind_gemm_k_major_b((16, 4096, 4096), torch.bfloat16)
    with pytest.raises(InvalidConfig, match="over K=4096"):
        _strict(long, _warp_config([16, 32, 128], 2))
    with pytest.raises(InvalidConfig, match="in a ring of 16 K chunks of 128"):
        _strict(long, _warp_config([16, 64, 128], 2, **{STAGES: 16}))
    # The repair keeps the tile on the deepest ring that fits.
    assert _repaired(long, _warp_config([16, 32, 128], 2))[STAGES] == 16
    assert _repaired(long, _warp_config([16, 64, 128], 2, **{STAGES: 16}))[STAGES] == 8


def test_k_split_warps_share_each_atoms_steps_and_sum_in_shared_memory() -> None:
    # K = 1024 in chunks of 128 on a ring of four, 16x32 tiles on two warps
    # (two atoms a warp): two K-split warps an atom are four warps a CTA.
    bound = _bind_gemm_k_major_b((16, 128, 1024), torch.bfloat16)
    ring = {STAGES: 4}
    plain = _source(bound, _warp_config([16, 32, 128], 2, **ring))
    assert plain == _source(
        bound, _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: 1})
    )
    split = _source(bound, _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: 2}))
    assert "wm_ks" not in plain and "wm_s_r" not in plain
    assert _plan(plain)["threads"] == 64 and _plan(split)["threads"] == 128
    assert _plan(split)["warps"] == 2
    assert "block=(128, 1, 1)" in split
    # the exchange slots sit behind the ring: 16 B per thread and atom
    chunk = (16 + 32) * 128 * 2
    assert (
        f"alloc_smem(cutlass.Uint8, {4 * chunk + 128 * 2 * 16}, alignment=128)" in split
    )
    assert f"wm_s_r = wm_s_a + {4 * chunk}" in split
    # warp w is K-split warp w // 2 of tile warp w % 2
    assert "wm_ks = wm_warp // 2" in split
    assert "wm_wni = wm_warp % 2 % 2" in split
    # a chunk's eight steps are dealt round-robin: K-split warp s runs the
    # steps 2 * st + s, half of the MMAs each
    assert plain.count(f"{RT}.mma_bf16(") == 8 * 8 * 2
    assert split.count(f"{RT}.mma_bf16(") == 8 * 4 * 2
    for st in range(4):
        assert f"({4 * st} + 2 * wm_ks + wm_achunk ^" in split
        assert f"({4 * st} + 2 * wm_ks + wm_bchunk ^" in split
    # 128 threads issue a chunk's 256 A packets in two rounds (four before)
    assert plain.count(f"{RT}.cp_async_16(wm_s_a + 0 + ") == 2 * 4
    assert split.count(f"{RT}.cp_async_16(wm_s_a + 0 + ") == 2 * 2
    # the exchange: every thread publishes its accumulators, adds those of
    # the same lane of the other K-split warp, and the first one stores
    body = _kernel_body(split)
    tail = body[body.rindex(f"{RT}.mma_bf16(") :]
    assert tail.count(f"{RT}.sts_v4_f32(wm_s_r + (wm_tidx * 2 + ") == 2
    assert tail.index("sts_v4_f32") < tail.index("cute.arch.barrier()")
    assert "wm_peer_1 = (wm_tidx + 64) % 128" in tail
    assert tail.count(f"{RT}.lds_v4_f32(wm_s_r + (wm_peer_1 * 2 + ") == 2
    assert "wm_acc_0_1_3 = wm_acc_0_1_3 + wm_part_1_0_1_3" in tail
    assert "wm_stores = wm_ks == 0" in tail
    stores = [i for i, line in enumerate(tail.splitlines()) if f"{RT}.stg_" in line]
    assert len(stores) == 4
    assert all(tail.splitlines()[i - 1].strip() == "if wm_stores:" for i in stores)


def test_k_split_of_an_m_major_a_and_an_n_major_b_steps_their_rows() -> None:
    # Operands staged transposed are read row by row of K: the round-robin
    # deal moves the rows, 16 a step.
    bound = _bind_gemm_m_major_a((256, 256, 256), torch.float16)
    split = _source(bound, _warp_config([16, 32, 64], 2, **{K_SPLIT: 2}))
    # 4 chunks x 2 of their 4 steps x 2 atoms a warp
    assert split.count(f"{RT}.mma_f16(") == 4 * 2 * 2
    for st in range(2):
        assert f"({32 * st} + 16 * wm_ks + wm_arow)" in split
        assert f"({32 * st} + 16 * wm_ks + wm_brow)" in split
    assert _plan(split)["threads"] == 128


def test_k_split_on_a_partial_m_tile_stores_the_first_warps_rows_inside_m() -> None:
    bound = _bind_gemm_k_major_b((8, 512, 1024), torch.bfloat16)
    split = _source(bound, _warp_config([16, 16, 64], 1, **{STAGES: 4, K_SPLIT: 2}))
    body = _kernel_body(split)
    assert "wm_stores_0_0_0_0 = wm_stores and wm_sel_0_0" in body
    assert "if wm_stores_0_0_0_0:" in body
    assert "if wm_sel_0_0:" not in body
    # the packets of a tile of 64 threads: A's guarded by its rows inside M
    assert "wm_pin = " in body


def test_k_split_is_validated_and_repaired() -> None:
    bound = _bind_gemm_k_major_b((16, 128, 1024), torch.bfloat16)
    ring = {STAGES: 4}
    for k_split in (1, 2, 4):
        config = _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: k_split})
        assert _strict(bound, config)[K_SPLIT] == k_split
    # an admitted kernel's normalized configs carry the default
    assert _strict(bound, _warp_config([16, 32, 128], 2, **ring))[K_SPLIT] == 1
    with pytest.raises(InvalidConfig, match="must be one of"):
        _strict(bound, _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: 3}))
    assert (
        _repaired(bound, _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: 3}))[
            K_SPLIT
        ]
        == 2
    )
    # the split divides a chunk's mma steps: two of them in 32 elements
    with pytest.raises(InvalidConfig, match="must divide the 2 mma steps"):
        _strict(bound, _warp_config([16, 32, 32], 2, **ring, **{K_SPLIT: 4}))
    assert (
        _repaired(bound, _warp_config([16, 32, 32], 2, **ring, **{K_SPLIT: 4}))[K_SPLIT]
        == 2
    )
    with pytest.raises(InvalidConfig, match="must divide the 1 mma steps"):
        _strict(bound, _warp_config([16, 32, 16], 2, **ring, **{K_SPLIT: 2}))
    assert (
        _repaired(bound, _warp_config([16, 32, 16], 2, **ring, **{K_SPLIT: 2}))[K_SPLIT]
        == 1
    )
    # at most 16 warps a CTA
    wide = _bind_gemm_k_major_b((64, 128, 1024), torch.bfloat16)
    eight = _warp_config([64, 64, 128], 8, **ring, **{K_SPLIT: 4})
    with pytest.raises(InvalidConfig, match="exceed 16 warps a CTA"):
        _strict(wide, eight)
    assert _repaired(wide, eight)[K_SPLIT] == 2
    # the exchange slots count against the CTA's shared memory
    assert (
        family.warp_mma_k_split_slot_bytes(bm=64, bn=64, warps=8, k_split=2)
        == 512 * 4 * 16
    )
    assert family.warp_mma_k_split_slot_bytes(bm=64, bn=64, warps=8, k_split=1) == 0
    reason = family.warp_mma_k_split_reason(
        k=4096, bm=64, bn=64, bk=128, warps=1, k_split=2, dtype=torch.bfloat16, stages=6
    )
    assert reason is not None and "exchange slots" in reason
    # the tcgen05 family ignores the split
    tcgen05 = _repaired(bound, helion.Config(block_sizes=[64, 64, 128], **{K_SPLIT: 2}))
    assert tcgen05[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    assert tcgen05[K_SPLIT] == family.WARP_MMA_DEFAULT_K_SPLIT


def test_k_split_needs_host_code_that_changes_no_tensor_in_place() -> None:
    # The K split is one more body that addresses the operands by the
    # strides of their binding: a kernel whose host code may give an
    # operand another layout keeps one warp an atom
    # (``test_a_partial_m_tile_needs_host_code_that_changes_no_tensor_in_place``).
    bound = _bind_relaid_operand_gemm(64, 128, 1024)
    ring = {STAGES: 4}
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted
        assert all(
            seed.config.get(K_SPLIT, 1) == 1
            for seed in seeds._warp_mma_seed_configs(state)
        )
    assert "wm_ks" not in _source(bound, _warp_config([16, 32, 128], 2, **ring))
    with pytest.raises(InvalidConfig, match="may change a tensor in place"):
        _strict(bound, _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: 2}))
    plain = _bind_gemm((64, 128, 1024), torch.bfloat16)
    assert "wm_ks" in _source(
        plain, _warp_config([16, 32, 128], 2, **ring, **{K_SPLIT: 2})
    )


def test_k_split_is_no_coordinate_of_a_cast_operand_gemm() -> None:
    # bf16 x int16 at (128, 256, 128): a cast operand's register loads run
    # one warp an atom.
    example = import_example("bf16xint16_gemm")
    bound = _bind(
        example._bf16xint16_gemm.fn,
        torch.empty((128, 256), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 128), dtype=torch.int16, device=CPU_DEVICE),
    )
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert K_SPLIT not in surface.optional_fragments(state, for_search=True)
        assert K_SPLIT in surface.optional_fragments(state, for_search=False)
    assert K_SPLIT not in bound.config_spec._flat_fields()
    with pytest.raises(InvalidConfig, match="run one warp an atom"):
        _strict(bound, _warp_config([16, 8, 64], 1, **{K_SPLIT: 2}))
    repaired = _repaired(bound, _warp_config([16, 8, 64], 1, **{K_SPLIT: 2}))
    assert K_SPLIT not in repaired
    plain = _bind_gemm_k_major_b((16, 128, 1024), torch.bfloat16)
    fragment = plain.config_spec._flat_fields()[K_SPLIT]
    assert tuple(fragment.choices) == family.WARP_MMA_K_SPLIT_CHOICES
    assert fragment.default() == family.WARP_MMA_DEFAULT_K_SPLIT


def test_long_k_seeds_carry_a_k_split_twin() -> None:
    def seed_values(bound: helion.runtime.kernel.BoundKernel) -> list[tuple]:
        with bound.env:
            seed_configs = seeds._warp_mma_seed_configs(bound.config_spec.tcgen05)
        return [
            (
                tuple(seed.config["block_sizes"]),
                seed.config[WARPS],
                seed.config.get(STAGES, 0),
                seed.config.get(K_SPLIT, 1),
            )
            for seed in seed_configs
        ]

    # a short M over K = 4096 (128 e4m3 steps): every seed, on a ring or
    # over the whole K, is followed by its twin on two K-split warps
    for bound in (
        _bind_fp8_gemm((16, 4096, 4096)),
        _bind_gemm_k_major_b((16, 4096, 4096), torch.bfloat16),
    ):
        values = seed_values(bound)
        plain = [value for value in values if value[3] == 1]
        assert plain and values == [
            twin for value in plain for twin in (value, (*value[:3], 2))
        ]
    # a K below ``WARP_MMA_K_SPLIT_SEED_MIN_STEPS`` steps stays on one warp
    # an atom: a latency-bound tile, and a ring over K = 512
    assert family.WARP_MMA_K_SPLIT_SEED_MIN_STEPS == 64
    small = seed_values(_bind_row_bias_gemm((256, 256, 256), torch.float16))
    assert small and all(split == 1 for *_rest, split in small)
    short = seed_values(_bind_gemm_k_major_b((16, 4096, 512), torch.bfloat16))
    assert short and all(split == 1 for *_rest, split in short)


def test_a_cast_operand_is_staged_whole() -> None:
    # Cast packets wait in registers for their conversion, which the ring
    # does not carry, and take no cache policy.
    with pytest.raises(BackendUnsupported, match="staged over the whole K"):
        family._ring_and_policies(
            {STAGES: 2}, k=1024, bk=128, lhs_cast=torch.bfloat16, rhs_cast=None
        )
    policies = {
        "tcgen05_l2_policy_a": "evict_first",
        "tcgen05_l2_policy_b": "evict_last",
    }
    assert family._ring_and_policies(
        policies, k=256, bk=128, lhs_cast=torch.bfloat16, rhs_cast=None
    ) == (0, "none", "evict_last")
    # The tile rule says so before codegen: a ring shorter than the K loop
    # is no tile of a cast GEMM, and one as long as the loop is the whole K.
    tile = {"m": 16, "n": 128, "k": 1024, "bm": 16, "bn": 32, "bk": 128, "warps": 2}
    ring = family.warp_mma_tile_reason(
        **tile, dtype=torch.bfloat16, stages=4, whole_k=True
    )
    assert ring is not None and "staged over the whole K" in ring
    for stages in (0, 8):
        assert (
            family.warp_mma_tile_reason(
                **tile, dtype=torch.bfloat16, stages=stages, whole_k=True
            )
            is None
        )
    assert family.warp_mma_tile_reason(**tile, dtype=torch.bfloat16, stages=4) is None


def test_a_cast_operand_gemm_searches_no_ring() -> None:
    # bf16 x int16 at (128, 256, 128), which only the family runs: the ring
    # is no coordinate of its search, a config that names one is refused,
    # and the fix pass returns it to the whole K.
    example = import_example("bf16xint16_gemm")
    bound = _bind(
        example._bf16xint16_gemm.fn,
        torch.empty((128, 256), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((256, 128), dtype=torch.int16, device=CPU_DEVICE),
    )
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert not state.tcgen05_family_admitted
        search = surface.optional_fragments(state, for_search=True)
        assert tuple(search[STAGES].choices) == (family.WARP_MMA_DEFAULT_STAGES,)
        validated = surface.optional_fragments(state, for_search=False)
        assert tuple(validated[STAGES].choices) == family.WARP_MMA_STAGE_CHOICES
        seed_configs = seeds._warp_mma_seed_configs(state)
        assert seed_configs
        assert all(STAGES not in seed.config for seed in seed_configs)
        whole = dict(seed_configs[0].config)
    block_sizes = [16, 8, 64]
    with pytest.raises(InvalidConfig, match="staged over the whole K"):
        _strict(bound, _warp_config(block_sizes, 1, **{STAGES: 2}))
    assert _repaired(bound, _warp_config(block_sizes, 1, **{STAGES: 2}))[STAGES] == 0
    # (a ring as long as the K loop is the whole K, as for every GEMM)
    assert _strict(bound, _warp_config(block_sizes, 1, **{STAGES: 4}))[STAGES] == 0
    assert _source(bound, helion.Config(**whole)).count("@cute.kernel") == 1


def test_the_repair_of_a_cast_gemm_shrinks_a_tile_its_whole_k_overflows() -> None:
    # bf16 x int16 at (64, 64, 1024), which only the family runs and only
    # over the whole K: a 64x64 tile stages 256 KiB, more than a CTA holds,
    # and no ring carries a cast operand. The fix pass halves the tile along
    # its longer side until its whole K fits (32x64, 192 KiB), where it once
    # handed the kernel to the tcgen05 family, which cannot load the cast
    # operand: the strict pass refused the fix pass's own output.
    example = import_example("bf16xint16_gemm")
    bound = _bind(
        example._bf16xint16_gemm.fn,
        torch.empty((64, 1024), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((1024, 64), dtype=torch.int16, device=CPU_DEVICE),
    )
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.tcgen05_family_admitted
    wide = _warp_config([64, 64, 128], 4)
    with pytest.raises(InvalidConfig, match="over K=1024"):
        _strict(bound, wide)
    repaired = _repaired(bound, wide)
    assert repaired[FAMILY] == family.MATMUL_FAMILY_WARP_MMA
    assert repaired["block_sizes"] == [32, 64, 128]
    assert (repaired[WARPS], repaired[STAGES]) == (4, 0)
    assert _strict(bound, helion.Config(**repaired)) == repaired
    # A ring request on the same tile takes the same repair.
    ring = _repaired(bound, _warp_config([64, 64, 128], 4, **{STAGES: 4}))
    assert ring == repaired


def test_a_short_m_cast_gemm_past_the_whole_k_keeps_its_fission() -> None:
    # bf16 x int16 at (16, 256, 8192): one short M tile, and the smallest
    # tile's whole K is 384 KiB of shared memory. The short-M rule admits a
    # GEMM for the ring, which a cast operand cannot ride, so this one is
    # not admitted: its cast operand is materialized by a launch of its own
    # and the tcgen05 pipeline multiplies, as before the family had a ring.
    # (Admitted, the family ran alone and no config of the kernel rendered.)
    example = import_example("bf16xint16_gemm")
    cast_gemm = {
        "static_m": 16,
        "static_n": 256,
        "static_k": 8192,
        "leading": 1,
        "dtype": torch.bfloat16,
        "lhs_major": "row",
        "rhs_major": "row",
        "num_sms": 152,
        "lhs_strides": (8192, 1),
        "rhs_strides": (256, 1),
    }
    assert family.warp_mma_admission_reason(**cast_gemm) is None
    assert family.warp_mma_admission_reason(**cast_gemm, whole_k=True) == (
        "the K extent does not fit the shared-memory budget"
    )
    # (a short M whose whole K fits is admitted with a cast as without)
    assert (
        family.warp_mma_admission_reason(
            **{**cast_gemm, "static_k": 2048}, whole_k=True
        )
        is None
    )
    bound = _bind(
        example._bf16xint16_gemm.fn,
        torch.empty((16, 8192), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((8192, 256), dtype=torch.int16, device=CPU_DEVICE),
    )
    with bound.env:
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert cute_env_state(bound.env).fission_plan is not None
        assert state.tcgen05_family_admitted
        default = spec.default_config()
        assert default.config.get(FAMILY) != family.MATMUL_FAMILY_WARP_MMA
    source = bound.to_code(default)
    assert source.count("@cute.kernel") == 2
    assert f"{RT}.cvt_s16x8_bf16_sts(" not in source


def test_64_row_persistent_request_renders_the_flat_grid() -> None:
    # A 64-row tile is tcgen05-legal, so a persistent request used to
    # instantiate the tcgen05 persistent scheduler without a tcgen05 plan.
    bound = _bind_gemm((256, 256, 256), torch.float16)
    for pid_type in ("persistent_blocked", "persistent_interleaved", "xyz"):
        source = _source(bound, _warp_config([64, 8, 128], 4, pid_type=pid_type))
        assert "PersistentTileScheduler" not in source
        assert "virtual_pid" not in source and "_NUM_SM" not in source
        assert source == _source(bound, _warp_config([64, 8, 128], 4))


def test_launcher_never_stages_the_family_operands() -> None:
    # The body bakes every stride: a staged (contiguous) copy of a strided
    # output view would be addressed with the view's strides.  Under-aligned
    # A / B bases are refused at compile time; outputs and aux rows fall back
    # to element accesses instead.
    from helion.runtime.cute.launch_descriptor import STAGED_PLAN_OPERANDS

    assert family.WARP_MMA_PLAN_KIND not in STAGED_PLAN_OPERANDS
    bound = _bind(
        _inplace_residual,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 258), dtype=torch.float16, device=CPU_DEVICE)[:, 1:257],
    )
    kernel = _kernel_body(_source(bound, _warp_config([16, 8, 128], 1)))
    # Row stride 516 B is baked; the 2-byte-offset view moves element-wise.
    assert "* 516" in kernel
    assert kernel.count(f"{RT}.stg_f16(") == 4 and "stg_b32" not in kernel
    assert kernel.count(f"{RT}.ldg_f16_as_f32(") == 4 and "ldg_b32" not in kernel


def _into_its_own_lhs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a[m, n] = a[m, :] @ b[:, n]``, of a square ``b``."""
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        a[tile_m, tile_n] = acc.to(a.dtype)
    return a


def test_a_stored_tensor_the_body_also_loads_is_held_to_its_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan of a register-MMA GEMM lets an output of a launch have more
    of a dimension than its bind's had, where the body only stores into it:
    the body stores the bind's extents alone. A tensor that the body also
    loads is held to the bind's sizes. A stored in place is one (one N
    tile over all of N, with N equal to K: each tile reads and stores its
    own rows of A): the source computes every row of the A it is handed,
    so a taller A at the bind's strides is refused, where its further
    rows would stay uncomputed. The rule is by the name, and a residual
    that the epilogue reads and stores in place is held with it. The
    launch is handed to the launcher's own path of a
    launch that no cache serves, with what that path builds and issues
    stubbed; nothing is launched here."""
    bound = _bind(
        _into_its_own_lhs,
        torch.empty((256, 16), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((16, 16), dtype=torch.float16, device=CPU_DEVICE),
    )
    plan = _plan(_source(bound, _warp_config([16, 16, 16], 1)))
    assert plan["kind"] == family.WARP_MMA_PLAN_KIND
    assert plan["out_idx"] == plan["lhs_idx"]
    assert plan["stride_idx"] == [plan["lhs_idx"], plan["rhs_idx"]]
    assert plan["held_sizes"] == [[256, 16], [16, 16]]
    assert plan["held_stored"] == [False, False]
    launch = marshalled_launch(monkeypatch)
    tensors: list[object] = [None] * 2
    tensors[plan["rhs_idx"]] = torch.zeros((16, 16), dtype=torch.float16)
    tensors[plan["lhs_idx"]] = torch.zeros((256, 16), dtype=torch.float16)
    assert launch([plan], tuple(tensors)) == MARSHALLED_STEPS
    taller = torch.zeros((512, 16), dtype=torch.float16)
    assert taller.stride() == (16, 1)
    tensors[plan["lhs_idx"]] = taller
    with pytest.raises(
        BackendUnsupported,
        match=re.escape(
            f"argument {plan['lhs_idx']} is (512, 16), and the kernel was "
            "compiled for (256, 16)"
        ),
    ):
        launch([plan], tuple(tensors))
    residual = _bind(
        _inplace_residual,
        *(
            torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
            for _ in range(3)
        ),
    )
    plan = _plan(_source(residual, _warp_config([16, 8, 128], 1)))
    assert plan["out_idx"] in plan["stride_idx"]
    assert plan["held_stored"] == [False] * len(plan["stride_idx"])
    # (an output that the body only stores into has the minimum:
    # ``test_the_launch_takes_an_output_with_rows_to_spare`` of
    # test_cute_grouped_read_sink.py launches one with rows to spare)
    fresh = _plan(
        _source(_bind_fp8_gemm((256, 256, 256)), _warp_config([16, 8, 128], 1))
    )
    assert fresh["held_stored"] == [
        place == fresh["out_idx"] for place in fresh["stride_idx"]
    ]


def test_unsupported_epilogue_is_not_admitted() -> None:
    # The register-MMA body replaces the whole kernel: an epilogue the chain
    # analysis does not admit (a reduction over the tile) keeps the family
    # off the surface (the detector's store match, asked at bind), and a
    # config naming it is refused instead of running another lowering.
    def rowsum_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m, k = a.shape
        _, n = b.shape
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        for tile_m, tile_n in hl.tile((m, n)):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = (acc - acc.amax(dim=1, keepdim=True)).to(out.dtype)
        return out

    bound = _bind(
        rowsum_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    with bound.env, bound.host_function:
        assert not bound.config_spec._cute_tcgen05_config.warp_mma_admitted
        assert "supported epilogue" in str(
            family.warp_mma_body_reason(
                bound.host_function.device_ir, _mma_node(bound), separate_launches=False
            )
        )
    with pytest.raises(InvalidConfig, match="not admitted"):
        _strict(bound, _warp_config([16, 8, 128], 1))


def test_a_masked_store_is_not_admitted() -> None:
    # The body predicates a store on its rows inside M alone: it would write
    # the elements a store's ``extra_mask`` leaves out (the masked-off
    # columns of a bf16 [16, 256] @ [256, 256] product read the product on a
    # GB300, where eager PyTorch keeps the output's values). The store match
    # declines it, at bind as in the detector.
    bound = _bind(
        _masked_store_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.bool, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    # (no tcgen05 kernel either: its epilogue planner declines the store)
    _assert_not_admitted(
        bound,
        "a store with extra_mask",
        _warp_config([16, 8, 128], 1),
        refusal=_NO_TCGEN05,
    )


def test_an_aux_load_behind_a_store_of_its_storage_is_not_admitted() -> None:
    # Every aux operand is loaded at entry, ahead of every store. Where the
    # program stores ahead of an aux load into what that load reads (the
    # second store's addend is a view of the first store's destination), a
    # load at entry reads the values from before the store: the family
    # declines, at bind (on the binding's live storage facts) as in the
    # detector. It keeps the kernel where the two are disjoint tensors, and
    # where the aux load is the store's own destination (an in-place
    # residual: the load is ahead of the store in the program too).
    def tensor() -> torch.Tensor:
        return torch.empty((256, 256), dtype=torch.float32, device=CPU_DEVICE)

    a = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    b = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    first = tensor()
    config = _warp_config([16, 8, 128], 1)
    # (The store match of the tcgen05 family, which the detector asks first,
    # takes no two stores of one accumulator at such a binding.)
    unmatched = "every store of the accumulator must be a supported epilogue"
    aliased = _bind(_store_then_add_gemm, a, b, first, first.view_as(first))
    _assert_not_admitted(aliased, unmatched, config, refusal=_NO_TCGEN05)
    disjoint = _bind(_store_then_add_gemm, a, b, first, tensor())
    assert f"{RT}.mma_" in _source(disjoint, config)
    in_place = _bind(_inplace_residual, a, b, tensor().to(torch.float16))
    assert f"{RT}.mma_" in _source(in_place, config)
    # Two tensors of one allocation count as sharing what they hold, disjoint
    # or not: the proof is about storages.
    halves = torch.empty((2, 256, 256), dtype=torch.float32, device=CPU_DEVICE)
    _assert_not_admitted(
        _bind(_store_then_add_gemm, a, b, halves[0], halves[1]),
        unmatched,
        config,
        refusal=_NO_TCGEN05,
    )


def test_a_rank0_load_of_a_stored_tensor_is_not_admitted() -> None:
    # The body renders a rank-0 device load where its store consumes it,
    # behind the stores it emits ahead of that one. Where the program loads
    # ``scale[()]`` ahead of a store into ``scale``'s storage, that reads the
    # stored value: the family declines, and keeps the kernel whose scale is
    # a tensor of its own.
    a = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    b = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    first = torch.empty((256, 256), dtype=torch.float32, device=CPU_DEVICE)
    config = _warp_config([16, 8, 128], 1)
    aliased = _bind(_scalar_then_store_gemm, a, b, first, first[0, 0])
    _assert_not_admitted(aliased, "a rank-0 load may share storage", config)
    scale = torch.empty((), dtype=torch.float32, device=CPU_DEVICE)
    apart = _bind(_scalar_then_store_gemm, a, b, first, scale)
    assert f"{RT}.mma_" in _source(apart, config)
    # The binding's facts are about the kernel's arguments. A scale that is
    # no argument (a module global) may be an element of an output the
    # caller passes, for all the binding knows, and the body reads it again
    # for every atom it stores: declined. Beside an output the kernel
    # allocates it is the family's.
    into = _bind(_global_scaled_gemm_into, a, b, torch.empty_like(a))
    _assert_not_admitted(into, "a rank-0 load may share storage", config)
    assert f"{RT}.mma_" in _source(_bind(_global_scaled_gemm, a, b), config)


def test_stores_into_tensors_that_may_overlap_are_not_admitted() -> None:
    # The body's warps emit a tile's stores one after the other with no
    # barrier between two stores, each warp for its own columns. Two stores
    # into views of one buffer that are two columns apart meet in one
    # element from different warps, in no order: the family declines. It
    # keeps two stores into tensors of their own, and two into the same
    # tensor (each thread rewrites its own elements in program order). One
    # tensor passed as both destinations is declined as well: the binding
    # knows that the two parameters share storage, not that they are the
    # same elements.
    a = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    b = torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE)
    config = _warp_config([16, 8, 128], 1)

    def tensor() -> torch.Tensor:
        return torch.empty((256, 256), dtype=torch.float32, device=CPU_DEVICE)

    buf = torch.empty((256, 258), dtype=torch.float32, device=CPU_DEVICE)
    shifted = _bind(_two_stores_gemm, a, b, buf[:, :256], buf[:, 2:])
    _assert_not_admitted(shifted, "two stores may share storage", config)
    out = tensor()
    same = _bind(_two_stores_gemm, a, b, out, out)
    _assert_not_admitted(same, "two stores may share storage", config)
    apart = _bind(_two_stores_gemm, a, b, tensor(), tensor())
    assert f"{RT}.mma_" in _source(apart, config)
    twice = _bind(_store_twice_gemm, a, b, tensor())
    assert f"{RT}.mma_" in _source(twice, config)


# --------------------------------------------------------------------------
# cute_warp_mma_aux_load: aux operands staged through shared memory
# --------------------------------------------------------------------------


def _entry_ring_groups(kernel: str) -> list[str]:
    """The commit groups issued in front of the first wait, one string each."""
    entry = kernel[: kernel.index("cute.arch.cp_async_wait_group(")]
    return entry.split("cute.arch.cp_async_commit_group()")[:-1]


def test_staged_aux_row_rides_the_entry_rings_last_group() -> None:
    # fp16 256^3 + bias (an input row: pair-aligned) on 64x8 four-warp tiles,
    # the whole K at entry (two chunks): one 4-byte packet per thread in the
    # second chunk's group, into the thread's slot behind the two chunks, and
    # two shared loads in front of the epilogue. No global load of the row.
    bound = _bind_row_bias_gemm((256, 256, 256), torch.float16)
    entry = _kernel_body(_source(bound, _warp_config([64, 8, 128], 4)))
    kernel = _kernel_body(
        _source(bound, _warp_config([64, 8, 128], 4, **{AUX_LOAD: STAGED}))
    )
    ring = 2 * (64 + 8) * 128 * 2
    assert f"alloc_smem(cutlass.Uint8, {ring}, alignment=128)" in entry
    assert f"alloc_smem(cutlass.Uint8, {ring + 128 * 8}, alignment=128)" in kernel
    assert f"wm_s_x = wm_s_a + {ring}" in kernel and "wm_s_x" not in entry
    assert "ldg_b32" in entry and "ldg_" not in kernel
    packet = f"{RT}.cp_async_4(wm_s_x + wm_tidx * 8 + 0, wm_x0_0 + cutlass.Int64(0))"
    groups = _entry_ring_groups(kernel)
    assert len(groups) == 2
    assert packet not in groups[0] and groups[1].rstrip().endswith(packet)
    assert kernel.count(f"{RT}.cp_async_4(") == 1
    last_mma = kernel.rindex(f"{RT}.mma_f16(")
    low = kernel.index(f"wm_v0_0_0_0 = {RT}.lds_f16_as_f32(wm_s_x + wm_tidx * 8 + 0)")
    high = kernel.index(
        f"wm_v0_0_0_1 = {RT}.lds_f16_as_f32(wm_s_x + wm_tidx * 8 + 0 + 2)"
    )
    assert last_mma < low < high < kernel.index("wm_acc_0_0_0 + wm_v0_0_0_0")
    # The K loop and the stores are the entry kernel's.
    for text in (f"{RT}.mma_f16(", f"{RT}.pack_f16x2(", "cp_async_wait_group("):
        assert kernel.count(text) == entry.count(text)


def test_staged_closure_bias_copies_the_words_that_hold_each_pair() -> None:
    # The captured bias row's base is 2-byte aligned for all the compiler
    # knows: each pair is copied as the aligned word of its first element
    # and the next one (the first again where the pair sits in it), and read
    # back at the address's offset in its word. A word holds two bytes
    # beside the pair where the pair straddles two: where those are not the
    # row's own (its first or last element), the thread copies nothing and
    # loads its two elements at entry, under a predicate that is off for
    # every other thread, and the readback selects the loaded registers.
    # The loads stand ahead of the K loop's first wait: every read of an
    # aux operand is ahead of every store of the tile (a load at the
    # readback stood behind the stores of the tile's other warps, which an
    # aux operand that shares storage with a store's destination would have
    # read).
    bias = torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE)
    bound = _bind(
        _gemm_with_epilogue,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        _closure_bias_epilogue(bias),  # pyrefly: ignore[bad-argument-type]
    )
    kernel = _kernel_body(
        _source(bound, _warp_config([64, 8, 128], 4, **{AUX_LOAD: STAGED}))
    )
    assert "wm_xa0 = wm_x0_0 + cutlass.Int64(0)" in kernel
    assert "wm_xr0 = cutlass.Int32(wm_xa0 & 2)" in kernel
    assert "wm_xw0 = wm_xa0 - cutlass.Int64(wm_xr0)" in kernel
    # (256 fp16 elements: 512 bytes from the row's first)
    row = next(
        line.split(" = ", 1)[1].split(" + ", 1)[0]
        for line in kernel.splitlines()
        if line.strip().startswith("wm_x0_0 = ")
    )
    assert row.endswith(".iterator.toint()")
    assert (
        f"wm_xi0 = cutlass.Int32(1) if {row} <= wm_xw0 and wm_xw0 + "
        f"cutlass.Int64(4 + 2 * wm_xr0) <= {row} + 512 else cutlass.Int32(0)"
    ) in kernel
    slot = "wm_s_x + wm_tidx * 8 + 0"
    assert f"{RT}.cp_async_4_pred({slot}, wm_xw0, wm_xi0)" in kernel
    assert (
        f"{RT}.cp_async_4_pred({slot} + 4, wm_xw0 + cutlass.Int64(2 * wm_xr0), wm_xi0)"
    ) in kernel
    assert (
        f"wm_xd0_0 = {RT}.ldg_f16_as_f32_pred(wm_xa0, cutlass.Int32(1) - wm_xi0)"
    ) in kernel
    assert (
        f"wm_xd0_1 = {RT}.ldg_f16_as_f32_pred(wm_xa0 + 2, cutlass.Int32(1) - wm_xi0)"
    ) in kernel
    assert (
        f"wm_v0_0_0_0 = {RT}.sel_ne_f32(wm_xi0, cutlass.Int32(0), "
        f"{RT}.lds_f16_as_f32({slot} + wm_xr0), wm_xd0_0)"
    ) in kernel
    assert (
        f"wm_v0_0_0_1 = {RT}.sel_ne_f32(wm_xi0, cutlass.Int32(0), "
        f"{RT}.lds_f16_as_f32({slot} + wm_xr0 + 2), wm_xd0_1)"
    ) in kernel
    # No copy and no load of the row without its predicate.
    assert f"{RT}.cp_async_4(" not in kernel
    assert kernel.count("ldg_") == kernel.count(f"{RT}.ldg_f16_as_f32_pred(")
    # Every global load of the row stands ahead of the K loop's first wait,
    # and the readback, behind the loop's last barrier, loads shared memory
    # alone.
    first_wait = kernel.index("cute.arch.cp_async_wait_group(")
    assert kernel.rindex("ldg_") < first_wait
    assert kernel.index("wm_v0_0_0_0 = ") > kernel.rindex("cute.arch.barrier()")


def _gemm_plus_into(
    a: torch.Tensor, b: torch.Tensor, addend: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + addend[tile_m, tile_n]).to(out.dtype)
    return out


def test_staged_aux_loads_of_a_stored_tensor_stand_ahead_of_every_store() -> None:
    # An aux operand may share storage with the destination of a store
    # behind its load, so every read of it has to stand ahead of every store
    # of the tile. Here the addend is the output's first column, broadcast
    # along N: a value a row, whose last element's aligned word reaches past
    # the operand, so the threads that read it load it themselves, on four
    # warps, of which the first stores the column. Under the staged aux
    # load those loads stood at the readback, behind the last barrier,
    # where nothing orders them ahead of the first warp's store. On a
    # partial last M tile (65 rows) the clamped rows make that every lane
    # of the tile.
    for rows in (64, 65):
        out = torch.empty((rows, 32), dtype=torch.float16, device=CPU_DEVICE)
        bound = _bind(
            _gemm_plus_into,
            torch.empty((rows, 128), dtype=torch.float16, device=CPU_DEVICE),
            torch.empty((128, 32), dtype=torch.float16, device=CPU_DEVICE),
            out[:, :1].expand(rows, 32),
            out,
        )
        for aux_load in family.WARP_MMA_AUX_LOADS:
            kernel = _kernel_body(
                _source(bound, _warp_config([16, 32, 64], 4, **{AUX_LOAD: aux_load}))
            )
            first_wait = kernel.index("cute.arch.cp_async_wait_group(")
            assert 0 <= kernel.rindex("ldg_") < first_wait, (rows, aux_load)
            assert ("wm_rc_0_0" in kernel) == (rows == 65)
            if aux_load == STAGED:
                # (the lane's two rows of the atom: the second holds the
                # operand's last row)
                assert f"wm_xd0_0 = {RT}.ldg_f16_as_f32_pred(wm_xa0, " in kernel
                assert f"wm_xd1_0 = {RT}.ldg_f16_as_f32_pred(wm_xa1, " in kernel
                assert f"{RT}.cp_async_4_pred(" in kernel


def test_staged_residual_tile_and_two_stores() -> None:
    # An exact-shape residual: a pair per row half and column atom (each of
    # the two warps of a 32x16 tile owns one 16-row atom and two 8-column
    # atoms), four slots a thread.
    bound = _bind(
        _relu_residual_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
    )
    kernel = _kernel_body(
        _source(bound, _warp_config([32, 16, 128], 2, **{AUX_LOAD: STAGED}))
    )
    assert "ldg_" not in kernel
    assert kernel.count(f"{RT}.cp_async_4(") == 4
    assert kernel.count(f"{RT}.lds_f16_as_f32(") == 8
    assert "wm_s_x + wm_tidx * 32 + 24" in kernel
    # Both stores of the bias + gelu pair read the row: a slot per store.
    two = _bind(
        _bias_gelu_aux_gemm,
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE),
    )
    entry = _kernel_body(_source(two, _warp_config([64, 16, 64], 1)))
    staged = _kernel_body(
        _source(two, _warp_config([64, 16, 64], 1, **{AUX_LOAD: STAGED}))
    )
    loads = entry.count(f"{RT}.ldg_b32(")
    assert loads and "ldg_" not in staged
    assert staged.count(f"{RT}.cp_async_4(") == loads
    assert staged.count(f"{RT}.lds_f16_as_f32(") == 2 * loads


def test_staged_aux_on_a_ring_is_issued_once_at_entry() -> None:
    # K = 1024 in chunks of 128 on a ring of four: the packet joins chunk
    # 3's group, the last of the entry ring, and no refill carries one.
    bias = torch.empty((128,), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(
        _row_bias_gemm,
        torch.empty((16, 1024), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((128, 1024), dtype=torch.bfloat16, device=CPU_DEVICE).T,
        bias,
    )
    config = _warp_config([16, 32, 128], 2, **{STAGES: 4, AUX_LOAD: STAGED})
    kernel = _kernel_body(_source(bound, config))
    groups = _entry_ring_groups(kernel)
    assert len(groups) == 4
    assert all(f"{RT}.cp_async_4(" not in group for group in groups[:3])
    # two 8-column atoms a warp: two pairs a thread
    assert groups[3].count(f"{RT}.cp_async_4(") == 2
    assert kernel.count(f"{RT}.cp_async_4(") == 2
    ring = 4 * (16 + 32) * 128 * 2
    assert f"alloc_smem(cutlass.Uint8, {ring + 64 * 16}, alignment=128)" in kernel


def test_staged_aux_slots_fit_the_budget_and_keep_the_grid_resident() -> None:
    def slots(loads: int, ring: int, *, tiles: int = 256, num_sms: int = 148) -> int:
        return family.warp_mma_aux_slot_bytes(
            loads=loads, threads=32, ring_smem_bytes=ring, tiles=tiles, num_sms=num_sms
        )

    assert slots(0, 98304) == 0
    assert slots(2, 98304) == 16
    # past the CTA's budget
    budget = family.WARP_MMA_SMEM_BUDGET
    assert slots(1, budget - 256, tiles=1) == 8
    assert slots(1, budget - 255, tiles=1) == 0
    # Two CTAs of 116224 B fill an SM exactly: with the slots one would fit,
    # and 256 tiles on 148 SMs would run in waves. 148 tiles stay resident.
    half = family.WARP_MMA_SM_SMEM // 2
    assert slots(1, half) == 0
    assert slots(1, half, tiles=148) == 8
    assert slots(1, half - 256) == 8
    # A grid that runs in waves on the ring alone loses nothing.
    assert slots(1, half, tiles=512) == 8
    # A staged request that does not fit renders the entry loads.
    bound = _bind_row_bias_gemm((256, 256, 256), torch.float16)
    original = family.warp_mma_aux_slot_bytes
    family.warp_mma_aux_slot_bytes = lambda **_: 0  # type: ignore[assignment]
    try:
        kernel = _kernel_body(
            _source(bound, _warp_config([64, 8, 128], 4, **{AUX_LOAD: STAGED}))
        )
    finally:
        family.warp_mma_aux_slot_bytes = original
    assert "wm_s_x" not in kernel and f"{RT}.ldg_b32(" in kernel


def test_staged_fp32_and_scalar_aux_loads_copy_whole_words() -> None:
    # The forms no render above reaches: an fp32 pair (two words, any
    # alignment), an fp32 element, and one 16-bit element of a per-row aux.
    def render(values: tuple[str, ...], dtype: torch.dtype, paired: bool):
        terms: list[str] = []
        packets: list[str] = []
        reads: list[str] = []
        family._emit_staged_aux_load(
            terms.append,
            packets.append,
            reads.append,
            3,
            values,
            "ADDR",
            "SLOT",
            dtype,
            RT,
            paired=paired,
            span=("BASE", 64),
        )
        return terms, packets, reads

    terms, packets, reads = render(("lo", "hi"), torch.float32, False)
    assert terms == []
    assert packets == [
        f"{RT}.cp_async_4(SLOT, ADDR)",
        f"{RT}.cp_async_4(SLOT + 4, ADDR + 4)",
    ]
    assert reads == [f"lo = {RT}.lds_f32(SLOT)", f"hi = {RT}.lds_f32(SLOT + 4)"]
    terms, packets, reads = render(("v",), torch.float32, False)
    assert (terms, packets) == ([], [f"{RT}.cp_async_4(SLOT, ADDR)"])
    assert reads == [f"v = {RT}.lds_f32(SLOT)"]
    # One 16-bit element: its word, where both of the word's elements are
    # the operand's (64 bytes from BASE), else a load of the element.
    terms, packets, reads = render(("v",), torch.bfloat16, False)
    # (the element's own load is a term too: it stands at entry, with the
    # packet's address terms, ahead of every store)
    assert terms == [
        "wm_xa3 = ADDR",
        "wm_xr3 = cutlass.Int32(wm_xa3 & 2)",
        "wm_xw3 = wm_xa3 - cutlass.Int64(wm_xr3)",
        (
            "wm_xi3 = cutlass.Int32(1) if BASE <= wm_xw3 and "
            "wm_xw3 + cutlass.Int64(4) <= BASE + 64 else cutlass.Int32(0)"
        ),
        f"wm_xd3_0 = {RT}.ldg_bf16_as_f32_pred(wm_xa3, cutlass.Int32(1) - wm_xi3)",
    ]
    assert packets == [f"{RT}.cp_async_4_pred(SLOT, wm_xw3, wm_xi3)"]
    assert reads == [
        (
            f"v = {RT}.sel_ne_f32(wm_xi3, cutlass.Int32(0), "
            f"{RT}.lds_bf16_as_f32(SLOT + wm_xr3), wm_xd3_0)"
        )
    ]


def test_aux_load_is_a_coordinate_of_aux_kernels_only() -> None:
    plain = _bind_gemm((256, 256, 256), torch.float16)
    biased = _bind_row_bias_gemm((256, 256, 256), torch.float16)
    for bound, searched in ((plain, False), (biased, True)):
        with bound.env:
            state = bound.config_spec.tcgen05
            assert (
                AUX_LOAD in surface.optional_fragments(state, for_search=True)
            ) is searched
            assert AUX_LOAD in surface.optional_fragments(state, for_search=False)
    # Without an aux operand the value names no kernel: it is dropped.
    assert AUX_LOAD not in _strict(
        plain, _warp_config([16, 8, 128], 1, **{AUX_LOAD: STAGED})
    )
    assert (
        _strict(biased, _warp_config([64, 8, 128], 4, **{AUX_LOAD: STAGED}))[AUX_LOAD]
        == STAGED
    )
    assert (
        _strict(biased, _warp_config([64, 8, 128], 4))[AUX_LOAD]
        == family.WARP_MMA_DEFAULT_AUX_LOAD
    )
    # The tcgen05 family loads its aux operands its own way.
    tcgen05 = _repaired(
        biased, helion.Config(block_sizes=[64, 64, 128], **{AUX_LOAD: STAGED})
    )
    assert tcgen05[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    assert tcgen05[AUX_LOAD] == family.WARP_MMA_DEFAULT_AUX_LOAD
    with pytest.raises(InvalidConfig):
        _strict(biased, _warp_config([64, 8, 128], 4, **{AUX_LOAD: "late"}))


def test_ring_seeds_of_an_aux_kernel_stage_its_aux_loads() -> None:
    def seed_values(bound: helion.runtime.kernel.BoundKernel) -> list[tuple]:
        with bound.env:
            seed_configs = seeds._warp_mma_seed_configs(bound.config_spec.tcgen05)
        return [
            (seed.config.get(STAGES, 0), seed.config.get(AUX_LOAD))
            for seed in seed_configs
        ]

    bias = torch.empty((4096,), dtype=torch.bfloat16, device=CPU_DEVICE)
    linear = _bind(
        _row_bias_gemm,
        torch.empty((16, 4096), dtype=torch.bfloat16, device=CPU_DEVICE),
        torch.empty((4096, 4096), dtype=torch.bfloat16, device=CPU_DEVICE).T,
        bias,
    )
    values = seed_values(linear)
    assert values and all(stages and aux == STAGED for stages, aux in values)
    # A plain GEMM's rings and a latency-bound whole-K tile carry no value.
    plain = seed_values(_bind_gemm_k_major_b((16, 4096, 4096), torch.bfloat16))
    assert plain and all(stages and aux is None for stages, aux in plain)
    small = seed_values(_bind_row_bias_gemm((256, 256, 256), torch.float16))
    assert small and all(stages == 0 and aux is None for stages, aux in small)


# Runtime numerics for the ``warp_mma`` matmul family (sm_100 GPU).
#
# Every admitted operand dtype (fp16, bf16, e4m3), both B layouts (N- and
# K-contiguous), batched problems, bias rows, residual tiles, fp32 outputs and
# every seeded tile / warp count are checked against fp32 torch matmuls of the
# upcast operands; repeated launches are bitwise identical (fixed K order).


def _sm100_gpu(test: Callable[..., object]) -> Callable[..., object]:
    """Skip ``test`` without a CUDA GPU that runs tcgen05 MMAs (sm_100,
    sm_103): the family is a coordinate of the tcgen05 search, whose plan
    needs that support for the operands' dtype, so a newer GPU without it
    (sm_120) is never offered the family."""
    return skipIfNotCUDA()(
        skipIfFn(
            lambda: not get_cute_mma_support().tcgen05_f16bf16,
            reason="the register-MMA family is offered on the GPUs of the tcgen05 search",
        )(test)
    )


LAUNCHES = 8


def _config(block_sizes: list[int], warps: int) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes,
        **{FAMILY: family.MATMUL_FAMILY_WARP_MMA, WARPS: warps},
    )


def _snapshot(out):
    if isinstance(out, tuple):
        return tuple(item.clone() for item in out)
    return out.clone()


def _run(kernel_fn, args: tuple[torch.Tensor, ...], config: helion.Config):
    kernel = helion.kernel(kernel_fn, backend="cute", static_shapes=True)
    bound = kernel.bind(args)
    bound.set_config(config)
    with bound.env:
        normalized = bound.config_spec.normalized_config(config)
    source = bound.to_code(normalized)
    assert "_helion_warp_mma.mma_" in source, source
    assert "tcgen05_tmem_allocator" not in source
    # (a kernel that stores into an argument returns it: every launch's
    # result is kept, not eight names of one buffer)
    outputs = [_snapshot(bound(*args)) for _ in range(LAUNCHES)]
    torch.cuda.synchronize()
    first = outputs[0]
    for other in outputs[1:]:
        if isinstance(first, tuple):
            for lhs, rhs in zip(first, other, strict=True):
                assert torch.equal(lhs, rhs)
        else:
            assert torch.equal(first, other)
    return first, source


def _randn(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(shape, device=DEVICE, dtype=torch.float32).to(dtype)


def _k_major(b: torch.Tensor) -> torch.Tensor:
    return b.transpose(-1, -2).contiguous().transpose(-1, -2)


def _check(out: torch.Tensor, ref: torch.Tensor) -> None:
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


TILES = [
    ([16, 8, 128], 1),
    ([16, 16, 128], 1),
    ([32, 16, 128], 2),
    ([32, 32, 128], 4),
    ([64, 8, 128], 4),
    ([64, 32, 256], 4),
    ([32, 8, 32], 1),
    ([64, 64, 64], 8),
]


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k_major", [False, True])
@pytest.mark.parametrize(("block_sizes", "warps"), TILES)
def test_dense_gemm_matches_torch(
    dtype: torch.dtype, k_major: bool, block_sizes: list[int], warps: int
) -> None:
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=dtype)
    b = _randn(256, 256, dtype=dtype)
    if k_major:
        b = _k_major(b)
    out, _ = _run(_ordinary_gemm, (a, b), _config(block_sizes, warps))
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k_major", [False, True])
@pytest.mark.parametrize(("block_sizes", "warps"), TILES)
def test_m_major_a_gemm_matches_torch(
    dtype: torch.dtype, k_major: bool, block_sizes: list[int], warps: int
) -> None:
    # ``mat1.T @ grad_out``: A is the transposed view of a row-major matrix.
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=dtype).T
    b = _randn(256, 256, dtype=dtype)
    if k_major:
        b = _k_major(b)
    out, source = _run(_ordinary_gemm, (a, b), _config(block_sizes, warps))
    assert "_helion_warp_mma.ldmatrix_x4_trans(" in source
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_matmul_backward_pair_runs_on_the_family() -> None:
    """Both GEMMs of the matmul example's backward (``grad_out @ mat2.T`` and
    ``mat1.T @ grad_out``) run on the family's measured 16x32 two-warp tile."""
    matmul_mod = import_example("matmul")

    torch.manual_seed(0)
    mat1 = _randn(256, 256, dtype=torch.float16)
    mat2 = _randn(256, 256, dtype=torch.float16)
    grad_out = _randn(256, 256, dtype=torch.float16)
    matmul = helion.kernel(matmul_mod.matmul.fn, backend="cute", static_shapes=True)
    for lhs, rhs in ((grad_out, mat2.T), (mat1.T, grad_out)):
        bound = matmul.bind((lhs, rhs))
        bound.set_config(_config([16, 32, 64], 2))
        with bound.env:
            normalized = bound.config_spec.normalized_config(_config([16, 32, 64], 2))
        assert "_helion_warp_mma.mma_f16(" in bound.to_code(normalized)
        _check(bound(lhs, rhs), torch.matmul(lhs.float(), rhs.float()))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(("block_sizes", "warps"), TILES)
def test_fp8_gemm_matches_scaled_mm(block_sizes: list[int], warps: int) -> None:
    torch.manual_seed(0)
    x = _randn(256, 256, dtype=torch.float8_e4m3fn)
    y = _k_major(_randn(256, 256, dtype=torch.float8_e4m3fn))
    out, source = _run(_fp8_gemm, (x, y), _config(block_sizes, warps))
    assert "_helion_warp_mma.mma_e4m3(" in source
    scale = torch.tensor(1.0, device=DEVICE)
    ref = torch._scaled_mm(
        x, y, scale, scale, use_fast_accum=False, out_dtype=torch.float16
    )
    _check(out, ref.float())
    _check(out, torch.matmul(x.float(), y.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_fp8_gemm_rejects_an_n_major_b() -> None:
    x = _randn(256, 256, dtype=torch.float8_e4m3fn)
    y = _randn(256, 256, dtype=torch.float8_e4m3fn)
    kernel = helion.kernel(_fp8_gemm, backend="cute", static_shapes=True)
    bound = kernel.bind((x, y))
    with pytest.raises(
        helion.exc.InvalidConfig, match="not admitted|cute_matmul_family"
    ):
        bound.set_config(_config([16, 8, 128], 1))
        with bound.env:
            bound.config_spec.normalized_config(_config([16, 8, 128], 1))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps"), [([64, 8, 128], 4), ([16, 8, 128], 1), ([32, 32, 128], 4)]
)
def test_bias_row_epilogue(block_sizes: list[int], warps: int) -> None:
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    bias = _randn(256, dtype=torch.float16)
    out, source = _run(_row_bias_gemm, (a, b, bias), _config(block_sizes, warps))
    assert "_helion_warp_mma.unpack_f16x2(_helion_warp_mma.ldg_b32(" in source
    _check(out, torch.matmul(a.float(), b.float()) + bias.float())


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps"),
    [
        ([1, 64, 8, 128], 4),
        ([1, 16, 8, 128], 1),
        ([1, 32, 32, 128], 4),
        ([1, 32, 16, 64], 2),
    ],
)
def test_batched_gemm(block_sizes: list[int], warps: int) -> None:
    torch.manual_seed(0)
    a = _randn(4, 64, 128, dtype=torch.float16)
    b = _randn(4, 128, 128, dtype=torch.float16)
    out, _ = _run(batched_gemm, (a, b), _config(block_sizes, warps))
    _check(out, torch.bmm(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_fp32_output() -> None:
    torch.manual_seed(0)
    a = _randn(128, 64, dtype=torch.bfloat16)
    b = _randn(64, 192, dtype=torch.bfloat16)
    out, source = _run(_f32_out_gemm, (a, b), _config([32, 8, 64], 2))
    assert "_helion_warp_mma.stg_v2_f32(" in source
    assert out.dtype == torch.float32
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_relu_residual_epilogue() -> None:
    torch.manual_seed(0)
    a = _randn(192, 256, dtype=torch.float16)
    b = _randn(256, 128, dtype=torch.float16)
    residual = _randn(192, 128, dtype=torch.float16)
    out, _ = _run(_relu_residual_gemm, (a, b, residual), _config([16, 16, 128], 1))
    ref = torch.relu(torch.matmul(a.float(), b.float()) + residual.float())
    _check(out, ref)


@_sm100_gpu
@pytest.mark.cuda
def test_rank0_scale_epilogue() -> None:
    # The fp8_gemm dequantization scales: rank-0 loads are tile-uniform
    # scalar leaves rendered inline on the fragments, and the launcher
    # marshals the 0-d tensors as one-element views.
    torch.manual_seed(0)
    a = _randn(128, 64, dtype=torch.bfloat16)
    b = _randn(64, 128, dtype=torch.bfloat16)
    scale_a = torch.tensor(0.5, device=DEVICE)
    scale_b = torch.tensor(3.0, device=DEVICE)
    out, source = _run(
        _rank0_scaled_gemm, (a, b, scale_a, scale_b), _config([32, 32, 64], 4)
    )
    assert "* cutlass.Float32(scale_a.iterator.load())" in source
    assert "* cutlass.Float32(scale_b.iterator.load())" in source
    _check(out, torch.matmul(a.float(), b.float()) * 1.5)


@_sm100_gpu
@pytest.mark.cuda
def test_two_outputs() -> None:
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    (out, out2), _ = _run(_two_output_gemm, (a, b), _config([32, 16, 128], 2))
    ref = torch.matmul(a.float(), b.float())
    _check(out, ref)
    _check(out2, torch.relu(ref))


@_sm100_gpu
@pytest.mark.cuda
def test_under_aligned_operand_fails_closed() -> None:
    # The cp.async packets need 16-byte-aligned operand bases; a view eight
    # bytes into a buffer is refused with the reason rather than lowered.
    torch.manual_seed(0)
    full = _randn(256, 264, dtype=torch.float16)
    a = full[:, 4:260]
    b = _randn(256, 256, dtype=torch.float16)
    kernel = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    bound = kernel.bind((a, b))
    with pytest.raises(BackendUnsupported, match="16-byte aligned"):
        bound.set_config(_config([16, 8, 128], 1))
        bound(a, b)


@_sm100_gpu
@pytest.mark.cuda
def test_campaign_examples_run_on_the_family() -> None:
    """The three campaign variants on their measured tiles."""
    bmm_mod = import_example("bmm")
    fp8_mod = import_example("fp8_gemm")
    matmul_mod = import_example("matmul")

    torch.manual_seed(0)
    x = _randn(256, 256, dtype=torch.float8_e4m3fn)
    y = _k_major(_randn(256, 256, dtype=torch.float8_e4m3fn))
    fp8 = helion.kernel(fp8_mod.fp8_gemm.fn, backend="cute", static_shapes=True)
    bound = fp8.bind((x, y))
    bound.set_config(_config([16, 8, 128], 1))
    out = bound(x, y)
    _check(out, torch.matmul(x.float(), y.float()))

    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    bias = _randn(256, dtype=torch.float16)
    epilogue = lambda acc, tile: acc + bias[tile[1]]  # noqa: E731
    matmul = helion.kernel(matmul_mod.matmul.fn, backend="cute", static_shapes=True)
    bound = matmul.bind((a, b, epilogue))
    bound.set_config(_config([64, 8, 128], 4))
    out = bound(a, b, epilogue)
    _check(out, torch.addmm(bias.float(), a.float(), b.float()))

    a3 = _randn(4, 64, 128, dtype=torch.float16)
    b3 = _randn(4, 128, 128, dtype=torch.float16)
    bmm = helion.kernel(bmm_mod.bmm.fn, backend="cute", static_shapes=True)
    bound = bmm.bind((a3, b3))
    bound.set_config(_config([1, 64, 8, 128], 4))
    out = bound(a3, b3)
    _check(out, torch.bmm(a3.float(), b3.float()))


def _grouped_reference(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The jagged kernel's contract: rows of a group hold ``A[rows] @ B``;
    rows outside every group are left as allocated (NaN here)."""
    out = torch.full(
        (a.shape[0], b.shape[1]), float("nan"), dtype=a.dtype, device=a.device
    )
    bounds = offsets.tolist()
    for g in range(len(bounds) - 1):
        start, end = bounds[g], bounds[g + 1]
        if end - start > 0:
            out[start:end] = (a[start:end].float() @ b.float()).to(a.dtype)
    return out


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps"),
    [([32, 32, 64], 4), ([64, 16, 64], 4), ([16, 32, 64], 2), ([16, 8, 128], 1)],
)
def test_grouped_row_union_matches_the_jagged_kernel(
    block_sizes: list[int], warps: int
) -> None:
    """``examples/grouped_gemm.py``'s jagged kernel on the family: the
    catalogue's shape-0 layout, then (same compiled kernel, ``static_shapes=
    False``) a layout with an empty group and one that leaves the tail rows
    outside every group."""
    grouped_mod = import_example("grouped_gemm")

    torch.manual_seed(0)
    a = _randn(640, 128, dtype=torch.bfloat16)
    b = _randn(128, 128, dtype=torch.bfloat16)
    offsets = torch.tensor([0, 64, 192, 384, 640], device=DEVICE, dtype=torch.int32)
    kernel = helion.kernel(
        grouped_mod.grouped_gemm_jagged.fn, backend="cute", static_shapes=False
    )
    bound = kernel.bind((a, b, offsets))
    config = _config(block_sizes, warps)
    bound.set_config(config)
    with bound.env:
        assert bound.config_spec._cute_tcgen05_config.warp_mma_admitted
        normalized = bound.config_spec.normalized_config(config)
    source = bound.to_code(normalized)
    assert "_helion_warp_mma.mma_bf16(" in source
    assert "group_offsets.iterator + cutlass.Int64(" in source
    assert "tcgen05_tmem_allocator" not in source
    for layout in (
        [0, 64, 192, 384, 640],
        [0, 100, 100, 300, 640],
        [0, 64, 64, 200, 500],
    ):
        offs = torch.tensor(layout, device=DEVICE, dtype=torch.int32)
        ref = _grouped_reference(a, b, offs)
        covered = ~torch.isnan(ref)
        outs = [bound(a, b, offs) for _ in range(3)]
        torch.cuda.synchronize()
        for other in outs[1:]:
            assert torch.equal(outs[0][covered], other[covered])
        _check(outs[0][covered], ref[covered].float())


def test_grouped_row_union_keeps_the_family_in_an_aot_bundle() -> None:
    # (It has whole M tiles alone.)
    grouped = import_example("grouped_gemm").grouped_gemm_jagged.fn
    offsets = torch.tensor([0, 64, 192, 384, 640], dtype=torch.int32)
    args = _bf16(640, 128), _bf16(128, 128), offsets
    bound = _bind(grouped, *args, cute_segmented_matmul_tiling=True)
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        problem = facts._warp_mma_problem(state)
        assert problem is not None
        bound.config_spec.unversioned_aot_owner = True
        assert facts._warp_mma_problem(state) == problem


@_sm100_gpu
@pytest.mark.cuda
def test_grouped_row_union_rebinds_per_shape_and_fails_closed_off_the_family() -> None:
    """``static_shapes=False``: the family is admitted from each binding's
    hints and codegen specializes ``(total_M, G)`` under shape guards, so a
    call with another packed size or group count rebinds (fresh heuristic,
    fresh body) instead of reusing the first binding's clamps.  A shape the
    family does not run (1000 rows) rejects the pinned family strictly and
    repairs to the tcgen05 lowering, which stays correct."""
    grouped_mod = import_example("grouped_gemm")

    torch.manual_seed(0)
    b = _randn(128, 128, dtype=torch.bfloat16)
    kernel = helion.kernel(
        grouped_mod.grouped_gemm_jagged.fn, backend="cute", static_shapes=False
    )
    config = _config([32, 32, 64], 4)
    seen: dict[int, int] = {}
    for total_m, layout in (
        (640, [0, 64, 192, 384, 640]),
        (1024, [0, 100, 100, 300, 1024]),
        (768, [0, 64, 64, 200, 500, 700, 768]),
        (640, [0, 10, 300, 300, 640]),
    ):
        a = _randn(total_m, 128, dtype=torch.bfloat16)
        offs = torch.tensor(layout, device=DEVICE, dtype=torch.int32)
        bound = kernel.bind((a, b, offs))
        # One bound kernel per (total_M, G); the same shape reuses it.
        assert seen.setdefault(id(bound), total_m) == total_m
        with bound.env:
            state = bound.config_spec._cute_tcgen05_config
            assert state.warp_mma_admitted
            assert state.warp_mma_grouped_extents == (total_m, 128, 128)
            normalized = bound.config_spec.normalized_config(config)
        source = bound.to_code(normalized)
        assert "_helion_warp_mma.mma_bf16(" in source
        assert f"cutlass.Int32({total_m})" in source
        assert source.count("group_offsets.iterator + cutlass.Int64(") == len(layout)
        bound.set_config(normalized)
        out = bound(a, b, offs)
        torch.cuda.synchronize()
        ref = _grouped_reference(a, b, offs)
        covered = ~torch.isnan(ref)
        _check(out[covered], ref[covered].float())
    assert len(seen) == 3

    a = _randn(1000, 128, dtype=torch.bfloat16)
    offs = torch.tensor([0, 100, 100, 300, 1000], device=DEVICE, dtype=torch.int32)
    bound = kernel.bind((a, b, offs))
    assert id(bound) not in seen
    with bound.env:
        assert not bound.config_spec._cute_tcgen05_config.warp_mma_admitted
        with pytest.raises(helion.exc.InvalidConfig, match="not admitted"):
            bound.config_spec.normalized_config(config)
        repaired = dict(config.config)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
    assert repaired[FAMILY] == family.MATMUL_FAMILY_TCGEN05
    bound.set_config(helion.Config(**repaired))
    assert "_helion_warp_mma" not in bound.to_code(bound._config)
    out = bound(a, b, offs)
    torch.cuda.synchronize()
    ref = _grouped_reference(a, b, offs)
    covered = ~torch.isnan(ref)
    _check(out[covered], ref[covered].float())


@_sm100_gpu
@pytest.mark.cuda
def test_gelu_aux_epilogue_matches_torch() -> None:
    # The cuBLASLt GELU_AUX pattern (bias prefix, two outputs, the chain's
    # ``_gelu_erf`` helper) on the family: the exact erf on per-fragment
    # scalars against torch's gelu of the fp32 pre-activation.
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    bias = _randn(256, dtype=torch.float16)
    pre = torch.matmul(a.float(), b.float()) * 1.25 + bias.float()
    for block_sizes, warps in (([64, 16, 64], 1), ([32, 32, 128], 4)):
        (out, aux), source = _run(
            _bias_gelu_aux_gemm, (a, b, bias), _config(block_sizes, warps)
        )
        assert "gelu_erf" in source
        _check(aux, pre)
        _check(out, torch.nn.functional.gelu(pre))


@_sm100_gpu
@pytest.mark.cuda
def test_m_major_int16_cast_operand_matches_torch() -> None:
    # ``x[tile_m, tile_k].to(bf16)`` of an M-contiguous int16 A: the packets
    # are loaded as words, converted in registers into the M-major staging
    # and read by ``ldmatrix.trans``.
    example = import_example("bf16xint16_gemm")

    torch.manual_seed(0)
    x = torch.randint(-8, 9, (256, 128), device=DEVICE, dtype=torch.int16).T
    w = _randn(256, 128, dtype=torch.bfloat16)
    assert x.shape == (128, 256) and x.stride() == (1, 128)
    kernel = helion.kernel(example._int16xbf16_gemm.fn, backend="cute")
    bound = kernel.bind((x, w))
    with bound.env:
        state = bound.config_spec._cute_tcgen05_config
        assert state.warp_mma_admitted and not state.tcgen05_family_admitted
    for block_sizes, warps in (([16, 8, 128], 1), ([32, 16, 64], 2)):
        config = _config(block_sizes, warps)
        bound.set_config(config)
        with bound.env:
            normalized = bound.config_spec.normalized_config(config)
        source = bound.to_code(normalized)
        assert "_helion_warp_mma.cvt_s16x8_bf16_sts(wm_a" in source
        assert "_helion_warp_mma.ldmatrix_x4_trans(" in source
        out = bound(x, w)
        torch.cuda.synchronize()
        _check(out, torch.matmul(x.float(), w.float()))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel_fn", [_extra_root_store_after, _extra_root_store_before]
)
def test_extra_root_store_fails_closed_on_the_family(kernel_fn) -> None:
    # The family is not admitted to a kernel whose root tile loop holds a
    # store it did not match, and a config naming it is refused instead of
    # dropping that store.  The default runs both stores: the tcgen05 epilogue
    # stores ``flag`` after the K loop, and ahead of it the kernel has no
    # tcgen05 config and runs lane loops.
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    other = _randn(256, 256, dtype=torch.float16)
    kernel = helion.kernel(kernel_fn, backend="cute", static_shapes=True)
    bound = kernel.bind((a, b, other))
    after = kernel_fn is _extra_root_store_after
    with pytest.raises(
        InvalidConfig,
        match="not admitted" if after else "only supported for tcgen05-enabled",
    ):
        bound.set_config(_config([16, 8, 128], 1))
        bound(a, b, other)
    bound.set_config(bound.config_spec.default_config())
    out, flag = bound(a, b, other)
    _check(out, torch.matmul(a.float(), b.float()))
    torch.testing.assert_close(flag, other * 2, atol=0, rtol=0)


@_sm100_gpu
@pytest.mark.cuda
def test_stores_the_body_cannot_order_fail_closed_on_the_family() -> None:
    # A masked store and an aux operand that is a view of an earlier store's
    # destination: the family runs neither (it wrote the masked-off elements
    # and added the values from before the first store), and a config naming
    # it is refused: neither is a tcgen05 kernel at these arguments, whose
    # epilogue planner declines the masked store and the two stores that read
    # one accumulator. With disjoint tensors the second kernel runs on the
    # family and adds the addend.
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    ref = torch.matmul(a.float(), b.float())
    config = _config([16, 8, 128], 1)
    keep = torch.arange(256, device=DEVICE).expand(256, 256) % 2 == 0
    out = torch.full((256, 256), -1.0, device=DEVICE, dtype=torch.float16)
    masked = helion.kernel(_masked_store_gemm, backend="cute", static_shapes=True)
    with pytest.raises(InvalidConfig, match="only supported for tcgen05-enabled"):
        bound = masked.bind((a, b, keep, out))
        bound.set_config(config)
        bound(a, b, keep, out)
    assert torch.equal(out, torch.full_like(out, -1.0))
    first = torch.zeros((256, 256), device=DEVICE, dtype=torch.float32)
    kernel = helion.kernel(_store_then_add_gemm, backend="cute", static_shapes=True)
    with pytest.raises(InvalidConfig, match="only supported for tcgen05-enabled"):
        bound = kernel.bind((a, b, first, first.view_as(first)))
        bound.set_config(config)
        bound(a, b, first, first.view_as(first))
    addend = torch.randn((256, 256), device=DEVICE, dtype=torch.float32)
    result, _ = _run(_store_then_add_gemm, (a, b, first, addend), config)
    _check(result, ref + addend)
    _check(first, ref)
    # A rank-0 load ahead of a store into its storage: refused (the family
    # added the stored element); with a scale of its own it adds the scale.
    kernel = helion.kernel(_scalar_then_store_gemm, backend="cute", static_shapes=True)
    with pytest.raises(InvalidConfig, match="not admitted"):
        bound = kernel.bind((a, b, first, first[0, 0]))
        bound.set_config(config)
        bound(a, b, first, first[0, 0])
    scale = torch.full((), 3.0, device=DEVICE, dtype=torch.float32)
    result, _ = _run(_scalar_then_store_gemm, (a, b, first, scale), config)
    _check(result, ref + 3.0)
    # Two stores into views of one buffer, two columns apart: refused (warps
    # store their columns in no order between two stores). Into tensors of
    # their own, and twice into one tensor, the family stores both.
    buf = torch.zeros((256, 258), device=DEVICE, dtype=torch.float32)
    kernel = helion.kernel(_two_stores_gemm, backend="cute", static_shapes=True)
    with pytest.raises(InvalidConfig, match="not admitted"):
        bound = kernel.bind((a, b, buf[:, :256], buf[:, 2:]))
        bound.set_config(config)
        bound(a, b, buf[:, :256], buf[:, 2:])
    assert not buf.any()
    second = torch.zeros((256, 256), device=DEVICE, dtype=torch.float32)
    result, _ = _run(_two_stores_gemm, (a, b, first, second), config)
    _check(first, ref)
    _check(result, ref + 1.0)
    result, _ = _run(_store_twice_gemm, (a, b, second), config)
    _check(result, ref + 1.0)


@_sm100_gpu
@pytest.mark.cuda
def test_one_row_gemms_with_stores_the_family_declines_keep_their_plan() -> None:
    # The family is offered for one row only where it can run the kernel,
    # and these two kernels are not the family's (a masked store, an aux
    # load behind a store into what it reads): they keep the plan they have
    # without it. On the family the masked-off columns held the product, and
    # the second store added what ``first`` held at entry. Neither is a
    # tcgen05 kernel at these arguments (its planner declines the masked
    # store, for one row as for any other M, and the store whose value loads
    # what the store ahead of it wrote): both run without the pipeline.
    torch.manual_seed(0)
    a = _randn(1, 256, dtype=torch.bfloat16)
    b = _randn(256, 256, dtype=torch.bfloat16)
    ref = torch.matmul(a.float(), b.float())
    keep = (torch.arange(256, device=DEVICE) % 2 == 0).expand(1, 256).contiguous()
    out = torch.full((1, 256), -1.0, device=DEVICE, dtype=torch.bfloat16)
    masked = helion.kernel(
        _masked_store_gemm, backend="cute", static_shapes=True, autotune_effort="none"
    )
    masked(a, b, keep, out)
    torch.cuda.synchronize()
    assert torch.equal(out[~keep], torch.full_like(out[~keep], -1.0))
    _check(torch.where(keep, out.float(), ref), ref)
    for bound in masked._bound_kernels.values():
        assert RT not in bound.to_code(bound.config_spec.default_config())
    first = torch.zeros((1, 256), device=DEVICE, dtype=torch.float32)
    kernel = helion.kernel(
        _store_then_add_gemm,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    result = kernel(a, b, first, first.view_as(first))
    torch.cuda.synchronize()
    _check(result, 2 * ref)
    _check(first, ref)
    for bound in kernel._bound_kernels.values():
        code = bound.to_code(bound.config_spec.default_config())
        assert RT not in code and "tcgen05_" not in code


@_sm100_gpu
@pytest.mark.cuda
def test_in_place_residual_on_strided_output_views() -> None:
    # The output is also the residual aux: a 2-byte-offset view (element
    # loads / stores, row stride 516 B) and an 8-byte-offset view (pairs)
    # must both be read before they are written, in place, no staging copy.
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    ref = torch.matmul(a.float(), b.float())
    kernel = helion.kernel(_inplace_residual, backend="cute", static_shapes=True)
    for width, offset, block_sizes, warps in (
        (258, 1, [16, 8, 128], 1),
        (264, 4, [32, 16, 128], 2),
        (256, 0, [64, 8, 128], 4),
    ):
        full = _randn(256, width, dtype=torch.float16)
        view = full[:, offset : offset + 256]
        before = full.clone()
        bound = kernel.bind((a, b, view))
        bound.set_config(_config(block_sizes, warps))
        result = bound(a, b, view)
        torch.cuda.synchronize()
        _check(result, ref + before[:, offset : offset + 256].float())
        # Columns outside the view are untouched.
        assert torch.equal(full[:, :offset], before[:, :offset])
        assert torch.equal(full[:, offset + 256 :], before[:, offset + 256 :])


# Each tile below is a form of the partial last M tile, and each runs over
# both layouts of B: the family stages and reads an N-contiguous B and a
# K-contiguous one differently, beside the same predicated A packets.
@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("k_major", [False, True])
@pytest.mark.parametrize(
    ("shape", "block_sizes", "warps", "stages"),
    [
        # one row on a tile of its own; a 64-row tile with one row inside M
        ((65, 128, 32), [32, 32, 32], 4, 0),
        ((65, 128, 32), [64, 16, 32], 4, 0),
        # 8 rows of one 16-row tile; fewer packets than threads (16 x 32 B)
        ((72, 64, 64), [16, 16, 64], 1, 0),
        ((72, 64, 32), [16, 32, 16], 2, 0),
        # a decode GEMM of 8 rows on a K ring
        ((8, 512, 1024), [16, 32, 128], 2, 4),
        # one row (a vector times a matrix): whole K, and on a K ring
        ((1, 128, 128), [16, 16, 128], 1, 0),
        ((1, 512, 1024), [16, 32, 128], 2, 4),
        ((100, 256, 256), [64, 8, 128], 4, 0),
    ],
)
def test_partial_m_tiles_store_the_rows_inside_m(
    shape: tuple[int, int, int],
    block_sizes: list[int],
    warps: int,
    stages: int,
    k_major: bool,
) -> None:
    # The output is the first M rows of a taller buffer: the rows of the
    # last M tile past M store nothing (the buffer's rows past M keep their
    # values) and issue no A packet.
    m, n, k = shape
    torch.manual_seed(0)
    a = _randn(m, k, dtype=torch.bfloat16)
    b = _randn(k, n, dtype=torch.bfloat16)
    if k_major:
        b = _k_major(b)
    full = _randn(m + 64, n, dtype=torch.bfloat16)
    keep = full[m:].clone()
    config = _warp_config(block_sizes, warps, **({STAGES: stages} if stages else {}))
    out, source = _run(_gemm_into_first_rows, (a, b, full), config)
    assert "wm_pin = " in source
    _check(out[:m], torch.matmul(a.float(), b.float()))
    assert torch.equal(out[m:], keep)


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("k_major", [False, True])
def test_partial_m_tiles_of_an_m_major_a_store_the_rows_inside_m(
    k_major: bool,
) -> None:
    # An M-contiguous A (the transposed view of a row-major matrix): 80
    # rows on 64-row tiles are a whole tile and one of a single 16-row
    # atom, whose packets past M (eight rows of M each) are not issued.
    m, n, k = 80, 64, 128
    torch.manual_seed(0)
    a = _randn(k, m, dtype=torch.bfloat16).T
    b = _randn(k, n, dtype=torch.bfloat16)
    if k_major:
        b = _k_major(b)
    full = _randn(m + 64, n, dtype=torch.bfloat16)
    keep = full[m:].clone()
    out, source = _run(
        _gemm_into_first_rows, (a, b, full), _warp_config([64, 16, 64], 4)
    )
    assert "wm_pin = wm_m0 + wm_pch * 8 < 80" in source
    assert "_helion_warp_mma.ldmatrix_x4_trans(" in source
    _check(out[:m], torch.matmul(a.float(), b.float()))
    assert torch.equal(out[m:], keep)


@_sm100_gpu
@pytest.mark.cuda
def test_partial_m_tiles_read_their_aux_rows_inside_m() -> None:
    # A residual tile and a bias row on a partial last M tile: the per-row
    # aux reads of the rows past M take the last row (the residual's rows
    # past M are NaN here and must reach no stored element).
    torch.manual_seed(0)
    m, n, k = 72, 64, 64
    a = _randn(m, k, dtype=torch.bfloat16)
    b = _randn(k, n, dtype=torch.bfloat16)
    ref = torch.matmul(a.float(), b.float())
    full = torch.full((m + 32, n), float("nan"), device=DEVICE, dtype=torch.bfloat16)
    full[:m] = _randn(m, n, dtype=torch.bfloat16)
    before = full.clone()
    kernel = helion.kernel(_inplace_residual, backend="cute", static_shapes=True)
    for block_sizes, warps, aux_load in (
        ([32, 32, 64], 4, family.WARP_MMA_AUX_LOAD_ENTRY),
        ([64, 16, 64], 4, STAGED),
    ):
        full.copy_(before)
        view = full[:m]
        bound = kernel.bind((a, b, view))
        bound.set_config(_warp_config(block_sizes, warps, **{AUX_LOAD: aux_load}))
        result = bound(a, b, view)
        torch.cuda.synchronize()
        _check(result, ref + before[:m].float())
        assert torch.isnan(full[m:]).all()
    bias = _randn(n, dtype=torch.bfloat16)
    out, _ = _run(_row_bias_gemm, (a, b, bias), _config([32, 32, 64], 4))
    _check(out, ref + bias.float())


@_sm100_gpu
@pytest.mark.cuda
def test_partial_m_tiles_of_a_batch_match_torch() -> None:
    torch.manual_seed(0)
    a = _randn(4, 72, 128, dtype=torch.bfloat16)
    b = _randn(4, 128, 128, dtype=torch.bfloat16)
    out, _ = _run(batched_gemm, (a, b), _config([1, 32, 32, 128], 4))
    _check(out, torch.bmm(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_sliced_output_leaves_the_rest() -> None:
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    full = _randn(256, 512, dtype=torch.float16)
    keep = full[:, 256:].clone()
    kernel = helion.kernel(_sliced_output, backend="cute", static_shapes=True)
    bound = kernel.bind((a, b, full))
    bound.set_config(_config([16, 8, 128], 1))
    result = bound(a, b, full)
    torch.cuda.synchronize()
    _check(result[:, :256], torch.matmul(a.float(), b.float()))
    assert torch.equal(result[:, 256:], keep)


@_sm100_gpu
@pytest.mark.cuda
def test_bf16xint16_materialized_operand_on_the_family() -> None:
    # The fissioned bf16 x int16 example: region 1 is a plain bf16 GEMM over
    # the materialized operand, admitted (and seeded) at (128, 256, 128).
    example = import_example("bf16xint16_gemm")

    torch.manual_seed(0)
    x = _randn(128, 256, dtype=torch.bfloat16)
    w = torch.randint(-(2**15), 2**15 - 1, (256, 128), device=DEVICE, dtype=torch.int16)
    kernel = helion.kernel(
        example._bf16xint16_gemm.fn, backend="cute", static_shapes=True
    )
    bound = kernel.bind((x, w))
    with bound.env:
        seed_configs = [
            seed
            for seed in seeds.autotune_seed_configs(
                bound.config_spec._cute_tcgen05_config
            )
            if seed.config.get(FAMILY) == family.MATMUL_FAMILY_WARP_MMA
        ]
    assert seed_configs
    ref = torch.matmul(x.float(), w.to(torch.bfloat16).float())
    for seed in seed_configs[:3]:
        bound = kernel.bind((x, w))
        bound.set_config(seed)
        with bound.env:
            normalized = bound.config_spec.normalized_config(seed)
        source = bound.to_code(normalized)
        assert "_helion_warp_mma.mma_bf16(" in source
        out = bound(x, w)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


# One ring per warp count and K chunk, each shorter than its K loop (K = 1024):
# the refill slots, the tail waits and both B layouts.
RING_TILES = [
    ([16, 32, 128], 2, 4),
    ([32, 16, 64], 2, 3),
    ([16, 8, 128], 1, 2),
    ([32, 32, 64], 4, 6),
]


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("k_major", [False, True])
@pytest.mark.parametrize(("block_sizes", "warps", "stages"), RING_TILES)
def test_ring_gemm_matches_torch(
    k_major: bool, block_sizes: list[int], warps: int, stages: int
) -> None:
    # A short GEMM past the latency-bound regime's whole-K staging: 32 rows
    # against K = 1024 on a K ring.
    torch.manual_seed(0)
    a = _randn(32, 1024, dtype=torch.bfloat16)
    b = _randn(1024, 256, dtype=torch.bfloat16)
    if k_major:
        b = _k_major(b)
    config = _warp_config(block_sizes, warps, **{STAGES: stages})
    out, source = _run(_ordinary_gemm, (a, b), config)
    chunks = 1024 // block_sizes[2]
    assert source.count("cute.arch.cp_async_commit_group()") == chunks
    assert f"cute.arch.cp_async_wait_group({stages - 1})" in source
    assert f"cute.arch.cp_async_wait_group({chunks - 1})" not in source
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("policy", ["evict_first", "evict_last"])
def test_ring_gemm_with_hinted_packets_matches_torch(policy: str) -> None:
    # The operand policies ride the packets as hinted cp.async, which the
    # launcher verifies in the kernel's SASS before the first launch.
    skip_unless_nvdisasm_runs()
    torch.manual_seed(0)
    a = _randn(16, 1024, dtype=torch.bfloat16)
    b = _k_major(_randn(1024, 256, dtype=torch.bfloat16))
    config = _warp_config(
        [16, 32, 128],
        2,
        **{STAGES: 4, "tcgen05_l2_policy_a": policy, "tcgen05_l2_policy_b": policy},
    )
    out, source = _run(_ordinary_gemm, (a, b), config)
    assert f"wm_pol_a = _helion_warp_mma.l2_policy_{policy}()" in source
    assert f"wm_pol_b = _helion_warp_mma.l2_policy_{policy}()" in source
    assert "_helion_warp_mma.cp_async_16(" not in source
    assert "._helion_cute_sass_checks = ('hinted_cp_async',)" in source
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_grouped_row_union_runs_on_a_ring() -> None:
    grouped_mod = import_example("grouped_gemm")

    torch.manual_seed(0)
    a = _randn(640, 128, dtype=torch.bfloat16)
    b = _randn(128, 128, dtype=torch.bfloat16)
    offsets = torch.tensor([0, 100, 100, 300, 640], device=DEVICE, dtype=torch.int32)
    kernel = helion.kernel(
        grouped_mod.grouped_gemm_jagged.fn, backend="cute", static_shapes=False
    )
    bound = kernel.bind((a, b, offsets))
    config = _warp_config([32, 32, 32], 4, **{STAGES: 2})
    bound.set_config(config)
    with bound.env:
        normalized = bound.config_spec.normalized_config(config)
    assert normalized.config[STAGES] == 2
    source = bound.to_code(normalized)
    assert "_helion_warp_mma.mma_bf16(" in source
    assert "alloc_smem(cutlass.Uint8, 8192, alignment=128)" in source
    out = bound(a, b, offsets)
    torch.cuda.synchronize()
    ref = _grouped_reference(a, b, offsets)
    covered = ~torch.isnan(ref)
    _check(out[covered], ref[covered].float())


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_staged_bias_row_matches_torch(dtype: torch.dtype) -> None:
    # An input bias row (pair-aligned) of each aux dtype, staged.
    torch.manual_seed(0)
    a = _randn(256, 256, dtype=torch.float16)
    b = _randn(256, 256, dtype=torch.float16)
    bias = _randn(256, dtype=dtype)
    config = _warp_config([32, 16, 128], 2, **{AUX_LOAD: STAGED})
    out, source = _run(_row_bias_gemm, (a, b, bias), config)
    assert "_helion_warp_mma.cp_async_4(wm_s_x + " in source
    assert "ldg_" not in _kernel_body(source)
    _check(out, torch.matmul(a.float(), b.float()) + bias.float())


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("offset", [0, 1, 2, 3])
def test_staged_closure_bias_at_every_alignment_matches_torch(offset: int) -> None:
    # A captured bias row at each 2-byte offset from a 4-byte boundary, the
    # last one ending at the last element of its buffer: the copied words
    # hold the pair wherever it sits, on a ring of four chunks, and no word
    # reaches past the row (at an odd offset the threads of its first and
    # last pair load their elements instead: the word around the row's last
    # element would end two bytes past the buffer).
    torch.manual_seed(0)
    a = _randn(16, 1024, dtype=torch.bfloat16)
    b = _k_major(_randn(1024, 256, dtype=torch.bfloat16))
    storage = _randn(256 + 3, dtype=torch.bfloat16)
    bias = storage[offset : offset + 256]
    config = _warp_config([16, 32, 128], 2, **{STAGES: 4, AUX_LOAD: STAGED})
    out, source = _run(
        _gemm_with_epilogue, (a, b, _closure_bias_epilogue(bias)), config
    )  # pyrefly: ignore[bad-argument-type]
    assert "wm_xr0 = cutlass.Int32(wm_xa0 & 2)" in source
    kernel = _kernel_body(source)
    assert "_helion_warp_mma.cp_async_4(" not in kernel
    assert kernel.count("ldg_") == kernel.count(
        "_helion_warp_mma.ldg_bf16_as_f32_pred("
    )
    _check(out, torch.matmul(a.float(), b.float()) + bias.float())


@_sm100_gpu
@pytest.mark.cuda
def test_staged_residual_tiles_match_torch() -> None:
    torch.manual_seed(0)
    a = _randn(192, 256, dtype=torch.float16)
    b = _randn(256, 128, dtype=torch.float16)
    residual = _randn(192, 128, dtype=torch.float16)
    config = _warp_config([16, 16, 128], 1, **{AUX_LOAD: STAGED})
    out, source = _run(_relu_residual_gemm, (a, b, residual), config)
    assert "ldg_" not in _kernel_body(source)
    ref = torch.relu(torch.matmul(a.float(), b.float()) + residual.float())
    _check(out, ref)
    # In place, through a 2-byte-offset view (element stores, word copies)
    # and a pair-aligned one: every CTA reads its tile before it writes it.
    square = _randn(256, 256, dtype=torch.float16)
    left = _randn(256, 256, dtype=torch.float16)
    ref = torch.matmul(left.float(), square.float())
    kernel = helion.kernel(_inplace_residual, backend="cute", static_shapes=True)
    for width, offset, block_sizes, warps in (
        (258, 1, [16, 8, 128], 1),
        (264, 4, [32, 16, 128], 2),
    ):
        full = _randn(256, width, dtype=torch.float16)
        view = full[:, offset : offset + 256]
        before = full.clone()
        bound = kernel.bind((left, square, view))
        bound.set_config(_warp_config(block_sizes, warps, **{AUX_LOAD: STAGED}))
        result = bound(left, square, view)
        torch.cuda.synchronize()
        _check(result, ref + before[:, offset : offset + 256].float())
        assert torch.equal(full[:, :offset], before[:, :offset])
        assert torch.equal(full[:, offset + 256 :], before[:, offset + 256 :])


# Each row below is a form of the split (the warps of an atom, the ring,
# the tile's own warps), and each runs over both layouts of B: the deal
# moves the step offset of a K-contiguous B and the staged rows of an
# N-contiguous one.
@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("k_major", [False, True])
@pytest.mark.parametrize(
    ("dtype", "shape", "block_sizes", "warps", "stages", "k_split"),
    [
        # a short M on a K ring: two atoms a warp, two and four K-split warps
        (torch.bfloat16, (16, 256, 1024), [16, 32, 128], 2, 4, 2),
        (torch.bfloat16, (16, 256, 1024), [16, 32, 128], 2, 4, 4),
        # one warp's atom on four warps; fewer B packets than threads
        (torch.float16, (16, 256, 1024), [16, 8, 64], 1, 6, 4),
        # the whole K at entry on sixteen warps
        (torch.float16, (64, 128, 256), [64, 64, 64], 8, 0, 2),
        # a partial last M tile, and one row
        (torch.bfloat16, (72, 64, 64), [16, 16, 64], 1, 0, 2),
        (torch.bfloat16, (1, 256, 1024), [16, 32, 128], 2, 4, 2),
    ],
)
def test_k_split_gemm_matches_torch(
    dtype: torch.dtype,
    shape: tuple[int, int, int],
    block_sizes: list[int],
    warps: int,
    stages: int,
    k_split: int,
    k_major: bool,
) -> None:
    m, n, k = shape
    torch.manual_seed(0)
    a = _randn(m, k, dtype=dtype)
    b = _randn(k, n, dtype=dtype)
    if k_major:
        b = _k_major(b)
    overrides = {K_SPLIT: k_split, **({STAGES: stages} if stages else {})}
    out, source = _run(
        _ordinary_gemm, (a, b), _warp_config(block_sizes, warps, **overrides)
    )
    assert f"wm_ks = wm_warp // {warps}" in source
    assert _plan(source)["threads"] == 32 * warps * k_split
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("shape", "block_sizes", "warps"),
    [
        ((65536, 16, 16), [64, 16, 16], 4),
        ((20488, 32, 64), [64, 32, 64], 2),
        ((4096, 24, 1024), [32, 8, 128], 1),
        ((7, 65536, 16), [16, 64, 16], 2),
        ((24, 20000, 1024), [32, 32, 64], 2),
    ],
)
def test_a_grid_of_few_rows_or_columns_matches_torch(
    shape: tuple[int, int, int], block_sizes: list[int], warps: int
) -> None:
    # (more tiles than SMs, and a last one of 8 rows, or all with fewer rows than a tile)
    m, n, k = shape
    torch.manual_seed(0)
    a, b = _randn(m, k, dtype=torch.bfloat16), _randn(k, n, dtype=torch.bfloat16)
    out, _ = _run(_ordinary_gemm, (a, b), _config(block_sizes, warps))
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
def test_k_split_gemm_of_an_m_major_a_matches_torch() -> None:
    torch.manual_seed(0)
    a = _randn(256, 64, dtype=torch.float16).T
    b = _randn(256, 128, dtype=torch.float16)
    config = _warp_config([32, 16, 64], 2, **{K_SPLIT: 2})
    out, source = _run(_ordinary_gemm, (a, b), config)
    assert f"{RT}.ldmatrix_x4_trans(" in source and "wm_ks" in source
    _check(out, torch.matmul(a.float(), b.float()))


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("k_split", [2, 4])
def test_k_split_fp8_gemm_matches_scaled_mm(k_split: int) -> None:
    torch.manual_seed(0)
    x = (torch.randn(16, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
    y = (torch.randn(1024, 256, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
    y = _k_major(y)
    config = _warp_config([16, 16, 128], 2, **{STAGES: 4, K_SPLIT: k_split})
    out, source = _run(_fp8_gemm, (x, y), config)
    assert source.count(f"{RT}.mma_e4m3(") == 8 * (4 // k_split)
    ref = torch.matmul(x.float(), y.float())
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=5e-2)


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("aux_load", list(family.WARP_MMA_AUX_LOADS))
def test_k_split_bias_row_epilogue_matches_torch(aux_load: str) -> None:
    # Every K-split warp loads the bias row and runs the epilogue on the
    # whole sum; the first one stores.
    torch.manual_seed(0)
    a = _randn(16, 1024, dtype=torch.bfloat16)
    b = _k_major(_randn(1024, 256, dtype=torch.bfloat16))
    bias = _randn(256, dtype=torch.bfloat16)
    config = _warp_config(
        [16, 32, 128], 2, **{STAGES: 4, K_SPLIT: 2, AUX_LOAD: aux_load}
    )
    out, _source_text = _run(_row_bias_gemm, (a, b, bias), config)
    _check(out, torch.matmul(a.float(), b.float()) + bias.float())


@_sm100_gpu
@pytest.mark.cuda
def test_k_split_batched_gemm_with_hinted_packets_matches_torch() -> None:
    skip_unless_nvdisasm_runs()
    torch.manual_seed(0)
    a = _randn(4, 64, 128, dtype=torch.float16)
    b = _randn(4, 128, 128, dtype=torch.float16)
    config = _warp_config(
        [1, 32, 32, 64],
        4,
        **{
            K_SPLIT: 2,
            "tcgen05_l2_policy_a": "evict_last",
            "tcgen05_l2_policy_b": "evict_last",
        },
    )
    out, source = _run(batched_gemm, (a, b), config)
    assert "._helion_cute_sass_checks = ('hinted_cp_async',)" in source
    assert _plan(source)["threads"] == 256
    _check(out, torch.bmm(a.float(), b.float()))


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_simt_gemv_sm100_gpu_parity() -> None:
    """Verify SM100 numerical parity for cute_matmul_family='simt_gemv' across
    M in {1, 3, 4}, bf16/fp16, and both range_constexpr (K=4096) and unroll=4
    (K=8192) loops."""
    torch.manual_seed(0)
    kernel = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    for m_val, n_val, k_val, dtype in (
        (1, 6144, 4096, torch.bfloat16),
        (3, 2048, 4096, torch.float16),
        (4, 1024, 8192, torch.bfloat16),
    ):
        x = _randn(m_val, k_val, dtype=dtype)
        w = _randn(n_val, k_val, dtype=dtype).t()
        bound = kernel._bind_isolated((x, w))
        assert bound.config_spec.tcgen05.simt_gemv_admitted
        gv_seed = next(
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get(FAMILY) == family.MATMUL_FAMILY_SIMT_GEMV
        )
        src = bound.to_code(gv_seed)
        assert "_cute_simt_gemv_ld16_evict_first" in src
        fn_gv = bound.compile_config(gv_seed)
        out = fn_gv(x, w)
        torch.cuda.synchronize()
        ref = torch.matmul(x.float(), w.float()).to(dtype)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)
        if m_val == 4 and dtype is torch.bfloat16:
            # Launch contract enforces compiled dtypes, M/K/N sizes, and 16-byte
            # operand base alignment on raw compile_config calls.
            with pytest.raises(BackendUnsupported, match="dtype|type|BFloat16"):
                fn_gv(x.to(torch.float16), w.to(torch.float16))
            with pytest.raises(BackendUnsupported, match="size|shape|layout|extent"):
                fn_gv(x[:1], w)
            w_misaligned = (
                torch.randn(n_val * k_val + 1, device=w.device, dtype=w.dtype)[1:]
                .view(n_val, k_val)
                .t()
            )
            with pytest.raises(BackendUnsupported, match="16-byte aligned"):
                fn_gv(x, w_misaligned)
