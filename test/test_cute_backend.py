from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from dataclasses import dataclass
import functools
import gc
import importlib
import inspect
import logging
import math
import os
from pathlib import Path
import re
import struct
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import ClassVar
from typing import cast
from unittest.mock import patch
import weakref

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import flash_knobs
from helion._compiler.cute.attention_plan import DENSE_SCORE_KIND
from helion._compiler.cute.attention_plan import causal_score_plan
from helion._compiler.cute.autotune.flash_surface import enable_cute_flash_search
from helion._compiler.cute.device_state import Tcgen05GroupedSchedulerMode
from helion._compiler.cute.flash_policy import get_flash_target_policy
from helion._compiler.cute.flash_tuning import FlashPackedExp2Mode
from helion._compiler.cute.flash_tuning import FlashSoftmaxLowering
from helion._compiler.cute.reduce_routing import use_interleaved_shared_reduce
from helion._compiler.cute.reduce_routing import use_strided_warp_reduce
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.tcgen05_config import CuteTcgen05Config
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import tcgen05_rowvec_stage_smem_bytes
from helion._compiler.device_ir import DeviceIR
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import default_cute_mma_support
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import two_residual_aux
from helion._testing.cute_dense_tcgen05 import bias_residual_mm_into
from helion._testing.cute_dense_tcgen05 import matmul_colvec_transposed
from helion._testing.cute_dense_tcgen05 import matmul_residual_transposed
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.exc import BackendUnsupported
from helion.exc import CuteBackendUnavailable
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime import default_cute_launcher
from helion.runtime.cute import flash_document
from helion.runtime.cute import launch_descriptor
from helion.runtime.cute import launcher as cute_launcher
from helion.runtime.cute.host_wrappers.grouped_static import (
    grouped_static_active_clusters,
)
from helion.runtime.cute.launcher import _ensure_cute_dsl_arch_env
from helion.runtime.cute.launcher import _get_compiled_cute_launcher

if TYPE_CHECKING:
    from collections.abc import Hashable
    from collections.abc import Sequence
    from typing_extensions import Self

    from helion._compiler.device_function import DeviceFunction
    from helion.runtime.kernel import Kernel

cutlass = pytest.importorskip("cutlass")
cute = pytest.importorskip("cutlass.cute")

mma_support = importlib.import_module("helion._compiler.cute.mma_support")
get_cute_mma_support = mma_support.get_cute_mma_support
_reduce_helpers = importlib.import_module("helion._compiler.cute.reduce_helpers")
_cute_grouped_reduce_shared_tree = _reduce_helpers._cute_grouped_reduce_shared_tree
_cute_grouped_reduce_shared_two_stage = (
    _reduce_helpers._cute_grouped_reduce_shared_two_stage
)
_cute_flash = importlib.import_module("helion._compiler.cute.cute_flash")
_cute_backend = importlib.import_module("helion._compiler.cute.backend")
_attention_match = importlib.import_module(
    "helion._compiler.cute.analysis.attention_match"
)
flash_fa4_shared_storage = importlib.import_module(
    "helion._compiler.cute._flash_runtime"
).flash_fa4_shared_storage
resolve_flash_config = _cute_flash.resolve_flash_config


# The scoped correction epilogue staging the pair's 256-row accumulator.
_SCOPED_CORR_EPI_2CTA = re.compile(
    r"fa4_correction_epilogue_to_smem_scoped\((?:[^()]|\([^()]*\))*use_2cta_instrs=True\)"
)


def _batched_tcgen05_two_cta_config(*, cluster_n: int = 1) -> helion.Config:
    return helion.Config(
        block_sizes=[1, 256, 256, 64],
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=cluster_n,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
    )


def _leading_tcgen05_direct_entry_config() -> helion.Config:
    return helion.Config(
        block_sizes=[1, 256, 256, 64],
        indexing=["tensor_descriptor"] * 3,
        l2_groupings=[1],
        num_warps=8,
        num_stages=4,
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=6,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=4,
        tcgen05_num_epi_warps=4,
        tcgen05_l2_swizzle_size=1,
        tcgen05_persistence_model="static_persistent",
        tcgen05_layout_strategy="explicit_epi_tile",
        tcgen05_layout_overrides_epi_tile_m=128,
        tcgen05_layout_overrides_epi_tile_n=32,
        tcgen05_layout_overrides_d_store_box_n=32,
        tcgen05_flat_role_coordinates=True,
        tcgen05_tvm_ffi_launch=True,
    )


@helion.kernel(backend="cute")
def cute_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = torch.broadcast_tensors(x, y)
    out = torch.empty(
        x.shape,
        dtype=torch.promote_types(x.dtype, y.dtype),
        device=x.device,
    )
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(backend="cute")
def cute_add3(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile] + z[tile]
    return out


@helion.kernel(backend="cute")
def cute_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] * y[tile]
    return out


@helion.kernel(backend="cute")
def cute_relu(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.relu(x[tile])
    return out


@helion.kernel(backend="cute")
def cute_sin(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sin(x[tile])
    return out


@helion.kernel(backend="cute")
def cute_sigmoid(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sigmoid(x[tile])
    return out


@helion.kernel(backend="cute")
def cute_sigmoid_multiply_add(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sigmoid(x[tile]) * 2.0 + 1.0
    return out


@helion.kernel(backend="cute")
def cute_pointwise_chain(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sigmoid(torch.sin(torch.relu(x[tile] * y[tile])))
    return out


@helion.kernel(backend="cute")
def cute_minimum_maximum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.minimum(torch.maximum(x[tile], y[tile]), x[tile])
    return out


@helion.kernel(backend="cute")
def cute_sign(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sign(x[tile])
    return out


@helion.kernel(backend="cute")
def cute_cancelling_math(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, *x.shape], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size()):
        value = x[tile]
        out[0, tile] = torch.erfc(value)
        out[1, tile] = torch.expm1(value)
        out[2, tile] = torch.log1p(value)
        out[3, tile] = torch.exp2(value)
    return out


@helion.kernel(backend="cute")
def cute_hypot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, *x.shape], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size()):
        value = torch.hypot(x[tile], y[tile])
        out[0, tile] = value
        out[1, tile] = value + y[tile]
    return out


def _exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.exp(x[tile])
    return out


cute_exp = helion.kernel(backend="cute")(_exp)
cute_exp_fast_math = helion.kernel(backend="cute", fast_math=True)(_exp)


@helion.kernel(backend="cute")
def cute_modulus(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, *x.shape], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size()):
        value = x[tile]
        divisor = y[tile]
        out[0, tile] = torch.remainder(value, divisor)
        out[1, tile] = torch.fmod(value, divisor)
        out[2, tile] = value % -3
        out[3, tile] = torch.fmod(value, -3)
    return out


@helion.kernel(backend="cute")
def cute_frac(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.frac(x[tile])
    return out


@helion.kernel(backend="cute")
def cute_hyperbolic(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, *x.shape], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size()):
        value = x[tile]
        out[0, tile] = torch.sinh(value)
        out[1, tile] = torch.cosh(value)
        out[2, tile] = torch.asinh(value)
        out[3, tile] = torch.acosh(value)
        out[4, tile] = torch.atanh(value)
    return out


@helion.kernel(backend="cute")
def cute_rounding(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, *x.shape], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(x.size()):
        value = x[tile_m, tile_n]
        out[0, tile_m, tile_n] = torch.floor(value)
        out[1, tile_m, tile_n] = torch.ceil(value)
        out[2, tile_m, tile_n] = torch.trunc(value)
        out[3, tile_m, tile_n] = torch.round(value)
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def cute_affine_scalar_args(
    x: torch.Tensor,
    scale: int,
    bias: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] * scale + bias
    return out


@helion.kernel(backend="cute")
def cute_device_loop_add_one(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] + 1
    return out


@helion.kernel(backend="cute")
def cute_flattened_device_loop_add_one(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    b, m, n = x.size()
    for tile_b in hl.tile(b):
        for tile_m, tile_n in hl.tile([m, n]):
            out[tile_b, tile_m, tile_n] = x[tile_b, tile_m, tile_n] + 1
    return out


@helion.kernel(backend="cute")
def cute_row_sum(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = x[tile_n, :].sum(-1)
    return out


@helion.kernel(backend="cute")
def cute_normalize_by_sum(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        row_sum = x[tile_n, :].sum(-1)
        out[tile_n, :] = x[tile_n, :] / row_sum[:, None]
    return out


@helion.kernel(backend="cute")
def cute_normalize_by_sum_fp32_cast(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        vals = x[tile_n, :].to(torch.float32)
        row_sum = vals.sum(-1)
        out[tile_n, :] = (vals / row_sum[:, None]).to(x.dtype)
    return out


@helion.kernel(backend="cute")
def cute_row_centered(x: torch.Tensor) -> torch.Tensor:
    n, m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        row_sum = hl.zeros([tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m):
            row_sum = row_sum + x[tile_n, tile_m].to(torch.float32).sum(dim=1)
        row_mean = row_sum / m
        for tile_m in hl.tile(m):
            vals = x[tile_n, tile_m].to(torch.float32)
            out[tile_n, tile_m] = (vals - row_mean[:, None]).to(x.dtype)
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def cute_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    n, m = x.size()
    out = torch.empty_like(x)
    hl.specialize(m)
    for tile_n in hl.tile(n):
        vals = x[tile_n, :].to(torch.float32)
        mean_sq = torch.mean(vals * vals, dim=-1)
        inv_rms = torch.rsqrt(mean_sq + eps)
        out[tile_n, :] = (vals * inv_rms[:, None] * weight[:].to(torch.float32)).to(
            x.dtype
        )
    return out


@helion.kernel(backend="cute")
def cute_row_max(x: torch.Tensor) -> torch.Tensor:
    n, m = x.size()
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
        for tile_m in hl.tile(m):
            vals = x[tile_n, tile_m].to(torch.float32)
            row_max = torch.maximum(row_max, torch.amax(vals, dim=1))
        out[tile_n] = row_max
    return out


@helion.kernel(backend="cute")
def cute_row_min(x: torch.Tensor) -> torch.Tensor:
    n, m = x.size()
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row_min = hl.full([tile_n], float("inf"), dtype=torch.float32)
        for tile_m in hl.tile(m):
            vals = x[tile_n, tile_m].to(torch.float32)
            row_min = torch.minimum(row_min, torch.amin(vals, dim=1))
        out[tile_n] = row_min
    return out


@helion.kernel(backend="cute")
def cute_row_prod(x: torch.Tensor) -> torch.Tensor:
    n, m = x.size()
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row_prod = hl.full([tile_n], 1.0, dtype=torch.float32)
        for tile_m in hl.tile(m):
            vals = x[tile_n, tile_m].to(torch.float32)
            row_prod = row_prod * torch.prod(vals, dim=1)
        out[tile_n] = row_prod
    return out


@cute.kernel
def cute_shared_tree_reduce_max(inp, out):
    lane = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(
        cute.arch.thread_idx()[1]
    ) * cutlass.Int32(3)
    lane_in_group = lane % 48
    lane_mod_pre = lane_in_group % 3
    reduce_idx = lane_in_group // 3
    result = _cute_grouped_reduce_shared_tree(
        inp[lane_mod_pre, reduce_idx],
        "max",
        cutlass.Float32(float("-inf")),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=3,
        group_span=48,
        num_threads=48,
        group_count=1,
    )
    if lane_in_group < 3:
        out[lane_in_group] = result


@cute.kernel
def cute_shared_tree_sums(inp, out):
    block = cute.arch.block_idx()[0]
    row = cutlass.Int32(cute.arch.thread_idx()[0])
    column = cutlass.Int32(cute.arch.thread_idx()[1])
    lane = row + column * cutlass.Int32(3)
    result = _cute_grouped_reduce_shared_tree(
        inp[block, row, column],
        "sum",
        cutlass.Float32(0.0),
        lane,
        lane,
        row,
        pre=3,
        group_span=48,
        num_threads=48,
        group_count=1,
    )
    if column == 0:
        out[block, row] = result


@cute.kernel
def cute_shared_tree_reduce_min(inp, out):
    lane = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(
        cute.arch.thread_idx()[1]
    ) * cutlass.Int32(3)
    lane_in_group = lane % 48
    lane_mod_pre = lane_in_group % 3
    reduce_idx = lane_in_group // 3
    result = _cute_grouped_reduce_shared_tree(
        inp[lane_mod_pre, reduce_idx],
        "min",
        cutlass.Float32(float("inf")),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=3,
        group_span=48,
        num_threads=48,
        group_count=1,
    )
    if lane_in_group < 3:
        out[lane_in_group] = result


@cute.kernel
def cute_shared_tree_reduce_prod(inp, out):
    lane = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(
        cute.arch.thread_idx()[1]
    ) * cutlass.Int32(3)
    lane_in_group = lane % 48
    lane_mod_pre = lane_in_group % 3
    reduce_idx = lane_in_group // 3
    result = _cute_grouped_reduce_shared_tree(
        inp[lane_mod_pre, reduce_idx],
        "prod",
        cutlass.Float32(1.0),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=3,
        group_span=48,
        num_threads=48,
        group_count=1,
    )
    if lane_in_group < 3:
        out[lane_in_group] = result


@cute.kernel
def cute_shared_tree_matmul_sum(lhs, rhs, out):
    lane = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(
        cute.arch.thread_idx()[1]
    ) * cutlass.Int32(3)
    lane_in_group = lane % 48
    row = lane_in_group % 3
    reduce_idx = lane_in_group // 3
    product = lhs[row, reduce_idx] * rhs[reduce_idx, cutlass.Int32(0)]
    result = _cute_grouped_reduce_shared_tree(
        product,
        "sum",
        cutlass.Float32(0.0),
        lane,
        lane_in_group,
        row,
        pre=3,
        group_span=48,
        num_threads=48,
        group_count=1,
    )
    if lane_in_group < 3:
        out[row, cutlass.Int32(0)] = result


@cute.kernel
def cute_interleaved_reduce_sum(
    inp, out, pre: cutlass.Constexpr[int], span: cutlass.Constexpr[int]
):
    """``pre`` interleaved siblings per ``span``-thread group, two groups:
    thread ``t`` of group ``g`` holds ``inp[g, t % pre, t // pre]``."""
    lane = cutlass.Int32(cute.arch.thread_idx()[0])
    lane_in_group = lane % span
    lane_mod_pre = lane_in_group % pre
    group = lane // span
    result = _cute_grouped_reduce_shared_two_stage(
        inp[group, lane_mod_pre, lane_in_group // pre],
        "sum",
        cutlass.Float32(0.0),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=pre,
        group_span=span,
        group_count=2,
    )
    out[group, lane_mod_pre, lane_in_group // pre] = result


@cute.kernel
def cute_interleaved_reduce_max(
    inp, out, pre: cutlass.Constexpr[int], span: cutlass.Constexpr[int]
):
    lane = cutlass.Int32(cute.arch.thread_idx()[0])
    lane_in_group = lane % span
    lane_mod_pre = lane_in_group % pre
    group = lane // span
    result = _cute_grouped_reduce_shared_two_stage(
        inp[group, lane_mod_pre, lane_in_group // pre],
        "max",
        cutlass.Float32(float("-inf")),
        lane,
        lane_in_group,
        lane_mod_pre,
        pre=pre,
        group_span=span,
        group_count=2,
    )
    out[group, lane_mod_pre, lane_in_group // pre] = result


# ``(pre, span)`` of the strided warp reduce test: siblings across a whole
# warp and a sub-warp span, then one lane per sibling, which keeps the masked
# passes (``use_strided_warp_reduce``).
_STRIDED_WARP_PAIRS = ((2, 32), (4, 32), (16, 32), (4, 16), (8, 8))
# Each reduction type (a launch takes its index) and its identity, built in
# the kernel.
_STRIDED_WARP_REDUCTIONS = (
    ("sum", lambda: cutlass.Float32(0.0)),
    ("max", lambda: cutlass.Float32(float("-inf"))),
    ("min", lambda: cutlass.Float32(float("inf"))),
    ("prod", lambda: cutlass.Float32(1.0)),
    ("any", lambda: cutlass.Int32(0)),
)


@cute.jit
def _strided_warp_reduce_rows(
    inp,
    out,
    ref,
    reduction: cutlass.Constexpr[int],
    fp32_redux: cutlass.Constexpr[int],
):
    """Row ``k`` reduces with the ``k``-th ``(pre, span)``: ``out`` by the
    warp dispatcher, ``ref`` by one masked pass per sibling of the warp
    reduction the dispatcher would otherwise run."""
    lane = cutlass.Int32(cute.arch.thread_idx()[0])
    reduction_type, identity = _STRIDED_WARP_REDUCTIONS[reduction]
    warp_op, _ = _reduce_helpers._resolve_ops(
        reduction_type, fp32_redux=bool(fp32_redux)
    )
    for k in cutlass.range_constexpr(len(_STRIDED_WARP_PAIRS)):
        pre, span = _STRIDED_WARP_PAIRS[k]
        out[k, lane] = _reduce_helpers._cute_grouped_reduce_warp(
            inp[k, lane],
            reduction_type,
            identity(),
            lane,
            pre=pre,
            group_span=span,
            fp32_redux=bool(fp32_redux),
        )
        ref[k, lane] = _reduce_helpers._cute_grouped_reduce_warp_body(
            inp[k, lane], warp_op, identity(), lane, pre=pre, group_span=span
        )


@cute.kernel
def cute_strided_warp_reduce(
    inp,
    out,
    ref,
    reduction: cutlass.Constexpr[int],
    fp32_redux: cutlass.Constexpr[int],
):
    _strided_warp_reduce_rows(inp, out, ref, reduction, fp32_redux)


@cute.kernel
def cute_strided_warp_reduce_routing(
    inp,
    out,
    ref,
    reduction: cutlass.Constexpr[int],
    fp32_redux: cutlass.Constexpr[int],
):
    """The same rows for the routing test: a kernel of its own keeps its
    own compiled launchers, so its launch traces the dispatcher whichever
    test ran first in the process."""
    _strided_warp_reduce_rows(inp, out, ref, reduction, fp32_redux)


@cute.kernel
def cute_store_constexpr_float(out, value: cutlass.Constexpr):
    if cute.arch.thread_idx()[0] == 0:
        out[0] = cutlass.Float64(value)


@helion.kernel(backend="cute")
def cute_matmul_addmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_matmul_addmm_shifted_operands(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k] + 1, y[tile_k, tile_n] + 1)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_nested_grid_addmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_addmm_same_iteration_relu_consumer(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            mm = torch.addmm(
                hl.zeros([tile_m, tile_n], dtype=torch.float32),
                x[tile_m, tile_k],
                y[tile_k, tile_n],
            )
            acc = acc + torch.relu(mm)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_dot_acc_dynamic_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_matmul_direct(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
        out[tile_m, tile_n] = torch.matmul(x[tile_m, tile_k], y[tile_k, tile_n])
    return out


# A kernel with a config keeps the config schema without the CuTe structural
# passes, whose full-slice matmul tiling gives N and K block sizes of their own.
@helion.kernel(
    backend="cute",
    config=helion.Config(block_sizes=[32], indexing="block_ptr"),
    static_shapes=True,
)
def cute_grouped_n_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, _n = x.size()
    out = torch.empty([m, y.size(1)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m, :] = x[tile_m, :] @ y[:, :]
    return out


@helion.kernel(backend="cute")
def cute_matmul_addmm_direct(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=bias.dtype, device=x.device)
    for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
        out[tile_m, tile_n] = torch.addmm(
            bias[tile_m, tile_n],
            x[tile_m, tile_k],
            y[tile_k, tile_n],
        )
    return out


@helion.kernel(backend="cute")
def cute_matmul_addmm_shifted_direct(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=bias.dtype, device=x.device)
    for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
        out[tile_m, tile_n] = torch.addmm(
            bias[tile_m, tile_n],
            x[tile_m, tile_k] + 1,
            y[tile_k, tile_n] + 1,
        )
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_two_outputs(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Two stores of one accumulator: the plain narrow-subtile rule asks for a
    # single store, so this fanout keeps the default epilogue subtile.
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        out2[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
    return out, out2


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_fp8(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # fp8 (e4m3) inputs, f32 accumulate, bf16 output -- the tcgen05 MMA atom
    # for fp8 is MmaF8F6F4Op (MMA-K=32 vs 16 for bf16/fp16).
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_fp8_rowvec_scale(
    x: torch.Tensor, y: torch.Tensor, scale_n: torch.Tensor
) -> torch.Tensor:
    # fp8 GEMM with a fused per-column (rowvec) scale in the epilogue.
    # Exercises the rowvec aux chain on the tcgen05 fp8 path (and, for
    # TMA-store configs, the register-hoist of the rowvec load).
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc * scale_n[tile_n]).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_fp8_colvec_scale(
    x: torch.Tensor, y: torch.Tensor, scale_m: torch.Tensor
) -> torch.Tensor:
    # fp8 GEMM with a fused per-row (column-vector ``scale_m[m]``) scale.
    # Exercises the colvec aux chain (``broadcast_axis == 2``) on the tcgen05
    # fp8 path, including the scalar fast-path / dense-materialize selection.
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc * scale_m[tile_m, tile_n]).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_fp8_rowwise_colwise_scale(
    x: torch.Tensor,
    y: torch.Tensor,
    scale_m: torch.Tensor,
    scale_n: torch.Tensor,
) -> torch.Tensor:
    # fp8 GEMM with BOTH a per-row (colvec ``scale_m[m]``) and per-column
    # (rowvec ``scale_n[n]``) fused scale in the epilogue -- the rowwise x
    # rowwise scaling used by vLLM-style fp8 W8A8 GEMMs. Exercises both
    # broadcast-aux directions in a single tcgen05 epilogue chain.
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        acc = acc * scale_m[tile_m, tile_n] * scale_n[tile_n]
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_fp8_three_broadcast_scales(
    x: torch.Tensor,
    y: torch.Tensor,
    scale_m: torch.Tensor,
    scale_n0: torch.Tensor,
    scale_n1: torch.Tensor,
) -> torch.Tensor:
    """FP8 matmul with three separately chained broadcast auxiliaries."""
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        acc = acc * scale_m[tile_m, tile_n]
        acc = acc * scale_n0[tile_n]
        acc = acc * scale_n1[tile_n]
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def cute_matmul_mma_epilogue_f32_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    # fp8 GEMM with an exact-shape (full (m, n), non-broadcast) fused bias
    # add in the epilogue, f32 accumulate -> bf16 out. Exercises the
    # exact-shape aux load path (``broadcast_axis is None``).
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc + bias[tile_m, tile_n]).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma_epilogue(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n]).to(x.dtype)
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma_epilogue_f32_rowvec_scale(
    x: torch.Tensor, y: torch.Tensor, scale_n: torch.Tensor
) -> torch.Tensor:
    # 16-bit GEMM with a 32-bit per-column scale: the row cannot take the
    # promoted FP32 stage, so ``pre_acc_wait`` stages it once per epilogue
    # warp (4 KiB at bn=256).
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * scale_n[tile_n]).to(x.dtype)
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma_epilogue_residual(
    x: torch.Tensor, y: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    # Exact-shape (source-C) residual epilogue: the C-input warp family.
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + residual[tile_m, tile_n]).to(x.dtype)
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma_epilogue_relu_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc + bias[tile_n]).to(x.dtype)
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma_with_bias_acc(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = bias[tile_m, tile_n].to(torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_matmul_mma_mixed_k_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        extra = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            extra = extra + x[tile_m, tile_k].to(torch.float32).sum(dim=1, keepdim=True)
        out[tile_m, tile_n] = acc + extra
    return out


@helion.kernel(backend="cute")
def cute_matmul_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_matmul_dot_direct(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float16, device=x.device)
    for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
        out[tile_m, tile_n] = hl.dot(
            x[tile_m, tile_k],
            y[tile_k, tile_n],
            out_dtype=torch.float16,
        )
    return out


@helion.kernel(backend="cute")
def cute_matmul_dot_mma(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute")
def cute_matmul_dot_out_dtype(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_m, tile_k],
                y[tile_k, tile_n],
                acc=acc,
                out_dtype=torch.float16,
            )
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute", static_shapes=False)
def cute_matmul_packed_rhs_bfloat16(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> None:
    m, k = a.shape
    _, n = b.shape
    block_size_k = hl.register_block_size(k // 2)

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=a.dtype)
        for tile_k in hl.tile(k // 2, block_size=block_size_k):
            lhs = a[
                tile_m,
                tile_k.begin * 2 : tile_k.begin * 2 + tile_k.block_size * 2,
            ]
            packed = b[tile_k, tile_n]
            rhs = torch.stack([packed, packed], dim=1).reshape(
                tile_k.block_size * 2, tile_n.block_size
            )
            acc = torch.addmm(acc, lhs, rhs)
        c[tile_m, tile_n] = acc


@helion.kernel(backend="cute")
def cute_baddbmm(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = bias[tile_b, tile_m, tile_n].to(torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc,
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_batched_baddbmm_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc,
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_batched_baddbmm_into_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc,
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_batched_baddbmm_rowvec_bias_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # Leading-batch matmul with a trailing-axis (rowvec) bias fused into
    # the epilogue. The rank-3 carrier ``[1, BM, BN]`` has a block-size-1
    # batch-passthrough leading axis; the aux classifier strips it so
    # ``acc + bias[tile_n]`` classifies as the (M, N)-tile rowvec form and
    # splices into the tcgen05 epilogue instead of hitting the backstop.
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc,
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
            )
        out[tile_b, tile_m, tile_n] = (acc + bias[tile_n]).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_transformed_dot_tcgen05(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[(tile_m + 1) % m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_batched_dot_residual_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = (acc + residual[tile_b, tile_m, tile_n]).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute")
def cute_batched_dot_tcgen05(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_casted_batched_dot_tcgen05(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k].to(torch.bfloat16),
                y[tile_b, tile_k, tile_n].to(torch.bfloat16),
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_batched_dot_unsupported_epilogue_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = (
            acc
            + residual[tile_b, tile_m, tile_n]
            + tile_m.index[None, :, None].to(torch.float32) * 0.01
        ).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_batched_dot_fixed_m_fragment_epilogue_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    block_m = hl.register_block_size(256, 256)
    block_n = hl.register_block_size(64)
    block_k = hl.register_block_size(64)
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, block_m, block_n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = (
            acc
            + residual[tile_b, tile_m, tile_n]
            + tile_m.index[None, :, None].to(torch.float32) * 0.01
        ).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_batched_dot_literal_fragment_epilogue_tcgen05(
    x: torch.Tensor,
    y: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, 128, 64]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=64):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = (
            acc
            + residual[tile_b, tile_m, tile_n]
            + tile_m.index[None, :, None].to(torch.float32) * 0.01
        ).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_bare_bmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=x.dtype)
        for tile_k in hl.tile(k):
            acc = torch.bmm(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_bare_bmm_dtype(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.ops.aten.bmm.dtype(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                torch.float32,
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_bare_batched_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                out_dtype=torch.float32,
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute")
def cute_repeated_2d_dot(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_marker: torch.Tensor,
) -> torch.Tensor:
    b = batch_marker.size(0)
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_b, tile_m, tile_n] = acc.unsqueeze(0).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_shifted_batched_dot_tcgen05(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b + 1, tile_m, tile_k],
                y[tile_b + 1, tile_k, tile_n],
                acc=acc,
            )
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_permuted_store_batched_dot_tcgen05(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, n, m], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
                acc=acc,
            )
        # The transposed accumulator stored to the transposed slot: each dim
        # keeps its block id (a bare ``out[tile_b, tile_n, tile_m] = acc``
        # would bind the M lane to the N axis, a ShapeMismatch for M != N on
        # every backend).
        out[tile_b, tile_n, tile_m] = acc.to(torch.bfloat16).transpose(1, 2)
    return out


@helion.kernel(backend="cute")
def cute_dynamic_row_sum(x: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0)])
    bs = hl.register_block_size(x.size(1))
    for tile0 in hl.tile(x.size(0)):
        acc = hl.zeros([tile0, bs])
        for tile1 in hl.tile(end[0], block_size=bs):
            acc += x[tile0, tile1]
        out[tile0] = acc.sum(-1)
    return out


@helion.kernel(backend="cute")
def cute_mixed_rank_batched_dot_tcgen05(
    x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    b, m, k = x.size()
    _, n = w.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_b, tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_rhs_batched_dot_tcgen05(w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = w.size()
    b, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=w.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_m, tile_k], y[tile_b, tile_k, tile_n], acc=acc)
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_transposed_operand_batched_dot_tcgen05(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # A rank-3 hl.dot whose LHS operand is TRANSPOSED (a permute in the
    # load->operand chain). trace_to_load does not trace permutes, so
    # _analyze_mma_operands bails and codegen cannot lower this as batched MMA.
    # It is still rank-3, so it exercises the F2 guarantee: batched tcgen05
    # search enablement is gated on the same structural analyzer codegen uses
    # (analyze_cute_mma_node), NOT on operand rank alone -- so this kernel
    # must NOT shape the batched search surface.
    b, k, m = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.bfloat16, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_b, tile_k, tile_m].transpose(-1, -2)
            acc = hl.dot(xt, y[tile_b, tile_k, tile_n], acc=acc)
        out[tile_b, tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute")
def cute_permute_transpose(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n].permute(1, 0)
    return out


@helion.kernel(backend="cute")
def cute_permute_store_then_read(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n].permute(1, 0)
        out[tile_m, tile_n] = out[tile_m, tile_n] + 1
    return out


@helion.kernel(backend="cute")
def cute_reduction_with_nested_tiles(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """RMS-norm-backward-shaped kernel: a `.mean(-1)` reduction plus nested
    non-reduction M tiling (register_block_size + inner hl.tile)."""
    m, n = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    for tile_cta in hl.tile(m, block_size=block_m):
        for tile_m in hl.tile(tile_cta.begin, tile_cta.end):
            row = x[tile_m, :].to(torch.float32)
            mean_sq = (row * row).mean(-1)
            out[tile_m, :] = (
                row * torch.rsqrt(mean_sq[:, None] + 1e-6) * w[None, :]
            ).to(x.dtype)
    return out


@functools.cache
def _fast_math_variant(kernel: object) -> object:
    """The same kernel with the ``fast_math`` setting.

    The polynomial exp2 packets (``deg2_16x6``, the ``deg1`` routes, the hybrid
    packet and the degree-2 cadences of the causal resident packet) are
    approximations and reach the flash surface only under it. Memoized so every
    test shares one fast-math kernel per base kernel, and with it the bound
    kernels and compiled configs of the other tests on the worker.
    """
    return helion.kernel(
        kernel.fn,  # pyrefly: ignore[missing-attribute]
        settings=dataclasses.replace(
            kernel.settings,  # pyrefly: ignore[missing-attribute]
            fast_math=True,
        ),
    )


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_post_dot_scale(q_in, k_in, v_in):
    """``cute_dense_attention`` with the softmax scale on the scores
    (``(q @ k^T) * scale``) instead of on Q."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), torch.float32) * qk_scale
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_with_lse(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    lse = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        lse[tile_b, tile_m] = m_i + torch.log2(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), lse.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_v_loaded_before_k(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            vt = v_view[tile_b, tile_n, :]
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_unscaled_qk(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_fp16_qk(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float16)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1).to(torch.float32))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1).to(torch.float32)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_post_center_scale(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = (qk - m_ij[:, :, None]) * 2.0
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_shifted_q(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm((qt + 1.0) * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_shifted_v(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n + 1, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_shifted_k(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n + 1, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_shifted_q_and_out(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m + 1, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m + 1, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_no_final_divide(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_no_alpha_rescale(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            l_i = l_i + l_ij
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_post_l_update(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            l_i = l_i + 1.0
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_post_acc_update(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            acc = acc + 1.0
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_with_aux(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    aux = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        aux[tile_b, tile_m] = torch.zeros_like(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), aux.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_with_lse_and_aux(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    lse = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    aux = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        lse[tile_b, tile_m] = m_i + torch.log2(l_i)
        aux[tile_b, tile_m] = torch.zeros_like(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), lse.view(q_in.size()[:-1]), aux.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_with_log_aux(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    aux = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        aux[tile_b, tile_m] = torch.log2(l_i) + 1.0
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), aux.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_dense_attention_with_3d_aux(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    aux = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = (acc / l_i[:, :, None]).to(out.dtype)
        aux[tile_b, tile_m, :] = acc
        out[tile_b, tile_m, :] = acc
    return out.view(q_in.size()), aux.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_causal_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    lse = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        lse[tile_b, tile_m] = m_i + torch.log2(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), lse.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_causal_attention_dv(q_in, k_in, v_in):
    """Causal flash envelope whose V/O head dim differs from the Q/K head dim."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    v_dim = hl.specialize(v_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, v_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty(
        [q_view.size(0), m_dim, v_dim], dtype=q_in.dtype, device=q_in.device
    )
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, v_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view([q_in.size(0), q_in.size(1), m_dim, v_dim])


@helion.kernel(backend="cute", static_shapes=True)
def cute_shifted_causal_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] - tile_n.index[None, None, :] + 1 >= 0,
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_biased_attention(q_in, k_in, v_in, bias):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    bias_view = bias.reshape([-1, m_dim, n_dim])
    out = torch.empty_like(q_view)
    qk_scale = 1.0 / math.sqrt(head_dim)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = qk + bias_view[tile_b, tile_m, tile_n]
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_biased_attention_with_lse(q_in, k_in, v_in, bias):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    bias_view = bias.reshape([-1, m_dim, n_dim])
    out = torch.empty_like(q_view)
    lse = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = 1.0 / math.sqrt(head_dim)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = qk + bias_view[tile_b, tile_m, tile_n]
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        lse[tile_b, tile_m] = m_i + torch.log(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), lse.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_causal_biased_attention(q_in, k_in, v_in, bias):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    bias_view = bias.reshape([-1, m_dim, n_dim])
    out = torch.empty_like(q_view)
    qk_scale = 1.0 / math.sqrt(head_dim)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = qk + bias_view[tile_b, tile_m, tile_n]
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_relative_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = qk + (tile_m.index[None, :, None] - tile_n.index[None, None, :]) * 0.01
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_alibi_attention(q_in, k_in, v_in, slopes):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            q_idx = tile_m.index[None, :, None]
            kv_idx = tile_n.index[None, None, :]
            qk = qk + (kv_idx - q_idx) * slopes[tile_b.index % heads]
            qk = torch.where(
                q_idx >= kv_idx,
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_sliding_window_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            delta = tile_m.index[None, :, None] - tile_n.index[None, None, :]
            qk = torch.where((delta >= 0) & (delta <= 64), qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_sliding_window_1024_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            delta = tile_m.index[None, :, None] - tile_n.index[None, None, :]
            qk = torch.where((delta >= 0) & (delta <= 1024), qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_sliding_window_300_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            delta = tile_m.index[None, :, None] - tile_n.index[None, None, :]
            qk = torch.where((delta >= 0) & (delta <= 300), qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_duplicate_window_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            delta = tile_m.index[None, :, None] - tile_n.index[None, None, :]
            qk = torch.where(
                (delta >= 0) & (delta <= 32) & (delta <= 64),
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_prefix_lm_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            prefix = tile_n.index[None, None, :] < 64
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            qk = torch.where(prefix | causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_prefix_lm_200_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            prefix = tile_n.index[None, None, :] < 200
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            qk = torch.where(prefix | causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_prefix_lm_attention_long_prefix(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            prefix = tile_n.index[None, None, :] < 192
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            qk = torch.where(prefix | causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_document_mask_attention(q_in, k_in, v_in, document_ids):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    document_view = document_ids.reshape([-1, m_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            doc_batch = tile_b.index // heads
            doc_q = document_view[doc_batch, tile_m]
            doc_k = document_view[doc_batch, tile_n]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            same_doc = doc_q[:, :, None] == doc_k[:, None, :]
            qk = torch.where(causal & same_doc, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_duplicate_document_mask_attention(q_in, k_in, v_in, document_ids):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    document_view = document_ids.reshape([-1, m_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            doc_batch = tile_b.index // heads
            doc_q = document_view[doc_batch, tile_m]
            doc_k = document_view[doc_batch, tile_n]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            same_doc = doc_q[:, :, None] == doc_k[:, None, :]
            qk = torch.where(causal & same_doc & same_doc, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_document_mask_attention_direct_ids(q_in, k_in, v_in, document_ids):
    """``cute_document_mask_attention`` reading the ``[B, S]`` id table directly
    (no per-call reshape view), so the host sees one tensor object per call."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            doc_batch = tile_b.index // heads
            doc_q = document_ids[doc_batch, tile_m]
            doc_k = document_ids[doc_batch, tile_n]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            same_doc = doc_q[:, :, None] == doc_k[:, None, :]
            qk = torch.where(causal & same_doc, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_row_kv_begin_mask_attention(q_in, k_in, v_in, kv_begin):
    """``key >= kv_begin[batch, query]`` with the causal bound (ROW_KV_BEGIN)."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    begin_view = kv_begin.reshape([-1, m_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            begin_batch = tile_b.index // heads
            row_begin = begin_view[begin_batch, tile_m]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            in_range = tile_n.index[None, None, :] >= row_begin[:, :, None]
            qk = torch.where(in_range & causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_row_kv_begin_chained_mask_attention(q_in, k_in, v_in, kv_begin):
    """``cute_row_kv_begin_mask_attention`` with the causal mask applied by a
    separate ``torch.where``: the detector yields two mask modifiers."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    begin_view = kv_begin.reshape([-1, m_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            begin_batch = tile_b.index // heads
            row_begin = begin_view[begin_batch, tile_m]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            qk = torch.where(causal, qk, float("-inf"))
            in_range = tile_n.index[None, None, :] >= row_begin[:, :, None]
            qk = torch.where(in_range & causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_row_kv_begin_mask_attention_direct(q_in, k_in, v_in, kv_begin):
    """``cute_row_kv_begin_mask_attention`` reading the ``[B, S]`` bound table
    directly (no per-call reshape view), so the host-built work table of the
    segment tiling is cached on one tensor object across calls."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            begin_batch = tile_b.index // heads
            row_begin = kv_begin[begin_batch, tile_m]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            in_range = tile_n.index[None, None, :] >= row_begin[:, :, None]
            qk = torch.where(in_range & causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_row_kv_begin_gqa_mask_attention(q_in, k_in, v_in, kv_begin):
    """``cute_row_kv_begin_mask_attention`` with grouped-query K/V heads:
    ``group`` query heads share one K/V head (``tile_b.index // group``) while
    the bound table has one row per batch entry (``tile_b.index // heads``)."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    heads_kv = hl.specialize(k_in.size(1))
    group = heads // heads_kv
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    begin_view = kv_begin.reshape([-1, m_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // group
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            begin_batch = tile_b.index // heads
            row_begin = begin_view[begin_batch, tile_m]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            in_range = tile_n.index[None, None, :] >= row_begin[:, :, None]
            qk = torch.where(in_range & causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_row_kv_begin_mask_attention_with_lse(q_in, k_in, v_in, kv_begin):
    """``cute_row_kv_begin_mask_attention`` returning the log2 row
    normalizers beside the output."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    heads = hl.specialize(q_in.size(1))
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    begin_view = kv_begin.reshape([-1, m_dim])
    out = torch.empty_like(q_view)
    lse = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            begin_batch = tile_b.index // heads
            row_begin = begin_view[begin_batch, tile_m]
            causal = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            in_range = tile_n.index[None, None, :] >= row_begin[:, :, None]
            qk = torch.where(in_range & causal, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        lse[tile_b, tile_m] = m_i + torch.log2(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), lse.view(q_in.size()[:-1])


def _row_kv_begin_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_begin: torch.Tensor,
) -> torch.Tensor:
    """Masked softmax attention for ``kv_begin[b, q] <= key <= query``; rows with
    no visible key produce 0 (the FlexAttention / FA4 convention)."""
    seq = q.size(-2)
    row = torch.arange(seq, device=q.device)[:, None]
    col = torch.arange(seq, device=q.device)[None, :]
    keep = (col >= kv_begin[:, None, :, None]) & (row >= col)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
        math.log2(math.e) / math.sqrt(q.size(-1))
    )
    scores = scores.masked_fill(~keep, -torch.inf)
    probs = torch.softmax(scores * math.log(2.0), dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.matmul(probs.to(v.dtype), v)


def _document_kv_begin(
    lengths_per_batch: list[list[int]], device: torch.device
) -> torch.Tensor:
    """``[B, S]`` int32 document-start table from per-batch document lengths."""
    rows = []
    for lengths in lengths_per_batch:
        starts = []
        start = 0
        for length in lengths:
            starts.extend([start] * length)
            start += length
        rows.append(torch.tensor(starts, device=device, dtype=torch.int32))
    return torch.stack(rows).contiguous()


@helion.kernel(backend="cute", static_shapes=True)
def cute_softcap_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = 2.0 * torch.tanh(qk / 2.0)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_softcap_causal_attention(q_in, k_in, v_in):
    """Causal attention with a tanh softcap applied before the mask."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = 2.0 * torch.tanh(qk / 2.0)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_gqa_causal_attention(q_in, k_in, v_in):
    """Grouped-query causal attention: K/V heads are shared by ``group`` query
    heads, so their batch index is ``tile_b.index // group``."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    heads_q = hl.specialize(q_in.size(1))
    heads_kv = hl.specialize(k_in.size(1))
    group = heads_q // heads_kv
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // group
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_gqa_dense_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    heads_q = hl.specialize(q_in.size(1))
    heads_kv = hl.specialize(k_in.size(1))
    group = heads_q // heads_kv
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // group
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_gqa_softcap_sliding_window_attention(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    heads_q = hl.specialize(q_in.size(1))
    heads_kv = hl.specialize(k_in.size(1))
    group = heads_q // heads_kv
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // group
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = 2.0 * torch.tanh(qk / 2.0)
            delta = tile_m.index[None, :, None] - tile_n.index[None, None, :]
            qk = torch.where((delta >= 0) & (delta <= 64), qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_gqa_mismatched_group_attention(q_in, k_in, v_in):
    """K and V use different grouping divisors: not a flash envelope."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    heads_q = hl.specialize(q_in.size(1))
    group_k = heads_q // hl.specialize(k_in.size(1))
    group_v = heads_q // hl.specialize(v_in.size(1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b.index // group_k, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b.index // group_v, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def cute_gqa_causal_attention_with_lse(q_in, k_in, v_in):
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    heads_q = hl.specialize(q_in.size(1))
    heads_kv = hl.specialize(k_in.size(1))
    group = heads_q // heads_kv
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    lse = torch.empty([q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // group
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        lse[tile_b, tile_m] = m_i + torch.log2(l_i)
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size()), lse.view(q_in.size()[:-1])


@helion.kernel(backend="cute", static_shapes=True)
def cute_gqa_fixed_group_attention(q_in, k_in, v_in):
    """K/V grouped by a literal divisor, independent of the K/V head count."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // 4
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


def _softcap_saturating_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inputs for ``cute_softcap_attention`` whose first KV tile saturates the cap.

    Queries and keys 0..127 are constant 3.0, so their raw dot product is
    ``9 * 64 = 576`` and the log2-domain score ``576 * log2(e) / 8 ~ 104`` is
    ``52x`` the cap of 2.0; the remaining rows and keys stay random.
    """
    torch.manual_seed(0)
    q, k, v = (
        torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE) for _ in range(3)
    )
    q[:, :, :128] = 3.0
    k[:, :, :128] = 3.0
    return q, k, v


def _softcap_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
        math.log2(math.e) / math.sqrt(64)
    )
    scores = 2.0 * torch.tanh(scores / 2.0)
    return _attention_from_log2_scores(scores, v)


def _flash_fired(code: str) -> bool:
    return (
        "_helion_flash_rt" in code
        or "_flash_scale_log2" in code
        or "helion_small_biased_attention" in code
    )


def _assert_score_modified_reductions(test_case: TestCase, code: str) -> None:
    test_case.assertTrue("fmax_reduce_packed" in code or "_fmax_reduce_chunk" in code)
    test_case.assertTrue(
        "fadd_reduce_packed" in code
        or "_disc_chunk_rowsum" in code
        or "fa4_disc_exp_convert_store" in code
    )


def _attention_from_log2_scores(
    scores_log2: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    probs = torch.softmax(scores_log2.float() * math.log(2.0), dim=-1)
    return torch.matmul(probs.to(v.dtype), v)


def _alibi_reference_output(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slopes: torch.Tensor,
) -> torch.Tensor:
    """Causal ALiBi reference: ``(kv - q) * slopes[head]`` in log2 score units."""
    seq = q.shape[-2]
    row = torch.arange(seq, device=q.device)[:, None]
    col = torch.arange(seq, device=q.device)[None, :]
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
        math.log2(math.e) / math.sqrt(q.shape[-1])
    )
    scores = scores + (col - row) * slopes.view(1, -1, 1, 1)
    scores = scores.masked_fill(row < col, -torch.inf)
    return _attention_from_log2_scores(scores, v)


def _launch_entry(
    schema: tuple[tuple[object, ...], ...],
    launch_args: tuple[object, ...],
    owned_tensors: tuple[torch.Tensor, ...] = (),
) -> cute_launcher._CuteLaunchArgCacheEntry:
    return cute_launcher._CuteLaunchArgCacheEntry(
        schema, launch_args, (), owned_tensors
    )


def _grouped_metadata_plan(**overrides: object) -> dict[str, object]:
    plan: dict[str, object] = {
        "kind": "tcgen05_grouped_static_persistent",
        "layout_idx": 0,
        "n_sizes_idx": 1,
        "group_count": 2,
        "bm": 128,
        "bn": 64,
        "bk": 128,
        "n_size": 256,
        "k_total_size": 128,
        "problem_sizes_arg": "problem_sizes",
        "starts_arg": "starts",
        "total_clusters_arg": "total_clusters",
    }
    plan.update(overrides)
    return plan


def _cute_kernel_for_plan(plan: Any) -> Any:
    kernel = type("DummyCuteKernel", (), {})()
    kernel._helion_cute_wrapper_plans = [plan]
    return kernel


def _runtime_identity_kernel() -> Any:
    @helion.kernel(backend="cute")
    def identity(x: torch.Tensor, layout: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.numel()):
            out[tile] = x[tile]
        return out

    return identity


def _runtime_layout(bound: Any) -> torch.Tensor:
    return cast("torch.Tensor", bound.env.runtime_arg_values_by_name["layout"])


@onlyBackends(["cute"])
class TestCuteBackend(TestCase):
    def test_pointwise_add(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(cute_add, args)
        x, y = args
        torch.testing.assert_close(out, x + y)

    def test_reduction_with_nested_tiles_registers_vec_slots_eagerly(self) -> None:
        """Regression: a cute reduction kernel with its own non-reduction tiling
        (rms_norm backward) registered the tile's cute_vector_widths slot lazily
        during codegen, growing the config spec after the autotuner snapshotted
        it -> IndexError.  Assert the slots are registered eagerly instead.
        """
        x = torch.randn(512, 4096, device=DEVICE, dtype=HALF_DTYPE)
        w = torch.randn(4096, device=DEVICE, dtype=HALF_DTYPE)
        bound = cute_reduction_with_nested_tiles.bind((x, w))
        tile_block_ids = {
            bs.block_id for bs in bound.env.block_sizes if not bs.reduction
        }
        registered = set(bound.config_spec.cute_vector_widths.valid_block_ids())
        self.assertTrue(tile_block_ids, "kernel should expose non-reduction tiles")
        missing = tile_block_ids - registered
        self.assertFalse(
            missing,
            f"non-reduction tile blocks {sorted(missing)} were not registered in "
            f"cute_vector_widths during device-IR analysis (registered: "
            f"{sorted(registered)}); they would be appended lazily during codegen "
            f"and grow the config spec mid-autotune",
        )

    def test_flash_attention_fa4_persistent_power2_decode_uses_shift_mask(self) -> None:
        code = _cute_flash._flash_fa4_wrap(
            "if warp_idx == 14:",
            "    cute.arch.setmaxregister_decrease(40)",
            "        flash_sink = flash_m_pair + flash_bh",
            persistent=True,
            prelude="decode",
            total_tiles=32768,
            num_m_pairs=512,
        )
        self.assertIn(
            "flash_grid_bh_delta = (flash_grid_dim >> 9)",
            code,
        )
        self.assertIn(
            "flash_grid_m_pairs_delta = (flash_grid_dim & cutlass.Int32(511))",
            code,
        )
        self.assertIn(
            "flash_m_pair = (flash_tile_id & cutlass.Int32(511))",
            code,
        )
        self.assertIn("flash_bh = (flash_tile_id >> 9)", code)
        self.assertNotIn("flash_grid_dim // 512", code)
        self.assertNotIn("flash_tile_id % 512", code)
        self.assertNotIn("flash_tile_id // 512", code)

    def test_flash_attention_fa4_no_prelude_explicit_counted_loop_preserves_tile_id(
        self,
    ) -> None:
        code = _cute_flash._flash_fa4_wrap(
            "if warp_idx == 0:",
            "    cute.arch.setmaxregister_increase(200)",
            "        flash_sink = flash_sink + flash_tile_id",
            persistent=True,
            persistent_loop="counted",
            prelude="none",
            total_tiles=8192,
            num_m_pairs=128,
        )
        self.assertIn("flash_tile_count = cutlass.Int32(0)", code)
        self.assertIn(
            "for flash_tile_iter in cutlass.range(flash_tile_count, unroll=1):\n"
            "        flash_sink = flash_sink + flash_tile_id\n"
            "        flash_tile_id = flash_tile_id + flash_grid_dim",
            code,
        )
        self.assertNotIn("while flash_tile_id < 8192", code)

    def test_flash_attention_fa4_no_prelude_omits_dead_counted_tile_id_advance(
        self,
    ) -> None:
        code = _cute_flash._flash_fa4_wrap(
            "if warp_idx == 0:",
            "    cute.arch.setmaxregister_increase(200)",
            "        flash_sink = flash_sink + cutlass.Int32(1)",
            persistent=True,
            persistent_loop="counted",
            prelude="none",
            total_tiles=8192,
            num_m_pairs=128,
        )
        self.assertIn("for flash_tile_iter in cutlass.range", code)
        self.assertNotIn("flash_tile_id = flash_tile_id + flash_grid_dim", code)

    def test_flash_attention_fa4_no_prelude_explicit_while_loop(self) -> None:
        code = _cute_flash._flash_fa4_wrap(
            "if warp_idx == 0:",
            "    cute.arch.setmaxregister_increase(200)",
            "        flash_sink = flash_sink + cutlass.Int32(1)",
            persistent=True,
            persistent_loop="while",
            prelude="none",
            total_tiles=8192,
            num_m_pairs=1024,
        )
        self.assertIn("while flash_tile_id < 8192", code)
        self.assertNotIn("flash_tile_count = cutlass.Int32(0)", code)

    def test_flash_attention_fa4_first_load_order_variants(self) -> None:
        def order(first_load_order: int) -> list[str]:
            return _cute_flash._flash_fa4_load_prologue_for_order(
                first_load_order, "Q0", "K0", "Q1", "V0"
            ).splitlines()

        self.assertEqual(order(0), ["Q0", "K0", "Q1", "V0"])
        self.assertEqual(order(1), ["K0", "V0", "Q0", "Q1"])
        self.assertEqual(order(2), ["Q0", "Q1", "K0", "V0"])
        self.assertEqual(order(3), ["K0", "Q0", "V0", "Q1"])
        self.assertEqual(order(4), ["K0", "Q0", "Q1", "V0"])
        # The staged order issues the first score tile's operands, then the
        # caller's first-work-item wait, then the rest.
        self.assertEqual(order(5), ["K0", "Q0", "Q1", "V0"])
        staged = _cute_flash._flash_fa4_load_prologue_for_order(
            5, "Q0", "K0", "Q1", "V0", "WAIT\n"
        ).splitlines()
        self.assertEqual(staged, ["K0", "Q0", "WAIT", "Q1", "V0"])
        self.assertEqual(_cute_flash.FLASH_FIRST_LOAD_ORDER_STAGED, 5)
        self.assertEqual(_cute_flash.FLASH_FIRST_LOAD_ORDER_CHOICES, (0, 1, 2, 3, 4, 5))

    def test_flash_attention_post_dot_scale_fires_and_matches_sdpa(self) -> None:
        """The softmax scale on the scores (``(q @ k^T) * scale``) is the same
        attention body as the pre-scaled-Q form: the fused tcgen05 flash kernel
        fires at [1,128,128] and matches SDPA for fp16 and bf16 operands."""
        for dtype in (torch.float16, torch.bfloat16):
            with (
                self.subTest(dtype=dtype),
                patch(
                    "helion._compiler.cute.backend._detect_specialized_mma_loop",
                    return_value=True,
                ),
            ):
                q, k, v = (
                    torch.randn(2, 8, 256, 64, dtype=dtype, device=DEVICE)
                    for _ in range(3)
                )
                code, out = code_and_output(
                    cute_dense_attention_post_dot_scale,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("flash_kv_prod", code)
                expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fires_and_matches_sdpa(self) -> None:
        """With the gate default-on, square fp16 attention at [1,128,128] lowers
        to the fused tcgen05 flash kernel and matches SDPA for head_dim 64/128."""
        for head_dim in (64, 128):
            with (
                self.subTest(head_dim=head_dim),
                patch(
                    "helion._compiler.cute.backend._detect_specialized_mma_loop",
                    return_value=True,
                ),
            ):
                q, k, v = (
                    torch.randn(2, 8, 256, head_dim, dtype=torch.float16, device=DEVICE)
                    for _ in range(3)
                )
                code, out = code_and_output(
                    cute_dense_attention, (q, k, v), block_sizes=[1, 128, 128]
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("flash_s0_corr_full_ptr", code)
                self.assertNotIn("flash_s0_corr_prod", code)
                self.assertIn("flash_kv_prod", code)
                self.assertNotIn("flash_v_prod", code)
                self.assertIn("flash_kv_prod.tail()", code)
                self.assertIn("flash_q_prod.tail()", code)
                if "flash_grid_m_pairs_delta" in code:
                    self.assertIn("flash_grid_m_pairs_delta", code)
                    self.assertIn("flash_tmem_dealloc_ptr", code)
                    self.assertIn(
                        "_helion_flash_rt.named_barrier_wait_unaligned(2, 13 * 32)",
                        code,
                    )
                    self.assertIn(
                        "_helion_flash_rt.named_barrier_arrive_unaligned(2, 13 * 32)",
                        code,
                    )
                    self.assertNotIn("mbarrier_wait(flash_tmem_dealloc_ptr, 0)", code)
                    self.assertNotIn("mbarrier_arrive(flash_tmem_dealloc_ptr)", code)
                    self.assertNotIn("cute.arch.barrier()", code)
                    self.assertNotIn("_flash_total_tiles // _flash_num_bh", code)
                    self.assertNotIn("flash_tile_id % flash_num_m_pairs", code)
                    self.assertNotIn("flash_tile_id // flash_num_m_pairs", code)
                    self.assertNotIn("_flash_num_bh", code)
                    self.assertNotIn("_flash_total_tiles", code)
                    self.assertNotIn(
                        "\n            flash_m_pair = flash_tile_id % flash_num_m_pairs",
                        code,
                    )
                if head_dim == 64:
                    self.assertIn("fa4_disc_exp_convert_store_pipe", code)
                    self.assertNotIn("_flash_tma_o", code)
                    self.assertIn("flash_scale_t", code)
                    self.assertNotIn("storage.alpha0", code)
                    self.assertNotIn("storage.alpha1", code)
                    self.assertNotIn("storage.rowsum0", code)
                    self.assertNotIn("flash_rowsum0_t", code)
                else:
                    self.assertIn("fa4_disc_exp_convert_store_pipe", code)
                    self.assertIn("flash_corr_epi_full_ptr", code)
                    self.assertIn("_flash_tma_o", code)
                    self.assertIn("sO = storage.sO.get_tensor", code)
                    self.assertIn("cp_async_bulk_wait_group(1, read=True)", code)
                    self.assertNotIn("recast_ptr(sQ.iterator, _flash_osl.inner", code)
                    self.assertIn("flash_scale_t", code)
                    self.assertNotIn("storage.alpha0", code)
                    self.assertNotIn("storage.alpha1", code)
                    self.assertNotIn("storage.rowsum0", code)
                    self.assertNotIn("flash_rowsum0_t", code)
                    self.assertNotIn(
                        "flash_s_corr_prod_phase = cutlass.Int32(0)\n"
                        "        flash_corr_epi_empty_phase",
                        code,
                    )
                    self.assertNotIn(
                        "flash_corr_epi_empty_phase ^= 1\n            flash_row_max",
                        code,
                    )
                expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_deep_one_cta_matches_sdpa(self) -> None:
        cases = (
            (torch.float16, 64, (2, 3, 4)),
            (torch.float16, 128, (2,)),
            (torch.bfloat16, 64, (3,)),
        )
        for dtype, head_dim, kv_stages in cases:
            q, k, v = (
                torch.randn(1, 2, 512, head_dim, dtype=dtype, device=DEVICE)
                for _ in range(3)
            )
            expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            for kv_stage in kv_stages:
                with self.subTest(
                    dtype=str(dtype), head_dim=head_dim, kv_stage=kv_stage
                ):
                    code, out = code_and_output(
                        cute_dense_attention,
                        (q, k, v),
                        block_sizes=[1, 128, 128],
                        cute_flash_pipeline_family="fa4_deep_1cta",
                        cute_flash_kv_stage=kv_stage,
                    )
                    self.assertIn("sV = storage.sV.get_tensor", code)
                    self.assertIn("barrier_storage=storage.k_mbar_ptr.data_ptr()", code)
                    self.assertIn("barrier_storage=storage.v_mbar_ptr.data_ptr()", code)
                    self.assertIn(
                        "barrier_storage=storage.k_mbar_ptr.data_ptr(), "
                        "defer_sync=True",
                        code,
                    )
                    self.assertIn(
                        f"assert _flash_storage_cls.size_in_bytes() == "
                        f"{flash_fa4_shared_storage(head_dim, kv_stage, separate_kv=True).size_in_bytes()}",
                        code,
                    )
                    self.assertIn("flash_k_prod.tail()", code)
                    self.assertIn("flash_v_prod.tail()", code)
                    self.assertNotIn("flash_kv_prod", code)
                    self.assertNotIn("is_two_cta=True", code)
                    self.assertNotIn("PipelineClcFetchAsync", code)
                    self.assertNotIn("sO = storage.sO.get_tensor", code)
                    tol = 3e-2 if dtype is torch.bfloat16 else 1e-2
                    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

    def test_flash_attention_generalized_pipeline_families_match_sdpa(self) -> None:
        cases = (
            (
                torch.float16,
                64,
                "fa4_cga2_local_tma_4d",
                {},
            ),
            (
                torch.float16,
                64,
                "fa4_clc_local_tma_4d",
                {
                    "cute_flash_clc_heads_per_batch": 2,
                    "cute_flash_clc_pdl": True,
                    "cute_flash_clc_stages": 3,
                },
            ),
            (
                torch.bfloat16,
                128,
                "fa4_local_tma",
                {},
            ),
        )
        for dtype, head_dim, family, family_config in cases:
            with self.subTest(dtype=str(dtype), head_dim=head_dim, family=family):
                q, k, v = (
                    torch.randn(1, 2, 512, head_dim, dtype=dtype, device=DEVICE)
                    for _ in range(3)
                )
                config = {
                    "block_sizes": [1, 128, 128],
                    "cute_flash_pipeline_family": family,
                    **family_config,
                }
                resolved = resolve_flash_config(
                    head_dim,
                    4,
                    config,
                    dtype=dtype,
                    num_bh=2,
                    standard_dense_output=True,
                )
                self.assertEqual(resolved.pipeline_family, family)

                code, out = code_and_output(cute_dense_attention, (q, k, v), **config)
                _repeated_code, repeated = code_and_output(
                    cute_dense_attention, (q, k, v), **config
                )
                self.assertTrue(_flash_fired(code))
                self.assertTrue(torch.equal(out, repeated))
                expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                tol = 3e-2 if dtype is torch.bfloat16 else 1e-2
                torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

    def test_flash_attention_fa4_sync_schedule_controls_match_sdpa(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                q, k, v = (
                    torch.randn(1, 1, 512, 64, dtype=dtype, device=DEVICE)
                    for _ in range(3)
                )
                code, (out, _lse) = code_and_output(
                    cute_causal_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_mma_interleave=False,
                    cute_flash_wait_hint=0,
                    cute_flash_exp2_packet="8x2",
                )
                steady_start = code.index(
                    "for flash_i in cutlass.range(flash_num_active_kv - 1"
                )
                steady_end = code.index("flash_pfor_phase ^= 1", steady_start)
                steady = code[steady_start:steady_end]
                self.assertLess(
                    steady.index("gemm_ptx_precomputed_pv_ts(flash_o1_addr"),
                    steady.index("flash_k_full ="),
                )
                self.assertIn("pair_batch=8, emu_batch=2", code)
                self.assertIn("flash_pfor_phase, 0)", code)
                self.assertIn("wait_hint=0", code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True
                )
                tol = 3e-2 if dtype is torch.bfloat16 else 1e-2
                torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

    def test_flash_attention_single_stat_handoff_persistent_modifier_lse(self) -> None:
        q, k, v = (
            torch.randn(1, 64, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 64, 768, 768, dtype=torch.float16, device=DEVICE) * 0.25
        code, (out, lse) = code_and_output(
            cute_biased_attention_with_lse,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_stat_transport="single",
        )
        self.assertIn("while flash_tile_id < 192", code)
        self.assertIn("flash_s_corr_prod_phase = cutlass.Int32(0)", code)
        self.assertNotIn("flash_s_corr_prod_index", code)
        for stage, barrier_id in ((0, 3), (1, 7)):
            empty_arrive = (
                f"cute.arch.mbarrier_arrive(flash_s{stage}_corr_empty_ptr + 0)"
            )
            self.assertIn(empty_arrive, code)
            producer_wait_text = (
                f"_helion_flash_rt.mbar_spin_wait("
                f"flash_s{stage}_corr_empty_ptr + 0, flash_s_corr_prod_phase,"
            )
            producer_wait = code.index(producer_wait_text)
            alpha_store = code.index(
                f"flash_scale_t[{stage} * 128 + flash_local_tidx] = flash_alpha",
                producer_wait,
            )
            producer_publish = code.index(
                "_helion_flash_rt.named_barrier_arrive_unaligned(", alpha_store
            )
            producer_advance = code.index(
                "flash_s_corr_prod_phase ^= 1", producer_publish
            )
            rowsum_wait = code.index(producer_wait_text, producer_advance)
            rowsum_store = code.index(
                f"flash_scale_t[{stage} * 128 + flash_local_tidx] = flash_row_sum",
                rowsum_wait,
            )
            rowsum_publish = code.index(
                "_helion_flash_rt.named_barrier_arrive_unaligned(", rowsum_store
            )
            rowsum_advance = code.index("flash_s_corr_prod_phase ^= 1", rowsum_publish)
            consumer_wait = code.index(
                f"_helion_flash_rt.named_barrier_wait_unaligned("
                f"{barrier_id} + warp_idx % 4, 64)",
                rowsum_advance,
            )
            alpha_load = code.index(
                f"flash_a{stage} = flash_scale_t[{stage} * 128 + flash_local_tidx]",
                consumer_wait,
            )
            consumer_release = code.index(empty_arrive, alpha_load)
            final_wait = code.index(
                f"_helion_flash_rt.named_barrier_wait_unaligned("
                f"{barrier_id} + warp_idx % 4, 64)",
                consumer_release,
            )
            rowsum_load = code.index(
                f"flash_inv_sum{stage} = _helion_flash_rt.rcp_approx_ftz("
                f"flash_scale_t[{stage} * 128 + flash_local_tidx])",
                final_wait,
            )
            final_release = code.index(empty_arrive, rowsum_load)
            self.assertLess(producer_wait, alpha_store)
            self.assertLess(alpha_store, producer_publish)
            self.assertLess(producer_publish, producer_advance)
            self.assertLess(producer_advance, rowsum_wait)
            self.assertLess(rowsum_wait, rowsum_store)
            self.assertLess(rowsum_store, rowsum_publish)
            self.assertLess(rowsum_publish, rowsum_advance)
            self.assertLess(rowsum_advance, consumer_wait)
            self.assertLess(consumer_wait, alpha_load)
            self.assertLess(alpha_load, consumer_release)
            self.assertLess(consumer_release, final_wait)
            self.assertLess(final_wait, rowsum_load)
            self.assertLess(rowsum_load, final_release)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=bias
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        self.assertTrue(torch.isfinite(lse).all())

    def test_flash_attention_late_acquire_stat_handoff_persistent(self) -> None:
        q, k, v = (
            torch.randn(1, 64, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_persistent=True,
            cute_flash_stat_transport="single",
            cute_flash_exp2_packet="8x2",
            cute_flash_softmax_disc=False,
            cute_flash_rescale_threshold=8.0,
        )

        self.assertIn("while flash_tile_id < 192", code)
        self.assertEqual(code.count("flash_s_corr_prod_phase = cutlass.Int32(1)"), 2)
        self.assertNotIn("flash_s_corr_prod_phase = cutlass.Int32(0)", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_deep_one_cta_causal_split_matches_sdpa(
        self,
    ) -> None:
        q, k, v = (
            torch.randn(1, 1, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        causal_mask = torch.ones(512, 512, dtype=torch.bool, device=DEVICE).tril()
        expected_lse = torch.logsumexp(
            scores.masked_fill(~causal_mask, -torch.inf), dim=-1
        ) * math.log2(math.e)
        for kv_stage in (2, 3, 4):
            with self.subTest(kv_stage=kv_stage):
                code, (out, lse) = code_and_output(
                    cute_causal_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4_deep_1cta",
                    cute_flash_kv_stage=kv_stage,
                    cute_flash_causal_kv_order="descending",
                    cute_flash_causal_loop_split=True,
                )
                self.assertIn("flash_num_active_kv", code)
                self.assertIn("for flash_kv_mask_iter in cutlass.range(", code)
                self.assertIn("for flash_kv_unmask_iter in cutlass.range(", code)
                self.assertIn("flash_k_prod.tail()", code)
                self.assertIn("flash_v_prod.tail()", code)
                self.assertNotIn("flash_kv_prod", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_fa4_deep_one_cta_persistent_boundary(self) -> None:
        q, k, v = (
            torch.randn(1, 1, 38400, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_deep_1cta",
            cute_flash_kv_stage=2,
            cute_flash_persistent=True,
            cute_flash_persistent_ctas_per_sm=1,
        )
        self.assertIn("while flash_tile_id < 150", code)
        self.assertIn("flash_k_prod.tail()", code)
        self.assertIn("flash_v_prod.tail()", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_causal_two_cta_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        causal_mask = torch.ones(512, 512, dtype=torch.bool, device=DEVICE).tril()
        expected_lse = torch.logsumexp(
            scores.masked_fill(~causal_mask, -torch.inf), dim=-1
        ) * math.log2(math.e)

        code, (out, lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_2cta_causal",
            cute_flash_kv_stage=2,
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
        )

        self.assertIn("cute.arch.cluster_idx()[0]", code)
        self.assertIn("flash_q_mma_tile1 + cutlass.Int32(1)", code)
        self.assertIn("cute_tcgen05_flash.CtaGroup.TWO", code)
        self.assertIn("is_two_cta=True", code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_sm103_ldred_codegen(self) -> None:
        q, k, v = (
            torch.empty(1, 1, 32768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        dense_bound = cute_dense_attention.bind((q, k, v))
        dense_config = helion.Config(
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_softmax_disc=False,
            cute_flash_s_load_rep=32,
            cute_flash_rowmax="tmem",
        )
        with patch.object(
            dense_bound.env.config_spec, "target_device_capability", (10, 3)
        ):
            dense_code = dense_bound.to_code(dense_config)
        self.assertIn("LdRed32x32bOp", dense_code)
        self.assertIn("flash_hw_row_max", dense_code)
        self.assertNotIn("fmax_reduce_packed(tLDrS, flash_row_max)", dense_code)

        with patch.object(
            dense_bound.env.config_spec, "target_device_capability", (10, 0)
        ):
            b200_code = dense_bound.to_code(dense_config)
        self.assertNotIn("LdRed32x32bOp", b200_code)
        self.assertIn("fmax_reduce_packed(tLDrS, flash_row_max)", b200_code)

        causal_bound = cute_causal_attention.bind((q, k, v))
        causal_config = helion.Config(
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
            cute_flash_s_load_rep=32,
            cute_flash_rowmax="tmem",
        )
        with patch.object(
            causal_bound.env.config_spec, "target_device_capability", (10, 3)
        ):
            causal_code = causal_bound.to_code(causal_config)
        self.assertIn("LdRed32x32bOp", causal_code)
        self.assertIn("disc_rowmax_ldred", causal_code)
        self.assertIn("fa4_disc_rowmax_causal_store_balanced", causal_code)

        modified_bound = cute_softcap_attention.bind((q, k, v))
        with patch.object(
            modified_bound.env.config_spec, "target_device_capability", (10, 3)
        ):
            modified_code = modified_bound.to_code(dense_config)
        self.assertNotIn("LdRed32x32bOp", modified_code)

    def test_flash_attention_sm103_specialized_softmax_codegen_gates(self) -> None:
        resident_q, resident_k, resident_v = (
            torch.empty(1, 1, 32768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        resident_seed = _cute_flash.flash_attention_seed_config(
            64,
            256,
            dtype=torch.float16,
            standard_dense_output=True,
            target_device_capability=(10, 3),
        )
        assert resident_seed is not None
        resident_config = helion.Config(**resident_seed.config)
        resident_bound = cute_dense_attention.bind((resident_q, resident_k, resident_v))
        with patch.object(
            resident_bound.env.config_spec, "target_device_capability", (10, 3)
        ):
            resident_code = resident_bound.to_code(resident_config)
        self.assertIn("resident_softmax_value_graph", resident_code)
        self.assertNotIn("f16x2_xu=True", resident_code)
        for fallback_target in ((10, 0), (10, 4)):
            with patch.object(
                resident_bound.env.config_spec,
                "target_device_capability",
                fallback_target,
            ):
                fallback_code = resident_bound.to_code(resident_config)
            self.assertNotIn("resident_softmax_value_graph", fallback_code)

        off_seed_config = helion.Config(
            **{**resident_config.config, "cute_flash_e2e_offset": 4}
        )
        with patch.object(
            resident_bound.env.config_spec, "target_device_capability", (10, 3)
        ):
            off_seed_code = resident_bound.to_code(off_seed_config)
        self.assertIn("resident_softmax_value_graph", off_seed_code)

        q, k, v = (
            torch.empty(1, 1, 262144, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        long_resident_seed = _cute_flash.flash_attention_seed_config(
            64,
            2048,
            dtype=torch.float16,
            standard_dense_output=True,
            target_device_capability=(10, 3),
        )
        assert long_resident_seed is not None
        config = helion.Config(**long_resident_seed.config)
        dense_bound = cute_dense_attention.bind((q, k, v))
        with patch.object(
            dense_bound.env.config_spec, "target_device_capability", (10, 3)
        ):
            sm103_code = dense_bound.to_code(config)
        self.assertIn("resident_softmax_value_graph", sm103_code)
        self.assertNotIn("f16x2_xu=True", sm103_code)

        with patch.object(
            dense_bound.env.config_spec, "target_device_capability", (10, 0)
        ):
            b200_code = dense_bound.to_code(config)
        self.assertNotIn("resident_softmax_value_graph", b200_code)
        self.assertNotIn("f16x2_xu=True", b200_code)

        long_lse_bound = cute_dense_attention_with_lse.bind((q, k, v))
        # Admit the measured target config through normalization so this test
        # isolates the graph-level LSE gate in flash codegen.
        with (
            patch.object(
                long_lse_bound.env.config_spec,
                "target_device_capability",
                (10, 3),
            ),
            patch.object(
                long_lse_bound.env.config_spec,
                "_cute_flash_standard_dense_output",
                True,
            ),
        ):
            long_lse_code = long_lse_bound.to_code(config)
        self.assertNotIn("resident_softmax_value_graph", long_lse_code)
        self.assertNotIn("f16x2_xu=True", long_lse_code)

        lse_bound = cute_dense_attention_with_lse.bind(
            (resident_q, resident_k, resident_v)
        )
        with (
            patch.object(
                lse_bound.env.config_spec, "target_device_capability", (10, 3)
            ),
            patch.object(
                lse_bound.env.config_spec,
                "_cute_flash_standard_dense_output",
                True,
            ),
        ):
            lse_code = lse_bound.to_code(resident_config)
        self.assertNotIn("f16x2_xu=True", lse_code)
        self.assertNotIn("resident_softmax_value_graph", lse_code)

        modified_bound = cute_softcap_attention.bind(
            (resident_q, resident_k, resident_v)
        )
        # As above, broaden only config validation; the modifier remains in
        # the graph and must independently disable the target-only lowering.
        with (
            patch.object(
                modified_bound.env.config_spec,
                "target_device_capability",
                (10, 3),
            ),
            patch.object(
                modified_bound.env.config_spec,
                "_cute_flash_standard_dense_output",
                True,
            ),
        ):
            modified_code = modified_bound.to_code(resident_config)
        self.assertNotIn("resident_softmax_value_graph", modified_code)

    def test_flash_attention_target_packed_exp2_matches_sdpa_and_preserves_tail(
        self,
    ) -> None:
        capability = torch.cuda.get_device_capability()
        target_policy = get_flash_target_policy(capability)
        dense_policy = target_policy.tuning.dense_policy(2048)
        if (
            not target_policy.hardware.supports_packed_f16x2_exp2
            or dense_policy is None
            or dense_policy.packed_exp2_mode is not FlashPackedExp2Mode.ALL_XU
        ):
            self.skipTest("target has no packed f16x2 exp2 lowering")

        sequence_length = 262_144
        kv_shape = (1, 1, sequence_length, 64)
        q_shape = kv_shape
        q = torch.zeros(q_shape, dtype=torch.float16, device=DEVICE)
        k = torch.zeros(kv_shape, dtype=torch.float16, device=DEVICE)
        v = torch.full(kv_shape, -2.0, dtype=torch.float16, device=DEVICE)
        q[..., 0] = 1.0
        k[..., 0] = -26.0 * math.sqrt(64) / math.log2(math.e)
        k[..., 0, 0] = 0.0
        v[..., 0, :] = 2.0
        seed = _cute_flash.flash_attention_seed_config(
            64,
            2048,
            standard_dense_output=True,
            target_device_capability=capability,
        )
        assert seed is not None
        config = helion.Config(**seed.config)
        bound = cute_dense_attention.bind((q, k, v))
        code = bound.to_code(config)
        compiled = bound.compile_config(config)
        self.assertIn("f16x2_xu=True", code)

        out = compiled(q, k, v)
        repeated = compiled(q, k, v)
        effective_tail_log2 = (
            k[0, 0, 1, 0].float().item() / math.sqrt(64) * math.log2(math.e)
        )
        tail_mass = (sequence_length - 1) * 2.0**effective_tail_log2
        expected = (2.0 - 2.0 * tail_mass) / (1.0 + tail_mass)

        self.assertTrue(torch.equal(out, repeated))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess((out.float() - expected).abs().max().item(), 5e-5)

        torch.manual_seed(2048)
        random_q = torch.randn(q_shape, dtype=torch.float16, device=DEVICE)
        random_k = torch.randn(kv_shape, dtype=torch.float16, device=DEVICE)
        random_v = torch.randn(kv_shape, dtype=torch.float16, device=DEVICE)
        random_out = compiled(random_q, random_k, random_v)
        random_expected = torch.nn.functional.scaled_dot_product_attention(
            random_q, random_k, random_v
        )
        torch.testing.assert_close(random_out, random_expected, atol=0.002, rtol=0.02)

    def _check_flash_attention_target_dense_resident(
        self, num_kv: int, seed_value: int
    ) -> None:
        capability = torch.cuda.get_device_capability()
        dense_policy = get_flash_target_policy(capability).tuning.dense_policy(num_kv)
        if (
            dense_policy is None
            or dense_policy.softmax_lowering
            is not FlashSoftmaxLowering.RESIDENT_VALUE_GRAPH
        ):
            self.skipTest("target has no dense resident flash lowering")

        torch.manual_seed(seed_value)
        sequence_length = num_kv * 128
        q, k, v = (
            torch.randn(
                1,
                1,
                sequence_length,
                64,
                dtype=torch.float16,
                device=DEVICE,
            )
            for _ in range(3)
        )
        seed = _cute_flash.flash_attention_seed_config(
            64,
            num_kv,
            dtype=torch.float16,
            standard_dense_output=True,
            target_device_capability=capability,
        )
        assert seed is not None
        config = helion.Config(**seed.config)
        bound = cute_dense_attention.bind((q, k, v))
        code = bound.to_code(config)
        compiled = bound.compile_config(config)
        self.assertIn("resident_softmax_value_graph", code)
        self.assertNotIn("f16x2_xu=True", code)

        out = compiled(q, k, v)
        repeated = compiled(q, k, v)
        torch.cuda.synchronize()
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        diff = (out.float() - expected.float()).abs()
        normalized_rmse = torch.sqrt(
            (diff * diff).mean(dtype=torch.float64)
        ) / torch.sqrt((expected.float() * expected.float()).mean(dtype=torch.float64))
        self.assertTrue(torch.equal(out, repeated))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(diff.max().item(), 0.015)
        self.assertLess(normalized_rmse.item(), 0.004)
        torch.testing.assert_close(out, expected, atol=0.01, rtol=0.02)

        if num_kv == 1024:
            tail_q = torch.zeros_like(q)
            tail_k = torch.zeros_like(k)
            tail_v = torch.full_like(v, -2.0)
            tail_q[..., 0] = 1.0
            tail_k[..., 0] = -26.0 * math.sqrt(64) / math.log2(math.e)
            tail_k[..., 0, 0] = 0.0
            tail_v[..., 0, :] = 2.0
            tail_out = compiled(tail_q, tail_k, tail_v)
            tail_repeated = compiled(tail_q, tail_k, tail_v)
            effective_tail_log2 = (
                tail_k[0, 0, 1, 0].float().item() / math.sqrt(64) * math.log2(math.e)
            )
            tail_mass = (sequence_length - 1) * 2.0**effective_tail_log2
            tail_expected = (2.0 - 2.0 * tail_mass) / (1.0 + tail_mass)
            self.assertTrue(torch.equal(tail_out, tail_repeated))
            self.assertTrue(torch.isfinite(tail_out).all())
            self.assertLess((tail_out.float() - tail_expected).abs().max().item(), 5e-5)

    def test_flash_attention_target_dense32_resident_matches_sdpa(self) -> None:
        self._check_flash_attention_target_dense_resident(256, 107)

    def test_flash_attention_target_dense64_resident_matches_sdpa(self) -> None:
        self._check_flash_attention_target_dense_resident(512, 111)

    def test_flash_attention_target_dense128_resident_matches_sdpa(self) -> None:
        self._check_flash_attention_target_dense_resident(1024, 113)

    def test_flash_attention_target_ldred_matches_sdpa(self) -> None:
        capability = torch.cuda.get_device_capability()
        target_policy = get_flash_target_policy(capability)
        if not target_policy.hardware.supports_tmem_row_reduce:
            self.skipTest("target has no tcgen05.ld.red flash lowering")
        q, k, v = (
            torch.randn(1, 1, 32768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        dense_config = helion.Config(
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_softmax_disc=False,
            cute_flash_s_load_rep=32,
            cute_flash_rowmax="tmem",
        )
        dense_bound = cute_dense_attention.bind((q, k, v))
        with patch.object(
            dense_bound.env.config_spec, "target_device_capability", capability
        ):
            dense_code = dense_bound.to_code(dense_config)
            dense_out = dense_bound.compile_config(dense_config)(q, k, v)
        self.assertIn("LdRed32x32bOp", dense_code)
        torch.testing.assert_close(
            dense_out,
            torch.nn.functional.scaled_dot_product_attention(q, k, v),
            atol=1e-2,
            rtol=1e-2,
        )

        causal_config = helion.Config(
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
            cute_flash_s_load_rep=32,
            cute_flash_rowmax="tmem",
        )
        causal_bound = cute_causal_attention.bind((q, k, v))
        with patch.object(
            causal_bound.env.config_spec, "target_device_capability", capability
        ):
            causal_code = causal_bound.to_code(causal_config)
            causal_out, _lse = causal_bound.compile_config(causal_config)(q, k, v)
        self.assertIn("disc_rowmax_ldred", causal_code)
        torch.testing.assert_close(
            causal_out,
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True),
            atol=1e-2,
            rtol=1e-2,
        )

    def test_flash_attention_ring2_stat_handoff_persistent_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 64, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            # 192 work items exceed B200's 148-CTA persistent grid, forcing
            # phase and ring-index state to carry into a second work item.
            cute_flash_pipeline_family="fa4",
            cute_flash_stat_transport="ring2",
            cute_flash_persistent=True,
            cute_flash_persistent_ctas_per_sm=1,
        )

        self.assertIn("flash_s_corr_prod_index = cutlass.Int32(0)", code)
        self.assertIn("flash_s_corr_cons_index = cutlass.Int32(0)", code)
        self.assertIn("flash_s_corr_prod_index ^= 1", code)
        self.assertIn("flash_s_corr_cons_index ^= 1", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_causal_two_cta_modifier_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 1, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 1, 512, 512, dtype=torch.float16, device=DEVICE) * 0.25
        code, out = code_and_output(
            cute_causal_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_2cta_causal",
        )
        self.assertIn("add_score_bias_t2r", code)
        self.assertIn("flash_q_mma_tile0 * cutlass.Int32(2)", code)
        causal_mask = torch.ones(512, 512, dtype=torch.bool, device=DEVICE).tril()
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias.masked_fill(~causal_mask, -torch.inf),
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_causal_two_cta_tma_epilogue_matches_sdpa(
        self,
    ) -> None:
        q, k, v = (
            torch.randn(1, 1, 4096, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, (out, _lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_2cta_causal",
            cute_flash_epi_tma=True,
        )
        self.assertIn("_flash_tma_o", code)
        self.assertIn("flash_mma_tile_coord_v", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_zero_threshold_publishes_computed_alpha(
        self,
    ) -> None:
        q = torch.ones(1, 1, 256, 64, dtype=torch.float16, device=DEVICE)
        k = torch.zeros_like(q)
        k[:, :, 128:, :] = math.log(2.0) / 8.0
        v = torch.zeros_like(q)
        v[:, :, :128, :] = 1.0
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_topology="fa4",
            cute_flash_softmax_disc=False,
            cute_flash_exp2_impl="split",
            cute_flash_rescale_threshold=0.0,
        )

        exp_call = code.index("flash_p_sum = _helion_flash_rt.fa4_sp_exp_convert_store")
        alpha_compute = code.index("flash_alpha = cute.math.exp2(", exp_call)
        rowsum_update = code.index(
            "flash_row_sum = flash_row_sum * flash_alpha", alpha_compute
        )
        alpha_publish = code.index(" = flash_alpha", alpha_compute, rowsum_update)
        self.assertLess(exp_call, alpha_compute)
        self.assertLess(alpha_compute, alpha_publish)

        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_fp16_rescale_threshold_stays_finite(self) -> None:
        q = torch.ones(1, 1, 256, 64, dtype=torch.float16, device=DEVICE)
        k = torch.zeros_like(q)
        k[:, :, 128:, :] = 20.0 * math.log(2.0) / 8.0
        v = torch.zeros_like(q)
        v[:, :, :128, :] = 1.0
        with patch.dict(
            os.environ,
            {"HELION_CUTE_FLASH_RESCALE_THRESHOLD": "32"},
            clear=False,
        ):
            code, out = code_and_output(
                cute_dense_attention,
                (q, k, v),
                block_sizes=[1, 128, 128],
                cute_flash_topology="fa4",
                cute_flash_kv_order="ascending",
            )

        self.assertIn("flash_acc_log >= -8.0", code)
        self.assertTrue(torch.isfinite(out).all())
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_dense_16k_clc_seed_matches_sdpa(self) -> None:
        # 16k seq x 32 heads x 2 batches gives a (64, 32, 2) tile space
        # (4096 work items >> the 148-CTA grid), which exercises the CLC
        # dynamic scheduler the same way the original 128k shape did at
        # 1/64th the FLOPs — no scheduler threshold sits between them.
        q, k, v = (
            torch.randn(2, 32, 16384, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_clc",
            cute_flash_clc_heads_per_batch=32,
            cute_flash_clc_stages=2,
        )

        self.assertIn(
            "flash_clc_pipeline = cutlass_pipeline_flash."
            "PipelineClcFetchAsync.create("
            "barrier_storage=storage.clc_mbar_ptr.data_ptr(), num_stages=2,",
            code,
        )
        self.assertIn("problem_shape_ntile_mnl=(64, 32, 2)", code)
        self.assertIn(
            "flash_m_pair = cutlass.Int32(64 - 1) - "
            "cutlass.Int32(flash_clc_work.tile_idx[0])",
            code,
        )
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_dense_role_chain_seed_matches_sdpa(
        self,
    ) -> None:
        # The role-chain pins are seq-independent codegen properties; 8k
        # (64 kv tiles, many pipeline wraps) replaces the original 64k.
        q, k, v = (
            torch.randn(1, 1, 8192, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_epi_stg=True,
            cute_flash_role_map="fa4",
            cute_flash_role_chain=True,
            cute_flash_split_p_arrive=True,
        )

        self.assertIn("elif warp_idx == 13:", code)
        self.assertIn("elif warp_idx == 14:", code)
        self.assertIn("mbar_ptr=flash_pfor2_ptr + 0", code)
        self.assertIn("fa4_store_o_smem_to_gmem", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_two_cta_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(2, 16, 1024, 128, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        for epi_tma in (True, False):
            with self.subTest(epi_tma=epi_tma):
                code, out = code_and_output(
                    cute_dense_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_topology="fa4",
                    cute_flash_persistent=True,
                    cute_flash_use_2cta=True,
                    cute_flash_epi_tma=epi_tma,
                )

                self.assertIn("cta_group=2", code)
                self.assertIn("is_two_cta=True", code)
                self.assertIn("smem_offset=-2048", code)
                self.assertIn("flash_q_mma_tile0 * 2", code)
                self.assertIn("'use_2cta_instrs': True", code)
                self.assertIn(
                    "flash_grid_dim = cutlass.Int32(cute.arch.cluster_dim()[0])",
                    code,
                )
                self.assertIn(f"'epi_tma': {epi_tma}", code)
                self.assertEqual(
                    _SCOPED_CORR_EPI_2CTA.search(code) is not None, epi_tma
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_two_cta_clamps_fragment_epilogue(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = resolve_flash_config(
                128,
                8,
                {
                    "cute_flash_topology": "fa4",
                    "cute_flash_use_2cta": True,
                    "cute_flash_epi_tma": False,
                    "cute_flash_epi_stg": True,
                    "cute_flash_epi_stg_gmem": "pair",
                },
            )

        self.assertTrue(cfg.use_2cta_instrs)
        self.assertTrue(cfg.epi_stg)
        self.assertEqual(cfg.epi_stg_gmem, "stage")

    def test_flash_attention_fa4_dense_hd64_two_cta_matches_sdpa(self) -> None:
        # 32768 (128 m-pairs) and 65536 (256 m-pairs) cover both sides of
        # the 148-SM persistent-grid wrap; 131072 was dropped — it only
        # added more waves of the already-wrapping schedule.
        for seq_len in (32768, 65536):
            with self.subTest(seq_len=seq_len):
                q, k, v = (
                    torch.randn(1, 1, seq_len, 64, dtype=torch.float16, device=DEVICE)
                    for _ in range(3)
                )
                code, out = code_and_output(
                    cute_dense_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_topology="fa4",
                    cute_flash_persistent=True,
                    cute_flash_use_2cta=True,
                    cute_flash_epi_tma=True,
                    cute_flash_exp2_packet="8x2",
                    cute_flash_precompute_qk_desc=True,
                    cute_flash_split_p_arrive=True,
                    cute_flash_stat_transport="single",
                    cute_flash_softmax_disc=False,
                )

                self.assertIn("cta_group=2", code)
                self.assertIn("is_two_cta=True", code)
                self.assertIn("elif warp_idx < 4:", code)
                self.assertIn("mbarrier_init(flash_pfor_ptr + flash_st, 512)", code)
                self.assertIn("mbarrier_init(flash_pfor2_ptr + flash_st, 256)", code)
                self.assertIsNotNone(_SCOPED_CORR_EPI_2CTA.search(code))
                self.assertIn("'use_2cta_instrs': True", code)
                self.assertIn(
                    "mbar_spin_wait(flash_s0_corr_empty_ptr + 0, "
                    "flash_s_corr_prod_phase",
                    code,
                )
                self.assertIn("gemm_ptx_precomputed_qk_static", code)
                self.assertIn(
                    "early_split_publish=True, pair_batch=8, emu_batch=2", code
                )

                expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_bf16_dense_two_cta_lse_matches_reference(self) -> None:
        seq_len = 32_768
        q = torch.zeros(1, 1, seq_len, 64, dtype=torch.bfloat16, device=DEVICE)
        k = torch.zeros_like(q)
        v = torch.empty_like(q)
        q[..., 0] = torch.linspace(-4.0, 4.0, seq_len, device=DEVICE).to(torch.bfloat16)
        k[..., 0::2, 0] = -1.0
        k[..., 1::2, 0] = 1.0
        v_neg = torch.linspace(-1.0, 0.5, 64, device=DEVICE).to(torch.bfloat16)
        v_pos = torch.linspace(0.75, -0.25, 64, device=DEVICE).to(torch.bfloat16)
        v[..., 0::2, :] = v_neg
        v[..., 1::2, :] = v_pos

        config: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_pipeline_family": "fa4_2cta",
            "cute_flash_persistent": False,
            "cute_flash_stat_transport": "single",
            "cute_flash_exp2_packet": "8x2",
        }
        resolved = resolve_flash_config(
            64,
            seq_len // 128,
            config,
            dtype=torch.bfloat16,
            standard_dense_output=False,
        )
        self.assertTrue(resolved.use_2cta_instrs)
        self.assertEqual(resolved.pipeline_family, "fa4_2cta")
        self.assertEqual(resolved.stat_transport, "single")

        code, (out, lse) = code_and_output(
            cute_dense_attention_with_lse, (q, k, v), **config
        )
        self.assertIn("is_two_cta=True", code)
        self.assertIn("_flash_mLSE[", code)

        # Half of the keys have each score sign, giving an O(N) reference.
        a = q[..., 0].float() / math.sqrt(64)
        pos_weight = torch.sigmoid(2.0 * a)[..., None]
        expected_out = (
            (1.0 - pos_weight) * v_neg.float() + pos_weight * v_pos.float()
        ).to(torch.bfloat16)
        expected_lse = (math.log(seq_len // 2) + torch.logaddexp(-a, a)) * math.log2(
            math.e
        )
        torch.testing.assert_close(out, expected_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_bf16_2cta_seed_matches_sdpa(self) -> None:
        # The fa4_2cta seed (and its 8x2 packet resolution) is selected
        # identically for every num_kv >= 256, so the original 524288 seq
        # guarded no threshold; 32768 still wraps the persistent grid
        # (128 m-pairs x 2 CTAs > 148 SMs) at 1/256th the FLOPs.
        seq_len = 32_768
        seeds = _cute_flash.flash_attention_seed_configs(
            64,
            seq_len // 128,
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        seed = next(
            seed
            for seed in seeds
            if resolve_flash_config(
                64,
                seq_len // 128,
                seed.config,
                dtype=torch.bfloat16,
                standard_dense_output=True,
            ).pipeline_family
            == "fa4_2cta"
        )
        self.assertEqual(seed.config["block_sizes"], [1, 128, 128])
        resolved = resolve_flash_config(
            64,
            seq_len // 128,
            seed.config,
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        self.assertTrue(resolved.use_2cta_instrs)
        self.assertEqual(resolved.exp2_packet, "8x2")

        torch.manual_seed(20260814)
        q, k, v = (
            torch.randn(1, 1, seq_len, 64, dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(cute_dense_attention, (q, k, v), **seed.config)
        self.assertIn("is_two_cta=True", code)
        self.assertIn("pair_batch=8, emu_batch=2", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_bf16_dense_256kv_seed_matches_sdpa(self) -> None:
        # An epi_tma seed exists for every num_kv >= 256 (exact-match
        # policy tables aside, the structural seeds are num_kv-invariant),
        # so the original 262144/2048kv seq guarded no threshold.
        seq_len = 32_768
        seeds = _cute_flash.flash_attention_seed_configs(
            64,
            seq_len // 128,
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        seed = next(
            seed
            for seed in seeds
            if resolve_flash_config(
                64,
                seq_len // 128,
                seed.config,
                dtype=torch.bfloat16,
                standard_dense_output=True,
            ).epi_tma
        )
        resolved = resolve_flash_config(
            64,
            seq_len // 128,
            seed.config,
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        self.assertTrue(resolved.epi_tma)

        torch.manual_seed(20260815)
        q, k, v = (
            torch.randn(1, 1, seq_len, 64, dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(cute_dense_attention, (q, k, v), **seed.config)
        repeated = code_and_output(cute_dense_attention, (q, k, v), **seed.config)[1]
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        self.assertIn("_flash_tma_o", code)
        self.assertTrue(torch.equal(out, repeated))
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_large_direct_output_requires_tma(self) -> None:
        self.assertFalse(_cute_flash._flash_output_requires_tma(1, (1 << 31) - 1, 1))
        self.assertFalse(_cute_flash._flash_output_requires_tma(1, 1 << 31, 1))
        self.assertTrue(_cute_flash._flash_output_requires_tma(1, (1 << 31) + 1, 1))
        self.assertFalse(_cute_flash._flash_output_requires_tma(32, 1_048_576, 64))
        self.assertTrue(_cute_flash._flash_output_requires_tma(256, 262_144, 64))

    def test_flash_attention_odd_large_output_uses_tuned_generic_fallback(
        self,
    ) -> None:
        num_kv = 2049
        with self.assertRaisesRegex(InvalidConfig, "pipeline family.*not legal"):
            _cute_flash.flash_autotune_fragments(
                64,
                num_kv,
                num_bh=256,
                dtype=torch.float16,
                standard_dense_output=True,
                output_requires_tma=True,
            )

        q, k, v = (
            torch.empty(
                8,
                32,
                num_kv * 128,
                64,
                dtype=torch.float16,
                device="meta",  # @ignore-device-lint
            )
            for _ in range(3)
        )
        fallback_kernel = helion.kernel(
            backend="cute",
            static_shapes=True,
            disable_autotuner_heuristics=True,
        )(cute_dense_attention.fn)
        bound = fallback_kernel.bind((q, k, v))
        spec = bound.config_spec
        self.assertFalse(spec.cute_flash_search_enabled)
        self.assertTrue(spec.cute_attention_generic_fallback_enabled)
        self.assertEqual(spec.compiler_seed_configs, [])

        initial = spec.default_config()
        self.assertEqual(initial.config["block_sizes"], [1, 64, 64])
        config_gen = spec.create_config_generation()
        population = config_gen.random_population(30)
        self.assertTrue(
            any(
                config.config.get("block_sizes") == [1, 64, 64] for config in population
            )
        )
        self.assertTrue(
            all(
                config.config["block_sizes"][1] >= 64
                and config.config["block_sizes"][2] >= 64
                for config in population
            )
        )
        self.assertGreater(
            len(
                {
                    tuple(config.config["block_sizes"])
                    for config in population
                    if "block_sizes" in config.config
                }
            ),
            1,
        )
        for config in (initial, helion.Config(block_sizes=[1, 128, 128])):
            code = bound.to_code(config)
            self.assertFalse(_flash_fired(code))
            self.assertIn("cutlass.Int64", code)

    def test_flash_attention_generic_fallback_vetoes_multiple_loops(self) -> None:
        def run_detection(requires_ws_order: tuple[bool, bool]) -> ConfigSpec:
            spec = ConfigSpec(backend=_cute_backend.CuteBackend())
            for block_id, size_hint in enumerate((256, 262_144, 262_144)):
                spec.block_sizes.append(
                    BlockSizeSpec(block_id=block_id, size_hint=size_hint)
                )
            env = SimpleNamespace(
                config_spec=spec,
                # The fallback targets read the root batch block's source
                # (``_attention_unit_fixed_block``): an autotuned block here.
                block_sizes={
                    0: SimpleNamespace(size=256, block_size_source=None),
                    1: SimpleNamespace(size=262_144, block_size_source=None),
                    2: SimpleNamespace(size=262_144, block_size_source=None),
                },
            )
            device_ir = DeviceIR()
            device_ir.grid_block_ids = [[0, 1]]
            for graph_id in range(2):
                graph = torch.fx.Graph()
                graph.output(())
                device_ir.graphs.append(
                    ForLoopGraphInfo(
                        graph_id=graph_id,
                        graph=graph,
                        node_args=[],
                        block_ids=[2],
                    )
                )
            patterns = [
                SimpleNamespace(
                    head_dim=64,
                    head_dim_v=64,
                    io_dtype=torch.float16,
                    v_k_major=False,
                    score_rank=3,
                    batch_block_id=None,
                    flattened=None,
                    is_causal=False,
                    score_plan=SimpleNamespace(
                        has_kv_tile_pruning=False,
                        requires_ws_overlap=requires_ws,
                        modifiers=(),
                        modifier_kinds=(DENSE_SCORE_KIND,),
                        is_flex=False,
                        has_list_walk=False,
                        head_dim=64,
                        head_dim_v=None,
                        asymmetric_head_dims=False,
                        kv_group=1,
                    ),
                )
                for requires_ws in requires_ws_order
            ]
            with (
                patch.object(CompileEnvironment, "current", return_value=env),
                patch.object(
                    _attention_match,
                    "_attention_flash_gate_enabled",
                    return_value=True,
                ),
                patch.object(
                    _attention_match,
                    "_attention_flash_supported",
                    return_value=True,
                ),
                patch.object(
                    _attention_match,
                    "_attention_softmax_pattern_head_dim",
                    side_effect=patterns,
                ),
                # No graph here calls the two loops, so their statistics have
                # no start to read.
                patch.object(
                    _attention_match,
                    "_attention_loop_starts_fused",
                    return_value=True,
                ),
                patch.object(
                    _cute_flash,
                    "_flash_output_requires_tma",
                    return_value=True,
                ),
                # The output-plan facts of a dense output-only kernel whose
                # operands take 4-D TMA maps (the graphs here are empty).
                patch.object(
                    _cute_flash,
                    "flash_graph_output_facts",
                    return_value=SimpleNamespace(
                        lse_plan_valid=True,
                        small_biased_candidate=False,
                        standard_dense_output=True,
                        dense_lse_output=False,
                        standard_causal_output=False,
                        has_row_epilogue=False,
                        supports_tensor_4d_tma=True,
                        tensor_4d_batch_heads=None,
                    ),
                ),
            ):
                surface = _attention_match.detect_flash_search_surface(device_ir)
            self.assertIsNone(surface)
            return spec

        for requires_ws_order in ((False, True), (True, False)):
            with self.subTest(requires_ws_order=requires_ws_order):
                spec = run_detection(requires_ws_order)
                self.assertFalse(spec.cute_flash_search_enabled)
                self.assertTrue(spec.cute_attention_generic_fallback_enabled)
                self.assertGreaterEqual(
                    spec.block_sizes.block_id_lookup(1).autotuner_min,
                    64,
                )
                self.assertGreaterEqual(
                    spec.block_sizes.block_id_lookup(2).autotuner_min,
                    64,
                )

    def test_flash_attention_large_direct_lse_declines_search(self) -> None:
        # O can use TMA once it crosses the Int32 element-coordinate limit, but
        # LSE is still stored through a direct (seq, batch) layout.
        q, k, v = (
            torch.empty(
                1,
                2049,
                1_048_576,
                64,
                dtype=torch.bfloat16,
                device="meta",  # @ignore-device-lint
            )
            for _ in range(3)
        )
        bound = cute_dense_attention_with_lse.bind((q, k, v))
        self.assertFalse(bound.config_spec.cute_flash_search_enabled)

    def test_flash_attention_clc_preserves_explicit_flattened_geometry(self) -> None:
        q, k, v = (
            torch.randn(2, 32, 8192, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_topology="fa4",
            cute_flash_persistent=True,
            cute_flash_clc=True,
            cute_flash_clc_heads_per_batch=64,
        )

        self.assertIn("problem_shape_ntile_mnl=(32, 64, 1)", code)
        self.assertIn(
            "flash_clc_consumer_state.index * cutlass.Int32(4)).align(16)", code
        )
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_clc_flat_grid_matches_sdpa(self) -> None:
        """The CLC loop's flat launch (a heads split above CUDA's cap on the
        grid's y and z, 65,536 batch heads) with the cap lowered to 4, so 24
        batch heads over three Q pairs take it: every CTA decodes its batch
        head and Q pair from the linear index."""
        q, k, v = (
            torch.randn(3, 8, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        with patch.object(_cute_flash, "_CUDA_GRID_YZ_MAX", 4):
            code, out = code_and_output(
                cute_dense_attention,
                (q, k, v),
                block_sizes=[1, 128, 128],
                cute_flash_topology="fa4",
                cute_flash_persistent=True,
                cute_flash_clc=True,
            )

        self.assertIn("problem_shape_ntile_mnl=(72, 1, 1)", code)
        self.assertIn("flash_bh = flash_clc_place // cutlass.Int32(3)", code)
        self.assertIn("'clc_flat_grid': True", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_late_rejection_is_safe(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        with (
            patch(
                "helion._compiler.cute.backend._detect_specialized_mma_loop",
                return_value=True,
            ),
            patch.object(_cute_flash, "codegen_attention_flash", return_value=False),
            self.assertRaisesRegex(BackendUnsupported, "failed late validation"),
        ):
            bound = cute_dense_attention.bind((q, k, v))
            bound.to_code(helion.Config(block_sizes=[1, 128, 128]))

    def test_flash_attention_bfloat16_fires_and_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 128, dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention, (q, k, v), block_sizes=[1, 128, 128]
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("cutlass.BFloat16", code)
        self.assertIn("_flash_tma_o", code)
        self.assertIn("sO = storage.sO.get_tensor", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)

    def test_flash_attention_causal_fires_and_matches_sdpa(self) -> None:
        for head_dim in (64, 128):
            with (
                self.subTest(head_dim=head_dim),
                patch.dict(
                    os.environ,
                    {"HELION_CUTE_FLASH_TOPOLOGY": "fa4"},
                    clear=False,
                ),
            ):
                q, k, v = (
                    torch.randn(2, 8, 256, head_dim, dtype=torch.float16, device=DEVICE)
                    for _ in range(3)
                )
                code, (out, lse) = code_and_output(
                    cute_causal_attention, (q, k, v), block_sizes=[1, 128, 128]
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("fa4_disc_rowmax_causal_store_balanced", code)
                self.assertIn("flash_lpt_group", code)
                self.assertIn("flash_s0_corr_full_ptr", code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    is_causal=True,
                )
                scores = torch.matmul(
                    q.float(), k.float().transpose(-1, -2)
                ) / math.sqrt(head_dim)
                causal_mask = torch.ones(
                    256,
                    256,
                    dtype=torch.bool,
                    device=DEVICE,
                ).tril()
                expected_lse = torch.logsumexp(
                    scores.masked_fill(~causal_mask, -torch.inf), dim=-1
                ) * math.log2(math.e)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_asymmetric_head_dims_match_reference(self) -> None:
        """The MLA prefill pair (192-wide Q/K, 128-wide V/O) runs on the FA4 body."""
        q = torch.randn(2, 4, 512, 192, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(2, 4, 512, 192, dtype=torch.bfloat16, device=DEVICE)
        v = torch.randn(2, 4, 512, 128, dtype=torch.bfloat16, device=DEVICE)
        code, out = code_and_output(
            cute_causal_attention_dv, (q, k, v), block_sizes=[1, 128, 128]
        )
        self.assertTrue(_flash_fired(code))
        # Q/K tiles and the K TMA box are 192 wide; V's box, the TMEM output
        # accumulators (O1 at column 256 + 128) and the output tiles are 128.
        self.assertIn("head_dim_v=128", code)
        self.assertIn("cute.select((128, 128, 192), mode=[1, 2])", code)
        self.assertIn("cute.select((128, 128, 128), mode=[1, 2])", code)
        self.assertIn("flash_tmem_ptr + 384", code)
        self.assertIn("cute.select((128, 128, 128), mode=[0, 1])", code)
        # The aliased ring is armed with V's bytes and topped up before K.
        self.assertIn("tx_count=flash_v_bytes", code)
        self.assertIn("flash_k_bytes - flash_v_bytes", code)
        self.assertNotIn("sO = storage.sO.get_tensor", code)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(192)
        causal_mask = torch.ones(512, 512, dtype=torch.bool, device=DEVICE).tril()
        probs = torch.softmax(scores.masked_fill(~causal_mask, -torch.inf), dim=-1)
        expected = torch.matmul(probs, v.float()).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_asymmetric_uneven_kv_ring_matches_reference(self) -> None:
        """FA4's uneven [K, V, K] three-slot aliased ring on the 192/128 pair."""
        torch.manual_seed(7)
        q = torch.randn(2, 4, 512, 192, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(2, 4, 512, 192, dtype=torch.bfloat16, device=DEVICE)
        v = torch.randn(2, 4, 512, 128, dtype=torch.bfloat16, device=DEVICE)
        code, out = code_and_output(
            cute_causal_attention_dv,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_uneven_kv_ring=True,
        )
        self.assertTrue(_flash_fired(code))
        # Three slots in 128 KiB (the byte model's exact storage size), both
        # operands shifted by half the width difference in the odd slot (K
        # back by 4096 elements, V forward), and the K load into slot 0
        # draining slot 1 first.
        self.assertIn("flash_fa4_shared_storage(192, 3, 2, 2", code)
        self.assertIn("uneven_kv_ring=True", code)
        self.assertIn("size_in_bytes() == 232448", code)
        self.assertIn(
            "uneven_kv_ring_slot(tKsK[None, flash_kve.index], flash_kve.index, -4096)",
            code,
        )
        self.assertIn(
            "uneven_kv_ring_slot(tVsV[None, flash_kve.index], flash_kve.index, 4096)",
            code,
        )
        self.assertIn("flash_kv_empty_ptr = storage.kv_mbar_ptr.data_ptr() + 3", code)
        self.assertIn("if flash_kve.index == 0:", code)
        self.assertIn("mbar_spin_wait(flash_kv_empty_ptr + 1, cutlass.Int32(1)", code)
        self.assertIn(
            "uneven_kv_ring_slot(sK[None, None, None, flash_k_full.index], flash_k_full.index, -4096)",
            code,
        )
        self.assertIn(
            "uneven_kv_ring_slot(sV[None, None, None, flash_v_full.index], flash_v_full.index, 4096)",
            code,
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(192)
        causal_mask = torch.ones(512, 512, dtype=torch.bool, device=DEVICE).tril()
        probs = torch.softmax(scores.masked_fill(~causal_mask, -torch.inf), dim=-1)
        expected = torch.matmul(probs, v.float()).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_asymmetric_uneven_kv_ring_long_sequence(self) -> None:
        """Many ring rounds: a missed slot-1 drain wait would let a K load into
        slot 0 overwrite the previous round's K bytes in slot 1 (its wide tile
        reaches into them) and corrupt the output."""
        torch.manual_seed(11)
        q = torch.randn(1, 2, 8192, 192, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(1, 2, 8192, 192, dtype=torch.bfloat16, device=DEVICE)
        v = torch.randn(1, 2, 8192, 128, dtype=torch.bfloat16, device=DEVICE)
        config = helion.Config(
            block_sizes=[1, 128, 128], cute_flash_uneven_kv_ring=True
        )
        bound = cute_causal_attention_dv.bind((q, k, v))
        bound.set_config(config)
        self.assertIn("uneven_kv_ring=True", bound.to_code(config))
        out = bound(q, k, v)
        repeated = bound(q, k, v)
        self.assertTrue(torch.equal(out, repeated))
        self.assertTrue(torch.isfinite(out).all())
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True
        ).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_asymmetric_output_over_q_matches_reference(self) -> None:
        """FA4's overlap_sO_sQ on the 192/128 pair: the TMA-store epilogue stages
        the output tiles in the dead Q stages, next to the uneven ring."""
        torch.manual_seed(13)
        q = torch.randn(2, 4, 1024, 192, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(2, 4, 1024, 192, dtype=torch.bfloat16, device=DEVICE)
        v = torch.randn(2, 4, 1024, 128, dtype=torch.bfloat16, device=DEVICE)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True
        ).to(torch.bfloat16)
        for epilogue in ("epi_tma", "epi_stg"):
            config = helion.Config(
                block_sizes=[1, 128, 128],
                cute_flash_uneven_kv_ring=True,
                cute_flash_o_over_q=True,
                **{f"cute_flash_{epilogue}": True},
            )
            bound = cute_causal_attention_dv.bind((q, k, v))
            bound.set_config(config)
            code = bound.to_code(config)
            self.assertTrue(_flash_fired(code))
            # No separate sO: the staged tiles alias sQ with the epilogue
            # layout, and the three-slot ring still fits the 227 KiB exactly.
            self.assertIn(
                "sO = cute.make_tensor(cute.recast_ptr(sQ.iterator, _flash_osl.inner), _flash_osl.outer)",
                code,
            )
            self.assertNotIn("storage.sO", code)
            self.assertIn(
                "flash_fa4_shared_storage(192, 3, 2, 2, cutlass.BFloat16, False,", code
            )
            self.assertIn("size_in_bytes() == 232448", code)
            self.assertIn(
                "_flash_tma_o" if epilogue == "epi_tma" else "fa4_store_o_smem_to_gmem",
                code,
            )
            out = bound(q, k, v)
            self.assertTrue(torch.equal(out, bound(q, k, v)))
            torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_asymmetric_resident_packet_matches_reference(self) -> None:
        """The causal hd128 resident packet keyed on the 128-wide value tiles:
        the pair's body carries it next to the uneven ring and the Q-staged output."""
        torch.manual_seed(19)
        q = torch.randn(2, 4, 1024, 192, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(2, 4, 1024, 192, dtype=torch.bfloat16, device=DEVICE)
        v = torch.randn(2, 4, 1024, 128, dtype=torch.bfloat16, device=DEVICE)
        code, out = code_and_output(
            _fast_math_variant(cute_causal_attention_dv),
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_exp2_packet="causal_hd128_resident3_013_prefetch2_deg2_early_acquire",
            cute_flash_uneven_kv_ring=True,
            cute_flash_o_over_q=True,
            cute_flash_epi_tma=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("fa4_disc_exp_convert_store_resident3_013_prefetch2", code)
        self.assertIn("uneven_kv_ring=True", code)
        self.assertIn("cute.select((128, 128, 192), mode=[1, 2])", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True
        ).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_asymmetric_resident_cadence_siblings_match_reference(
        self,
    ) -> None:
        """The resident schedule on the hardware-only and the sparse (16/2)
        polynomial cadences: the same body with ``e2e_res`` 0 / 1 pairs."""
        torch.manual_seed(23)
        q = torch.randn(2, 4, 1024, 192, dtype=torch.bfloat16, device=DEVICE)
        k = torch.randn(2, 4, 1024, 192, dtype=torch.bfloat16, device=DEVICE)
        v = torch.randn(2, 4, 1024, 128, dtype=torch.bfloat16, device=DEVICE)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True
        ).to(torch.bfloat16)
        for packet, cadence in (
            ("causal_hd128_resident3_013_prefetch2_xu_early_acquire", (16, 0)),
            ("causal_hd128_resident3_013_prefetch2_deg2_16x2_early_acquire", (16, 2)),
        ):
            freq, res = cadence
            with self.subTest(packet=packet):
                # The hardware-only cadence has no residue phase, so a pinned
                # config may not carry non-zero offsets (the normalizer rejects
                # them as it does for the plain ``xu`` schedule).
                code, out = code_and_output(
                    # The sparse (16/2) cadence is a polynomial packet; the
                    # hardware-only sibling is exact and needs no opt-in.
                    _fast_math_variant(cute_causal_attention_dv)
                    if res
                    else cute_causal_attention_dv,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_exp2_packet=packet,
                    cute_flash_e2e_offset=5 if res else 0,
                    cute_flash_e2e_offset0=6 if res else 0,
                    cute_flash_uneven_kv_ring=True,
                    cute_flash_o_over_q=True,
                    cute_flash_epi_tma=True,
                    cute_flash_softmax_regs=192,
                    cute_flash_corr_regs=72,
                    cute_flash_other_regs=56,
                )
                self.assertTrue(_flash_fired(code))
                # The resident helper receives the packet's cadence; a zero
                # residue runs every exp2 on the XU pipe and zeroes the
                # (dead) phase offsets.
                offsets = ("0", "0") if res == 0 else ("6", "5")
                # Only a cadence with residue pairs runs the degree-2
                # polynomial; the hardware-only sibling renders no route.
                degree = "" if res == 0 else ", degree2=True"
                for stage, offset in enumerate(offsets):
                    self.assertIn(
                        "_helion_flash_rt.fa4_disc_exp_convert_store_resident3_013_"
                        f"prefetch2(flash_res_frg0, flash_res_frg1, flash_res_frg3, "
                        f"flash_tiled_ld{stage}, tLDtS{stage}, tLDcS, "
                        f"flash_tiled_st{stage}, tSTtS{stage}, tSTcS, "
                        f"_flash_scale_log2, flash_minus_max_scale, {freq}, {res}, "
                        f"{offset}, flash_pfor_ptr + {stage}, "
                        f"flash_pfor2_ptr + {stage}, cutlass.BFloat16, pair_batch=8, "
                        f"emu_batch={max(res // 2, 1)}{degree})",
                        code,
                    )
                self.assertIn("cute.arch.setmaxregister_increase(192)", code)
                self.assertIn("cute.arch.setmaxregister_decrease(72)", code)
                torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_symmetric_output_over_q_matches_sdpa(self) -> None:
        """The Q-stage output staging is a structural choice of the non-persistent
        fa4 body, not a pair-only path: causal hd64 with a deeper ring."""
        torch.manual_seed(17)
        q, k, v = (
            torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, (out, _lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_epi_tma=True,
            cute_flash_o_over_q=True,
            cute_flash_kv_stage=4,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn(
            "sO = cute.make_tensor(cute.recast_ptr(sQ.iterator, _flash_osl.inner), _flash_osl.outer)",
            code,
        )
        self.assertIn(
            "flash_fa4_shared_storage(64, 4, 2, 2, cutlass.Float16, False,", code
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fa4_sload16_balanced_rowmax_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_softmax_disc=True,
            cute_flash_p_store_rep=16,
            cute_flash_s_load_rep=16,
        )
        self.assertIn("fa4_disc_rowmax_balanced", code)
        self.assertIn("fa4_disc_exp_convert_store_rep32_pipe", code)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_causal_packed_reduce_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, (out, _lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_topology="ws_overlap",
            cute_flash_packed_reduce=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("fmax_reduce_packed", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_causal_fa4_lpt_residual_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 257, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        with patch.dict(
            os.environ,
            {"HELION_CUTE_FLASH_TOPOLOGY": "fa4"},
            clear=False,
        ):
            code, (out, _lse) = code_and_output(
                cute_causal_attention, (q, k, v), block_sizes=[1, 128, 128]
            )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_lpt_group", code)
        self.assertIn("flash_lpt_mod", code)
        self.assertIn("flash_num_active_kv", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_causal_fa4_descending_loops_match_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 1, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        causal_mask = torch.ones(512, 512, dtype=torch.bool, device=DEVICE).tril()
        expected_lse = torch.logsumexp(
            scores.masked_fill(~causal_mask, -torch.inf), dim=-1
        ) * math.log2(math.e)
        boundary_rows = torch.tensor(
            [0, 127, 128, 255, 256, 383, 384, 511],
            device=DEVICE,
        )
        for loop_split in (True, False):
            with self.subTest(loop_split=loop_split):
                code, (out, lse) = code_and_output(
                    cute_causal_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_topology="fa4",
                    cute_flash_causal_kv_order="descending",
                    cute_flash_causal_loop_split=loop_split,
                    cute_flash_masked_e2e_schedule="16/4",
                    cute_flash_e2e_schedule="8/2",
                    cute_flash_e2e_offset=0,
                    cute_flash_e2e_offset0=1,
                    cute_flash_disc_pipe=4,
                    cute_flash_role_map="fa4",
                    cute_flash_epi_tma=True,
                    cute_flash_rescale_chunk_cols=16,
                    cute_flash_softmax_regs=200,
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("fa4_disc_zero_store", code)
                if loop_split:
                    self.assertIn(
                        "for flash_kv_mask_iter in cutlass.range(",
                        code,
                    )
                    self.assertIn(
                        "for flash_kv_unmask_iter in cutlass.range(",
                        code,
                    )
                    self.assertNotIn(
                        "range_constexpr(flash_m_tile",
                        code,
                    )
                    masked_start = code.index(
                        "for flash_kv_mask_iter in cutlass.range("
                    )
                    unmasked_start = code.index(
                        "for flash_kv_unmask_iter in cutlass.range(", masked_start
                    )
                    masked_stage0 = code[masked_start:unmasked_start]
                    alpha_store = masked_stage0.index(
                        "flash_scale_t[flash_s_corr_prod_index, 0, "
                        "flash_local_tidx] = flash_alpha"
                    )
                    alpha_publish = masked_stage0.index(
                        "_helion_flash_rt.named_barrier_arrive_unaligned(",
                        alpha_store,
                    )
                    self.assertEqual(masked_stage0.count("flash_minus_max_scale ="), 1)
                    minus_scale = masked_stage0.index("flash_minus_max_scale =")
                    probability_pass = masked_stage0.index(
                        "flash_p_sum = cutlass.Float32(0.0)", minus_scale
                    )
                    self.assertLess(alpha_store, alpha_publish)
                    self.assertLess(alpha_publish, minus_scale)
                    self.assertLess(minus_scale, probability_pass)
                else:
                    self.assertIn("for flash_kv_iter in", code)
                    self.assertNotIn("flash_kv_mask_iter", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(
                    lse[:, :, boundary_rows],
                    expected_lse[:, :, boundary_rows],
                    atol=2e-2,
                    rtol=2e-2,
                )

    def _check_causal_mask_storeback_body(
        self, s_load_rep: int, disc_pipe: int, split: bool
    ) -> None:
        """``cute_flash_causal_mask_storeback`` (default on): PASS1 of a masked
        tile stores the masked scores back and PASS2 runs the plain helper; the
        output is bitwise identical to the two-pass mask on the given disc body.

        The problem and knobs match the dead-tile-skip bodies, so the default
        render is one compile shared by both tests' bodies on a worker."""
        q, k, v = (
            torch.randn(1, 2, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": "descending" if split else "ascending",
            "cute_flash_causal_loop_split": split,
            "cute_flash_exp2_packet": "4x1",
            "cute_flash_e2e_schedule": "8/2",
            "cute_flash_masked_e2e_schedule": "xu" if split else "inherit",
            "cute_flash_s_load_rep": s_load_rep,
            "cute_flash_disc_pipe": disc_pipe,
            "cute_flash_epi_tma": True,
        }
        code_off, (out_off, lse_off) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            cute_flash_causal_mask_storeback=False,
            **knobs,
        )
        code, (out, lse) = code_and_output(cute_causal_attention, (q, k, v), **knobs)
        self.assertTrue(_flash_fired(code))
        self.assertIn("fa4_disc_rowmax_causal_store_balanced(", code)
        self.assertNotIn("fa4_disc_rowmax_causal_balanced(", code)
        self.assertNotIn("_pipe_causal(", code)
        self.assertIn("flash_score_st_atom", code)
        self.assertNotIn("flash_score_st_atom", code_off)
        self.assertIn("fa4_disc_rowmax_causal_balanced(", code_off)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        self.assertTrue(torch.equal(out, out_off))
        self.assertTrue(torch.equal(lse, lse_off))

    def test_flash_attention_causal_mask_storeback_rep16_matches_sdpa(self) -> None:
        # The paired 16-column score-load body (the hd64 s2048 winner).
        self._check_causal_mask_storeback_body(16, 1, True)

    def test_flash_attention_causal_mask_storeback_rep32_split_matches_sdpa(
        self,
    ) -> None:
        # The rep32 software-pipelined body (the s4096 / s8192 masked pass).
        self._check_causal_mask_storeback_body(32, 2, True)

    def test_flash_attention_causal_mask_storeback_unsplit_matches_sdpa(self) -> None:
        # The ascending unsplit loop masks behind its per-tile predicate.
        self._check_causal_mask_storeback_body(32, 2, False)

    def test_flash_attention_causal_mask_storeback_hd128_resident_matches_sdpa(
        self,
    ) -> None:
        """The hd128 resident causal packet (the grouped-query hd128 winner's
        body) keeps its unmasked suffix; the masked prefix stores the masked
        scores back."""
        torch.manual_seed(7)
        q, k, v = self._gqa_qkv(768, 128, torch.bfloat16)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
        ).to(torch.bfloat16)
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": "descending",
            "cute_flash_causal_loop_split": True,
            "cute_flash_exp2_packet": (
                "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
            ),
            "cute_flash_s_load_rep": 32,
            "cute_flash_disc_pipe": 2,
            "cute_flash_epi_tma": True,
        }
        # The resident packet's degree-2 cadence is fast_math-only.
        kernel = _fast_math_variant(cute_gqa_causal_attention)
        _code_off, out_off = code_and_output(
            kernel,
            (q, k, v),
            cute_flash_causal_mask_storeback=False,
            **knobs,
        )
        code, out = code_and_output(kernel, (q, k, v), **knobs)
        self.assertTrue(_flash_fired(code))
        self.assertIn("fa4_disc_exp_convert_store_resident3_013_prefetch2", code)
        self.assertIn("fa4_disc_rowmax_causal_store_balanced(", code)
        self.assertNotIn("_pipe_causal(", code)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(out, out_off))

    def _check_causal_skip_dead_tile_body(
        self,
        s_load_rep: int,
        disc_pipe: int,
        order: str,
        split: bool,
        interleave: bool,
    ) -> None:
        """``cute_flash_causal_skip_dead_tile`` (default on): the MMA warp drops
        the prologue QK0 and the first steady PV0 of stage 0's fully masked KV
        tile; the output is bitwise identical to the full walk on the paired
        and rep32 descending split bodies, the unsplit descending body and the
        grouped MMA issue order, and the ascending body ignores the knob."""
        q, k, v = (
            torch.randn(1, 2, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": order,
            "cute_flash_causal_loop_split": split,
            "cute_flash_exp2_packet": "4x1",
            "cute_flash_e2e_schedule": "8/2",
            "cute_flash_masked_e2e_schedule": "xu" if split else "inherit",
            "cute_flash_s_load_rep": s_load_rep,
            "cute_flash_disc_pipe": disc_pipe,
            "cute_flash_epi_tma": True,
            "cute_flash_mma_interleave": interleave,
        }
        code_off, (out_off, lse_off) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            cute_flash_causal_skip_dead_tile=False,
            **knobs,
        )
        code, (out, lse) = code_and_output(cute_causal_attention, (q, k, v), **knobs)
        self.assertTrue(_flash_fired(code))
        self.assertNotIn("shift_ptx_smem_desc(", code_off)
        self.assertIn(
            "for flash_i in cutlass.range(flash_num_active_kv - 1, unroll=1)",
            code_off,
        )
        if order == "descending":
            steady_loop = (
                "for flash_i in cutlass.range(flash_num_active_kv - 2, unroll=1)"
            )
            self.assertIn("shift_ptx_smem_desc(", code)
            self.assertIn(steady_loop, code)
            self.assertNotIn(
                "for flash_i in cutlass.range(flash_num_active_kv - 1, unroll=1)",
                code,
            )
            if not interleave:
                # Grouped issue: both PVs before either next QK, in the
                # peeled dead step and the steady loop alike.
                steady_start = code.index(steady_loop)
                steady = code[
                    steady_start : code.index("flash_pfor_phase ^= 1", steady_start)
                ]
                self.assertLess(
                    steady.index("gemm_ptx_precomputed_pv_ts(flash_o1_addr"),
                    steady.index("flash_k_full ="),
                )
                dead = code[code.index("shift_ptx_smem_desc(") : steady_start]
                self.assertLess(
                    dead.index("gemm_ptx_precomputed_pv_ts(flash_o1_addr"),
                    dead.index("flash_k_full ="),
                )
        else:
            self.assertEqual(code, code_off)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        self.assertTrue(torch.equal(out, out_off))
        self.assertTrue(torch.equal(lse, lse_off))

    def test_flash_attention_causal_skip_dead_tile_rep16_matches_sdpa(self) -> None:
        self._check_causal_skip_dead_tile_body(16, 1, "descending", True, True)

    def test_flash_attention_causal_skip_dead_tile_rep32_split_matches_sdpa(
        self,
    ) -> None:
        self._check_causal_skip_dead_tile_body(32, 2, "descending", True, True)

    def test_flash_attention_causal_skip_dead_tile_ascending_matches_sdpa(
        self,
    ) -> None:
        self._check_causal_skip_dead_tile_body(32, 2, "ascending", False, True)

    def test_flash_attention_causal_skip_dead_tile_unsplit_matches_sdpa(self) -> None:
        self._check_causal_skip_dead_tile_body(32, 2, "descending", False, True)

    def test_flash_attention_causal_skip_dead_tile_grouped_issue_matches_sdpa(
        self,
    ) -> None:
        self._check_causal_skip_dead_tile_body(32, 2, "descending", True, False)

    def test_flash_attention_causal_skip_dead_tile_hd128_resident_matches_sdpa(
        self,
    ) -> None:
        """The hd128 resident grouped-query body (the gqa-causal winners) drops
        the dead stage-0 tile's MMAs with bitwise identical output."""
        torch.manual_seed(11)
        q, k, v = self._gqa_qkv(768, 128, torch.bfloat16)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
        ).to(torch.bfloat16)
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": "descending",
            "cute_flash_causal_loop_split": True,
            "cute_flash_exp2_packet": (
                "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
            ),
            "cute_flash_s_load_rep": 32,
            "cute_flash_disc_pipe": 2,
            "cute_flash_epi_tma": True,
        }
        # The resident packet's degree-2 cadence is fast_math-only.
        kernel = _fast_math_variant(cute_gqa_causal_attention)
        code_off, out_off = code_and_output(
            kernel,
            (q, k, v),
            cute_flash_causal_skip_dead_tile=False,
            **knobs,
        )
        code, out = code_and_output(kernel, (q, k, v), **knobs)
        self.assertTrue(_flash_fired(code))
        self.assertIn("fa4_disc_exp_convert_store_resident3_013_prefetch2", code)
        self.assertNotIn("shift_ptx_smem_desc(", code_off)
        # A target whose policy routes this body to the resident-native
        # softmax (the SM103 tmem-row-reduce lowering) has no dead tile: the
        # resolver pins the knob off there and both renders are the full walk.
        resolved = resolve_flash_config(
            128,
            q.shape[2] // 128,
            {key: value for key, value in knobs.items() if key != "block_sizes"},
            dtype=torch.bfloat16,
            num_bh=q.shape[0] * q.shape[1],
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=torch.cuda.get_device_capability(DEVICE),
        )
        if resolved.causal_skip_dead_tile:
            self.assertIn("shift_ptx_smem_desc(", code)
            self.assertIn(
                "for flash_i in cutlass.range(flash_num_active_kv - 2, unroll=1)",
                code,
            )
            self.assertEqual(
                code.count("gemm_ptx_precomputed_qk("),
                code_off.count("gemm_ptx_precomputed_qk(") + 1,
            )
        else:
            self.assertEqual(code, code_off)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(out, out_off))

    def _check_causal_stagger_body(
        self,
        s_load_rep: int,
        disc_pipe: int,
        order: str,
        split: bool,
        interleave: bool,
        static_desc: bool,
    ) -> None:
        """``cute_flash_causal_stagger`` (on wherever the resolved K/V ring is
        at least four deep; the hd64 campaign seeds pin it off): stage 0
        walks KV tiles 2p..0 one tile ahead of stage 1, both diagonal
        tiles share step 0 and stage 0 finishes a step early. The output is
        bitwise identical to the unstaggered walk on the paired rep16 body
        (static descriptors), the rep32 split body, the unsplit descending
        body and the grouped MMA issue order; the ascending body ignores it."""
        q, k, v = (
            torch.randn(1, 2, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        stage0_bound = "flash_num_active_kv0 = flash_num_active_kv - cutlass.Int32(1)"
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": order,
            "cute_flash_causal_loop_split": split,
            "cute_flash_exp2_packet": "4x1",
            "cute_flash_e2e_schedule": "8/2",
            "cute_flash_masked_e2e_schedule": "xu" if split else "inherit",
            "cute_flash_s_load_rep": s_load_rep,
            "cute_flash_disc_pipe": disc_pipe,
            "cute_flash_epi_tma": True,
            "cute_flash_mma_interleave": interleave,
            "cute_flash_precompute_qk_desc": static_desc,
            "cute_flash_kv_stage": 4,
        }
        # Both renders request the knob explicitly so the pair is
        # deterministic whatever the default resolves to.
        code_off, (out_off, lse_off) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            cute_flash_causal_stagger=False,
            **knobs,
        )
        code, (out, lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            cute_flash_causal_stagger=True,
            **knobs,
        )
        self.assertTrue(_flash_fired(code))
        self.assertNotIn(stage0_bound, code_off)
        # Without the key the four-deep descending bodies take the
        # on-where-legal default; the ascending body cannot stagger.
        self.assertEqual(
            code if order == "descending" else code_off,
            code_and_output(cute_causal_attention, (q, k, v), **knobs)[0],
        )
        if order == "descending":
            self.assertIn(stage0_bound, code)
            self.assertNotIn("fa4_disc_zero_store(", code)
            self.assertIn(
                "for flash_i in cutlass.range(flash_num_active_kv - 2, unroll=1)",
                code,
            )
            self.assertIn("flash_v_prev = flash_kv_cons.wait_and_advance()", code)
            self.assertNotIn("shift_ptx_smem_desc(", code)
        else:
            self.assertEqual(code, code_off)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        self.assertTrue(torch.equal(out, out_off))
        self.assertTrue(torch.equal(lse, lse_off))

    def test_flash_attention_causal_stagger_rep16_static_desc_matches_sdpa(
        self,
    ) -> None:
        self._check_causal_stagger_body(16, 1, "descending", True, True, True)

    def test_flash_attention_causal_stagger_rep32_split_matches_sdpa(self) -> None:
        self._check_causal_stagger_body(32, 2, "descending", True, True, False)

    def test_flash_attention_causal_stagger_unsplit_matches_sdpa(self) -> None:
        self._check_causal_stagger_body(32, 2, "descending", False, True, False)

    def test_flash_attention_causal_stagger_grouped_issue_matches_sdpa(self) -> None:
        self._check_causal_stagger_body(32, 2, "descending", True, False, False)

    def test_flash_attention_causal_stagger_ascending_matches_sdpa(self) -> None:
        self._check_causal_stagger_body(32, 2, "ascending", False, True, False)

    def test_flash_attention_causal_stagger_hd128_resident_matches_sdpa(self) -> None:
        """The hd128 resident grouped-query body (the gqa-causal winners) with
        the output staged in the Q stages and a five-deep ring staggers with
        bitwise identical output; the three-deep ring of the campaign winner
        pins the knob off and renders the dead-tile skip instead."""
        torch.manual_seed(11)
        q, k, v = self._gqa_qkv(768, 128, torch.bfloat16)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
        ).to(torch.bfloat16)
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": "descending",
            "cute_flash_causal_loop_split": True,
            "cute_flash_exp2_packet": (
                "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
            ),
            "cute_flash_s_load_rep": 32,
            "cute_flash_disc_pipe": 2,
            "cute_flash_epi_tma": True,
            "cute_flash_o_over_q": True,
            "cute_flash_kv_stage": 5,
        }
        # The resident packet's degree-2 cadence is fast_math-only.
        kernel = _fast_math_variant(cute_gqa_causal_attention)
        code_off, out_off = code_and_output(
            kernel,
            (q, k, v),
            cute_flash_causal_stagger=False,
            **knobs,
        )
        code, out = code_and_output(kernel, (q, k, v), **knobs)
        self.assertTrue(_flash_fired(code))
        self.assertIn("fa4_disc_exp_convert_store_resident3_013_prefetch2", code)
        self.assertIn("flash_fa4_shared_storage(128, 5,", code)
        self.assertIn("cute.recast_ptr(sQ.iterator, _flash_osl.inner)", code)
        resolved = resolve_flash_config(
            128,
            q.shape[2] // 128,
            {key: value for key, value in knobs.items() if key != "block_sizes"},
            dtype=torch.bfloat16,
            num_bh=q.shape[0] * q.shape[1],
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=torch.cuda.get_device_capability(DEVICE),
        )
        if resolved.causal_stagger:
            self.assertIn("flash_num_active_kv0", code)
            self.assertNotIn("shift_ptx_smem_desc(", code)
            self.assertIn("shift_ptx_smem_desc(", code_off)
        else:
            # The resident-native route pins the stagger off (and the skip).
            self.assertEqual(code, code_off)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(out, out_off))
        # The campaign winner's three-deep ring cannot hold a slot across two
        # steps: the knob is pinned off and the render keeps the dead-tile skip.
        shallow, out_shallow = code_and_output(
            kernel,
            (q, k, v),
            **{**knobs, "cute_flash_kv_stage": 3, "cute_flash_o_over_q": False},
        )
        self.assertNotIn("flash_num_active_kv0", shallow)
        self.assertIn("flash_fa4_shared_storage(128, 3,", shallow)
        self.assertTrue(torch.equal(out_shallow, out_off))

    # The hd128 body carries the resident packet's degree-2 cadence, which is
    # fast_math-only; its one-head body is the staggered deep-ring walk.
    _HEAD_PAIR_HD128_KNOBS: ClassVar[dict[str, object]] = {
        "block_sizes": [1, 128, 128],
        "cute_flash_topology": "fa4",
        "cute_flash_causal_kv_order": "descending",
        "cute_flash_causal_loop_split": True,
        "cute_flash_exp2_packet": (
            "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
        ),
        "cute_flash_s_load_rep": 32,
        "cute_flash_disc_pipe": 2,
        "cute_flash_epi_tma": True,
        "cute_flash_o_over_q": True,
        "cute_flash_kv_stage": 5,
    }
    _HEAD_PAIR_HD64_KNOBS: ClassVar[dict[str, object]] = {
        "block_sizes": [1, 128, 128],
        "cute_flash_topology": "fa4",
        "cute_flash_causal_kv_order": "descending",
        "cute_flash_causal_loop_split": True,
        "cute_flash_exp2_packet": "4x1",
        "cute_flash_e2e_schedule": "8/2",
        "cute_flash_masked_e2e_schedule": "xu",
        "cute_flash_s_load_rep": 16,
        "cute_flash_disc_pipe": 1,
        "cute_flash_epi_tma": True,
        "cute_flash_precompute_qk_desc": True,
        "cute_flash_kv_stage": 4,
        # The stagger defaults on wherever its four-deep ring is legal;
        # this fixture is hd64's measured dead-tile-skip body (the
        # deep-ring hd128 case covers the staggered one-head body).
        "cute_flash_causal_stagger": False,
    }

    def _check_causal_head_pair_case(
        self,
        kernel: object,
        *,
        batch: int,
        heads_q: int,
        heads_kv: int,
        seq: int,
        head_dim: int,
        dtype: torch.dtype,
        knobs: dict[str, object],
        one_head: str,
        pair_decode: tuple[str, ...] = (),
    ) -> None:
        """``cute_flash_causal_head_pair`` (searched and seeded on grouped-query
        causal fa4 plans with an even group and the TMA store; default off):
        the two query stages are two consecutive query heads of one K/V head
        at the same tile, so both walk t+1 KV tiles and share the head's K/V
        stream. The output (and the LSE) is bitwise identical to the one-head
        body ``one_head`` and the render carries the ``pair_decode`` lines."""
        torch.manual_seed(11)
        q, k, v = self._gqa_qkv(
            seq,
            head_dim,
            dtype,
            batch=batch,
            heads_q=heads_q,
            heads_kv=heads_kv,
        )
        code_off, out_off = code_and_output(kernel, (q, k, v), **knobs)
        code, out = code_and_output(
            kernel, (q, k, v), cute_flash_causal_head_pair=True, **knobs
        )
        self.assertTrue(_flash_fired(code))
        self.assertNotIn("flash_bh1 = flash_bh + 1", code_off)
        self.assertIn(one_head, code_off)
        # The default is off: the explicit False renders the same body.
        self.assertEqual(
            code_off,
            code_and_output(
                kernel, (q, k, v), cute_flash_causal_head_pair=False, **knobs
            )[0],
        )
        # The knob defaults off: resolve the requested body to learn
        # whether this target realizes it (the resident-native route
        # pins it off).
        resolved = resolve_flash_config(
            head_dim,
            seq // 128,
            {
                **{k: v for k, v in knobs.items() if k != "block_sizes"},
                "cute_flash_causal_head_pair": True,
            },
            dtype=dtype,
            num_bh=q.shape[0] * heads_q,
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=torch.cuda.get_device_capability(DEVICE),
            kv_group=heads_q // heads_kv,
        )
        if resolved.causal_head_pair:
            group = heads_q // heads_kv
            self.assertIn("flash_bh1 = flash_bh + 1", code)
            self.assertIn("flash_m_tile1 = flash_m_tile0", code)
            self.assertIn("tQgQ0[None, flash_q_mma_tile0]", code)
            self.assertIn("tQgQ1[None, flash_q_mma_tile1]", code)
            self.assertIn("tOgO_tma[None, flash_m_tile1, 0, flash_bh1]", code)
            self.assertIn(f"flash_bh // {group}", code)
            self.assertNotIn("fa4_disc_zero_store(", code)
            self.assertNotIn("flash_num_active_kv0", code)
            self.assertNotIn("flash_m_pair", code)
            for line in pair_decode:
                self.assertIn(line, code)
            if kernel is cute_gqa_causal_attention_with_lse:
                self.assertIn("flash_local_tidx, flash_bh1]", code)
        else:
            # The resident-native route pins the head pair off.
            self.assertEqual(code, code_off)
        if kernel is cute_gqa_causal_attention_with_lse:
            out, lse = out
            out_off, lse_off = out_off
            self.assertTrue(torch.equal(lse, lse_off))
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
        ).to(dtype)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(out, out_off))

    def test_flash_attention_causal_head_pair_hd128_deep_ring_matches_sdpa(
        self,
    ) -> None:
        # Group 4 on the staggered deep-ring hd128 body.
        self._check_causal_head_pair_case(
            _fast_math_variant(cute_gqa_causal_attention),
            batch=2,
            heads_q=8,
            heads_kv=2,
            seq=768,
            head_dim=128,
            dtype=torch.bfloat16,
            knobs=self._HEAD_PAIR_HD128_KNOBS,
            one_head="flash_num_active_kv0",
        )

    def test_flash_attention_causal_head_pair_hd128_shallow_ring_matches_sdpa(
        self,
    ) -> None:
        # Group 2 on the dead-tile-skip shallow-ring hd128 body.
        self._check_causal_head_pair_case(
            _fast_math_variant(cute_gqa_causal_attention),
            batch=2,
            heads_q=8,
            heads_kv=4,
            seq=512,
            head_dim=128,
            dtype=torch.bfloat16,
            knobs={
                **self._HEAD_PAIR_HD128_KNOBS,
                "cute_flash_kv_stage": 3,
                "cute_flash_o_over_q": False,
            },
            one_head="fa4_disc_zero_store(",
        )

    def test_flash_attention_causal_head_pair_hd64_lse_matches_sdpa(self) -> None:
        # Group 8 on the hd64 rep16 body with the LSE output.
        self._check_causal_head_pair_case(
            cute_gqa_causal_attention_with_lse,
            batch=2,
            heads_q=8,
            heads_kv=1,
            seq=512,
            head_dim=64,
            dtype=torch.float16,
            knobs=self._HEAD_PAIR_HD64_KNOBS,
            one_head="fa4_disc_zero_store(",
        )

    def test_flash_attention_causal_head_pair_residual_group_matches_sdpa(
        self,
    ) -> None:
        # Twelve batch heads of a group of two in launch groups of eight
        # batch heads (four pairs) at four tiles: six pairs are one whole
        # group and FA4's residual group of two pairs, the pair decode's
        # residual branch (every other case's pairs divide the group).
        self._check_causal_head_pair_case(
            cute_gqa_causal_attention_with_lse,
            batch=3,
            heads_q=4,
            heads_kv=2,
            seq=512,
            head_dim=64,
            dtype=torch.float16,
            knobs={**self._HEAD_PAIR_HD64_KNOBS, "cute_flash_causal_lpt_swizzle": 8},
            one_head="fa4_disc_zero_store(",
            pair_decode=(
                "flash_lpt_group = flash_pid // 16",
                "if flash_lpt_group < 1:",
                "flash_m_tile_raw = flash_lpt_mod // 4",
                "flash_bh = (flash_lpt_group * 4 + flash_lpt_mod % 4) * 2",
                "flash_m_tile_raw = flash_lpt_mod // 2",
                "flash_bh = (flash_lpt_group * 4 + flash_lpt_mod % 2) * 2",
            ),
        )

    def test_flash_attention_causal_head_pair_needs_an_even_group(self) -> None:
        """Plain attention and a group of three have no two consecutive query
        heads sharing a K/V head: the requested knob is pinned off and the
        render is the one-head body's."""
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": "descending",
            "cute_flash_causal_loop_split": True,
            "cute_flash_exp2_packet": "4x1",
            "cute_flash_e2e_schedule": "8/2",
            "cute_flash_masked_e2e_schedule": "xu",
            "cute_flash_s_load_rep": 16,
            "cute_flash_disc_pipe": 1,
            "cute_flash_epi_tma": True,
            "cute_flash_kv_stage": 4,
        }
        for heads_q, heads_kv in ((4, 4), (6, 2)):
            with self.subTest(heads_q=heads_q, heads_kv=heads_kv):
                q, k, v = self._gqa_qkv(
                    512, 64, torch.float16, batch=1, heads_q=heads_q, heads_kv=heads_kv
                )
                code, out = code_and_output(
                    cute_gqa_causal_attention,
                    (q, k, v),
                    cute_flash_causal_head_pair=True,
                    **knobs,
                )
                self.assertTrue(_flash_fired(code))
                self.assertNotIn("flash_bh1", code)
                self.assertEqual(
                    code,
                    code_and_output(cute_gqa_causal_attention, (q, k, v), **knobs)[0],
                )
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_causal_head_pair_early_prologue_loads_match(
        self,
    ) -> None:
        """``cute_flash_early_prologue_loads`` on the head pair: warp 0's
        pre-sync copies read each stage's Q tile from its own head's view
        (``tQgQ0`` / ``tQgQ1``, as the load warp's dropped copies did), so the
        paired hd64 body's output and LSE are bitwise identical with and
        without the knob."""
        knobs: dict[str, object] = {
            "block_sizes": [1, 128, 128],
            "cute_flash_topology": "fa4",
            "cute_flash_causal_kv_order": "descending",
            "cute_flash_causal_loop_split": True,
            "cute_flash_exp2_packet": "4x1",
            "cute_flash_e2e_schedule": "8/2",
            "cute_flash_masked_e2e_schedule": "xu",
            "cute_flash_s_load_rep": 16,
            "cute_flash_disc_pipe": 1,
            "cute_flash_epi_tma": True,
            "cute_flash_precompute_qk_desc": True,
            "cute_flash_kv_stage": 4,
            "cute_flash_causal_stagger": False,
            "cute_flash_causal_head_pair": True,
        }
        q, k, v = self._gqa_qkv(512, 64, torch.float16, batch=2, heads_q=8, heads_kv=2)
        code_off, (out_off, lse_off) = code_and_output(
            cute_gqa_causal_attention_with_lse, (q, k, v), **knobs
        )
        code, (out, lse) = code_and_output(
            cute_gqa_causal_attention_with_lse,
            (q, k, v),
            cute_flash_early_prologue_loads=True,
            **knobs,
        )
        self.assertTrue(_flash_fired(code))
        self.assertNotIn("defer_sync", code_off)
        self.assertEqual(code.count("defer_sync=True"), 2)
        fence = code.index("cute.arch.mbarrier_init_fence()")
        sync = code.index("cute.arch.sync_threads()", fence)
        early = code[code.index("if warp_idx == 0:", fence) : sync]
        self.assertEqual(early.count("cute.copy("), 4)
        self.assertNotIn("acquire_and_advance", early)
        resolved = resolve_flash_config(
            64,
            512 // 128,
            {k: v for k, v in knobs.items() if k != "block_sizes"},
            dtype=torch.float16,
            num_bh=q.shape[0] * q.shape[1],
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=torch.cuda.get_device_capability(DEVICE),
            kv_group=4,
        )
        if resolved.causal_head_pair:
            self.assertIn("flash_bh1 = flash_bh + 1", code)
            self.assertIn("tQgQ0[None, flash_q_mma_tile0]", early)
            self.assertIn("tQgQ1[None, flash_q_mma_tile1]", early)
            self.assertNotIn("tQgQ[", code)
        else:
            # The resident-native route pins the head pair off: the one-head
            # body's early block reads the one-head view.
            self.assertIn("tQgQ[None, flash_q_mma_tile0]", early)
        self.assertTrue(torch.equal(lse, lse_off))
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
        ).to(torch.float16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(out, out_off))

    def test_flash_attention_causal_fa4_split_bfloat16_boundaries(self) -> None:
        q, k, v = (
            torch.randn(1, 1, 256, 64, dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        code, (out, lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_topology="fa4",
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
            cute_flash_softmax_disc=True,
        )
        self.assertIn("for flash_kv_unmask_iter in cutlass.range(", code)
        self.assertNotIn("range_constexpr(flash_m_tile", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        causal_mask = torch.ones(256, 256, dtype=torch.bool, device=DEVICE).tril()
        expected_lse = torch.logsumexp(
            scores.masked_fill(~causal_mask, -torch.inf), dim=-1
        ) * math.log2(math.e)
        boundary_rows = torch.tensor([0, 127, 128, 255], device=DEVICE)
        torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            lse[:, :, boundary_rows],
            expected_lse[:, :, boundary_rows],
            atol=4e-2,
            rtol=4e-2,
        )

    def test_flash_attention_causal_single_warpgroup_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, (out, _lse) = code_and_output(
            cute_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_s_stage=1,
            cute_flash_topology="ws_overlap",
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_kv >= flash_m_tile", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def _check_dense_degree1_packet(
        self, cases: tuple[tuple[int, str, int, int], ...]
    ) -> None:
        for sequence_length, packet, offset, offset0 in cases:
            with self.subTest(sequence_length=sequence_length):
                torch.manual_seed(1000 + sequence_length)
                q, k, v = (
                    torch.randn(
                        1,
                        1,
                        sequence_length,
                        64,
                        dtype=torch.float16,
                        device=DEVICE,
                    )
                    for _ in range(3)
                )
                config: dict[str, object] = {
                    "block_sizes": [1, 128, 128],
                    "cute_flash_pipeline_family": "fa4_2cta",
                    "cute_flash_exp2_packet": packet,
                    "cute_flash_e2e_offset": offset,
                    "cute_flash_e2e_offset0": offset0,
                }
                if packet == "deg1_16x8":
                    config["cute_flash_kv_stage"] = 2
                code, out = code_and_output(
                    _fast_math_variant(cute_dense_attention),
                    (q, k, v),
                    **config,
                )
                self.assertIn("is_two_cta=True", code)
                self.assertIn("degree1=True", code)
                expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                torch.testing.assert_close(out, expected, atol=0.05, rtol=0.02)

    def test_flash_attention_dense_degree1_corr10_packet_matches_sdpa(self) -> None:
        # The short corrected packet at its two exp2 offsets; longer sequences
        # with the same packet and offsets render the same kernel.
        self._check_dense_degree1_packet(
            (
                (32768, "deg1_8x2_corr10", 5, 1),
                (65536, "deg1_8x2_corr10", 2, 1),
            )
        )

    def test_flash_attention_dense_degree1_16x8_packet_matches_sdpa(self) -> None:
        # The 16x8 packet at a power-of-two length and a four-tile longer one.
        self._check_dense_degree1_packet(
            (
                (262144, "deg1_16x8", 0, 10),
                (262656, "deg1_16x8", 0, 10),
            )
        )

    def test_flash_attention_dense_specialized_seeds_require_standard_output(
        self,
    ) -> None:
        target = torch.empty(1, 1, 262_144, 64, dtype=torch.float16, device=DEVICE)
        cases = (
            (cute_dense_attention, True),
            (cute_dense_attention_with_lse, False),
            (cute_softcap_attention, False),
        )
        polynomial = {"deg1_8x2_corr10", "deg1_16x8", "deg2_16x6"}
        for kernel, expected_standard in cases:
            with self.subTest(kernel=kernel.__name__):
                bound = kernel.bind((target, target, target))
                self.assertEqual(
                    bound.config_spec._cute_flash_standard_dense_output,
                    expected_standard,
                )
                # The polynomial packets are approximations: they are seeded
                # only when the kernel opted into fast_math, and then only
                # for the standard dense output.
                self.assertFalse(bound.config_spec._cute_flash_fast_math)
                packet_seeds = {
                    seed.config.get(_cute_flash.FLASH_EXP2_PACKET_KEY)
                    for seed in bound.config_spec.compiler_seed_configs
                }
                self.assertFalse(packet_seeds & polynomial)
                fast_math_bound = _fast_math_variant(kernel).bind(
                    (target, target, target)
                )
                self.assertTrue(fast_math_bound.config_spec._cute_flash_fast_math)
                fast_math_packet_seeds = {
                    seed.config.get(_cute_flash.FLASH_EXP2_PACKET_KEY)
                    for seed in fast_math_bound.config_spec.compiler_seed_configs
                }
                self.assertEqual(
                    fast_math_packet_seeds >= polynomial, expected_standard
                )
                self.assertEqual(
                    bool(fast_math_packet_seeds & polynomial), expected_standard
                )

    def test_flash_attention_auxiliary_outputs_have_no_causal_degree1_seed(
        self,
    ) -> None:
        for dtype, seq_len in (
            (torch.float16, 65_536),
            (torch.bfloat16, 1_048_576),
        ):
            target = torch.empty(1, 1, seq_len, 64, dtype=dtype, device=DEVICE)
            slopes = torch.empty(1, dtype=torch.float32, device=DEVICE)
            cases = (
                (cute_causal_attention, (target, target, target)),
                (cute_alibi_attention, (target, target, target, slopes)),
            )
            for kernel, args in cases:
                with self.subTest(
                    dtype=str(dtype),
                    seq_len=seq_len,
                    kernel=kernel.__name__,
                ):
                    bound = kernel.bind(args)
                    self.assertFalse(
                        bound.config_spec._cute_flash_standard_causal_output
                    )
                    self.assertFalse(
                        any(
                            seed.config.get(_cute_flash.FLASH_EXP2_PACKET_KEY)
                            == "hybrid_deg1_16x8"
                            for seed in bound.config_spec.compiler_seed_configs
                        )
                    )

    def test_flash_attention_bias_fires_and_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 128, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 128, 128, dtype=torch.float16, device=DEVICE) * 0.25
        bound = cute_biased_attention.bind((q, k, v, bias))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertTrue(_flash_fired(code))
        self.assertIn("helion_small_biased_attention", code)
        self.assertNotIn("add_score_bias_t2r", code)
        self.assertNotIn("_flash_mBias", code)
        self.assertNotIn("flash_shared_storage", code)
        self.assertNotIn("cute.gemm", code)
        self.assertNotIn("_helion_cute_disable_bake_tensor_shapes", code)
        self.assertNotIn("layout.stride", code)
        self.assertNotIn("for flash_j in cutlass.range_constexpr(flash_n)", code)
        self.assertNotIn("flash_m_pair", code)
        packed_code = bound.to_code(
            helion.Config(
                block_sizes=[1, 128, 128],
                cute_flash_packed_reduce=True,
            )
        )
        self.assertIn("helion_small_biased_attention", packed_code)
        self.assertNotIn("fmax_reduce_packed", packed_code)
        self.assertNotIn("fadd_reduce_packed", packed_code)
        generic_code = bound.to_code(
            helion.Config(
                block_sizes=[1, 128, 128],
                cute_flash_small_biased=False,
            )
        )
        self.assertTrue(_flash_fired(generic_code))
        self.assertNotIn("helion_small_biased_attention", generic_code)
        self.assertIn("add_score_bias_t2r", generic_code)
        _code, out = code_and_output(
            cute_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        # The 64-thread small path uses a different fp32 reduction order than SDPA.
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        _generic_code, generic_out = code_and_output(
            cute_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
            cute_flash_small_biased=False,
        )
        torch.testing.assert_close(generic_out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_small_biased_transposed_v_matches_sdpa(self) -> None:
        """V as the dense transpose of a contiguous ``[.., head_dim, seq]``
        buffer (the key dim has the unit stride), which the tensor plan takes:
        the small biased body reads it by those strides."""
        q, k, v = (
            torch.randn(1, 2, 128, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        v = v.transpose(-1, -2).contiguous().transpose(-1, -2)
        self.assertEqual(v.stride(), (16384, 8192, 1, 128))
        bias = torch.randn(1, 2, 128, 128, dtype=torch.float16, device=DEVICE) * 0.25
        code, out = code_and_output(
            cute_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
        )
        self.assertIn("helion_small_biased_attention", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        # The 64-thread small path uses a different fp32 reduction order than SDPA.
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_small_biased_flat_grid_matches_sdpa(self) -> None:
        """The small biased body launches one CTA per (row, batch head) with
        the batch heads on the grid's y, where CUDA takes 65,535: more of
        them launch flat in x. Here the cap is lowered to 4, so six batch
        heads take the flat launch and every CTA decodes its row and batch
        head from the linear index."""
        q, k, v = (
            torch.randn(2, 3, 128, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(2, 3, 128, 128, dtype=torch.float16, device=DEVICE) * 0.25
        with patch.object(_cute_flash, "_CUDA_GRID_YZ_MAX", 4):
            code, out = code_and_output(
                cute_biased_attention,
                (q, k, v, bias),
                block_sizes=[1, 128, 128],
            )
        self.assertIn("'kind': 'helion_small_biased_attention'", code)
        self.assertIn("'flat_grid': True", code)
        self.assertIn("small_bh = small_place // cutlass.Int32(128)", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_flash_attention_bias_all_inf_row_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 128, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 128, 128, dtype=torch.float16, device=DEVICE) * 0.25
        bias[:, :, 7, :] = -torch.inf
        code, out = code_and_output(
            cute_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("helion_small_biased_attention", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out[:, :, 7, :], torch.zeros_like(out[:, :, 7, :]))

    def test_flash_attention_bias_generic_fires_and_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 256, 256, dtype=torch.float16, device=DEVICE) * 0.25
        bound = cute_biased_attention.bind((q, k, v, bias))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertTrue(_flash_fired(code))
        # The generic modifier body adds the bias in pass 1 -- from the staged
        # ring by default (``cute_flash_bias_stage='tma'``), from global
        # memory under ``'direct'``.
        self.assertIn("_helion_flash_rt.add_score_bias_smem_t2r(", code)
        self.assertIn("_flash_mBias", code)
        self.assertIn("flash_fa4_shared_storage", code)
        _assert_score_modified_reductions(self, code)
        self.assertNotIn("helion_small_biased_attention", code)
        _code, out = code_and_output(
            cute_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_stage_local_softmax_bias_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 256, 256, dtype=torch.float16, device=DEVICE) * 0.25
        code, out = code_and_output(
            cute_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
            cute_flash_small_biased=False,
            cute_flash_softmax_setup="stage_local",
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_tiled_ld_coord", code)
        # Either bias lowering (the staged ring is the default here).
        self.assertIn("_helion_flash_rt.add_score_bias_", code)
        self.assertNotIn("helion_small_biased_attention", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_bias_with_lse_fires_and_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 128, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 128, 128, dtype=torch.float16, device=DEVICE) * 0.25
        bound = cute_biased_attention_with_lse.bind((q, k, v, bias))
        flash_fragments = bound.config_spec._flat_fields()
        self.assertEqual(
            flash_fragments[_cute_flash.FLASH_SMALL_BIASED_KEY].search_choices,
            (True,),
        )
        code, (out, lse) = code_and_output(
            cute_biased_attention_with_lse,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("add_score_bias_t2r", code)
        self.assertIn("exp2_split_inplace", code)
        self.assertNotIn("for flash_j in cutlass.range_constexpr(flash_n)", code)
        self.assertIn("0.6931471805599453", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        expected_lse = torch.logsumexp(scores + bias.float(), dim=-1)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_causal_bias_fires_and_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 256, 256, dtype=torch.float16, device=DEVICE) * 0.25
        code, out = code_and_output(
            cute_causal_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
            cute_flash_topology="fa4",
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("add_score_bias_t2r", code)
        self.assertIn("causal_mask_t2r", code)
        self.assertIn("flash_fa4_shared_storage", code)
        # The additive bias does not change the masked lanes, so the proven
        # descending split applies: a masked prefix loop (bias + mask) and an
        # unmasked suffix loop (bias only).
        self.assertIn("for flash_kv_mask_iter in cutlass.range(", code)
        self.assertIn("for flash_kv_unmask_iter in cutlass.range(", code)
        self.assertEqual(code.count("causal_mask_t2r_chunk("), 2)
        self.assertEqual(code.count("add_score_bias_t2r_contiguous("), 4)
        _assert_score_modified_reductions(self, code)
        modifier_loop = code.index("for flash_kv_mask_iter in cutlass.range(")
        minus_scale = code.index("flash_minus_max_scale =", modifier_loop)
        alpha_store = code.index(
            "flash_scale_t[flash_s_corr_prod_index, 0, flash_local_tidx] = flash_alpha",
            modifier_loop,
        )
        self.assertLess(minus_scale, alpha_store)
        causal_mask = torch.ones(256, 256, dtype=torch.bool, device=DEVICE).tril()
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias.masked_fill(~causal_mask, -torch.inf),
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_causal_bias_ws_overlap_matches_sdpa(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bias = torch.randn(1, 2, 256, 256, dtype=torch.float16, device=DEVICE) * 0.25
        code, out = code_and_output(
            cute_causal_biased_attention,
            (q, k, v, bias),
            block_sizes=[1, 128, 128],
            cute_flash_topology="ws_overlap",
            cute_flash_packed_reduce=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_shared_storage", code)
        self.assertNotIn("flash_fa4_shared_storage", code)
        self.assertIn("add_score_bias_t2r", code)
        self.assertIn("causal_mask_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        causal_mask = torch.ones(256, 256, dtype=torch.bool, device=DEVICE).tril()
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias.masked_fill(~causal_mask, -torch.inf),
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_relative_bias_fires_and_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_relative_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("add_relative_bias_t2r", code)
        self.assertIn("flash_fa4_shared_storage", code)
        _assert_score_modified_reductions(self, code)
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        scores = (
            torch.matmul(q.float(), k.float().transpose(-1, -2))
            * (math.log2(math.e) / math.sqrt(64))
            + (row - col) * 0.01
        )
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_relative_bias_ws_overlap_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_relative_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_topology="ws_overlap",
            cute_flash_packed_reduce=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_shared_storage", code)
        self.assertNotIn("flash_fa4_shared_storage", code)
        self.assertIn("add_relative_bias_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        scores = (
            torch.matmul(q.float(), k.float().transpose(-1, -2))
            * (math.log2(math.e) / math.sqrt(64))
            + (row - col) * 0.01
        )
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_alibi_fires_and_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.01, 0.03], dtype=torch.float32, device=DEVICE)
        code, out = code_and_output(
            cute_alibi_attention,
            (q, k, v, slopes),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("add_alibi_bias_t2r", code)
        self.assertIn("causal_mask_t2r", code)
        self.assertIn("flash_fa4_shared_storage", code)
        _assert_score_modified_reductions(self, code)
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores + (col - row) * slopes.view(1, 2, 1, 1)
        scores = scores.masked_fill(row < col, -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_alibi_rep16_score_store_matches_reference(self) -> None:
        # Rep16 S-loads split the score tile into eight 16-column chunks and the
        # modified scores are written back with the load chunk index, so the
        # store-back atom must use the same repetition. A Rep32 store scattered
        # the biased scores across the wrong TMEM columns (NaNs for ALiBi).
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([1.02, 0.72], dtype=torch.float32, device=DEVICE)
        code, out = code_and_output(
            cute_alibi_attention,
            (q, k, v, slopes),
            block_sizes=[1, 128, 128],
            cute_flash_s_load_rep=16,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("add_alibi_bias_t2r", code)
        self.assertIn("fa4_disc_exp_convert_store_rep32_pipe", code)
        self.assertIn(
            "flash_score_st_atom = cute.make_copy_atom("
            "cute_tcgen05_flash.St32x32bOp(cute_tcgen05_flash.Repetition(16)), "
            "cutlass.Float32)",
            code,
        )
        self.assertNotIn(
            "flash_score_st_atom = cute.make_copy_atom("
            "cute_tcgen05_flash.St32x32bOp(cute_tcgen05_flash.Repetition(32)), "
            "cutlass.Float32)",
            code,
        )
        self.assertFalse(torch.isnan(out).any().item())
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores + (col - row) * slopes.view(1, 2, 1, 1)
        scores = scores.masked_fill(row < col, -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_alibi_bias_forms_fa4_match_reference(self) -> None:
        # Three heads (slopes indexed by ``bh % 3``) over four 128-row tiles:
        # fully visible, diagonal and fully masked KV tiles all occur, and the
        # hoisted per-fragment base is exercised at non-zero row/column tile
        # offsets. The chunked fa4 disc body defaults to the packed form.
        torch.manual_seed(0)
        q, k, v = (
            torch.randn(2, 3, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.01, 0.03, 0.07], dtype=torch.float32, device=DEVICE)
        expected = _alibi_reference_output(q, k, v, slopes)
        for requested, form in (
            (None, "packed"),
            ("scalar", "scalar"),
            ("direct", "direct"),
        ):
            with self.subTest(form=form):
                knobs: dict[str, object] = {}
                if requested is not None:
                    knobs["cute_flash_bias_form"] = requested
                code, out = code_and_output(
                    cute_alibi_attention,
                    (q, k, v, slopes),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    **knobs,
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("flash_fa4_shared_storage", code)
                self.assertIn(
                    f"_flash_num_alibi, flash_m_tile0, flash_kv, cutlass.Float32(5.545177444479562), {form!r})",
                    code,
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_alibi_bias_form_scalar_on_whole_row_body(self) -> None:
        # The 128-column ws_overlap row body defaults to the scalar hoisted form.
        torch.manual_seed(1)
        q, k, v = (
            torch.randn(2, 3, 384, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.02, 0.05, 0.11], dtype=torch.float32, device=DEVICE)
        expected = _alibi_reference_output(q, k, v, slopes)
        code, out = code_and_output(
            cute_alibi_attention,
            (q, k, v, slopes),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="ws_overlap",
        )
        self.assertTrue(_flash_fired(code))
        self.assertNotIn("flash_fa4_shared_storage", code)
        self.assertIn(
            "flash_m_tile, flash_kv, cutlass.Float32(5.545177444479562), 'scalar')",
            code,
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_relative_bias_form_is_pinned_direct(self) -> None:
        # The relative bias keeps the per-element integer form (both hoisted
        # forms measured slower on its fa4 whole-row winner and round
        # differently): its surface carries the single value, so a config
        # requesting a hoisted form is rejected as out of surface and the
        # resolver pins ``direct`` for callers that bypass the spec.
        torch.manual_seed(2)
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        row = torch.arange(512, device=DEVICE)[:, None]
        col = torch.arange(512, device=DEVICE)[None, :]
        scores = (
            torch.matmul(q.float(), k.float().transpose(-1, -2))
            * (math.log2(math.e) / math.sqrt(64))
            + (row - col) * 0.01
        )
        expected = _attention_from_log2_scores(scores, v)
        code, out = code_and_output(
            cute_relative_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("_helion_flash_rt.add_relative_bias_t2r(", code)
        self.assertIn("flash_kv, cutlass.Float32(0.055451774444795626))", code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        for requested in ("scalar", "packed"):
            with (
                self.subTest(requested=requested),
                self.assertRaisesRegex(InvalidConfig, "cute_flash_bias_form"),
            ):
                code_and_output(
                    cute_relative_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_bias_form=requested,
                )

    def test_flash_attention_alibi_hoisted_bias_forms_are_bitwise_equal(
        self,
    ) -> None:
        # The autotuner may only choose between forms that do not change the
        # numerics: ``packed`` and ``scalar`` evaluate the same FFMA + FADD per
        # element, so their outputs are bitwise equal on the chunked fa4 disc
        # body (packed default) and the whole-row ws_overlap body (scalar
        # default). Three heads over four tiles, as in the fa4 reference test.
        torch.manual_seed(3)
        q, k, v = (
            torch.randn(2, 3, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.01, 0.03, 0.07], dtype=torch.float32, device=DEVICE)
        expected = _alibi_reference_output(q, k, v, slopes)
        for family in ("fa4", "ws_overlap"):
            outputs: dict[str, torch.Tensor] = {}
            for form in ("packed", "scalar"):
                code, out = code_and_output(
                    cute_alibi_attention,
                    (q, k, v, slopes),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family=family,
                    cute_flash_bias_form=form,
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn(f"cutlass.Float32(5.545177444479562), {form!r})", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
                outputs[form] = out
            self.assertTrue(
                torch.equal(outputs["packed"], outputs["scalar"]),
                (family, (outputs["packed"] != outputs["scalar"]).sum().item()),
            )

    def test_flash_bias_form_knob_is_pinned_without_an_affine_bias(self) -> None:
        from helion._compiler.cute.attention_plan import ALIBI_BIAS_KIND
        from helion._compiler.cute.attention_plan import CAUSAL_MASK_KIND
        from helion._compiler.cute.attention_plan import RELATIVE_BIAS_KIND

        key = _cute_flash.FLASH_BIAS_FORM_KEY
        common = {"has_score_modifiers": True, "plain_row_body": False}
        with patch.dict(os.environ, {}, clear=True):
            causal_only = _cute_flash.flash_autotune_fragments(
                64,
                64,
                is_causal=True,
                score_modifier_kinds=(CAUSAL_MASK_KIND,),
                **common,
            )[key]
            self.assertEqual(causal_only.choices, ("direct",))
            alibi_kinds = (CAUSAL_MASK_KIND, ALIBI_BIAS_KIND)
            alibi = _cute_flash.flash_autotune_fragments(
                64, 64, is_causal=True, score_modifier_kinds=alibi_kinds, **common
            )[key]
            # ``direct`` rounds differently from the two (bit-identical)
            # hoisted forms: it stays legal as an explicit pin but is never
            # searched, so the autotuner cannot change the numerics.
            self.assertEqual(set(alibi.choices), {"direct", "packed", "scalar"})
            self.assertEqual(set(alibi.search_choices), {"packed", "scalar"})
            self.assertEqual(
                _cute_flash.flash_autotune_fragments(
                    64,
                    64,
                    is_causal=False,
                    score_modifier_kinds=(RELATIVE_BIAS_KIND,),
                    **common,
                )[key].choices,
                ("direct",),
            )
            # The chunked fa4 body hoists with packed pairs, the whole-row
            # ws_overlap body with scalar FFMA immediates.
            for family, default in (("fa4", "packed"), ("ws_overlap", "scalar")):
                resolved = resolve_flash_config(
                    64,
                    64,
                    {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: family},
                    is_causal=True,
                    score_modifier_kinds=alibi_kinds,
                    **common,
                )
                self.assertEqual(resolved.bias_form, default)
            # Requests apply only where the knob is live.
            self.assertEqual(
                resolve_flash_config(
                    64,
                    64,
                    {key: "scalar"},
                    is_causal=True,
                    score_modifier_kinds=alibi_kinds,
                    **common,
                ).bias_form,
                "scalar",
            )
            self.assertEqual(
                resolve_flash_config(
                    64,
                    64,
                    {key: "scalar"},
                    is_causal=True,
                    score_modifier_kinds=(CAUSAL_MASK_KIND,),
                    **common,
                ).bias_form,
                "direct",
            )
            relative = resolve_flash_config(
                64, 64, None, score_modifier_kinds=(RELATIVE_BIAS_KIND,), **common
            )
            self.assertEqual(relative.bias_form, "direct")
            # The relative bias ignores requests for the hoisted forms.
            self.assertEqual(
                resolve_flash_config(
                    64,
                    64,
                    {key: "scalar"},
                    score_modifier_kinds=(RELATIVE_BIAS_KIND,),
                    **common,
                ).bias_form,
                "direct",
            )

    def test_flash_relative_bias_renders_direct_next_to_an_alibi_bias(self) -> None:
        from helion._compiler.cute.attention_plan import ALIBI_BIAS_KIND
        from helion._compiler.cute.attention_plan import RELATIVE_BIAS_KIND
        from helion._compiler.cute.attention_plan import AttentionScoreModifier
        from helion._compiler.cute.attention_plan import AttentionScorePlan

        # ``cute_flash_bias_form`` reaches the ALiBi bias alone: a plan with
        # both affine biases renders the relative one in the per-element
        # integer form whatever hoisted form the ALiBi bias takes, so the knob
        # cannot move the relative bias onto the other rounding.
        plan = AttentionScorePlan(
            head_dim=64,
            qk_scale_log2=0.125,
            modifiers=(
                AttentionScoreModifier(
                    ALIBI_BIAS_KIND, tensor_name="slopes", scale_log2=0.25
                ),
                AttentionScoreModifier(RELATIVE_BIAS_KIND, scale_log2=0.5),
            ),
        )
        relative_call = (
            "_helion_flash_rt.add_relative_bias_t2r("
            "tLDrS, tLDcS, flash_m, flash_kv, cutlass.Float32(4.0))"
        )
        for form in ("packed", "scalar", "direct"):
            block = _cute_flash._flash_score_transform_block(
                plan,
                indent="",
                score_tensor="tLDrS",
                coord_tensor="tLDcS",
                bh_expr="flash_bh",
                m_tile_expr="flash_m",
                kv_tile_expr="flash_kv",
                bias_form=form,
            )
            self.assertIn(f"flash_kv, cutlass.Float32(2.0), {form!r})", block)
            self.assertIn(relative_call, block)
            self.assertEqual(block.count(repr(form)), 1)

    def test_flash_bias_form_env_override_stays_on_the_hoisted_forms(self) -> None:
        from helion._compiler.cute.attention_plan import ALIBI_BIAS_KIND
        from helion._compiler.cute.attention_plan import CAUSAL_MASK_KIND

        # ``HELION_CUTE_FLASH_BIAS_FORM`` moves the ALiBi default only between
        # the two bitwise-equal hoisted forms: ``direct`` rounds differently
        # and, as the default, would leave the searched default unreachable
        # and change untuned output. An explicit ``direct`` pin still applies.
        key = _cute_flash.FLASH_BIAS_FORM_KEY
        common = {
            "has_score_modifiers": True,
            "plain_row_body": False,
            "is_causal": True,
            "score_modifier_kinds": (CAUSAL_MASK_KIND, ALIBI_BIAS_KIND),
        }
        for family, default, other in (
            ("fa4", "packed", "scalar"),
            ("ws_overlap", "scalar", "packed"),
        ):
            family_cfg = {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: family}
            with patch.dict(
                os.environ, {"HELION_CUTE_FLASH_BIAS_FORM": "direct"}, clear=True
            ):
                self.assertEqual(
                    resolve_flash_config(64, 64, family_cfg, **common).bias_form,
                    default,
                )
                self.assertEqual(
                    resolve_flash_config(
                        64, 64, {**family_cfg, key: "direct"}, **common
                    ).bias_form,
                    "direct",
                )
                fragment = _cute_flash.flash_autotune_fragments(
                    64, 64, pipeline_family_override=family, **common
                )[key]
                self.assertEqual(set(fragment.search_choices), {"packed", "scalar"})
            with patch.dict(
                os.environ, {"HELION_CUTE_FLASH_BIAS_FORM": other}, clear=True
            ):
                self.assertEqual(
                    resolve_flash_config(64, 64, family_cfg, **common).bias_form,
                    other,
                )

    def test_flash_modifier_causal_plans_seed_the_pipe_split_schedule(self) -> None:
        # Causal plans with an additive modifier (ALiBi, softcap, ...) have no
        # target-policy seed and their fragment defaults start the search at
        # the ascending unsplit loop; they get the causal winner's pipe-split
        # schedule with the plain 8x2 packet as a seed. The standard causal
        # body keeps its manual-packet seeds, ws_overlap-locked plans get no
        # fa4 seed, and the hd128 causal surface (no plain packets) none.
        from helion._compiler.cute.attention_plan import ALIBI_BIAS_KIND
        from helion._compiler.cute.attention_plan import CAUSAL_MASK_KIND
        from helion._compiler.cute.attention_plan import SLIDING_WINDOW_MASK_KIND
        from helion._compiler.cute.attention_plan import SOFTCAP_KIND
        from helion.autotuner.config_generation import ConfigGeneration

        required = {
            _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
            _cute_flash.FLASH_EXP2_PACKET_KEY: "8x2",
            _cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/8",
            _cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: "inherit",
            _cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "descending",
            _cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            _cute_flash.FLASH_SOFTMAX_DISC_KEY: True,
            _cute_flash.FLASH_DISC_PIPE_KEY: 2,
            _cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
            _cute_flash.FLASH_P_STORE_REP_KEY: 16,
            _cute_flash.FLASH_S_LOAD_REP_KEY: 32,
            _cute_flash.FLASH_EPI_TMA_KEY: True,
        }

        def matching(seeds: Sequence[helion.Config]) -> list[helion.Config]:
            return [
                seed
                for seed in seeds
                if all(seed.config.get(key) == value for key, value in required.items())
            ]

        alibi_kinds = (CAUSAL_MASK_KIND, ALIBI_BIAS_KIND)
        modifier_plan = {
            "is_causal": True,
            "has_score_modifiers": True,
            "plain_row_body": False,
        }
        with patch.dict(os.environ, {}, clear=True):
            seeds = _cute_flash.flash_attention_seed_configs(
                64,
                64,
                dtype=torch.float16,
                score_modifier_kinds=alibi_kinds,
                **modifier_plan,
            )
            (seed,) = matching(seeds)
            # The fragment-default seed stays the ranked default.
            self.assertNotEqual(seeds[0], seed)
            resolved = resolve_flash_config(
                64, 64, seed.config, score_modifier_kinds=alibi_kinds, **modifier_plan
            )
            effective = _cute_flash.flash_effective_config_values(resolved)
            self.assertEqual({key: effective[key] for key in required}, required)
            self.assertEqual(resolved.bias_form, "packed")
            self.assertEqual(
                matching(
                    _cute_flash.flash_attention_seed_configs(
                        64,
                        64,
                        dtype=torch.bfloat16,
                        score_modifier_kinds=(SOFTCAP_KIND, CAUSAL_MASK_KIND),
                        **modifier_plan,
                    )
                ).__len__(),
                1,
            )
            self.assertEqual(
                matching(
                    _cute_flash.flash_attention_seed_configs(
                        64,
                        64,
                        dtype=torch.float16,
                        is_causal=True,
                        standard_causal_output=True,
                    )
                ),
                [],
            )
            self.assertEqual(
                matching(
                    _cute_flash.flash_attention_seed_configs(
                        128,
                        64,
                        dtype=torch.bfloat16,
                        score_modifier_kinds=alibi_kinds,
                        **modifier_plan,
                    )
                ),
                [],
            )
            # An odd KV tile count has no fa4 surface: no seed, no error.
            odd_tiles = _cute_flash.flash_attention_seed_configs(
                64,
                3,
                dtype=torch.float16,
                score_modifier_kinds=alibi_kinds,
                **modifier_plan,
            )
            self.assertTrue(odd_tiles)
            self.assertFalse(
                any(
                    candidate.config.get(_cute_flash.FLASH_PIPELINE_FAMILY_KEY) == "fa4"
                    for candidate in odd_tiles
                )
            )
            pruned = _cute_flash.flash_attention_seed_configs(
                64,
                64,
                dtype=torch.float16,
                has_kv_tile_pruning=True,
                requires_ws_overlap=True,
                score_modifier_kinds=(
                    CAUSAL_MASK_KIND,
                    SLIDING_WINDOW_MASK_KIND,
                    SOFTCAP_KIND,
                ),
                **modifier_plan,
            )
            self.assertFalse(
                any(
                    candidate.config.get(_cute_flash.FLASH_PIPELINE_FAMILY_KEY) == "fa4"
                    for candidate in pruned
                )
            )

            # The seed survives the autotune surface: legalized, flattened and
            # unflattened it still pins every structural prerequisite.
            spec = ConfigSpec(backend=_cute_backend.CuteBackend())
            for block_id, size_hint in enumerate((1, 128, 128)):
                spec.block_sizes.append(
                    BlockSizeSpec(block_id=block_id, size_hint=size_hint)
                )
            enable_cute_flash_search(
                spec,
                head_dim=64,
                num_kv=64,
                dtype=torch.float16,
                block_size_targets={0: 1, 1: 128, 2: 128},
                score_modifier_kinds=alibi_kinds,
                **modifier_plan,
            )
            spec.compiler_seed_configs = spec.autotune_seed_configs()
            self.assertEqual(len(matching(spec.compiler_seed_configs)), 1)
            config_gen = ConfigGeneration(spec)
            roundtrip = config_gen.unflatten(config_gen.flatten(seed))
            self.assertEqual({key: roundtrip.config[key] for key in required}, required)
            self.assertTrue(
                any(
                    config == roundtrip
                    for _flat, config in config_gen.seed_flat_config_pairs()
                )
            )

    def test_flash_attention_alibi_fa4_skips_the_mask_below_the_diagonal(
        self,
    ) -> None:
        # The fa4 disc modifier body branches once per KV tile: tiles strictly
        # below the diagonal take only the additive transforms, the diagonal
        # and the fully masked tiles above it keep the causal mask.
        torch.manual_seed(3)
        q, k, v = (
            torch.randn(2, 3, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.01, 0.03, 0.07], dtype=torch.float32, device=DEVICE)
        code, out = code_and_output(
            cute_alibi_attention,
            (q, k, v, slopes),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
        )
        self.assertTrue(_flash_fired(code))
        for stage in ("0", "1"):
            self.assertIn(f"            if flash_kv >= flash_m_tile{stage}:", code)
        # One masked chunk loop per stage; the bias runs in both loops.
        self.assertEqual(code.count("causal_mask_t2r_chunk("), 2)
        self.assertEqual(code.count("add_alibi_bias_t2r("), 4)
        self.assertNotIn("flash_kv_mask_iter", code)
        torch.testing.assert_close(
            out, _alibi_reference_output(q, k, v, slopes), atol=1e-2, rtol=1e-2
        )

    def test_flash_attention_alibi_fa4_loop_split_runs_a_masked_cadence(
        self,
    ) -> None:
        # The descending causal split is proven for additive modifiers: the
        # masked prefix (stage 0 skips its fully masked first tile) and the
        # unmasked suffix are separate loops, so the masked segment can run
        # its own exp2 cadence.
        torch.manual_seed(4)
        q, k, v = (
            torch.randn(2, 3, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.02, 0.05, 0.11], dtype=torch.float32, device=DEVICE)
        code, out = code_and_output(
            cute_alibi_attention,
            (q, k, v, slopes),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
            cute_flash_e2e_schedule="16/8",
            cute_flash_masked_e2e_schedule="16/4",
            cute_flash_exp2_packet="8x2",
            cute_flash_disc_pipe=2,
            cute_flash_split_p_arrive=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("for flash_kv_mask_iter in cutlass.range(", code)
        self.assertIn("for flash_kv_unmask_iter in cutlass.range(", code)
        self.assertIn("fa4_disc_zero_store(", code)
        self.assertNotIn("if flash_kv >= flash_m_tile0:", code)
        self.assertEqual(code.count("causal_mask_t2r_chunk("), 2)
        self.assertEqual(code.count("add_alibi_bias_t2r("), 4)
        pass2_calls = re.findall(
            r"fa4_disc_exp_convert_store_pipe\([^\n]*?flash_minus_max_scale, (\d+), (\d+), ",
            code,
        )
        self.assertEqual(sorted(set(pass2_calls)), [("16", "4"), ("16", "8")])
        torch.testing.assert_close(
            out, _alibi_reference_output(q, k, v, slopes), atol=1e-2, rtol=1e-2
        )

    def test_flash_attention_softcap_causal_fa4_split_matches_reference(self) -> None:
        torch.manual_seed(5)
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        row = torch.arange(512, device=DEVICE)[:, None]
        col = torch.arange(512, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = (2.0 * torch.tanh(scores / 2.0)).masked_fill(row < col, -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        for split in (False, True):
            with self.subTest(split=split):
                code, out = code_and_output(
                    cute_softcap_causal_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order="descending",
                    cute_flash_causal_loop_split=split,
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("softcap_t2r(", code)
                self.assertEqual(code.count("causal_mask_t2r_chunk("), 2)
                self.assertEqual(
                    "flash_kv_unmask_iter" in code, split, msg=f"split={split}"
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_relative_bias_rep16_stage_local_matches_reference(
        self,
    ) -> None:
        # Non-causal modifiers take the stage-local softmax setup, the second
        # emission site of the score store-back atom; cover it with Rep16 too.
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_relative_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_s_load_rep=16,
            cute_flash_softmax_setup="stage_local",
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("add_relative_bias_t2r", code)
        self.assertIn("flash_tiled_ld_coord", code)
        self.assertIn(
            "flash_score_st_atom = cute.make_copy_atom("
            "cute_tcgen05_flash.St32x32bOp(cute_tcgen05_flash.Repetition(16)), "
            "cutlass.Float32)",
            code,
        )
        self.assertNotIn("Repetition(32)), cutlass.Float32)", code)
        self.assertFalse(torch.isnan(out).any().item())
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        scores = (
            torch.matmul(q.float(), k.float().transpose(-1, -2))
            * (math.log2(math.e) / math.sqrt(64))
            + (row - col) * 0.01
        )
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_declines_alibi_mod_divisor_mismatch(self) -> None:
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        slopes = torch.tensor([0.01, 0.02, 0.03, 0.04], device=DEVICE)
        bound = cute_alibi_attention.bind((q, k, v, slopes))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def _gqa_qkv(
        self,
        seq: int,
        head_dim: int,
        dtype: torch.dtype,
        *,
        batch: int = 2,
        heads_q: int = 8,
        heads_kv: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        q = torch.randn(batch, heads_q, seq, head_dim, dtype=dtype, device=DEVICE)
        k, v = (
            torch.randn(batch, heads_kv, seq, head_dim, dtype=dtype, device=DEVICE)
            for _ in range(2)
        )
        return q, k, v

    def test_flash_attention_gqa_causal_fp16_fires_and_matches_sdpa(self) -> None:
        """Grouped-query causal attention (hq 8 / hkv 2): the K/V matcher
        accepts ``tile_b.index // group`` and every family reads K/V at
        ``flash_bh // group`` from tensors with ``batch // group`` entries."""
        for head_dim, seq in ((64, 512), (128, 256)):
            with self.subTest(head_dim=head_dim, seq=seq):
                q, k, v = self._gqa_qkv(seq, head_dim, torch.float16)
                code, out = code_and_output(
                    cute_gqa_causal_attention, (q, k, v), block_sizes=[1, 128, 128]
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("flash_bh // 4", code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_causal_bf16_fires_and_matches_sdpa(self) -> None:
        for head_dim, seq in ((64, 256), (128, 512)):
            with self.subTest(head_dim=head_dim, seq=seq):
                q, k, v = self._gqa_qkv(seq, head_dim, torch.bfloat16)
                code, out = code_and_output(
                    cute_gqa_causal_attention, (q, k, v), block_sizes=[1, 128, 128]
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("flash_bh // 4", code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)

    def test_flash_attention_gqa_dense_default_family_matches_sdpa(self) -> None:
        q, k, v = self._gqa_qkv(512, 64, torch.float16)
        code, out = code_and_output(
            cute_gqa_dense_attention, (q, k, v), block_sizes=[1, 128, 128]
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_bh // 4", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_causal_ws_overlap_matches_sdpa(self) -> None:
        cases = (
            (torch.float16, 64, 256, {}),
            (torch.bfloat16, 128, 256, {"cute_flash_persistent": True}),
        )
        for dtype, head_dim, seq, extra in cases:
            with self.subTest(dtype=str(dtype), head_dim=head_dim, extra=extra):
                q, k, v = self._gqa_qkv(seq, head_dim, dtype)
                code, out = code_and_output(
                    cute_gqa_causal_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="ws_overlap",
                    **extra,
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("flash_shared_storage", code)
                self.assertNotIn("flash_fa4_shared_storage", code)
                self.assertIn("tKgK_kdl[None, None, 0, flash_bh // 4]", code)
                self.assertIn("tVgV_dkl[None, 0, None, flash_bh // 4]", code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                tol = 3e-2 if dtype is torch.bfloat16 else 1e-2
                torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

    def test_flash_attention_gqa_causal_two_cta_matches_sdpa(self) -> None:
        q, k, v = self._gqa_qkv(512, 64, torch.float16, batch=1)
        code, out = code_and_output(
            cute_gqa_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_2cta_causal",
            cute_flash_kv_stage=2,
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("cute.arch.cluster_idx()[0]", code)
        self.assertIn("cute_tcgen05_flash.CtaGroup.TWO", code)
        self.assertIn("tKgK_kdl[None, None, 0, flash_bh // 4]", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_softcap_sliding_window_matches_reference(
        self,
    ) -> None:
        q, k, v = self._gqa_qkv(512, 64, torch.float16, batch=1)
        code, out = code_and_output(
            cute_gqa_softcap_sliding_window_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("softcap_t2r", code)
        self.assertIn("sliding_window_mask_t2r", code)
        self.assertIn("flash_bh // 4", code)
        k_rep = k.repeat_interleave(4, dim=1)
        v_rep = v.repeat_interleave(4, dim=1)
        row = torch.arange(512, device=DEVICE)[:, None]
        col = torch.arange(512, device=DEVICE)[None, :]
        delta = row - col
        scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = 2.0 * torch.tanh(scores / 2.0)
        scores = scores.masked_fill((delta < 0) | (delta > 64), -torch.inf)
        expected = _attention_from_log2_scores(scores, v_rep)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_declines_gqa_kv_divisor_mismatch(self) -> None:
        """K grouped by 4 and V grouped by 2 share no K/V batch head: the
        matcher declines and the kernel keeps the generic body."""
        q = torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
        k = torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
        v = torch.randn(2, 4, 256, 64, dtype=torch.float16, device=DEVICE)
        bound = cute_gqa_mismatched_group_attention.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_gqa_kv_shape_divisor_mismatch(self) -> None:
        """A literal ``// 4`` over a single K/V head: ``batch // 4`` (2) is not
        the K/V batch count (1), so the fused path would read past K/V. The
        plan declines and the kernel keeps the generic body."""
        q = torch.randn(1, 8, 256, 64, dtype=torch.float16, device=DEVICE)
        k, v = (
            torch.randn(1, 1, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(2)
        )
        bound = cute_gqa_fixed_group_attention.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))
        self.assertNotIn("_flash_mKt", code)

    def test_flash_attention_mqa_causal_matches_sdpa(self) -> None:
        """Multi-query attention: one K/V head shared by all eight query heads."""
        q, k, v = self._gqa_qkv(256, 64, torch.float16, heads_kv=1)
        code, out = code_and_output(
            cute_gqa_causal_attention, (q, k, v), block_sizes=[1, 128, 128]
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_bh // 8", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_causal_lse_matches_reference(self) -> None:
        q, k, v = self._gqa_qkv(256, 64, torch.float16, batch=1)
        code, (out, lse) = code_and_output(
            cute_gqa_causal_attention_with_lse, (q, k, v), block_sizes=[1, 128, 128]
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_bh // 4", code)
        self.assertIn("_flash_mLSE", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        k_rep = k.repeat_interleave(4, dim=1)
        scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) / math.sqrt(
            64
        )
        causal_mask = torch.ones(256, 256, dtype=torch.bool, device=DEVICE).tril()
        expected_lse = torch.logsumexp(
            scores.masked_fill(~causal_mask, -torch.inf), dim=-1
        ) * math.log2(math.e)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_gqa_causal_single_stage_ws_matches_sdpa(self) -> None:
        q, k, v = self._gqa_qkv(256, 64, torch.float16)
        code, out = code_and_output(
            cute_gqa_causal_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_s_stage=1,
            cute_flash_topology="ws_overlap",
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_mma_s_prod", code)
        self.assertIn("tKgK_kdl[None, None, 0, flash_bh // 4]", code)
        self.assertIn("tVgV_dkl[None, 0, None, flash_bh // 4]", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_dense_cluster_families_match_sdpa(self) -> None:
        """Dense GQA on the cluster-scheduled fa4 variants: the paired CTAs
        decode one ``flash_bh`` and both read K/V at ``flash_bh // 4``."""
        cases = (
            ("fa4_2cta", torch.float16, 64, ("cute_tcgen05_flash.CtaGroup.TWO",)),
            ("fa4_2cta", torch.bfloat16, 128, ("cute_tcgen05_flash.CtaGroup.TWO",)),
            ("fa4_cga2_local", torch.float16, 64, ("flash_cga2_local_rank",)),
        )
        for family, dtype, head_dim, markers in cases:
            with self.subTest(family=family, dtype=str(dtype), head_dim=head_dim):
                q, k, v = self._gqa_qkv(512, head_dim, dtype)
                code, out = code_and_output(
                    cute_gqa_dense_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family=family,
                )
                self.assertTrue(_flash_fired(code))
                self.assertIn("cute.arch.cluster_idx()[0]", code)
                for marker in markers:
                    self.assertIn(marker, code)
                self.assertIn("tKgK_kdl[None, None, 0, flash_bh // 4]", code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True
                )
                tol = 3e-2 if dtype is torch.bfloat16 else 1e-2
                torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

    def test_flash_attention_gqa_dense_persistent_families_match_sdpa(self) -> None:
        """Dense GQA on the CLC, local-TMA and deep one-CTA fa4 variants."""
        cases = (
            (
                "fa4_clc",
                {"cute_flash_clc_heads_per_batch": 4},
                ("flash_clc_work", "tKgK_kdl[None, None, 0, flash_bh // 4]"),
            ),
            (
                "fa4_local_tma",
                {},
                ("_flash_mKt[None, None, flash_bh // 4]", "cute.local_tile("),
            ),
            (
                "fa4_deep_1cta",
                {},
                ("flash_v_prod.tail()", "tKgK_kdl[None, None, 0, flash_bh // 4]"),
            ),
        )
        for family, extra, markers in cases:
            with self.subTest(family=family):
                q, k, v = self._gqa_qkv(512, 64, torch.float16)
                code, out = code_and_output(
                    cute_gqa_dense_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family=family,
                    **extra,
                )
                self.assertTrue(_flash_fired(code))
                for marker in markers:
                    self.assertIn(marker, code)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_dense_row_mma_matches_sdpa(self) -> None:
        q, k, v = self._gqa_qkv(512, 64, torch.float16, batch=1)
        code, out = code_and_output(
            cute_gqa_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="row_mma",
        )
        self.assertIn("_helion_flash_rowmma", code)
        self.assertIn("rm_kv_bh_off = cutlass.Int64(rm_bh // 4) * 65536", code)
        self.assertIn("rm_k_slice = ", code)
        self.assertIn("rm_kv_bh_off + cutlass.Int64(rm_key0) * 128", code)
        self.assertIn("rm_q_tile = ", code)
        self.assertIn("rm_bh_off + cutlass.Int64(rm_row0) * 128", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_dense_fa4_alt_matches_sdpa(self) -> None:
        q, k, v = self._gqa_qkv(512, 128, torch.float16, batch=1)
        code, out = code_and_output(
            cute_gqa_dense_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4_alt",
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("_helion_flash_alt_rt", code)
        self.assertIn("tKgK_kdl[None, None, 0, flash_bh // 4]", code)
        self.assertIn("tKgKn = tKgK_kdl[None, None, 0, flash_bh_next // 4]", code)
        self.assertIn("tQgQn = tQgQ_qdl[None, None, 0, flash_bh_next]", code)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=True
        )
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_gqa_softcap_sliding_window_bf16_hd128_matches_reference(
        self,
    ) -> None:
        q, k, v = self._gqa_qkv(512, 128, torch.bfloat16, batch=1)
        code, out = code_and_output(
            cute_gqa_softcap_sliding_window_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("softcap_t2r", code)
        self.assertIn("sliding_window_mask_t2r", code)
        self.assertIn("flash_bh // 4", code)
        k_rep = k.repeat_interleave(4, dim=1)
        v_rep = v.repeat_interleave(4, dim=1)
        row = torch.arange(512, device=DEVICE)[:, None]
        col = torch.arange(512, device=DEVICE)[None, :]
        delta = row - col
        scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(128)
        )
        scores = 2.0 * torch.tanh(scores / 2.0)
        scores = scores.masked_fill((delta < 0) | (delta > 64), -torch.inf)
        expected = _attention_from_log2_scores(scores, v_rep)
        torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)

    def test_flash_attention_sliding_window_fires_and_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(1, 1, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        with patch.dict(
            os.environ,
            {"HELION_CUTE_FLASH_PERSISTENT": "1"},
            clear=False,
        ):
            code, out = code_and_output(
                cute_sliding_window_attention,
                (q, k, v),
                block_sizes=[1, 128, 128],
                cute_flash_pipeline_family="ws_overlap",
            )
        self.assertTrue(_flash_fired(code))
        self.assertIn("sliding_window_mask_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        self.assertIn("while flash_tile_id < _flash_total_tiles", code)
        self.assertIn("flash_first_kv", code)
        self.assertIn(
            "for flash_active_kv in cutlass.range(flash_active_count, unroll=1)",
            code,
        )
        self.assertIn("flash_kv + cutlass.Int32(4)", code)
        row = torch.arange(768, device=DEVICE)[:, None]
        col = torch.arange(768, device=DEVICE)[None, :]
        delta = row - col
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores.masked_fill((delta < 0) | (delta > 64), -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_prefix_lm_long_prefix_prunes_range(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 384, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_prefix_lm_attention_long_prefix,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("prefix_lm_mask_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        self.assertIn("cutlass.max(flash_m_tile, cutlass.Int32(1))", code)
        row = torch.arange(384, device=DEVICE)[:, None]
        col = torch.arange(384, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores.masked_fill(~((col < 192) | (row >= col)), -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_declines_shifted_index_mask(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_shifted_causal_attention.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_duplicate_window_mask(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_duplicate_window_attention.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_prefix_lm_fires_and_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_prefix_lm_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="ws_overlap",
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("prefix_lm_mask_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores.masked_fill(~((col < 64) | (row >= col)), -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_document_mask_fires_and_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        document_ids = torch.arange(256, device=DEVICE, dtype=torch.int32).div(
            64,
            rounding_mode="floor",
        )
        document_ids = document_ids.expand(2, 256).contiguous()
        with patch.dict(
            os.environ,
            {"HELION_CUTE_FLASH_PERSISTENT": "1"},
            clear=False,
        ):
            code, out = code_and_output(
                cute_document_mask_attention,
                (q, k, v, document_ids),
                block_sizes=[1, 128, 128],
                cute_flash_pipeline_family="ws_overlap",
            )
        self.assertTrue(_flash_fired(code))
        self.assertIn("document_mask_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        self.assertIn("while flash_tile_id < _flash_total_tiles", code)
        self.assertIn("flash_active_count", code)
        row = torch.arange(256, device=DEVICE)[:, None]
        col = torch.arange(256, device=DEVICE)[None, :]
        doc = document_ids
        same_doc = doc[:, None, :, None] == doc[:, None, None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores.masked_fill(~((row >= col) & same_doc), -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_document_mask_doc_id_collisions_match_reference(
        self,
    ) -> None:
        q, k, v = (
            torch.randn(1, 2, 384, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        document_ids = torch.arange(384, device=DEVICE, dtype=torch.int64)
        document_ids = document_ids.expand(1, 384).contiguous()
        code, out = code_and_output(
            cute_document_mask_attention,
            (q, k, v, document_ids),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("document_tile_range_warp", code)
        self.assertIn("_helion_flash_document_tile_bounds(", code)
        self.assertIn("fmax_reduce_packed", code)
        torch.testing.assert_close(out, v, atol=1e-2, rtol=1e-2)

    def _document_mask_reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        document_ids: torch.Tensor,
    ) -> torch.Tensor:
        seq = q.size(-2)
        row = torch.arange(seq, device=DEVICE)[:, None]
        col = torch.arange(seq, device=DEVICE)[None, :]
        same_doc = document_ids[:, None, :, None] == document_ids[:, None, None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(q.size(-1))
        )
        scores = scores.masked_fill(~((row >= col) & same_doc), -torch.inf)
        return _attention_from_log2_scores(scores, v)

    def test_flash_attention_document_mask_non_monotone_ids_match_reference(
        self,
    ) -> None:
        # Ids alternate 0/1 per 64-token block, so every 128-tile holds both
        # ids and the [min, max] interval test keeps every causal tile: the
        # range is a conservative superset and the exact mask does the rest.
        q, k, v = (
            torch.randn(2, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        document_ids = (
            torch.arange(512, device=DEVICE, dtype=torch.int32).div(
                64, rounding_mode="floor"
            )
            % 2
        )
        document_ids = document_ids.expand(2, 512).contiguous()
        code, out = code_and_output(
            cute_document_mask_attention,
            (q, k, v, document_ids),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("document_tile_range_warp", code)
        expected = self._document_mask_reference(q, k, v, document_ids)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_document_mask_mod32_collisions_prune_tiles(
        self,
    ) -> None:
        # Whole-tile ids 0, 32, 64, 96 collide modulo 32 (the old fingerprint
        # kept every tile); the id-bounds table prunes them exactly, and a
        # descending id order on the second batch row proves the table makes
        # no monotonicity assumption. Each query tile is its own document, so
        # the output equals V's tile-local causal softmax of the reference.
        q, k, v = (
            torch.randn(2, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        tile_ids = torch.arange(512, device=DEVICE, dtype=torch.int64).div(
            128, rounding_mode="floor"
        )
        document_ids = torch.stack((tile_ids * 32, (3 - tile_ids) * 32)).contiguous()
        code, out = code_and_output(
            cute_document_mask_attention,
            (q, k, v, document_ids),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("document_tile_range_warp", code)
        self.assertNotIn("_document_tile_bits_warp", code)
        expected = self._document_mask_reference(q, k, v, document_ids)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_declines_document_floordiv_mismatch(self) -> None:
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        document_ids = torch.arange(256, device=DEVICE, dtype=torch.int32).div(
            64,
            rounding_mode="floor",
        )
        document_ids = document_ids.expand(4, 256).contiguous()
        bound = cute_document_mask_attention.bind((q, k, v, document_ids))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_duplicate_document_mask(self) -> None:
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        document_ids = torch.arange(256, device=DEVICE, dtype=torch.int32).div(
            64,
            rounding_mode="floor",
        )
        document_ids = document_ids.expand(2, 256).contiguous()
        bound = cute_duplicate_document_mask_attention.bind((q, k, v, document_ids))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def _sliding_window_reference(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int
    ) -> torch.Tensor:
        seq = q.size(-2)
        row = torch.arange(seq, device=DEVICE)[:, None]
        col = torch.arange(seq, device=DEVICE)[None, :]
        delta = row - col
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(q.size(-1))
        )
        scores = scores.masked_fill((delta < 0) | (delta > window), -torch.inf)
        return _attention_from_log2_scores(scores, v)

    def _assert_pruned_fa4_pair_body(self, code: str) -> None:
        # The fa4 pair body runs the union of the two query tiles' KV
        # intervals with a per-work-item trip count and masks only the
        # tiles the per-tile predicate cannot prove fully visible.
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_kv_first = cutlass.min(", code)
        self.assertIn("flash_kv_last = cutlass.max(", code)
        self.assertIn(
            "flash_num_active_kv = flash_kv_last - flash_kv_first + cutlass.Int32(1)",
            code,
        )
        self.assertIn("fa4_disc_rowmax_balanced", code)
        self.assertIn("_fmax_reduce_chunk_balanced", code)
        self.assertNotIn("while flash_tile_id < _flash_total_tiles", code)

    def test_flash_attention_sliding_window_fa4_pair_union_both_orders(self) -> None:
        # Window 1024 = 8 tiles: query pair (2p, 2p+1) has intervals
        # [2p-8, 2p] and [2p-7, 2p+1], so the union's far tiles (2p+1 for
        # stage 0, 2p-8 for stage 1) are fully masked for one stage and the
        # seven interior tiles skip the element mask.
        q, k, v = (
            torch.randn(1, 2, 2048, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = self._sliding_window_reference(q, k, v, 1024)
        for kv_order in ("ascending", "descending"):
            with self.subTest(kv_order=kv_order):
                code, out = code_and_output(
                    cute_sliding_window_1024_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                )
                self._assert_pruned_fa4_pair_body(code)
                self.assertIn("sliding_window_mask_t2r_chunk", code)
                self.assertIn("flash_kv + cutlass.Int32(7) < flash_m_tile0", code)
                if kv_order == "descending":
                    self.assertIn("flash_kv = flash_kv_last - flash_kv_iter", code)
                else:
                    self.assertIn("flash_kv = flash_kv_first + flash_kv_iter", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_sliding_window_fa4_window_not_tile_multiple(
        self,
    ) -> None:
        # Window 300 spans 2.34 tiles: the interval is 3 tiles back, only one
        # interior tile is fully visible, and the far tile is partial.
        q, k, v = (
            torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = self._sliding_window_reference(q, k, v, 300)
        for kv_order in ("ascending", "descending"):
            with self.subTest(kv_order=kv_order):
                code, out = code_and_output(
                    cute_sliding_window_300_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                )
                self._assert_pruned_fa4_pair_body(code)
                self.assertIn("flash_m_tile0 - cutlass.Int32(3)", code)
                self.assertIn("flash_kv + cutlass.Int32(1) < flash_m_tile0", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_prefix_lm_fa4_prefix_not_tile_multiple(self) -> None:
        # Prefix 200 ends inside tile 1: tile 0 is fully visible to every
        # query tile, tile 1 needs the mask above the diagonal, and a pair
        # below the prefix still runs to the last prefix tile.
        q, k, v = (
            torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        row = torch.arange(1024, device=DEVICE)[:, None]
        col = torch.arange(1024, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores.masked_fill(~((col < 200) | (row >= col)), -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        for kv_order in ("ascending", "descending"):
            with self.subTest(kv_order=kv_order):
                code, out = code_and_output(
                    cute_prefix_lm_200_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                )
                self._assert_pruned_fa4_pair_body(code)
                self.assertIn("prefix_lm_mask_t2r_chunk", code)
                self.assertIn("cutlass.max(flash_m_tile1, cutlass.Int32(1))", code)
                self.assertIn(
                    "(flash_kv >= flash_m_tile0) & (flash_kv >= cutlass.Int32(1))", code
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_document_mask_fa4_boundaries_inside_tiles(self) -> None:
        # 80-token documents put a boundary inside every tile, so no tile is
        # single-document and every retained tile runs the element mask; the
        # second batch row uses non-monotone ids (two interleaved documents)
        # whose tiles all overlap, exercising the conservative interval.
        q, k, v = (
            torch.randn(2, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        positions = torch.arange(1024, device=DEVICE, dtype=torch.int32)
        packed = positions.div(80, rounding_mode="floor")
        interleaved = positions.div(48, rounding_mode="floor") % 2
        document_ids = torch.stack((packed, interleaved)).contiguous()
        expected = self._document_mask_reference(q, k, v, document_ids)
        for kv_order in ("ascending", "descending"):
            with self.subTest(kv_order=kv_order):
                code, out = code_and_output(
                    cute_document_mask_attention,
                    (q, k, v, document_ids),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                )
                self._assert_pruned_fa4_pair_body(code)
                self.assertIn("document_tile_range_warp(", code)
                self.assertIn("document_tile_needs_mask(", code)
                self.assertIn("flash_m_tile0, 8)", code)
                self.assertIn("flash_m_tile1, 8)", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_document_mask_fa4_single_doc_tiles_skip_mask(
        self,
    ) -> None:
        # 256-token documents: tile pairs inside one document are proven
        # fully visible below the diagonal, and a pair straddling a document
        # boundary has two different intervals ([2p, 2p] and [2p, 2p+1]).
        q, k, v = (
            torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        document_ids = (
            torch.arange(1024, device=DEVICE, dtype=torch.int64)
            .div(256, rounding_mode="floor")
            .expand(1, 1024)
            .contiguous()
        )
        expected = self._document_mask_reference(q, k, v, document_ids)
        code, out = code_and_output(
            cute_document_mask_attention,
            (q, k, v, document_ids),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
        )
        self._assert_pruned_fa4_pair_body(code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_document_mask_table_follows_ids_under_graph_replay(
        self,
    ) -> None:
        # The host-built id-bounds table is cached per id tensor object behind
        # its version counter. A CUDA graph captured after a warm-up call must
        # rebuild it inside the graph: ``doc.copy_()`` between replays bumps
        # the version but never re-runs the host code, so a table reused from
        # the warm-up would make every replay visit the warm-up's tiles. The
        # kernel reads the ``[B, S]`` table directly (a per-call reshape view
        # would be a fresh object every call and never hit the cache).
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        tokens = torch.arange(512, device=DEVICE, dtype=torch.int32)
        layouts = (
            tokens.div(64, rounding_mode="floor").expand(1, 512).contiguous(),
            tokens.div(192, rounding_mode="floor").expand(1, 512).contiguous(),
        )
        references = [self._document_mask_reference(q, k, v, ids) for ids in layouts]
        for family in ("ws_overlap", "fa4"):
            with self.subTest(family=family):
                document_ids = layouts[0].clone()
                args = (q, k, v, document_ids)
                compiled = cute_document_mask_attention_direct_ids.bind(
                    args
                ).compile_config(
                    helion.Config(
                        block_sizes=[1, 128, 128],
                        cute_flash_pipeline_family=family,
                    )
                )
                torch.testing.assert_close(
                    compiled(*args), references[0], atol=1e-2, rtol=1e-2
                )
                # The warm-up populated the identity-keyed cache for this tensor.
                self.assertIsNotNone(
                    flash_document._DOCUMENT_TILE_BOUNDS_CACHE.get(document_ids)
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = compiled(*args)
                for ids, expected in zip(
                    reversed(layouts), reversed(references), strict=True
                ):
                    document_ids.copy_(ids)
                    captured.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(captured, expected, atol=1e-2, rtol=1e-2)

    def _assert_pruned_split_body(self, code: str, *, descending: bool) -> None:
        # The proven three-segment loop: masked high tiles, the unmasked
        # interior on the dense row max, masked low tiles; the per-tile
        # needs-mask branch is gone.
        self._assert_pruned_fa4_pair_body(code)
        self.assertIn("flash_split_lo = ", code)
        self.assertIn("flash_split_hi = ", code)
        # Only the per-row KV lower bound classifies the low segment's tiles
        # per warp (``_assert_row_kv_begin_row_classes``).
        self.assertEqual("flash_warp_partial" in code, "row_kv_begin_row_bound" in code)
        self.assertIn(
            "for flash_kv_head_iter in cutlass.range("
            "flash_kv_last + cutlass.Int32(1) - flash_split_hi, unroll=1)",
            code,
        )
        self.assertIn(
            "for flash_kv_mid_iter in cutlass.range("
            "flash_split_hi - flash_split_lo, unroll=1)",
            code,
        )
        self.assertNotIn("            if (flash_kv >= flash_m_tile0)", code)
        if descending:
            self.assertIn("flash_kv = flash_kv_last - flash_kv_head_iter", code)
            self.assertIn(
                "flash_kv = flash_split_hi - cutlass.Int32(1) - flash_kv_mid_iter",
                code,
            )
        else:
            self.assertIn("flash_kv = flash_split_lo + flash_kv_mid_iter", code)
            self.assertIn("flash_kv = flash_split_hi + flash_kv_head_iter", code)
            self.assertIn("if flash_kv != flash_kv_first:", code)

    def test_flash_attention_sliding_window_fa4_loop_split_both_orders(self) -> None:
        # Window 1024: seven interior tiles per query tile. Descending walks
        # [t, L] masked (the first tile of slot 0 is slot 1's diagonal: zero
        # P), [t-7, t) unmasked, [F, t-7) masked; ascending the reverse.
        q, k, v = (
            torch.randn(1, 2, 2048, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = self._sliding_window_reference(q, k, v, 1024)
        for kv_order in ("descending", "ascending"):
            with self.subTest(kv_order=kv_order):
                code, out = code_and_output(
                    cute_sliding_window_1024_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                    cute_flash_causal_loop_split=True,
                )
                self._assert_pruned_split_body(
                    code, descending=kv_order == "descending"
                )
                self.assertIn(
                    "flash_split_lo = cutlass.max(flash_kv_first, "
                    "flash_m_tile0 - cutlass.Int32(7))",
                    code,
                )
                self.assertIn("flash_split_hi = flash_m_tile1", code)
                self.assertIn(
                    "for flash_kv_tail_iter in cutlass.range("
                    "flash_split_lo - flash_kv_first, unroll=1)",
                    code,
                )
                self.assertIn("sliding_window_mask_t2r_chunk", code)
                self.assertEqual(
                    "fa4_disc_zero_store" in code, kv_order == "descending"
                )
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def _check_sliding_window_fa4_loop_split_partial_window(
        self, kernel: object, window: int, interior: int
    ) -> None:
        q, k, v = (
            torch.randn(1, 2, 768, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        expected = self._sliding_window_reference(q, k, v, window)
        for kv_order in ("descending", "ascending"):
            with self.subTest(window=window, kv_order=kv_order):
                code, out = code_and_output(
                    kernel,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                    cute_flash_causal_loop_split=True,
                )
                self._assert_pruned_split_body(
                    code, descending=kv_order == "descending"
                )
                self.assertIn(f"flash_m_tile0 - cutlass.Int32({interior}))", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_sliding_window_fa4_loop_split_one_interior_tile(
        self,
    ) -> None:
        # Window 300 has one interior tile.
        self._check_sliding_window_fa4_loop_split_partial_window(
            cute_sliding_window_300_attention, 300, 1
        )

    def test_flash_attention_sliding_window_fa4_loop_split_no_interior_tile(
        self,
    ) -> None:
        # Window 64 has no interior tile (every tile of the union is masked,
        # the interior segment runs zero iterations).
        self._check_sliding_window_fa4_loop_split_partial_window(
            cute_sliding_window_attention, 64, 0
        )

    def _check_prefix_lm_fa4_loop_split(
        self, kernel: object, prefix: int, prefix_tiles: int, seq: int
    ) -> None:
        # Prefix-LM has no low masked tiles (every tile below the diagonal or
        # inside the prefix is unmasked) and its high segment may be empty
        # (a pair inside the prefix), so the interior tests ``not first`` at
        # runtime in descending order.
        q, k, v = (
            torch.randn(1, 2, seq, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        row = torch.arange(seq, device=DEVICE)[:, None]
        col = torch.arange(seq, device=DEVICE)[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = scores.masked_fill(~((col < prefix) | (row >= col)), -torch.inf)
        expected = _attention_from_log2_scores(scores, v)
        for kv_order in ("descending", "ascending"):
            with self.subTest(prefix=prefix, kv_order=kv_order):
                code, out = code_and_output(
                    kernel,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                    cute_flash_causal_loop_split=True,
                )
                self._assert_pruned_split_body(
                    code, descending=kv_order == "descending"
                )
                self.assertIn(
                    "flash_split_hi = cutlass.min(flash_kv_last + cutlass.Int32(1),"
                    f" cutlass.max(flash_m_tile0, cutlass.Int32({prefix_tiles})))",
                    code,
                )
                self.assertNotIn("flash_kv_tail_iter", code)
                self.assertNotIn("fa4_disc_zero_store", code)
                if kv_order == "descending":
                    self.assertIn("if flash_kv != flash_kv_last:", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_prefix_lm_fa4_loop_split_whole_prefix_tile(
        self,
    ) -> None:
        # Prefix 200 ends inside tile 1, so one whole tile is prefix. (The
        # former 192-prefix case rendered the same kernel up to the constant
        # and is no longer run on its own.)
        self._check_prefix_lm_fa4_loop_split(cute_prefix_lm_200_attention, 200, 1, 1024)

    def test_flash_attention_prefix_lm_fa4_loop_split_no_whole_prefix_tile(
        self,
    ) -> None:
        # Prefix 64 ends inside tile 0: no tile is whole prefix.
        self._check_prefix_lm_fa4_loop_split(cute_prefix_lm_attention, 64, 0, 512)

    def test_flash_attention_pruned_split_masked_cadence(self) -> None:
        # With the split, the masked segments may run a distinct exp2 cadence
        # (``cute_flash_masked_e2e_schedule``); without it the knob
        # canonicalizes to ``inherit`` like the causal body.
        common = {
            "cute_flash_pipeline_family": "fa4",
            "cute_flash_e2e_schedule": "16/4",
            "cute_flash_masked_e2e_schedule": "8/2",
            "cute_flash_causal_kv_order": "descending",
        }
        split = resolve_flash_config(
            64,
            16,
            {**common, "cute_flash_causal_loop_split": True},
            is_causal=False,
            has_kv_tile_pruning=True,
        )
        self.assertTrue(split.causal_loop_split)
        self.assertEqual(split.masked_e2e_schedule, "8/2")
        self.assertEqual((split.masked_e2e_freq, split.masked_e2e_res), (8, 2))
        ascending = resolve_flash_config(
            64,
            16,
            {
                **common,
                "cute_flash_causal_loop_split": True,
                "cute_flash_causal_kv_order": "ascending",
            },
            is_causal=False,
            has_kv_tile_pruning=True,
        )
        self.assertTrue(ascending.causal_loop_split)
        self.assertEqual(ascending.causal_kv_order, "ascending")
        unsplit = resolve_flash_config(
            64,
            16,
            {**common, "cute_flash_causal_loop_split": False},
            is_causal=False,
            has_kv_tile_pruning=True,
        )
        self.assertEqual(unsplit.masked_e2e_schedule, "inherit")
        self.assertEqual((unsplit.masked_e2e_freq, unsplit.masked_e2e_res), (16, 4))
        # The dense ``kv_order`` knob is inert for interval plans.
        self.assertEqual(
            resolve_flash_config(
                64,
                16,
                {**common, "cute_flash_kv_order": "descending"},
                is_causal=False,
                has_kv_tile_pruning=True,
            ).kv_order,
            "ascending",
        )
        q, k, v = (
            torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_sliding_window_300_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            **common,
            cute_flash_causal_loop_split=True,
        )
        self._assert_pruned_split_body(code, descending=True)
        self.assertIn(", 8, 2, ", code)
        self.assertIn(", 16, 4, ", code)
        torch.testing.assert_close(
            out, self._sliding_window_reference(q, k, v, 300), atol=1e-2, rtol=1e-2
        )

    def test_flash_attention_pruned_split_hybrid_packet(self) -> None:
        # The hd64 hybrid packet runs its degree-1 polynomial exp2 on the
        # proven unmasked interior and degree-2 on the masked segments of the
        # pruned three-segment loop, in both I/O dtypes.
        hybrid = {
            "cute_flash_pipeline_family": "fa4",
            "cute_flash_exp2_packet": "hybrid_deg1_16x8",
            "cute_flash_e2e_schedule": "16/8",
            "cute_flash_masked_e2e_schedule": "16/8",
            "cute_flash_causal_kv_order": "descending",
            "cute_flash_causal_loop_split": True,
            "cute_flash_disc_pipe": 2,
            "cute_flash_split_p_arrive": True,
        }
        # The hybrid packet is a polynomial packet: the kernels opt into
        # fast_math to pin it.
        for kernel, dtype, window, prefix in (
            (
                _fast_math_variant(cute_sliding_window_1024_attention),
                torch.bfloat16,
                1024,
                None,
            ),
            (
                _fast_math_variant(cute_sliding_window_1024_attention),
                torch.float16,
                1024,
                None,
            ),
            (
                _fast_math_variant(cute_prefix_lm_200_attention),
                torch.bfloat16,
                None,
                200,
            ),
        ):
            torch.manual_seed(0)
            q, k, v = (
                torch.randn(1, 2, 2048, 64, dtype=dtype, device=DEVICE)
                for _ in range(3)
            )
            if window is not None:
                expected = self._sliding_window_reference(q, k, v, window)
            else:
                row = torch.arange(2048, device=DEVICE)[:, None]
                col = torch.arange(2048, device=DEVICE)[None, :]
                scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
                    math.log2(math.e) / math.sqrt(64)
                )
                scores = scores.masked_fill(
                    ~((col < prefix) | (row >= col)), -torch.inf
                )
                expected = _attention_from_log2_scores(scores, v)
            with self.subTest(kernel=kernel.name, dtype=dtype):
                code, out = code_and_output(
                    kernel, (q, k, v), block_sizes=[1, 128, 128], **hybrid
                )
                self._assert_pruned_split_body(code, descending=True)
                self.assertIn("degree1=True", code)
                self.assertIn("degree2=True", code)
                torch.testing.assert_close(out, expected, atol=0.05, rtol=0.02)

    def test_flash_pruned_split_offers_the_hybrid_packet(self) -> None:
        # The search surface of a window / prefix / row-bound plan with the
        # standard output carries the hd64 hybrid packet; the document-id
        # mask (no static interior) and ws_overlap-locked plans do not. The
        # resolver keeps the packet only with the descending split.
        key = _cute_flash.FLASH_EXP2_PACKET_KEY
        with patch.dict(os.environ, {}, clear=True):
            for dtype in (torch.bfloat16, torch.float16):
                pruned = _cute_flash.flash_autotune_fragments(
                    64,
                    16,
                    num_bh=8,
                    dtype=dtype,
                    has_kv_tile_pruning=True,
                    standard_causal_output=True,
                    fast_math=True,
                )[key]
                self.assertIn("hybrid_deg1_16x8", pruned.choices)
                self.assertIn("hybrid_deg1_16x8", pruned.search_choices or ())
                self.assertNotIn("deg2_16x6", pruned.choices)
                # The hybrid packet is a polynomial packet: without the
                # fast_math setting the pruned surface keeps the exact packets.
                gated = _cute_flash.flash_autotune_fragments(
                    64,
                    16,
                    num_bh=8,
                    dtype=dtype,
                    has_kv_tile_pruning=True,
                    standard_causal_output=True,
                )[key]
                self.assertNotIn("hybrid_deg1_16x8", gated.choices)
            document = _cute_flash.flash_autotune_fragments(
                64,
                16,
                num_bh=8,
                dtype=torch.bfloat16,
                has_kv_tile_pruning=True,
                fast_math=True,
            )[key]
            self.assertNotIn("hybrid_deg1_16x8", document.choices)
            locked = _cute_flash.flash_autotune_fragments(
                64,
                16,
                num_bh=8,
                dtype=torch.bfloat16,
                has_kv_tile_pruning=True,
                requires_ws_overlap=True,
                standard_causal_output=True,
                fast_math=True,
            )[key]
            self.assertNotIn("hybrid_deg1_16x8", locked.choices)
            request = {
                _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                key: "hybrid_deg1_16x8",
                _cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "descending",
                _cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            }
            common = {
                "dtype": torch.bfloat16,
                "has_kv_tile_pruning": True,
                "standard_causal_output": True,
                "fast_math": True,
            }
            resolved = resolve_flash_config(64, 16, request, **common)
            self.assertEqual(resolved.exp2_packet, "hybrid_deg1_16x8")
            self.assertEqual(resolved.e2e_schedule, "16/8")
            self.assertEqual(resolved.masked_e2e_schedule, "16/8")
            self.assertTrue(resolved.causal_loop_split)
            # The packet owns its structure (as for causal): a request without
            # the descending split canonicalizes to it.
            for override in (
                {_cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: False},
                {_cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "ascending"},
            ):
                canonical = resolve_flash_config(
                    64, 16, {**request, **override}, **common
                )
                self.assertEqual(canonical.exp2_packet, "hybrid_deg1_16x8")
                self.assertTrue(canonical.causal_loop_split)
                self.assertEqual(canonical.causal_kv_order, "descending")
            no_standard_output = resolve_flash_config(
                64,
                16,
                request,
                dtype=torch.bfloat16,
                has_kv_tile_pruning=True,
                fast_math=True,
            )
            self.assertEqual(no_standard_output.exp2_packet, "1x1")
            no_fast_math = resolve_flash_config(
                64, 16, request, **{**common, "fast_math": False}
            )
            self.assertEqual(no_fast_math.exp2_packet, "1x1")
            # The compound-packet canonicalization seeds the split structure.
            overrides = _cute_flash._flash_compound_exp2_packet_overrides(
                64,
                16,
                {key: "hybrid_deg1_16x8"},
                dtype=torch.bfloat16,
                is_causal=False,
                has_kv_tile_pruning=True,
                standard_causal_output=True,
                fast_math=True,
            )
            self.assertEqual(overrides[_cute_flash.FLASH_PIPELINE_FAMILY_KEY], "fa4")
            self.assertTrue(overrides[_cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY])
            for ineligible in (
                {"has_kv_tile_pruning": True, "fast_math": True},
                {
                    "has_kv_tile_pruning": True,
                    "standard_causal_output": True,
                    "fast_math": False,
                },
            ):
                self.assertEqual(
                    _cute_flash._flash_compound_exp2_packet_overrides(
                        64,
                        16,
                        {key: "hybrid_deg1_16x8"},
                        dtype=torch.bfloat16,
                        is_causal=False,
                        **ineligible,
                    ),
                    {},
                )

    def _run_row_kv_begin(
        self,
        kv_begin: torch.Tensor,
        *,
        persistent: bool,
        seq: int = 512,
        family: str = "ws_overlap",
        **config: object,
    ) -> tuple[str, torch.Tensor, torch.Tensor]:
        batch = kv_begin.size(0)
        q, k, v = (
            torch.randn(batch, 2, seq, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        kernel = cute_row_kv_begin_mask_attention
        # The HELION_CUTE_FLASH_* channel is captured once per binding, so the
        # flat-vs-persistent choice would follow whichever call bound these
        # shapes first in the process: bind under this call's setting, and
        # leave no binding behind for the callers that read the process
        # environment.
        kernel.reset()
        try:
            with patch.dict(
                os.environ,
                {"HELION_CUTE_FLASH_PERSISTENT": "1" if persistent else "0"},
                clear=False,
            ):
                code, out = code_and_output(
                    kernel,
                    (q, k, v, kv_begin),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family=family,
                    **config,
                )
        finally:
            kernel.reset()
        self.assertTrue(_flash_fired(code))
        return code, out, _row_kv_begin_reference(q, k, v, kv_begin)

    def _assert_row_kv_begin_fa4_pair_body(self, code: str) -> None:
        # Both resident query tiles compute their own range prelude (warp
        # min/max of the row bounds), the union is the pair's KV interval,
        # each softmax warpgroup hoists its thread's row bound once per work
        # item, and empty rows get a zero normalizer.
        self._assert_pruned_fa4_pair_body(code)
        for stage in ("0", "1"):
            self.assertIn(f"flash_rkb_lo{stage}, flash_rkb_hi{stage} = ", code)
            self.assertIn(f"flash_m_tile{stage} * cutlass.Int32(128))", code)
            self.assertIn(f"flash_rkb_interior_kv{stage} = ", code)
            self.assertIn(
                f"flash_rkb_row_lb{stage} = _helion_flash_rt.row_kv_begin_row_bound(",
                code,
            )
            self.assertIn(
                "row_kv_begin_mask_t2r_chunk(flash_disc_frg, "
                f"tLDcS[None, flash_ci, None, None], flash_rkb_row_lb{stage}, "
                f"flash_m_tile{stage}, flash_kv, flash_ci)",
                code,
            )
        self.assertIn("rcp_approx_ftz_or_zero", code)
        self.assertEqual(
            code.count("row_kv_begin_row_sum(flash_row_sum, flash_row_max)"), 2
        )
        self.assertNotIn("flash_rkb_interior_kv)", code)

    def _assert_row_kv_begin_row_classes(self, code: str) -> None:
        # The low masked segment classifies each tile per warp: a tile some
        # rows see whole and the others not at all runs the dense passes
        # with the hidden rows folded out; a tile where some row's bound
        # falls inside keeps the per-element mask and its store-back.
        for stage in ("0", "1"):
            self.assertIn(
                f"flash_row_live = flash_rkb_row_lb{stage} <= flash_tile_start", code
            )
            self.assertIn(
                "flash_warp_partial = cute.arch.vote_ballot_sync("
                f"(flash_rkb_row_lb{stage} > flash_tile_start) & "
                f"(flash_rkb_row_lb{stage} < flash_tile_start + cutlass.Int32(128))) != 0",
                code,
            )
        self.assertEqual(code.count("            if flash_warp_partial:"), 4)
        self.assertEqual(code.count("_helion_flash_rt.fa4_disc_rowmax_live_rows("), 2)
        self.assertEqual(
            code.count(
                "flash_minus_max_scale_rows = _helion_flash_rt.row_minus_max_scale("
                "flash_minus_max_scale, flash_row_live)"
            ),
            2,
        )
        self.assertEqual(code.count("flash_minus_max_scale_rows, "), 2)

    def test_flash_attention_row_kv_begin_fa4_pair_both_orders(self) -> None:
        # Document boundaries inside query and KV tiles, two batch rows with
        # different layouts: the pair's slots have different first / interior
        # tiles and the union covers both; slot 0 sees slot 1's diagonal tile
        # fully masked.
        kv_begin = _document_kv_begin([[100, 200, 212], [250, 262]], DEVICE)
        for kv_order in ("ascending", "descending"):
            with self.subTest(kv_order=kv_order):
                code, out, expected = self._run_row_kv_begin(
                    kv_begin,
                    persistent=False,
                    family="fa4",
                    cute_flash_causal_kv_order=kv_order,
                )
                self._assert_row_kv_begin_fa4_pair_body(code)
                self.assertIn(
                    "if (flash_kv < flash_rkb_interior_kv0) | (flash_kv >= flash_m_tile0):",
                    code,
                )
                self.assertNotIn("flash_split_lo", code)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_fa4_loop_split(self) -> None:
        # The three-segment loop with runtime phase bounds: [first, interior)
        # per-row masked, [interior, diagonal) unmasked, the diagonal and the
        # other slot's tiles masked; non-monotone bounds and rows with no
        # visible key included.
        rows = torch.arange(1024, device=DEVICE)
        wide = torch.clamp(rows - 300, min=0)
        narrow = torch.clamp(rows - 17, min=0)
        kv_begin = torch.where(rows % 2 == 0, wide, narrow)
        kv_begin = torch.where(rows % 97 == 0, torch.zeros_like(rows), kv_begin)
        kv_begin = torch.where(rows % 131 == 5, rows + 1, kv_begin)
        kv_begin = torch.stack([kv_begin, kv_begin.flip(0).clamp(max=rows + 1)])
        kv_begin = kv_begin.to(torch.int32).contiguous()
        documents = _document_kv_begin([[100, 300, 212, 412], [512, 250, 262]], DEVICE)
        for table in (kv_begin, documents):
            for kv_order in ("descending", "ascending"):
                with self.subTest(kv_order=kv_order, rows=int(table.size(1))):
                    code, out, expected = self._run_row_kv_begin(
                        table,
                        persistent=False,
                        seq=int(table.size(1)),
                        family="fa4",
                        cute_flash_causal_kv_order=kv_order,
                        cute_flash_causal_loop_split=True,
                    )
                    self._assert_row_kv_begin_fa4_pair_body(code)
                    self._assert_pruned_split_body(
                        code, descending=kv_order == "descending"
                    )
                    self._assert_row_kv_begin_row_classes(code)
                    self.assertIn(
                        "flash_split_lo = cutlass.max(flash_kv_first, "
                        "cutlass.min(flash_rkb_interior_kv0, flash_m_tile0))",
                        code,
                    )
                    self.assertFalse(bool(torch.isnan(out).any()))
                    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_fa4_hybrid_packet(self) -> None:
        kv_begin = _document_kv_begin([[300, 100, 212, 412]], DEVICE)
        batch = kv_begin.size(0)
        q, k, v = (
            torch.randn(batch, 2, 1024, 64, dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            _fast_math_variant(cute_row_kv_begin_mask_attention),
            (q, k, v, kv_begin),
            block_sizes=[1, 128, 128],
            cute_flash_pipeline_family="fa4",
            cute_flash_exp2_packet="hybrid_deg1_16x8",
            cute_flash_causal_kv_order="descending",
            cute_flash_causal_loop_split=True,
        )
        self._assert_row_kv_begin_fa4_pair_body(code)
        self._assert_pruned_split_body(code, descending=True)
        self.assertIn("degree1=True", code)
        self.assertIn("degree2=True", code)
        torch.testing.assert_close(
            out, _row_kv_begin_reference(q, k, v, kv_begin), atol=0.05, rtol=0.02
        )

    def _check_row_kv_begin_empty_rows(self, packet: str, split: bool) -> None:
        # Rows whose bound lies past the row see no key. Under the polynomial
        # exp2 packets a masked lane's probability is a subnormal (the
        # degree-2 constant term shifted down 127 binades), not 0, so an empty
        # row's sum alone cannot be tested against 0 and rcp.approx.ftz of the
        # subnormal sum is inf (NaN output): the softmax warpgroup publishes
        # exactly 0 for a row whose max is still -inf. Odd rows of batch 0 and
        # the whole query tiles 2 and 7 of batch 1 are empty; their output rows
        # are exactly 0 (no NaN) with the given packet in both I/O dtypes.
        rows = torch.arange(1024, device=DEVICE)
        alternating = torch.where(rows % 2 == 0, rows - 5, rows + 1).clamp(min=0)
        tiles = torch.where(
            (rows // 128 == 2) | (rows // 128 == 7),
            rows + 1,
            torch.clamp(rows - 300, min=0),
        )
        kv_begin = torch.stack([alternating, tiles]).to(torch.int32).contiguous()
        empty = (kv_begin > rows)[:, None, :].expand(2, 2, 1024)
        self.assertEqual(int(empty[:, 0].sum()), 512 + 256)
        for dtype in (torch.bfloat16, torch.float16):
            torch.manual_seed(0)
            q, k, v = (
                torch.randn(2, 2, 1024, 64, dtype=dtype, device=DEVICE)
                for _ in range(3)
            )
            with self.subTest(packet=packet, dtype=dtype):
                code, out = code_and_output(
                    _fast_math_variant(cute_row_kv_begin_mask_attention)
                    if packet == "hybrid_deg1_16x8"
                    else cute_row_kv_begin_mask_attention,
                    (q, k, v, kv_begin),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_exp2_packet=packet,
                    cute_flash_causal_kv_order="descending",
                    cute_flash_causal_loop_split=split,
                )
                self._assert_row_kv_begin_fa4_pair_body(code)
                if packet == "hybrid_deg1_16x8":
                    self.assertIn("degree2=True", code)
                self.assertFalse(bool(torch.isnan(out).any()))
                self.assertEqual(float(out[empty].abs().max()), 0.0)
                torch.testing.assert_close(
                    out,
                    _row_kv_begin_reference(q, k, v, kv_begin),
                    atol=0.05,
                    rtol=0.02,
                )

    def test_flash_attention_row_kv_begin_empty_rows_plain_packet(self) -> None:
        self._check_row_kv_begin_empty_rows("1x1", False)

    def test_flash_attention_row_kv_begin_empty_rows_split_packet(self) -> None:
        self._check_row_kv_begin_empty_rows("8x2", True)

    def test_flash_attention_row_kv_begin_empty_rows_hybrid_packet(self) -> None:
        self._check_row_kv_begin_empty_rows("hybrid_deg1_16x8", True)

    def test_flash_attention_row_kv_begin_defaults_to_fa4(self) -> None:
        # The per-row bound is an interval kind: it is no longer locked to
        # ws_overlap, so an even KV tile count resolves to the fa4 pair body
        # by default and the ws_overlap body stays selectable.
        kv_begin = _document_kv_begin([[100, 200, 212]], DEVICE)
        q, k, v = (
            torch.randn(1, 2, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_row_kv_begin_mask_attention,
            (q, k, v, kv_begin),
            block_sizes=[1, 128, 128],
        )
        self._assert_row_kv_begin_fa4_pair_body(code)
        torch.testing.assert_close(
            out, _row_kv_begin_reference(q, k, v, kv_begin), atol=1e-2, rtol=1e-2
        )

    def test_flash_attention_row_kv_begin_document_boundaries(self) -> None:
        # Document boundaries inside a Q tile and inside a KV tile (100 and
        # 300 in batch 0, 250 in batch 1), so the first/interior/diagonal
        # phases all differ per query tile.
        kv_begin = _document_kv_begin([[100, 200, 212], [250, 262]], DEVICE)
        code, out, expected = self._run_row_kv_begin(kv_begin, persistent=True)
        self.assertIn("row_kv_begin_bounds_warp", code)
        self.assertIn("row_kv_begin_row_bound", code)
        self.assertIn("row_kv_begin_mask_t2r", code)
        self.assertIn("flash_rkb_interior_kv", code)
        self.assertNotIn("document_mask_t2r", code)
        self.assertNotIn("_document_tile_bits_warp", code)
        self.assertIn("while flash_tile_id < _flash_total_tiles", code)
        self.assertIn("flash_active_count", code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_non_monotone_bounds(self) -> None:
        # The per-row bound need not be sorted: alternate a wide and a narrow
        # window per row (and a few rows that see everything), including rows
        # whose bound sits in an earlier KV tile than their neighbours'.
        rows = torch.arange(512, device=DEVICE)
        wide = torch.clamp(rows - 300, min=0)
        narrow = torch.clamp(rows - 17, min=0)
        kv_begin = torch.where(rows % 2 == 0, wide, narrow)
        kv_begin = torch.where(rows % 97 == 0, torch.zeros_like(rows), kv_begin)
        kv_begin = torch.stack([kv_begin, kv_begin.flip(0).clamp(max=rows)])
        kv_begin = kv_begin.to(torch.int32).contiguous()
        self.assertTrue(bool((kv_begin <= rows).all()))
        code, out, expected = self._run_row_kv_begin(kv_begin, persistent=True)
        self.assertIn("row_kv_begin_mask_t2r", code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_diagonal_and_empty_rows(self) -> None:
        # Even rows keep only their own key (bound == row): the output is that
        # row of V.  Odd rows have bound == row + 1: no visible key, so the
        # output is 0 like FlexAttention / FA4 instead of ``0 * inf``.
        rows = torch.arange(512, device=DEVICE)
        kv_begin = torch.where(rows % 2 == 0, rows, rows + 1)
        kv_begin = kv_begin[None].expand(1, 512).to(torch.int32).contiguous()
        code, out, expected = self._run_row_kv_begin(kv_begin, persistent=True)
        self.assertIn("flash_row_sum == cutlass.Float32(0.0)", code)
        self.assertFalse(bool(torch.isnan(out).any()))
        self.assertEqual(float(out[:, :, 1::2].abs().max()), 0.0)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        code, out, expected = self._run_row_kv_begin(
            kv_begin, persistent=False, family="fa4"
        )
        self._assert_row_kv_begin_fa4_pair_body(code)
        self.assertFalse(bool(torch.isnan(out).any()))
        self.assertEqual(float(out[:, :, 1::2].abs().max()), 0.0)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_flat_grid(self) -> None:
        kv_begin = _document_kv_begin([[100, 200, 212], [250, 262]], DEVICE)
        code, out, expected = self._run_row_kv_begin(kv_begin, persistent=False)
        self.assertNotIn("while flash_tile_id < _flash_total_tiles", code)
        self.assertIn("row_kv_begin_bounds_warp", code)
        self.assertIn("row_kv_begin_mask_t2r", code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def _check_row_kv_begin_single_warpgroup(
        self,
        seq: int,
        dtype: torch.dtype,
        documents: list[int],
        **config: object,
    ) -> None:
        # The single-warpgroup body runs no range prelude and walks every KV
        # tile, the ones above the diagonal included: each thread loads its
        # row's bound once and every tile takes the row's exact range mask.
        # Batch row 0 holds documents (bound 0, then bounds inside a tile).
        # In row 1 the even rows keep their own key alone (bound == row) and
        # the odd rows no key (bound == row + 1).  Row 2 has unsorted bounds:
        # a wide and a narrow window by turns and a few rows that see every
        # causal key.
        rows = torch.arange(seq, device=DEVICE)
        unsorted = torch.where(
            rows % 2 == 0, (rows - seq // 3).clamp(min=0), (rows - 17).clamp(min=0)
        )
        unsorted = torch.where(rows % 31 == 0, torch.zeros_like(rows), unsorted)
        kv_begin = torch.stack(
            [
                _document_kv_begin([documents], DEVICE)[0].to(rows.dtype),
                torch.where(rows % 2 == 0, rows, rows + 1),
                unsorted,
            ]
        )
        kv_begin = kv_begin.to(torch.int32).contiguous()
        torch.manual_seed(0)
        q, k, v = (
            torch.randn(3, 2, seq, 64, dtype=dtype, device=DEVICE) for _ in range(3)
        )
        code, out = code_and_output(
            cute_row_kv_begin_mask_attention,
            (q, k, v, kv_begin),
            block_sizes=[1, 128, 128],
            **config,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("'s_stage': 1", code)
        self.assertIn(
            "flash_rkb_row_lb = _helion_flash_rt.row_kv_begin_row_bound(", code
        )
        self.assertIn(
            "_helion_flash_rt.row_kv_begin_mask_t2r("
            "tLDrS, tLDcS, flash_rkb_row_lb, flash_m_tile, flash_kv)",
            code,
        )
        self.assertNotIn("flash_rkb_interior_kv", code)
        result = out.float()
        self.assertFalse(bool(torch.isnan(result).any()))
        # The odd rows of batch row 1 see no key: a 0 output row.
        self.assertEqual(float(result[1, :, 1::2].abs().max()), 0.0)
        tol = 3e-2 if dtype is torch.bfloat16 else 1e-2
        torch.testing.assert_close(
            result,
            _row_kv_begin_reference(q.float(), k.float(), v.float(), kv_begin),
            atol=tol,
            rtol=tol,
        )

    def test_flash_attention_row_kv_begin_single_warpgroup_one_kv_tile(self) -> None:
        # One KV tile resolves to the single-warpgroup body, whose score
        # transform read the range prelude's interior bound and the softmax
        # prelude's row bound without either being emitted: the kernel did
        # not compile.
        self._check_row_kv_begin_single_warpgroup(128, torch.bfloat16, [40, 60, 28])

    def test_flash_attention_row_kv_begin_single_warpgroup_three_kv_tiles(
        self,
    ) -> None:
        # The body pinned at three tiles, with a two-slot K/V ring so both of
        # its KV loops run: query tiles 0 and 1 walk tiles above their
        # diagonal, and the rows of the last document see no key of the
        # first two tiles.  A row whose leading KV tiles hold none of its
        # keys gets the masked softmax of the keys it sees, which is what the
        # reference computes: row 128 of batch row 1 (bound 128) sees key 128
        # alone and gets V[128].  The kernel's statements, started from
        # m = -inf, compute -inf - -inf for that row on KV tile 0 and leave
        # it NaN (the kind's comment in attention_plan.py).
        self._check_row_kv_begin_single_warpgroup(
            384,
            torch.float16,
            [100, 200, 84],
            cute_flash_pipeline_family="ws_overlap",
            cute_flash_s_stage=1,
            cute_flash_kv_stage=2,
        )

    def test_flash_attention_row_kv_begin_int32_max_sentinel_rows(self) -> None:
        # ``INT32_MAX`` marks a row without keys (FA4 varlen's convention for
        # padding rows). The range prelude clamps the bound to the query tile
        # before ``(max + 127) // 128``, so the sentinel cannot overflow into
        # a negative interior tile that would leave boundary tiles unmasked;
        # sentinel rows produce exactly 0 and the others match the reference.
        rows = torch.arange(512, device=DEVICE)
        sentinel = rows % 3 == 0
        kv_begin = torch.where(
            sentinel, torch.full_like(rows, 2**31 - 1), (rows - 40).clamp(min=0)
        )
        kv_begin = kv_begin[None].expand(1, 512).to(torch.int32).contiguous()
        # Both bodies read the table through the clamped helper: the ws_overlap
        # body's single prelude and the fa4 pair body's per-slot preludes.
        for family in ("ws_overlap", "fa4"):
            with self.subTest(family=family):
                code, out, expected = self._run_row_kv_begin(
                    kv_begin, persistent=False, family=family
                )
                self.assertIn("row_kv_begin_bounds_warp", code)
                if family == "fa4":
                    self._assert_row_kv_begin_fa4_pair_body(code)
                self.assertFalse(bool(torch.isnan(out).any()))
                self.assertEqual(float(out[:, :, sentinel].abs().max()), 0.0)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_int64_table_is_exact(self) -> None:
        # int64 tables are read exactly: entries are clamped to the query
        # tile in Int64 before narrowing, so a value past int32 (an empty
        # row) and a negative one (every causal key) both mask correctly.
        rows = torch.arange(512, device=DEVICE, dtype=torch.int64)
        kv_begin = (rows - 70).clamp(min=0)
        kv_begin = torch.where(rows % 5 == 0, torch.full_like(rows, 2**40), kv_begin)
        kv_begin = torch.where(rows % 7 == 0, torch.full_like(rows, -3), kv_begin)
        kv_begin = kv_begin[None].expand(1, 512).contiguous()
        self.assertEqual(kv_begin.dtype, torch.int64)
        empty = (rows % 5 == 0) & (rows % 7 != 0)
        for family in ("ws_overlap", "fa4"):
            with self.subTest(family=family):
                code, out, expected = self._run_row_kv_begin(
                    kv_begin, persistent=True, family=family
                )
                self.assertIn("row_kv_begin_mask_t2r", code)
                if family == "fa4":
                    self._assert_row_kv_begin_fa4_pair_body(code)
                self.assertFalse(bool(torch.isnan(out).any()))
                self.assertEqual(float(out[:, :, empty].abs().max()), 0.0)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_declines_chained_causal_mask(self) -> None:
        # Two ``torch.where`` calls (causal, then the lower bound) detect as
        # two mask modifiers. ROW_KV_BEGIN folds the causal conjunct and owns
        # the KV range, so the plan declines the fused lowering (the generic
        # body renders) instead of emitting its boundary mask without the
        # range prelude.
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        kv_begin = _document_kv_begin([[100, 156]], DEVICE)
        bound = cute_row_kv_begin_chained_mask_attention.bind((q, k, v, kv_begin))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))
        self.assertNotIn("flash_rkb_", code)

    def test_flash_attention_row_kv_begin_declines_floordiv_mismatch(self) -> None:
        q, k, v = (
            torch.randn(2, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        kv_begin = _document_kv_begin([[128, 128]] * 4, DEVICE)
        bound = cute_row_kv_begin_mask_attention.bind((q, k, v, kv_begin))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def _assert_row_kv_begin_segment_body(
        self, code: str, *, epi_tma: bool = False, kv_group: int = 1
    ) -> None:
        # The segment tiling: every role loops over the host work table's
        # items (strided by the global pair count), decodes
        # the segment-relative pair, loads Q/K/V at the segment's row offset
        # and stores only the rows inside the segment (whole tiles through
        # the TMA store when ``epi_tma``, ragged tiles through the row-guarded
        # vector store); a masked item (a batch row whose table is not a
        # segmentation) runs the global range prelude and per-row mask.
        self._assert_row_kv_begin_fa4_pair_body(code)
        self.assertIn("_flash_mRkbWork", code)
        self.assertEqual(code.count("while flash_item < flash_item_count:"), 7)
        self.assertIn(
            "flash_rkb_masked = flash_rkb_pair_code & cutlass.Int32(1) != 0", code
        )
        self.assertIn(
            "flash_mQ_cur = cute.domain_offset((flash_seg_start, 0), "
            "_flash_mQt[None, None, flash_bh])",
            code,
        )
        kv_bh = "flash_bh" if kv_group == 1 else f"flash_bh // {kv_group}"
        self.assertIn(
            "flash_mK_cur = cute.domain_offset((flash_seg_start, 0), "
            f"_flash_mKt[None, None, {kv_bh}])",
            code,
        )
        self.assertIn(
            "flash_mV_cur = cute.domain_offset((0, flash_seg_start), "
            f"_flash_mVt[None, None, {kv_bh}])",
            code,
        )
        if epi_tma:
            self.assertIn(
                "flash_mO_tma_cur = cute.domain_offset((flash_seg_start, 0), "
                "_flash_mOt[None, None, flash_bh])",
                code,
            )
            self.assertIn(
                "flash_mO_stg_cur = cute.domain_offset((flash_seg_start, 0), "
                "_flash_mO[None, None, flash_bh])",
                code,
            )
            self.assertIn("if flash_live_rows0 == cutlass.Int32(128):", code)
            self.assertIn(
                "cute.copy(_flash_tma_o, tOsO_tma[None, 1], tOgO_tma[None, 1])", code
            )
            self.assertNotIn("tOgO_tma_mma", code)
        else:
            self.assertIn(
                "flash_mO_cur = cute.domain_offset((flash_seg_start, 0), "
                "_flash_mOt[None, None, flash_bh])",
                code,
            )
            self.assertNotIn("_flash_tma_o", code)
        self.assertEqual(code.count("fa4_store_o_smem_to_gmem_rows("), 2)
        self.assertIn("tOcO_epi, flash_live_rows1, ", code)
        self.assertEqual(code.count("if flash_rkb_masked:"), 7)
        self.assertIn("flash_rkb_row_lb0 = cutlass.Int32(0)", code)
        # A ragged pair whose second slot is past the segment end drops that
        # slot's diagonal tile; slot 0 zeroes only slot 1's diagonal.
        self.assertIn(
            "flash_rkb_last_kv1 = flash_m_tile0 + (flash_live_rows0 + flash_live_rows1 "
            "+ cutlass.Int32(127)) // cutlass.Int32(128) - cutlass.Int32(1)",
            code,
        )
        self.assertNotIn("flash_lpt_group", code)
        self.assertIn("_helion_flash_row_bound_work_table(", code)

    def _check_row_kv_begin_segment_tiling(
        self, kv_order: str, loop_split: bool, epi_tma: bool
    ) -> None:
        # Documents of every awkward length: shorter than 128 and than 256
        # rows, straddling 128-row and 256-row boundaries, starting at
        # unaligned rows, a batch row that is one document.
        documents = _document_kv_begin(
            [[100, 300, 212, 412], [512, 250, 262], [1024], [40, 90, 130, 764]],
            DEVICE,
        )
        code, out, expected = self._run_row_kv_begin(
            documents,
            persistent=False,
            seq=1024,
            family="fa4",
            cute_flash_row_bound_tiling="segment",
            cute_flash_causal_kv_order=kv_order,
            cute_flash_causal_loop_split=loop_split,
            cute_flash_epi_tma=epi_tma,
            cute_flash_epi_stg=not epi_tma,
        )
        self._assert_row_kv_begin_segment_body(code, epi_tma=epi_tma)
        if loop_split:
            self._assert_pruned_split_body(code, descending=kv_order == "descending")
            self._assert_row_kv_begin_row_classes(code)
            # Descending: slot 0 zeroes only slot 1's diagonal tile.
            self.assertEqual(
                "if flash_kv != flash_m_tile1:" in code,
                kv_order == "descending",
            )
        else:
            self.assertIn(
                "if (flash_kv < flash_rkb_interior_kv0) | (flash_kv >= flash_m_tile0):",
                code,
            )
        self.assertFalse(bool(torch.isnan(out).any()))
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_segment_tiling_descending_matches_reference(
        self,
    ) -> None:
        # The descending order with and without the proven three-segment
        # split, each on one of the two epilogues.
        for loop_split, epi_tma in ((True, True), (False, False)):
            with self.subTest(loop_split=loop_split, epi_tma=epi_tma):
                self._check_row_kv_begin_segment_tiling(
                    "descending", loop_split, epi_tma
                )

    def test_flash_attention_row_kv_begin_segment_tiling_ascending_matches_reference(
        self,
    ) -> None:
        # The ascending order with and without the split, on the epilogues
        # the descending cases do not pair them with.
        for loop_split, epi_tma in ((True, False), (False, True)):
            with self.subTest(loop_split=loop_split, epi_tma=epi_tma):
                self._check_row_kv_begin_segment_tiling(
                    "ascending", loop_split, epi_tma
                )

    def test_flash_attention_row_kv_begin_segment_tiling_bitwise_on_aligned_docs(
        self,
    ) -> None:
        # With 128-aligned document starts both tilings walk the same KV
        # tiles in the same order with the same masks (the global path's low
        # masked segment is empty and the diagonal's lower bound never
        # bites), so with the same staged epilogue the outputs are bitwise
        # equal; the second batch row is not a segmentation and runs the
        # global masked body under both tilings. The two softmax slots'
        # exp2-emulation offsets are pinned equal: a 128-row document is the
        # global pair's second slot but the segment pair's first, and the
        # default offsets (``e2e_offset`` 2, ``e2e_offset0`` 0) round its
        # probabilities differently (1 ulp) in the two slots.
        documents = _document_kv_begin([[384, 128, 256, 256], [640, 384]], DEVICE)
        rows = torch.arange(1024, device=DEVICE)
        arbitrary = torch.where(rows % 2 == 0, rows - 300, rows - 17).clamp(min=0)
        table = torch.stack([documents[0], arbitrary.to(torch.int32)]).contiguous()
        self.assertEqual(
            flash_document.row_bound_segmentation(table).tolist(), [True, False]
        )
        torch.manual_seed(0)
        q, k, v = (
            torch.randn(2, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        outputs = {}
        for tiling in ("global", "segment"):
            code, out = code_and_output(
                cute_row_kv_begin_mask_attention,
                (q, k, v, table),
                block_sizes=[1, 128, 128],
                cute_flash_pipeline_family="fa4",
                cute_flash_epi_tma=False,
                cute_flash_epi_stg=True,
                cute_flash_causal_kv_order="descending",
                cute_flash_causal_loop_split=True,
                cute_flash_e2e_offset=0,
                cute_flash_e2e_offset0=0,
                cute_flash_row_bound_tiling=tiling,
            )
            self.assertEqual("_flash_mRkbWork" in code, tiling == "segment")
            outputs[tiling] = out
            torch.testing.assert_close(
                out, _row_kv_begin_reference(q, k, v, table), atol=1e-2, rtol=1e-2
            )
        self.assertTrue(torch.equal(outputs["global"], outputs["segment"]))

    def test_flash_attention_row_kv_begin_segment_tiling_arbitrary_bounds(
        self,
    ) -> None:
        # Tables that are not segmentations keep the global grid as masked
        # items: alternating wide / narrow windows, rows without keys (bound
        # past the row, an INT32_MAX sentinel), an int64 table with negative
        # and past-int32 entries, and a mixed batch (one document row, one
        # arbitrary row). Every case is exact; empty rows are exactly 0.
        rows = torch.arange(1024, device=DEVICE)
        wide = torch.clamp(rows - 300, min=0)
        narrow = torch.clamp(rows - 17, min=0)
        alternating = torch.where(rows % 2 == 0, wide, narrow)
        alternating = torch.where(rows % 97 == 0, torch.zeros_like(rows), alternating)
        alternating = torch.where(rows % 131 == 5, rows + 1, alternating)
        sentinel = torch.where(
            rows % 3 == 0, torch.full_like(rows, 2**31 - 1), (rows - 40).clamp(min=0)
        )
        int64 = (rows - 70).clamp(min=0)
        int64 = torch.where(rows % 5 == 0, torch.full_like(rows, 2**40), int64)
        int64 = torch.where(rows % 7 == 0, torch.full_like(rows, -3), int64)
        documents = _document_kv_begin([[100, 300, 212, 412]], DEVICE)[0]
        tables = (
            torch.stack([alternating, sentinel]).to(torch.int32).contiguous(),
            torch.stack([documents.long(), int64]).contiguous(),
            torch.stack([int64, documents.long()]).contiguous(),
        )
        for table in tables:
            with self.subTest(
                dtype=table.dtype,
                valid=flash_document.row_bound_segmentation(table).tolist(),
            ):
                code, out, expected = self._run_row_kv_begin(
                    table,
                    persistent=False,
                    seq=1024,
                    family="fa4",
                    cute_flash_row_bound_tiling="segment",
                    cute_flash_causal_kv_order="descending",
                    cute_flash_causal_loop_split=True,
                )
                self._assert_row_kv_begin_segment_body(code)
                empty = (table.to(torch.int64) > rows)[:, None, :, None].expand_as(out)
                self.assertFalse(bool(torch.isnan(out).any()))
                if bool(empty.any()):
                    self.assertEqual(float(out[empty].abs().max()), 0.0)
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_segment_tiling_gqa_matches_sdpa(
        self,
    ) -> None:
        # Grouped-query K/V under the segment tiling: the per-item offset
        # K/V views index the shared head (``flash_bh // group``) while the
        # bound table row is the batch entry (``flash_bh // heads``), over
        # documents shorter than 128 and than 256 rows, straddling pairs
        # and a ragged tail, with both KV orders and both epilogues.
        documents = _document_kv_begin(
            [[100, 300, 212, 412], [40, 90, 130, 764]], DEVICE
        )
        torch.manual_seed(0)
        q = torch.randn(2, 4, 1024, 64, dtype=torch.float16, device=DEVICE)
        k, v = (
            torch.randn(2, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(2)
        )
        rows = torch.arange(1024, device=DEVICE)
        keep = (rows[None, None, :] >= documents[:, :, None]) & (
            rows[:, None] >= rows[None, :]
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=keep[:, None], enable_gqa=True
        )
        for kv_order, epi_tma in (("descending", True), ("ascending", False)):
            with self.subTest(kv_order=kv_order, epi_tma=epi_tma):
                code, out = code_and_output(
                    cute_row_kv_begin_gqa_mask_attention,
                    (q, k, v, documents),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_row_bound_tiling="segment",
                    cute_flash_causal_kv_order=kv_order,
                    cute_flash_causal_loop_split=True,
                    cute_flash_epi_tma=epi_tma,
                    cute_flash_epi_stg=not epi_tma,
                )
                self._assert_row_kv_begin_segment_body(
                    code, epi_tma=epi_tma, kv_group=2
                )
                self.assertFalse(bool(torch.isnan(out).any()))
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_segment_tiling_lse_matches_reference(
        self,
    ) -> None:
        # The LSE row of a segment item is stored at the segment's offset
        # row behind the live-row guard (a ragged last pair's dead rows
        # store nothing); every row of a segmentation sees its diagonal, so
        # no row is empty.
        documents = _document_kv_begin(
            [[100, 300, 212, 412], [40, 90, 130, 764]], DEVICE
        )
        torch.manual_seed(0)
        q, k, v = (
            torch.randn(2, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        rows = torch.arange(1024, device=DEVICE)
        keep = (rows[None, None, :] >= documents[:, :, None]) & (
            rows[:, None] >= rows[None, :]
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        expected_lse = torch.logsumexp(
            scores.masked_fill(~keep[:, None], -torch.inf), dim=-1
        ) * math.log2(math.e)
        expected = _row_kv_begin_reference(q, k, v, documents)
        for kv_order, epi_tma in (("descending", True), ("ascending", False)):
            with self.subTest(kv_order=kv_order, epi_tma=epi_tma):
                code, (out, lse) = code_and_output(
                    cute_row_kv_begin_mask_attention_with_lse,
                    (q, k, v, documents),
                    block_sizes=[1, 128, 128],
                    cute_flash_pipeline_family="fa4",
                    cute_flash_row_bound_tiling="segment",
                    cute_flash_causal_kv_order=kv_order,
                    cute_flash_causal_loop_split=True,
                    cute_flash_epi_tma=epi_tma,
                    cute_flash_epi_stg=not epi_tma,
                )
                self._assert_row_kv_begin_segment_body(code, epi_tma=epi_tma)
                self.assertIn("_flash_mLSE", code)
                for stage in ("0", "1"):
                    self.assertIn(
                        f"if flash_local_tidx < flash_live_rows{stage}:", code
                    )
                self.assertFalse(bool(torch.isnan(lse).any()))
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_row_kv_begin_segment_tiling_odd_tile_count(self) -> None:
        # A sequence that is not a multiple of 256 has no fa4 pair body (an
        # explicit fa4 request is illegal there); the knob is inert on the
        # ws_overlap body, which renders exactly.
        kv_begin = _document_kv_begin([[100, 156, 128]], DEVICE)
        code, out, expected = self._run_row_kv_begin(
            kv_begin,
            persistent=False,
            seq=384,
            family="ws_overlap",
            cute_flash_row_bound_tiling="segment",
        )
        self.assertNotIn("_flash_mRkbWork", code)
        self.assertIn("row_kv_begin_mask_t2r", code)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_row_kv_begin_segment_tiling_resolves(self) -> None:
        # The knob owns its epilogue (the row-guarded vector store) and the
        # launch order; it canonicalizes to ``global`` for every other kind
        # and is searched only for the per-row lower bound on the fa4 body.
        key = _cute_flash.FLASH_ROW_BOUND_TILING_KEY
        common = {
            "dtype": torch.bfloat16,
            "has_kv_tile_pruning": True,
            "standard_causal_output": True,
            "score_modifier_kinds": (_cute_flash.ROW_KV_BEGIN_MASK_KIND,),
            "num_bh": 16,
        }
        resolved = resolve_flash_config(
            64,
            64,
            {
                _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                key: "segment",
                _cute_flash.FLASH_EPI_TMA_KEY: True,
                _cute_flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY: 16,
            },
            **common,
        )
        self.assertEqual(resolved.row_bound_tiling, "segment")
        # The staged TMA epilogue stays (whole tiles by TMA, ragged tiles by
        # the row-guarded vector store); the launch order comes from the table.
        self.assertTrue(resolved.epi_tma)
        self.assertFalse(resolved.epi_stg)
        self.assertEqual(resolved.causal_lpt_swizzle, 0)
        self.assertFalse(resolved.persistent)
        # Without a staged epilogue the row-guarded vector store is required.
        unstaged = resolve_flash_config(
            64,
            64,
            {key: "segment", _cute_flash.FLASH_EPI_TMA_KEY: False},
            **common,
        )
        self.assertEqual(unstaged.row_bound_tiling, "segment")
        self.assertTrue(unstaged.epi_stg)
        self.assertFalse(unstaged.epi_tma)
        # The output cannot be staged in the dead Q stages: the item loop
        # reloads Q into them while the correction warps stage the previous
        # item's O, so the tiling pins ``o_over_q`` off (the global tiling of
        # the same plan honours the request).
        over_q = {
            _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
            _cute_flash.FLASH_EPI_TMA_KEY: True,
            _cute_flash.FLASH_O_OVER_Q_KEY: True,
        }
        pinned = resolve_flash_config(64, 64, {**over_q, key: "segment"}, **common)
        self.assertEqual(pinned.row_bound_tiling, "segment")
        self.assertFalse(pinned.o_over_q)
        self.assertTrue(pinned.epi_tma)
        self.assertTrue(
            resolve_flash_config(64, 64, {**over_q, key: "global"}, **common).o_over_q
        )
        self.assertEqual(
            resolve_flash_config(64, 64, {key: "segment"}, **common).row_bound_tiling,
            "segment",
        )
        self.assertEqual(
            resolve_flash_config(
                64,
                64,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "ws_overlap", key: "segment"},
                **common,
            ).row_bound_tiling,
            "global",
        )
        for kinds in (
            (_cute_flash.SLIDING_WINDOW_MASK_KIND,),
            (_cute_flash.PREFIX_LM_MASK_KIND,),
            (_cute_flash.DOCUMENT_MASK_KIND,),
        ):
            other = resolve_flash_config(
                64,
                64,
                {key: "segment"},
                **{**common, "score_modifier_kinds": kinds},
            )
            self.assertEqual(other.row_bound_tiling, "global")
        with patch.dict(os.environ, {"HELION_CUTE_FLASH_SEARCH_PACKED_EXP2": "1"}):
            row_bound = _cute_flash.flash_autotune_fragments(
                64, 64, **{**common, "has_kv_tile_pruning": True}
            )[key]
            self.assertEqual(
                tuple(row_bound.search_choices or ()), ("global", "segment")
            )
            window = _cute_flash.flash_autotune_fragments(
                64,
                64,
                **{
                    **common,
                    "score_modifier_kinds": (_cute_flash.SLIDING_WINDOW_MASK_KIND,),
                },
            )[key]
            self.assertEqual(tuple(window.search_choices or ()), ("global",))
        # Appended once behind the store-back axis it was integrated after (an
        # inserted axis would reshuffle every later axis's coverage rows); the
        # tail itself is not pinned, so the next appended knob keeps this test.
        keys = flash_knobs.FLASH_AUTOTUNE_CONFIG_KEYS
        self.assertEqual(keys.count(key), 1)
        self.assertGreater(
            keys.index(key), keys.index(_cute_flash.FLASH_CAUSAL_MASK_STOREBACK_KEY)
        )
        # The dependency witness is sufficient: its context resolves to the
        # tiling (the coverage design appends it as one row).
        witness = flash_knobs.FLASH_AUTOTUNE_VALUE_DEPENDENCIES[(key, "segment")]
        self.assertIs(witness[_cute_flash.FLASH_O_OVER_Q_KEY], False)
        self.assertEqual(
            resolve_flash_config(
                64, 64, {**witness, key: "segment"}, **common
            ).row_bound_tiling,
            "segment",
        )

    def test_flash_attention_row_kv_begin_segment_tiling_keeps_its_own_output_stage(
        self,
    ) -> None:
        # Rendered without a device. ``o_over_q`` aliases the staged output
        # onto the Q stages because a non-persistent CTA loads no further Q
        # tile; the segment item loop does (the MMA warp releases both Q
        # stages before the item's final PV MMAs and the load warp fills them
        # with the next item's Q while the correction warps stage this item's
        # O), so the segment tiling keeps its own ``sO`` under the request
        # while the global tiling of the same plan aliases.
        kv_begin = _document_kv_begin([[100, 300, 212, 412]], torch.device("cpu"))
        q, k, v = (torch.empty(1, 2, 1024, 64, dtype=torch.float16) for _ in range(3))
        codes = {}
        for tiling in ("segment", "global"):
            config = helion.Config(
                block_sizes=[1, 128, 128],
                cute_flash_pipeline_family="fa4",
                cute_flash_causal_kv_order="descending",
                cute_flash_causal_loop_split=True,
                cute_flash_epi_tma=True,
                cute_flash_o_over_q=True,
                cute_flash_row_bound_tiling=tiling,
            )
            with cpu_codegen():
                codes[tiling] = cute_row_kv_begin_mask_attention._bind_isolated(
                    (q, k, v, kv_begin)
                ).to_code(config)
        alias = (
            "sO = cute.make_tensor(cute.recast_ptr(sQ.iterator, _flash_osl.inner), "
            "_flash_osl.outer)"
        )
        own = "sO = storage.sO.get_tensor(_flash_osl.outer, swizzle=_flash_osl.inner)"
        segment = codes["segment"]
        self.assertEqual(segment.count("while flash_item < flash_item_count:"), 7)
        self.assertIn("_flash_mRkbWork", segment)
        self.assertNotIn("recast_ptr(sQ.iterator", segment)
        self.assertEqual(segment.count(own), 1)
        self.assertIn(
            "cute.copy(_flash_tma_o, tOsO_tma[None, 1], tOgO_tma[None, 1])", segment
        )
        global_ = codes["global"]
        self.assertNotIn("_flash_mRkbWork", global_)
        self.assertEqual(global_.count(alias), 1)
        self.assertNotIn("storage.sO.get_tensor(", global_)

    def test_flash_attention_row_kv_begin_seeds_carry_campaign_structure(
        self,
    ) -> None:
        # The per-row lower bound seeds the two measured document winners'
        # structures with both tilings; the resolved seeds (not the raw
        # keys) carry the structure. Other pruned kinds keep their seeds.
        key = _cute_flash.FLASH_ROW_BOUND_TILING_KEY
        plan = {
            "dtype": torch.bfloat16,
            "num_bh": 16,
            "has_kv_tile_pruning": True,
            "standard_causal_output": True,
            "has_score_modifiers": True,
            "plain_row_body": False,
        }
        kinds = (_cute_flash.ROW_KV_BEGIN_MASK_KIND,)
        with patch.dict(os.environ, {}, clear=True):
            seeds = _cute_flash.flash_attention_seed_configs(
                64, 64, score_modifier_kinds=kinds, **plan
            )
            structures = set()
            for seed in seeds:
                resolved = resolve_flash_config(
                    64, 64, seed.config, score_modifier_kinds=kinds, **plan
                )
                if resolved.exp2_packet != "1x1" or resolved.stat_transport != "ring2":
                    continue
                if resolved.e2e_schedule not in ("xu", "8/2"):
                    continue
                # The pre-existing pruned seeds (the ws_overlap 8/2 body, the
                # split-less fa4 8/2 pair) share the packet and cadence.
                if resolved.topology != "fa4" or not resolved.causal_loop_split:
                    continue
                self.assertTrue(resolved.epi_tma)
                self.assertTrue(resolved.causal_loop_split)
                self.assertEqual(resolved.causal_kv_order, "descending")
                self.assertEqual(resolved.topology, "fa4")
                if resolved.e2e_schedule == "xu":
                    self.assertEqual(resolved.kv_stage, 5)
                    self.assertEqual(resolved.softmax_regs, 176)
                else:
                    self.assertEqual(resolved.kv_stage, 3)
                    self.assertTrue(resolved.role_chain)
                    self.assertEqual(resolved.rescale_threshold, 8.0)
                structures.add((resolved.e2e_schedule, resolved.row_bound_tiling))
            self.assertEqual(
                structures,
                {
                    ("xu", "global"),
                    ("xu", "segment"),
                    ("8/2", "global"),
                    ("8/2", "segment"),
                },
            )
            window = _cute_flash.flash_attention_seed_configs(
                64,
                64,
                score_modifier_kinds=(_cute_flash.SLIDING_WINDOW_MASK_KIND,),
                **plan,
            )
            self.assertFalse(any(seed.config.get(key) == "segment" for seed in window))

    def test_flash_attention_row_kv_begin_work_table(self) -> None:
        # Host work table: one item per (segment, 256-row pair) of a batch
        # row that is a segmentation, the global pairs (masked) of any other
        # row, longest first; the count never falls below the global pairs.
        lengths = [[100, 300, 212, 412], [512, 250, 262], [1024], [40, 90, 130, 764]]
        rows = torch.arange(1024, device=DEVICE)
        arbitrary = torch.where(rows % 2 == 0, rows - 300, rows - 17).clamp(min=0)
        table = torch.cat(
            [_document_kv_begin(lengths, DEVICE), arbitrary.to(torch.int32)[None]]
        ).contiguous()
        self.assertEqual(
            flash_document.row_bound_segmentation(table).tolist(),
            [True, True, True, True, False],
        )
        work = flash_document.row_bound_work_table(table, 1024)
        self.assertEqual(work.dtype, torch.int32)
        self.assertEqual(tuple(work.shape), (5 * 1024 + 1, 4))
        count = int(work[0, 0])
        items = [tuple(item) for item in work[1 : 1 + count].tolist()]
        expected = set()
        for batch, lengths_b in enumerate(lengths):
            start = 0
            for length in lengths_b:
                expected.update(
                    (batch, start, length, 2 * pair)
                    for pair in range((length + 255) // 256)
                )
                start += length
        expected |= {(4, 0, 1024, 2 * pair + 1) for pair in range(4)}
        self.assertEqual(set(items), expected)
        self.assertEqual(len(items), len(expected))
        self.assertGreaterEqual(count, 5 * 4)

        def work_of(item: tuple[int, ...]) -> int:
            _batch, _start, length, code = item
            pair = code >> 1
            return (min(256 * (pair + 1), length) + 127) // 128

        works = [work_of(item) for item in items]
        self.assertEqual(works, sorted(works, reverse=True))
        # Cached per tensor behind its version counter.
        self.assertIs(flash_document.row_bound_work_table(table, 1024), work)
        table[4].copy_(_document_kv_begin([[1024]], DEVICE)[0])
        rebuilt = flash_document.row_bound_work_table(table, 1024)
        self.assertIsNot(rebuilt, work)
        self.assertEqual(int(rebuilt[0, 0]), count)
        self.assertIn(
            (4, 0, 1024, 6), [tuple(i) for i in rebuilt[1 : 1 + count].tolist()]
        )

    def test_flash_attention_row_kv_begin_segment_table_follows_bounds_under_graph_replay(
        self,
    ) -> None:
        # Like the document id-bounds table: a graph captured after a warm-up
        # rebuilds the work table inside the graph, so ``copy_`` into the
        # bound tensor between replays changes the segments the replay tiles.
        q, k, v = (
            torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        layouts = (
            _document_kv_begin([[100, 300, 212, 412]], DEVICE),
            _document_kv_begin([[40, 600, 384]], DEVICE),
        )
        references = [_row_kv_begin_reference(q, k, v, table) for table in layouts]
        kv_begin = layouts[0].clone()
        args = (q, k, v, kv_begin)
        # The direct-table kernel hands the host one tensor object per call
        # (a per-call reshape view would be a fresh object and never hit the
        # identity-keyed cache); the graph then rebuilds the table inside.
        compiled = cute_row_kv_begin_mask_attention_direct.bind(args).compile_config(
            helion.Config(
                block_sizes=[1, 128, 128],
                cute_flash_pipeline_family="fa4",
                cute_flash_row_bound_tiling="segment",
            )
        )
        torch.testing.assert_close(compiled(*args), references[0], atol=1e-2, rtol=1e-2)
        self.assertIsNotNone(flash_document._ROW_BOUND_WORK_CACHE.get(kv_begin))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = compiled(*args)
        for table, expected in zip(
            reversed(layouts), reversed(references), strict=True
        ):
            kv_begin.copy_(table)
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_softcap_fires_and_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_softcap_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("softcap_t2r", code)
        self.assertIn("flash_fa4_shared_storage", code)
        _assert_score_modified_reductions(self, code)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = 2.0 * torch.tanh(scores / 2.0)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_softcap_ws_overlap_matches_reference(self) -> None:
        q, k, v = (
            torch.randn(1, 2, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_softcap_attention,
            (q, k, v),
            block_sizes=[1, 128, 128],
            cute_flash_topology="ws_overlap",
            cute_flash_packed_reduce=True,
        )
        self.assertTrue(_flash_fired(code))
        self.assertIn("flash_shared_storage", code)
        self.assertNotIn("flash_fa4_shared_storage", code)
        self.assertIn("softcap_t2r", code)
        self.assertIn("fmax_reduce_packed", code)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (
            math.log2(math.e) / math.sqrt(64)
        )
        scores = 2.0 * torch.tanh(scores / 2.0)
        expected = _attention_from_log2_scores(scores, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_softcap_saturating_scores_stay_finite(self) -> None:
        # Scores far past the cap (``|score / cap| > 44``) overflow a naive
        # ``exp2`` in the tanh identity; the exact path must saturate to the
        # cap instead of turning the row NaN.
        q, k, v = _softcap_saturating_inputs()
        expected = _softcap_reference(q, k, v)
        for extra in (
            {},
            {"cute_flash_topology": "ws_overlap", "cute_flash_packed_reduce": True},
        ):
            with self.subTest(**extra):
                code, out = code_and_output(
                    cute_softcap_attention,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                    **extra,
                )
                self.assertIn("softcap_t2r", code)
                self.assertTrue(torch.isfinite(out).all().item())
                torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_softcap_fast_math_uses_tanh_approx(self) -> None:
        q, k, v = _softcap_saturating_inputs()
        # The exact path is the default; ``tanh.approx`` is tied to the
        # ``fast_math`` setting and is never a config knob.
        exact_code = cute_softcap_attention.bind((q, k, v)).to_code(
            helion.Config(block_sizes=[1, 128, 128])
        )
        self.assertRegex(exact_code, r"softcap_t2r\([^\n]*approx=False\)")
        fast_kernel = helion.kernel(
            cute_softcap_attention.fn,
            backend="cute",
            static_shapes=True,
            fast_math=True,
        )
        code, out = code_and_output(
            fast_kernel,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        self.assertRegex(code, r"softcap_t2r\([^\n]*approx=True\)")
        self.assertNotIn("approx=False", code)
        self.assertTrue(torch.isfinite(out).all().item())
        torch.testing.assert_close(
            out, _softcap_reference(q, k, v), atol=1e-2, rtol=1e-2
        )

    def test_flash_attention_causal_ws_generated_bodies_parse(self) -> None:
        io_dtype = _cute_flash._flash_io_dtype_str(torch.float16)
        for num_kv in (1, 2, 4):
            with self.subTest(num_kv=num_kv):
                cfg = resolve_flash_config(
                    64,
                    num_kv,
                    {_cute_flash.FLASH_TOPOLOGY_KEY: "ws_overlap"},
                    is_causal=True,
                )
                self.assertFalse(cfg.persistent)
                ast.parse(
                    "if True:\n"
                    + _cute_flash._flash_ws_producer_body(
                        num_kv,
                        cfg.kv_stage,
                        64,
                        score_plan=causal_score_plan(64),
                    )
                )
                ast.parse(
                    "if True:\n"
                    + _cute_flash._flash_ws_consumer_body(
                        64,
                        num_kv,
                        cfg,
                        io_dtype=io_dtype,
                        score_plan=causal_score_plan(64),
                    )
                )

    def test_flash_attention_tuple_output_matches_lse(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 512, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(64)
        expected_lse = torch.logsumexp(scores, dim=-1) * math.log2(math.e)
        expected_out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        for topology in ("ws_overlap", "fa4"):
            with (
                self.subTest(topology=topology),
                patch.dict(
                    os.environ,
                    {"HELION_CUTE_FLASH_TOPOLOGY": topology},
                    clear=False,
                ),
            ):
                code, (out, lse) = code_and_output(
                    cute_dense_attention_with_lse,
                    (q, k, v),
                    block_sizes=[1, 128, 128],
                )
                self.assertTrue(_flash_fired(code))
                if topology == "fa4":
                    self.assertNotIn("flash_lse_m_pair", code)
                torch.testing.assert_close(out, expected_out, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_flash_attention_fa4_clamps_aliased_kv_ring_min_depth(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_KV_STAGE": "1",
            },
            clear=False,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.topology, "fa4")
        self.assertEqual(cfg.kv_stage, 2)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_kv_stage": 1,
            },
        )
        self.assertEqual(cfg.topology, "fa4")
        self.assertEqual(cfg.kv_stage, 2)

        cfg = resolve_flash_config(64, 2, is_causal=True)
        self.assertEqual(cfg.topology, "fa4")
        self.assertFalse(cfg.persistent)
        self.assertEqual(cfg.kv_stage, 2)
        cfg = resolve_flash_config(
            64,
            2,
            {"cute_flash_topology": "fa4"},
            is_causal=True,
        )
        self.assertEqual(cfg.topology, "fa4")
        self.assertFalse(cfg.persistent)
        self.assertEqual(cfg.kv_stage, 2)

    def test_flash_attention_deep_one_cta_resource_normalization(self) -> None:
        self.assertEqual(
            [
                flash_fa4_shared_storage(64, stage, separate_kv=True).size_in_bytes()
                for stage in (2, 3, 4)
            ],
            [101_376, 134_144, 166_912],
        )
        self.assertEqual(
            flash_fa4_shared_storage(128, 2, separate_kv=True).size_in_bytes(),
            199_680,
        )
        family = {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_deep_1cta"}
        for requested, expected in ((1, 2), (2, 2), (3, 3), (4, 4), (8, 4)):
            with self.subTest(head_dim=64, requested=requested):
                cfg = resolve_flash_config(
                    64,
                    512,
                    {
                        **family,
                        _cute_flash.FLASH_KV_STAGE_KEY: requested,
                        _cute_flash.FLASH_EPI_TMA_KEY: True,
                        _cute_flash.FLASH_EPI_STG_KEY: True,
                    },
                )
                self.assertEqual(cfg.pipeline_family, "fa4_deep_1cta")
                self.assertTrue(cfg.separate_kv_rings)
                self.assertEqual(cfg.kv_stage, expected)
                self.assertEqual(cfg.s_stage, 2)
                self.assertFalse(cfg.epi_tma)
                self.assertFalse(cfg.epi_stg)
                self.assertFalse(cfg.use_2cta_instrs)
                self.assertFalse(cfg.use_cga2_local_cta)
                self.assertFalse(cfg.use_clc_scheduler)
                self.assertFalse(cfg.local_tma_partition)
                self.assertFalse(cfg.tensor_4d_tma)

        hd128 = resolve_flash_config(
            128,
            512,
            {**family, _cute_flash.FLASH_KV_STAGE_KEY: 4},
        )
        self.assertEqual(hd128.pipeline_family, "fa4_deep_1cta")
        self.assertEqual(hd128.kv_stage, 2)

    def test_flash_attention_unsupported_family_variants_normalize_atomically(
        self,
    ) -> None:
        unsupported = (
            resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: ("fa4_cga2_causal_multicast")},
                is_causal=True,
            ),
            resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta_causal"},
                dtype=torch.bfloat16,
                is_causal=True,
            ),
            resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta_causal_deep"},
                is_causal=True,
            ),
        )
        for cfg in unsupported:
            self.assertEqual(cfg.pipeline_family, "fa4")
            self.assertFalse(cfg.separate_kv_rings)
            self.assertFalse(cfg.causal_two_cta)
            self.assertFalse(cfg.use_2cta_instrs)
            self.assertFalse(cfg.use_cga2_local_cta)

    def test_flash_attention_fa4_disc_pipe_defaults_by_head_dim(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
            },
            clear=False,
        ):
            self.assertEqual(resolve_flash_config(64, 2).disc_pipe_depth, 2)
            self.assertEqual(
                resolve_flash_config(64, 2, is_causal=True).disc_pipe_depth, 2
            )
            self.assertEqual(resolve_flash_config(128, 2).disc_pipe_depth, 2)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_DISC_PIPE": "1",
            },
            clear=False,
        ):
            self.assertEqual(resolve_flash_config(64, 2).disc_pipe_depth, 1)

        cfg = resolve_flash_config(
            128,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_disc_pipe": 3,
            },
        )
        self.assertEqual(cfg.disc_pipe_depth, 3)

    def test_flash_attention_fa4_e2e_schedule_defaults_by_head_dim(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
            },
            clear=True,
        ):
            cfg64 = resolve_flash_config(64, 2)
            cfg128 = resolve_flash_config(128, 2)
        self.assertEqual((cfg64.e2e_freq, cfg64.e2e_res), (16, 4))
        self.assertEqual(cfg64.e2e_schedule, "16/4")
        self.assertEqual(cfg64.masked_e2e_schedule, "inherit")
        self.assertEqual((cfg64.masked_e2e_freq, cfg64.masked_e2e_res), (16, 4))
        self.assertEqual(cfg64.e2e_offset, 2)
        self.assertEqual((cfg128.e2e_freq, cfg128.e2e_res), (8, 2))
        self.assertEqual(cfg128.e2e_schedule, "8/2")
        self.assertEqual(cfg128.e2e_offset, 0)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_E2E_SCHEDULE": "xu",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.exp2_impl, "xu")
        self.assertEqual((cfg.e2e_freq, cfg.e2e_res), (8, 0))
        self.assertEqual(cfg.e2e_schedule, "xu")
        self.assertEqual(cfg.masked_e2e_schedule, "inherit")
        self.assertEqual((cfg.masked_e2e_freq, cfg.masked_e2e_res), (8, 0))
        self.assertEqual(cfg.e2e_offset, 0)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_E2E_FREQ": "8",
                "HELION_CUTE_FLASH_E2E_RES": "2",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual((cfg.e2e_freq, cfg.e2e_res), (8, 2))
        self.assertEqual(cfg.e2e_schedule, "8/2")

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_EXP2_IMPL": "xu",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.exp2_impl, "xu")
        self.assertEqual(cfg.e2e_res, 0)
        self.assertEqual(cfg.e2e_schedule, "xu")
        self.assertEqual(cfg.e2e_offset, 0)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_E2E_SCHEDULE": "xu",
                "HELION_CUTE_FLASH_EXP2_IMPL": "split",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual((cfg.exp2_impl, cfg.e2e_freq, cfg.e2e_res), ("split", 16, 4))
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 2)

        cfg = resolve_flash_config(
            128,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_schedule": "16/4",
            },
        )
        self.assertEqual((cfg.e2e_freq, cfg.e2e_res), (16, 4))
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 0)

        cfg = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_schedule": "16/4",
                "cute_flash_masked_e2e_schedule": "xu",
                "cute_flash_causal_kv_order": "descending",
                "cute_flash_causal_loop_split": True,
            },
            is_causal=True,
            standard_causal_output=True,
        )
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual((cfg.e2e_freq, cfg.e2e_res), (16, 4))
        self.assertEqual(cfg.masked_e2e_schedule, "xu")
        self.assertEqual((cfg.masked_e2e_freq, cfg.masked_e2e_res), (8, 0))

        cfg = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_schedule": "xu",
                "cute_flash_masked_e2e_schedule": "16/4",
                "cute_flash_e2e_offset": 15,
                "cute_flash_e2e_offset0": 14,
                "cute_flash_causal_kv_order": "descending",
                "cute_flash_causal_loop_split": True,
            },
            is_causal=True,
            standard_causal_output=True,
        )
        self.assertEqual(cfg.e2e_schedule, "xu")
        self.assertEqual(cfg.masked_e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 15)
        self.assertEqual(cfg.e2e_offset0, 14)

        cfg = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_schedule": "8/2",
                "cute_flash_masked_e2e_schedule": "16/4",
                "cute_flash_e2e_offset": 15,
                "cute_flash_causal_kv_order": "descending",
                "cute_flash_causal_loop_split": True,
            },
            is_causal=True,
            standard_causal_output=True,
        )
        self.assertEqual(cfg.e2e_schedule, "8/2")
        self.assertEqual(cfg.masked_e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 15)

        cfg = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_masked_e2e_schedule": "xu",
            },
        )
        self.assertEqual(cfg.masked_e2e_schedule, "inherit")

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_EXP2_IMPL": "xu",
                "HELION_CUTE_FLASH_E2E_FREQ": "8",
                "HELION_CUTE_FLASH_E2E_RES": "2",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(
                128,
                2,
                {
                    "cute_flash_topology": "fa4",
                    "cute_flash_e2e_schedule": "16/4",
                },
            )
        self.assertEqual((cfg.exp2_impl, cfg.e2e_freq, cfg.e2e_res), ("split", 16, 4))
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 0)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_offset": 4,
            },
        )
        self.assertEqual(cfg.e2e_offset, 4)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_E2E_OFFSET": "12",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.e2e_offset, 12)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_E2E_OFFSET": "-1",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.e2e_offset, 2)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_offset": -1,
            },
        )
        self.assertEqual(cfg.e2e_offset, 2)

        cfg = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_schedule": "8/2",
                "cute_flash_e2e_offset": -1,
            },
            is_causal=True,
        )
        self.assertEqual(cfg.e2e_offset, 1)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_schedule": "xu",
                "cute_flash_exp2_impl": "split",
            },
        )
        self.assertEqual((cfg.exp2_impl, cfg.e2e_freq, cfg.e2e_res), ("split", 16, 4))
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 2)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_freq": 0,
                "cute_flash_e2e_res": 4,
            },
        )
        self.assertEqual((cfg.exp2_impl, cfg.e2e_freq, cfg.e2e_res), ("split", 16, 4))
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 2)

        cfg = resolve_flash_config(
            128,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_e2e_freq": 16,
                "cute_flash_e2e_res": 4,
            },
        )
        self.assertEqual((cfg.e2e_freq, cfg.e2e_res), (16, 4))
        self.assertEqual(cfg.e2e_schedule, "16/4")
        self.assertEqual(cfg.e2e_offset, 0)

    def test_flash_attention_fa4_epi_tma_defaults_by_head_dim(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
            },
            clear=False,
        ):
            self.assertFalse(resolve_flash_config(64, 2).epi_tma)
            self.assertTrue(resolve_flash_config(128, 2).epi_tma)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_EPI_TMA": "0",
            },
            clear=False,
        ):
            self.assertFalse(resolve_flash_config(128, 2).epi_tma)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_epi_tma": True,
            },
        )
        self.assertTrue(cfg.epi_tma)

    def test_flash_attention_fa4_rescale_threshold_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
            },
            clear=True,
        ):
            self.assertEqual(resolve_flash_config(64, 2).rescale_threshold, 8.0)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_RESCALE_THRESHOLD": "12",
            },
            clear=True,
        ):
            self.assertEqual(resolve_flash_config(64, 2).rescale_threshold, 12.0)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_rescale_threshold": 4.0,
            },
        )
        self.assertEqual(cfg.rescale_threshold, 4.0)

        fp16_cfg = resolve_flash_config(
            64,
            2,
            {"cute_flash_rescale_threshold": 32.0},
            dtype=torch.float16,
        )
        bf16_cfg = resolve_flash_config(
            64,
            2,
            {"cute_flash_rescale_threshold": 32.0},
            dtype=torch.bfloat16,
        )
        self.assertEqual(fp16_cfg.rescale_threshold, 8.0)
        self.assertEqual(bf16_cfg.rescale_threshold, 32.0)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_RESCALE_THRESHOLD": "16",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(
                64,
                2,
                {
                    "cute_flash_rescale_threshold": 0.0,
                },
            )
        self.assertEqual(cfg.rescale_threshold, 0.0)

    def test_flash_attention_fa4_rescale_chunk_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
            },
            clear=True,
        ):
            self.assertEqual(resolve_flash_config(64, 2).rescale_chunk_cols, 32)
            self.assertEqual(resolve_flash_config(128, 2).rescale_chunk_cols, 16)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_RESCALE_CHUNK_COLS": "64",
            },
            clear=True,
        ):
            self.assertEqual(resolve_flash_config(64, 2).rescale_chunk_cols, 64)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_rescale_chunk_cols": 16,
            },
        )
        self.assertEqual(cfg.rescale_chunk_cols, 16)

        # A 64-column TMEM fragment for D128 reaches CuTe lowering but fails in
        # NVVM for both supported dtypes. Keep legacy configs parseable while
        # canonicalizing them to the safe D128 default.
        cfg = resolve_flash_config(
            128,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_rescale_chunk_cols": 64,
            },
        )
        self.assertEqual(cfg.rescale_chunk_cols, 16)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_RESCALE_CHUNK_COLS": "64",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(
                64,
                2,
                {
                    "cute_flash_rescale_chunk_cols": 32,
                },
            )
        self.assertEqual(cfg.rescale_chunk_cols, 32)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_rescale_chunk_cols": 48,
            },
        )
        self.assertEqual(cfg.rescale_chunk_cols, 32)

        cfg = resolve_flash_config(
            64,
            3,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_rescale_chunk_cols": 64,
            },
        )
        self.assertEqual(cfg.topology, "ws_overlap")
        self.assertEqual(cfg.rescale_chunk_cols, 32)

        cfg = resolve_flash_config(
            64,
            384,
            {
                "cute_flash_pipeline_family": "fa4_clc",
                "cute_flash_persistent": True,
                "cute_flash_softmax_disc": True,
                "cute_flash_rescale_chunk_cols": 64,
                "cute_flash_clc_heads_per_batch": 32,
            },
            num_bh=64,
            standard_dense_output=True,
        )
        self.assertTrue(cfg.use_clc_scheduler)
        self.assertEqual(cfg.rescale_chunk_cols, 32)

        clc_fragments = _cute_flash.flash_autotune_fragments(
            64,
            384,
            num_bh=64,
            standard_dense_output=True,
            pipeline_family_override="fa4_clc",
        )
        clc_chunk = clc_fragments[_cute_flash.FLASH_RESCALE_CHUNK_COLS_KEY]
        self.assertIn(64, clc_chunk.choices)
        self.assertNotIn(64, clc_chunk.search_choices or ())

        cfg = resolve_flash_config(
            64,
            384,
            {
                "cute_flash_pipeline_family": "fa4_clc_local_tma_4d",
                "cute_flash_persistent": True,
                "cute_flash_softmax_disc": False,
                "cute_flash_rescale_chunk_cols": 64,
                "cute_flash_clc_heads_per_batch": 16,
            },
            num_bh=64,
            standard_dense_output=True,
        )
        self.assertTrue(cfg.use_clc_scheduler)
        self.assertEqual(cfg.rescale_chunk_cols, 32)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "ws_overlap",
                "HELION_CUTE_FLASH_RESCALE_CHUNK_COLS": "bad",
            },
            clear=True,
        ):
            self.assertEqual(resolve_flash_config(64, 2).rescale_chunk_cols, 32)

    def test_flash_attention_cga2_local_disables_paired_epilogue(self) -> None:
        cfg = resolve_flash_config(
            64,
            384,
            {
                "cute_flash_pipeline_family": "fa4_cga2_local_tma_4d",
                "cute_flash_persistent": True,
                "cute_flash_epi_stg": True,
                "cute_flash_epi_stg_gmem": "pair",
            },
            num_bh=64,
            standard_dense_output=True,
        )
        self.assertTrue(cfg.use_cga2_local_cta)
        self.assertTrue(cfg.epi_stg)
        self.assertEqual(cfg.epi_stg_gmem, "stage")

        cfg = resolve_flash_config(
            64,
            384,
            {
                "cute_flash_pipeline_family": "fa4_cga2_local_tma_4d",
                "cute_flash_persistent": False,
                "cute_flash_epi_stg": True,
                "cute_flash_epi_stg_gmem": "pair",
            },
            num_bh=64,
            standard_dense_output=True,
        )
        self.assertTrue(cfg.use_cga2_local_cta)
        self.assertFalse(cfg.persistent)
        self.assertEqual(cfg.epi_stg_gmem, "pair")

    def test_flash_attention_fa4_register_budget_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.softmax_regs, 200)
        self.assertEqual(cfg.corr_regs, 64)
        self.assertEqual(cfg.other_regs, 48)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_SOFTMAX_REGS": "192",
                "HELION_CUTE_FLASH_CORR_REGS": "80",
                "HELION_CUTE_FLASH_OTHER_REGS": "32",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.softmax_regs, 192)
        self.assertEqual(cfg.corr_regs, 80)
        self.assertEqual(cfg.other_regs, 32)

        cfg = resolve_flash_config(
            64,
            2,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_softmax_regs": 184,
                "cute_flash_corr_regs": 88,
                "cute_flash_other_regs": 40,
            },
        )
        self.assertEqual(cfg.softmax_regs, 184)
        self.assertEqual(cfg.corr_regs, 88)
        self.assertEqual(cfg.other_regs, 40)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_SOFTMAX_REGS": "192",
                "HELION_CUTE_FLASH_CORR_REGS": "80",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(
                64,
                2,
                {
                    "cute_flash_softmax_regs": 196,
                    "cute_flash_corr_regs": 72,
                    "cute_flash_other_regs": 44,
                },
            )
        self.assertEqual(cfg.softmax_regs, 200)
        self.assertEqual(cfg.corr_regs, 72)
        self.assertEqual(cfg.other_regs, 48)

        cfg = resolve_flash_config(
            64,
            3,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_softmax_regs": "bad",
                "cute_flash_corr_regs": "bad",
            },
        )
        self.assertEqual(cfg.topology, "ws_overlap")
        self.assertEqual(cfg.softmax_regs, 200)
        self.assertEqual(cfg.corr_regs, 64)
        self.assertEqual(cfg.other_regs, 48)

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "ws_overlap",
                "HELION_CUTE_FLASH_SOFTMAX_REGS": "bad",
                "HELION_CUTE_FLASH_CORR_REGS": "bad",
            },
            clear=True,
        ):
            cfg = resolve_flash_config(64, 2)
        self.assertEqual(cfg.softmax_regs, 200)
        self.assertEqual(cfg.corr_regs, 64)
        self.assertEqual(cfg.other_regs, 48)

    def test_flash_attention_fa4_register_budget_validation(self) -> None:
        q, k, v = (
            torch.empty(1, 1, 8192, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_dense_attention.bind((q, k, v))
        self.assertTrue(bound.config_spec.cute_flash_search_enabled)

        bad = helion.Config(
            block_sizes=[1, 128, 128],
            cute_flash_topology="fa4",
            cute_flash_softmax_regs=200,
            cute_flash_corr_regs=80,
            cute_flash_other_regs=40,
        )
        with self.assertRaisesRegex(InvalidConfig, "FA4 register budget exceeds 512"):
            bound.config_spec.normalize(bad)

        fixed = helion.Config.from_dict(bad.config)
        bound.config_spec.normalize(fixed, _fix_invalid=True)
        total = (
            2 * fixed.config["cute_flash_softmax_regs"]
            + fixed.config["cute_flash_corr_regs"]
            + fixed.config["cute_flash_other_regs"]
        )
        self.assertLessEqual(total, 512)

    def test_flash_attention_dense_hd64_defaults_are_length_invariant(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            configs = [
                resolve_flash_config(64, num_kv) for num_kv in (256, 512, 1024, 2048)
            ]
            cfg_64k_bf16 = resolve_flash_config(64, 512, dtype=torch.bfloat16)

        expected = _cute_flash.flash_effective_config_values(configs[0])
        for num_kv, config in zip((256, 512, 1024, 2048), configs, strict=True):
            with self.subTest(num_kv=num_kv):
                self.assertEqual(
                    _cute_flash.flash_effective_config_values(config), expected
                )

        self.assertEqual(configs[0].corr_regs, 64)
        self.assertEqual(configs[0].e2e_schedule, "16/4")
        self.assertEqual(configs[0].first_load_order, 0)
        self.assertFalse(configs[0].precompute_qk_desc)
        self.assertFalse(configs[0].epi_tma)
        self.assertFalse(configs[0].epi_stg)
        self.assertEqual(configs[0].rescale_threshold, 8.0)
        self.assertEqual(cfg_64k_bf16.rescale_threshold, 8.0)

    def test_flash_attention_dense_hd64_two_cta_eligibility(self) -> None:
        force_two_cta = {
            "cute_flash_topology": "fa4",
            "cute_flash_use_2cta": True,
            "cute_flash_precompute_qk_desc": True,
            "cute_flash_epi_tma": False,
            "cute_flash_epi_stg": True,
            "cute_flash_epi_stg_gmem": "pair",
            "cute_flash_p_store_rep": 32,
            "cute_flash_s_load_rep": 16,
            "cute_flash_softmax_disc": True,
            "cute_flash_split_p_arrive": False,
        }
        with patch.dict(os.environ, {}, clear=True):
            dense_64k = resolve_flash_config(64, 512, force_two_cta)
            dense_32k = resolve_flash_config(64, 256, force_two_cta)
            dense_128k = resolve_flash_config(64, 1024, force_two_cta)
            dense_unaligned = resolve_flash_config(64, 258, force_two_cta)
            dense_256k = resolve_flash_config(64, 2048, force_two_cta)
            dense_midrange = resolve_flash_config(64, 1536, force_two_cta)
            dense_long = resolve_flash_config(64, 2052, force_two_cta)
            dense_long_unaligned = resolve_flash_config(64, 2050, force_two_cta)
            dense_long_degree1 = resolve_flash_config(
                64,
                2052,
                force_two_cta
                | {
                    _cute_flash.FLASH_EXP2_PACKET_KEY: "deg1_16x8",
                    _cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/8",
                    _cute_flash.FLASH_E2E_OFFSET_KEY: 0,
                    _cute_flash.FLASH_E2E_OFFSET0_KEY: 10,
                },
                standard_dense_output=True,
                fast_math=True,
            )
            dense_bf16 = resolve_flash_config(
                64, 512, force_two_cta, dtype=torch.bfloat16
            )
            causal = resolve_flash_config(64, 512, force_two_cta, is_causal=True)
            dense_hd128 = resolve_flash_config(128, 512, force_two_cta)

        self.assertTrue(dense_64k.use_2cta_instrs)
        self.assertEqual(dense_64k.pipeline_family, "fa4_2cta")
        self.assertTrue(dense_64k.precompute_qk_desc)
        self.assertFalse(dense_64k.epi_tma)
        self.assertTrue(dense_64k.epi_stg)
        self.assertEqual(dense_64k.epi_stg_gmem, "stage")
        self.assertEqual(dense_64k.p_store_repetition, 32)
        self.assertEqual(dense_64k.s_load_repetition, 32)
        self.assertTrue(dense_64k.softmax_disc)
        self.assertFalse(dense_64k.split_p_arrive)
        self.assertTrue(dense_32k.use_2cta_instrs)
        self.assertTrue(dense_128k.use_2cta_instrs)
        self.assertFalse(dense_unaligned.use_2cta_instrs)
        self.assertEqual(dense_unaligned.pipeline_family, "fa4")
        self.assertTrue(dense_256k.use_2cta_instrs)
        self.assertEqual(dense_256k.pipeline_family, "fa4_2cta")
        self.assertTrue(dense_midrange.use_2cta_instrs)
        self.assertEqual(dense_midrange.pipeline_family, "fa4_2cta")
        self.assertTrue(dense_long.use_2cta_instrs)
        self.assertEqual(dense_long.pipeline_family, "fa4_2cta")
        self.assertTrue(dense_long_degree1.use_2cta_instrs)
        self.assertEqual(dense_long_degree1.pipeline_family, "fa4_2cta")
        self.assertEqual(dense_long_degree1.exp2_packet, "deg1_16x8")
        self.assertTrue(
            _cute_flash._flash_disc_exp2_codegen_params(
                dense_long_degree1.exp2_packet,
                dense_long_degree1.e2e_freq,
                dense_long_degree1.e2e_res,
            ).degree1_unmasked
        )
        self.assertFalse(dense_long_unaligned.use_2cta_instrs)
        self.assertEqual(dense_long_unaligned.pipeline_family, "fa4")
        self.assertTrue(dense_bf16.use_2cta_instrs)
        self.assertEqual(dense_bf16.pipeline_family, "fa4_2cta")
        self.assertTrue(dense_bf16.precompute_qk_desc)
        self.assertFalse(dense_bf16.epi_tma)
        self.assertTrue(dense_bf16.epi_stg)
        self.assertTrue(dense_bf16.softmax_disc)
        self.assertFalse(dense_bf16.split_p_arrive)
        self.assertEqual(dense_bf16.exp2_packet, "8x2")
        self.assertFalse(causal.use_2cta_instrs)
        self.assertEqual(causal.pipeline_family, "fa4")
        self.assertTrue(dense_hd128.use_2cta_instrs)
        self.assertFalse(dense_hd128.precompute_qk_desc)

        fragments = _cute_flash.flash_autotune_fragments(64, 512)
        family = fragments[_cute_flash.FLASH_PIPELINE_FAMILY_KEY]
        epi_tma = fragments[_cute_flash.FLASH_EPI_TMA_KEY]
        # The row programs are searched only on small grids of a known
        # batch; this 512-tile surface of an unknown batch leaves them out,
        # as does the single-tile body's cooperative pair (a family of the
        # value widths above 128).
        self.assertEqual(
            set(family.search_choices or ()),
            set(_cute_flash.FLASH_AUTOTUNE_PIPELINE_FAMILIES)
            - {"fa4_2cta_causal", "row_mma", "fa4_alt", "ws_2cta"},
        )
        self.assertEqual(epi_tma.search_choices, (False, True))

        eligible_32k = _cute_flash.flash_autotune_fragments(64, 256)
        self.assertIn(
            "fa4_2cta",
            eligible_32k[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices or (),
        )
        eligible_128k = _cute_flash.flash_autotune_fragments(64, 1024)
        self.assertIn(
            "fa4_2cta",
            eligible_128k[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices or (),
        )
        ineligible_unaligned = _cute_flash.flash_autotune_fragments(64, 258)
        self.assertNotIn(
            "fa4_2cta",
            ineligible_unaligned[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices
            or (),
        )
        eligible_256k = _cute_flash.flash_autotune_fragments(64, 2048)
        self.assertIn(
            "fa4_2cta",
            eligible_256k[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices or (),
        )
        eligible_midrange = _cute_flash.flash_autotune_fragments(64, 1536)
        self.assertIn(
            "fa4_2cta",
            eligible_midrange[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices
            or (),
        )
        eligible_long = _cute_flash.flash_autotune_fragments(64, 2052)
        self.assertIn(
            "fa4_2cta",
            eligible_long[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices or (),
        )
        ineligible_long_unaligned = _cute_flash.flash_autotune_fragments(64, 2050)
        self.assertNotIn(
            "fa4_2cta",
            ineligible_long_unaligned[
                _cute_flash.FLASH_PIPELINE_FAMILY_KEY
            ].search_choices
            or (),
        )
        bf16_fragments = _cute_flash.flash_autotune_fragments(
            64,
            4096,
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        self.assertIn(
            "fa4_2cta",
            bf16_fragments[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices or (),
        )
        self.assertIn(
            "8x2",
            bf16_fragments[_cute_flash.FLASH_EXP2_PACKET_KEY].search_choices or (),
        )
        for kwargs in (
            {"has_kv_tile_pruning": True},
            {"requires_ws_overlap": True},
            {"small_biased_candidate": True},
            {"is_causal": True},
        ):
            with self.subTest(bf16_ineligible=kwargs):
                fragments = _cute_flash.flash_autotune_fragments(
                    64,
                    4096,
                    dtype=torch.bfloat16,
                    standard_dense_output=True,
                    **kwargs,
                )
                self.assertNotIn(
                    "fa4_2cta",
                    fragments[_cute_flash.FLASH_PIPELINE_FAMILY_KEY].search_choices
                    or (),
                )

    def test_flash_attention_pipeline_family_resolution(self) -> None:
        expected_flags = {
            "ws_overlap": (
                "ws_overlap",
                False,
                False,
                False,
                False,
                False,
                False,
                False,
            ),
            "fa4": ("fa4", False, False, False, False, False, False, False),
            "row_mma": ("row_mma", False, False, False, False, False, False, False),
            "fa4_deep_1cta": ("fa4", True, False, False, False, False, False, False),
            "fa4_2cta_causal": ("fa4", False, True, True, False, False, False, False),
            "fa4_tma_4d": ("fa4", False, False, False, False, False, False, True),
            "fa4_local_tma": ("fa4", False, False, False, False, False, True, False),
            "fa4_local_tma_4d": ("fa4", False, False, False, False, False, True, True),
            "fa4_cga2_local": ("fa4", False, False, False, True, False, False, False),
            "fa4_cga2_local_tma_4d": (
                "fa4",
                False,
                False,
                False,
                True,
                False,
                False,
                True,
            ),
            "fa4_2cta": ("fa4", False, False, True, False, False, False, False),
            "fa4_2cta_tma_4d": ("fa4", False, False, True, False, False, False, True),
            "fa4_clc": ("fa4", False, False, False, False, True, False, False),
            "fa4_clc_tma_4d": ("fa4", False, False, False, False, True, False, True),
            "fa4_clc_local_tma": ("fa4", False, False, False, False, True, True, False),
            "fa4_clc_local_tma_4d": (
                "fa4",
                False,
                False,
                False,
                False,
                True,
                True,
                True,
            ),
            # the alternating-warpgroup family is a head_dim-128 body
            "fa4_alt": ("fa4", False, False, False, False, False, False, False),
            # the single-tile body's cooperative pair (cta_group::2 atoms)
            "ws_2cta": ("ws_overlap", False, False, True, False, False, False, False),
        }
        self.assertEqual(set(expected_flags), set(flash_knobs.FLASH_PIPELINE_FAMILIES))

        with patch.dict(os.environ, {}, clear=True):
            for family_name, expected in expected_flags.items():
                with self.subTest(family=family_name):
                    # (The pair is a family of the value widths above 128
                    # with the standard dense output.)
                    cfg = resolve_flash_config(
                        {"fa4_alt": 128, "ws_2cta": 256}.get(family_name, 64),
                        512,
                        {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: family_name},
                        dtype=torch.float16,
                        is_causal="causal" in family_name,
                        standard_dense_output=family_name == "ws_2cta",
                    )
                    self.assertEqual(cfg.pipeline_family, family_name)
                    self.assertEqual(
                        (
                            cfg.topology,
                            cfg.separate_kv_rings,
                            cfg.causal_two_cta,
                            cfg.use_2cta_instrs,
                            cfg.use_cga2_local_cta,
                            cfg.use_clc_scheduler,
                            cfg.local_tma_partition,
                            cfg.tensor_4d_tma,
                        ),
                        expected,
                    )

            legacy_by_family = {
                "ws_overlap": {_cute_flash.FLASH_TOPOLOGY_KEY: "ws_overlap"},
                "fa4_2cta_tma_4d": {
                    _cute_flash.FLASH_TOPOLOGY_KEY: "fa4",
                    _cute_flash.FLASH_USE_2CTA_KEY: True,
                    _cute_flash.FLASH_TENSOR_4D_TMA_KEY: True,
                },
                "fa4_cga2_local_tma_4d": {
                    _cute_flash.FLASH_TOPOLOGY_KEY: "fa4",
                    _cute_flash.FLASH_CGA2_LOCAL_KEY: True,
                    _cute_flash.FLASH_TENSOR_4D_TMA_KEY: True,
                },
                "fa4_clc_local_tma_4d": {
                    _cute_flash.FLASH_TOPOLOGY_KEY: "fa4",
                    _cute_flash.FLASH_CLC_KEY: True,
                    _cute_flash.FLASH_LOCAL_TMA_PARTITION_KEY: True,
                    _cute_flash.FLASH_TENSOR_4D_TMA_KEY: True,
                },
            }
            for family_name, legacy_config in legacy_by_family.items():
                with self.subTest(legacy_family=family_name):
                    family_cfg = resolve_flash_config(
                        64,
                        512,
                        {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: family_name},
                        dtype=torch.float16,
                    )
                    legacy_cfg = resolve_flash_config(
                        64,
                        512,
                        legacy_config,
                        dtype=torch.float16,
                    )
                    self.assertEqual(legacy_cfg, family_cfg)

            family_wins = resolve_flash_config(
                64,
                512,
                {
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                    _cute_flash.FLASH_TOPOLOGY_KEY: "ws_overlap",
                    _cute_flash.FLASH_USE_2CTA_KEY: True,
                    _cute_flash.FLASH_CGA2_LOCAL_KEY: True,
                    _cute_flash.FLASH_CLC_KEY: True,
                    _cute_flash.FLASH_LOCAL_TMA_PARTITION_KEY: True,
                    _cute_flash.FLASH_TENSOR_4D_TMA_KEY: True,
                },
                dtype=torch.float16,
            )
            self.assertEqual(family_wins.pipeline_family, "fa4")

            odd_kv = resolve_flash_config(
                64,
                511,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: ("fa4_clc_local_tma_4d")},
                dtype=torch.float16,
            )
            self.assertEqual(odd_kv.pipeline_family, "ws_overlap")
            bf16_2cta = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta_tma_4d"},
                dtype=torch.bfloat16,
            )
            self.assertEqual(bf16_2cta.pipeline_family, "fa4_2cta")
            self.assertTrue(bf16_2cta.use_2cta_instrs)
            self.assertFalse(bf16_2cta.tensor_4d_tma)
            causal_clc = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: ("fa4_clc_local_tma_4d")},
                dtype=torch.float16,
                is_causal=True,
            )
            self.assertEqual(causal_clc.pipeline_family, "fa4")

            legacy_clc = resolve_flash_config(
                64,
                1024,
                {
                    _cute_flash.FLASH_TOPOLOGY_KEY: "fa4",
                    _cute_flash.FLASH_CLC_KEY: True,
                },
            )
            family_clc = resolve_flash_config(
                64,
                1024,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_clc"},
            )
            self.assertEqual(legacy_clc, family_clc)
            self.assertEqual(family_clc.clc_heads_per_batch, 0)
            self.assertEqual(family_clc.clc_stages, 2)
            clc_fragments = _cute_flash.flash_autotune_fragments(
                64,
                1024,
                pipeline_family_override="fa4_clc",
            )
            self.assertEqual(
                clc_fragments[_cute_flash.FLASH_CLC_HEADS_PER_BATCH_KEY].default(),
                1,
            )

            base = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4"},
            )
            with_legacy_values = resolve_flash_config(
                64,
                512,
                {
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                    _cute_flash.FLASH_Q_TILE_COUNT_KEY: 17,
                    _cute_flash.FLASH_MMA_INTERLEAVE_KEY: 9,
                },
            )
            self.assertEqual(with_legacy_values, base)
            field_names = {field.name for field in dataclasses.fields(base)}
            self.assertIn("q_tile_count", field_names)
            self.assertIn("mma_interleave", field_names)
            self.assertEqual(base.q_tile_count, 2)
            self.assertTrue(base.mma_interleave)

    def test_flash_attention_role_chain_resolution(self) -> None:
        family_key = _cute_flash.FLASH_PIPELINE_FAMILY_KEY
        role_chain_key = _cute_flash.FLASH_ROLE_CHAIN_KEY

        with patch.dict(os.environ, {"HELION_CUTE_FLASH_ROLE_CHAIN": "0"}, clear=True):
            config_enables = resolve_flash_config(
                64,
                512,
                {family_key: "fa4", role_chain_key: True},
            )
            config_disables = resolve_flash_config(
                64,
                512,
                {family_key: "fa4", role_chain_key: False},
            )
        self.assertTrue(config_enables.role_chain)
        self.assertFalse(config_disables.role_chain)

        with patch.dict(os.environ, {"HELION_CUTE_FLASH_ROLE_CHAIN": "1"}, clear=True):
            config_disables = resolve_flash_config(
                64,
                512,
                {family_key: "fa4", role_chain_key: False},
            )
            unsupported_ws = resolve_flash_config(
                64,
                512,
                {family_key: "ws_overlap", role_chain_key: True},
            )
            unsupported_clc = resolve_flash_config(
                64,
                512,
                {family_key: "fa4_clc", role_chain_key: True},
            )
            unsupported_hd128_2cta = resolve_flash_config(
                128,
                512,
                {family_key: "fa4_2cta", role_chain_key: True},
            )
        self.assertFalse(config_disables.role_chain)
        self.assertFalse(unsupported_ws.role_chain)
        self.assertFalse(unsupported_clc.role_chain)
        self.assertFalse(unsupported_hd128_2cta.role_chain)

    def test_flash_attention_sync_and_softmax_controls_normalize(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            fa4 = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4"},
            )
            self.assertEqual(fa4.q_tile_count, 2)
            self.assertTrue(fa4.mma_interleave)
            self.assertEqual(fa4.wait_hint, 10_000_000)
            self.assertEqual(fa4.exp2_packet, "1x1")
            self.assertEqual(fa4.stat_transport, "single")

            ws = resolve_flash_config(
                64,
                512,
                {
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "ws_overlap",
                    _cute_flash.FLASH_Q_TILE_COUNT_KEY: 17,
                    _cute_flash.FLASH_MMA_INTERLEAVE_KEY: True,
                    _cute_flash.FLASH_WAIT_HINT_KEY: 0,
                    _cute_flash.FLASH_EXP2_PACKET_KEY: "8x2",
                    _cute_flash.FLASH_STAT_TRANSPORT_KEY: "single",
                },
            )
            self.assertEqual(ws.q_tile_count, 1)
            self.assertFalse(ws.mma_interleave)
            self.assertEqual(ws.wait_hint, 10_000_000)
            self.assertEqual(ws.exp2_packet, "1x1")
            self.assertEqual(ws.stat_transport, "ring2")

            two_cta = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta"},
            )
            self.assertEqual(two_cta.exp2_packet, "8x2")
            bf16_fa4 = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4"},
                dtype=torch.bfloat16,
            )
            self.assertEqual(bf16_fa4.exp2_packet, "1x1")
            bf16_two_cta = resolve_flash_config(
                64,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta"},
                dtype=torch.bfloat16,
            )
            self.assertEqual(bf16_two_cta.exp2_packet, "8x2")
            hd128_two_cta = resolve_flash_config(
                128,
                512,
                {_cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta"},
            )
            self.assertEqual(hd128_two_cta.exp2_packet, "1x1")

            tuned = resolve_flash_config(
                64,
                512,
                {
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                    _cute_flash.FLASH_MMA_INTERLEAVE_KEY: False,
                    _cute_flash.FLASH_WAIT_HINT_KEY: 0,
                    _cute_flash.FLASH_EXP2_PACKET_KEY: "8x2",
                    _cute_flash.FLASH_STAT_TRANSPORT_KEY: "ring2",
                },
            )
            self.assertFalse(tuned.mma_interleave)
            self.assertEqual(tuned.wait_hint, 0)
            self.assertEqual(tuned.exp2_packet, "8x2")
            self.assertEqual(tuned.stat_transport, "ring2")

            causal = resolve_flash_config(
                64,
                512,
                {
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                    _cute_flash.FLASH_STAT_TRANSPORT_KEY: "single",
                },
                is_causal=True,
            )
            self.assertEqual(causal.stat_transport, "ring2")

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_Q_TILE_COUNT": "legacy-nonnumeric",
                "HELION_CUTE_FLASH_MMA_PTX": "0",
            },
            clear=True,
        ):
            inactive = resolve_flash_config(
                64,
                512,
                {
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
                    _cute_flash.FLASH_Q_TILE_COUNT_KEY: "also-ignored",
                    _cute_flash.FLASH_MMA_INTERLEAVE_KEY: False,
                    _cute_flash.FLASH_SOFTMAX_DISC_KEY: False,
                    _cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: False,
                    _cute_flash.FLASH_STAT_TRANSPORT_KEY: "ring2",
                },
            )
        self.assertEqual(inactive.q_tile_count, 2)
        self.assertTrue(inactive.mma_interleave)
        self.assertEqual(inactive.stat_transport, "ring2")
        self.assertTrue(inactive.split_p_arrive)

    def test_flash_attention_fa4_persistent_config_overrides_env(self) -> None:
        with patch.dict(os.environ, {"HELION_CUTE_FLASH_PERSISTENT": "1"}, clear=True):
            cfg = resolve_flash_config(
                64,
                512,
                {
                    "cute_flash_topology": "fa4",
                    "cute_flash_persistent": False,
                },
            )
        self.assertFalse(cfg.persistent)

    def test_flash_config_from_config_forwards_shape_context(self) -> None:
        config = {"cute_flash_topology": "fa4"}

        with patch.dict(os.environ, {}, clear=True):
            causal_cfg = _cute_flash.flash_config_from_config(
                config,
                64,
                64,
                is_causal=True,
            )
            self.assertFalse(causal_cfg.persistent)
            # 0 names FA4's L2-sized launch group (sized by the emitter).
            self.assertEqual(causal_cfg.causal_lpt_swizzle, 0)

            dense_cfg = _cute_flash.flash_config_from_config(
                config,
                64,
                64,
                is_causal=False,
            )
            self.assertTrue(dense_cfg.persistent)
            self.assertEqual(dense_cfg.causal_lpt_swizzle, 0)

            fp32_cfg = _cute_flash.flash_config_from_config(
                config,
                64,
                64,
                dtype=torch.float32,
            )
            self.assertEqual(fp32_cfg.rescale_threshold, 0.0)

    def test_flash_attention_sparse_prefers_packed_reduce(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            sparse_default = resolve_flash_config(
                64,
                2,
                prefer_packed_reduce=True,
            )
        self.assertTrue(sparse_default.packed_reduce)

        with patch.dict(
            os.environ,
            {"HELION_CUTE_FLASH_PACKED_REDUCE": "0"},
            clear=True,
        ):
            sparse_env_override = resolve_flash_config(
                64,
                2,
                prefer_packed_reduce=True,
            )
        self.assertTrue(sparse_env_override.packed_reduce)

        sparse_config_override = resolve_flash_config(
            64,
            2,
            {"cute_flash_packed_reduce": False},
            prefer_packed_reduce=True,
        )
        self.assertTrue(sparse_config_override.packed_reduce)

    def test_flash_attention_small_biased_config_overrides(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(resolve_flash_config(64, 1).small_biased)

        cfg = resolve_flash_config(
            64,
            1,
            {_cute_flash.FLASH_SMALL_BIASED_KEY: False},
            small_biased_candidate=True,
        )
        self.assertFalse(cfg.small_biased)

    def test_flash_attention_single_kv_defaults_to_one_kv_stage(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = resolve_flash_config(64, 1, {"cute_flash_topology": "ws_overlap"})
        self.assertEqual(cfg.s_stage, 1)
        self.assertEqual(cfg.kv_stage, 1)

    def test_flash_attention_fa4_causal_lpt_swizzle_overrides(self) -> None:
        self.assertEqual(resolve_flash_config(64, 64).causal_lpt_swizzle, 0)
        short_causal = resolve_flash_config(64, 2, is_causal=True)
        self.assertEqual(short_causal.e2e_offset, 2)
        self.assertTrue(short_causal.packed_reduce)
        # The default names FA4's L2-sized group (0) at every length; the
        # emitter sizes it from the sequence.
        for num_kv, l2_group in ((2, 512), (64, 16), (512, 2)):
            with self.subTest(num_kv=num_kv):
                self.assertEqual(
                    resolve_flash_config(64, num_kv, is_causal=True).causal_lpt_swizzle,
                    0,
                )
                self.assertEqual(
                    _cute_flash.flash_causal_lpt_l2_swizzle(64, num_kv), l2_group
                )

        with patch.dict(
            os.environ,
            {
                "HELION_CUTE_FLASH_TOPOLOGY": "fa4",
                "HELION_CUTE_FLASH_CAUSAL_LPT_SWIZZLE": "8",
            },
            clear=True,
        ):
            self.assertEqual(
                resolve_flash_config(64, 64, is_causal=True).causal_lpt_swizzle,
                8,
            )
            self.assertEqual(resolve_flash_config(64, 64).causal_lpt_swizzle, 0)

        cfg = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_causal_lpt_swizzle": 16,
            },
            is_causal=True,
        )
        self.assertEqual(cfg.causal_lpt_swizzle, 16)
        # An explicit group is clamped to the grid; a negative one is the default.
        clamped = resolve_flash_config(
            64,
            64,
            {
                "cute_flash_topology": "fa4",
                "cute_flash_causal_lpt_swizzle": 16,
            },
            num_bh=8,
            is_causal=True,
        )
        self.assertEqual(clamped.causal_lpt_swizzle, 8)
        negative = resolve_flash_config(
            64,
            16,
            {"cute_flash_topology": "fa4", "cute_flash_causal_lpt_swizzle": -1},
            dtype=torch.bfloat16,
            num_bh=64,
            is_causal=True,
        )
        self.assertEqual(negative.causal_lpt_swizzle, 0)

    def test_flash_causal_lpt_l2_group_follows_fa4(self) -> None:
        """FA4's rule: the largest power of two of batch-heads whose K/V heads
        (``seq_k * 2 * head_dim`` elements; ``kv_group`` query heads share one)
        fit 50 MB, clamped to the grid."""
        l2 = _cute_flash.flash_causal_lpt_l2_swizzle
        # hd64 b4h16: 0.5 / 1 / 2 MB per K/V head at s2048 / s4096 / s8192.
        self.assertEqual(l2(64, 16, num_bh=64), 64)
        self.assertEqual(l2(64, 32, num_bh=64), 32)
        self.assertEqual(l2(64, 64, num_bh=64), 16)
        # hd128, 32 query heads over 8 K/V heads (b4): 1 MB per K/V head at
        # s2048 fits 32 K/V heads = 128 batch-heads, the whole grid.
        self.assertEqual(l2(128, 16, kv_group=4, num_bh=128), 128)
        self.assertEqual(l2(128, 32, kv_group=4, num_bh=128), 64)
        self.assertEqual(l2(128, 64, kv_group=4, num_bh=128), 32)
        # Four-byte elements halve the group; the grid clamps.
        self.assertEqual(l2(64, 16, elem_bytes=4, num_bh=64), 32)
        self.assertEqual(l2(64, 16, num_bh=12), 12)
        self.assertEqual(l2(64, 16, num_bh=1), 1)
        # A K/V head larger than the budget still runs one head per group.
        self.assertEqual(l2(128, 4096), 1)
        self.assertEqual(l2(128, 4096, kv_group=8), 8)
        # The group is a power of two of batch-heads (a legal fragment choice)
        # even when the query heads per K/V head are not: 3 x 100 heads -> 256,
        # or the grid when that is smaller.
        self.assertEqual(l2(64, 16, kv_group=3), 256)
        self.assertEqual(l2(64, 16, kv_group=3, num_bh=192), 192)

    def test_flash_fa4_stat_handoff_layout_is_thread_fastest(self) -> None:
        """The softmax -> correction handoff slots stride threads by one word.

        The default column-major ``(slots, stages, 128)`` layout put consecutive
        threads 16 bytes apart, a 4-way shared-memory bank conflict on every
        alpha publish and read of the ring handoff."""
        with patch.dict(os.environ, {}, clear=True):
            cfg = resolve_flash_config(
                64,
                16,
                {"cute_flash_topology": "fa4"},
                dtype=torch.bfloat16,
                num_bh=64,
                is_causal=True,
                standard_causal_output=True,
            )
        self.assertEqual(cfg.stat_transport, "ring2")
        body = _cute_flash.emit_flash_fa4_device_body(
            cast("DeviceFunction", None),
            head_dim=64,
            num_kv=16,
            sequence_extent=16 * 128,
            num_bh=64,
            total_tiles=64 * 8,
            cfg=cfg,
            has_lse=False,
            io_dtype="cutlass.BFloat16",
            score_plan=causal_score_plan(64),
        )
        source = "\n".join(ast.unparse(stmt) for stmt in body)
        self.assertIn(
            "storage.sScale.get_tensor(cute.make_layout((2, 2, 128), "
            "stride=(256, 128, 1)))",
            source,
        )
        self.assertIn(
            "flash_scale_t[flash_s_corr_prod_index, 0, flash_local_tidx]", source
        )

    def test_flash_causal_lpt_group_is_sized_by_the_emitter(self) -> None:
        """The resolved config keeps the length-invariant name 0; the fa4 body
        decodes the grid with the L2-sized group of its own sequence."""

        def decode(head_dim, num_kv, num_bh, config, *, kv_group=1):
            with patch.dict(os.environ, {}, clear=True):
                cfg = resolve_flash_config(
                    head_dim,
                    num_kv,
                    {"cute_flash_topology": "fa4", **config},
                    dtype=torch.bfloat16,
                    num_bh=num_bh,
                    is_causal=True,
                    standard_causal_output=True,
                )
            body = _cute_flash.emit_flash_fa4_device_body(
                cast("DeviceFunction", None),
                head_dim=head_dim,
                num_kv=num_kv,
                sequence_extent=num_kv * 128,
                num_bh=num_bh,
                total_tiles=num_bh * (num_kv // 2),
                cfg=cfg,
                has_lse=False,
                io_dtype="cutlass.BFloat16",
                score_plan=dataclasses.replace(
                    causal_score_plan(head_dim), kv_group=kv_group
                ),
            )
            source = "\n".join(ast.unparse(stmt) for stmt in body)
            (group,) = re.findall(r"flash_m_pair_raw = flash_lpt_mod // (\d+)", source)
            return cfg.causal_lpt_swizzle, int(group)

        self.assertEqual(decode(64, 16, 64, {}), (0, 64))
        self.assertEqual(decode(64, 32, 64, {}), (0, 32))
        self.assertEqual(decode(64, 64, 64, {}), (0, 16))
        self.assertEqual(decode(128, 16, 128, {}, kv_group=4), (0, 128))
        self.assertEqual(
            decode(64, 64, 64, {"cute_flash_causal_lpt_swizzle": 1}), (1, 1)
        )
        self.assertEqual(
            decode(64, 16, 64, {"cute_flash_causal_lpt_swizzle": 8}), (8, 8)
        )
        # The whole grid is one group at a tiny sequence.
        self.assertEqual(decode(64, 2, 12, {}), (0, 12))

    def test_flash_causal_lpt_l2_shift_halves_the_l2_sized_group(self) -> None:
        """``cute_flash_causal_lpt_l2_shift`` halves FA4's L2 budget behind the
        L2-sized group (0): the resolved config keeps the length-invariant
        value and the fa4 body decodes the grid with the halved group."""
        l2 = _cute_flash.flash_causal_lpt_l2_swizzle
        # The (192, 128) pair at s2048: 32 batch-heads at FA4's budget, 16 at half.
        self.assertEqual(l2(192, 16, num_bh=64, head_dim_v=128), 32)
        self.assertEqual(l2(192, 16, num_bh=64, head_dim_v=128, l2_shift=1), 16)
        self.assertEqual(l2(64, 16, num_bh=64, l2_shift=1), 32)
        self.assertEqual(l2(64, 64, num_bh=64, l2_shift=1), 8)
        # Clamped to the grid before and after the halving.
        self.assertEqual(l2(64, 2, num_bh=12, l2_shift=1), 12)

        def resolve(config, **kwargs):
            with patch.dict(os.environ, {}, clear=True):
                return resolve_flash_config(
                    192,
                    16,
                    {"cute_flash_topology": "fa4", **config},
                    dtype=torch.bfloat16,
                    num_bh=64,
                    is_causal=True,
                    standard_causal_output=True,
                    head_dim_v=128,
                    **kwargs,
                )

        self.assertEqual(resolve({}).causal_lpt_l2_shift, 0)
        shifted = resolve({"cute_flash_causal_lpt_l2_shift": 1})
        self.assertEqual(
            (shifted.causal_lpt_swizzle, shifted.causal_lpt_l2_shift), (0, 1)
        )
        # Out-of-range values clamp to the legal halvings.
        self.assertEqual(
            resolve({"cute_flash_causal_lpt_l2_shift": 3}).causal_lpt_l2_shift, 1
        )
        self.assertEqual(
            resolve({"cute_flash_causal_lpt_l2_shift": -1}).causal_lpt_l2_shift, 0
        )
        # An explicit group is not budget-sized: the shift canonicalizes to 0.
        explicit = resolve(
            {"cute_flash_causal_lpt_swizzle": 16, "cute_flash_causal_lpt_l2_shift": 1}
        )
        self.assertEqual(
            (explicit.causal_lpt_swizzle, explicit.causal_lpt_l2_shift), (16, 0)
        )
        with patch.dict(
            os.environ, {"HELION_CUTE_FLASH_CAUSAL_LPT_L2_SHIFT": "1"}, clear=True
        ):
            self.assertEqual(
                resolve_flash_config(
                    192,
                    16,
                    {"cute_flash_topology": "fa4"},
                    dtype=torch.bfloat16,
                    num_bh=64,
                    is_causal=True,
                    standard_causal_output=True,
                    head_dim_v=128,
                ).causal_lpt_l2_shift,
                1,
            )
            # The dense grid has no launch group to size.
            self.assertEqual(
                resolve_flash_config(
                    192,
                    16,
                    {"cute_flash_topology": "fa4"},
                    dtype=torch.bfloat16,
                    num_bh=64,
                    head_dim_v=128,
                ).causal_lpt_l2_shift,
                0,
            )

        def decode(config):
            cfg = resolve(config)
            body = _cute_flash.emit_flash_fa4_device_body(
                cast("DeviceFunction", None),
                head_dim=192,
                num_kv=16,
                sequence_extent=16 * 128,
                num_bh=64,
                total_tiles=64 * 8,
                cfg=cfg,
                has_lse=False,
                io_dtype="cutlass.BFloat16",
                score_plan=dataclasses.replace(causal_score_plan(192), head_dim_v=128),
            )
            source = "\n".join(ast.unparse(stmt) for stmt in body)
            (group,) = re.findall(r"flash_m_pair_raw = flash_lpt_mod // (\d+)", source)
            return int(group)

        self.assertEqual(decode({}), 32)
        self.assertEqual(decode({"cute_flash_causal_lpt_l2_shift": 1}), 16)
        self.assertEqual(
            decode(
                {
                    "cute_flash_causal_lpt_swizzle": 32,
                    "cute_flash_causal_lpt_l2_shift": 1,
                }
            ),
            32,
        )

    def test_flash_pruned_lpt_group_follows_the_causal_rule(self) -> None:
        """The pruned masks share the causal reversed-pair order: their launch
        group is searched like the causal one and the fa4 body sizes the
        default (0) with FA4's L2 rule; the document-id kind too."""
        from helion._compiler.cute.attention_plan import SLIDING_WINDOW_MASK_KIND
        from helion._compiler.cute.attention_plan import AttentionScoreModifier

        window_plan = dataclasses.replace(
            causal_score_plan(64),
            modifiers=(
                AttentionScoreModifier(SLIDING_WINDOW_MASK_KIND, window_size=1024),
            ),
        )

        def decode(num_kv, num_bh, config):
            with patch.dict(os.environ, {}, clear=True):
                cfg = resolve_flash_config(
                    64,
                    num_kv,
                    {"cute_flash_pipeline_family": "fa4", **config},
                    dtype=torch.bfloat16,
                    num_bh=num_bh,
                    has_kv_tile_pruning=True,
                    standard_causal_output=True,
                )
            body = _cute_flash.emit_flash_fa4_device_body(
                cast("DeviceFunction", None),
                head_dim=64,
                num_kv=num_kv,
                sequence_extent=num_kv * 128,
                num_bh=num_bh,
                total_tiles=num_bh * (num_kv // 2),
                cfg=cfg,
                has_lse=False,
                io_dtype="cutlass.BFloat16",
                score_plan=window_plan,
            )
            source = "\n".join(ast.unparse(stmt) for stmt in body)
            (group,) = re.findall(r"flash_m_pair_raw = flash_lpt_mod // (\d+)", source)
            return cfg.causal_lpt_swizzle, int(group)

        self.assertEqual(decode(16, 64, {}), (0, 64))
        self.assertEqual(decode(64, 64, {}), (0, 16))
        self.assertEqual(decode(64, 64, {"cute_flash_causal_lpt_swizzle": 1}), (1, 1))
        self.assertEqual(decode(64, 64, {"cute_flash_causal_lpt_swizzle": 8}), (8, 8))
        with patch.dict(os.environ, {}, clear=True):
            fragments = _cute_flash.flash_autotune_fragments(
                64, 64, num_bh=64, dtype=torch.bfloat16, has_kv_tile_pruning=True
            )
        swizzle = fragments[_cute_flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY]
        assert isinstance(swizzle, EnumFragment)
        self.assertEqual(swizzle.default(), 0)
        self.assertEqual(set(swizzle.search_choices or ()), {0, 1, 64})

    def test_flash_causal_lpt_fragment_searches_serial_l2_and_grid(self) -> None:
        fragments = _cute_flash.flash_autotune_fragments(
            64,
            64,
            num_bh=64,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
        )
        swizzle = fragments[_cute_flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY]
        assert isinstance(swizzle, EnumFragment)
        # 0 names FA4's L2-sized group (sized by the emitter per sequence, so
        # the surface stays length-invariant), 1 the serial order, 64 the grid.
        self.assertEqual(swizzle.default(), 0)
        self.assertEqual(set(swizzle.search_choices or ()), {0, 1, 64})
        # Explicit powers of two up to the grid stay legal identities.
        self.assertEqual(set(swizzle.choices), {0, 1, 2, 4, 8, 16, 32, 64})
        # The L2-sized group is searched at FA4's budget and at half of it.
        shift = fragments[_cute_flash.FLASH_CAUSAL_LPT_L2_SHIFT_KEY]
        assert isinstance(shift, EnumFragment)
        self.assertEqual(shift.default(), 0)
        self.assertEqual(set(shift.search_choices or ()), {0, 1})
        grouped = _cute_flash.flash_autotune_fragments(
            128,
            16,
            num_bh=128,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
        )
        grouped_swizzle = grouped[_cute_flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY]
        assert isinstance(grouped_swizzle, EnumFragment)
        self.assertEqual(grouped_swizzle.default(), 0)
        self.assertEqual(set(grouped_swizzle.search_choices or ()), {0, 1, 128})
        dense = _cute_flash.flash_autotune_fragments(
            64, 64, num_bh=64, dtype=torch.bfloat16, standard_dense_output=True
        )
        dense_swizzle = dense[_cute_flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY]
        assert isinstance(dense_swizzle, EnumFragment)
        self.assertEqual(dense_swizzle.search_choices, (0,))
        dense_shift = dense[_cute_flash.FLASH_CAUSAL_LPT_L2_SHIFT_KEY]
        assert isinstance(dense_shift, EnumFragment)
        self.assertEqual(dense_shift.search_choices, (0,))

    def test_flash_attention_binds_qkv_by_graph_operands(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        code, out = code_and_output(
            cute_dense_attention_v_loaded_before_k,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code))
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_fires_on_unscaled_qk(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        # Unscaled ``exp2(qk - m)`` now fires flash with ``qk_scale_log2 = 1.0``
        # (equivalent to ``softmax(qk * ln(2))``).
        code_unscaled, out_unscaled = code_and_output(
            cute_dense_attention_unscaled_qk,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        self.assertTrue(_flash_fired(code_unscaled))
        expected_unscaled = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, scale=math.log(2.0)
        )
        torch.testing.assert_close(
            out_unscaled, expected_unscaled, atol=2e-2, rtol=2e-2
        )

    def test_flash_attention_declines_noncanonical_score_dataflow(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        for kernel in (
            cute_dense_attention_fp16_qk,
            cute_dense_attention_post_center_scale,
            cute_dense_attention_shifted_q,
            cute_dense_attention_shifted_v,
            cute_dense_attention_shifted_k,
            cute_dense_attention_shifted_q_and_out,
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                bound = kernel.bind((q, k, v))
                code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
                self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_noncanonical_online_recurrence(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        for kernel in (
            cute_dense_attention_no_final_divide,
            cute_dense_attention_no_alpha_rescale,
            cute_dense_attention_post_l_update,
            cute_dense_attention_post_acc_update,
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                bound = kernel.bind((q, k, v))
                code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
                self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_empty_batch(self) -> None:
        q, k, v = (
            torch.empty(0, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_dense_attention.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_unrelated_fp32_tile_output(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_dense_attention_with_aux.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))
        _code, (out, aux) = code_and_output(
            cute_dense_attention_with_aux,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(aux, torch.zeros_like(aux))

    def test_flash_attention_declines_lse_plus_unrelated_fp32_output(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_dense_attention_with_lse_and_aux.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_log_aux_output(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_dense_attention_with_log_aux.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))

    def test_flash_attention_declines_3d_aux_output(self) -> None:
        q, k, v = (
            torch.randn(2, 8, 256, 64, dtype=torch.float16, device=DEVICE)
            for _ in range(3)
        )
        bound = cute_dense_attention_with_3d_aux.bind((q, k, v))
        code = bound.to_code(helion.Config(block_sizes=[1, 128, 128]))
        self.assertFalse(_flash_fired(code))
        _code, (out, aux) = code_and_output(
            cute_dense_attention_with_3d_aux,
            (q, k, v),
            block_sizes=[1, 128, 128],
        )
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(aux, expected, atol=1e-2, rtol=1e-2)

    def test_flash_attention_declines_unsafe_configs(self) -> None:
        """The detector must NOT fire flash for configs the dense tensor-core
        kernel cannot honor -- otherwise a default-on gate silently miscomputes.
        Each case below produced a WRONG result when it (previously) fired."""

        def fired(kernel, args, **cfg):
            code, _ = code_and_output(kernel, args, **cfg)
            return _flash_fired(code)

        f16 = {"dtype": torch.float16, "device": DEVICE}

        def sq(seq, hd=64):
            return tuple(torch.randn(2, 8, seq, hd, **f16) for _ in range(3))

        # fp32 operands (kernel hardcodes fp16).
        fp32 = tuple(
            torch.randn(2, 8, 256, 64, dtype=torch.float32, device=DEVICE)
            for _ in range(3)
        )
        self.assertFalse(
            fired(cute_dense_attention, fp32, block_sizes=[1, 128, 128]),
            "fp32 must not fire flash",
        )
        # Non-square (cross-attention): num_kv would use the query length.
        nonsq = (
            torch.randn(2, 8, 256, 64, **f16),
            torch.randn(2, 8, 128, 64, **f16),
            torch.randn(2, 8, 128, 64, **f16),
        )
        self.assertFalse(
            fired(cute_dense_attention, nonsq, block_sizes=[1, 128, 128]),
            "non-square must not fire flash",
        )
        # Non-128 tiles: the flash surface pins the tiles to its 128x128
        # envelope, so a provided 64x64 config is normalized onto the pin
        # (``BlockSizeSpec.pin_structurally``) and the fused kernel runs
        # over 128-row tiles rather than the scalar lowering over 64-row ones.
        sq_args = sq(256)
        code, out = code_and_output(
            cute_dense_attention, sq_args, block_sizes=[1, 64, 64]
        )
        self.assertTrue(_flash_fired(code), "pinned tiles normalize onto 128x128")
        torch.testing.assert_close(
            out,
            torch.nn.functional.scaled_dot_product_attention(*sq_args),
            atol=1e-2,
            rtol=1e-2,
        )
        self.assertFalse(
            fired(
                cute_dense_attention,
                sq(256),
                block_sizes=[1, 128, 128],
                loop_orders=[[1, 0]],
            ),
            "non-default loop order must not fire flash",
        )
        self.assertFalse(
            fired(
                cute_dense_attention,
                sq(256),
                block_sizes=[1, 128, 128],
                cute_vector_widths=[1, 2],
            ),
            "non-1 vector widths must not fire flash",
        )
        # Persistent / interleaved pid remaps the program grid.
        self.assertFalse(
            fired(
                cute_dense_attention,
                sq(256),
                block_sizes=[1, 128, 128],
                pid_type="persistent_interleaved",
            ),
            "persistent pid must not fire flash",
        )
        # L2 grouping reorders program ids (flat pid, so this exercises the
        # l2_grouping guard specifically, not the pid guard).
        self.assertFalse(
            fired(
                cute_dense_attention,
                sq(256),
                block_sizes=[1, 128, 128],
                l2_grouping=2,
            ),
            "l2_grouping must not fire flash",
        )

    def test_pointwise_add_three_inputs(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(cute_add3, args)
        x, y, z = args
        torch.testing.assert_close(out, x + y + z)

    def test_pointwise_mul(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(cute_mul, args)
        x, y = args
        torch.testing.assert_close(out, x * y)

    def test_pointwise_relu(self) -> None:
        args = (torch.randn(65, 23, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(cute_relu, args)
        (x,) = args
        torch.testing.assert_close(out, torch.relu(x))

    def test_pointwise_sin(self) -> None:
        args = (torch.randn(65, 23, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(cute_sin, args)
        (x,) = args
        torch.testing.assert_close(out, torch.sin(x))

    def test_pointwise_sigmoid(self) -> None:
        args = (torch.randn(65, 23, device=DEVICE, dtype=HALF_DTYPE),)
        code, out = code_and_output(cute_sigmoid, args)
        (x,) = args
        torch.testing.assert_close(out, torch.sigmoid(x), rtol=1e-3, atol=1e-3)

    def test_pointwise_float64_sigmoid_stays_float64(self) -> None:
        # The fp32 contract (rcp.approx of ex2.approx) has no float64 form; a
        # float64 sigmoid is the IEEE quotient of the float64 exp, as eager
        # computes it, not an fp32 result widened back (about 5e-8 off).
        x = torch.cat(
            [
                torch.linspace(-750.0, 750.0, 4093, dtype=torch.float64),
                torch.randn(4096, dtype=torch.float64) * 8,
                torch.tensor(
                    [float("inf"), float("-inf"), float("nan"), 0.0, -0.0, 1e-300],
                    dtype=torch.float64,
                ),
            ]
        ).to(DEVICE)
        code, out = code_and_output(cute_sigmoid, (x,))
        self.assertIn("cute.math.exp(", code)
        self.assertNotIn("approx=True", code)
        torch.testing.assert_close(
            out, torch.sigmoid(x), rtol=0, atol=0, equal_nan=True
        )

    def test_pointwise_float64_sigmoid_then_multiply_add_compiles(self) -> None:
        # fuse_fma must not contract the float64 sigmoid with the multiply-add:
        # the DSL's fma takes one numeric type, and the Python literals would
        # come in as Float32 beside the Float64 sigmoid.
        x = (torch.randn(4096, dtype=torch.float64) * 8).to(DEVICE)
        code, out = code_and_output(cute_sigmoid_multiply_add, (x,))
        self.assertNotIn("cute.math.fma(", code)
        torch.testing.assert_close(out, torch.sigmoid(x) * 2.0 + 1.0)

    def test_pointwise_chain(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(cute_pointwise_chain, args)
        x, y = args
        expected = torch.sigmoid(torch.sin(torch.relu(x * y)))
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    def test_pointwise_minimum_maximum_uses_native_math(self) -> None:
        cases = (
            (
                torch.tensor(
                    [[float("nan"), -0.0, 1.0]], device=DEVICE, dtype=torch.float32
                ),
                torch.tensor(
                    [[2.0, 0.0, float("nan")]], device=DEVICE, dtype=torch.float32
                ),
            ),
            (
                torch.tensor(
                    [
                        [
                            2**25 - 1,
                            2**25 + 1,
                            -(2**25 - 1),
                            -(2**25 + 1),
                        ]
                    ],
                    device=DEVICE,
                    dtype=torch.int32,
                ),
                torch.tensor(
                    [[2**25, 2**25, -(2**25), -(2**25)]],
                    device=DEVICE,
                    dtype=torch.int32,
                ),
            ),
        )
        for args in cases:
            with self.subTest(dtype=str(args[0].dtype)):
                code, out = code_and_output(cute_minimum_maximum, args)
                expected = torch.minimum(torch.maximum(args[0], args[1]), args[0])
                torch.testing.assert_close(out, expected, equal_nan=True)
                if args[0].is_floating_point():
                    torch.testing.assert_close(
                        torch.signbit(out), torch.signbit(expected)
                    )
                self.assertIn("cute.math.max", code)
                self.assertIn("cute.math.min", code)

    def test_pointwise_sign(self) -> None:
        special = torch.tensor([float("nan"), -0.0, 0.0, float("inf"), -float("inf")])
        cases = (
            torch.cat([special, torch.randn(27)]).to(DEVICE).view(4, 8),
            torch.randn(4, 8, device=DEVICE, dtype=torch.bfloat16),
            torch.randint(-3, 4, (4, 8), device=DEVICE, dtype=torch.int32),
            torch.rand(4, 8, device=DEVICE) > 0.5,
        )
        for x in cases:
            with self.subTest(dtype=str(x.dtype)):
                code, out = code_and_output(cute_sign, (x,))
                # NaN and -0.0 both map to +0, as in torch.sign.
                torch.testing.assert_close(out, torch.sign(x), rtol=0, atol=0)
                if x.is_floating_point():
                    self.assertFalse(torch.signbit(out[out == 0]).any())

    def test_pointwise_rounding(self) -> None:
        special = [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, float("nan"), float("inf")]
        for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.int32):
            with self.subTest(dtype=str(dtype)):
                if dtype.is_floating_point:
                    x = torch.randn(65, 23, device=DEVICE) * 8
                    x[0, : len(special)] = torch.tensor(special)
                    x = x.to(dtype)
                else:
                    x = torch.randint(-100, 100, (65, 23), device=DEVICE, dtype=dtype)
                code, out = code_and_output(cute_rounding, (x,))
                expected = torch.stack(
                    [torch.floor(x), torch.ceil(x), torch.trunc(x), torch.round(x)]
                )
                torch.testing.assert_close(
                    out, expected, rtol=0, atol=0, equal_nan=True
                )
                if dtype.is_floating_point:
                    # torch.round rounds half to even.
                    for name in ("floor", "ceil", "trunc", "roundeven"):
                        self.assertIn(f"cute.math.{name}(", code)

    def test_pointwise_hyperbolic(self) -> None:
        # Domain edges: acosh(x < 1) and atanh(|x| > 1) are NaN, atanh(+-1) is
        # +-inf, sinh/cosh overflow, and NaN/inf propagate.
        special = [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0]
        special += [-1.0, 0.5, 2.0, 1e-4, 100.0, -100.0, 12.0]
        for dtype, tol in (
            (torch.float32, 1e-5),
            (torch.float16, 2e-3),
            (torch.bfloat16, 2e-2),
        ):
            with self.subTest(dtype=str(dtype)):
                x = torch.cat(
                    [
                        torch.tensor(special, device=DEVICE),
                        torch.rand(1000, device=DEVICE) * 2.2 - 1.1,
                        torch.rand(1000, device=DEVICE) * 20 - 10,
                    ]
                ).to(dtype)
                code, out = code_and_output(cute_hyperbolic, (x,))
                expected = torch.stack(
                    [
                        torch.sinh(x),
                        torch.cosh(x),
                        torch.asinh(x),
                        torch.acosh(x),
                        torch.atanh(x),
                    ]
                )
                torch.testing.assert_close(
                    out, expected, rtol=tol, atol=tol, equal_nan=True
                )
                for name in ("sinh", "cosh", "asinh", "acosh", "atanh"):
                    self.assertIn(f"cute.math.{name}(", code)

    def test_pointwise_math_without_cancellation(self) -> None:
        # 1 - erf(x), exp(x) - 1 and log(1 + x) lose every digit for large x
        # (erfc) and tiny x (expm1, log1p); exp(x * ln2) double-rounds exp2.
        tiny = torch.logspace(-30, -2, 512, device=DEVICE)
        x = torch.cat(
            [
                tiny,
                -tiny,
                torch.linspace(-30, 30, 2048, device=DEVICE),
                torch.rand(512, device=DEVICE) - 1.0,
                torch.randn(1024, device=DEVICE) * 3,
            ]
        )
        code, out = code_and_output(cute_cancelling_math, (x,))
        expected = torch.stack(
            [torch.erfc(x), torch.expm1(x), torch.log1p(x), torch.exp2(x)]
        )
        torch.testing.assert_close(out, expected, rtol=1e-6, atol=0, equal_nan=True)
        for name in ("erfc", "expm1", "exp2"):
            self.assertIn(f"cute.math.{name}(", code)
        # On sm_100 the log1p of two lanes pairs by default.
        self.assertTrue("cute.math.log1p(" in code or "_cute_log1p_f32x2(" in code)

    def test_pointwise_hypot_is_eagers(self) -> None:
        # The CUDA math library's hypotf and hypot, eager's: the operands are
        # scaled by a power of two, the sum of their squares is one fma, and
        # fp32 takes its correctly rounded root.  A 16-bit result is the fp32
        # one rounded.  The sum after it is not fused with its last multiply.
        generator = torch.Generator().manual_seed(0)
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                info = torch.finfo(dtype)
                special = torch.tensor(
                    [
                        *(0.0, -0.0, 1.0, -3.0, 4.0, 255.0, 60000.0),
                        *(float("inf"), -float("inf"), float("nan"), -float("nan")),
                        # The largest and the smallest numbers, and subnormals.
                        *(info.max, -info.max, info.max / 2, info.tiny),
                        *(info.tiny / 4, -info.tiny / 64),
                    ],
                    dtype=torch.float64,
                )
                # Multiples (a, b) of the smallest fp32 subnormal with
                # a * a + b * b = n * (n + 1): the root rounds to n + 1 / 2,
                # so the last multiply of the library's hypotf rounds a tie.
                ties = torch.tensor(
                    [[2091.0, 2097.0, 2209.0], [165.0, 189.0, 47.0]],
                    dtype=torch.float64,
                ).mul(2.0**-149)
                # Exponents over the dtype's whole range, the two operands'
                # at most four apart: both squares count in most sums.
                low = math.frexp(info.tiny)[1] - 12
                high = math.frexp(info.max)[1]
                exponent = torch.randint(low, high, (4096,), generator=generator)
                apart = torch.randint(-4, 5, (4096,), generator=generator)
                mantissa = torch.randn(
                    2, 4096, generator=generator, dtype=torch.float64
                )
                x = torch.cat(
                    [
                        special.repeat_interleave(len(special)),
                        ties[0],
                        torch.ldexp(mantissa[0], exponent),
                    ]
                ).to(device=DEVICE, dtype=dtype)
                y = torch.cat(
                    [
                        special.repeat(len(special)),
                        ties[1],
                        torch.ldexp(mantissa[1], exponent + apart),
                    ]
                ).to(device=DEVICE, dtype=dtype)
                code, out = code_and_output(cute_hypot, (x, y))
                expected = torch.hypot(x, y)
                torch.testing.assert_close(
                    out,
                    torch.stack([expected, expected + y]),
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
                self.assertIn("_cute_hypot(", code)

    def test_pointwise_exp_reduces_its_argument_exactly(self) -> None:
        # exp2(x * log2(e)) rounds the product first: 2 + 1.17 |x| ulp, about
        # 60 near the overflow threshold.  Without fast_math exp is libdevice's
        # expf (eager's), within 2 ulp of float64 down to the denormal
        # results, and a float64 exp stays in float64 (with fast_math too:
        # there is no float64 fast form).
        special = [float("nan"), float("inf"), -float("inf"), 0.0, -0.0]
        x = torch.cat(
            [
                torch.tensor(special, device=DEVICE, dtype=torch.float64),
                torch.linspace(-104.0, 89.0, 8192, device=DEVICE, dtype=torch.float64),
            ]
        )
        for kernel, dtype, rtol, atol in (
            # Two ulp of a normal result and of a denormal one.
            (cute_exp, torch.float32, 2.0**-22, 2.0**-148),
            (cute_exp, torch.float64, 2.0**-51, 0.0),
            (cute_exp_fast_math, torch.float64, 2.0**-51, 0.0),
        ):
            with self.subTest(dtype=str(dtype), fast_math=kernel.settings.fast_math):
                value = x.to(dtype)
                code, out = code_and_output(kernel, (value,))
                torch.testing.assert_close(
                    out,
                    torch.exp(value.double()).to(dtype),
                    rtol=rtol,
                    atol=atol,
                    equal_nan=True,
                )
                self.assertIn("cute.math.exp(", code)
                self.assertNotIn("cute.math.exp2(", code)

    def test_pointwise_remainder_and_fmod(self) -> None:
        # remainder takes the divisor's sign (Python), fmod the dividend's (C);
        # CuTe DSL's % is the C one.
        for dtype in (torch.float32, torch.int32, torch.int64):
            with self.subTest(dtype=str(dtype)):
                if dtype.is_floating_point:
                    x = torch.randn(4096, device=DEVICE) * 8
                    y = torch.randn(4096, device=DEVICE) * 3
                    x[:4] = torch.tensor([6.0, -6.0, 0.0, -0.0])
                    y[:4] = torch.tensor([-3.0, 3.0, -3.0, 3.0])
                else:
                    x = torch.randint(-50, 50, (4096,), device=DEVICE, dtype=dtype)
                    y = torch.randint(1, 9, (4096,), device=DEVICE, dtype=dtype)
                    y *= (
                        torch.randint(0, 2, (4096,), device=DEVICE, dtype=dtype) * 2 - 1
                    )
                code, out = code_and_output(cute_modulus, (x, y))
                expected = torch.stack(
                    [
                        torch.remainder(x, y),
                        torch.fmod(x, y),
                        x % -3,
                        torch.fmod(x, -3),
                    ]
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                if dtype.is_floating_point:
                    self.assertTrue(
                        torch.equal(torch.signbit(out), torch.signbit(expected))
                    )
                else:
                    # Only the loaded divisors, which may be zero, are guarded.
                    self.assertEqual(code.count(" != 0 else _cute_join_cast(1, "), 2)

    def test_pointwise_frac(self) -> None:
        # torch.frac decomposes to x - sign(x) * floor(abs(x)), or to
        # x - trunc(x) in newer PyTorch.
        special = [0.5, -2.5, 3.75, -3.75, -0.0, float("nan"), float("inf")]
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=str(dtype)):
                x = torch.randn(65, 23, device=DEVICE) * 8
                x[0, : len(special)] = torch.tensor(special)
                x = x.to(dtype)
                code, out = code_and_output(cute_frac, (x,))
                torch.testing.assert_close(
                    out, torch.frac(x), rtol=0, atol=0, equal_nan=True
                )
                self.assertRegex(code, r"cute\.math\.(floor|trunc)\(")

    def test_rms_norm_uses_native_rsqrt(self) -> None:
        x = torch.randn(8, 32, device=DEVICE, dtype=torch.float32)
        weight = torch.randn(32, device=DEVICE, dtype=torch.float32)
        eps = 1e-5
        code, out = code_and_output(cute_rms_norm, (x, weight, eps), block_size=4)
        x_sq = x * x
        inv_rms = torch.rsqrt(x_sq.mean(dim=-1) + eps)
        expected = x * inv_rms[:, None] * weight
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
        self.assertIn("cute.math.rsqrt", code)
        self.assertNotIn("cute.math.sqrt", code)
        self.assertNotRegex(code, r"1\.0\s*/\s*v_\d+")

    def test_scalar_args_int_and_float(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            3,
            1.25,
        )
        code, out = code_and_output(cute_affine_scalar_args, args)
        x, scale, bias = args
        torch.testing.assert_close(out, x * scale + bias, rtol=1e-5, atol=1e-5)

    def test_kwargs_dispatch(self) -> None:
        x = torch.randn(65, 23, device=DEVICE, dtype=torch.float32)
        out = cute_affine_scalar_args(bias=0.5, scale=2, x=x)
        torch.testing.assert_close(out, x * 2 + 0.5, rtol=1e-5, atol=1e-5)

        normalized_args = cute_affine_scalar_args.normalize_args(
            bias=0.5,
            scale=2,
            x=x,
        )
        code, out_from_positional = code_and_output(
            cute_affine_scalar_args,
            normalized_args,
        )
        torch.testing.assert_close(out_from_positional, out)

    def test_oversized_nd_block_auto_threads_into_lane_loops(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(cute_add, args, block_sizes=[64, 32])
        x, y = args
        torch.testing.assert_close(out, x + y)
        self.assertIn("for lane_", code)

    def test_nd_num_threads(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_add,
            args,
            block_sizes=[64, 32],
            num_threads=[32, 16],
        )
        x, y = args
        torch.testing.assert_close(out, x + y)

    def test_nd_num_threads_not_divisor_raises(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "block size must be divisible by num_threads",
        ):
            # block_size=32 is not divisible by num_threads=64
            code_and_output(
                cute_add,
                args,
                block_sizes=[32, 32],
                num_threads=[64, 16],
            )

    def test_flattened_num_threads(self) -> None:
        args = (
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
            torch.randn(65, 23, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_add,
            args,
            block_sizes=[64, 32],
            flatten_loop=True,
            num_threads=[32, 16],
        )
        x, y = args
        torch.testing.assert_close(out, x + y)
        self.assertIn("block=(512, 1, 1)", code)

    def test_device_loop_num_threads(self) -> None:
        args = (torch.randn(65, 23, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(
            cute_device_loop_add_one,
            args,
            block_sizes=[64, 32],
            num_threads=[32, 16],
        )
        (x,) = args
        torch.testing.assert_close(out, x + 1)
        self.assertIn("for lane_", code)

    def test_flattened_device_loop_num_threads(self) -> None:
        x = torch.randn(8, 65, 23, device=DEVICE, dtype=torch.float32)
        # An output argument keeps the device loop available for flattening.
        args = (x, torch.empty_like(x))
        code, out = code_and_output(
            cute_flattened_device_loop_add_one,
            args,
            block_sizes=[1, 64, 32],
            flatten_loops=[True],
            num_threads=[1, 32, 16],
        )
        torch.testing.assert_close(out, x + 1)
        self.assertIn("for lane_", code)

    def test_oversized_flattened_block_caps_threads(self) -> None:
        """When num_threads is auto and block_size > 1024, the CuTe backend
        falls back to a 1024-thread lane loop rather than raising."""

        @helion.kernel(backend="cute", autotune_effort="none")
        def cute_flattened_identity(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.numel()):
                out[tile] = x[tile]
            return out

        args = (torch.randn(2048, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(cute_flattened_identity, args, block_size=2048)
        torch.testing.assert_close(out, args[0])
        # block_size 2048 with auto threads now lowers to a 1024-thread lane
        # loop (each thread owns two elements).
        self.assertIn("for lane_", code)

    def test_oversized_flattened_block_raises_when_threads_explicit(self) -> None:
        """When num_threads is explicit and exceeds the 1024-per-CTA cap,
        the backend still raises rather than silently downsizing."""

        @helion.kernel(backend="cute", autotune_effort="none")
        def cute_flattened_identity(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.numel()):
                out[tile] = x[tile]
            return out

        args = (torch.randn(2048, device=DEVICE, dtype=torch.float32),)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "thread block too large for cute kernel"
        ):
            code_and_output(
                cute_flattened_identity, args, block_size=2048, num_threads=[2048]
            )

    def test_reduction_num_threads(self) -> None:
        args = (torch.randn(129, 130, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(
            cute_row_sum,
            args,
            block_sizes=[64],
            num_threads=[32],
        )
        (x,) = args
        torch.testing.assert_close(out, x.sum(-1), rtol=1e-4, atol=1e-4)
        self.assertIn("for lane_", code)

    def test_looped_reduction_num_threads(self) -> None:
        args = (torch.randn(129, 130, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(
            cute_row_sum,
            args,
            block_sizes=[64],
            reduction_loop=16,
            num_threads=[32],
        )
        (x,) = args
        torch.testing.assert_close(out, x.sum(-1), rtol=1e-4, atol=1e-4)
        self.assertIn("for lane_", code)

    def test_looped_reduction_uses_per_thread_lanes(self) -> None:
        args = (torch.randn(16, 4096, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(
            cute_row_sum,
            args,
            block_sizes=[1],
            reduction_loop=2048,
            num_warps=4,
        )
        (x,) = args
        torch.testing.assert_close(out, x.sum(-1), rtol=1e-4, atol=1e-4)
        self.assertIn("_REDUCTION_BLOCK_1 = 2048", code)
        self.assertIn("for reduction_lane_1 in range(2)", code)
        self.assertIn("_cute_grouped_reduce_shared_two_stage", code)
        self.assertIn("group_span=1024", code)
        self.assertIn("block=(1024, 1, 1)", code)

    def test_cute_vector_widths_partitions_lane_extent(self) -> None:
        """cute_vector_widths=[V] partitions the lane extent into
        outer x inner=V, so the consume sweep walks each V-chunk via a
        constexpr V-loop and the per-thread base stride becomes V."""
        args = (torch.randn(2, 16384, device=DEVICE, dtype=torch.float32) + 2.0,)
        code_v1, _ = code_and_output(
            cute_normalize_by_sum,
            args,
            block_sizes=[1],
            reduction_loop=8192,
        )
        code_v4, _ = code_and_output(
            cute_normalize_by_sum,
            args,
            block_sizes=[1],
            reduction_loop=8192,
            cute_vector_widths=[4],
        )
        # V=1 baseline: no constexpr V-loop, no per-thread V-stride.
        self.assertNotIn("cutlass.range_constexpr(4)", code_v1)
        self.assertNotIn("thread_idx()[0]) * 4", code_v1)
        # V=4: the consume sweep emits a constexpr V-loop and the per-thread
        # base index is offset by ``thread_idx * V``.
        self.assertIn("cutlass.range_constexpr(4)", code_v4)
        self.assertIn("thread_idx()[0]) * 4", code_v4)

    def test_bf16_unroll_mode_emits_uint16_vec_load_and_bitcast(self) -> None:
        """For a bf16 reduction with an explicit fp32 cast, the 'unroll' vec
        mode loads each V-chunk as a Uint16 vector and bitcasts each lane
        back to bf16 via cutlass.Uint16(...).bitcast(cutlass.BFloat16)."""
        args = (torch.randn(2, 16384, device=DEVICE, dtype=torch.bfloat16) + 2.0,)
        code, out = code_and_output(
            cute_normalize_by_sum_fp32_cast,
            args,
            block_sizes=[1],
            reduction_loop=8192,
            cute_vector_widths=[4],
        )
        (x,) = args
        expected = (x.float() / x.float().sum(-1, keepdim=True)).to(x.dtype)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
        self.assertIn("ir.VectorType.get([4], cutlass.Uint16.mlir_type)", code)
        self.assertIn(".bitcast(cutlass.BFloat16)", code)

    def test_fp32_unroll_mode_emits_uint32_vec_load_and_bitcast(self) -> None:
        """A pure-fp32 reduction with V=4 loads each V-chunk as a Uint32
        vector and bitcasts each lane back to fp32.  Regression test: the
        retired explicit-vec mode emitted vec-lattice indexing with SCALAR
        loads for this exact config (its load-side gate never matched aten
        reduction targets), silently reading 1/V of each row."""
        args = (torch.randn(2, 16384, device=DEVICE, dtype=torch.float32) + 2.0,)
        code, out = code_and_output(
            cute_normalize_by_sum,
            args,
            block_sizes=[1],
            reduction_loop=8192,
            cute_vector_widths=[4],
        )
        (x,) = args
        expected = x / x.sum(-1, keepdim=True)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        self.assertIn("ir.VectorType.get([4], cutlass.Uint32.mlir_type)", code)
        self.assertIn(".bitcast(cutlass.Float32)", code)

    def test_two_pass_load_fusion_shape_b_wide_chunk(self) -> None:
        """Shape B: V=1 wide-chunk reduction emits a lane loop inside the
        outer offset loop, and the fuser caches loaded x values across the
        reduce and consume sweeps."""
        args = (torch.randn(2, 16384, device=DEVICE, dtype=torch.float32) + 2.0,)
        code, out = code_and_output(
            cute_normalize_by_sum,
            args,
            block_sizes=[1],
            reduction_loop=8192,
            cute_reduction_reloads=["register"],
        )
        (x,) = args
        expected = x / x.sum(-1, keepdim=True)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        # The fuser allocates a fragment and rewrites the consume sweep's
        # load to read from the cache.
        self.assertIn("cute.make_rmem_tensor", code)
        self.assertIn("_fuse_cache_0", code)

    def test_two_pass_load_fusion_shape_c_vec_unroll(self) -> None:
        """Shape C: V>1 unroll mode hoists a Uint16 vec load above the
        constexpr V-loop; the fuser recognises the vec hoist and caches
        cache_size * V scalar slots across the two sweeps."""
        args = (torch.randn(2, 16384, device=DEVICE, dtype=torch.bfloat16) + 2.0,)
        code, out = code_and_output(
            cute_normalize_by_sum_fp32_cast,
            args,
            block_sizes=[1],
            reduction_loop=8192,
            cute_vector_widths=[4],
            cute_reduction_reloads=["register"],
        )
        (x,) = args
        expected = (x.float() / x.float().sum(-1, keepdim=True)).to(x.dtype)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
        self.assertIn("cute.make_rmem_tensor", code)
        self.assertIn("_fuse_cache_0", code)

    def test_strided_threaded_block_reduction(self) -> None:
        args = (torch.randn(4, 16, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(cute_row_centered, args, block_sizes=[2, 8, 8])
        (x,) = args
        expected = x - x.mean(dim=1, keepdim=True)
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
        self.assertIn("block=(2, 8, 1)", code)

    def test_strided_threaded_block_reduction_non_sum(self) -> None:
        args = (torch.rand(4, 16, device=DEVICE, dtype=torch.float32) + 0.5,)
        (x,) = args
        cases = [
            (cute_row_max, torch.amax(x.to(torch.float32), dim=1)),
            (cute_row_min, torch.amin(x.to(torch.float32), dim=1)),
            (cute_row_prod, torch.prod(x.to(torch.float32), dim=1)),
        ]
        for kernel, expected in cases:
            with self.subTest(kernel=kernel.__name__):
                _code, out = code_and_output(kernel, args, block_sizes=[2, 8])
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_direct_shared_tree_reduce_helpers_non_sum(self) -> None:
        x = torch.rand(3, 16, device=DEVICE, dtype=torch.float32) + 0.5
        cases = [
            (
                cute_shared_tree_reduce_max,
                torch.amax(x.to(torch.float32), dim=1),
            ),
            (
                cute_shared_tree_reduce_min,
                torch.amin(x.to(torch.float32), dim=1),
            ),
            (
                cute_shared_tree_reduce_prod,
                torch.prod(x.to(torch.float32), dim=1),
            ),
        ]
        for kernel, expected in cases:
            with self.subTest(kernel=kernel.__name__):
                out = torch.empty_like(expected)
                default_cute_launcher(kernel, (1,), x, out, block=(3, 16, 1))
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_threads_with_one_lane_do_not_add_to_a_shared_tree_twice(self) -> None:
        """The launch can have an axis that the tree's lane leaves out, as for an
        ``hl.arange`` of another loop.  Each thread along it adds up the same values: here
        16 for each of 3 x 16 lanes.  They read their sum back from shared memory, and a
        third of the sums were wrong."""
        x = torch.randint(1, 100, (4096, 3, 16), device=DEVICE).to(torch.float32)
        out = torch.empty(4096, 3, device=DEVICE)
        default_cute_launcher(cute_shared_tree_sums, (4096,), x, out, block=(3, 16, 16))
        self.assertTrue(torch.equal(out, x.sum(2)))

    def test_interleaved_shared_reduce_helper(self) -> None:
        """``pre`` siblings interleaved below the reduce axis: the warp form
        (``pre < 32``, a partial butterfly) and the block form (``pre >= 32``,
        every thread writes) both reduce each sibling over its ``span // pre``
        threads, for every group of the CTA, and broadcast the result."""
        for pre, span in [
            (2, 64),
            (4, 128),
            (16, 256),
            (32, 64),
            (64, 512),
            (256, 512),
        ]:
            self.assertTrue(use_interleaved_shared_reduce(pre, span))
            x = torch.randn(2, pre, span // pre, device=DEVICE, dtype=torch.float32)
            for kernel, expected in (
                (cute_interleaved_reduce_sum, x.sum(dim=2, keepdim=True)),
                (cute_interleaved_reduce_max, x.amax(dim=2, keepdim=True)),
            ):
                with self.subTest(kernel=kernel.__name__, pre=pre, span=span):
                    out = torch.full_like(x, float("nan"))
                    default_cute_launcher(
                        kernel, (1,), x, out, pre, span, block=(2 * span, 1, 1)
                    )
                    torch.testing.assert_close(
                        out, expected.expand_as(x), rtol=1e-5, atol=1e-5
                    )
        self.assertFalse(use_interleaved_shared_reduce(1, 64))
        self.assertFalse(use_interleaved_shared_reduce(3, 48))
        self.assertFalse(use_interleaved_shared_reduce(48, 96))

    def test_strided_warp_reduce_matches_sibling_passes(self) -> None:
        """``pre`` siblings interleaved in a warp: one partial butterfly gives
        each sibling the bits of a masked full-span pass per sibling for
        every reduction type, signed zeros (a sum maps -0.0 to +0.0), NaN
        payloads, infinities and denormals included, and so does the
        ``fp32_redux`` dispatch of the extrema."""
        for pre, span in _STRIDED_WARP_PAIRS[:-1]:
            self.assertTrue(use_strided_warp_reduce(pre, span))
        # Without a shuffle the butterfly's combines with constant identities
        # can fold away and keep a NaN payload the masked passes canonicalize.
        self.assertFalse(use_strided_warp_reduce(8, 8))
        self.assertFalse(use_strided_warp_reduce(1, 32))
        self.assertFalse(use_strided_warp_reduce(4, 64))
        self.assertFalse(use_strided_warp_reduce(3, 24))
        self.assertFalse(use_strided_warp_reduce(8, 4))
        gen = torch.Generator().manual_seed(0)
        rows = len(_STRIDED_WARP_PAIRS)
        # NaNs: torch's, one with a payload, and a negative one.
        nans = torch.tensor(
            [0x7FC00000, 0x7FC00001, 0xFFC00000 - (1 << 32)], dtype=torch.int32
        ).view(torch.float32)
        special = torch.cat(
            [
                torch.tensor([float("inf"), float("-inf"), 1e-40, -1e-40, 0.0, -0.0]),
                nans,
            ]
        )

        def floats(scale: float, offset: float) -> torch.Tensor:
            x = torch.randn(rows, 32, generator=gen) * scale + offset
            lanes = torch.rand(rows, 32, generator=gen) < 0.25
            x[lanes] = special[
                torch.randint(len(special), (int(lanes.sum()),), generator=gen)
            ]
            for k, (pre, span) in enumerate(_STRIDED_WARP_PAIRS):
                # Sibling 1 of the first group: only negative zeros.
                x[k, 1:span:pre] = -0.0
            return x

        x = floats(1.0, 0.0)
        cases = [
            ("sum", False, x, torch.sum),
            ("max", False, x, torch.amax),
            ("min", False, x, torch.amin),
            # Factors near one keep the products finite.
            ("prod", False, floats(0.1, 1.0), torch.prod),
            ("any", False, (torch.rand(rows, 32, generator=gen) < 0.2).int(), None),
            ("max", True, x, torch.amax),
            ("min", True, x, torch.amin),
        ]
        names = [name for name, _identity in _STRIDED_WARP_REDUCTIONS]
        for reduction_type, fp32_redux, values, reduce in cases:
            with self.subTest(reduction_type=reduction_type, fp32_redux=fp32_redux):
                values = values.to(DEVICE)
                out = torch.full_like(values, 7)
                ref = torch.full_like(values, 7)
                default_cute_launcher(
                    cute_strided_warp_reduce,
                    (1,),
                    values,
                    out,
                    ref,
                    names.index(reduction_type),
                    int(fp32_redux),
                    block=(32, 1, 1),
                )
                self.assertTrue(
                    torch.equal(out.view(torch.int32), ref.view(torch.int32))
                )
                for k, (pre, span) in enumerate(_STRIDED_WARP_PAIRS):
                    grouped = values[k].view(32 // span, span // pre, pre)
                    expected = (
                        grouped.any(dim=1).int()
                        if reduce is None
                        else reduce(grouped, dim=1)
                    )
                    torch.testing.assert_close(
                        out[k],
                        expected[:, None, :].expand(-1, span // pre, -1).reshape(32),
                        equal_nan=True,
                    )
                if reduction_type == "sum":
                    # The negative zeros sum to +0.0, as the masked passes did.
                    self.assertEqual(out[:, 1].view(torch.int32).tolist(), [0] * rows)

    def test_fp32_redux_extrema_take_the_strided_warp_reduce_where_redux_cannot(
        self,
    ) -> None:
        """``redux.sync`` reduces an fp32 value over a whole warp on the SM100
        family; there the native extrema keep one pass per sibling.  A
        narrower span falls back to the shuffle reduction, which the partial
        butterfly matches bit for bit, so it takes the butterfly."""
        x = torch.randn(len(_STRIDED_WARP_PAIRS), 32, device=DEVICE)
        strided = _reduce_helpers._cute_grouped_reduce_warp_strided_body
        with patch.object(
            _reduce_helpers,
            "_cute_grouped_reduce_warp_strided_body",
            side_effect=strided,
        ) as traced:
            out = torch.empty_like(x)
            ref = torch.empty_like(x)
            default_cute_launcher(
                cute_strided_warp_reduce_routing,
                (1,),
                x,
                out,
                ref,
                2,  # min
                1,
                block=(32, 1, 1),
            )
        self.assertTrue(torch.equal(out, ref))
        native = (
            _reduce_helpers._REDUX_SYNC_AVAILABLE
            and torch.cuda.get_device_capability()[0] == 10
        )
        spans = sorted({call.kwargs["group_span"] for call in traced.call_args_list})
        self.assertEqual(spans, [16] if native else [16, 32])

    def test_permute_transposes_tile_values(self) -> None:
        """The slot re-binds the transposed tile's dims: the store exchanges
        the elements between threads (one element per thread here)."""

        x = torch.arange(16, device=DEVICE, dtype=torch.float32).reshape(4, 4)
        code, out = code_and_output(cute_permute_transpose, (x,), block_sizes=[4, 4])
        torch.testing.assert_close(out, x.transpose(0, 1))
        self.assertIn("rebind_smem", code)

    def test_permute_transposes_tile_values_with_lane_loops(self) -> None:
        # The within-tile transpose stores another thread's element; with two
        # elements per thread the exchange would need every lane iteration
        # staged before one barrier, so the store is refused.
        x = torch.arange(16, device=DEVICE, dtype=torch.float32).reshape(4, 4)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "re-binds"):
            code_and_output(
                cute_permute_transpose,
                (x,),
                block_sizes=[4, 4],
                num_threads=[2, 2],
            )

    def test_permute_store_then_read_with_lane_loops_rejected(self) -> None:
        x = torch.arange(16, device=DEVICE, dtype=torch.float32).reshape(4, 4)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "re-binds"):
            code_and_output(
                cute_permute_store_then_read,
                (x,),
                block_sizes=[4, 4],
                num_threads=[2, 2],
            )

    def test_matmul_mma(self) -> None:
        """Test MMA tensor core matmul with float16 inputs."""
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(cute_matmul_mma, args, block_sizes=[16, 8, 16])
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)

    def test_matmul_mma_unit_m_dimension(self) -> None:
        args = (
            torch.randn(1, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_mma,
            args,
            block_sizes=[1, 8, 16],
            num_threads=[1, 8, 1],
        )
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_mma_epilogue(self) -> None:
        """Test MMA matmul with epilogue (bias add + dtype cast)."""
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_mma_epilogue, args, block_sizes=[16, 8, 16]
        )
        x, y, bias = args
        expected = (x.float() @ y.float() + bias.float()).to(HALF_DTYPE)
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)

    def test_matmul_dot_mma(self) -> None:
        """Test hl.dot MMA path with float16 inputs."""
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(cute_matmul_dot_mma, args, block_sizes=[16, 8, 16])
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)

    def test_matmul_mma_tcgen05(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(64, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            code, out = code_and_output(cute_matmul_mma, args, block_sizes=[64, 8, 16])
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertIn("cutlass.utils.blackwell_helpers.make_trivial_tiled_mma", code)
        self.assertIn("cute.nvgpu.tcgen05", code)
        self.assertIn("cute.gemm(", code)
        # ``tcgen05_acc_pipeline_arrive_count`` / ``tcgen05_ab_pipeline_arrive_count``
        # are no longer materialized as named compile-time constants -- they
        # were always literal ints, so codegen now passes the values inline.
        # Pin the inline form instead: the acc consumer group must be sized to
        # the epi warp count (4) and the AB pipeline still uses one TMA arriver.
        self.assertIn(
            "cutlass.pipeline.CooperativeGroup("
            "cutlass.pipeline.Agent.Thread, cutlass.Int32(4))",
            code,
        )
        self.assertIn(
            "cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)",
            code,
        )
        self.assertIn("cutlass.pipeline.NamedBarrier(barrier_id=1", code)

    def test_over_budget_tcgen05_falls_back_to_scalar(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(128, 256, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        config = helion.Config(
            block_sizes=[128, 128, 256],
            tcgen05_ab_stages=2,
        )
        with (
            patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
            patch(
                "helion._compiler.cute.target_facts.per_cta_smem_budget_bytes",
                return_value=200 * 1024,
            ),
        ):
            bound = cute_matmul_mma.bind(args)
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm(", code)

    def test_batched_baddbmm_mma_tcgen05(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(2, 64, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_baddbmm_tcgen05.bind(args)
            config = helion.Config(
                block_sizes=[1, 64, 8, 16],
                tcgen05_ab_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
            )
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        expected = torch.bmm(args[0].float(), args[1].float())
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cutlass.utils.blackwell_helpers.make_trivial_tiled_mma", code)
        self.assertIn("cute.nvgpu.tcgen05", code)
        self.assertIn("cute.gemm(", code)
        self.assertIn("'lhs_tma_order': (1, 2, 0)", code)
        self.assertIn("'rhs_tma_order': (2, 1, 0)", code)
        self.assertIn("'d_leading_passthrough': True", code)
        self.assertIn("cpasync.tma_partition", code)
        self.assertIn("tcgen05_tma_store_atom", code)
        self.assertNotIn("cute.copy(tcgen05_simt_atom", code)

    def test_batched_baddbmm_mma_tcgen05_two_cta(self) -> None:
        # A leading-batch matmul composes with the CtaGroup.TWO cluster
        # (cluster_m=2, cluster_n=1, 256-row tile): the 2-CTA MMA and TMA
        # multicast run within each (m, n) tile while the batch axis only
        # offsets the per-tile TMA source. Single-CTA tcgen05 maxes at a
        # 128-row M tile, so bm=256 requires the 2-CTA path.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(2, 256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 256, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_baddbmm_tcgen05.bind(args)
            config = _batched_tcgen05_two_cta_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        expected = torch.bmm(args[0].float(), args[1].float())
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("make_trivial_tiled_mma", code)
        self.assertIn("cute.gemm(", code)
        self.assertIn("CtaGroup.TWO", code)
        self.assertIn("mcast_mask", code)
        self.assertIn("'lhs_tma_order': (1, 2, 0)", code)
        self.assertIn("'rhs_tma_order': (2, 1, 0)", code)

    def test_leading_matmul_accepts_explicit_deep_direct_entry_config(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(2, 256, 128, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_dot_tcgen05.bind(args)
            config = _leading_tcgen05_direct_entry_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()

        expected = torch.bmm(args[0].float(), args[1].float()).to(out.dtype)
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm(", code)
        self.assertIn("CtaGroup.TWO", code)
        self.assertIn("'ab_stage_count': 6", code)

    def test_batched_baddbmm_rowvec_bias_fused_mma_tcgen05_two_cta(self) -> None:
        # A trailing-axis (rowvec) bias fuses into the CtaGroup.TWO batched
        # matmul epilogue. The rank-3 carrier ``[1, BM, BN]`` has a
        # block-size-1 batch-passthrough leading axis; the epilogue
        # analyzer strips it so ``acc + bias[tile_n]`` classifies as the
        # (M, N)-tile rowvec form and splices into the tcgen05 epilogue.
        # Without the strip this store dropped to the loud-failure backstop
        # (``BackendUnsupported``), so a successful compile-and-match here
        # is itself the proof that the bias is fused (not a separate pass).
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(2, 256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 256, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(256, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_baddbmm_rowvec_bias_tcgen05.bind(args)
            config = _batched_tcgen05_two_cta_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        expected = (torch.bmm(args[0].float(), args[1].float()) + args[2].float()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm(", code)
        self.assertIn("CtaGroup.TWO", code)
        # Bias folded into the matmul epilogue -> a single device kernel,
        # no separate elementwise bias pass.
        self.assertEqual(code.count("@cute.kernel"), 1)

    def test_batched_exact_residual_fused_mma_tcgen05_two_cta(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(2, 256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 256, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 256, 256, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_dot_residual_tcgen05.bind(args)
            config = _batched_tcgen05_two_cta_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        expected = (torch.bmm(args[0].float(), args[1].float()) + args[2].float()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm(", code)
        self.assertEqual(code.count("@cute.kernel"), 1)

    def test_batched_dot_enables_tcgen05_search_and_uses_mma(self) -> None:
        # An accumulating 3-D hl.dot must enable the leading-passthrough
        # tcgen05 search so it can autotune into cute.gemm without a hand-forced
        # config. Bare dot uses the same collective K reduction when eligible.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        cute_batched_dot_tcgen05.reset()
        args = (
            torch.randn(4, 256, 64, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16),
        )
        with (
            patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=0,
            ),
        ):
            bound = cute_batched_dot_tcgen05.bind(args)
            # The batched search surface is enabled (this is what lets the
            # autotuner reach tcgen05 without a hand-forced config).
            self.assertTrue(bound.config_spec.tcgen05.search_enabled)
            self.assertEqual(
                bound.config_spec.tcgen05.cluster_m_search_choices,
                (1, 2),
            )
            self.assertEqual(
                [spec.min_size for spec in bound.config_spec.block_sizes],
                [1, 128, 8, 16],
            )
            self.assertEqual(
                [spec.max_size for spec in bound.config_spec.block_sizes],
                [1, 256, 256, 64],
            )
            self.assertEqual(len(bound.config_spec.matmul_facts), 1)
            seed_layouts = {
                seed.config.get("tcgen05_layout_strategy")
                for seed in bound.config_spec.compiler_seed_configs
                if seed.block_sizes == [1, 256, 256, 64]
            }
            # The batched GEMM also registers the two-CTA paired-pipeline seeds
            # (``tcgen05_cta_group="two"``, default layout) since the paired
            # SMEM facts analyze rank-3 operands.
            self.assertEqual(seed_layouts, {None, "explicit_epi_tile", "default"})
            self.assertTrue(
                surface.paired_pipeline_search_enabled(
                    bound.config_spec._cute_tcgen05_config
                )
            )

            projected = {
                "block_sizes": [1, 128, 128, 64],
                "pid_type": "flat",
                "tcgen05_cluster_m": 2,
            }
            bound.config_spec.normalize(projected, _fix_invalid=True)
            self.assertEqual(projected["block_sizes"], [1, 256, 256, 64])
            self.assertEqual(projected["pid_type"], "persistent_interleaved")

            def search_spec(m: int, n: int, k: int) -> ConfigSpec:
                operands = (
                    torch.empty(2, m, k, device=DEVICE, dtype=HALF_DTYPE),
                    torch.empty(2, k, n, device=DEVICE, dtype=HALF_DTYPE),
                )
                return cute_batched_dot_tcgen05.bind(operands).config_spec

            # Ragged batched extents run the flat one-CTA pipeline (TMA
            # zero-fills the partial tiles; the SIMT epilogue masks them), so
            # a shape without a legal full tile still searches tcgen05. The
            # two-CTA families join it where each matrix is taller and wider
            # than 128 rows and K is whole (the planner's batched_pair_matrix:
            # one 256x256 CTA pair over a 160 x 256 matrix, two over 300 x
            # 256), whose role-local TMA producer and 3-D TMA store clip each
            # matrix's edges (test_cute_tcgen05_flat_edge_gpu.py's
            # test_ragged_batched_matrices_run_one_pair_each). A matrix 128
            # columns wide whose M neither 64- nor 128-row tiles divide opens
            # the CTA pairs too (the planner's batched_pair128_matrix): the
            # 128-row pairs through the paired pipeline (three pair tiles over
            # 300 rows, test_batched_128_row_pairs_over_tall_ragged_matrices)
            # and the narrow-N 256x128 pair through the full-tile cluster_m=2
            # search, whose choices this asserts.
            ragged_spec = search_spec(300, 128, 128)
            self.assertTrue(ragged_spec.tcgen05.search_enabled)
            self.assertTrue(ragged_spec.tcgen05.batched_pair128_matrix)
            self.assertEqual(ragged_spec.tcgen05.cluster_m_search_choices, (1, 2))
            pair_spec = search_spec(160, 256, 128)
            self.assertTrue(pair_spec.tcgen05.search_enabled)
            self.assertEqual(pair_spec.tcgen05.cluster_m_search_choices, (1, 2))
            pairs_spec = search_spec(300, 256, 128)
            self.assertTrue(pairs_spec.tcgen05.search_enabled)
            self.assertEqual(pairs_spec.tcgen05.cluster_m_search_choices, (1, 2))
            # The M ceiling is no longer narrowed to the extent's power-of-two
            # divisor: a 256-row tile over 320 rows is a legal partial tile.
            divisor_spec = search_spec(320, 256, 128)
            self.assertTrue(divisor_spec.tcgen05.search_enabled)
            self.assertEqual(divisor_spec.block_sizes[1].max_size, 256)
            self.assertEqual(divisor_spec.block_sizes[1].min_size, 64)

            # BMM's N slot is index 2, not the rank-2 index 1. Clamp against
            # the analyzed axis so a one-cluster N dimension cannot keep 8.
            swizzle_spec = search_spec(2048, 256, 128)
            swizzle_config = {
                "block_sizes": [1, 128, 256, 64],
                "tcgen05_l2_swizzle_size": 8,
            }
            swizzle_spec.normalize(swizzle_config, _fix_invalid=True)
            self.assertEqual(swizzle_config["tcgen05_l2_swizzle_size"], 1)

            config = _batched_tcgen05_two_cta_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        expected = torch.bmm(args[0].float(), args[1].float())
        torch.testing.assert_close(out.float(), expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm(", code)
        self.assertIn("CtaGroup.TWO", code)

    def test_batched_two_cta_search_counts_batch_clusters(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        def cluster_choices(batch: int) -> tuple[int, ...] | None:
            cute_batched_dot_tcgen05.reset()
            args = (
                torch.empty(batch, 256, 64, device=DEVICE, dtype=HALF_DTYPE),
                torch.empty(batch, 64, 256, device=DEVICE, dtype=HALF_DTYPE),
            )
            return cute_batched_dot_tcgen05.bind(
                args
            ).config_spec.tcgen05.cluster_m_search_choices

        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            # 8 batches: 8 clusters of 256x256 and 32 of the narrowest one-wave
            # tile (256x64), both below 148 // 4 = 37.
            self.assertEqual(cluster_choices(8), (1,))
            # 32 batches: 32 clusters of 256x256 but 128 of 256x64, so the
            # one-wave tiles keep the two-CTA arm searchable.
            self.assertEqual(cluster_choices(32), (1, 2))
            self.assertEqual(cluster_choices(64), (1, 2))

    def test_batched_direct_entry_seeds_match_epilogue_support(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        cases = (
            (
                cute_batched_dot_residual_tcgen05,
                (
                    torch.empty(2, 256, 64, device=DEVICE, dtype=torch.bfloat16),
                    torch.empty(2, 64, 256, device=DEVICE, dtype=torch.bfloat16),
                    torch.empty(2, 256, 256, device=DEVICE, dtype=torch.bfloat16),
                ),
                {None},
            ),
            (
                cute_batched_baddbmm_rowvec_bias_tcgen05,
                (
                    torch.empty(2, 256, 64, device=DEVICE, dtype=torch.bfloat16),
                    torch.empty(2, 64, 256, device=DEVICE, dtype=torch.bfloat16),
                    torch.empty(256, device=DEVICE, dtype=torch.bfloat16),
                ),
                {None, "explicit_epi_tile"},
            ),
            (
                # TMA loads a w that all matrices of the batch read by columns, too.
                cute_rhs_batched_dot_tcgen05,
                (
                    torch.empty(64, 256, device=DEVICE, dtype=torch.bfloat16).T,
                    torch.empty(2, 64, 256, device=DEVICE, dtype=torch.bfloat16),
                ),
                {None, "explicit_epi_tile"},
            ),
        )
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=0,
        ):
            for kernel, args, expected_layouts in cases:
                with self.subTest(kernel=kernel.name):
                    kernel.reset()
                    bound = kernel.bind(args)
                    # The two-CTA paired schedule's batched seeds spell the
                    # default layout out; it is the same layout as an absent key.
                    layouts = {
                        strategy if strategy != "default" else None
                        for seed in bound.config_spec.compiler_seed_configs
                        if seed.block_sizes == [1, 256, 256, 64]
                        for strategy in (seed.config.get("tcgen05_layout_strategy"),)
                    }
                    self.assertEqual(layouts, expected_layouts)
                    config_generation = bound.config_spec.create_config_generation()
                    normalized_layouts = {
                        (
                            seed.config.get("tcgen05_layout_strategy"),
                            seed.config.get("tcgen05_tvm_ffi_launch") is True,
                        )
                        for _, seed in config_generation.seed_flat_config_pairs()
                        if seed.block_sizes == [1, 256, 256, 64]
                    }
                    self.assertEqual(
                        normalized_layouts,
                        {
                            (
                                layout or "default",
                                layout == "explicit_epi_tile",
                            )
                            for layout in expected_layouts
                        },
                    )

    def test_bare_batched_matmuls_use_collective_k_reduction(self) -> None:
        args = (
            torch.randn(2, 64, 32, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 32, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        expected = torch.bmm(args[0], args[1])
        expected_by_kernel = {
            cute_bare_bmm: expected,
            cute_bare_bmm_dtype: torch.bmm(
                args[0].float(),
                args[1].float(),
            ),
            cute_bare_batched_dot: torch.bmm(
                args[0].float(),
                args[1].float(),
            ),
        }
        config = helion.Config(block_sizes=[1, 64, 8, 16])
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            for kernel in (
                cute_bare_bmm,
                cute_bare_bmm_dtype,
                cute_bare_batched_dot,
            ):
                with self.subTest(kernel=kernel.name):
                    bound = kernel.bind(args)
                    self.assertTrue(bound.config_spec.tcgen05.search_enabled)
                    code = bound.to_code(config)
                    out = bound.compile_config(config)(*args)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        out,
                        expected_by_kernel[kernel],
                        atol=1e-1,
                        rtol=1e-2,
                    )
                    self.assertIn("cute.gemm(", code)

    def test_unrelated_root_axis_does_not_specialize_2d_dot(self) -> None:
        args = (
            torch.randn(64, 32, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(32, 8, device=DEVICE, dtype=HALF_DTYPE),
            torch.empty(2, device=DEVICE),
        )
        config = helion.Config(block_sizes=[1, 64, 8, 16])
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_repeated_2d_dot.bind(args)
            self.assertFalse(bound.config_spec.tcgen05.search_enabled)
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
            torch.cuda.synchronize()
        expected = (args[0].float() @ args[1].float()).to(torch.bfloat16)
        torch.testing.assert_close(
            out,
            expected.unsqueeze(0).expand(2, -1, -1),
            atol=1e-1,
            rtol=1e-2,
        )
        self.assertNotIn("cute.gemm(", code)

    def test_batched_universal_matmul_falls_back_from_collective(self) -> None:
        cases = (
            (torch.float32, 16, 8),
            (HALF_DTYPE, 16, 16),
        )
        for dtype, block_m, block_n in cases:
            with self.subTest(dtype=str(dtype), block_n=block_n):
                args = (
                    torch.randn(2, block_m, 32, device=DEVICE, dtype=dtype),
                    torch.randn(2, 32, block_n, device=DEVICE, dtype=dtype),
                )
                code, out = code_and_output(
                    cute_batched_baddbmm_tcgen05,
                    args,
                    block_sizes=[1, block_m, block_n, 16],
                    num_threads=[1, block_m, block_n, 1],
                )
                torch.testing.assert_close(
                    out,
                    torch.bmm(args[0].float(), args[1].float()),
                    atol=1e-1,
                    rtol=1e-2,
                )
                self.assertNotIn("cute.gemm(", code)

    def test_batched_strided_matrix_layouts_take_tcgen05(self) -> None:
        """An M-major A or a K-major B of a batched matmul loads through its
        own strides' TensorMap view: both enter the tcgen05 search and run
        the native MMA."""
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        contiguous_x = torch.randn(2, 64, 32, device=DEVICE, dtype=HALF_DTYPE)
        contiguous_y = torch.randn(2, 32, 32, device=DEVICE, dtype=HALF_DTYPE)
        cases = (
            (
                torch.randn(2, 32, 64, device=DEVICE, dtype=HALF_DTYPE).transpose(
                    -1, -2
                ),
                contiguous_y,
            ),
            (
                contiguous_x,
                torch.randn(2, 32, 32, device=DEVICE, dtype=HALF_DTYPE).transpose(
                    -1, -2
                ),
            ),
        )
        config = helion.Config(block_sizes=[1, 64, 32, 16])
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            for args in cases:
                with self.subTest(
                    lhs_stride=args[0].stride(), rhs_stride=args[1].stride()
                ):
                    bound = cute_batched_baddbmm_tcgen05.bind(args)
                    self.assertTrue(bound.config_spec.tcgen05.search_enabled)
                    code = bound.to_code(config)
                    out = bound.compile_config(config)(*args)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        out,
                        torch.bmm(args[0].float(), args[1].float()),
                        atol=1e-1,
                        rtol=1e-2,
                    )
                    self.assertIn("cute.gemm(", code)

    def test_batched_layouts_outside_tcgen05_keep_other_lowerings(self) -> None:
        """Batched matmuls the tcgen05 search does not serve run their default
        configs correctly on the other lowerings: a K-major B narrower than 32
        columns and not a multiple of 16, batched or shared by the batches
        under an M-major A (its 8-column stages need 64-byte k-blocks: N=24
        raised at the default config)."""

        def half(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, device=DEVICE, dtype=HALF_DTYPE)

        x = half(2, 64, 32)
        m_major_x = half(2, 32, 64).transpose(-1, -2)
        cases = (
            (cute_batched_baddbmm_tcgen05, (x, half(2, 8, 32).transpose(-1, -2))),
            (cute_batched_baddbmm_tcgen05, (x, half(2, 24, 32).transpose(-1, -2))),
            (cute_mixed_rank_batched_dot_tcgen05, (m_major_x, half(8, 32).T)),
        )
        for kernel, args in cases:
            with self.subTest(
                kernel=kernel.name,
                dtype=args[0].dtype,
                lhs_stride=args[0].stride(),
                rhs_shape=tuple(args[1].shape),
            ):
                kernel.reset()
                bound = kernel.bind(args)
                self.assertFalse(bound.config_spec.tcgen05.search_enabled)
                out = bound.compile_config(bound.config_spec.default_config())(*args)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    out.float(),
                    torch.matmul(args[0].float(), args[1].float()),
                    atol=1e-1,
                    rtol=1e-2,
                )

    def test_batched_tf32_takes_the_tcgen05_search_with_the_tf32_mma(self) -> None:
        """fp32 operands, of which TMA loads the rows or the columns of A, take
        the tcgen05 search as tf32 (the default dot precision) on a device with
        the tcgen05 tf32 MMA, and keep the other lowerings without it; their
        default config runs correctly either way (4 x 512x512x512, where the
        search's scalar lowering once read one k per K tile: relative error
        0.97)."""
        x = torch.randn(4, 512, 512, device=DEVICE)
        y = torch.randn(4, 512, 512, device=DEVICE)
        for a in (x, x.transpose(-1, -2)):
            with self.subTest(lhs_stride=a.stride()):
                cute_batched_baddbmm_tcgen05.reset()
                bound = cute_batched_baddbmm_tcgen05.bind((a, y))
                self.assertEqual(
                    bound.config_spec.tcgen05.search_enabled,
                    mma_support.tcgen05_supports_input_dtype(
                        get_cute_mma_support(), torch.float32
                    ),
                )
                out = bound.compile_config(bound.config_spec.default_config())(a, y)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, torch.bmm(a, y), atol=1e-1, rtol=1e-2)

    def test_mixed_rank_batched_dot_uses_tcgen05(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        cases = (
            (
                cute_mixed_rank_batched_dot_tcgen05,
                (
                    torch.randn(4, 256, 64, device=DEVICE, dtype=HALF_DTYPE),
                    torch.randn(64, 256, device=DEVICE, dtype=HALF_DTYPE),
                ),
                "'lhs_tma_order': (1, 2, 0)",
            ),
            (
                cute_rhs_batched_dot_tcgen05,
                (
                    torch.randn(256, 64, device=DEVICE, dtype=HALF_DTYPE),
                    torch.randn(4, 64, 256, device=DEVICE, dtype=HALF_DTYPE),
                ),
                "'rhs_tma_order': (2, 1, 0)",
            ),
            (
                cute_mixed_rank_batched_dot_tcgen05,
                (
                    torch.randn(4, 256, 64, device=DEVICE, dtype=HALF_DTYPE),
                    torch.randn(256, 64, device=DEVICE, dtype=HALF_DTYPE).T,
                ),
                "'lhs_tma_order': (1, 2, 0)",
            ),
            # an M-major A beside the shared B, staged through TMA
            (
                cute_mixed_rank_batched_dot_tcgen05,
                (
                    torch.randn(4, 64, 256, device=DEVICE, dtype=HALF_DTYPE).transpose(
                        -1, -2
                    ),
                    torch.randn(64, 256, device=DEVICE, dtype=HALF_DTYPE),
                ),
                "'a_k_major': False",
            ),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            for kernel, args, plan_marker in cases:
                with self.subTest(kernel=kernel.name):
                    kernel.reset()
                    bound = kernel.bind(args)
                    self.assertTrue(bound.config_spec.tcgen05.search_enabled)
                    code = bound.to_code(_batched_tcgen05_two_cta_config())
                    out = bound.compile_config(_batched_tcgen05_two_cta_config())(*args)
                    torch.testing.assert_close(
                        out.float(),
                        torch.matmul(args[0].float(), args[1].float()),
                        atol=1e-1,
                        rtol=1e-2,
                    )
                    self.assertIn("cute.gemm(", code)
                    self.assertIn(plan_marker, code)

    def test_casted_batched_dot_falls_back_correctly(self) -> None:
        args = (
            torch.randn(2, 128, 64, device=DEVICE, dtype=torch.float16),
            torch.randn(2, 64, 8, device=DEVICE, dtype=torch.float16),
        )
        config = helion.Config(block_sizes=[1, 128, 8, 64], pid_type="flat")
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_casted_batched_dot_tcgen05.bind(args)
            self.assertFalse(bound.config_spec.tcgen05.search_enabled)
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
        expected = torch.bmm(
            args[0].to(torch.bfloat16).float(),
            args[1].to(torch.bfloat16).float(),
        )
        self.assertNotIn("cute.gemm(", code)
        torch.testing.assert_close(out.float(), expected, atol=1e-1, rtol=1e-2)

    def test_narrow_batched_fragment_epilogue_falls_back_correctly(self) -> None:
        args = (
            torch.randn(2, 128, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 8, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 8, device=DEVICE),
        )
        config = helion.Config(block_sizes=[1, 128, 8, 64], pid_type="flat")
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_dot_unsupported_epilogue_tcgen05.bind(args)
            self.assertFalse(bound.config_spec.tcgen05.search_enabled)
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
        m_idx = torch.arange(args[0].shape[1], device=DEVICE, dtype=torch.float32)[
            None, :, None
        ]
        expected = torch.bmm(args[0].float(), args[1].float()) + args[2] + m_idx * 0.01
        self.assertNotIn("cute.gemm(", code)
        torch.testing.assert_close(out.float(), expected, atol=1e-1, rtol=1e-2)

    def test_supported_batched_fragment_epilogue_uses_tcgen05(self) -> None:
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        args = (
            torch.randn(2, 128, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 64, device=DEVICE),
        )
        config = helion.Config(block_sizes=[1, 128, 64, 64], pid_type="flat")
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_dot_unsupported_epilogue_tcgen05.bind(args)
            self.assertTrue(bound.config_spec.tcgen05.search_enabled)
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
        m_idx = torch.arange(args[0].shape[1], device=DEVICE, dtype=torch.float32)[
            None, :, None
        ]
        expected = torch.bmm(args[0].float(), args[1].float()) + args[2] + m_idx * 0.01
        self.assertIn("cute.gemm(", code)
        torch.testing.assert_close(out.float(), expected, atol=1e-1, rtol=1e-2)

    def test_fixed_m_batched_fragment_epilogue_falls_back_correctly(self) -> None:
        args = (
            torch.randn(2, 256, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 256, 64, device=DEVICE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_dot_fixed_m_fragment_epilogue_tcgen05.bind(args)
            self.assertFalse(bound.config_spec.tcgen05.search_enabled)
            config = bound.config_spec.default_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
        m_idx = torch.arange(args[0].shape[1], device=DEVICE, dtype=torch.float32)[
            None, :, None
        ]
        expected = torch.bmm(args[0].float(), args[1].float()) + args[2] + m_idx * 0.01
        self.assertNotIn("cute.gemm(", code)
        torch.testing.assert_close(out.float(), expected, atol=1e-1, rtol=1e-2)

    def test_literal_batched_fragment_epilogue_uses_tcgen05(self) -> None:
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        args = (
            torch.randn(2, 128, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 64, device=DEVICE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_dot_literal_fragment_epilogue_tcgen05.bind(args)
            self.assertTrue(bound.config_spec.tcgen05.search_enabled)
            config = bound.config_spec.default_config()
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
        m_idx = torch.arange(args[0].shape[1], device=DEVICE, dtype=torch.float32)[
            None, :, None
        ]
        expected = torch.bmm(args[0].float(), args[1].float()) + args[2] + m_idx * 0.01
        self.assertIn("cute.gemm(", code)
        torch.testing.assert_close(out.float(), expected, atol=1e-1, rtol=1e-2)

    def test_batched_dot_codegen_rejected_does_not_shape_search(self) -> None:
        # F2 regression: batched tcgen05 search enablement for hl.dot must be
        # gated on the SAME structural analyzer codegen uses
        # (analyze_cute_mma_node), not on operand rank alone. A rank-3 dot
        # that codegen cannot lower (here: a transposed LHS operand) must NOT
        # shape the batched search surface -- otherwise the autotuner tunes a
        # config family for a kernel codegen later rejects. A clean batched dot
        # of the same rank/shape stays enabled, proving the gate is structural,
        # not rank-based.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        clean = (
            torch.randn(4, 256, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(4, 64, 256, device=DEVICE, dtype=HALF_DTYPE),
        )
        rejected = (
            torch.randn(4, 64, 256, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(4, 64, 256, device=DEVICE, dtype=HALF_DTYPE),
        )
        cute_batched_dot_tcgen05.reset()
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            with patch(
                "helion._compiler.cute.cute_mma."
                "_analyze_rank3_rhs_grouped_search_operands",
                side_effect=AssertionError("grouped-RHS fallback must not run"),
            ):
                clean_bound = cute_batched_dot_tcgen05.bind(clean)
            rejected_bound = cute_transposed_operand_batched_dot_tcgen05.bind(rejected)
            shifted_bound = cute_shifted_batched_dot_tcgen05.bind(clean)
            # Same rank (3-D dot), opposite enablement -> the gate is structural.
            self.assertTrue(clean_bound.config_spec.tcgen05.search_enabled)
            self.assertFalse(rejected_bound.config_spec.tcgen05.search_enabled)
            self.assertFalse(shifted_bound.config_spec.tcgen05.search_enabled)

    def test_transformed_2d_dot_does_not_shape_tcgen05_search(self) -> None:
        args = (
            torch.randn(256, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 256, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_transformed_dot_tcgen05.bind(args)
        self.assertFalse(bound.config_spec.tcgen05.search_enabled)

    def test_permuted_output_store_falls_back_correctly(self) -> None:
        args = (
            torch.randn(2, 128, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_permuted_store_batched_dot_tcgen05.bind(args)
            self.assertFalse(bound.config_spec.tcgen05.search_enabled)
            config = helion.Config(block_sizes=[1, 128, 8, 64], pid_type="flat")
            code = bound.to_code(config)
            out = bound.compile_config(config)(*args)
        expected = torch.bmm(args[0].float(), args[1].float()).transpose(-1, -2)
        self.assertNotIn("cute.gemm(", code)
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)

    def test_batched_two_cta_partial_tiles_run_pairs_only_through_tma(self) -> None:
        # An explicit CtaGroup.TWO config over a batched GEMM's partial tiles
        # (an M edge, an N edge, a K tail, or all three vs the 256x256x64
        # blocks) runs on the persistent CTA pairs where their role-local TMA
        # producer loads both operands: TMA zero-fills past each matrix, the
        # role-local schedulers walk (N tile, M tile, batch) work tiles and the
        # 3-D TMA store clips each matrix (the M edge). Half rows of 300 (N) or
        # 100 (K) elements are 600 / 200 bytes, which no TensorMap addresses,
        # and these operands sit under the staging floor: there the pairs would
        # be the shared scalar-copy kernel, whose host guard refuses every
        # launch (the double edge does not even compile), so the config keeps
        # the generic lowering. The search offers the one-CTA tiles alone:
        # batched_pair_matrix needs both operands TMA-loadable, which the
        # 600- and 200-byte rows are not, and over 300 x 256 matrices, whose
        # pairs it admits, two matrices make too few pair tiles to fill a
        # quarter of the SMs (enable_cute_tcgen05_search's quarter-wave gate).
        # Outputs start as NaN: a tile left unwritten fails.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        config = _batched_tcgen05_two_cta_config()
        # (M, N, K, runs on the pairs)
        cases = [
            (300, 256, 128, True),
            (256, 300, 128, False),
            (256, 256, 100, False),
            (300, 300, 100, False),
        ]
        for m, n, k, pairs in cases:
            label = f"M={m} N={n} K={k}"
            x = torch.randn(2, m, k, device=DEVICE, dtype=HALF_DTYPE)
            y = torch.randn(2, k, n, device=DEVICE, dtype=HALF_DTYPE)
            out = torch.full(
                (2, m, n), float("nan"), device=DEVICE, dtype=torch.float32
            )
            with patch.dict(
                os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False
            ):
                bound = cute_batched_baddbmm_into_tcgen05.bind((x, y, out))
                self.assertTrue(bound.config_spec.tcgen05.search_enabled)
                self.assertEqual(
                    bound.config_spec.tcgen05.cluster_m_search_choices, (1,)
                )
                code = bound.to_code(config)
                self.assertEqual("CtaGroup.TWO" in code, pairs, label)
                self.assertEqual("tcgen05_gC3d" in code, pairs, label)
                self.assertNotIn("_helion_tcgen05_persistent_total_tiles", code)
                bound.set_config(config)
                bound(x, y, out)
            torch.testing.assert_close(
                out,
                torch.bmm(x.float(), y.float()),
                rtol=1e-2,
                atol=1e-1,
                msg=label,
            )

    def test_batched_one_cta_partial_tiles_fall_back_correctly(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        # Leading-passthrough MMA runs partial tiles only on the flat ragged
        # pipeline at bn >= 32; these narrow-N partial configs lower
        # generically.
        cases = [
            ("N edge", (2, 64, 32), (2, 32, 10)),
            ("K tail", (2, 64, 35), (2, 35, 8)),
        ]
        for label, lhs_shape, rhs_shape in cases:
            for mma_impl in ("tcgen05", "universal"):
                args = (
                    torch.randn(*lhs_shape, device=DEVICE, dtype=HALF_DTYPE),
                    torch.randn(*rhs_shape, device=DEVICE, dtype=HALF_DTYPE),
                )
                with (
                    self.subTest(case=label, mma_impl=mma_impl),
                    patch.dict(
                        os.environ,
                        {"HELION_CUTE_MMA_IMPL": mma_impl},
                        clear=False,
                    ),
                ):
                    bound = cute_batched_baddbmm_tcgen05.bind(args)
                    self.assertFalse(bound.config_spec.tcgen05.search_enabled)
                    config = helion.Config(
                        block_sizes=[1, 64, 8, 16],
                        pid_type="flat",
                    )
                    code = bound.to_code(config)
                    out = bound.compile_config(config)(*args)
                    expected = torch.bmm(args[0].float(), args[1].float())
                    self.assertNotIn("cute.gemm(", code)
                    torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)

    def test_batched_tcgen05_cluster_n_rejected_cleanly(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        # One N tile: no whole N-tile pair for the cluster_n=2 A multicast.
        # Every 2x2 family refuses an odd N tile count at the config layer,
        # ahead of the render's batched refusal, with the reason, so the
        # search never spends a compile on the sample.
        args = (
            torch.randn(2, 256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 256, device=DEVICE, dtype=HALF_DTYPE),
        )
        with (
            patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
            patch("helion.runtime.get_num_sm", return_value=148),
        ):
            bound = cute_batched_baddbmm_tcgen05.bind(args)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                r"tcgen05_cluster_n=2 pairs N tiles, but cdiv\(256, 256\) = 1 "
                r"tiles is odd",
            ):
                bound.to_code(_batched_tcgen05_two_cta_config(cluster_n=2))
            # The search repair drops the cluster (cluster_n -> 1).  Whether
            # the CTA pair survives is the quarter-wave gate's call
            # (``matmul_ops``: the 256x256 two-CTA grid must fill a quarter
            # of the SMs): two batched tiles against the 37 clusters of 148
            # SMs admit no cluster_m=2 search at all, so the sample lands on
            # one CTA with the 128-row tile.  (A CPU bind sees no SMs and
            # skips the gate, keeping the pair.)  The repaired config is a
            # strict fixed point and renders without a cluster.
            self.assertIsNone(bound.config_spec.tcgen05.cluster_m2_search_constraints)
            repaired = dict(_batched_tcgen05_two_cta_config(cluster_n=2).config)
            bound.config_spec.normalize(repaired, _fix_invalid=True)
            self.assertEqual(repaired["tcgen05_cluster_n"], 1)
            self.assertEqual(repaired["tcgen05_cluster_m"], 1)
            self.assertEqual(repaired["block_sizes"], [1, 128, 256, 64])
            strict = dict(repaired)
            bound.config_spec.normalize(strict)
            self.assertEqual(strict, repaired)
            code = bound.to_code(helion.Config(**repaired))
            self.assertNotIn("_helion_cute_cluster_shape", code)
            # Two N tiles: the cluster pairs them along the scheduler's dim 1
            # (N moves ahead of M for batched grids) and reads the tile
            # coordinates back in (batch, m, n) PID order.
            args = (
                torch.randn(2, 256, 128, device=DEVICE, dtype=HALF_DTYPE),
                torch.randn(2, 128, 512, device=DEVICE, dtype=HALF_DTYPE),
            )
            bound = cute_batched_baddbmm_tcgen05.bind(args)
            # The render's own refusal still guards what the config layer
            # does not judge: an L2 grouping pairs the cluster lanes on the
            # (batch, m) grid dims of a batched grid, so the A multicast
            # refuses it cleanly instead of decoding tiles that do not exist.
            grouped = _batched_tcgen05_two_cta_config(cluster_n=2)
            grouped.config["l2_groupings"] = [2]
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported,
                "supports tcgen05_cluster_n=2 only for whole N-tile pairs without "
                "an L2 swizzle or L2 grouping",
            ):
                bound.to_code(grouped)
            code = bound.to_code(_batched_tcgen05_two_cta_config(cluster_n=2))
            self.assertIn(
                "PersistentTileSchedulerParams((2 * 2, "
                "(512 + _BLOCK_SIZE_2 - 1) // _BLOCK_SIZE_2, "
                "(256 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1), (2, 2, 1))",
                code,
            )
            self.assertIn(
                "virtual_pid = (tcgen05_role_local_0_work_tile.tile_idx[0] >> "
                "cutlass.Int32(1)) + tcgen05_role_local_0_work_tile.tile_idx[2] * 2 + "
                "tcgen05_role_local_0_work_tile.tile_idx[1] * (2 * ((256 + "
                "_BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1))",
                code,
            )
            self.assertIn("_helion_cute_cluster_shape = (2, 2, 1)", code)
            self.assertIn("mcast_mask=tcgen05_a_mcast_mask", code)
            # The persistent grid is capped at the device's co-resident
            # 4-CTA cluster count (33 on a B200, not ``_NUM_SM // 4 = 37``):
            # every surplus cluster is a second hardware wave that re-runs
            # the prologue.
            self.assertIn(
                "_MAX_ACTIVE_CLUSTERS = helion.runtime.get_max_active_clusters("
                "x.device, 4)",
                code,
            )
            self.assertIn(", _MAX_ACTIVE_CLUSTERS))", code)
            self.assertNotIn("_NUM_SM // 4", code)
            # The L2-grouped raster pairs the cluster lanes on the first two
            # grid dims, which are (batch, m) here (an odd M-tile count hangs):
            # rejected like the swizzle, and the search projection strips both
            # instead of sampling dead configs.
            grouped = dict(_batched_tcgen05_two_cta_config(cluster_n=2).config)
            grouped["l2_groupings"] = [4]
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported, "without an L2 swizzle or L2 grouping"
            ):
                bound.to_code(helion.Config(**grouped))

            # At a shape where batched cluster_m=2 search is admitted
            # (16 x 512x768x1024, four N tiles) a sampled cluster_n=2 keeps
            # its pair and loses the grouping and the swizzle; three N tiles
            # (N=768) fall back to cluster_n=1.
            def projected_for(n: int) -> dict[str, object]:
                spec = cute_batched_baddbmm_tcgen05.bind(
                    (
                        torch.empty(16, 512, 768, device=DEVICE, dtype=HALF_DTYPE),
                        torch.empty(16, 768, n, device=DEVICE, dtype=HALF_DTYPE),
                    )
                ).config_spec
                projected = dict(grouped)
                projected["tcgen05_l2_swizzle_size"] = 4
                spec.normalize(projected, _fix_invalid=True)
                return projected

            projected = projected_for(1024)
            self.assertEqual(projected["tcgen05_cluster_n"], 2)
            self.assertEqual(projected["l2_groupings"], [1])
            self.assertEqual(projected.get("tcgen05_l2_swizzle_size", 1), 1)
            self.assertEqual(projected_for(768)["tcgen05_cluster_n"], 1)

    def test_batched_baddbmm_tcgen05_cluster_n2_matches_bmm(self) -> None:
        """A batched 2x2 cluster (A multicast across the N pair) is exact."""
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        torch.manual_seed(0)
        # Two M tiles, and an odd batch with three M tiles: the swapped
        # scheduler dims must stay a bijection on odd M-tile counts (the
        # L2-grouped raster, which is not, is rejected for this family).
        cases = (
            ((4, 512, 256, 512), 4, 2),
            ((5, 768, 256, 512), 4, 2),
            ((5, 768, 256, 512), 2, 1),
        )
        for (batch, m, k, n), ab_stages, acc_stages in cases:
            x = torch.randn(batch, m, k, device=DEVICE, dtype=torch.float16)
            y = torch.randn(batch, k, n, device=DEVICE, dtype=torch.float16)
            ref = torch.bmm(x.float(), y.float())
            with self.subTest(shape=(batch, m, k, n), ab_stages=ab_stages):
                code, out = code_and_output(
                    cute_batched_baddbmm_tcgen05,
                    (x, y),
                    block_sizes=[1, 256, 256, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=2,
                    tcgen05_ab_stages=ab_stages,
                    tcgen05_acc_stages=acc_stages,
                    tcgen05_c_stages=2,
                    l2_groupings=[1],
                )
                self.assertIn("_helion_cute_cluster_shape = (2, 2, 1)", code)
                torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-2)

    def test_batched_tcgen05_batch_raster_walks_one_batch_first(self) -> None:
        """``tcgen05_batch_raster=batch_slowest`` puts (m, n, batch) on the scheduler dims."""
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(2, 512, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 512, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_batched_baddbmm_tcgen05.bind(args)
            for cluster_n in (2, 1):
                config = dict(
                    _batched_tcgen05_two_cta_config(cluster_n=cluster_n).config
                )
                config["tcgen05_batch_raster"] = "batch_slowest"
                code = bound.to_code(helion.Config(**config))
                # dim 0 carries the M tiles as CTA-pair slots, dim 1 the N
                # tiles (the cluster_n pairs), dim 2 the batch: consecutive
                # clusters exhaust one batch before moving to the next.
                self.assertIn(
                    "PersistentTileSchedulerParams(((512 + _BLOCK_SIZE_1 - 1) // "
                    "_BLOCK_SIZE_1 * 2, (512 + _BLOCK_SIZE_2 - 1) // _BLOCK_SIZE_2, 2), "
                    f"(2, {cluster_n}, 1))",
                    code,
                )
                # The virtual pid reads the coordinates back in (batch, m, n)
                # PID order; the pair collapse (>> 1) moves to the M term.
                self.assertIn(
                    "virtual_pid = tcgen05_role_local_0_work_tile.tile_idx[2] + "
                    "(tcgen05_role_local_0_work_tile.tile_idx[0] >> cutlass.Int32(1)) "
                    "* 2 + tcgen05_role_local_0_work_tile.tile_idx[1] * (2 * ((512 + "
                    "_BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1))",
                    code,
                )
                self.assertIn(f"_helion_cute_cluster_shape = (2, {cluster_n}, 1)", code)
            # The default walk is unchanged: batch on dim 0.
            code = bound.to_code(_batched_tcgen05_two_cta_config(cluster_n=1))
            self.assertIn(
                "PersistentTileSchedulerParams((2 * 2, (512 + _BLOCK_SIZE_1 - 1) // "
                "_BLOCK_SIZE_1, (512 + _BLOCK_SIZE_2 - 1) // _BLOCK_SIZE_2), (2, 1, 1))",
                code,
            )
            self.assertNotIn("tcgen05_batch_raster", code)

    def test_tcgen05_batch_raster_requires_a_batched_grid(self) -> None:
        """Plain GEMMs raster through loop_orders: the batched knob is rejected."""
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(512, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 512, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_matmul_mma.bind(args)
            config = helion.Config(
                block_sizes=[256, 256, 64],
                tcgen05_cluster_m=2,
                pid_type="persistent_interleaved",
                tcgen05_ab_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_batch_raster="batch_slowest",
            )
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                "tcgen05_batch_raster requires a batched",
            ):
                bound.to_code(config)
            # The search's fix pass drops the stray key instead.
            fixed = dict(config.config)
            bound.config_spec.normalize(fixed, _fix_invalid=True)
            self.assertNotIn("tcgen05_batch_raster", fixed)

    def test_batched_tcgen05_batch_raster_matches_bmm(self) -> None:
        """Both rasters are the same tiles in a different order: exact vs torch.bmm."""
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        torch.manual_seed(0)
        # 48 four-CTA cluster tiles: more than a B200 co-schedules (33), so
        # the persistent clusters loop and the raster order is exercised.
        x = torch.randn(12, 512, 256, device=DEVICE, dtype=torch.float16)
        y = torch.randn(12, 256, 1024, device=DEVICE, dtype=torch.float16)
        ref = torch.bmm(x.float(), y.float())
        outputs = {}
        for cluster_n in (2, 1):
            for raster in ("batch_fastest", "batch_slowest"):
                with self.subTest(cluster_n=cluster_n, raster=raster):
                    code, out = code_and_output(
                        cute_batched_baddbmm_tcgen05,
                        (x, y),
                        block_sizes=[1, 256, 256, 64],
                        pid_type="persistent_interleaved",
                        tcgen05_cluster_m=2,
                        tcgen05_cluster_n=cluster_n,
                        tcgen05_ab_stages=4,
                        tcgen05_acc_stages=2,
                        tcgen05_c_stages=2,
                        l2_groupings=[1],
                        tcgen05_batch_raster=raster,
                    )
                    self.assertIn(
                        f"_helion_cute_cluster_shape = (2, {cluster_n}, 1)", code
                    )
                    if cluster_n == 2:
                        self.assertIn(
                            "helion.runtime.get_max_active_clusters(x.device, 4)",
                            code,
                        )
                    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-2)
                    outputs[(cluster_n, raster)] = out
        # The raster permutes the tile order only: bit-identical outputs.
        for cluster_n in (2, 1):
            torch.testing.assert_close(
                outputs[(cluster_n, "batch_slowest")],
                outputs[(cluster_n, "batch_fastest")],
                rtol=0,
                atol=0,
            )

    def test_get_max_active_clusters_bounds_the_persistent_cluster_grid(self) -> None:
        """The driver's co-resident cluster count is at most ``num_sm // size``."""
        if not torch.cuda.is_available() or DEVICE.type != "cuda":
            self.skipTest("CUDA device required")
        num_sm = helion.runtime.get_num_sm(DEVICE)
        one = helion.runtime.get_max_active_clusters(DEVICE, 1)
        pair = helion.runtime.get_max_active_clusters(DEVICE, 2)
        quad = helion.runtime.get_max_active_clusters(DEVICE, 4)
        self.assertEqual(one, num_sm)
        self.assertEqual(pair, num_sm // 2)
        self.assertTrue(1 <= quad <= num_sm // 4)
        self.assertLessEqual(quad, pair)
        # Cached: the second query is the same answer without a new probe.
        self.assertEqual(helion.runtime.get_max_active_clusters(DEVICE, 4), quad)
        # Reserved SMs cap the answer like the flat persistent grid.
        self.assertEqual(
            helion.runtime.get_max_active_clusters(DEVICE, 4, reserved_sms=num_sm // 2),
            min(quad, (num_sm - num_sm // 2) // 4),
        )
        self.assertEqual(
            helion.runtime.get_max_active_clusters(DEVICE, 4, reserved_sms=num_sm),
            1,
        )

    def test_matmul_mma_tcgen05_128x8_uses_full_cta_barrier(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        args = (
            torch.randn(128, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            code, out = code_and_output(cute_matmul_mma, args, block_sizes=[128, 8, 16])
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertIn("cute.nvgpu.tcgen05", code)
        # Pin the inline arrive-count form (cf. ``test_matmul_mma_tcgen05``).
        self.assertIn(
            "cutlass.pipeline.CooperativeGroup("
            "cutlass.pipeline.Agent.Thread, cutlass.Int32(4))",
            code,
        )
        self.assertIn("cutlass.pipeline.NamedBarrier(barrier_id=1", code)

    def test_matmul_mma_tcgen05_fp8(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 128, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(128, 128, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        code, out = code_and_output(
            cute_matmul_mma_fp8, (x, y), block_sizes=[128, 128, 128]
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        # fp8 routes through the tcgen05 F8F6F4 MMA atom (MMA-K=32).
        self.assertIn("cutlass.utils.blackwell_helpers.make_trivial_tiled_mma", code)
        self.assertIn("cutlass.Float8E4M3FN", code)
        self.assertIn("cute.nvgpu.tcgen05", code)
        self.assertIn("cute.gemm(", code)

    def test_matmul_mma_tcgen05_fp8_col_major_b(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 128, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        # Column-major (K-contiguous) B. Helion must emit a K-major B operand
        # (OperandMajorMode.K for B) and a matching K-major B SMEM layout,
        # rather than forcing the slow non-TMA fallback.
        y = (torch.randn(128, 128, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = y.T.contiguous().T
        self.assertFalse(y.is_contiguous())
        code, out = code_and_output(
            cute_matmul_mma_fp8, (x, y), block_sizes=[128, 128, 128]
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        # B is emitted K-major: both A and B operand major modes are K, so
        # OperandMajorMode.K appears at least twice (A + B); the MN-major B
        # spelling must be absent.
        self.assertIn("cutlass.Float8E4M3FN", code)
        self.assertIn("cute.nvgpu.tcgen05", code)
        self.assertGreaterEqual(code.count("cute.nvgpu.OperandMajorMode.K"), 2)
        self.assertNotIn("cute.nvgpu.OperandMajorMode.MN", code)

    def test_matmul_mma_tcgen05_fp8_rowvec_scale(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 128, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(128, 128, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        scale_n = torch.rand(128, device=DEVICE) + 0.5
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowvec_scale,
            (x, y, scale_n),
            block_sizes=[128, 128, 128],
        )
        ref = (x.float() @ y.float()) * scale_n.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        self.assertIn("cutlass.Float8E4M3FN", code)
        self.assertIn("cute.nvgpu.tcgen05", code)

    def test_matmul_mma_tcgen05_fp8_rowvec_scale_block_m64(self) -> None:
        # block_m=64 is below the T2R atom's M extent, so each thread's
        # per-subtile epilogue fragment spans MULTIPLE M rows. A rowvec aux
        # (``scale_n[n]``) partitions with a stride-0 M mode that does not
        # coalesce to the accumulator carrier's flat profile, so a plain
        # ``.load()`` used to raise ``profile of input tuples doesn't match:
        # (8, (2, 2, 2))`` at trace time. Regression guard for the
        # broadcast-aux dense-materialization path. All existing rowvec
        # tests use block_m>=128, where the broadcast mode is size 1 and the
        # bug is invisible.
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(64, 256, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(256, 256, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        scale_n = torch.rand(256, device=DEVICE) + 0.5
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowvec_scale,
            (x, y, scale_n),
            block_sizes=[64, 128, 32],
            tcgen05_strategy="role_local_monolithic",
            tcgen05_persistence_model="non_persistent",
            pid_type="flat",
        )
        ref = (x.float() @ y.float()) * scale_n.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        self.assertFalse(out.float().isnan().any().item())
        self.assertIn("cute.nvgpu.tcgen05", code)

    def test_matmul_mma_tcgen05_fp8_rowwise_colwise_scale_block_m64(self) -> None:
        # Both broadcast-aux directions (per-row colvec ``scale_m[m]`` AND
        # per-column rowvec ``scale_n[n]``) in one epilogue chain at
        # block_m=64. The colvec scalar fast-path (a single T2R read at
        # ``(0,0,0,subtile)``) is only valid when each thread's fragment lies
        # within a single M row; if it spans multiple rows, applying row 0's
        # scale everywhere silently corrupts the output. This is the fp8
        # rowwise-x-rowwise pattern that the M=512/M=64 fp8_gemm dashboard
        # shapes hit via the autotuner's default config.
        #
        # Uses a STRONGLY row-dependent ``scale_m`` (row i -> i+1) so a
        # wrong-row read is off by a large factor, not masked by a loose
        # tolerance on a near-uniform random scale.
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        m, k, n = 64, 256, 256
        x = (torch.randn(m, k, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(k, n, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        # Per-row scale fed as a broadcast (m, 1) -> (m, n) view, matching the
        # fp8 rowwise GEMM operator (``scale_a.reshape(-1, 1).expand(m, n)``):
        # this classifies as a colvec (``broadcast_axis == 2``) aux.
        scale_m = (
            (torch.arange(m, device=DEVICE, dtype=torch.float32) + 1.0)
            .reshape(m, 1)
            .expand(m, n)
        )
        scale_n = torch.rand(n, device=DEVICE) + 0.5
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowwise_colwise_scale,
            (x, y, scale_m, scale_n),
            block_sizes=[64, 128, 32],
            tcgen05_strategy="role_local_monolithic",
            tcgen05_persistence_model="non_persistent",
            pid_type="flat",
        )
        ref = (x.float() @ y.float()) * scale_m.float() * scale_n.float().reshape(1, -1)
        # Relative check: a row-broadcast bug would scale row i by 1 instead of
        # (i+1), diverging by up to m x on the later rows.
        torch.testing.assert_close(out.float(), ref, atol=2.0, rtol=5e-2)
        self.assertFalse(out.float().isnan().any().item())
        self.assertIn("cute.nvgpu.tcgen05", code)

    def test_matmul_mma_tcgen05_fuses_three_broadcast_edge_loads(self) -> None:
        m, k, n = 64, 256, 8
        x = torch.empty((m, k), device=DEVICE, dtype=torch.float8_e4m3fn)
        y = torch.empty((k, n), device=DEVICE, dtype=torch.float8_e4m3fn)
        scale_m = torch.empty((m, 1), device=DEVICE).expand(m, n)
        scale_n0 = torch.empty(n, device=DEVICE)
        scale_n1 = torch.empty(n, device=DEVICE)
        args = (x, y, scale_m, scale_n0, scale_n1)
        config = helion.Config(
            block_sizes=[64, 16, 256],
            indexing=["tensor_descriptor"] * len(args),
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=1,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_l2_swizzle_size=1,
            tcgen05_persistence_model="static_persistent",
        )
        with patch_cute_mma_support():
            code = cute_matmul_mma_fp8_three_broadcast_scales.bind(args).to_code(config)

        self.assertIn(
            "for _edge_i in range(cute.size(tcgen05_tTR_gAux_subtile_0.shape))",
            code,
        )
        for aux_idx in (1, 2):
            self.assertNotIn(
                f"for _edge_i in range(cute.size("
                f"tcgen05_tTR_gAux_subtile_{aux_idx}.shape))",
                code,
            )
        for aux_idx in range(3):
            self.assertIn(
                f"tcgen05_aux_rmem_{aux_idx}[_edge_i] = "
                f"tcgen05_tTR_gAux_subtile_{aux_idx}[_edge_i]",
                code,
            )

    def _run_colvec_scale_row_dependent(
        self,
        block_sizes: list[int],
        *,
        m: int = 64,
        n: int = 256,
        **config_kwargs: object,
    ) -> str:
        # Shared body: per-row colvec scale with a STRONGLY row-dependent
        # ``scale_m`` (row i -> i+1). The colvec scalar fast-path is only valid
        # when each thread's epilogue fragment lies within one M row; if the
        # ``tcgen05_colvec_fragment_single_m_row`` predicate (epi_tile_m >= the
        # 128-lane TMEM datapath) were wrong, a thread spanning multiple rows
        # would read row 0's scale for every row and diverge by up to m x.
        # This is the runnable form of the per-thread M-extent check: a passing
        # numeric assertion proves the fragment was single-M-row wherever the
        # scalar arm was emitted. Returns the generated code for optional
        # inspection.
        k = 256
        x = (torch.randn(m, k, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(k, n, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        scale_m = (
            (torch.arange(m, device=DEVICE, dtype=torch.float32) + 1.0)
            .reshape(m, 1)
            .expand(m, n)
        )
        kwargs: dict[str, object] = {
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_persistence_model": "non_persistent",
            "pid_type": "flat",
        }
        kwargs.update(config_kwargs)
        code, out = code_and_output(
            cute_matmul_mma_fp8_colvec_scale,
            (x, y, scale_m),
            block_sizes=block_sizes,
            **kwargs,
        )
        ref = (x.float() @ y.float()) * scale_m.float()
        torch.testing.assert_close(out.float(), ref, atol=2.0, rtol=5e-2)
        self.assertFalse(out.float().isnan().any().item())
        return code

    def test_matmul_mma_tcgen05_fp8_colvec_scale_block_m64_row_dependent(self) -> None:
        # block_m=64: epi_tile_m=64 < 128, so a thread's fragment spans
        # multiple M rows and the predicate selects the dense materialize.
        # A wrong predicate (scalar read here) would scale row i by 1 instead
        # of (i+1); the row-dependent reference catches that.
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")
        torch.manual_seed(0)
        self._run_colvec_scale_row_dependent([64, 128, 32])

    def test_matmul_mma_tcgen05_fp8_colvec_scale_block_m128_row_dependent(
        self,
    ) -> None:
        # block_m=128: epi_tile_m=128, single-M-row fragment -- the #2742
        # scalar fast-path regime. Confirms the per-row value stays correct
        # under a row-dependent scale.
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")
        torch.manual_seed(0)
        self._run_colvec_scale_row_dependent([128, 128, 32])

    def test_matmul_mma_tcgen05_fp8_colvec_scale_2cta_m256_row_dependent(
        self,
    ) -> None:
        # block_m=256 + cluster_m=2 (2-CTA bm=128 family): the per-CTA epilogue
        # tile M is bm // 2 = 128, so the fragment is single-M-row and the
        # scalar fast-path is valid -- but only because the predicate uses
        # epi_tile_m (bm // 2), not bm. This is the branch of
        # ``tcgen05_colvec_fragment_single_m_row`` a plain ``bm >= 128`` would
        # also get right but a ``bm // 2``-unaware test would not exercise;
        # the row-dependent scale catches a wrong per-CTA tile-M derivation.
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")
        torch.manual_seed(0)
        self._run_colvec_scale_row_dependent(
            [256, 256, 64],
            m=256,
            n=256,
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
        )

    def test_matmul_mma_tcgen05_bf16_colvec_m_major_store_row_dependent(
        self,
    ) -> None:
        # An M-major 16-bit store (the transposed product's ``out.t()``)
        # loads TMEM with the 16-row atom, whose threads hold four rows of
        # the 128-row epilogue tile even at epi_tile_m=128, on one CTA and
        # on the CTA pair: the per-row bias must be read per element. Read
        # as one scalar per subtile, rows 8 apart took one row's bias; the
        # row-dependent bias catches that.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        torch.manual_seed(0)
        m, n, k = 512, 512, 256
        x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        wt = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16).t()
        b = (torch.arange(n, device=DEVICE, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        b_col = b.unsqueeze(1).expand(n, m)
        ref = x.float() @ wt.float() + b.float()
        for block_sizes, cluster_m in (([128, 128, 64], 1), ([256, 256, 64], 2)):
            with self.subTest(block_sizes=block_sizes):
                code, out = code_and_output(
                    matmul_colvec_transposed,
                    (x, wt, b_col),
                    block_sizes=block_sizes,
                    tcgen05_cluster_m=cluster_m,
                    pid_type="persistent_blocked",
                    tcgen05_persistence_model="static_persistent",
                )
                self.assertIn("COL_MAJOR", code)
                torch.testing.assert_close(out.float(), ref, atol=0.5, rtol=1e-2)

    def test_matmul_mma_tcgen05_bias_residual_takes_the_narrow_subtile(
        self,
    ) -> None:
        # A bias row and a residual (and two residuals) on the 256x256 CTA
        # pair take the (128, 32) epilogue subtile; with the epilogue-issued
        # ring its stages and TMA box follow the subtile, which a (128, 64)
        # box beside the (128, 32) stage would overrun.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        torch.manual_seed(0)
        m, n, k = 1024, 768, 512
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16).t()
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        residual = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        other = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        pair = {
            "block_sizes": [256, 256, 64],
            "tcgen05_cluster_m": 2,
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 5,
            "tcgen05_c_stages": 2,
        }
        exact = a.float() @ b.float()
        for aux_mode in ("epi_tma", "simt"):
            with self.subTest(kernel="bias_residual", aux_mode=aux_mode):
                out = torch.empty_like(residual)
                code, _ = code_and_output(
                    bias_residual_mm_into,
                    (a, b, bias, residual, out),
                    **pair,
                    tcgen05_aux_load_mode=aux_mode,
                )
                self.assertIn(
                    "tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(32))",
                    code,
                )
                torch.testing.assert_close(
                    out.float(),
                    exact + bias.float() + residual.float(),
                    atol=0.125,
                    rtol=1e-2,
                )
        with self.subTest(kernel="two_residuals"):
            # (two rings: the SMEM model prices them at the default subtile,
            # so four AB stages)
            code, out = code_and_output(
                two_residual_aux,
                (a, b, residual, other),
                **{**pair, "tcgen05_ab_stages": 4},
                tcgen05_aux_load_mode="epi_tma",
            )
            self.assertIn(
                "tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(32))",
                code,
            )
            torch.testing.assert_close(
                out.float(),
                exact + residual.float() + other.float(),
                atol=0.125,
                rtol=1e-2,
            )

    def test_matmul_mma_tcgen05_epi_tma_ring_runs_across_tiles(self) -> None:
        # The epilogue-issued ring on the static persistent walk: each tile's
        # last refills load the next tile's first stages, and that tile skips
        # its prefetch. 192 pair tiles over the GPU's pairs (two or three per
        # CTA pair) with swizzle 2, which pads the three N tiles to four: a
        # padding slot is no next tile, so the tile after it prefetches its own
        # stages (issued for the padding slot instead, they would stage another
        # tile's residual under it). The bias row beside the residual splits
        # each priced stage into two (128, 32) ones.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        torch.manual_seed(0)
        m, n, k = 16384, 768, 512
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16).t()
        bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        residual = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        expected = a.float() @ b.float() + bias.float() + residual.float()
        for block_n, ab_stages, aux_stages, ring in (
            (256, 5, None, "num_stages=4,"),
            # two (128, 32) subtiles per CTA on three stages: every refill
            # streams the next tile's subtile
            (64, 4, 3, "num_stages=3,"),
        ):
            with self.subTest(block_n=block_n):
                out = torch.empty_like(residual)
                code, _ = code_and_output(
                    bias_residual_mm_into,
                    (a, b, bias, residual, out),
                    block_sizes=[256, block_n, 64],
                    tcgen05_cluster_m=2,
                    pid_type="persistent_blocked",
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_ab_stages=ab_stages,
                    tcgen05_c_stages=2,
                    tcgen05_l2_swizzle_size=2,
                    tcgen05_aux_load_mode="epi_tma",
                    **(
                        {} if aux_stages is None else {"tcgen05_aux_stages": aux_stages}
                    ),
                )
                self.assertIn("_aux_lookahead_sched = ", code)
                self.assertIn(f"PipelineTmaAsync.create({ring}", code)
                torch.testing.assert_close(out.float(), expected, atol=0.125, rtol=1e-2)

    def test_matmul_mma_tcgen05_bf16_hoisted_residual_m_major_store(self) -> None:
        # The whole-fragment hoist of an exact-shape residual under an
        # M-major 16-bit store: four rows per thread, so the hoisted slice is
        # re-laid out onto the accumulator carrier. Loaded as it was, the
        # chain add failed with ``profile of input tuples doesn't match: (8,
        # (2, 2, 2))`` on one CTA and on the CTA pair.
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        torch.manual_seed(0)
        m, n, k = 512, 512, 256
        x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        wt = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16).t()
        res = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
        ref = x.float() @ wt.float() + res.float()
        for block_sizes, cluster_m in (([128, 128, 64], 1), ([256, 128, 64], 2)):
            with self.subTest(block_sizes=block_sizes):
                _, out = code_and_output(
                    matmul_residual_transposed,
                    (x, wt, res),
                    block_sizes=block_sizes,
                    tcgen05_cluster_m=cluster_m,
                    pid_type="persistent_blocked",
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_ab_stages=3,
                    tcgen05_aux_fragment_hoist=True,
                    tcgen05_aux_load_placement="pre_acc_wait",
                    tcgen05_aux_load_mode="simt",
                )
                torch.testing.assert_close(out.float(), ref, atol=0.125, rtol=1e-2)

    def test_matmul_mma_tcgen05_epilogue_exact_aux_block_m64(self) -> None:
        # Exact-shape (full (m, n), non-broadcast) fused aux at block_m=64.
        # The per-thread fragment spans multiple M rows, so the plain
        # ``.load()`` profile no longer matches the coalesced accumulator
        # carrier and the chain add hit ``profile of input tuples doesn't
        # match: (8, (2, 2, 2))``. Regression guard for the exact-shape arm
        # of the dense-materialization fix (distinct from the broadcast
        # rowvec/colvec arms).
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        m, k, n = 64, 256, 256
        x = (torch.randn(m, k, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(k, n, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        bias = torch.randn(m, n, device=DEVICE)
        code, out = code_and_output(
            cute_matmul_mma_epilogue_f32_bias,
            (x, y, bias),
            block_sizes=[64, 128, 32],
            tcgen05_strategy="role_local_monolithic",
            tcgen05_persistence_model="non_persistent",
            pid_type="flat",
        )
        ref = (x.float() @ y.float()) + bias.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        self.assertFalse(out.float().isnan().any().item())
        self.assertIn("cute.nvgpu.tcgen05", code)

    def test_matmul_mma_tcgen05_fp8_cluster_m2_persistent(self) -> None:
        """Test FP8 E4M3 with cluster_m=2 persistent scheduling."""
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(512, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(1024, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)

        # Use block_m=256 to enable is_two_cta (required for cluster_m=2 role-local)
        code, out = code_and_output(
            cute_matmul_mma_fp8,
            (x, y),
            block_sizes=[256, 256, 64],
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)

        # Verify FP8 dtype, tcgen05 backend, cluster_m=2, and persistent scheduler
        self.assertIn("cutlass.Float8E4M3FN", code)
        self.assertIn("cute.nvgpu.tcgen05", code)
        self.assertIn("(2, 1, 1)", code)  # cluster_m=2
        self.assertIn("StaticPersistentTileScheduler", code)

    def test_matmul_mma_tcgen05_fp8_two_cta_m128_codegen_and_correctness(
        self,
    ) -> None:
        """bm=128 + cluster_m=2 on fp8 selects the 2-CTA MMA (CTA tile 64xbn).

        The epilogue must use the per-CTA tile convention throughout:
        ``compute_epilogue_tile_shape((64, bn), True, ...)`` (whose tile is
        N-mode permuted), a kernel_desc with ``cta_tile_shape_mnk`` of
        ``(64, bn, bk)``, and a host TMA store atom built from the same
        expression via the ``epi_tile_raw_expr`` wrapper-plan key. A plain
        ``(m, n)`` tile on any side silently permutes the output.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 512, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(512, 384, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        code, out = code_and_output(
            cute_matmul_mma_fp8,
            (x, y),
            block_sizes=[128, 128, 128],
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        self.assertFalse(out.float().isnan().any().item())
        # 2-CTA MMA at the (128, bn) MMA tiler.
        self.assertIn("cute.nvgpu.tcgen05.CtaGroup.TWO", code)
        self.assertNotIn("cute.nvgpu.tcgen05.CtaGroup.ONE", code)
        # Per-CTA epilogue tile convention: (64, bn) + use_2cta=True, and the
        # kernel_desc carries the per-CTA tile.
        self.assertIn(
            "compute_epilogue_tile_shape((64, 128), True",
            code,
        )
        self.assertIn("'cta_tile_shape_mnk': (64, 128, 128)", code)
        self.assertIn("get_tmem_load_op((64, 128, 128)", code)
        # Host TMA store atom is built from the device-exact tile expression.
        self.assertIn("'epi_tile_raw_expr'", code)
        # The resolved CtaGroup decision is recorded for the host wrapper.
        self.assertIn("'use_2cta_instrs': True", code)

    def test_matmul_mma_tcgen05_fp8_two_cta_m128_rowvec_scale(self) -> None:
        """Fused rowvec-scale epilogue on the bm=128 2-CTA family.

        The rowvec aux fragment is partitioned through the same N-mode
        permuted epilogue tile as the accumulator; a convention mismatch
        shows up as scrambled (not just scaled-wrong) output.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 512, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(512, 256, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        scale_n = torch.rand(256, device=DEVICE) + 0.5
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowvec_scale,
            (x, y, scale_n),
            block_sizes=[128, 128, 128],
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
        )
        ref = (x.float() @ y.float()) * scale_n.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        self.assertFalse(out.float().isnan().any().item())
        self.assertIn("cute.nvgpu.tcgen05.CtaGroup.TWO", code)
        self.assertIn("compute_epilogue_tile_shape((64, 128), True", code)

    def test_matmul_mma_tcgen05_fp8_two_cta_m128_rowvec_prewait_hoist(self) -> None:
        """The bm=128 2-CTA family pre-hoists rowvec aux above the acc wait.

        One whole-fragment ``autovec_copy`` into registers is emitted in the
        per-tile setup (before the accumulator ``consumer_wait``) so the
        rowvec GMEM latency hides under the MMA wait; the per-subtile loop
        slices the register tensor instead of issuing per-subtile LDGs.
        The cluster-N=1 bm=256 family must keep the per-subtile GMEM load (the
        whole-tile register hoist historically caused spills there).
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 512, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(512, 256, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        scale_n = torch.rand(256, device=DEVICE) + 0.5
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowvec_scale,
            (x, y, scale_n),
            block_sizes=[128, 128, 128],
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        ref = (x.float() @ y.float()) * scale_n.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        # Whole-fragment register hoist present...
        self.assertIn("tcgen05_aux_rmem_full_", code)
        hoist_pos = code.index("cute.autovec_copy(tcgen05_tTR_gAux_grouped_")
        # ...and emitted before the accumulator consumer_wait.
        acc_wait_pos = code.index(".consumer_wait(tcgen05_acc_consumer_state)")
        self.assertLess(hoist_pos, acc_wait_pos)
        # The subtile loop reads the register tensor, not per-subtile GMEM.
        self.assertNotIn("tcgen05_tTR_gAux_subtile_", code)
        self.assertNotIn("tcgen05_aux_rowvec_smem_layout_", code)

        # bm=256 cannot use the whole-fragment register hoist, so it stages the
        # rowvec once per warp in SMEM instead.
        code256 = cute_matmul_mma_fp8_rowvec_scale.bind((x, y, scale_n)).to_code(
            helion.Config(
                block_sizes=[256, 128, 128],
                tcgen05_cluster_m=2,
                pid_type="persistent_blocked",
                tcgen05_aux_load_placement="pre_acc_wait",
            )
        )
        self.assertNotIn("tcgen05_aux_rmem_full_", code256)
        self.assertIn("tcgen05_aux_rowvec_smem_layout_", code256)

    def test_matmul_mma_tcgen05_fp8_rowvec_warp_staging_configs(self) -> None:
        """Warp-private rowvec staging follows the measured profitability rule.

        The stage is one 32-lane x 128-bit tiled copy per warp, so the row
        must be a whole number of those tiles (bn % (32 * copy_elems) == 0:
        128 for fp32, 256 for 16-bit); a shorter row let the upper lanes copy
        past it into the next warp's stage (bn=64 fp32 produced wrong
        results) and now takes the per-subtile GMEM path.
        """
        x = torch.empty((256, 512), device=DEVICE, dtype=torch.float8_e4m3fn)
        y = torch.empty((512, 256), device=DEVICE, dtype=torch.float8_e4m3fn)
        scale_n = torch.empty(256, device=DEVICE)
        cases = (
            ("single_cta", [128, 128, 128], {}, "stage"),
            (
                "two_cta_cluster_n1",
                [256, 128, 128],
                {"tcgen05_cluster_m": 2},
                "stage",
            ),
            (
                "four_cta_cluster_n2",
                [256, 128, 128],
                {"tcgen05_cluster_m": 2, "tcgen05_cluster_n": 2},
                "stage",
            ),
            ("bn64", [128, 64, 128], {}, "gmem"),
            (
                "two_cta_m128_register_hoist",
                [128, 128, 128],
                {"tcgen05_cluster_m": 2},
                "register",
            ),
            ("bk64", [128, 128, 64], {}, "stage"),
            ("bn256", [128, 256, 128], {}, "stage"),
            ("bn64_bk64", [128, 64, 64], {}, "gmem"),
            ("bn32_break_even", [128, 32, 128], {}, "gmem"),
            (
                "unmeasured_single_cta_bm256",
                [256, 128, 128],
                {},
                "gmem",
            ),
            (
                "two_cta_bn64",
                [256, 64, 128],
                {"tcgen05_cluster_m": 2},
                "gmem",
            ),
            (
                "two_cta_bn64_cluster_n2",
                [256, 64, 128],
                {"tcgen05_cluster_m": 2, "tcgen05_cluster_n": 2},
                "gmem",
            ),
            (
                "explicit_epi_m64",
                [128, 64, 128],
                {
                    "tcgen05_layout_strategy": "explicit_epi_tile",
                    "tcgen05_layout_overrides_epi_tile_m": 64,
                    "tcgen05_layout_overrides_epi_tile_n": 64,
                    "tcgen05_layout_overrides_d_store_box_n": 64,
                },
                "gmem",
            ),
        )
        with patch_cute_mma_support():
            for name, block_sizes, extra_config, expected_path in cases:
                with self.subTest(name=name):
                    config_kwargs: dict[str, object] = {
                        "pid_type": "persistent_blocked",
                        "tcgen05_aux_load_placement": "pre_acc_wait",
                    }
                    config_kwargs.update(extra_config)
                    code = cute_matmul_mma_fp8_rowvec_scale.bind(
                        (x, y, scale_n)
                    ).to_code(
                        helion.Config(
                            block_sizes=block_sizes,
                            **config_kwargs,
                        )
                    )
                    if expected_path == "stage":
                        self.assertIn("tcgen05_aux_rowvec_smem_layout_", code)
                    else:
                        self.assertNotIn("tcgen05_aux_rowvec_smem_layout_", code)
                    if expected_path == "register":
                        self.assertIn("tcgen05_aux_rmem_full_", code)
                    else:
                        self.assertNotIn("tcgen05_aux_rmem_full_", code)

            # 16-bit rows consumed by the FP32 root op take the promoted
            # CTA-shared FP32 stage (one 128-thread copy) at any bn the copy
            # covers; the per-warp stage stays FP32-only.
            bf16_scale_n = torch.empty(256, device=DEVICE, dtype=torch.bfloat16)
            for bn in (128, 256):
                with self.subTest(bf16_bn=bn):
                    code = cute_matmul_mma_fp8_rowvec_scale.bind(
                        (x, y, bf16_scale_n)
                    ).to_code(
                        helion.Config(
                            block_sizes=[128, bn, 128],
                            pid_type="persistent_blocked",
                            tcgen05_aux_load_placement="pre_acc_wait",
                        )
                    )
                    self.assertIn("tcgen05_aux_rowvec_smem_layout_", code)
                    self.assertIn(f"cute.make_layout(({bn},), stride=(1,))", code)
                    self.assertIn("alloc_smem(cutlass.Float32", code)

    def test_matmul_mma_tcgen05_fp8_four_cta_rowvec_scale_staging(self) -> None:
        """The bm256 cluster-N=2 rowvec staging path is numerically correct."""
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        m, k, n = 512, 512, 256
        x = (torch.randn(m, k, device=DEVICE) * 0.2).to(torch.float8_e4m3fn)
        y = (torch.randn(k, n, device=DEVICE) * 0.2).to(torch.float8_e4m3fn)
        scale_n = torch.linspace(0.5, 1.5, n, device=DEVICE)
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowvec_scale,
            (x, y, scale_n),
            block_sizes=[256, 128, 128],
            pid_type="persistent_blocked",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=1,
            tcgen05_c_stages=2,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        ref = (x.float() @ y.float()) * scale_n.reshape(1, -1)
        torch.testing.assert_close(out.float(), ref, atol=2.0, rtol=5e-2)
        self.assertFalse(out.float().isnan().any().item())
        self.assertIn("tcgen05_aux_rowvec_smem_layout_", code)

    def test_matmul_mma_tcgen05_fp8_four_cta_broadcast_scale_reuse(self) -> None:
        """The bm256 cluster-N=2 scale reuse path is numerically correct."""
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        m, k, n = 512, 512, 256
        x = (torch.randn(m, k, device=DEVICE) * 0.2).to(torch.float8_e4m3fn)
        y = (torch.randn(k, n, device=DEVICE) * 0.2).to(torch.float8_e4m3fn)
        scale_m = (
            (torch.arange(m, device=DEVICE, dtype=torch.float32) + 1.0)
            .reshape(m, 1)
            .expand(m, n)
        )
        scale_n = torch.linspace(0.5, 1.5, n, device=DEVICE)
        code, out = code_and_output(
            cute_matmul_mma_fp8_rowwise_colwise_scale,
            (x, y, scale_m, scale_n),
            block_sizes=[256, 128, 128],
            pid_type="persistent_blocked",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=1,
            tcgen05_c_stages=2,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        ref = (x.float() @ y.float()) * scale_m * scale_n.reshape(1, -1)
        torch.testing.assert_close(out.float(), ref, atol=2.0, rtol=5e-2)
        self.assertFalse(out.float().isnan().any().item())
        self.assertIn("tcgen05_aux_rowvec_smem_layout_", code)
        self.assertIn("tcgen05_colvec_scalar_full_", code)

    def test_matmul_mma_tcgen05_f16_rowvec_bias_promoted_f32_stage(self) -> None:
        """A 16-bit ``acc + bias[n]`` row is staged once per tile as FP32.

        The root carrier op promotes the fp16 row to FP32, so converting it
        once during the cooperative stage copy is bit-identical and removes
        the 64 per-thread converts every subtile repeated (2048x4096x2048
        fp16 bias GEMM: 27.14 -> 26.91 us device time on B200).
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        torch.manual_seed(0)
        m, k, n = 256, 512, 512
        x = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
        y = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(n, device=DEVICE, dtype=torch.float16)
        ref = (x.float() @ y.float() + bias.float()).to(torch.float16)
        for bn in (256, 128, 64):
            with self.subTest(bn=bn):
                code, out = code_and_output(
                    cute_matmul_mma_epilogue,
                    (x, y, bias),
                    block_sizes=[256, bn, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=2,
                    tcgen05_ab_stages=6,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_aux_load_placement="pre_acc_wait",
                )
                torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-1)
                self.assertIn(
                    "tcgen05_aux_rowvec_smem_layout_0 = "
                    f"cute.make_layout(({bn},), stride=(1,))",
                    code,
                )
                self.assertIn(
                    "tcgen05_aux_rowvec_smem_ptr_0 = cute.arch.alloc_smem("
                    "cutlass.Float32",
                    code,
                )
                # One cooperative copy (128 threads, or whole warps of one
                # element for rows narrower than 128) converts the row before
                # the epilogue barrier that publishes it, all ahead of the
                # accumulator wait.
                copy_pos = code.index(
                    "cute.autovec_copy(tcgen05_aux_rowvec_smem_part_0_f32, "
                    "tcgen05_aux_rowvec_smem_part_0)"
                )
                self.assertIn(".load().to(cutlass.Float32))", code[:copy_pos])
                threads, elems = (128, bn // 128) if bn >= 128 else (bn, 1)
                self.assertIn(
                    f"cute.make_layout({threads}), cute.make_layout({elems}))",
                    code,
                )
                self.assertEqual(
                    f"if tcgen05_epi_tidx < cutlass.Int32({threads}):" in code,
                    threads < 128,
                )
                barrier_pos = code.index(
                    "tcgen05_epilog_sync_barrier.arrive_and_wait()", copy_pos
                )
                self.assertLess(
                    barrier_pos,
                    code.index(".consumer_wait(tcgen05_acc_consumer_state)"),
                )
                # The per-subtile reads load FP32 straight into the carrier op.
                self.assertIn(
                    "tcgen05_aux_rmem_0 = cute.make_rmem_tensor("
                    "tcgen05_tTR_gAux_subtile_0.layout, cutlass.Float32)",
                    code,
                )
                # The plan picks the (128, 32) epilogue subtile for the promoted
                # row (the default (128, 64) spills), on every side: kernel
                # plan / store body expression and the wrapper-side store box.
                self.assertIn("(cute.make_layout(128), cute.make_layout(32))", code)
                self.assertIn("'epi_tile_n': 32", code)
                self.assertIn("'d_store_box_n': 32", code)
                self.assertNotIn(
                    "tcgen05_aux_rmem_0 = cute.make_rmem_tensor("
                    "tcgen05_tTR_gAux_subtile_0.layout, cutlass.Float16)",
                    code,
                )

    def test_matmul_mma_tcgen05_f16_rowvec_bias_keeps_source_dtype_in_chains(
        self,
    ) -> None:
        """Only the single-step FP32 root op admits the promoted stage."""
        x = torch.empty((256, 512), device=DEVICE, dtype=torch.float16)
        y = torch.empty((512, 512), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(512, device=DEVICE, dtype=torch.float16)
        with patch_cute_mma_support():
            config = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=2,
                tcgen05_ab_stages=6,
                tcgen05_aux_load_placement="pre_acc_wait",
            )
            code = cute_matmul_mma_epilogue.bind((x, y, bias)).to_code(config)
            self.assertIn("alloc_smem(cutlass.Float32", code)
            self.assertIn("(cute.make_layout(128), cute.make_layout(32))", code)
            # With the subtile comes the explicit-store family's no-unroll K
            # loop, on the TMA warp and on the MMA warp.
            k_loop = "for tile_offset_2 in cutlass.range(cutlass.Int32(0), "
            self.assertEqual(code.count(k_loop), 2)
            self.assertEqual(
                code.count(
                    k_loop
                    + "cutlass.Int32(512), cutlass.Int32(_BLOCK_SIZE_2), unroll=1):"
                ),
                2,
            )
            self.assertNotIn("for tile_offset_2 in range(", code)
            # relu(acc + bias) reads the 16-bit bias as FP32 before relu, so it
            # also stages the promoted FP32 row and takes the (128, 32) subtile.
            code = cute_matmul_mma_epilogue_relu_bias.bind((x, y, bias)).to_code(config)
            self.assertIn("tcgen05_aux_rowvec_smem_layout_", code)
            self.assertIn("(cute.make_layout(128), cute.make_layout(32))", code)
            self.assertEqual(
                code.count(
                    k_loop
                    + "cutlass.Int32(512), cutlass.Int32(_BLOCK_SIZE_2), unroll=1):"
                ),
                2,
            )

            # A rounded 16-bit add (``acc.to(fp16) + bias``) does not widen the
            # row to FP32, so it stays unstaged and keeps the default subtile.
            @helion.kernel(backend="cute", static_shapes=True)
            def cute_matmul_mma_epilogue_rounded_bias(
                a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
            ) -> torch.Tensor:
                m_dim, k_dim = a.size()
                _, n_dim = b.size()
                out = torch.empty([m_dim, n_dim], dtype=a.dtype, device=a.device)
                for tile_m, tile_n in hl.tile([m_dim, n_dim]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k_dim):
                        acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
                    out[tile_m, tile_n] = acc.to(a.dtype) + c[tile_n]
                return out

            rounded_code = cute_matmul_mma_epilogue_rounded_bias.bind(
                (x, y, bias)
            ).to_code(config)
            self.assertNotIn("tcgen05_aux_rowvec_smem_layout_", rounded_code)
            self.assertNotIn(
                "(cute.make_layout(128), cute.make_layout(32))", rounded_code
            )
            self.assertIn("compute_epilogue_tile_shape(", rounded_code)
            self.assertNotIn("unroll=1", rounded_code)
            self.assertEqual(rounded_code.count("for tile_offset_2 in range("), 2)

    def test_matmul_mma_tcgen05_promoted_subtile_only_with_the_stage(self) -> None:
        """The (128, 32) subtile follows the store lowering's staging admission.

        Plan and store share one predicate (``aux_leaf_takes_promoted_f32_stage``):
        the cooperative copy shape that gates the stage is the shared one, and
        across tile widths the render carries the promoted stage exactly when
        it carries the (128, 32) subtile (bn=16 admits neither).
        """
        from helion._compiler.cute.cute_epilogue import tcgen05_rowvec_stage_copy_shape

        shapes = {
            (256, 2048): (128, 2),
            (128, 2048): (128, 1),
            (64, 2048): (64, 1),
            (32, 2048): (32, 1),
            (16, 2048): None,
            (256, 2049): None,
            (256, None): None,
        }
        for (bn, extent), expected in shapes.items():
            self.assertEqual(
                tcgen05_rowvec_stage_copy_shape(
                    epi_warp_count=4, bn=bn, aux_extent=extent
                ),
                expected,
                (bn, extent),
            )
        x = torch.empty((256, 512), device=DEVICE, dtype=torch.float16)
        y = torch.empty((512, 512), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(512, device=DEVICE, dtype=torch.float16)
        configs: dict[tuple[int, int, int], dict[str, int]] = {
            (256, 256, 2): {"tcgen05_ab_stages": 6},
            (256, 64, 2): {"tcgen05_ab_stages": 9, "tcgen05_c_stages": 2},
            (128, 64, 1): {
                "tcgen05_ab_stages": 8,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
            },
            (128, 16, 1): {
                "tcgen05_ab_stages": 4,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
            },
        }
        with patch_cute_mma_support():
            bound = cute_matmul_mma_epilogue.bind((x, y, bias))
            for (bm, bn, cluster), extra in configs.items():
                with self.subTest(bm=bm, bn=bn, cluster=cluster):
                    config = helion.Config(
                        block_sizes=[bm, bn, 64],
                        pid_type="persistent_interleaved",
                        tcgen05_cluster_m=cluster,
                        tcgen05_cluster_n=cluster,
                        tcgen05_aux_load_placement="pre_acc_wait",
                        **extra,
                    )
                    code = bound.to_code(config)
                    staged = "tcgen05_aux_rowvec_smem_layout_0" in code
                    subtile = "(cute.make_layout(128), cute.make_layout(32))" in code
                    self.assertEqual(staged, subtile)
                    self.assertEqual(staged, bn % 32 == 0)

    def test_matmul_mma_tcgen05_plain_two_cta_takes_the_narrow_subtile(self) -> None:
        """Plain 16-bit stores on the 256-wide two-CTA tile take (128, 32).

        The matmul plan gives the accumulator-only epilogue the promoted
        rows' subtile and, at bk=64, the explicit-store family's no-unroll K
        loop (2x1 256x256x64 ab6 fp16 at 4096x1024x4096: 29.4 -> 28.1 us).
        Narrower tiles already take (128, 32) from CuTe's default rule, and
        one-CTA tiles, fp8 operands, unstaged aux rows, two-store fanout and
        bk=128's K loop keep what they had. The SMEM model prices the subtile
        the same way: two stores keep the with-source (128, 64) subtile and
        its 64 KiB of C rings, so ab=6 is refused there before codegen.
        """
        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float16)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float16)
        narrow = "(cute.make_layout(128), cute.make_layout(32))"
        nounroll = "in cutlass.range(cutlass.Int32(0), cutlass.Int32(4096), "

        def render(
            kernel: Kernel, args: tuple[torch.Tensor, ...], **cfg: object
        ) -> str:
            values: dict[str, object] = {
                "block_sizes": [256, 256, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 6,
                "tcgen05_c_stages": 2,
                **cfg,
            }
            return kernel.bind(args).to_code(helion.Config(**values))

        with patch_cute_mma_support():
            code = render(cute_matmul_mma, (x, y))
            self.assertIn(narrow, code)
            self.assertNotIn("compute_epilogue_tile_shape(", code)
            self.assertEqual(code.count(nounroll), 2)
            self.assertNotIn("for tile_offset_2 in range(", code)
            # 2x2 and bf16 the same; bk=128 takes the subtile without the
            # no-unroll loop (its envelope is bk=64).
            code = render(cute_matmul_mma, (x, y), tcgen05_cluster_n=2)
            self.assertIn(narrow, code)
            self.assertEqual(code.count(nounroll), 2)
            code = render(
                cute_matmul_mma,
                (x.to(torch.bfloat16), y.to(torch.bfloat16)),
            )
            self.assertIn(narrow, code)
            code = render(
                cute_matmul_mma,
                (x, y),
                block_sizes=[256, 256, 128],
                tcgen05_ab_stages=3,
            )
            self.assertIn(narrow, code)
            self.assertNotIn("unroll=1", code)
            self.assertEqual(code.count("for tile_offset_2 in range("), 2)
            # The 128-wide two-CTA tile and the one-CTA tile keep the default
            # rule ((128, 32) already at 128 wide, (128, 64) on 128x256).
            for cfg in (
                {"block_sizes": [256, 128, 64], "tcgen05_ab_stages": 8},
                {
                    "block_sizes": [128, 256, 64],
                    "tcgen05_cluster_m": 1,
                    "tcgen05_ab_stages": 3,
                    "tcgen05_cta_group": "auto",
                    "tcgen05_acc_stages": 2,
                    "l2_groupings": [1],
                    "tcgen05_l2_swizzle_size": 1,
                    "tcgen05_persistence_model": "static_persistent",
                    "tcgen05_strategy": "role_local_monolithic",
                    "tcgen05_layout_strategy": "default",
                },
            ):
                code = render(cute_matmul_mma, (x, y), **cfg)
                self.assertNotIn(narrow, code, cfg)
                self.assertIn("compute_epilogue_tile_shape(", code, cfg)
                self.assertNotIn("unroll=1", code, cfg)
            # fp8 operands, an unstaged aux row and a two-store fanout keep
            # the default subtile and the unrolled loop.
            x8 = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float8_e4m3fn)
            y8 = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float8_e4m3fn)
            code = render(cute_matmul_mma_fp8, (x8, y8), tcgen05_ab_stages=12)
            self.assertNotIn(narrow, code)
            self.assertNotIn("unroll=1", code)
            bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)

            @helion.kernel(backend="cute", static_shapes=True)
            def cute_matmul_mma_epilogue_rounded_bias_local(
                a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
            ) -> torch.Tensor:
                m_dim, k_dim = a.size()
                _, n_dim = b.size()
                out = torch.empty([m_dim, n_dim], dtype=a.dtype, device=a.device)
                for tile_m, tile_n in hl.tile([m_dim, n_dim]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k_dim):
                        acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
                    out[tile_m, tile_n] = acc.to(a.dtype) + c[tile_n]
                return out

            code = render(
                cute_matmul_mma_epilogue_rounded_bias_local,
                (x, y, bias),
                tcgen05_aux_load_placement="pre_acc_wait",
            )
            self.assertNotIn(narrow, code)
            self.assertNotIn("unroll=1", code)
            # Two stores: codegen keeps the with-source (128, 64) subtile
            # (``tcgen05_plain_narrow_subtile`` wants one output store and no
            # aux descriptors), and the arena model charges two such C rings
            # (64 KiB), so the plain kernel's ab=6 overflows at 256x256x64
            # (NVVM rejected the compiled kernel) and ab=5 is the deepest fit.
            with self.assertRaisesRegex(
                InvalidConfig, r"beside 2 C rings \(one per output store"
            ):
                render(cute_matmul_mma_two_outputs, (x, y))
            code = render(cute_matmul_mma_two_outputs, (x, y), tcgen05_ab_stages=5)
            self.assertNotIn(narrow, code)
            self.assertIn("compute_epilogue_tile_shape(", code)
            self.assertNotIn("unroll=1", code)
            self.assertEqual(code.count("for tile_offset_2 in range("), 2)

    def test_matmul_mma_tcgen05_fp8_rowvec_bn64_gmem_path_is_correct(self) -> None:
        """bn=64 fp32 rows no longer stage (the copy tile overran the row)."""
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 512, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(512, 256, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        scale_n = torch.rand(256, device=DEVICE) + 0.5
        ref = (x.float() @ y.float()) * scale_n.float()
        for block_sizes, extra in (
            ([128, 64, 128], {}),
            ([256, 64, 128], {"tcgen05_cluster_m": 2, "tcgen05_cluster_n": 2}),
        ):
            with self.subTest(block_sizes=block_sizes, **extra):
                code, out = code_and_output(
                    cute_matmul_mma_fp8_rowvec_scale,
                    (x, y, scale_n),
                    block_sizes=block_sizes,
                    pid_type="persistent_blocked",
                    tcgen05_aux_load_placement="pre_acc_wait",
                    **extra,
                )
                self.assertNotIn("tcgen05_aux_rowvec_smem_layout_", code)
                torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)

    def test_matmul_mma_tcgen05_two_cta_one_shot_prologue_teardown(self) -> None:
        """Clustered one-tile-per-CTA kernels: TMA role before the cluster wait,
        no CTA-wide TMEM publication sync, TMEM freed inside the epilogue."""
        x = torch.empty((512, 512), device=DEVICE, dtype=torch.float16)
        y = torch.empty((512, 512), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(512, device=DEVICE, dtype=torch.float16)
        with patch_cute_mma_support():
            code = cute_matmul_mma_epilogue.bind((x, y, bias)).to_code(
                helion.Config(
                    block_sizes=[256, 256, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=2,
                    tcgen05_ab_stages=6,
                    tcgen05_aux_load_placement="pre_acc_wait",
                )
            )
        self.assertNotIn("cute.arch.sync_threads()", code)
        arrive = code.index("cutlass.pipeline.pipeline_init_arrive(")
        tma_role = code.index("cute.arch.griddepcontrol_wait()")
        allocate = code.index("tcgen05_tmem_allocator.allocate(")
        self.assertLess(arrive, tma_role)
        self.assertLess(tma_role, allocate)
        # The TMA role joins the pipeline-init barrier, acquires stage 0 and
        # only then waits for the dependent launch.
        role_wait = code.index("cutlass.pipeline.pipeline_init_wait(")
        first_acquire = code.index("tcgen05_ab_pipeline.producer_acquire(")
        self.assertLess(role_wait, first_acquire)
        self.assertLess(first_acquire, tma_role)
        self.assertIn(
            "if not tcgen05_tma_warp:\n        cutlass.pipeline.pipeline_init_wait(",
            code,
        )
        self.assertLess(
            code.index("tcgen05_tmem_allocator.relinquish_alloc_permit()"),
            code.index("tcgen05_tmem_allocator.wait_for_alloc()"),
        )
        # The one-tile epilogue frees TMEM after issuing its last TMA store.
        self.assertLess(
            code.rindex("cute.copy(tcgen05_tma_store_atom"),
            code.index("tcgen05_tmem_allocator.free("),
        )
        self.assertEqual(code.count("tcgen05_c_pipeline.producer_tail()"), 1)
        self.assertLess(
            code.index("tcgen05_acc_pipeline.producer_tail("),
            code.index("tcgen05_c_pipeline.producer_tail()"),
        )

    def test_matmul_mma_tcgen05_one_cta_one_shot_hoists_tma_role(self) -> None:
        """Plain one-tile-per-CTA kernels: the TMA-load role runs ahead of the
        pipeline-init named barrier and joins it itself before its first stage."""
        x = torch.empty((512, 512), device=DEVICE, dtype=torch.float16)
        y = torch.empty((512, 512), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(512, device=DEVICE, dtype=torch.float16)
        config = helion.Config(
            block_sizes=[128, 64, 128],
            pid_type="persistent_interleaved",
            tcgen05_ab_stages=3,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        with patch_cute_mma_support():
            code = cute_matmul_mma_epilogue.bind((x, y, bias)).to_code(config)
        fence = code.index("cute.arch.mbarrier_init_fence()")
        tma_role = code.index(
            "if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5):"
        )
        publication = code.index(
            "if not tcgen05_epi_active and (not tcgen05_tma_warp) or "
            "tcgen05_warp_idx == cutlass.Int32(0):\n"
            "        tcgen05_pipeline_init_barrier.arrive_and_wait()"
        )
        self.assertLess(fence, tma_role)
        self.assertLess(tma_role, publication)
        role_wait = code.index(
            "tcgen05_pipeline_init_barrier.arrive_and_wait()", tma_role
        )
        self.assertLess(role_wait, code.index("tcgen05_ab_pipeline.producer_acquire("))
        self.assertLess(role_wait, publication)
        self.assertEqual(
            code.count("tcgen05_pipeline_init_barrier.arrive_and_wait()"), 2
        )
        # The one-tile epilogue frees TMEM after issuing its last TMA store.
        self.assertLess(
            code.rindex("cute.copy(tcgen05_tma_store_atom"),
            code.index("tcgen05_tmem_allocator.free("),
        )

        # More tiles than CTAs: the role loops, so it keeps the prefix wait.
        x = torch.empty((2048, 512), device=DEVICE, dtype=torch.float16)
        y = torch.empty((512, 2048), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)
        with patch_cute_mma_support():
            code = cute_matmul_mma_epilogue.bind((x, y, bias)).to_code(config)
        self.assertIn("while tcgen05_role_local_0_work_tile.is_valid_tile:", code)
        self.assertIn(
            "if not tcgen05_epi_active or tcgen05_warp_idx == cutlass.Int32(0):\n"
            "        tcgen05_pipeline_init_barrier.arrive_and_wait()",
            code,
        )
        self.assertEqual(
            code.count("tcgen05_pipeline_init_barrier.arrive_and_wait()"), 1
        )
        self.assertLess(
            code.index("tcgen05_pipeline_init_barrier.arrive_and_wait()"),
            code.index(
                "if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5):"
            ),
        )

    def test_matmul_mma_tcgen05_one_cta_one_shot_hoisted_role_is_correct(self) -> None:
        """The hoisted plain-path TMA role computes the same bias GEMM."""
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        torch.manual_seed(0)
        m, k, n = 256, 512, 512
        x = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
        y = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(n, device=DEVICE, dtype=torch.float16)
        ref = (x.float() @ y.float() + bias.float()).to(torch.float16)
        for placement in ("pre_acc_wait", "post_acc_wait"):
            with self.subTest(placement=placement):
                code, out = code_and_output(
                    cute_matmul_mma_epilogue,
                    (x, y, bias),
                    block_sizes=[128, 64, 128],
                    pid_type="persistent_interleaved",
                    tcgen05_ab_stages=3,
                    tcgen05_acc_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_aux_load_placement=placement,
                )
                torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-1)
                self.assertEqual(
                    code.count("tcgen05_pipeline_init_barrier.arrive_and_wait()"), 2
                )
                self.assertIn(
                    "if not tcgen05_epi_active and (not tcgen05_tma_warp)", code
                )

    def test_matmul_mma_tcgen05_rowvec_bias_seeds_deep_cluster_n2(self) -> None:
        """The bias GEMM seeds the static 2x2 family at bk=128/ab=3 and 64x6."""
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float16)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)
        # The paired-pipeline family (persistent_blocked; the allocation
        # proof covers the bias row) seeds every tile beside these; the
        # static 2x2 family is the persistent_interleaved one.  The row
        # bias needs no producer warp, so the CLC 2x2 twin of the plain
        # family's seed joins them on the 256-row pair (the M-paired
        # 512-row tiles have their own seeds).
        cluster_n2 = [
            seed.config
            for seed in cute_matmul_mma_epilogue.bind(
                (x, y, bias)
            ).config_spec.autotune_seed_configs()
            if seed.config.get("tcgen05_cluster_n") == 2
            and seed.config["pid_type"] != "persistent_blocked"
            and seed.config["block_sizes"][0] == 256
        ]
        clc = [
            seed
            for seed in cluster_n2
            if seed.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        self.assertEqual(
            [
                (seed["block_sizes"], seed["tcgen05_warp_spec_scheduler_warps"])
                for seed in clc
            ],
            [([256, 256, 128], 1)],
        )
        seeds = [
            seed
            for seed in cluster_n2
            if seed.get("tcgen05_persistence_model", "static_persistent")
            == "static_persistent"
        ]
        staged = sorted(
            (seed["block_sizes"][1], seed["block_sizes"][2], seed["tcgen05_ab_stages"])
            for seed in seeds
        )
        # The 256x256 pairs hold one tile per CTA here (128 CTAs), so the
        # multi-tile 256x128 pair seed (deepest ring, resident-cluster cap)
        # joins the 2x2 family.
        self.assertEqual(staged, [(128, 64, 8), (256, 64, 6), (256, 128, 3)])
        for seed in seeds:
            self.assertEqual(seed["tcgen05_cluster_m"], 2)
            self.assertEqual(seed["tcgen05_aux_load_placement"], "pre_acc_wait")
            self.assertEqual(seed["pid_type"], "persistent_interleaved")
            # Every 2x2 seed stays persistent over the co-resident clusters:
            # the 256x128 seed's 64 clusters exceed what a B200 or GB300
            # co-schedules (33 or 36), and the 256x256 seeds' 32 fit, so the
            # cap launches their grids unchanged.
            self.assertEqual(seed["tcgen05_persistent_grid_cap"], "resident_clusters")

    def test_matmul_mma_tcgen05_one_wave_seeds_and_projection(self) -> None:
        """GEMMs whose 256x256 grid idles most SMs seed one-wave tiles.

        fp16 1024^3 with a bias: the one-CTA 128x64x64 tile (128 CTAs, ring
        of 8) and the two-CTA 256x64x64 tile (128 CTAs, ring of 9; 2x1 and
        2x2) join the seeds, and the search's fix-invalid projection keeps
        the narrow two-CTA tile instead of widening it to 256x256.  The
        2048x4096x2048 shape fills the machine with 256x256 tiles and gets
        no one-wave seeds.
        """
        x = torch.empty((1024, 1024), device=DEVICE, dtype=torch.float16)
        y = torch.empty((1024, 1024), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(1024, device=DEVICE, dtype=torch.float16)
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            spec = cute_matmul_mma_epilogue.bind((x, y, bias)).config_spec
            # The paired-pipeline family (persistent_blocked) seeds every
            # tile, 256x256 pairs included, as it does for a plain GEMM; the
            # allocation proof covers the bias row. The families below are
            # the one-wave-gated ones.
            seed_configs = [
                dict(seed.config)
                for seed in spec.autotune_seed_configs()
                if seed.config.get("pid_type") != "persistent_blocked"
            ]
            tiles = {
                (
                    tuple(seed["block_sizes"]),
                    seed.get("tcgen05_cluster_m", 1),
                    seed.get("tcgen05_cluster_n", 1),
                ): seed
                for seed in seed_configs
            }
            self.assertEqual(tiles[((128, 64, 64), 1, 1)]["tcgen05_ab_stages"], 8)
            self.assertEqual(tiles[((256, 64, 64), 2, 1)]["tcgen05_ab_stages"], 9)
            self.assertEqual(tiles[((256, 64, 64), 2, 2)]["tcgen05_ab_stages"], 9)
            for key in (
                ((128, 64, 64), 1, 1),
                ((256, 64, 64), 2, 1),
                ((256, 64, 64), 2, 2),
            ):
                seed = tiles[key]
                self.assertEqual(seed["pid_type"], "persistent_interleaved")
                self.assertEqual(seed["tcgen05_aux_load_placement"], "pre_acc_wait")
                self.assertEqual(seed["tcgen05_c_stages"], 2)
                self.assertEqual(seed["tcgen05_l2_swizzle_size"], 1)
            constraints = spec.tcgen05.cluster_m2_search_constraints
            self.assertIsNotNone(constraints)
            self.assertTrue(constraints.allow_one_wave_tiles)
            # Only the one-wave tiles clear the quarter-wave gate here (16
            # clusters of 256x256 < 37 <= 64 of 256x64), so the 256x256
            # two-CTA families stay off: no 2x2 / CLC / M-pair seeds, no FFI
            # direct-entry coordinate, and a sampled 256x256 cluster_m=2
            # candidate runs on one CTA.
            self.assertTrue(constraints.one_wave_only)
            self.assertFalse(
                any(
                    seed["block_sizes"][:2] == [256, 256]
                    and seed.get("tcgen05_cluster_m") == 2
                    for seed in seed_configs
                )
            )
            tcgen05 = spec._cute_tcgen05_config
            self.assertFalse(seeds.full_tile_direct_entry_seed_eligible(tcgen05))
            self.assertIsNone(seeds._plain_clc_seed_config(tcgen05))
            self.assertIsNone(seeds._plain_cluster_n2_seed_config(tcgen05))
            self.assertNotIn(
                "tcgen05_tvm_ffi_launch",
                surface.optional_fragments(tcgen05, for_search=True),
            )
            projected = dict(tiles[((256, 64, 64), 2, 2)])
            spec.normalize(projected, _fix_invalid=True)
            self.assertEqual(projected["block_sizes"], [256, 64, 64])
            self.assertEqual(projected["tcgen05_cluster_m"], 2)
            self.assertEqual(projected["tcgen05_cluster_n"], 2)
            self.assertEqual(projected["tcgen05_ab_stages"], 9)
            # 256x128 keeps its N too; other widths fall back to one CTA
            # instead of the 256x256 projection.
            narrow = dict(projected, block_sizes=[256, 128, 64])
            spec.normalize(narrow, _fix_invalid=True)
            self.assertEqual(narrow["block_sizes"][:2], [256, 128])
            self.assertEqual(narrow["tcgen05_cluster_m"], 2)
            for other in ([256, 32, 64], [256, 256, 64]):
                sample = dict(projected, block_sizes=other)
                spec.normalize(sample, _fix_invalid=True)
                self.assertEqual(sample["tcgen05_cluster_m"], 1, other)
                self.assertEqual(sample["block_sizes"][1], other[1])

            x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float16)
            y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float16)
            bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)
            spec = cute_matmul_mma_epilogue.bind((x, y, bias)).config_spec
            seed_configs = [
                dict(seed.config)
                for seed in spec.autotune_seed_configs()
                if seed.config.get("pid_type") != "persistent_blocked"
            ]
            constraints = spec.tcgen05.cluster_m2_search_constraints
        assert constraints is not None
        self.assertFalse(constraints.one_wave_only)
        # No one-wave seeds, but the 256x256 pairs hold exactly one tile per
        # CTA (128 CTAs), so the multi-tile 256x128 pair seeds (2x2 on the
        # resident-cluster cap and 2x1) join the 256x256 two-CTA seeds.
        pair_widths = {
            seed["block_sizes"][1]
            for seed in seed_configs
            if seed.get("tcgen05_cluster_m") == 2
        }
        self.assertEqual(pair_widths, {128, 256})
        multi_tile = [
            seed
            for seed in seed_configs
            if seed.get("tcgen05_cluster_m") == 2 and seed["block_sizes"][1] == 128
        ]
        self.assertEqual(
            [
                (seed["tcgen05_cluster_n"], seed.get("tcgen05_persistent_grid_cap"))
                for seed in multi_tile
            ],
            [(2, "resident_clusters"), (1, None)],
        )
        self.assertTrue(all(seed["block_sizes"][2] == 64 for seed in multi_tile))
        self.assertFalse(
            any(
                seed["block_sizes"][1] == 64 and seed.get("tcgen05_cluster_m") == 2
                for seed in seed_configs
            )
        )

    def test_matmul_mma_tcgen05_residual_search_projection(self) -> None:
        """Exact-shape residual samples keep the 256x256 regime and drop the
        C-input warp on deep rings.

        The one-wave tiles are not seeded for source-C epilogues, so a sampled
        256x64 two-CTA tile projects to 256x256 as before; and since codegen
        rejects an AB ring deeper than the C-input warp's ring leaves (six
        64-deep stages hold more than two 128-deep ones), a deep sample keeps
        its ring and loses the warp (ab=2 keeps it).
        """
        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.bfloat16)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.bfloat16)
        residual = torch.empty((2048, 2048), device=DEVICE, dtype=torch.bfloat16)
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            spec = cute_matmul_mma_epilogue_residual.bind((x, y, residual)).config_spec
            tcgen05 = spec._cute_tcgen05_config
            self.assertTrue(tcgen05.exact_shape_aux_kernel_detected)
            constraints = spec.tcgen05.cluster_m2_search_constraints
            assert constraints is not None
            self.assertFalse(constraints.one_wave_only)

            def projected(**overrides: object) -> dict[str, object]:
                config: dict[str, object] = {
                    "block_sizes": [256, 256, 64],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 2,
                    "tcgen05_ab_stages": 6,
                    "tcgen05_c_stages": 2,
                    "tcgen05_strategy": "role_local_with_scheduler",
                    "tcgen05_warp_spec_scheduler_warps": 1,
                    "tcgen05_warp_spec_c_input_warps": 1,
                }
                config.update(overrides)
                spec.normalize(config, _fix_invalid=True)
                return config

            narrow = projected(block_sizes=[256, 64, 64])
            self.assertEqual(narrow["block_sizes"][:2], [256, 256])
            self.assertEqual(narrow["tcgen05_cluster_m"], 2)
            deep = projected()
            self.assertEqual(deep["tcgen05_ab_stages"], 6)
            self.assertEqual(deep["tcgen05_warp_spec_c_input_warps"], 0)
            shallow = projected(tcgen05_ab_stages=2)
            self.assertEqual(shallow["tcgen05_ab_stages"], 2)
            self.assertEqual(shallow["tcgen05_warp_spec_c_input_warps"], 1)

    def test_matmul_mma_tcgen05_search_drops_epilogue_subtile(self) -> None:
        """16-bit / fp8 tcgen05 candidates never carry ``epilogue_subtile``.

        The tcgen05 store splice emits one store per output tile, so the
        knob only made one-CTA samples fail at codegen (16 of the 165
        compiles of the fp8 512x1024x512 cold autotune); the cluster_m=2
        projection already dropped it.
        """
        x = torch.empty((512, 512), device=DEVICE, dtype=torch.float8_e4m3fn)
        y = torch.empty((512, 1024), device=DEVICE, dtype=torch.float8_e4m3fn)
        with patch_cute_mma_support():
            tcgen05 = cute_matmul_mma_fp8.bind((x, y)).config_spec._cute_tcgen05_config
            self.assertTrue(tcgen05.search_enabled)
            for pid_type in ("persistent_blocked", "flat"):
                config: dict[str, object] = {
                    "block_sizes": [128, 64, 128],
                    "pid_type": pid_type,
                    "tcgen05_cluster_m": 1,
                    "tcgen05_ab_stages": 4,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                    "epilogue_subtile": 2,
                    "l2_groupings": [4],
                }
                repair.fix_search_config(tcgen05, config)
                self.assertNotIn("epilogue_subtile", config, pid_type)
                self.assertEqual(config["block_sizes"], [128, 64, 128])

    def test_matmul_mma_tcgen05_one_cta_c_stages_keep_the_ring_within_smem(
        self,
    ) -> None:
        """A sampled c=4 on the one-CTA bm=128 tiles is judged against SMEM.

        The one-wave-only fp16 1024^3 GEMM lands every sampled 256x256
        cluster_m=2 candidate on one CTA as ``[128, 256, bk]``, where the AB
        envelope already fills the budget (ab=4 at bk=64, ab=2 at bk=128)
        and a 4-stage (128, 64) C ring overflowed it in NVVM. The c-stages
        gate demotes those to c=2 and keeps c=4 where the ring fits: ab=3 at
        128x256x64, and the narrower tiles at the depth the envelope leaves
        (128x128x64 ab=6, 128x128x128 ab=3 and 128x64x64 ab=8 model exactly
        the capacity and compile). The aux output-edge family keeps its
        validated c=4.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        def projected(
            spec: ConfigSpec,
            block_sizes: list[int],
            *,
            ab_stages: int,
            c_stages: int,
            cluster_m: int = 1,
            cluster_n: int = 1,
        ) -> dict[str, object]:
            config: dict[str, object] = {
                "block_sizes": block_sizes,
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": cluster_m,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_ab_stages": ab_stages,
                "tcgen05_c_stages": c_stages,
                "tcgen05_acc_stages": 2,
                "l2_groupings": [1],
                "tcgen05_l2_swizzle_size": 1,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_cta_group": "auto",
                "tcgen05_layout_strategy": "default",
            }
            spec.normalize(config, _fix_invalid=True)
            return config

        x = torch.empty((1024, 1024), device=DEVICE, dtype=torch.float16)
        y = torch.empty((1024, 1024), device=DEVICE, dtype=torch.float16)
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            spec = cute_matmul_mma.bind((x, y)).config_spec
            constraints = spec.tcgen05.cluster_m2_search_constraints
            assert constraints is not None
            self.assertTrue(constraints.one_wave_only)
            for block_sizes, ab_stages in (([256, 256, 64], 4), ([256, 256, 128], 2)):
                sample = projected(
                    spec,
                    block_sizes,
                    ab_stages=ab_stages,
                    c_stages=4,
                    cluster_m=2,
                    cluster_n=2,
                )
                self.assertEqual(sample["block_sizes"], [128, *block_sizes[1:]])
                self.assertEqual(sample["tcgen05_cluster_m"], 1)
                self.assertEqual(sample["tcgen05_ab_stages"], ab_stages)
                self.assertEqual(sample["tcgen05_c_stages"], 2)
            for block_sizes, ab_stages, expected in (
                ([128, 256, 64], 3, (3, 4)),
                ([128, 256, 64], 4, (4, 2)),
                ([128, 256, 128], 1, (1, 4)),
                ([128, 128, 64], 12, (6, 4)),
                ([128, 128, 128], 12, (3, 4)),
                ([128, 64, 64], 12, (8, 4)),
            ):
                sample = projected(spec, block_sizes, ab_stages=ab_stages, c_stages=4)
                self.assertEqual(
                    (sample["tcgen05_ab_stages"], sample["tcgen05_c_stages"]),
                    expected,
                    block_sizes,
                )
            tcgen05 = spec._cute_tcgen05_config

            def fits(bm: int, bn: int, bk: int, ab_stages: int, c_stages: int) -> bool:
                return smem.default_layout_smem_fits(
                    tcgen05,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    cluster_m=1,
                    ab_stages=ab_stages,
                    c_stages=c_stages,
                    stage_rows=False,
                )

            self.assertFalse(fits(128, 256, 64, 4, 4))
            self.assertTrue(fits(128, 256, 64, 4, 2))
            self.assertTrue(fits(128, 256, 64, 3, 4))
            self.assertTrue(fits(128, 128, 64, 6, 4))
            self.assertFalse(fits(128, 128, 64, 7, 4))

            # The aux output-edge family drains through the predicated SIMT
            # store and keeps its validated c=4.
            x = torch.empty((1000, 1024), device=DEVICE, dtype=torch.float16)
            bias = torch.empty(1024, device=DEVICE, dtype=torch.float16)
            edge_spec = cute_matmul_mma_epilogue.bind((x, y, bias)).config_spec
            sample = projected(edge_spec, [128, 256, 64], ab_stages=4, c_stages=4)
            self.assertEqual(sample["tcgen05_c_stages"], 4)

    def test_batched_baddbmm_tcgen05_one_wave_seeds_count_the_batch(self) -> None:
        """The batch extent multiplies the tile grid of the one-wave seeds.

        8 x (256 x 512, K=256): 128x64 one-CTA tiles give 8*2*8 = 128 CTAs and
        the two-CTA 256x64 tile the same 128 CTAs (2x1 only: cluster_n=2 does
        not compose with a batch axis); the ring is capped by the four K steps.
        """
        x = torch.empty((8, 256, 256), device=DEVICE, dtype=torch.float16)
        y = torch.empty((8, 256, 512), device=DEVICE, dtype=torch.float16)
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            spec = cute_batched_baddbmm_tcgen05.bind((x, y)).config_spec
            seeds = [dict(seed.config) for seed in spec.autotune_seed_configs()]
        tiles = {
            (
                tuple(seed["block_sizes"]),
                seed.get("tcgen05_cluster_m", 1),
                seed.get("tcgen05_cluster_n", 1),
            ): seed
            for seed in seeds
        }
        self.assertEqual(tiles[((1, 128, 64, 64), 1, 1)]["tcgen05_ab_stages"], 4)
        self.assertEqual(tiles[((1, 256, 64, 64), 2, 1)]["tcgen05_ab_stages"], 4)
        self.assertNotIn(((1, 256, 64, 64), 2, 2), tiles)

    def test_fp8_matmul_tcgen05_deep_two_cta_seeds_fill_the_budget(self) -> None:
        """fp8 256x256x64 two-CTA seeds run the 12-deep ring on 2x2 and 2x1."""

        @helion.kernel(backend="cute")
        def cute_fp8_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                out[tile_m, tile_n] = acc.to(torch.bfloat16)
            return out

        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float8_e4m3fn)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float8_e4m3fn)
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            ),
        ):
            spec = cute_fp8_matmul.bind((x, y)).config_spec
            seeds = [dict(seed.config) for seed in spec.autotune_seed_configs()]
        deep = {
            seed.get("tcgen05_cluster_n", 1): seed["tcgen05_ab_stages"]
            for seed in seeds
            if seed["block_sizes"] == [256, 256, 64]
            and seed.get("tcgen05_cluster_m") == 2
        }
        self.assertEqual(deep, {1: 12, 2: 12})
        # With a row-vector scale the deep twins stay within the SMEM budget
        # and keep the stage: a 32-bit row (4 KiB warp-private stage next to
        # the 192 KiB ring and the 32 KiB (128, 64) C ring) takes one AB
        # stage from the ring (ab=11 with the stage measured 20.6 us vs
        # 22.7 us for ab=12 without it at 2048x4096x2048) while the shallow
        # bk=128/ab=3 seed keeps its depth; a 16-bit row (promoted: 1 KiB
        # stage, 16 KiB (128, 32) ring) fits next to the full ring.
        for scale_dtype, deep_ab_stages in (
            (torch.float32, 11),
            (torch.bfloat16, 12),
        ):
            scale = torch.empty(2048, device=DEVICE, dtype=scale_dtype)
            with (
                patch_cute_mma_support(),
                patch(
                    "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                    return_value=148,
                ),
            ):
                spec = cute_matmul_mma_fp8_rowvec_scale.bind((x, y, scale)).config_spec
                seeds = [dict(seed.config) for seed in spec.autotune_seed_configs()]
            placements = {
                (
                    seed["block_sizes"][2],
                    seed["tcgen05_ab_stages"],
                    seed.get("tcgen05_cluster_n", 1),
                    seed.get("tcgen05_aux_load_placement"),
                )
                for seed in seeds
                if seed["block_sizes"][:2] == [256, 256]
                and seed.get("tcgen05_cluster_m") == 2
            }
            # Preserve the legacy default-K/pre-wait seeds alongside the
            # independently budgeted post-wait pipeline family.
            for key in (
                (128, 3, 2, "pre_acc_wait"),
                (64, deep_ab_stages, 2, "pre_acc_wait"),
                (64, deep_ab_stages, 1, "pre_acc_wait"),
            ):
                self.assertIn(key, placements, scale_dtype)
            for cluster_n in (1, 2):
                self.assertNotIn(
                    (64, 23 - deep_ab_stages, cluster_n, "pre_acc_wait"),
                    placements,
                    scale_dtype,
                )
            if scale_dtype == torch.float32:
                state = spec._cute_tcgen05_config
                fragments = facts._matmul_block_fragments(state)
                assert fragments is not None
                self.assertGreater(fragments[2].high, 128)
                self.assertTrue(
                    any(seed["block_sizes"][2] == fragments[2].high for seed in seeds)
                )
                paired = next(
                    seed
                    for seed in seeds
                    if seed.get("tcgen05_cta_group") == "two"
                    and seed["block_sizes"] == [256, 256, 64]
                    and seed["tcgen05_ab_stages"] == 12
                )
                self.assertEqual(paired["tcgen05_aux_load_placement"], "post_acc_wait")
                self.assertIn((64, 12, 1, "post_acc_wait"), placements)
                limit = smem._paired_pipeline_stage_limit(state, paired)
                assert limit is not None
                self.assertGreaterEqual(limit, 12)

    def test_matmul_mma_tcgen05_f32_rowvec_seeds_keep_the_stage_within_smem(
        self,
    ) -> None:
        """A 32-bit row on 16-bit inputs keeps the 2x2 seeds within SMEM.

        Its warp-private FP32 stage (4 KiB at bn=256) does not fit next to
        the 192 KiB AB ring and the 32 KiB (128, 64) C ring of either 2x2
        seed. The deep seed hands the stage one AB stage (ab=5 with the stage
        measured 33.8 us vs 35.8 us for ab=6 without it at this shape); the
        bk=128 seed keeps ab=3 without the stage (ab=2 with it: 40.9 us)
        instead of failing in NVVM. The promoted 16-bit bias row fits next
        to the full ring, and an unpromoted 16-bit row takes no stage, so
        the rings alone decide and both seeds keep the placement.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float16)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float16)
        scale = torch.empty(2048, device=DEVICE, dtype=torch.float32)
        spec = cute_matmul_mma_epilogue_f32_rowvec_scale.bind((x, y, scale)).config_spec
        # (the static 2x2 seeds: the CLC twin of the plain family's seed
        # takes no row stage)
        seed_configs = [
            dict(seed.config)
            for seed in spec.autotune_seed_configs()
            if seed.config.get("tcgen05_cluster_n") == 2
            and seed.config["block_sizes"][0] == 256
            and seed.config.get("tcgen05_persistence_model", "static_persistent")
            == "static_persistent"
        ]

        def staged(pid_type: str) -> list[tuple[object, ...]]:
            return sorted(
                (
                    seed["block_sizes"][1],
                    seed["block_sizes"][2],
                    seed["tcgen05_ab_stages"],
                    seed.get("tcgen05_aux_load_placement"),
                )
                for seed in seed_configs
                if seed["pid_type"] == pid_type and seed.get("tcgen05_c_stages", 2) == 2
            )

        # The multi-tile 256x128 pair seed keeps the stage next to its
        # 8-deep ring: at bn=128 the row stage and the (128, 64) C ring are
        # half the 256-wide seeds' and fit beside 8 x 24 KiB of AB stages.
        self.assertEqual(
            staged("persistent_interleaved"),
            [
                (128, 64, 8, "pre_acc_wait"),
                (256, 64, 5, "pre_acc_wait"),
                (256, 128, 3, None),
            ],
        )
        # The paired-pipeline family (persistent_blocked; the allocation
        # proof covers the row) seeds each 2x2 tile at the deepest ring the
        # same model fits for each placement: the row stage takes one AB
        # stage of the 256x256x64 tile under pre_acc_wait.
        paired = staged("persistent_blocked")
        self.assertIn((256, 64, 5, "pre_acc_wait"), paired)
        self.assertIn((256, 64, 6, "post_acc_wait"), paired)
        self.assertNotIn((256, 64, 6, "pre_acc_wait"), paired)
        tcgen05 = spec._cute_tcgen05_config
        facts = tcgen05.rowvec_aux_facts
        assert facts is not None
        self.assertEqual(facts.output_itemsize, 2)
        self.assertEqual([tuple(row) for row in facts.rows], [(4, False, True)])

        def fits(bk: int, ab_stages: int) -> bool:
            return smem.rowvec_aux_stage_fits(
                tcgen05,
                bm=256,
                bn=256,
                bk=bk,
                cluster_m=2,
                ab_stages=ab_stages,
                c_stages=2,
            )

        self.assertFalse(fits(128, 3))
        self.assertFalse(fits(64, 6))
        self.assertTrue(fits(128, 2))
        self.assertTrue(fits(64, 5))

        bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)
        bias_tcgen05 = cute_matmul_mma_epilogue.bind(
            (x, y, bias)
        ).config_spec._cute_tcgen05_config
        facts = bias_tcgen05.rowvec_aux_facts
        assert facts is not None
        self.assertEqual([tuple(row) for row in facts.rows], [(2, True, True)])
        self.assertTrue(
            smem.rowvec_aux_stage_fits(
                bias_tcgen05,
                bm=256,
                bn=256,
                bk=64,
                cluster_m=2,
                ab_stages=6,
                c_stages=2,
            )
        )
        self.assertEqual(seeds._two_cta_deep_ab_stages(bias_tcgen05, 64), 6)

        # relu(acc + bias) is a two-step chain with a promoted 16-bit bias row
        # (1024 B FP32 stage), fitting beside the full AB/C rings so both 2x2
        # seeds keep pre_acc_wait at the nominal depth.
        chain_spec = cute_matmul_mma_epilogue_relu_bias.bind((x, y, bias)).config_spec
        chain_tcgen05 = chain_spec._cute_tcgen05_config
        facts = chain_tcgen05.rowvec_aux_facts
        assert facts is not None
        self.assertEqual([tuple(row) for row in facts.rows], [(2, True, True)])
        self.assertEqual(
            tcgen05_rowvec_stage_smem_bytes(rows=facts.rows, bn=256, epi_warps=4),
            1024,
        )
        self.assertTrue(
            smem.rowvec_aux_stage_fits(
                chain_tcgen05,
                bm=256,
                bn=256,
                bk=128,
                cluster_m=2,
                ab_stages=3,
                c_stages=2,
            )
        )
        chain_seeds = sorted(
            (
                seed.config["block_sizes"][2],
                seed.config["tcgen05_ab_stages"],
                seed.config.get("tcgen05_aux_load_placement"),
            )
            for seed in chain_spec.autotune_seed_configs()
            if seed.config.get("tcgen05_cluster_n") == 2
            and seed.config["pid_type"] != "persistent_blocked"
            and seed.config["block_sizes"][0] == 256
            and seed.config.get("tcgen05_persistence_model", "static_persistent")
            == "static_persistent"
        )
        self.assertEqual(
            chain_seeds,
            # The multi-tile 256x128 pair seed (ab=8) keeps the placement too.
            [
                (64, 6, "pre_acc_wait"),
                (64, 8, "pre_acc_wait"),
                (128, 3, "pre_acc_wait"),
            ],
        )

    def test_matmul_mma_tcgen05_sampled_pre_acc_wait_keeps_the_row_stage_within_smem(
        self,
    ) -> None:
        """The search projection applies the seeds' row-stage gate.

        ``tcgen05_aux_load_placement`` is a search fragment, so a sampled
        ``pre_acc_wait`` reached codegen on whatever rings the sample
        carried; with a 32-bit row the 256x256 deep rings (bk=64 ab=6 and
        bk=128 ab=3, cluster_n 1 and 2) died in NVVM once the 4 KiB
        warp-private stage joined them. The projection demotes the
        placement where the stage does not fit and keeps it where it does:
        one AB stage shallower, on the promoted 16-bit bias row, on a
        sampled depth the AB envelope clamps into the budget, and on the
        C-input strategy, whose store lowering renders no stage. The one-CTA
        tiles of a one-wave 1024^3 GEMM are judged the same way, and a row
        that takes no stage keeps the placement.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        def projected(
            spec: ConfigSpec,
            block_sizes: list[int],
            *,
            ab_stages: int,
            cluster_m: int = 2,
            cluster_n: int = 1,
            **overrides: object,
        ) -> dict[str, object]:
            config: dict[str, object] = {
                "block_sizes": block_sizes,
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": cluster_m,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_ab_stages": ab_stages,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "l2_groupings": [1],
                "tcgen05_l2_swizzle_size": 1,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_cta_group": "auto",
                "tcgen05_layout_strategy": "default",
                "tcgen05_aux_load_placement": "pre_acc_wait",
                **overrides,
            }
            spec.normalize(config, _fix_invalid=True)
            return config

        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float16)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float16)
        scale = torch.empty(2048, device=DEVICE, dtype=torch.float32)
        spec = cute_matmul_mma_epilogue_f32_rowvec_scale.bind((x, y, scale)).config_spec
        for bk, ab_stages in ((64, 6), (128, 3)):
            for cluster_n in (1, 2):
                sample = projected(
                    spec, [256, 256, bk], ab_stages=ab_stages, cluster_n=cluster_n
                )
                self.assertEqual(sample["block_sizes"], [256, 256, bk])
                self.assertEqual(sample["tcgen05_ab_stages"], ab_stages)
                self.assertEqual(sample["tcgen05_aux_load_placement"], "post_acc_wait")
        # One AB stage shallower the stage fits (the deep seed's trade).
        sample = projected(spec, [256, 256, 64], ab_stages=5, cluster_n=2)
        self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")
        # The 128-wide two-CTA tiles keep the placement AND the deep C ring
        # next to a full 192 KiB AB ring: 2 KiB stage + 32 KiB c=4 ring +
        # 196 608 B + 172 B of barriers = 231 596 B of the 232 448 B opt-in
        # (the compiled cubins report 232 620 B with the 1 KiB reservation).
        for bk, ab_stages in ((64, 8), (128, 4)):
            for cluster_n in (1, 2):
                sample = projected(
                    spec,
                    [256, 128, bk],
                    ab_stages=ab_stages,
                    cluster_n=cluster_n,
                    tcgen05_c_stages=4,
                )
                self.assertEqual(sample["block_sizes"], [256, 128, bk])
                self.assertEqual(sample["tcgen05_ab_stages"], ab_stages)
                self.assertEqual(sample["tcgen05_c_stages"], 4)
                self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")
        # A sampled depth is judged at the depth the AB envelope leaves.
        sample = projected(spec, [256, 256, 64], ab_stages=12, cluster_n=2)
        self.assertEqual(sample["tcgen05_ab_stages"], 6)
        self.assertEqual(sample["tcgen05_aux_load_placement"], "post_acc_wait")
        # The C-input strategy renders the plain subtile without a stage.
        sample = projected(
            spec,
            [256, 256, 128],
            ab_stages=2,
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_warp_spec_c_input_warps=1,
        )
        self.assertEqual(sample["tcgen05_warp_spec_c_input_warps"], 1)
        self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")

        bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)
        bias_spec = cute_matmul_mma_epilogue.bind((x, y, bias)).config_spec
        sample = projected(bias_spec, [256, 256, 64], ab_stages=12, cluster_n=2)
        self.assertEqual(sample["tcgen05_ab_stages"], 6)
        self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")
        sample = projected(bias_spec, [256, 256, 128], ab_stages=3, cluster_n=2)
        self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")

        x = torch.empty((1024, 1024), device=DEVICE, dtype=torch.float16)
        y = torch.empty((1024, 1024), device=DEVICE, dtype=torch.float16)
        scale = torch.empty(1024, device=DEVICE, dtype=torch.float32)
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            spec = cute_matmul_mma_epilogue_f32_rowvec_scale.bind(
                (x, y, scale)
            ).config_spec
            # 128x256x64 ab=4 fills 192 KiB of AB; next to the 32 KiB (128, 64)
            # C ring the 4 KiB stage no longer fits, one stage shallower it does.
            sample = projected(spec, [128, 256, 64], ab_stages=4, cluster_m=1)
            self.assertEqual(sample["tcgen05_aux_load_placement"], "post_acc_wait")
            sample = projected(spec, [128, 256, 64], ab_stages=3, cluster_m=1)
            self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")
            # A 32-bit row on a 64-wide tile takes no stage: nothing to demote.
            sample = projected(spec, [128, 64, 64], ab_stages=8, cluster_m=1)
            self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")
            # The one-CTA 128x128 tiles keep c=4 and the placement at the
            # depth the envelope leaves (231 588-231 716 B modelled; the
            # ab=12 ring's mbarriers take a second 128 B chunk).
            for bk, ab_stages in ((32, 12), (64, 6), (128, 3)):
                sample = projected(
                    spec,
                    [128, 128, bk],
                    ab_stages=12,
                    cluster_m=1,
                    tcgen05_c_stages=4,
                )
                self.assertEqual(
                    (
                        sample["tcgen05_ab_stages"],
                        sample["tcgen05_c_stages"],
                        sample["tcgen05_aux_load_placement"],
                    ),
                    (ab_stages, 4, "pre_acc_wait"),
                    bk,
                )
            # The 256-wide one-CTA tile at ab=4 loses the deep C ring first
            # (192 KiB + 64 KiB) and then the 4 KiB stage next to the c=2 ring
            # (233 636 B); at ab=3 both fit (217 252 B).
            sample = projected(
                spec, [128, 256, 64], ab_stages=4, cluster_m=1, tcgen05_c_stages=4
            )
            self.assertEqual(sample["tcgen05_c_stages"], 2)
            self.assertEqual(sample["tcgen05_aux_load_placement"], "post_acc_wait")
            sample = projected(
                spec, [128, 256, 64], ab_stages=3, cluster_m=1, tcgen05_c_stages=4
            )
            self.assertEqual(sample["tcgen05_c_stages"], 4)
            self.assertEqual(sample["tcgen05_aux_load_placement"], "pre_acc_wait")

    def test_matmul_mma_tcgen05_full_tile_c_stages_gate_judges_the_projected_depth(
        self,
    ) -> None:
        """The 256x256 c-stages gate judges the depth the AB envelope leaves.

        A sampled ab=12 c=4 on a 256x256x64 two-CTA tile reaches codegen at
        ab=6 (the deepest AB-only fit); the gate asks ``c_stages_fits`` about
        that ring, like the one-CTA branch and the row-stage gate do, instead
        of the raw sample.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        x = torch.empty((2048, 4096), device=DEVICE, dtype=torch.float16)
        y = torch.empty((4096, 2048), device=DEVICE, dtype=torch.float16)
        bias = torch.empty(2048, device=DEVICE, dtype=torch.float16)
        spec = cute_matmul_mma_epilogue.bind((x, y, bias)).config_spec
        judged: list[int] = []
        real_fits = smem.c_stages_fits

        def recording_fits(state: CuteTcgen05Config, **kwargs: object) -> bool:
            judged.append(cast("int", kwargs["ab_stages"]))
            return real_fits(state, **kwargs)

        config: dict[str, object] = {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 12,
            "tcgen05_c_stages": 4,
            "tcgen05_acc_stages": 2,
            "l2_groupings": [1],
            "tcgen05_l2_swizzle_size": 1,
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_cta_group": "auto",
            "tcgen05_layout_strategy": "default",
        }
        with patch.object(smem, "c_stages_fits", side_effect=recording_fits):
            spec.normalize(config, _fix_invalid=True)
        self.assertEqual(
            (config["tcgen05_ab_stages"], config["tcgen05_c_stages"]), (6, 2)
        )
        self.assertIn(6, judged)
        self.assertNotIn(12, judged)

    def test_matmul_mma_tcgen05_f16_m128_cluster_m2_keeps_cta_group_one(
        self,
    ) -> None:
        """f16/bf16 bm=128 + cluster_m=2 stays on the legacy CTA-local family.

        That config point is owned by the guarded CtaGroup.ONE diagnostic
        bridge and the multi-tile runtime guard; the fp8-only gate on the
        bm=128 2-CTA family must not change f16 codegen.
        """
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = torch.randn(256, 64, device=DEVICE, dtype=torch.float16)
        y = torch.randn(64, 256, device=DEVICE, dtype=torch.float16)
        code = cute_matmul_mma.bind((x, y)).to_code(
            helion.Config(
                block_sizes=[128, 128, 16],
                tcgen05_cluster_m=2,
                pid_type="persistent_blocked",
            )
        )
        self.assertNotIn("cute.nvgpu.tcgen05.CtaGroup.TWO", code)

    def test_matmul_mma_tcgen05_fp8_deep_ab_staging_6(self) -> None:
        """Test FP8 with ab_stages=6 (mid-depth staging)."""
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(512, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(1024, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        # cluster_m=2 requires a persistent pid_type; block_m=256 engages the
        # validated two-CTA role-local path.
        code, out = code_and_output(
            cute_matmul_mma_fp8,
            (x, y),
            block_sizes=[256, 128, 64],
            tcgen05_ab_stages=6,
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        # Verify deep staging config is in generated code
        self.assertIn("cutlass.Float8E4M3FN", code)
        self.assertIn("cute.nvgpu.tcgen05", code)

    def test_matmul_mma_tcgen05_fp8_deep_ab_staging_8(self) -> None:
        """Test FP8 with ab_stages=8 (sweet spot from benchmarks)."""
        support = get_cute_mma_support()
        if not support.tcgen05_f8:
            self.skipTest("tcgen05 FP8 MMA is not supported on this machine")

        torch.manual_seed(0)
        x = (torch.randn(256, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        y = (torch.randn(1024, 1024, device=DEVICE) * 0.4).to(torch.float8_e4m3fn)
        # cluster_m=2 requires a persistent pid_type; block_m=256 engages the
        # validated two-CTA role-local path.
        code, out = code_and_output(
            cute_matmul_mma_fp8,
            (x, y),
            block_sizes=[256, 128, 64],
            tcgen05_ab_stages=8,
            tcgen05_cluster_m=2,
            pid_type="persistent_blocked",
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)
        # Verify deep staging is used
        self.assertIn("cutlass.Float8E4M3FN", code)
        self.assertIn("cute.nvgpu.tcgen05", code)

    def test_matmul_dot_out_dtype_falls_back_from_mma(self) -> None:
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_dot_out_dtype, args, block_sizes=[16, 8, 16]
        )
        x, y = args
        expected = (x[:, :, None] * y[None, :, :]).to(torch.float32).sum(dim=1)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)
        self.assertNotIn("cute.nvgpu.MmaUniversalOp", code)

    def test_matmul_packed_rhs_bfloat16(self) -> None:
        m, k, n = 32, 64, 32
        a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(k // 2, n, device=DEVICE, dtype=torch.bfloat16)
        c = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)

        code, _ = code_and_output(cute_matmul_packed_rhs_bfloat16, (a, b, c))
        b_unpacked = torch.stack([b, b], dim=1).reshape(k, n)
        expected = a @ b_unpacked

        torch.testing.assert_close(c, expected, atol=2e-1, rtol=2e-2)

    def test_matmul_mma_preserves_incoming_accumulator(self) -> None:
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(16, 8, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_matmul_mma_with_bias_acc,
            args,
            block_sizes=[16, 8, 16],
        )
        x, y, bias = args
        expected = x.float() @ y.float() + bias
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)

    def test_addmm_rejects_alpha_beta_kwargs(self) -> None:
        @helion.kernel(backend="cute")
        def cute_addmm_alpha_beta(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=bias.dtype, device=x.device)
            for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
                out[tile_m, tile_n] = torch.addmm(
                    bias[tile_m, tile_n],
                    x[tile_m, tile_k],
                    y[tile_k, tile_n],
                    beta=0.5,
                    alpha=2.0,
                )
            return out

        args = (
            torch.randn(16, 16, device=DEVICE, dtype=torch.float32),
            torch.randn(16, 16, device=DEVICE, dtype=torch.float32),
            torch.randn(16, 16, device=DEVICE, dtype=torch.float32),
        )
        with self.assertRaises(AssertionError):
            code_and_output(cute_addmm_alpha_beta, args, block_sizes=[16, 16, 16])

    def test_matmul_mma_mixed_loop_falls_back_cleanly(self) -> None:
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_mma_mixed_k_loop,
            args,
            block_sizes=[16, 8, 16],
        )
        x, y = args
        extra = x.float().sum(dim=1, keepdim=True).expand(-1, y.size(1))
        expected = x.float() @ y.float() + extra
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_mma_with_lane_loops(self) -> None:
        args = (
            torch.randn(32, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 16, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_mma,
            args,
            block_sizes=[32, 16, 16],
            num_threads=[16, 8, 1],
        )
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_batched_baddbmm_bias_acc_init_falls_back(self) -> None:
        # A nonzero incoming accumulator stays on the scalar path: tcgen05
        # cannot seed its fragment from the existing per-element value.
        args = (
            torch.randn(2, 16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 64, 8, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 16, 8, device=DEVICE, dtype=torch.float32),
        )
        self.assertFalse(cute_baddbmm.bind(args).config_spec.tcgen05.search_enabled)
        code, out = code_and_output(
            cute_baddbmm,
            args,
            block_sizes=[1, 16, 8, 16],
            num_threads=[1, 16, 8, 1],
        )
        x, y, bias = args
        expected = torch.baddbmm(bias, x.float(), y.float())
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_batched_nonzero_acc_does_not_plan_persistent_tcgen05(self) -> None:
        args = (
            torch.randn(2, 256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 128, 256, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(2, 256, 256, device=DEVICE, dtype=torch.float32),
        )
        with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
            bound = cute_baddbmm.bind(args)
            self.assertFalse(bound.config_spec.tcgen05.search_enabled)
            code = bound.to_code(
                helion.Config(
                    block_sizes=[1, 256, 256, 64],
                    pid_type="persistent_blocked",
                )
            )
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                "tcgen05_cluster_m",
            ):
                bound.to_code(_batched_tcgen05_two_cta_config())
        self.assertNotIn("CtaGroup.TWO", code)

    def test_matmul_mma_non_divisible(self) -> None:
        """Test MMA with non-divisible matrix dimensions (masking)."""
        args = (
            torch.randn(13, 37, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(37, 7, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(cute_matmul_mma, args, block_sizes=[16, 8, 16])
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)

    def test_matmul_addmm(self) -> None:
        args = (
            torch.randn(64, 64, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 64, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_matmul_addmm,
            args,
            block_sizes=[4, 4, 16],
            num_threads=[4, 4, 1],
        )
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_direct_full_k_tile_falls_back_correctly(self) -> None:
        args = (
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_matmul_direct,
            args,
            block_sizes=[1, 1, 4],
            num_threads=[1, 1, 4],
        )
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-5, rtol=1e-5)
        self.assertIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_direct_shared_tree_sum_matches_matmul_lane_mapping(self) -> None:
        lhs = torch.randn(3, 16, device=DEVICE, dtype=torch.float32)
        rhs = torch.randn(16, 1, device=DEVICE, dtype=torch.float32)
        out = torch.empty(3, 1, device=DEVICE, dtype=torch.float32)
        default_cute_launcher(
            cute_shared_tree_matmul_sum, (1,), lhs, rhs, out, block=(3, 16, 1)
        )
        torch.testing.assert_close(out, lhs @ rhs, atol=1e-5, rtol=1e-5)

    def test_addmm_direct_full_k_tile_falls_back_correctly(self) -> None:
        args = (
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_matmul_addmm_shifted_direct,
            args,
            block_sizes=[1, 1, 4],
            num_threads=[1, 1, 4],
        )
        x, y, bias = args
        expected = torch.addmm(bias, x + 1, y + 1)
        torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)
        self.assertIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_addmm_shifted_operands_falls_back_cleanly(self) -> None:
        args = (
            torch.randn(32, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 32, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_addmm_shifted_operands,
            args,
            block_sizes=[16, 16, 16],
        )
        x, y = args
        expected = (x.cpu().float() + 1) @ (y.cpu().float() + 1)
        torch.testing.assert_close(out.cpu(), expected, atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_nested_grid_addmm_falls_back_correctly(self) -> None:
        torch.manual_seed(0)
        args = (
            torch.randn(16, 64, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(64, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_nested_grid_addmm,
            args,
            block_sizes=[16, 8, 16],
            num_threads=[1, 1, 4],
        )
        expected = args[0].float() @ args[1].float()
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_addmm_same_iteration_consumer_falls_back_cleanly(self) -> None:
        args = (
            torch.randn(16, 1, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(1, 8, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_addmm_same_iteration_relu_consumer,
            args,
            block_sizes=[16, 8, 1],
        )
        expected = torch.relu(args[0].float() @ args[1].float())
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_direct_grouped_n_declines_one_vector_rows(self) -> None:
        # The direct warp-MMA tiles give lane ``l`` of thread ``t`` column
        # ``l * threads + t``.  A row of one V-wide vector per thread (4 over
        # 32 threads, 8 over 16) holds column ``t * V + l`` there instead, so
        # those configs take another lowering and store every column where it
        # belongs.
        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        expected = (args[0].float() @ args[1].float()).to(HALF_DTYPE)
        for row_threads, width in ((32, 4), (16, 8)):
            with self.subTest(row_threads=row_threads, width=width):
                code, out = code_and_output(
                    cute_grouped_n_matmul,
                    args,
                    block_sizes=[32],
                    indexing="block_ptr",
                    num_threads=[32, row_threads],
                    cute_vector_widths=[width, 1],
                )
                torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
                self.assertNotIn("cute.nvgpu.warp.MmaF16BF16Op", code)

    def test_matmul_direct_grouped_n_uses_mma(self) -> None:
        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(cute_grouped_n_matmul, args)
        expected = args[0].float() @ args[1].float()
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
        self.assertNotIn("dot_serial_result", code)

    def test_matmul_direct_grouped_n_declines_vectorized_rows(self) -> None:
        # The direct warp-MMA tiles give lane ``l`` of thread ``t`` column
        # ``l * threads + t``.  A row of 4-wide vectors holds element
        # ``l % 4`` of its chunk ``l // 4`` there instead (one vector per
        # thread over 32 threads, four chunks over 8), so those configs take
        # another lowering and store every column where it belongs.
        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        expected = (args[0].float() @ args[1].float()).to(HALF_DTYPE)
        for row_threads in (8, 32):
            with self.subTest(row_threads=row_threads):
                code, out = code_and_output(
                    cute_grouped_n_matmul,
                    args,
                    block_sizes=[32],
                    indexing="block_ptr",
                    num_threads=[32, row_threads],
                    cute_vector_widths=[4, 1],
                )
                torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
                self.assertNotIn("cute.nvgpu.warp.MmaF16BF16Op", code)

    def test_matmul_direct_grouped_n_rounds_to_declared_dtype(self) -> None:
        # The direct warp-MMA path accumulates in fp32; a bf16 x bf16 matmul
        # whose declared dtype is bf16 must still round before the user's
        # widening cast observes it.
        @helion.kernel(
            backend="cute",
            config=helion.Config(block_sizes=[32], indexing="block_ptr"),
            static_shapes=True,
        )
        def grouped_n_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _n = x.size()
            out = torch.empty([m, y.size(1)], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = (x[tile_m, :] @ y[:, :]).to(torch.float32)
            return out

        torch.manual_seed(0)
        args = (
            torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(128, 128, device=DEVICE, dtype=torch.bfloat16),
        )
        code, out = code_and_output(grouped_n_matmul, args)
        self.assertIn("cute.gemm", code)
        self.assertIn("cutlass.BFloat16(direct_mma_result", code)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(
            out, out.to(torch.bfloat16).to(torch.float32), rtol=0, atol=0
        )
        torch.testing.assert_close(
            out, (args[0] @ args[1]).float(), atol=1e-1, rtol=1e-2
        )

    def test_matmul_m_major_lhs_non_pipelined_tma_kloop(self) -> None:
        support = get_cute_mma_support()
        if not support.tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        # An M-major fp16 A (stride(-2) == 1, e.g. ``mat1.T`` in the matmul
        # autograd backward) disables A-TMA while B stays TMA-eligible, so the
        # K loop takes the non-pipelined branch under the default config.
        @helion.kernel(backend="cute", static_shapes=True)
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _k, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(out.dtype)
            return out

        m = n = k = 256
        torch.manual_seed(0)
        x = torch.randn(k, m, device=DEVICE, dtype=torch.float16).T
        for transpose_rhs in (False, True):
            with self.subTest(transpose_rhs=transpose_rhs):
                y = (
                    torch.randn(n, k, device=DEVICE, dtype=torch.float16).T
                    if transpose_rhs
                    else torch.randn(k, n, device=DEVICE, dtype=torch.float16)
                )
                code, out = code_and_output(matmul, (x, y), block_sizes=[128, 16, 16])
                self.assertIn("cute.gemm", code)
                self.assertIn(
                    "tcgen05_ab_consumer_try_token = "
                    "tcgen05_ab_pipeline.consumer_try_wait(",
                    code,
                )
                expected = (x.float() @ y.float()).to(out.dtype)
                torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)

    def test_matmul_direct_grouped_n_slice_operands_use_mma(self) -> None:
        @helion.kernel(
            backend="cute",
            config=helion.Config(block_sizes=[32], indexing="block_ptr"),
            static_shapes=True,
        )
        def grouped_n_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _n = x.size()
            out = torch.empty([m, 128], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, 16:144] @ y[16:144, :]
            return out

        args = (
            torch.randn(256, 160, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(160, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(grouped_n_matmul, args)
        expected = args[0][:, 16:144].float() @ args[1][16:144, :].float()
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertNotIn("dot_serial_result", code)

    def test_matmul_direct_grouped_n_rhs_offset_uses_mma(self) -> None:
        @helion.kernel(
            backend="cute",
            config=helion.Config(block_sizes=[32], indexing="block_ptr"),
            static_shapes=True,
        )
        def grouped_n_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _n = x.size()
            out = torch.empty([m, 128], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :] @ y[:, 16:144]
            return out

        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 160, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(grouped_n_matmul, args)
        expected = args[0].float() @ args[1][:, 16:144].float()
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertNotIn("dot_serial_result", code)

    def test_matmul_direct_grouped_n_noncontiguous_operands_reject_cleanly(
        self,
    ) -> None:
        @helion.kernel(
            backend="cute",
            config=helion.Config(block_sizes=[32], indexing="block_ptr"),
            static_shapes=True,
        )
        def grouped_n_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _n = x.size()
            out = torch.empty([m, 64], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, 16:144:2] @ y[16:144:2, :]
            return out

        args = (
            torch.randn(256, 160, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(160, 64, device=DEVICE, dtype=HALF_DTYPE),
        )
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "only supports contiguous direct-load operands",
        ):
            code_and_output(grouped_n_matmul, args)

    def test_matmul_direct_grouped_n_negative_rhs_offset_is_normalized(
        self,
    ) -> None:
        # Negative slice bounds count from the end as in PyTorch: on 160
        # columns ``-144:-16`` is ``16:144``, the contiguous operand of
        # test_matmul_direct_grouped_n_rhs_offset_uses_mma.
        @helion.kernel(
            backend="cute",
            config=helion.Config(block_sizes=[32], indexing="block_ptr"),
            static_shapes=True,
        )
        def grouped_n_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, _n = x.size()
            out = torch.empty([m, 128], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :] @ y[:, -144:-16]
            return out

        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 160, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(grouped_n_matmul, args)
        expected = args[0].float() @ args[1][:, 16:144].float()
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertIn("cute.gemm", code)
        self.assertNotIn("dot_serial_result", code)

    def test_matmul_direct_grouped_n_multiple_mms_fall_back_cleanly(self) -> None:
        @helion.kernel(
            backend="cute",
            config=helion.Config(block_sizes=[32], indexing="block_ptr"),
            static_shapes=True,
        )
        def grouped_n_two_matmuls(
            x1: torch.Tensor,
            y1: torch.Tensor,
            x2: torch.Tensor,
            y2: torch.Tensor,
        ) -> torch.Tensor:
            m, _n = x1.size()
            out = torch.empty([m, 128], dtype=x1.dtype, device=x1.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x1[tile_m, 16:144] @ y1[16:144, :]
                out[tile_m, :] += x2[tile_m, 16:144] @ y2[16:144, :]
            return out

        args = (
            torch.randn(256, 160, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(160, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(256, 160, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(160, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(grouped_n_two_matmuls, args)
        expected = (
            args[0][:, 16:144].float() @ args[1][16:144, :].float()
            + args[2][:, 16:144].float() @ args[3][16:144, :].float()
        )
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.nvgpu.warp.MmaF16BF16Op", code)
        self.assertIn("dot_serial_result", code)

    def test_matmul_direct_grouped_n_respects_mma_override(self) -> None:
        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        # Compiled configs stay cached on the kernel: compile this one under
        # the override, and drop that build for the tests after it.
        cute_grouped_n_matmul.reset()
        try:
            with patch.dict(
                os.environ, {"HELION_CUTE_MMA_IMPL": "universal"}, clear=False
            ):
                code, out = code_and_output(cute_grouped_n_matmul, args)
        finally:
            cute_grouped_n_matmul.reset()
        expected = args[0].float() @ args[1].float()
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_direct_grouped_n_mismatched_threads_falls_back(self) -> None:
        args = (
            torch.randn(256, 128, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(128, 128, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_grouped_n_matmul,
            args,
            block_sizes=[64],
            num_threads=[32],
            indexing="block_ptr",
        )
        expected = args[0].float() @ args[1].float()
        torch.testing.assert_close(out, expected.to(out.dtype), atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.gemm", code)

    def test_dot_acc_dynamic_shape_uses_mma(self) -> None:
        args = (
            torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16),
        )
        cute_dot_acc_dynamic_bf16.settings.static_shapes = False
        cute_dot_acc_dynamic_bf16.reset()
        code, out = code_and_output(
            cute_dot_acc_dynamic_bf16,
            args,
            block_sizes=[16, 16, 16],
        )
        expected = args[0].float() @ args[1].float()
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-2)
        self.assertNotIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_cute_dsl_arch_env_tracks_launch_device(self) -> None:
        tensor = torch.empty(1, device=DEVICE)
        major, minor = torch.cuda.get_device_capability(tensor.device)
        suffix = "a" if major >= 9 else ""
        expected = f"sm_{major}{minor}{suffix}"
        with patch.dict(os.environ, {"CUTE_DSL_ARCH": "sm_00"}, clear=False):
            _ensure_cute_dsl_arch_env((tensor,))
            self.assertEqual(os.environ["CUTE_DSL_ARCH"], expected)

    def test_cute_launcher_cache_key_includes_compile_options(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        schema_key = (("tensor", 2, "float32"),)
        block = (32, 1, 1)
        created: list[str] = []

        def make_wrapper(*_args: object, **_kwargs: object) -> str:
            created.append("wrapper")
            return f"wrapper-{len(created)}"

        with patch(
            "helion.runtime.cute.launcher._create_cute_wrapper",
            side_effect=make_wrapper,
        ):
            wrapper_default = _get_compiled_cute_launcher(
                cute_kernel,
                schema_key,
                block,
            )
            wrapper_lineinfo = _get_compiled_cute_launcher(
                cute_kernel,
                schema_key,
                block,
                compile_options="--generate-line-info",
            )

        self.assertNotEqual(wrapper_default, wrapper_lineinfo)

    def test_grouped_static_active_clusters_honors_reserved_sms(self) -> None:
        for cluster_m, reserved_sms, expected in ((1, 0, 148), (2, 4, 72)):
            with self.subTest(cluster_m=cluster_m, reserved_sms=reserved_sms):
                self.assertEqual(
                    grouped_static_active_clusters(
                        num_sm=148,
                        cluster_m=cluster_m,
                        reserved_sms=reserved_sms,
                    ),
                    expected,
                )

    def test_cute_launcher_reuses_compiled_wrapper(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        schema_key = (("tensor", 2, "float32"),)
        block = (32, 1, 1)
        compiled_calls: list[tuple[object, tuple[object, ...], str | None]] = []
        launched_args: list[tuple[object, ...]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_compile(
            jit_func: object, args: tuple[object, ...], options: str | None
        ) -> FakeCompiled:
            compiled_calls.append((jit_func, args, options))
            return FakeCompiled()

        with (
            patch(
                "helion.runtime.cute.launcher._create_cute_wrapper",
                return_value="jit-wrapper",
            ),
            patch(
                "helion.runtime.cute.compile_cache.compile_with_options",
                side_effect=fake_compile,
            ),
        ):
            launcher = _get_compiled_cute_launcher(cute_kernel, schema_key, block)
            first = launcher(1, 2, 3)
            second = launcher(4, 5, 6)

        # The launcher's defaults: the FFI bridge, and fp32 division as
        # ``div.full.f32`` (``merge_default_compile_options``).
        self.assertEqual(
            compiled_calls,
            [
                (
                    "jit-wrapper",
                    (1, 2, 3),
                    "--enable-tvm-ffi nvvm-options=-prec-div=0",
                )
            ],
        )
        self.assertEqual(launched_args, [(1, 2, 3), (4, 5, 6)])
        self.assertEqual(first, ("launched", (1, 2, 3)))
        self.assertEqual(second, ("launched", (4, 5, 6)))

    def test_cute_runtime_leading_extent_wrapper_bakes_tail_layout(self) -> None:
        launcher = importlib.import_module("helion.runtime.cute.launcher")
        cute_kernel = type("DummyCuteKernel", (), {})()
        schema = (
            (
                "wrapper_tensor_runtime_leading_extent",
                "runtime_tile_records",
                "torch.int32",
                2,
                (10,),
                (10, 1),
            ),
        )
        wrapper = launcher._create_cute_wrapper(cute_kernel, schema, (32, 1, 1))
        source = inspect.getsource(wrapper)
        self.assertIn("runtime_tile_records_shape0: cutlass.Int64", source)
        self.assertNotIn("runtime_tile_records_shape1:", source)
        self.assertNotIn("runtime_tile_records_stride0:", source)
        self.assertNotIn("runtime_tile_records_stride1:", source)
        self.assertIn(
            "cute.make_layout((runtime_tile_records_shape0, 10), stride=(10, 1))",
            source,
        )

    def test_grouped_runtime_tile_record_rows_reuse_compiled_launcher(self) -> None:
        launcher = importlib.import_module("helion.runtime.cute.launcher")
        cute_kernel = type("DummyCuteKernel", (), {})()
        cute_kernel._helion_cute_disable_bake_tensor_shapes = True
        cute_kernel._helion_cute_wrapper_plans = [
            {
                "kind": "tcgen05_grouped_static_persistent",
                "scheduler_mode": Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT.value,
                "orientation": "nm",
                "layout_idx": 0,
                "runtime_tile_records_arg": "runtime_tile_records",
                "total_clusters_arg": "total_clusters",
            }
        ]
        layout = torch.empty(2, dtype=torch.int32)
        runtime_record_tensors = iter(
            (
                torch.empty((2, 10), dtype=torch.int32),
                torch.empty((5, 10), dtype=torch.int32),
                torch.empty((2, 11), dtype=torch.int32),
                torch.empty((2, 20), dtype=torch.int32)[:, ::2],
            )
        )

        class FakeMetadataResult:
            def __init__(self, runtime_tile_records: torch.Tensor) -> None:
                self.problem_sizes = None
                self.starts = None
                self.real_groups = None
                self.runtime_tile_records = runtime_tile_records
                self.direct_pointers = None
                self.direct_strides = None
                self.total_clusters = int(runtime_tile_records.size(0))
                self.source_last_group = 0
                self.destination_rows = 0
                self.destination_columns = 0
                self.destination_last_start = 0
                self.source_k = 0

            def tensors(self) -> tuple[torch.Tensor, ...]:
                return (self.runtime_tile_records,)

        class FakeMetadataEntry:
            def __init__(self, runtime_tile_records: torch.Tensor) -> None:
                self.result = FakeMetadataResult(runtime_tile_records)

        def fake_metadata(*_args: object) -> FakeMetadataEntry:
            return FakeMetadataEntry(next(runtime_record_tensors))

        def fake_imports() -> tuple[object, object, object]:
            def make_ptr(
                _dtype: object,
                data_ptr: int,
                _space: object,
                *,
                assumed_align: int,
            ) -> tuple[str, int]:
                self.assertEqual(assumed_align, 16)
                return ("ptr", data_ptr)

            return object(), make_ptr, object()

        with (
            patch.object(launcher, "_validate_cute_launcher_tensor"),
            patch.object(
                launcher,
                "_tcgen05_grouped_static_layout_arg",
                return_value=layout,
            ),
            patch.object(
                launcher,
                "_build_tcgen05_grouped_static_metadata",
                side_effect=fake_metadata,
            ),
            patch.object(
                launcher,
                "_get_cute_launcher_imports",
                side_effect=fake_imports,
            ),
            patch.object(launcher, "_torch_dtype_to_cutlass", side_effect=str),
        ):
            first = launcher._build_cute_schema_and_args(
                cute_kernel, (layout,), (1, 1, 1)
            )
            second = launcher._build_cute_schema_and_args(
                cute_kernel, (layout,), (1, 1, 1)
            )
            changed_tail = launcher._build_cute_schema_and_args(
                cute_kernel, (layout,), (1, 1, 1)
            )
            changed_stride = launcher._build_cute_schema_and_args(
                cute_kernel, (layout,), (1, 1, 1)
            )

        self.assertEqual(first.schema, second.schema)
        runtime_records_schema = (
            "wrapper_tensor_runtime_leading_extent",
            "runtime_tile_records",
            "torch.int32",
            2,
            (10,),
            (10, 1),
        )
        runtime_records_schema_index = first.schema.index(runtime_records_schema)

        def schema_launch_arg_count(entry: tuple[object, ...]) -> int:
            kind = entry[0]
            if kind == "scalar_constexpr":
                return 0
            if kind == "tensor" and len(entry) == 3:
                return 1 + 2 * cast("int", entry[2])
            if kind == "wrapper_tensor_runtime_leading_extent":
                return 2
            return 1

        runtime_records_arg_index = sum(
            schema_launch_arg_count(entry)
            for entry in first.schema[:runtime_records_schema_index]
        )
        self.assertEqual(first.launch_args[runtime_records_arg_index + 1], 2)
        self.assertEqual(second.launch_args[runtime_records_arg_index + 1], 5)
        self.assertNotEqual(first.schema, changed_tail.schema)
        self.assertNotEqual(first.schema, changed_stride.schema)
        first_key = launcher._cute_compiled_launcher_discriminator(
            first.schema, (32, 1, 1), None, None
        )[0]
        second_key = launcher._cute_compiled_launcher_discriminator(
            second.schema, (32, 1, 1), None, None
        )[0]
        self.assertEqual(first_key, second_key)

        with patch.object(launcher, "_create_cute_wrapper", return_value=object()):
            first_compiled = launcher._get_compiled_cute_launcher(
                cute_kernel, first.schema, (32, 1, 1)
            )
            second_compiled = launcher._get_compiled_cute_launcher(
                cute_kernel, second.schema, (32, 1, 1)
            )
            tail_compiled = launcher._get_compiled_cute_launcher(
                cute_kernel, changed_tail.schema, (32, 1, 1)
            )
            stride_compiled = launcher._get_compiled_cute_launcher(
                cute_kernel, changed_stride.schema, (32, 1, 1)
            )
        self.assertIs(first_compiled, second_compiled)
        self.assertIsNot(first_compiled, tail_compiled)
        self.assertIsNot(first_compiled, stride_compiled)
        self.assertEqual(len(cute_kernel._helion_cute_compiled_launchers), 3)

    def test_cute_launcher_passes_compile_options(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        schema_key = (("tensor", 2, "float32"),)
        block = (32, 1, 1)
        compiled_calls: list[tuple[object, tuple[object, ...], str | None]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                return ("launched", args)

        def fake_compile(
            jit_func: object, args: tuple[object, ...], options: str | None
        ) -> FakeCompiled:
            compiled_calls.append((jit_func, args, options))
            return FakeCompiled()

        with (
            patch(
                "helion.runtime.cute.launcher._create_cute_wrapper",
                return_value="jit-wrapper",
            ),
            patch(
                "helion.runtime.cute.compile_cache.compile_with_options",
                side_effect=fake_compile,
            ),
        ):
            launcher = _get_compiled_cute_launcher(
                cute_kernel,
                schema_key,
                block,
                compile_options="--generate-line-info",
            )
            result = launcher(1, 2, 3)

        # The runtime merges its defaults into any caller-provided
        # compile_options so the generic launcher always benefits from
        # the FFI bridge (e.g. when the autotuner selects
        # ``tcgen05_cubin_lineinfo=True``).
        self.assertEqual(
            compiled_calls,
            [
                (
                    "jit-wrapper",
                    (1, 2, 3),
                    "--generate-line-info --enable-tvm-ffi nvvm-options=-prec-div=0",
                )
            ],
        )
        self.assertEqual(result, ("launched", (1, 2, 3)))

    def test_cute_launcher_reuses_launch_args_for_stable_scalar_signature(
        self,
    ) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        build_calls: list[tuple[tuple[object, ...], tuple[int, int, int]]] = []
        launched_args: list[tuple[object, ...]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append((args, grid))
            return _launch_entry((("scalar", "int"),), ("launch-arg", *args, *grid))

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
        ):
            first = default_cute_launcher(cute_kernel, (2,), 7, block=(32, 1, 1))
            second = default_cute_launcher(cute_kernel, (2,), 7, block=(32, 1, 1))
            third = default_cute_launcher(cute_kernel, (2,), 8, block=(32, 1, 1))

        self.assertEqual(build_calls, [((7,), (2, 1, 1)), ((8,), (2, 1, 1))])
        # The stream is appended fresh per launch (never cached), so it trails
        # the cached launch args on every call.
        self.assertEqual(
            launched_args,
            [
                ("launch-arg", 7, 2, 1, 1, "stream"),
                ("launch-arg", 7, 2, 1, 1, "stream"),
                ("launch-arg", 8, 2, 1, 1, "stream"),
            ],
        )
        self.assertEqual(first, ("launched", ("launch-arg", 7, 2, 1, 1, "stream")))
        self.assertEqual(second, first)
        self.assertEqual(third, ("launched", ("launch-arg", 8, 2, 1, 1, "stream")))

    def test_cute_launcher_samples_stream_fresh_per_launch(self) -> None:
        # The CUDA stream must NOT be cached: on a launch-arg cache HIT the
        # stream still has to be re-sampled, otherwise a kernel launched during
        # CUDA graph capture would run on a stale (eager) stream and the graph
        # would capture no work (empty-graph / no-op replay). Here the build is
        # cached after the first call (same signature), but the current stream
        # changes between launches and must be reflected each time.
        cute_kernel = type("DummyCuteKernel", (), {})()
        build_calls: list[tuple[object, ...]] = []
        launched_args: list[tuple[object, ...]] = []
        streams = iter(["stream-A", "stream-B", "stream-C"])
        owned_tensors = (torch.empty(1),)

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append(args)
            # Note: no stream baked into the returned launch args.
            return _launch_entry((("scalar", "int"),), ("launch-arg",), owned_tensors)

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                side_effect=lambda: next(streams),
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
            patch(
                "helion.runtime.cute.launcher._record_cute_owned_launch_tensors"
            ) as record_owned,
            patch(
                "helion.runtime.cute.launcher._retain_cute_capture_owned_launch_tensors"
            ) as retain_owned,
        ):
            first = default_cute_launcher(cute_kernel, (1,), 7, block=(32, 1, 1))
            second = default_cute_launcher(cute_kernel, (1,), 7, block=(32, 1, 1))
            third = default_cute_launcher(cute_kernel, (1,), 7, block=(32, 1, 1))

        # Build (and thus the cached args) happens once; the stream is appended
        # fresh on each of the three launches.
        self.assertEqual(build_calls, [(7,)])
        self.assertEqual(retain_owned.call_count, 3)
        self.assertEqual(record_owned.call_count, 3)
        record_owned.assert_called_with(owned_tensors)
        self.assertEqual(
            launched_args,
            [
                ("launch-arg", "stream-A"),
                ("launch-arg", "stream-B"),
                ("launch-arg", "stream-C"),
            ],
        )
        self.assertEqual(first, ("launched", ("launch-arg", "stream-A")))
        self.assertEqual(second, ("launched", ("launch-arg", "stream-B")))
        self.assertEqual(third, ("launched", ("launch-arg", "stream-C")))

    def test_cute_owned_launch_tensor_survives_cross_stream_lru_eviction(
        self,
    ) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("CuTe launch ownership test needs CUDA")
        cuda_runtime = importlib.import_module("cuda.bindings.runtime")
        producer_stream = torch.cuda.Stream(device=DEVICE)
        launch_stream = torch.cuda.Stream(device=DEVICE)
        tensor_size = 4 * 1024 * 1024

        with torch.cuda.stream(producer_stream):
            owned = torch.ones(tensor_size, dtype=torch.uint8, device=DEVICE)
        producer_stream.synchronize()
        owned_ref = weakref.ref(owned)
        output = torch.empty_like(owned)
        launch = _launch_entry((), (), (owned,))

        with torch.cuda.stream(launch_stream):
            # Keep the raw-pointer read pending while the launch-argument entry
            # is evicted. Unlike a torch op, this memcpy does not retain or
            # register the source tensor with the caching allocator.
            torch.cuda._sleep(500_000_000)
            copy_result = cuda_runtime.cudaMemcpyAsync(
                output.data_ptr(),
                owned.data_ptr(),
                tensor_size,
                cuda_runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                cuda_runtime.cudaStream_t(launch_stream.cuda_stream),
            )
            self.assertEqual(copy_result[0], cuda_runtime.cudaError_t.cudaSuccess)
            cute_launcher._record_cute_owned_launch_tensors(launch.owned_tensors)

        cache = {0: launch}
        cache.update(
            (index, _launch_entry((), ()))
            for index in range(1, cute_launcher._CUTE_LAUNCH_ARG_CACHE_LIMIT + 1)
        )
        cache.pop(next(iter(cache)))
        self.assertNotIn(0, cache)
        del launch, owned
        gc.collect()
        self.assertIsNone(owned_ref())

        with torch.cuda.stream(producer_stream):
            replacement = torch.full(
                (tensor_size,), 7, dtype=torch.uint8, device=DEVICE
            )
        producer_stream.synchronize()
        launch_stream.synchronize()

        self.assertTrue(torch.all(replacement == 7).item())
        self.assertTrue(torch.all(output == 1).item())

    def test_grouped_dynamic_tensormap_workspace_isolated_by_stream(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("dynamic TensorMap workspace test needs CUDA")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        cute_kernel = _cute_kernel_for_plan(
            {
                "kind": "tcgen05_grouped_static_persistent",
                "scheduler_mode": (
                    Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH.value
                ),
                "layout_idx": 0,
                "dynamic_ab_tensormaps": True,
            }
        )
        layout = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        streams = [
            torch.cuda.Stream(device=DEVICE)
            for _ in range(
                runtime_mod._TCGEN05_DYNAMIC_TENSORMAP_WORKSPACE_CACHE_LIMIT + 1
            )
        ]
        stream_a, stream_b = streams[:2]

        with torch.cuda.stream(stream_a):
            context_a = runtime_mod._cute_dynamic_tensormap_contexts(
                cute_kernel, (layout,)
            )
            workspace_a = runtime_mod._tcgen05_grouped_dynamic_tensormap_workspace(
                cute_kernel, device=layout.device, tensormap_count=2
            )
            workspace_a_again = (
                runtime_mod._tcgen05_grouped_dynamic_tensormap_workspace(
                    cute_kernel, device=layout.device, tensormap_count=2
                )
            )
        with torch.cuda.stream(stream_b):
            context_b = runtime_mod._cute_dynamic_tensormap_contexts(
                cute_kernel, (layout,)
            )
            workspace_b = runtime_mod._tcgen05_grouped_dynamic_tensormap_workspace(
                cute_kernel, device=layout.device, tensormap_count=2
            )

        self.assertIs(workspace_a_again, workspace_a)
        self.assertIsNot(workspace_b, workspace_a)
        self.assertNotEqual(workspace_b.data_ptr(), workspace_a.data_ptr())
        self.assertNotEqual(context_a, context_b)
        self.assertIsNone(context_a[0][3])
        self.assertIsNone(context_b[0][3])

        for stream in streams[2:]:
            with torch.cuda.stream(stream):
                runtime_mod._tcgen05_grouped_dynamic_tensormap_workspace(
                    cute_kernel, device=layout.device, tensormap_count=2
                )
        cache = cute_kernel._helion_tcgen05_dynamic_tensormap_workspace_cache
        self.assertEqual(
            len(cache), runtime_mod._TCGEN05_DYNAMIC_TENSORMAP_WORKSPACE_CACHE_LIMIT
        )
        self.assertFalse(any(cached is workspace_a for cached in cache.values()))
        self.assertTrue(any(cached is workspace_b for cached in cache.values()))

    def test_grouped_static_capture_query_fails_closed(self) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("grouped capture context test needs CUDA")
        cute_kernel = _cute_kernel_for_plan(
            {
                "kind": "tcgen05_grouped_static_persistent",
                "scheduler_mode": (
                    Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH.value
                ),
                "layout_idx": 0,
            }
        )
        layout = torch.zeros(1, dtype=torch.int32, device=DEVICE)

        with (
            patch(
                "helion.runtime.cute.launcher._cuda_stream_capture_context",
                side_effect=BackendUnsupported("cute", "capture query failed"),
            ),
            self.assertRaisesRegex(BackendUnsupported, "capture query failed"),
        ):
            cute_launcher._cute_grouped_launch_contexts(cute_kernel, (layout,))

    def test_grouped_dynamic_tensormap_workspace_retained_per_capture(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("dynamic TensorMap workspace test needs CUDA")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        cute_kernel = _cute_kernel_for_plan(
            {
                "kind": "tcgen05_grouped_static_persistent",
                "scheduler_mode": (
                    Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH.value
                ),
                "layout_idx": 0,
                "dynamic_ab_tensormaps": True,
            }
        )
        layout = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        args = (layout,)
        grid = (1, 1, 1)
        capture_stream = torch.cuda.Stream(device=DEVICE)
        graphs: list[torch.cuda.CUDAGraph] = []
        contexts: list[tuple[int, int | None]] = []
        workspaces: list[torch.Tensor] = []
        launch_keys: list[tuple[object, ...]] = []
        guards: list[Any] = []
        replay_aliases: list[Callable[[], None]] = []

        helion.runtime.get_num_sm(DEVICE)
        runtime_mod._cuda_stream_capture_context(DEVICE)
        torch.empty(1, device=DEVICE).fill_(0)
        torch.cuda.synchronize(DEVICE)
        for value in range(1, 10):
            with runtime_mod.cute_cuda_graph(stream=capture_stream) as graph:
                replay_alias = graph.replay
                context = runtime_mod._cuda_stream_capture_context(DEVICE)
                launch_key = runtime_mod._cute_launch_arg_cache_key(
                    cute_kernel, args, grid
                )
                if guards:
                    self.assertFalse(guards[-1].matches(cute_kernel, args, grid))
                guard = runtime_mod._cute_last_launch_arg_guard(cute_kernel, args, grid)
                self.assertTrue(guard.matches(cute_kernel, args, grid))
                workspace = runtime_mod._tcgen05_grouped_dynamic_tensormap_workspace(
                    cute_kernel, device=DEVICE, tensormap_count=2
                )
                workspace.fill_(value)
            graphs.append(graph)
            contexts.append(context)
            workspaces.append(workspace)
            launch_keys.append(launch_key)
            guards.append(guard)
            replay_aliases.append(replay_alias)

        self.assertEqual({context[0] for context in contexts}, {contexts[0][0]})
        self.assertNotIn(None, {context[1] for context in contexts})
        self.assertEqual(len({context[1] for context in contexts}), len(contexts))
        self.assertEqual(len({workspace.data_ptr() for workspace in workspaces}), 9)
        self.assertEqual(len(set(launch_keys)), 9)
        cache = cute_kernel._helion_tcgen05_dynamic_tensormap_workspace_cache
        self.assertEqual(len(cache), 9)
        for workspace in workspaces:
            self.assertTrue(any(cached is workspace for cached in cache.values()))

        replay_aliases[0]()
        replay_aliases[-1]()
        torch.cuda.synchronize(DEVICE)
        self.assertEqual(workspaces[0].flatten()[0].item(), 1)
        self.assertEqual(workspaces[-1].flatten()[0].item(), 9)

        replay_alias = replay_aliases.pop(0)
        first_graph = graphs.pop(0)
        graph_refs = [
            weakref.ref(first_graph),
            *(weakref.ref(graph) for graph in graphs),
        ]
        del first_graph
        gc.collect()
        self.assertIsNotNone(graph_refs[0]())
        self.assertEqual(len(cache), 9)
        replay_alias()
        torch.cuda.synchronize(DEVICE)
        self.assertEqual(workspaces[0].flatten()[0].item(), 1)

        graphs.clear()
        replay_aliases.clear()
        del graph, replay_alias
        gc.collect()
        self.assertTrue(all(graph_ref() is None for graph_ref in graph_refs))
        self.assertEqual(cache, {})

    def test_grouped_dynamic_tensormap_context_guards_launcher_caches(
        self,
    ) -> None:
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        cute_kernel = type("DummyCuteKernel", (), {})()
        context_a = (("cuda", 0, 101, None),)
        context_b = (("cuda", 0, 202, 7),)
        current_context: list[tuple[tuple[str, int | None, int, int | None], ...]] = [
            context_a
        ]
        build_calls: list[tuple[tuple[str, int | None, int, int | None], ...]] = []
        launched_args: list[tuple[object, ...]] = []
        streams = iter(["stream-A", "stream-B", "stream-C"])
        generic_matcher = runtime_mod._cute_last_launch_cache_entry

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_contexts(
            _cute_kernel: object,
            _args: tuple[object, ...],
        ) -> tuple[tuple[str, int | None, int, int | None], ...]:
            return current_context[0]

        def fake_build(
            _cute_kernel: object,
            _args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append(current_context[0])
            return _launch_entry((("scalar", "int"),), (current_context[0],))

        with (
            patch(
                "helion.runtime.cute.launcher._cute_dynamic_tensormap_contexts",
                side_effect=fake_contexts,
            ),
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                side_effect=lambda: next(streams),
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
            patch(
                "helion.runtime.cute.launcher._cute_last_launch_cache_entry",
                wraps=generic_matcher,
            ) as generic_match,
        ):
            first = default_cute_launcher(cute_kernel, (1,), 7)
            current_context[0] = context_b
            second = default_cute_launcher(cute_kernel, (1,), 7)
            third = default_cute_launcher(cute_kernel, (1,), 7)

        self.assertEqual(build_calls, [context_a, context_b])
        self.assertEqual(generic_match.call_count, 3)
        self.assertEqual(
            launched_args,
            [
                (context_a, "stream-A"),
                (context_b, "stream-B"),
                (context_b, "stream-C"),
            ],
        )
        self.assertEqual(first, ("launched", (context_a, "stream-A")))
        self.assertEqual(second, ("launched", (context_b, "stream-B")))
        self.assertEqual(third, ("launched", (context_b, "stream-C")))

    def test_grouped_static_metadata_match_filters_device_plans(self) -> None:
        launcher = importlib.import_module("helion.runtime.cute.launcher")
        host_plan = {
            "kind": "tcgen05_grouped_static_persistent",
        }
        device_plan = {
            "kind": "tcgen05_grouped_static_persistent",
            "device_split_sizes": True,
        }
        unrelated_plan = {"kind": "unrelated"}
        cute_kernel = type("DummyCuteKernel", (), {})()

        class Entry:
            has_m_tail = False
            has_n_tail = False

            def __init__(self, matches: bool = True) -> None:
                self._matches = matches

            def matches(self, *_args: object) -> bool:
                return self._matches

        def metadata_matches(entries: tuple[Entry, ...]) -> bool:
            return launcher._cute_grouped_static_metadata_matches(
                entries,
                cute_kernel,
                (),
            )

        with (
            patch.object(
                launcher,
                "_tcgen05_grouped_static_layout_arg",
                return_value=object(),
            ),
            patch.object(
                launcher,
                "_tcgen05_grouped_static_size_arg",
                return_value=None,
            ),
        ):
            for plans in ([], [unrelated_plan], [device_plan]):
                cute_kernel._helion_cute_wrapper_plans = plans
                self.assertTrue(metadata_matches(()))

            for plans in (
                [host_plan, device_plan],
                [device_plan, unrelated_plan, host_plan],
            ):
                cute_kernel._helion_cute_wrapper_plans = plans
                self.assertTrue(metadata_matches((Entry(),)))
                self.assertFalse(metadata_matches(()))
                self.assertFalse(metadata_matches((Entry(matches=False),)))

    def test_grouped_capture_retains_generated_tensors_beyond_launch_lru(
        self,
    ) -> None:
        if not torch.cuda.is_available():
            self.skipTest("grouped capture ownership test needs CUDA")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        plan = _grouped_metadata_plan(
            problem_sizes_arg="tcgen05_grouped_problem_sizes_0",
            starts_arg="tcgen05_grouped_starts_0",
            total_clusters_arg="tcgen05_grouped_total_clusters_0",
        )
        cute_kernel = _cute_kernel_for_plan(plan)

        def make_args(signature: int) -> tuple[torch.Tensor, torch.Tensor]:
            first_group_size = 128 * (signature + 1)
            layout = torch.cat(
                (
                    torch.zeros(first_group_size, dtype=torch.int32, device=DEVICE),
                    torch.ones(128, dtype=torch.int32, device=DEVICE),
                )
            )
            n_offset = 64 * (signature % 4)
            n_sizes = torch.tensor(
                (64 + n_offset, 256 - n_offset),
                dtype=torch.int32,
                device=DEVICE,
            )
            return layout, n_sizes

        def fake_imports() -> tuple[object, object, object]:
            def make_ptr(
                _dtype: object,
                data_ptr: int,
                _space: object,
                *,
                assumed_align: int,
            ) -> int:
                self.assertEqual(assumed_align, 16)
                return data_ptr

            return object(), make_ptr, object()

        first_args = make_args(0)
        grid = (1, 1, 1)
        # Metadata must be ready before capture, but leave the launch-argument
        # cache cold so capture exercises the new-build ownership path.
        runtime_mod._build_tcgen05_grouped_static_metadata(
            cute_kernel, plan, first_args
        )
        runtime_mod._cuda_stream_capture_context(DEVICE)
        torch.empty(1, device=DEVICE).fill_(0)
        torch.cuda.synchronize(DEVICE)

        capture_stream = torch.cuda.Stream(device=DEVICE)
        with (
            patch(
                "helion.runtime.cute.launcher._get_cute_launcher_imports",
                side_effect=fake_imports,
            ),
            patch(
                "helion.runtime.cute.launcher._torch_dtype_to_cutlass", side_effect=str
            ),
        ):
            with runtime_mod.cute_cuda_graph(stream=capture_stream) as graph:
                runtime_mod._build_cached_cute_schema_and_args(
                    cute_kernel, first_args, grid
                )
                capture_owned = cute_kernel._helion_cute_capture_owned_launch_tensors
                self.assertEqual(len(capture_owned), 1)
                capture_context = next(iter(capture_owned))
                capture_tensors = capture_owned[capture_context]
                problem_tensor = next(
                    tensor for tensor in capture_tensors.values() if tensor.ndim == 2
                )
                problem_ref = weakref.ref(problem_tensor)
                problem_ptr = problem_tensor.data_ptr()

                # Drop one promoted tensor, then ensure the cache-hit path
                # promotes it again from the bounded launch ownership cache.
                capture_tensors.pop(id(problem_tensor))
                runtime_mod._build_cached_cute_schema_and_args(
                    cute_kernel, first_args, grid
                )
                self.assertIs(capture_tensors[id(problem_tensor)], problem_tensor)
                problem_tensor.fill_(17)

            torch.cuda.synchronize(DEVICE)
            problem_tensor.zero_()
            torch.cuda.synchronize(DEVICE)
            del capture_owned, capture_tensors, problem_tensor

            other_args = [make_args(signature) for signature in range(1, 9)]
            for args in other_args:
                runtime_mod._build_cached_cute_schema_and_args(cute_kernel, args, grid)

        self.assertEqual(len(cute_kernel._helion_cute_launch_arg_cache), 8)
        self.assertTrue(
            all(
                entry.owned_tensors
                for entry in cute_kernel._helion_cute_launch_arg_cache.values()
            )
        )
        self.assertEqual(
            len(cute_kernel._helion_tcgen05_grouped_static_metadata_cache), 8
        )
        first_problem = problem_ref()
        self.assertIsNotNone(first_problem)
        assert first_problem is not None
        self.assertFalse(
            any(
                tensor is first_problem
                for entry in cute_kernel._helion_cute_launch_arg_cache.values()
                for tensor in entry.owned_tensors
            )
        )
        self.assertFalse(
            any(
                value is first_problem
                for entry in cute_kernel._helion_tcgen05_grouped_static_metadata_cache.values()
                for value in entry.result.tensors()
            )
        )
        del first_problem

        gc.collect()
        allocator_churn = [
            torch.empty((2, 4), dtype=torch.int32, device=DEVICE) for _ in range(32)
        ]
        graph.replay()
        torch.cuda.synchronize(DEVICE)

        retained_problem = problem_ref()
        self.assertIsNotNone(retained_problem)
        assert retained_problem is not None
        self.assertEqual(retained_problem.data_ptr(), problem_ptr)
        self.assertTrue(torch.all(retained_problem == 17).item())
        self.assertEqual(len(allocator_churn), 32)

        capture_owned = cute_kernel._helion_cute_capture_owned_launch_tensors
        self.assertEqual(len(capture_owned), 1)
        del retained_problem, graph
        gc.collect()
        self.assertEqual(capture_owned, {})
        self.assertIsNone(problem_ref())

    def test_grouped_worklist_metadata_cache_guards_source_extents(self) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("grouped worklist metadata test needs CUDA")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        plan = {
            "kind": "tcgen05_grouped_static_persistent",
            "layout_idx": 2,
            "lhs_idx": 0,
            "rhs_idx": 1,
            "group_count": 1,
            "bm": 128,
            "bn": 64,
            "bk": 64,
            "n_size": 64,
            "k_total_size": 64,
            "worklist_metadata": True,
            "dynamic_ab_tensormaps": True,
            "problem_sizes_arg": "problem_sizes",
            "starts_arg": "starts",
            "real_groups_arg": "real_groups",
            "total_clusters_arg": "total_clusters",
        }
        cute_kernel = _cute_kernel_for_plan(plan)
        layout = torch.tensor(((0, 0, 128, 0),), dtype=torch.int32, device=DEVICE)
        rhs = torch.empty((1, 64, 64), dtype=torch.bfloat16, device=DEVICE)

        runtime_mod._build_tcgen05_grouped_static_metadata(
            cute_kernel,
            plan,
            (torch.empty((128, 64), dtype=torch.bfloat16, device=DEVICE), rhs, layout),
        )
        with self.assertRaisesRegex(BackendUnsupported, "row exceeds A extent"):
            runtime_mod._build_tcgen05_grouped_static_metadata(
                cute_kernel,
                plan,
                (
                    torch.empty((64, 64), dtype=torch.bfloat16, device=DEVICE),
                    rhs,
                    layout,
                ),
            )
        with self.assertRaisesRegex(BackendUnsupported, "outside B_grouped"):
            runtime_mod._build_tcgen05_grouped_static_metadata(
                cute_kernel,
                plan,
                (
                    torch.empty((128, 64), dtype=torch.bfloat16, device=DEVICE),
                    torch.empty((0, 64, 64), dtype=torch.bfloat16, device=DEVICE),
                    layout,
                ),
            )

    def test_grouped_device_split_cluster_bound_uses_source_profile(self) -> None:
        launcher = importlib.import_module("helion.runtime.cute.launcher")
        common_plan = {
            "orientation": "nm",
            "group_count": 8,
            "m_size": 2048,
            "n_size": 512,
            "bm": 256,
        }

        for source_m_tile, expected in ((32, 1024), (224, 160), (256, 128)):
            with self.subTest(source_m_tile=source_m_tile):
                self.assertEqual(
                    launcher._tcgen05_grouped_device_split_total_clusters(
                        {**common_plan, "source_m_tile": source_m_tile}
                    ),
                    expected,
                )

    def test_grouped_device_split_dimensions_must_fit_int32(self) -> None:
        launcher = importlib.import_module("helion.runtime.cute.launcher")
        plan = {
            "group_count": 1,
            "orientation": "nm",
            "bk": 128,
            "source_m_tile": 256,
            "m_size": torch.iinfo(torch.int32).max + 1,
            "n_size": 512,
            "k_total_size": 128,
            "dynamic_ab_tensormaps": True,
            "dynamic_ab_tensormap_rank": 2,
            "dynamic_d_tensormap": True,
        }

        with self.assertRaisesRegex(BackendUnsupported, "positive signed Int32"):
            launcher._validate_tcgen05_grouped_device_split_sizes(
                plan,
                torch.empty(1, dtype=torch.int32),
            )

    def test_grouped_static_problem_shapes_runtime_guard(self) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("grouped static problem-shape guard needs CUDA")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        base_plan = _grouped_metadata_plan()
        layout = torch.cat(
            (
                torch.zeros(128, dtype=torch.int32, device=DEVICE),
                torch.ones(128, dtype=torch.int32, device=DEVICE),
            )
        )
        n_sizes = torch.tensor((64, 256), dtype=torch.int32, device=DEVICE)
        args = (layout, n_sizes)
        actual_shapes = ((128, 64, 128), (128, 256, 128))

        matching_plan = {**base_plan, "static_problem_shapes": actual_shapes}
        matching_kernel = _cute_kernel_for_plan(matching_plan)
        runtime_mod._build_tcgen05_grouped_static_metadata(
            matching_kernel, matching_plan, args
        )

        mismatches = (
            ((64, 64, 128), (128, 256, 128)),
            ((128, 64, 128), (128, 192, 128)),
            ((128, 64, 64), (128, 256, 128)),
        )
        for expected_shapes in mismatches:
            with self.subTest(expected_shapes=expected_shapes):
                plan = {**base_plan, "static_problem_shapes": expected_shapes}
                cute_kernel = _cute_kernel_for_plan(plan)
                with self.assertRaisesRegex(
                    BackendUnsupported,
                    "static problem-shape specialization",
                ):
                    runtime_mod._build_tcgen05_grouped_static_metadata(
                        cute_kernel, plan, args
                    )

    def test_grouped_inference_metadata_tracks_value_mutation(self) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("grouped inference metadata test needs CUDA")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        tail_mod = importlib.import_module("helion._compiler.cute.grouped_static_tail")
        plan = _grouped_metadata_plan()
        cute_kernel = _cute_kernel_for_plan(plan)

        with torch.inference_mode():
            layout = torch.cat(
                (
                    torch.zeros(128, dtype=torch.int32, device=DEVICE),
                    torch.ones(128, dtype=torch.int32, device=DEVICE),
                )
            )
            n_sizes = torch.tensor((64, 256), dtype=torch.int32, device=DEVICE)
            args = (layout, n_sizes)
            self.assertTrue(torch.is_inference(layout))

            first = runtime_mod._build_tcgen05_grouped_static_metadata(
                cute_kernel, plan, args
            )
            self.assertIs(
                runtime_mod._build_tcgen05_grouped_static_metadata(
                    cute_kernel, plan, args
                ),
                first,
            )
            first_problem_sizes = first.result.problem_sizes.cpu().clone()
            first_launch_key = runtime_mod._cute_launch_arg_cache_key(
                cute_kernel, args, (1, 1, 1)
            )
            first_guard = runtime_mod._cute_last_launch_arg_guard(
                cute_kernel, args, (1, 1, 1)
            )
            values_cache = tail_mod.WeakIdKeyDictionary()
            self.assertEqual(
                tail_mod.int_1d_tensor_values(n_sizes, values_cache),
                (64, 256),
            )

            n_sizes.copy_(torch.tensor((128, 192), dtype=torch.int32, device=DEVICE))

            self.assertFalse(first_guard.matches(cute_kernel, args, (1, 1, 1)))
            self.assertNotEqual(
                runtime_mod._cute_launch_arg_cache_key(cute_kernel, args, (1, 1, 1)),
                first_launch_key,
            )
            self.assertEqual(
                tail_mod.int_1d_tensor_values(n_sizes, values_cache),
                (128, 192),
            )
            updated = runtime_mod._build_tcgen05_grouped_static_metadata(
                cute_kernel, plan, args
            )

        self.assertIsNot(updated, first)
        self.assertFalse(
            torch.equal(updated.result.problem_sizes.cpu(), first_problem_sizes)
        )
        with (
            patch(
                "helion.runtime.cute.launcher._cuda_stream_capture_context",
                return_value=(123, 456),
            ),
            self.assertRaisesRegex(BackendUnsupported, "inference tensor.*capture"),
        ):
            runtime_mod._tcgen05_grouped_tensor_mutation_key(n_sizes)

    def test_grouped_metadata_rejects_mixed_cuda_devices(self) -> None:
        if torch.cuda.device_count() < 2:
            self.skipTest("mixed-device grouped metadata test needs two CUDA devices")
        runtime_mod = importlib.import_module("helion.runtime.cute.launcher")
        device0 = torch.device(DEVICE.type, 0)
        device1 = torch.device(DEVICE.type, 1)
        layout = torch.zeros(128, dtype=torch.int32, device=device0)
        other = torch.empty(1, device=device1)

        with self.assertRaisesRegex(
            BackendUnsupported, "every tensor argument.*mismatched argument indices"
        ):
            runtime_mod._build_tcgen05_grouped_static_metadata(
                object(), {"layout_idx": 0}, (layout, other)
            )

    def test_cute_build_schema_excludes_stream_from_cached_args(self) -> None:
        # The stream must never be part of the cached launch args produced by
        # ``_build_cute_schema_and_args`` (it is appended per launch instead).
        # Patch the cute imports so the builder runs without a real cutlass
        # install; the sentinel stream must NOT appear in the returned args.
        sentinel_stream = object()

        def fake_imports() -> tuple[object, ...]:
            gmem = object()

            def make_ptr(*_a: object, **_k: object) -> str:
                return "ptr"

            def current_stream() -> object:
                return sentinel_stream

            return (gmem, make_ptr, current_stream)

        def cute_kernel(alpha: int) -> None:
            pass

        with (
            patch(
                "helion.runtime.cute.launcher._get_cute_launcher_imports",
                side_effect=fake_imports,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_kernel_param_is_constexpr",
                return_value=(False,),
            ),
        ):
            launch = cute_launcher._build_cute_schema_and_args(
                cute_kernel, (7,), (2, 1, 1)
            )

        # Args end with the grid; the stream is not baked in.
        self.assertEqual(launch.launch_args, (7, 2, 1, 1))
        self.assertNotIn(sentinel_stream, launch.launch_args)
        self.assertEqual(launch.schema, (("scalar", "int"),))

    def test_cute_launcher_launch_arg_cache_distinguishes_signed_zero(
        self,
    ) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        build_calls: list[tuple[object, ...]] = []
        launched_args: list[tuple[object, ...]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append(args)
            return _launch_entry((("scalar", "float"),), (f"float-{len(build_calls)}",))

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
        ):
            positive = default_cute_launcher(cute_kernel, (1,), 0.0)
            negative = default_cute_launcher(cute_kernel, (1,), -0.0)

        self.assertEqual(build_calls, [(0.0,), (-0.0,)])
        self.assertEqual(launched_args, [("float-1", "stream"), ("float-2", "stream")])
        self.assertEqual(positive, ("launched", ("float-1", "stream")))
        self.assertEqual(negative, ("launched", ("float-2", "stream")))

    def test_cute_launcher_last_launch_distinguishes_scalar_kinds(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        build_calls: list[tuple[object, ...]] = []
        launched_args: list[tuple[object, ...]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append(args)
            scalar_kind = type(args[0]).__name__
            return _launch_entry(
                (("scalar", scalar_kind),), (f"{scalar_kind}-{len(build_calls)}",)
            )

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
        ):
            bool_launch = default_cute_launcher(cute_kernel, (1,), True)
            bool_hit = default_cute_launcher(cute_kernel, (1,), True)
            int_miss = default_cute_launcher(cute_kernel, (1,), 1)
            float_miss = default_cute_launcher(cute_kernel, (1,), 1.0)

        self.assertEqual(build_calls, [(True,), (1,), (1.0,)])
        self.assertEqual(bool_launch, bool_hit)
        self.assertEqual(int_miss, ("launched", ("int-2", "stream")))
        self.assertEqual(float_miss, ("launched", ("float-3", "stream")))
        self.assertEqual(
            launched_args,
            [
                ("bool-1", "stream"),
                ("bool-1", "stream"),
                ("int-2", "stream"),
                ("float-3", "stream"),
            ],
        )

    def test_cute_launcher_sets_arch_env_only_before_first_compile(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                return ("launched", args)

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                return_value=_launch_entry((("scalar", "int"),), ("launch-arg",)),
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._create_cute_wrapper",
                return_value="jit-wrapper",
            ),
            patch(
                "helion.runtime.cute.launcher._ensure_cute_dsl_arch_env"
            ) as ensure_arch,
            patch(
                "helion.runtime.cute.compile_cache.compile_with_options",
                return_value=FakeCompiled(),
            ),
        ):
            first = default_cute_launcher(cute_kernel, (1,), 7, block=(32, 1, 1))
            second = default_cute_launcher(cute_kernel, (1,), 7, block=(32, 1, 1))

        self.assertEqual(ensure_arch.call_count, 1)
        self.assertEqual(first, ("launched", ("launch-arg", "stream")))
        self.assertEqual(second, first)

    def test_cute_launcher_launches_a_constexpr_float_that_no_literal_spells(
        self,
    ) -> None:
        """An infinity and a NaN are names in ``repr``, not literals, and no
        literal has a NaN's sign and payload: the wrapper of such a Constexpr
        float compiles, the kernel gets the value bit for bit, and an equal
        value that is another float object finds its wrapper again."""
        kernel = cute_store_constexpr_float
        payload = struct.unpack("!d", bytes.fromhex("7ff8000000000001"))[0]
        outs = []
        for value in (float("inf"), -float("nan"), payload):
            out = torch.zeros(1, dtype=torch.float64, device=DEVICE)
            default_cute_launcher(kernel, (1,), out, value, block=(32, 1, 1))
            self.assertEqual(struct.pack("!d", out.item()), struct.pack("!d", value))
            outs.append(out)
        wrappers = kernel._helion_cute_compiled_launchers
        self.assertEqual(len(wrappers), 3)
        # Another tensor, so that the launch is not one that was kept: the
        # compiled wrapper is looked up by its schema.
        out = torch.zeros(1, dtype=torch.float64, device=DEVICE)
        default_cute_launcher(kernel, (1,), out, -float("nan"), block=(32, 1, 1))
        self.assertEqual(
            struct.pack("!d", out.item()), struct.pack("!d", -float("nan"))
        )
        self.assertEqual(len(wrappers), 3)

    def test_cute_launcher_constexpr_float_cache_distinguishes_signed_zero(
        self,
    ) -> None:
        def cute_kernel(alpha: cutlass.Constexpr) -> None:
            pass

        created_schema_keys: list[tuple[tuple[object, ...], ...]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                return ("launched", args)

        def fake_create_wrapper(
            _cute_kernel: object,
            schema_key: tuple[tuple[object, ...], ...],
            _block: tuple[int, int, int],
            **_kwargs: object,
        ) -> str:
            created_schema_keys.append(schema_key)
            return f"jit-wrapper-{len(created_schema_keys)}"

        with (
            patch(
                "helion.runtime.cute.launcher._create_cute_wrapper",
                side_effect=fake_create_wrapper,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch("helion.runtime.cute.launcher._ensure_cute_dsl_arch_env"),
            patch(
                "helion.runtime.cute.compile_cache.compile_with_options",
                return_value=FakeCompiled(),
            ),
        ):
            positive = default_cute_launcher(cute_kernel, (1,), 0.0)
            negative = default_cute_launcher(cute_kernel, (1,), -0.0)

        self.assertEqual(len(created_schema_keys), 2)
        self.assertNotEqual(created_schema_keys[0], created_schema_keys[1])
        self.assertEqual(positive[0], "launched")
        self.assertEqual(positive[1][:3], (1, 1, 1))
        # Stream is appended fresh as the trailing launch arg.
        self.assertEqual(positive[1][-1], "stream")
        self.assertEqual(negative, positive)

    def test_cute_launcher_launch_arg_cache_misses_on_tensor_pointer_change(
        self,
    ) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        build_calls: list[int] = []
        launched_args: list[tuple[object, ...]] = []
        tensor = torch.empty(2, device=DEVICE)
        other_tensor = torch.empty(2, device=DEVICE)
        self.assertNotEqual(tensor.data_ptr(), other_tensor.data_ptr())

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                launched_args.append(args)
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append(cast("torch.Tensor", args[0]).data_ptr())
            return _launch_entry(
                (("tensor", "torch.float32", 1),), (f"ptr-{len(build_calls)}",)
            )

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
        ):
            first = default_cute_launcher(cute_kernel, (1,), tensor)
            second = default_cute_launcher(cute_kernel, (1,), tensor)
            third = default_cute_launcher(cute_kernel, (1,), other_tensor)

        self.assertEqual(build_calls, [tensor.data_ptr(), other_tensor.data_ptr()])
        self.assertEqual(
            launched_args,
            [("ptr-1", "stream"), ("ptr-1", "stream"), ("ptr-2", "stream")],
        )
        self.assertEqual(first, second)
        self.assertEqual(third, ("launched", ("ptr-2", "stream")))

    def test_cute_launcher_last_launch_guards_launch_parameters(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        build_calls: list[tuple[object, ...]] = []
        compiled_calls: list[tuple[tuple[int, int, int], str | None]] = []
        launched: list[tuple[int, tuple[object, ...]]] = []

        class FakeCompiled:
            def __init__(self, index: int) -> None:
                self.index = index

            def __call__(self, *args: object) -> tuple[int, tuple[object, ...]]:
                launched.append((self.index, args))
                return (self.index, args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append((*args, *grid))
            return _launch_entry((("scalar", "int"),), ("launch", *args, *grid))

        def fake_get(
            _cute_kernel: object,
            _schema_key: tuple[tuple[object, ...], ...],
            block: tuple[int, int, int],
            *,
            compile_options: str | None = None,
            arch_args: tuple[object, ...] | None = None,
        ) -> FakeCompiled:
            self.assertIsNotNone(arch_args)
            compiled_calls.append((block, compile_options))
            return FakeCompiled(len(compiled_calls))

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                side_effect=fake_get,
            ),
        ):
            first = default_cute_launcher(cute_kernel, (2,), 7, block=(32, 1, 1))
            second = default_cute_launcher(cute_kernel, (2,), 7, block=(32, 1, 1))
            options_miss = default_cute_launcher(
                cute_kernel,
                (2,),
                7,
                block=(32, 1, 1),
                cute_compile_options="--generate-line-info",
            )
            block_miss = default_cute_launcher(
                cute_kernel,
                (2,),
                7,
                block=(64, 1, 1),
                cute_compile_options="--generate-line-info",
            )
            grid_miss = default_cute_launcher(
                cute_kernel,
                (3,),
                7,
                block=(64, 1, 1),
                cute_compile_options="--generate-line-info",
            )

        self.assertEqual(first[0], 1)
        self.assertEqual(second[0], 1)
        self.assertEqual(options_miss[0], 2)
        self.assertEqual(block_miss[0], 3)
        self.assertEqual(grid_miss[0], 4)
        self.assertEqual(len(compiled_calls), 4)
        self.assertEqual(
            [entry[0] for entry in launched],
            [1, 1, 2, 3, 4],
        )
        self.assertEqual(
            build_calls,
            [
                (7, 2, 1, 1),
                (7, 3, 1, 1),
            ],
        )

    def test_cute_launcher_last_launch_guards_tensor_pointer_and_schema(
        self,
    ) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("CuTe launcher tensor guard test needs CUDA")
        cute_kernel = type("DummyCuteKernel", (), {})()
        tensor = torch.empty(4, device=DEVICE)
        same_storage_view = tensor.view_as(tensor)
        self.assertEqual(tensor.data_ptr(), same_storage_view.data_ptr())
        self.assertNotEqual(id(tensor), id(same_storage_view))
        build_calls: list[tuple[int, bool]] = []
        compiled_calls: list[int] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            build_calls.append(
                (
                    id(args[0]),
                    bool(
                        getattr(
                            _cute_kernel,
                            "_helion_cute_disable_bake_tensor_shapes",
                            False,
                        )
                    ),
                )
            )
            return _launch_entry(
                (("tensor", "torch.float32", 1),), (f"ptr-{len(build_calls)}",)
            )

        def fake_get(*_args: object, **_kwargs: object) -> FakeCompiled:
            compiled_calls.append(len(compiled_calls) + 1)
            return FakeCompiled()

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                side_effect=fake_get,
            ),
        ):
            first = default_cute_launcher(cute_kernel, (1,), tensor)
            second = default_cute_launcher(cute_kernel, (1,), tensor)
            view_hit = default_cute_launcher(cute_kernel, (1,), same_storage_view)
            cute_kernel._helion_cute_disable_bake_tensor_shapes = True
            schema_miss = default_cute_launcher(cute_kernel, (1,), same_storage_view)

        self.assertEqual(first, ("launched", ("ptr-1", "stream")))
        self.assertEqual(second, first)
        self.assertEqual(view_hit, first)
        self.assertEqual(schema_miss, ("launched", ("ptr-2", "stream")))
        self.assertEqual(
            build_calls,
            [
                (id(tensor), False),
                (id(same_storage_view), True),
            ],
        )
        self.assertEqual(len(compiled_calls), 2)

    def test_cute_launcher_last_launch_misses_on_same_tensor_metadata_mutation(
        self,
    ) -> None:
        if DEVICE.type != "cuda":
            self.skipTest("CuTe launcher tensor guard test needs CUDA")
        cute_kernel = type("DummyCuteKernel", (), {})()
        base = torch.empty(32, device=DEVICE)
        tensor = base.as_strided((4, 2), (2, 1), 0)
        tensor_id = id(tensor)
        build_calls: list[tuple[tuple[int, ...], tuple[int, ...], int, int]] = []

        class FakeCompiled:
            def __call__(self, *args: object) -> tuple[str, tuple[object, ...]]:
                return ("launched", args)

        def fake_build(
            _cute_kernel: object,
            args: tuple[object, ...],
            _grid: tuple[int, int, int],
            **_kwargs: object,
        ) -> cute_launcher._CuteLaunchArgCacheEntry:
            tensor_arg = cast("torch.Tensor", args[0])
            build_calls.append(
                (
                    tuple(int(size) for size in tensor_arg.shape),
                    tuple(int(stride) for stride in tensor_arg.stride()),
                    int(tensor_arg.storage_offset()),
                    int(tensor_arg.data_ptr()),
                )
            )
            return _launch_entry(
                (("tensor", "torch.float32", 2),), (f"ptr-{len(build_calls)}",)
            )

        with (
            patch(
                "helion.runtime.cute.launcher._build_cute_schema_and_args",
                side_effect=fake_build,
            ),
            patch(
                "helion.runtime.cute.launcher._cute_current_stream",
                return_value="stream",
            ),
            patch(
                "helion.runtime.cute.launcher._get_compiled_cute_launcher",
                return_value=FakeCompiled(),
            ),
        ):
            first = default_cute_launcher(cute_kernel, (1,), tensor)
            second = default_cute_launcher(cute_kernel, (1,), tensor)
            tensor.as_strided_((4, 2), (1, 4), 0)
            stride_miss = default_cute_launcher(cute_kernel, (1,), tensor)
            tensor.as_strided_((4, 2), (2, 1), 1)
            offset_miss = default_cute_launcher(cute_kernel, (1,), tensor)

        self.assertEqual(id(tensor), tensor_id)
        self.assertEqual(first, second)
        self.assertEqual(stride_miss, ("launched", ("ptr-2", "stream")))
        self.assertEqual(offset_miss, ("launched", ("ptr-3", "stream")))
        self.assertEqual(
            [(shape, stride, offset) for shape, stride, offset, _ in build_calls],
            [
                ((4, 2), (2, 1), 0),
                ((4, 2), (1, 4), 0),
                ((4, 2), (2, 1), 1),
            ],
        )
        self.assertEqual(build_calls[0][3], build_calls[1][3])
        self.assertNotEqual(build_calls[1][3], build_calls[2][3])

    def test_grouped_scheduler_mode_requires_complete_runtime_state(self) -> None:
        launcher = importlib.import_module("helion.runtime.cute.launcher")
        direct_plan = {
            "scheduler_mode": Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT.value,
            "orientation": "nm",
            "runtime_tile_records_arg": "runtime_tile_records",
        }
        self.assertIs(
            launcher._tcgen05_grouped_scheduler_mode(direct_plan),
            Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT,
        )
        self.assertIs(
            launcher._tcgen05_grouped_scheduler_mode(
                {
                    **direct_plan,
                    "scheduler_mode": Tcgen05GroupedSchedulerMode.RUNTIME_CLC.value,
                    "fixed_tensormaps": True,
                }
            ),
            Tcgen05GroupedSchedulerMode.RUNTIME_CLC,
        )
        self.assertIs(
            launcher._tcgen05_grouped_scheduler_mode({}),
            Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH,
        )

        invalid_plans = (
            ({"scheduler_mode": "invalid"}, "must be one of"),
            (
                {"scheduler_mode": (Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT.value)},
                "matching tile-table",
            ),
            (
                {
                    **direct_plan,
                    "scheduler_mode": (
                        Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH.value
                    ),
                },
                "matching tile-table",
            ),
            ({**direct_plan, "orientation": "mn"}, "requires N,M orientation"),
            (
                {
                    **direct_plan,
                    "scheduler_mode": Tcgen05GroupedSchedulerMode.RUNTIME_CLC.value,
                },
                "requires fixed full-allocation TensorMaps",
            ),
        )
        for invalid_plan, message in invalid_plans:
            with (
                self.subTest(plan=invalid_plan),
                self.assertRaisesRegex(BackendUnsupported, message),
            ):
                launcher._tcgen05_grouped_scheduler_mode(invalid_plan)

        self.assertIs(
            launcher._tcgen05_grouped_scheduler_mode({}),
            Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH,
        )

    def test_kernel_late_cute_specialization_rekeys_bound_kernel(self) -> None:
        identity = _runtime_identity_kernel()
        x = torch.empty(1)
        layout = torch.zeros(128, dtype=torch.int64)
        args = (x, layout)
        bound = identity.bind(args)
        signature = identity._base_specialization_key(args)
        plan: dict[str, object] = {
            "kind": "tcgen05_grouped_static_persistent",
            "layout_bind_idx": 1,
            "group_count": 1,
            "bm": 128,
        }
        kernel_mod = importlib.import_module("helion._compiler.cute.runtime_hooks")
        tail_mod = importlib.import_module("helion._compiler.cute.grouped_static_tail")
        self.assertEqual(tail_mod.tail_descriptors([plan]), ())
        plan.update(
            grouped_static_has_m_tail=True,
            grouped_static_has_n_tail=False,
        )
        cute_env_state(bound.env).resolved_wrapper_plans = [plan]
        self.assertEqual(bound._base_spec_key, signature)
        with bound.env, bound._runtime_arg_values_for_codegen():
            self.assertEqual(
                bound.env.runtime_arg_values_by_name,
                {"x": x, "layout": layout},
            )
            kernel_mod.register_grouped_static_tail_specializations(bound)

        key0 = identity._fast_dispatch_key(args)
        self.assertIs(identity.bind(args), bound)
        layout[64:] = -1
        key1 = identity._fast_dispatch_key(args)

        self.assertNotEqual(key0, key1)
        self.assertIsNot(identity.bind(args), bound)

    def test_isolated_bound_does_not_publish_cute_specializations(self) -> None:
        identity = _runtime_identity_kernel()
        args = (torch.empty(1), torch.zeros(128, dtype=torch.int64))
        bound = identity._bind_isolated(args)
        kernel_mod = importlib.import_module("helion._compiler.cute.runtime_hooks")
        tail_mod = importlib.import_module("helion._compiler.cute.grouped_static_tail")

        with (
            patch.object(
                tail_mod,
                "tail_descriptors",
                return_value=(("cute_grouped_static_tail", 1, 1, 128, None, None),),
            ),
            patch.object(
                identity,
                "_extend_bound_kernel_specializations",
                side_effect=AssertionError("isolated bind published specialization"),
            ),
        ):
            kernel_mod.register_grouped_static_tail_specializations(bound)

        self.assertFalse(identity._cute_grouped_static_tail_extra_descriptors)

    def test_concurrent_cute_specialization_registration_deduplicates(self) -> None:
        identity = _runtime_identity_kernel()
        args = (torch.empty(1), torch.zeros(128, dtype=torch.int64))
        bound = identity.bind(args)
        original_schema = tuple(identity._specialize_extra[bound._base_spec_key])
        descriptor = ("cute_grouped_static_tail", 1, 1, 128, None, None)
        extractor_entered = threading.Event()
        release_extractor = threading.Event()

        class TrackedRLock:
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self._state_lock = threading.Lock()
                self._owner: int | None = None
                self._depth = 0
                self.contended = threading.Event()

            def __enter__(self) -> Self:
                thread_id = threading.get_ident()
                with self._state_lock:
                    if self._owner is not None and self._owner != thread_id:
                        self.contended.set()
                self._lock.acquire()
                with self._state_lock:
                    if self._owner == thread_id:
                        self._depth += 1
                    else:
                        self._owner = thread_id
                        self._depth = 1
                return self

            def __exit__(self, *args: object) -> None:
                with self._state_lock:
                    self._depth -= 1
                    if self._depth == 0:
                        self._owner = None
                self._lock.release()

        tracked_lock = TrackedRLock()
        extractor_calls = 0
        extractor_calls_lock = threading.Lock()

        def blocking_extractor(_args: object) -> Hashable:
            nonlocal extractor_calls
            with extractor_calls_lock:
                extractor_calls += 1
                first_call = extractor_calls == 1
            if first_call:
                extractor_entered.set()
                self.assertTrue(release_extractor.wait(5))
            return (1,)

        kernel_mod = importlib.import_module("helion._compiler.cute.runtime_hooks")
        tail_mod = importlib.import_module("helion._compiler.cute.grouped_static_tail")
        with (
            patch.object(identity, "_bind_lock", tracked_lock),
            patch.object(
                tail_mod,
                "tail_descriptors",
                return_value=(descriptor,),
            ),
            patch.object(
                tail_mod,
                "make_tail_extractor",
                return_value=blocking_extractor,
            ),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(
                kernel_mod.register_grouped_static_tail_specializations, bound
            )
            self.assertTrue(extractor_entered.wait(5))
            second = pool.submit(
                kernel_mod.register_grouped_static_tail_specializations, bound
            )
            try:
                self.assertTrue(tracked_lock.contended.wait(5))
            finally:
                release_extractor.set()
            first.result(timeout=5)
            second.result(timeout=5)

        signature = bound._base_spec_key
        self.assertEqual(
            tuple(identity._specialize_extra[signature]),
            (*original_schema, blocking_extractor),
        )
        self.assertEqual(
            identity._cute_grouped_static_tail_extra_descriptors[signature],
            {descriptor},
        )

    def test_kernel_growing_late_specialization_evicts_all_stale_keys(self) -> None:
        identity = _runtime_identity_kernel()
        x = torch.empty(1)
        layout_a = torch.tensor([0, 0], dtype=torch.int64)
        args_a = (x, layout_a)
        signature = identity._base_specialization_key(args_a)
        bound_a = identity.bind(args_a)
        original_results = tuple(
            extractor(args_a) for extractor in identity._specialize_extra[signature]
        )

        def first(values: Sequence[object]) -> Hashable:
            return int(cast("torch.Tensor", values[1])[0].item())

        def last(values: Sequence[object]) -> Hashable:
            return int(cast("torch.Tensor", values[1])[-1].item())

        identity._extend_bound_kernel_specializations(
            bound_a, signature, [first], args_a
        )
        args_b = (x, torch.tensor([1, 1], dtype=torch.int64))
        bound_b = identity.bind(args_b)
        self.assertIsNot(bound_b, bound_a)
        identity._dispatch_cache.update(old_a=bound_a, old_b=bound_b)

        identity._extend_bound_kernel_specializations(
            bound_a, signature, [last], args_a
        )

        signature_entries = [
            (key, cached_bound)
            for key, cached_bound in identity._bound_kernels.items()
            if key.specialization_key == signature
        ]
        self.assertEqual(len(signature_entries), 1)
        self.assertEqual(
            signature_entries[0][0].extra_results, (*original_results, 0, 0)
        )
        self.assertIs(signature_entries[0][1], bound_a)
        self.assertEqual(identity._dispatch_cache, {})

    def test_bound_kernel_runtime_args_are_scoped_to_codegen(self) -> None:
        @helion.kernel()
        def identity(
            x: torch.Tensor, layout: torch.Tensor, n_sizes: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.numel()):
                out[tile] = x[tile]
            return out

        x = torch.empty(16, device=DEVICE)
        layout = torch.tensor([0], device=DEVICE, dtype=torch.int64)
        n_sizes = torch.tensor([128], device=DEVICE, dtype=torch.int64)
        bound = identity.bind((x, layout, n_sizes))
        layout_ref = weakref.ref(layout)

        self.assertEqual(bound.env.runtime_arg_values_by_name, {})
        with bound._runtime_arg_values_for_codegen():
            self.assertEqual(
                bound.env.runtime_arg_values_by_name,
                {"x": x, "layout": layout, "n_sizes": n_sizes},
            )
        self.assertEqual(bound.env.runtime_arg_values_by_name, {})

        del layout
        gc.collect()
        self.assertIsNone(layout_ref())

    def test_bound_kernel_codegen_uses_stable_bind_and_current_call_args(self) -> None:
        identity = _runtime_identity_kernel()
        x = torch.empty(1)
        layout_a = torch.zeros(1, dtype=torch.int64)
        layout_b = torch.ones(1, dtype=torch.int64)
        bound = identity.bind((x, layout_a))
        self.assertIs(identity.bind((x, layout_b)), bound)
        delayed_codegen_layouts: list[torch.Tensor] = []

        def fake_generate_ast(*_args: object, **_kwargs: object) -> ast.Module:
            delayed_codegen_layouts.append(_runtime_layout(bound))
            return ast.parse("pass")

        with patch("helion.runtime.kernel.generate_ast", side_effect=fake_generate_ast):
            bound.to_code(helion.Config(block_sizes=[1]))

        self.assertEqual(delayed_codegen_layouts, [layout_a])
        call_codegen_layouts: list[torch.Tensor] = []

        def fake_ensure(_args: tuple[object, ...]) -> None:
            with bound._runtime_arg_values_for_codegen():
                call_codegen_layouts.append(_runtime_layout(bound))
            bound._run = lambda _x, layout: layout

        with patch.object(bound, "ensure_config_exists", side_effect=fake_ensure):
            result = bound(x, layout_b)

        self.assertEqual(call_codegen_layouts, [layout_b])
        self.assertIs(result, layout_b)

    def test_concurrent_first_compile_uses_each_calls_runtime_args(self) -> None:
        identity = _runtime_identity_kernel()
        x = torch.empty(1)
        layouts = {
            "a": torch.zeros(1, dtype=torch.int64),
            "b": torch.ones(1, dtype=torch.int64),
        }
        bind_lock = identity._bind_lock
        both_binds_waiting = threading.Event()
        bind_attempts: list[None] = []

        class TrackingBindLock:
            def __enter__(self) -> None:
                bind_attempts.append(None)
                if len(bind_attempts) == 2:
                    both_binds_waiting.set()
                bind_lock.acquire()

            def __exit__(self, *_args: object) -> None:
                bind_lock.release()

        identity._bind_lock = TrackingBindLock()
        with ThreadPoolExecutor(max_workers=2) as executor:
            bind_lock.acquire()
            try:
                bound_a = executor.submit(identity.bind, (x, layouts["a"]))
                bound_b = executor.submit(identity.bind, (x, layouts["b"]))
                self.assertTrue(both_binds_waiting.wait(timeout=5))
            finally:
                bind_lock.release()
            bound = bound_a.result(timeout=5)
            self.assertIs(bound_b.result(timeout=5), bound)
        identity._bind_lock = bind_lock

        first_compile_entered = threading.Event()
        second_compile_waiting = threading.Event()
        release_first_compile = threading.Event()
        seen_layouts: list[torch.Tensor] = []
        compile_lock = bound._first_compile_lock

        class TrackingCompileLock:
            def __enter__(self) -> None:
                if first_compile_entered.is_set():
                    second_compile_waiting.set()
                compile_lock.acquire()

            def __exit__(self, *_args: object) -> None:
                compile_lock.release()

        bound._first_compile_lock = cast("Any", TrackingCompileLock())

        def layout_value(values: tuple[object, ...]) -> int:
            return int(cast("torch.Tensor", values[1]).item())

        def fake_ensure(current_bound: Any, call_args: tuple[object, ...]) -> None:
            with current_bound._runtime_arg_values_for_codegen():
                seen_layouts.append(_runtime_layout(current_bound))
            if current_bound is bound:
                first_compile_entered.set()
                self.assertTrue(release_first_compile.wait(timeout=5))
                identity._extend_bound_kernel_specializations(
                    current_bound,
                    current_bound._base_spec_key,
                    [layout_value],
                    call_args,
                )
            current_bound._run = lambda _x, layout: layout

        with (
            patch(
                "helion.runtime.kernel.BoundKernel.ensure_config_exists",
                new=fake_ensure,
            ),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            future_a = executor.submit(identity, x, layouts["a"])
            self.assertTrue(first_compile_entered.wait(timeout=5))
            future_b = executor.submit(identity, x, layouts["b"])
            try:
                self.assertTrue(second_compile_waiting.wait(timeout=5))
            finally:
                release_first_compile.set()
            output_a = future_a.result(timeout=5)
            output_b = future_b.result(timeout=5)

        self.assertEqual(seen_layouts, [layouts["a"], layouts["b"]])
        self.assertIs(output_a, layouts["a"])
        self.assertIs(output_b, layouts["b"])
        rebound_b = identity.bind((x, layouts["b"]))
        self.assertIsNot(rebound_b, bound)
        fast_key_b = identity._fast_dispatch_key((x, layouts["b"]))
        self.assertIsNotNone(fast_key_b)
        assert fast_key_b is not None
        self.assertIs(identity._dispatch_cache[fast_key_b], rebound_b)

        def stale_run(*_args: object) -> torch.Tensor:
            raise AssertionError("fast dispatch used the pre-specialization kernel")

        bound._run = stale_run
        self.assertIs(identity(x, layouts["b"]), layouts["b"])

    def test_compile_cache_lookup_normalizes_config_copy(self) -> None:
        identity = _runtime_identity_kernel()
        bound = identity.bind((torch.empty(16), torch.empty(1)))
        config = helion.Config(block_sizes=[16])
        normalized = bound._normalized_config_copy(config)
        self.assertNotEqual(config, normalized)
        compiled = cast("Any", lambda x: x)
        bound._compile_cache[normalized] = compiled

        self.assertIs(bound.compile_config(config), compiled)
        self.assertEqual(config, helion.Config(block_sizes=[16]))

    def test_bound_kernel_ignores_non_tensor_runtime_args(self) -> None:
        @dataclass(frozen=True)
        class RuntimeMetadata:
            layout: torch.Tensor
            label: str

        @helion.kernel()
        def identity(x: torch.Tensor, metadata: RuntimeMetadata) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.numel()):
                out[tile] = x[tile]
            return out

        x = torch.empty(16, device=DEVICE)
        layout = torch.tensor([0], device=DEVICE, dtype=torch.int64)
        metadata = RuntimeMetadata(layout=layout, label="grouped-layout")
        metadata_ref = weakref.ref(metadata)
        layout_ref = weakref.ref(layout)
        bound = identity.bind((x, metadata))

        with bound._runtime_arg_values_for_codegen():
            self.assertEqual(bound.env.runtime_arg_values_by_name, {"x": x})

        del metadata, layout
        gc.collect()
        self.assertIsNone(metadata_ref())
        self.assertIsNone(layout_ref())

    def test_cute_launcher_tensor_shape_baking(self) -> None:
        tensor = torch.empty((2, 128, 64), device=DEVICE, dtype=torch.float16)
        full_tcgen05_plan = {
            "kind": "tcgen05_ab_tma",
            "orientation": "mn",
            "m_size": 128,
            "n_size": 128,
            "k_total_size": 64,
            "bm": 128,
            "bn": 128,
            "bk": 64,
        }
        cases = (
            ({"kind": "helion_small_biased_attention"}, False, True),
            (full_tcgen05_plan, False, True),
            ({**full_tcgen05_plan, "n_size": 136}, False, False),
            (
                {**full_tcgen05_plan, "n_size": 136, "tma_clipped_edges": True},
                False,
                True,
            ),
            (
                {
                    **full_tcgen05_plan,
                    "n_size": 136,
                    "m_size": 0,
                    "tma_clipped_edges": True,
                },
                False,
                False,
            ),
            (
                {
                    **full_tcgen05_plan,
                    "orientation": "nm",
                    "m_size": 192,
                    "n_size": 4096,
                    "bm": 128,
                    "bn": 32,
                },
                False,
                True,
            ),
            (
                {
                    **full_tcgen05_plan,
                    "orientation": "nm",
                    "m_size": 128,
                    "n_size": 160,
                    "bm": 128,
                    "bn": 32,
                },
                False,
                False,
            ),
            # A row-union plan records its extents in MMA order (no N,M swap).
            (
                {
                    **full_tcgen05_plan,
                    "orientation": "nm",
                    "row_union_schedule": "nm_m256_n80_k64",
                    "m_size": 512,
                    "n_size": 2560,
                    "bm": 256,
                    "bn": 80,
                },
                False,
                True,
            ),
            (
                {
                    **full_tcgen05_plan,
                    "orientation": "nm",
                    "row_union_schedule": "nm_m256_n80_k64",
                    "m_size": 512,
                    "n_size": 2500,
                    "bm": 256,
                    "bn": 80,
                },
                False,
                False,
            ),
            ({"kind": "helion_flash"}, False, False),
            (full_tcgen05_plan, True, False),
        )
        for plan, disable_bake, expected_baked in cases:
            with self.subTest(plan=plan, disable_bake=disable_bake):
                kernel = _cute_kernel_for_plan(plan)
                kernel._helion_cute_disable_bake_tensor_shapes = disable_bake
                launch = cute_launcher._build_cute_schema_and_args(
                    kernel, (tensor,), (128, 2, 1)
                )
                if expected_baked:
                    self.assertEqual(
                        launch.schema,
                        (
                            (
                                "tensor",
                                "torch.float16",
                                3,
                                (2, 128, 64),
                                (8192, 64, 1),
                            ),
                        ),
                    )
                    self.assertEqual(len(launch.launch_args), 4)
                else:
                    self.assertEqual(launch.schema, (("tensor", "torch.float16", 3),))
                    self.assertEqual(len(launch.launch_args), 10)

    def test_cute_cluster_shape_from_wrapper_plans(self) -> None:
        self.assertIsNone(launch_descriptor.cluster_shape_from_wrapper_plans([]))
        self.assertIsNone(
            launch_descriptor.cluster_shape_from_wrapper_plans(
                [{"kind": "tcgen05_ab_tma", "cluster_m": 1, "cluster_n": 1}]
            )
        )
        self.assertEqual(
            launch_descriptor.cluster_shape_from_wrapper_plans(
                [
                    {
                        "kind": "tcgen05_ab_tma",
                        "cluster_m": 2,
                        "cluster_n": 1,
                    }
                ]
            ),
            (2, 1, 1),
        )

    def test_cute_cluster_shape_prefers_explicit_kernel_metadata(self) -> None:
        cute_kernel = type("DummyCuteKernel", (), {})()
        cute_kernel._helion_cute_cluster_shape = (2, 1, 1)
        self.assertEqual(
            launch_descriptor.cluster_shape(
                cute_kernel,
                [{"kind": "tcgen05_ab_tma", "cluster_m": 1, "cluster_n": 1}],
            ),
            (2, 1, 1),
        )

    def test_addmm_direct_full_k_tile_static_shapes_falls_back_correctly(self) -> None:
        args = (
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 4, device=DEVICE, dtype=torch.float32),
        )
        old_static_shapes = cute_matmul_addmm_direct.settings.static_shapes
        cute_matmul_addmm_direct.settings.static_shapes = True
        cute_matmul_addmm_direct.reset()
        try:
            code, out = code_and_output(
                cute_matmul_addmm_direct,
                args,
                block_sizes=[1, 1, 4],
                num_threads=[1, 1, 4],
            )
        finally:
            cute_matmul_addmm_direct.settings.static_shapes = old_static_shapes
            cute_matmul_addmm_direct.reset()
        x, y, bias = args
        expected = torch.addmm(bias, x, y)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        self.assertIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_direct_threaded_k_uses_fp32_accumulation(self) -> None:
        torch.manual_seed(0)
        args = (
            torch.randn(4, 256, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(256, 4, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_direct,
            args,
            block_sizes=[1, 1, 256],
            num_threads=[1, 1, 16],
        )
        expected = torch.matmul(*args)
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
        self.assertIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_matmul_dot(self) -> None:
        args = (
            torch.randn(64, 64, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 64, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(
            cute_matmul_dot,
            args,
            block_sizes=[4, 4, 16],
            num_threads=[4, 4, 1],
        )
        torch.testing.assert_close(out, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_dot_direct_full_k_tile_falls_back_correctly(self) -> None:
        args = (
            torch.randn(4, 4, device=DEVICE, dtype=HALF_DTYPE),
            torch.randn(4, 4, device=DEVICE, dtype=HALF_DTYPE),
        )
        code, out = code_and_output(
            cute_matmul_dot_direct,
            args,
            block_sizes=[1, 1, 4],
            num_threads=[1, 1, 4],
        )
        expected = torch.mm(args[0], args[1], out_dtype=torch.float16)
        torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)
        self.assertIn("cute.arch.warp_reduction_sum", code)
        self.assertNotIn("cute.gemm", code)

    def test_strided_threaded_reduction_uses_warp_per_row(self) -> None:
        """With ``block_sizes=[32, 32]`` and the default
        ``num_threads=[32, 32]`` the warp-per-row plan (P15) swaps the
        thread-axis assignment so each warp owns one M-row.  The
        ``acc.sum(-1)`` then lowers to a per-warp reduction (each warp
        sums its row across the 32 lanes) instead of routing through
        the cross-warp ``_cute_grouped_reduce_shared_two_stage`` SMEM
        path.  The launch dim stays ``(32, 32, 1)`` (N on axis 0, M on
        axis 1) so the joint thread count still fits the budget.
        """
        args = (
            torch.randn(512, 512, device=DEVICE, dtype=torch.float32),
            torch.tensor([200], device=DEVICE, dtype=torch.int64),
        )
        code, out = code_and_output(cute_dynamic_row_sum, args, block_sizes=[32, 32])
        x, end = args
        expected = x[:, : end.item()].sum(dim=1)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        self.assertIn("block=(32, 32, 1)", code)
        # Each warp reduces its own row via ``_cute_grouped_reduce_warp``
        # with ``group_span=32``; no shared-memory two-stage reduce.
        self.assertIn("_cute_grouped_reduce_warp", code)
        self.assertIn("group_span=32", code)
        self.assertNotIn("_cute_grouped_reduce_shared_two_stage", code)

    def test_branch_free_arange_reuses_reduction_thread_axis(self) -> None:
        """A free ``hl.arange`` in a grid branch must reuse the thread axis a
        reduction claimed in a mutually-exclusive sibling branch, not claim a
        fresh one.

        Branches ``pid==0`` / ``pid==1`` reduce over a free ``hl.arange`` (their
        lane dim binds to reduction thread axis 0); the branch-only ``pid==2``
        uses a free ``hl.arange`` with no reduction. Because the three branches
        are mutually exclusive, ``pid==2`` can reuse axis 0. If it instead grabs
        a second thread axis, the launch block becomes 2D (e.g. ``(64, 16, 1)``)
        and the 16 extra lanes re-run ``pid==1``'s single-axis shared-memory
        reduction redundantly, racing on the same SMEM slots and producing
        intermittently wrong output (uninitialized memory leaks through on the
        first launch). Assert the deterministic codegen decision -- a 1-D launch
        block and the ``pid==2`` store indexing thread axis 0 -- which catches the
        race at compile time without depending on the timing-sensitive failure.
        """
        t = 4
        a = torch.randn(t, 8, 32, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(t, 8, 64, device=DEVICE, dtype=torch.bfloat16)
        c = torch.randn(t, 12, 16, device=DEVICE, dtype=torch.bfloat16)
        code, (out_a, out_b, out_c) = code_and_output(
            cute_branch_free_arange_reduction, (a, b, c)
        )

        # Correctness: every output row must be written (a dropped/raced store
        # leaves uninitialized memory that diverges from the reference).
        a_ref = a.float()
        a_scale = torch.rsqrt(
            torch.sum(a_ref * a_ref, dim=-1, keepdim=True) / 32 + 1e-6
        )
        b_ref = b.float()
        b_scale = torch.amax(torch.abs(b_ref), dim=-1, keepdim=True)
        torch.testing.assert_close(out_a, a_ref * a_scale, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(out_b, b_ref / b_scale, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(out_c, c.float() + 1.0, rtol=1e-2, atol=1e-2)

        # Deterministic codegen guard: the branch-only free arange reused the
        # reduction's thread axis, so the launch block stays 1-D and every store
        # indexes thread axis 0. A regression re-introduces a second thread axis
        # (a 2-D ``block=(.., N, 1)`` with ``N > 1``) and a ``thread_idx()[1]``
        # store index.
        import re as _re

        block_match = _re.search(r"block=\((\d+),\s*(\d+),\s*(\d+)\)", code)
        self.assertIsNotNone(block_match, f"no launch block found in:\n{code}")
        assert block_match is not None
        bx, by, bz = (int(g) for g in block_match.groups())
        self.assertEqual(
            (by, bz),
            (1, 1),
            f"expected a 1-D launch block (free arange reused reduction axis 0) "
            f"but got block=({bx}, {by}, {bz}); the branch-only arange claimed a "
            f"spurious second thread axis, racing the single-axis reduction",
        )
        store_lines = "\n".join(line for line in code.splitlines() if ".store(" in line)
        self.assertNotIn(
            "thread_idx()[1]",
            store_lines,
            "a store indexes thread axis 1; the branch-only free arange must "
            "reuse the reduction's axis 0 in mutually-exclusive branches",
        )

        # Lane-bound guard: the launch block is sized to the widest branch
        # (pid==1, db=64), so the narrower branches must mask their surplus
        # thread lanes to their own dim size. Without this, pid==0's reduction
        # store (da=32) and pid==2's free-arange store (dc=16) run lanes 32..63 /
        # 16..63 out of bounds, corrupting the sibling pid==1 reduction's output.
        self.assertIn(
            "cute.arch.thread_idx()[0]) < 32",
            code,
            "pid==0's per-lane access (reduction dim da=32) is not bounded to its "
            "lane extent on the shared 64-wide axis -- lanes 32..63 go OOB",
        )
        self.assertIn(
            "cute.arch.thread_idx()[0]) < 16",
            code,
            "pid==2's per-lane free-arange access (dc=16) is not bounded to its "
            "lane extent on the shared 64-wide axis -- lanes 16..63 go OOB",
        )

    def test_branch_noncanonical_free_arange_lane_bound(self) -> None:
        """A non-canonical free ``hl.arange`` (non-zero start / non-unit step)
        that reuses a wider sibling's thread axis must still mask its surplus
        lanes to its own length.

        ``pid==0`` reduces over a 64-wide free arange (claims thread axis 0);
        ``pid==1`` uses ``hl.arange(8, 24)`` -- length 16, start 8 -- which reuses
        axis 0 (the branches are mutually exclusive). The launch block is sized to
        the wider branch (64), so ``pid==1``'s lanes 16..63 are surplus and must be
        masked. The bound is on the arange's *lane position* (``thread_idx()[axis]
        < length``), independent of the start offset -- ``< 16``, not the dim size
        (32) and not the addressed value range (8..23). The earlier canonical-only
        masking emitted no bound here, so those surplus lanes went out of bounds.
        """
        t = 4
        a = torch.randn(t, 8, 32, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(t, 8, 64, device=DEVICE, dtype=torch.bfloat16)
        code, (out_a, out_b) = code_and_output(
            cute_branch_noncanonical_free_arange, (a, b)
        )

        # Correctness: the written slice (positions 8..23) matches the reference,
        # and the sibling reduction output is intact (surplus lanes did not race).
        torch.testing.assert_close(
            out_a[:, :, 8:24], a.float()[:, :, 8:24] + 1.0, rtol=1e-2, atol=1e-2
        )
        b_ref = b.float()
        b_scale = torch.amax(torch.abs(b_ref), dim=-1, keepdim=True)
        torch.testing.assert_close(out_b, b_ref / b_scale, rtol=1e-2, atol=1e-2)

        # The branch reused axis 0, so the launch block stays 1-D.
        import re as _re

        block_match = _re.search(r"block=\((\d+),\s*(\d+),\s*(\d+)\)", code)
        self.assertIsNotNone(block_match, f"no launch block found in:\n{code}")
        assert block_match is not None
        bx, by, bz = (int(g) for g in block_match.groups())
        self.assertEqual((by, bz), (1, 1), f"expected 1-D block, got {(bx, by, bz)}")

        # The non-canonical arange's surplus lanes are bounded to its length (16),
        # NOT the dim size (32). Without the generalized bound (canonical-only),
        # this access emitted no lane mask and lanes 16..63 went out of bounds.
        self.assertIn(
            "cute.arch.thread_idx()[0]) < 16",
            code,
            "pid==1's non-canonical free arange (hl.arange(8, 24), length 16) is "
            "not bounded to its lane extent on the shared 64-wide axis",
        )
        self.assertNotIn(
            "cute.arch.thread_idx()[0]) < 32",
            code,
            "the non-canonical arange must be bounded by its length (16), not the "
            "dim size (32)",
        )

    def test_branch_reductions_of_different_widths_share_the_launch(self) -> None:
        """Reductions in mutually exclusive pid branches share thread axis 0
        and the launch takes the wider one, so the narrower reduction runs
        surplus lanes.  They read past its row, reduced among themselves and
        raced the row's result (a scalar store written by every lane), and a
        row-wide store wrote past the row.  The narrower reduction now spans
        the launch: its surplus lanes are masked to the identity and combined
        with the rest.
        """
        for (da, db), block_sizes in [
            ((32, 64), [1, 1]),
            ((32, 64), [4, 4]),
            ((64, 32), [1, 1]),
            ((16, 128), [1, 1]),
        ]:
            a = torch.randn(16, da, device=DEVICE)
            b = torch.randn(16, db, device=DEVICE)
            code, (row_sums, row_maxes) = code_and_output(
                cute_branch_row_sum_and_max, (a, b), block_sizes=block_sizes
            )
            msg = f"da={da} db={db} block_sizes={block_sizes}"
            torch.testing.assert_close(
                row_sums, a.sum(-1), rtol=1e-4, atol=1e-4, msg=msg
            )
            torch.testing.assert_close(row_maxes, b.amax(-1), rtol=0, atol=0, msg=msg)
            width = max(da, db)
            self.assertEqual(code.count(f"group_span={width},"), 2, msg)
        # Keep row sums away from zero so allowed fp32 reduction rounding
        # does not amplify a / a.sum(-1, keepdim=True) past the 1e-4 tolerances.
        a = torch.randn(16, 32, device=DEVICE) + 2.0
        b = torch.randn(16, 64, device=DEVICE) + 3.0
        code, (normalized, centered) = code_and_output(
            cute_branch_row_normalize_and_center, (a, b), block_sizes=[1, 1]
        )
        torch.testing.assert_close(
            normalized, a / a.sum(-1, keepdim=True), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            centered, b - b.amax(-1, keepdim=True), rtol=0, atol=0
        )

    def test_branch_reduction_beside_wider_free_arange(self) -> None:
        """A sibling branch's free ``hl.arange`` claims its thread axis only
        during codegen, after the reduction was emitted for its own lanes.
        Reusing a narrower reduction's axis would run surplus reduction lanes,
        so the arange takes its own axis, whichever branch comes first.
        """
        for kernel in (
            cute_branch_row_sum_and_doubled,
            cute_branch_doubled_and_row_sum,
        ):
            for da, db in [(32, 64), (64, 32)]:
                a = torch.randn(16, da, device=DEVICE)
                b = torch.randn(16, db, device=DEVICE)
                _code, (row_sums, doubled) = code_and_output(
                    kernel, (a, b), block_sizes=[1, 1]
                )
                msg = f"{kernel.name} da={da} db={db}"
                torch.testing.assert_close(
                    row_sums, a.sum(-1), rtol=1e-4, atol=1e-4, msg=msg
                )
                torch.testing.assert_close(doubled, b * 2.0, msg=msg)

    def test_branch_argmax_is_not_widened_past_a_warp(self) -> None:
        """argmax/argmin combine within one warp, so a narrower argmax beside
        a sibling reduction wider than a warp is refused rather than widened.
        """
        a = torch.randn(16, 64, device=DEVICE)
        b = torch.randn(16, 16, device=DEVICE)
        with self.assertRaisesRegex(BackendUnsupported, "surplus lanes"):
            code_and_output(cute_branch_row_sum_and_argmax, (a, b), block_sizes=[1, 1])
        # Within a warp the narrower sum widens to the argmax's lanes.
        a = torch.randn(16, 16, device=DEVICE)
        b = torch.randn(16, 32, device=DEVICE)
        _code, (row_sums, argmaxes) = code_and_output(
            cute_branch_row_sum_and_argmax, (a, b), block_sizes=[1, 1]
        )
        torch.testing.assert_close(row_sums, a.sum(-1), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(argmaxes, b.argmax(-1))

    def test_branch_reduction_lane_loops_move_into_their_branches(self) -> None:
        """At the default config each branch's reduction walks its row with a
        lane loop, and those loops wrapped the whole grid body: a branch's
        reduction also sat in the other branch's lane loop and was refused,
        and a branch's own lane loop held the guard above the tile loop the
        serial-loop interchange must see.  Each lane loop now runs inside only
        the branches that read it.
        """
        for (da, db), block_sizes in [
            ((32, 64), None),
            ((64, 32), None),
            ((32, 32), None),
            ((33, 65), None),
            ((32, 64), [2, 8]),
        ]:
            a = torch.randn(16, da, device=DEVICE)
            b = torch.randn(16, db, device=DEVICE)
            kwargs = {} if block_sizes is None else {"block_sizes": block_sizes}
            code, (row_sums, row_maxes) = code_and_output(
                cute_branch_row_sum_and_max, (a, b), **kwargs
            )
            msg = f"da={da} db={db} block_sizes={block_sizes}"
            self.assertIn("for synthetic_lane_", code, msg)
            torch.testing.assert_close(
                row_sums, a.sum(-1), rtol=1e-4, atol=1e-4, msg=msg
            )
            torch.testing.assert_close(row_maxes, b.amax(-1), rtol=0, atol=0, msg=msg)
        for da, db in [(32, 64), (32, 32)]:
            # Keep row sums away from zero so allowed fp32 reduction rounding
            # does not amplify a / a.sum(-1, keepdim=True) past the 1e-4 tolerances.
            a = torch.randn(16, da, device=DEVICE) + 2.0
            b = torch.randn(16, db, device=DEVICE)
            c = torch.randn(16, da + db, device=DEVICE)
            _code, (row_sums, row_maxes, row_mins) = code_and_output(
                cute_branch_row_sum_max_and_min, (a, b, c)
            )
            msg = f"da={da} db={db}"
            torch.testing.assert_close(
                row_sums, a.sum(-1), rtol=1e-4, atol=1e-4, msg=msg
            )
            torch.testing.assert_close(row_maxes, b.amax(-1), rtol=0, atol=0, msg=msg)
            torch.testing.assert_close(row_mins, c.amin(-1), rtol=0, atol=0, msg=msg)
            _code, (normalized, centered) = code_and_output(
                cute_branch_row_normalize_and_center, (a, b)
            )
            torch.testing.assert_close(
                normalized, a / a.sum(-1, keepdim=True), rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                centered, b - b.amax(-1, keepdim=True), rtol=0, atol=0
            )

    def test_branch_atomic_keeps_its_lane_loop(self) -> None:
        """An atomic over a lane-distributed row adds once per lane though it
        reads none of the lane's coordinates (its index and value are
        constants), so its branch keeps the lane loop when the loop moves into
        the branches.
        """
        a = torch.randn(16, 64, device=DEVICE)
        counter = torch.zeros(1, device=DEVICE)
        code, row_sums = code_and_output(cute_branch_row_sum_and_count, (a, counter))
        self.assertIn("for synthetic_lane_", code)
        torch.testing.assert_close(row_sums, a.sum(-1), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(counter, torch.full_like(counter, a.numel()))


@helion.kernel(backend="cute", static_shapes=False)
def cute_branch_free_arange_reduction(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = a.size(0)
    ha = hl.specialize(a.shape[1])
    hc = hl.specialize(c.shape[1])
    hmax = hl.specialize(max(a.shape[1], c.shape[1]))
    da = hl.specialize(a.shape[2])
    db = hl.specialize(b.shape[2])
    dc = hl.specialize(c.shape[2])
    out_a = torch.empty_like(a, dtype=torch.float32)
    out_b = torch.empty_like(b, dtype=torch.float32)
    out_c = torch.empty_like(c, dtype=torch.float32)
    for pid, tile_t, tile_h in hl.grid([3, t, hmax]):
        if pid == 0:
            if tile_h < ha:
                ao = hl.arange(0, da)
                av = a[tile_t, tile_h, ao].to(torch.float32)
                asc = torch.rsqrt(torch.sum(av * av, dim=-1) / da + 1.0e-6)
                out_a[tile_t, tile_h, ao] = av * asc
        elif pid == 1:
            if tile_h < ha:
                bo = hl.arange(0, db)
                bv = b[tile_t, tile_h, bo].to(torch.float32)
                bsc = torch.amax(torch.abs(bv), dim=-1)
                out_b[tile_t, tile_h, bo] = bv / bsc
        elif pid == 2:
            if tile_h < hc:
                co = hl.arange(0, dc)
                cv = c[tile_t, tile_h, co].to(torch.float32)
                out_c[tile_t, tile_h, co] = cv + 1.0
    return out_a, out_b, out_c


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_row_sum_and_max(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = a.size(0)
    out_a = torch.empty([m], device=a.device, dtype=a.dtype)
    out_b = torch.empty([m], device=a.device, dtype=a.dtype)
    for pid in hl.grid(2):
        if pid == 0:
            for tile_a in hl.tile(m):
                out_a[tile_a] = a[tile_a, :].sum(-1)
        else:
            for tile_b in hl.tile(m):
                out_b[tile_b] = b[tile_b, :].amax(-1)
    return out_a, out_b


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_row_sum_max_and_min(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = a.size(0)
    out_a = torch.empty([m], device=a.device, dtype=a.dtype)
    out_b = torch.empty([m], device=a.device, dtype=a.dtype)
    out_c = torch.empty([m], device=a.device, dtype=a.dtype)
    for pid in hl.grid(3):
        if pid == 0:
            for tile_a in hl.tile(m):
                out_a[tile_a] = a[tile_a, :].sum(-1)
        elif pid == 1:
            for tile_b in hl.tile(m):
                out_b[tile_b] = b[tile_b, :].amax(-1)
        else:
            for tile_c in hl.tile(m):
                out_c[tile_c] = c[tile_c, :].amin(-1)
    return out_a, out_b, out_c


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_row_sum_and_count(
    a: torch.Tensor, counter: torch.Tensor
) -> torch.Tensor:
    m = a.size(0)
    n = hl.specialize(a.size(1))
    out_a = torch.empty([m], device=a.device, dtype=a.dtype)
    for pid in hl.grid(2):
        if pid == 0:
            for tile_a in hl.tile(m):
                out_a[tile_a] = a[tile_a, :].sum(-1)
        else:
            for tile_b in hl.tile(m):
                hl.atomic_add(
                    counter,
                    [hl.zeros([tile_b, n], dtype=torch.int64)],
                    hl.full([tile_b, n], 1.0, dtype=torch.float32),
                )
    return out_a


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_row_normalize_and_center(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = a.size(0)
    out_a = torch.empty_like(a)
    out_b = torch.empty_like(b)
    for pid in hl.grid(2):
        if pid == 0:
            for tile_a in hl.tile(m):
                a_rows = a[tile_a, :]
                out_a[tile_a, :] = a_rows / a_rows.sum(-1, keepdim=True)
        else:
            for tile_b in hl.tile(m):
                b_rows = b[tile_b, :]
                out_b[tile_b, :] = b_rows - b_rows.amax(-1, keepdim=True)
    return out_a, out_b


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_row_sum_and_doubled(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = a.size(0)
    db = hl.specialize(b.size(1))
    out_a = torch.empty([m], device=a.device, dtype=a.dtype)
    out_b = torch.empty_like(b)
    for pid in hl.grid(2):
        if pid == 0:
            for tile_a in hl.tile(m):
                out_a[tile_a] = a[tile_a, :].sum(-1)
        else:
            for tile_b in hl.tile(m):
                columns = hl.arange(0, db)
                out_b[tile_b, columns] = b[tile_b, columns] * 2.0
    return out_a, out_b


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_doubled_and_row_sum(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = a.size(0)
    db = hl.specialize(b.size(1))
    out_a = torch.empty([m], device=a.device, dtype=a.dtype)
    out_b = torch.empty_like(b)
    for pid in hl.grid(2):
        if pid == 0:
            for tile_b in hl.tile(m):
                columns = hl.arange(0, db)
                out_b[tile_b, columns] = b[tile_b, columns] * 2.0
        else:
            for tile_a in hl.tile(m):
                out_a[tile_a] = a[tile_a, :].sum(-1)
    return out_a, out_b


@helion.kernel(backend="cute", static_shapes=True)
def cute_branch_row_sum_and_argmax(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = a.size(0)
    out_a = torch.empty([m], device=a.device, dtype=a.dtype)
    out_b = torch.empty([m], device=a.device, dtype=torch.int64)
    for pid in hl.grid(2):
        if pid == 0:
            for tile_a in hl.tile(m):
                out_a[tile_a] = a[tile_a, :].sum(-1)
        else:
            for tile_b in hl.tile(m):
                out_b[tile_b] = b[tile_b, :].argmax(-1)
    return out_a, out_b


@helion.kernel(backend="cute", static_shapes=False)
def cute_branch_noncanonical_free_arange(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    t = a.size(0)
    ha = hl.specialize(a.shape[1])
    hmax = hl.specialize(max(a.shape[1], b.shape[1]))
    db = hl.specialize(b.shape[2])
    out_a = torch.empty_like(a, dtype=torch.float32)
    out_b = torch.empty_like(b, dtype=torch.float32)
    for pid, tile_t, tile_h in hl.grid([2, t, hmax]):
        if pid == 0:
            if tile_h < ha:
                bo = hl.arange(0, db)
                bv = b[tile_t, tile_h, bo].to(torch.float32)
                bsc = torch.amax(torch.abs(bv), dim=-1)
                out_b[tile_t, tile_h, bo] = bv / bsc
        elif pid == 1:
            if tile_h < ha:
                # Non-canonical free arange: start=8, length=16 (positions 8..23).
                ao = hl.arange(8, 24)
                av = a[tile_t, tile_h, ao].to(torch.float32)
                out_a[tile_t, tile_h, ao] = av + 1.0
    return out_a, out_b


@helion.kernel(backend="cute")
def _cute_2d_tile_reduction_kernel(x: torch.Tensor) -> torch.Tensor:
    """2D reduction kernel: outer M-grid tile + inner N-reduction tile.

    Used by the thread-budget rejection tests and the warp-reduce
    heuristic registration test below.
    """
    m, n = x.size()
    out = torch.empty_like(x)
    block_size_m = hl.register_block_size(m)
    block_size_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_size_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            values = x[tile_m, tile_n]
            local_amax = torch.amax(values, dim=1)
            mi_next = torch.maximum(mi, local_amax)
            di = di * torch.exp(mi - mi_next) + torch.exp(
                values - mi_next[:, None]
            ).sum(dim=1)
            mi = mi_next
        for tile_n in hl.tile(n, block_size=block_size_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = torch.exp(values - mi[:, None]) / di[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _cute_fp8_gemm_skinny_m(
    x: torch.Tensor,
    y: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
) -> torch.Tensor:
    """Skinny-M fp8 GEMM: full M kept resident, grid over N, reduce over K.

    Used by the thread-budget rejection tests: an explicit ``num_threads``
    split on the K (contraction) axis whose joint thread count exceeds the
    1024-thread CTA budget must be rejected rather than silently miscompiled.
    """
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[:, tile_k], y[tile_k, tile_n], acc=acc)
        acc = acc * scale_a[:, tile_n] * scale_b[tile_n]
        out[:, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _cute_rank_broadcast_reduction_axis_collision(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> torch.Tensor:
    m, h, d = q.size()
    n = k.size(0)
    h = hl.specialize(h)
    d = hl.specialize(d)
    out = torch.empty((m, n), dtype=torch.float32, device=q.device)
    for tile_m, tile_n in hl.tile((m, n)):
        # The transpose must be a standalone statement: the synthetic-lane K
        # fold only recognizes direct-load operands, and inlining the
        # transpose into the matmul call hides the load behind the transpose.
        kt = k[tile_n, :].transpose(0, 1)
        score = torch.matmul(q[tile_m, :, :], kt)
        acc = (torch.relu(score.float()) * weights[tile_m, :][:, :, None]).sum(dim=1)
        in_window = (tile_n.index[None, :] >= ks[tile_m][:, None]) & (
            tile_n.index[None, :] < ke[tile_m][:, None]
        )
        out[tile_m, tile_n] = torch.where(in_window, acc, float("-inf"))
    return out


@onlyBackends(["cute"])
class TestCuteThreadBudgetRejection(TestCase):
    """The CuTe launcher raises ``BackendUnsupported`` when a config
    would force the launcher to silently truncate the joint thread
    count below what codegen committed to.

    The original bug: codegen for ``block_sizes=[8, 1024], num_threads=
    [0, 256]`` commits to an 8 * 256 = 2048-thread layout, but the
    launcher caps at MAX_THREADS_PER_BLOCK = 1024 → an axis is silently
    dropped and the kernel writes nan.  The guard (in
    ``CuteBackend.launcher_keyword_args``) rejects such configs cleanly
    so the autotuner doesn't record them as "fast but wrong".
    """

    def test_joint_thread_overflow_rejected(self) -> None:
        """A 2048-thread codegen budget on a launcher capped at 1024
        MUST raise ``BackendUnsupported`` instead of silently truncating.
        """
        x = torch.randn(4096, 1024, device=DEVICE, dtype=HALF_DTYPE)
        with pytest.raises(BackendUnsupported):
            code_and_output(
                _cute_2d_tile_reduction_kernel,
                (x,),
                block_sizes=[8, 1024],
                num_threads=[0, 256],
                cute_vector_widths=[1, 4],
            )

    def test_rank_broadcast_reduction_axis_collision_avoided(self) -> None:
        """The rank-broadcast reduction pattern must compile cleanly.

        With ``block_sizes=[1, 128]`` this kernel used to double-book thread
        axis 1 between tile blocks [0, 1] and reduction block 3 (a silent
        illegal-memory-access before the collision check, then a
        ``BackendUnsupported`` rejection). ``_compute_thread_axis_offset`` now
        reserves one thread axis per multi-thread reduction, so the tile axes
        land above the reduction axes and the collision cannot occur.
        """
        q = torch.empty(
            (1, 32, 128),
            dtype=torch.bfloat16,
            device="meta",  # @ignore-device-lint
        )
        k = torch.empty(
            (512, 128),
            dtype=torch.bfloat16,
            device="meta",  # @ignore-device-lint
        )
        weights = torch.empty(
            (1, 32),
            dtype=torch.float32,
            device="meta",  # @ignore-device-lint
        )
        ks = torch.empty((1,), dtype=torch.int32, device="meta")  # @ignore-device-lint
        ke = torch.empty((1,), dtype=torch.int32, device="meta")  # @ignore-device-lint
        bound = _cute_rank_broadcast_reduction_axis_collision.bind(
            (q, k, weights, ks, ke)
        )
        code = bound.to_code(helion.Config(block_sizes=[1, 128]))
        self.assertNotIn("thread-axis collision", code)
        self.assertIn("def ", code)

    def test_in_budget_multi_row_passes(self) -> None:
        """A multi-row config that DOES fit in 1024 threads must still
        compile and run cleanly — the rejection must be precise, not
        over-broad.
        """
        x = torch.randn(4096, 256, device=DEVICE, dtype=HALF_DTYPE)
        _, out = code_and_output(
            _cute_2d_tile_reduction_kernel,
            (x,),
            block_sizes=[2, 256],
            num_threads=[1, 32],  # 2 * 32 = 64 threads — within budget
            cute_vector_widths=[1, 4],
        )
        ref = torch.nn.functional.softmax(x, dim=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    def test_skinny_fp8_gemm_overbudget_k_threads_rejected(self) -> None:
        """A skinny-M fp8 GEMM whose ``num_threads`` splits the K
        (contraction) axis so the joint CTA thread count exceeds 1024 MUST
        raise ``BackendUnsupported`` instead of silently miscompiling.

        Regression for the skinny-M fp8 miscompile: a config like
        ``block_sizes=[4, 16384], num_threads=[0, 1024]`` (block_n=4,
        K threaded by 1024) commits the grouped K-reduction to a
        4 * 1024 = 4096-thread span, but the launcher caps at 1024 and
        silently drops the K thread axis — the reduction then reads phantom
        lanes and the output came out ~1e4x too large. The truncation guard
        (in ``CuteBackend.launcher_keyword_args``) now also fires for matmul
        kernels that lowered ``hl.dot`` to the scalar grouped-reduce path
        (no ``cute.gemm`` intrinsic), rejecting such configs cleanly. The same
        over-budget decomposition is reachable with an in-range block_k too.
        """
        torch.manual_seed(0)
        m, k, n = 16, 4096, 512
        x = torch.randn(m, k, device=DEVICE).to(torch.float8_e4m3fn)
        y = torch.randn(k, n, device=DEVICE).to(torch.float8_e4m3fn)
        scale_a = torch.ones(m, n, device=DEVICE, dtype=torch.float32)
        scale_b = torch.ones(n, device=DEVICE, dtype=torch.float32)
        with pytest.raises(BackendUnsupported):
            code_and_output(
                _cute_fp8_gemm_skinny_m,
                (x, y, scale_a, scale_b),
                block_sizes=[4, 16384],
                cute_vector_widths=[8, 1],
                epilogue_subtile=2,
                num_threads=[0, 1024],
            )

    def test_skinny_fp8_gemm_in_budget_is_correct(self) -> None:
        """A valid skinny-M fp8 GEMM config (joint threads within budget)
        must compile and produce numerically correct output.

        Uses identity scales and range-filling fp8 inputs so the reference
        ``x.float() @ y.float()`` is O(1) and any miscompile is visible (the
        original bug was masked by degenerate near-zero benchmark inputs).
        """
        torch.manual_seed(0)
        m, k, n = 16, 4096, 512
        x = torch.randn(m, k, device=DEVICE).to(torch.float8_e4m3fn)
        y = torch.randn(k, n, device=DEVICE).to(torch.float8_e4m3fn)
        scale_a = torch.ones(m, n, device=DEVICE, dtype=torch.float32)
        scale_b = torch.ones(n, device=DEVICE, dtype=torch.float32)
        _, out = code_and_output(
            _cute_fp8_gemm_skinny_m,
            (x, y, scale_a, scale_b),
            block_sizes=[256, 64],
        )
        ref = x.float() @ y.float()
        torch.testing.assert_close(out.float(), ref, atol=1.0, rtol=1e-1)


@onlyBackends(["cute"])
class TestCuteTileVecWarpReduceHeuristic(TestCase):
    """Pins the ``CuteTileVecWarpReduceHeuristic`` autotuner seed:
    ``block_sizes=[1, V*32]``, ``num_threads=[0, 32]``,
    ``cute_vector_widths=[1, V]`` — the warp-reduce config family that
    is the picked default for 2D reduction kernels with no rolled
    reduction.
    """

    def test_seed_compiles_to_warp_reduction(self) -> None:
        """The seed config must produce a working kernel that uses
        ``cute.arch.warp_reduction_*`` and not the shared-memory
        two-stage reduce.
        """
        x = torch.randn(4096, 6400, device=DEVICE, dtype=HALF_DTYPE)
        code, out = code_and_output(
            _cute_2d_tile_reduction_kernel,
            (x,),
            block_sizes=[1, 128],
            num_threads=[0, 32],
            cute_vector_widths=[1, 4],
        )
        ref = torch.nn.functional.softmax(x, dim=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        self.assertIn("cute.arch.warp_reduction_max", code)
        self.assertIn("cute.arch.warp_reduction_sum", code)
        # Block of 32 threads on the reduction axis — exactly one warp.
        self.assertIn("block=(32, 1, 1)", code)
        # Should NOT use the shared-memory two-stage reduce at this size.
        self.assertNotIn("_cute_grouped_reduce_shared_two_stage", code)

    def test_heuristic_class_is_registered(self) -> None:
        """The class must be discoverable and registered for the cute
        backend so the autotuner can use it as a seed.
        """
        from helion._compiler.autotuner_heuristics import HEURISTICS_BY_BACKEND
        from helion._compiler.cute.autotune.heuristics.cute import (
            CuteTileVecWarpReduceHeuristic,
        )

        self.assertIn(
            CuteTileVecWarpReduceHeuristic, HEURISTICS_BY_BACKEND.get("cute", ())
        )


@helion.kernel(backend="cute", autotune_effort="none")
def cute_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    _, n = y.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
class TestCuteConfigValuePriors(TestCase):
    """The cute backend supplies per-key value priors (the learned distribution
    used by generic kernels. Flash attention instead builds structural coverage
    from its live legality model before uniformly filling the population."""

    def test_priors_cover_the_template_keys(self) -> None:
        from helion._compiler.cute.backend import CuteBackend

        priors = CuteBackend().config_value_priors(cast("Any", None))
        for key in (
            "indexing",
            "pid_type",
            "tcgen05_cluster_m",
            "tcgen05_ab_stages",
            "tcgen05_acc_stages",
            "tcgen05_c_stages",
            "tcgen05_num_epi_warps",
            "tcgen05_strategy",
            "tcgen05_persistence_model",
            "tcgen05_tvm_ffi_launch",
        ):
            self.assertIn(key, priors)

    def test_priors_wired_and_sampling_valid_for_matmul(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        gen = ConfigGeneration(cute_matmul.bind((x, x)).config_spec)
        # The cute priors engage on real matmul knobs for this kernel.
        engaged = set(gen._config_value_priors) & set(gen._key_to_flat_indices)
        self.assertIn("tcgen05_cluster_m", engaged)
        self.assertFalse(any(key.startswith("cute_flash_") for key in engaged))
        # Biased sampling must still produce only valid configs.
        self.assertEqual(len(gen.random_population(8)), 8)

    def test_priors_bias_indexing_toward_tma(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        gen = ConfigGeneration(cute_matmul.bind((x, x)).config_spec)
        (idx_slot,), _ = gen._key_to_flat_indices["indexing"]
        # ``indexing`` is one ListOf slot whose inner EnumFragment holds the
        # per-dimension choice; bias should favor tensor_descriptor per element.
        inner = getattr(gen.flat_spec[idx_slot], "inner", None)
        if "tensor_descriptor" not in getattr(inner, "choices", ()):
            self.skipTest("tensor_descriptor indexing not available for this spec")
        tma = total = 0
        for _ in range(40):
            for value in gen.biased_random_flat()[idx_slot]:
                total += 1
                tma += value == "tensor_descriptor"
        # Prior weights tensor_descriptor 4:1 over pointer; a strict majority of
        # the biased indexing slots should pick TMA.
        self.assertGreater(tma, total // 2)

    def test_flash_search_does_not_install_shape_specific_value_priors(self) -> None:
        from helion._compiler.cute.backend import CuteBackend
        from helion.autotuner.config_generation import ConfigGeneration

        q, k, v = (torch.empty(1, 1, 8192, 64, dtype=torch.float16) for _ in range(3))
        backend_prior_keys = set(CuteBackend().config_value_priors(cast("Any", None)))
        self.assertFalse(
            any(key.startswith("cute_flash_") for key in backend_prior_keys)
        )

        for kernel in (cute_dense_attention, cute_causal_attention):
            with self.subTest(kernel=kernel.__name__):
                spec = kernel.bind((q, k, v)).config_spec
                self.assertTrue(spec.cute_flash_search_enabled)
                generation = ConfigGeneration(spec)
                engaged = set(generation._config_value_priors) & set(
                    generation._key_to_flat_indices
                )
                self.assertLessEqual(engaged, backend_prior_keys)
                self.assertFalse(any(key.startswith("cute_flash_") for key in engaged))

    def test_flash_search_uses_effective_structural_coverage(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        q, k, v = (torch.empty(1, 1, 8192, 64, dtype=torch.float16) for _ in range(3))
        for kernel in (cute_dense_attention, cute_causal_attention):
            with self.subTest(kernel=kernel.__name__):
                spec = kernel.bind((q, k, v)).config_spec
                generation = ConfigGeneration(spec)
                configs = generation.extension.deterministic_population_configs()
                self.assertTrue(configs)

                fragments = spec._flat_fields()
                for key in (
                    _cute_flash.FLASH_PIPELINE_FAMILY_KEY,
                    _cute_flash.FLASH_EXP2_PACKET_KEY,
                ):
                    fragment = fragments[key]
                    expected = set(
                        fragment.choices
                        if fragment.search_choices is None
                        else fragment.search_choices
                    )
                    effective = {config.config[key] for config in configs}
                    self.assertEqual(effective, expected, key)


@pytest.mark.cpu_only
class TestCuteBackendRequirements(TestCase):
    """The cute backend hard-requires CuTe DSL >= 4.8.1, apache-tvm-ffi, and
    CUDA >= 13, enforced up front via ``CuteBackend.validate_environment``.
    An environment that runs the cute backend's tests (HELION_BACKEND=cute)
    must satisfy the requirements; importing cutlass alone does not imply it.
    """

    @onlyBackends(["cute"])
    def test_requirements_satisfied_in_this_environment(self) -> None:
        from helion._compiler.cute.cutedsl_compat import _cute_backend_requirement_error

        self.assertIsNone(_cute_backend_requirement_error())

    def test_validated_version_matches_checked_in_cutlass_pin(self) -> None:
        from helion._compiler.cute.cutedsl_compat import (
            CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSIONS,
        )
        from helion._compiler.cute.cutedsl_compat import CUTE_VALIDATED_VERSION

        self.assertIn(
            CUTE_VALIDATED_VERSION,
            CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSIONS,
        )
        pin_path = (
            Path(__file__).parents[1]
            / ".github"
            / "ci_commit_pins"
            / "nvidia_cutlass_dsl.txt"
        )
        try:
            pin = pin_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            self.skipTest(
                f"checked-in CuTe DSL pin not packaged in this environment: {pin_path}"
            )
        self.assertEqual(str(CUTE_VALIDATED_VERSION), pin)

    @onlyBackends(["cute"])
    def test_check_does_not_raise_when_satisfied(self) -> None:
        from helion._compiler.cute.cutedsl_compat import check_cute_backend_requirements

        check_cute_backend_requirements()  # must not raise in this environment

    @onlyBackends(["cute"])
    def test_validate_environment_passes(self) -> None:
        from helion._compiler.cute.backend import CuteBackend

        CuteBackend().validate_environment()  # must not raise in this environment

    def test_older_dsl_is_rejected_before_codegen(self) -> None:
        from helion._compiler.cute import cutedsl_compat

        self.addCleanup(cutedsl_compat._cute_backend_requirement_error.cache_clear)
        self.addCleanup(cutedsl_compat._installed_cute_dsl_version.cache_clear)
        for version in ("4.6.1", "4.7.1", "4.8.0"):
            with self.subTest(version=version):
                cutedsl_compat._cute_backend_requirement_error.cache_clear()
                cutedsl_compat._installed_cute_dsl_version.cache_clear()
                with patch.object(
                    cutedsl_compat.importlib.metadata,
                    "version",
                    return_value=version,
                ):
                    self.assertEqual(
                        cutedsl_compat._cute_backend_requirement_error(),
                        f"the installed CuTe DSL is too old (need >= 4.8.1, found {version})",
                    )

    def test_unmet_requirement_raises_with_actionable_message(self) -> None:
        from helion._compiler.cute import cutedsl_compat

        with (
            patch.object(
                cutedsl_compat,
                "_cute_backend_requirement_error",
                return_value="the apache-tvm-ffi package is required (simulated)",
            ),
            self.assertRaises(CuteBackendUnavailable) as ctx,
        ):
            cutedsl_compat.check_cute_backend_requirements()
        message = str(ctx.exception)
        self.assertIn("apache-tvm-ffi package is required (simulated)", message)
        # The fixed tail names all three requirements so the user knows the set.
        self.assertIn("nvidia-cutlass-dsl >= 4.8.1", message)
        self.assertIn("CUDA >= 13", message)


@pytest.mark.parametrize("version", ["4.8.2", "4.9.1"])
def test_other_cute_dsl_warns_once_only_for_grouped_runtime_n_fallback(
    caplog: pytest.LogCaptureFixture, version: str
) -> None:
    from helion._compiler.cute import cutedsl_compat

    cutedsl_compat._installed_cute_dsl_version.cache_clear()
    cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback.cache_clear()
    try:
        with (
            patch.object(
                cutedsl_compat.importlib.metadata,
                "version",
                return_value=version,
            ) as version_probe,
            caplog.at_level(logging.WARNING, logger=cutedsl_compat.__name__),
        ):
            assert not cutedsl_compat.tcgen05_runtime_n_ptx_compatible()
            assert not cutedsl_compat.tcgen05_runtime_n_ptx_compatible()
            assert not caplog.records
            cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback()
            cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback()
            assert version_probe.call_count == 1
    finally:
        cutedsl_compat._installed_cute_dsl_version.cache_clear()
        cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback.cache_clear()

    matching = [
        record
        for record in caplog.records
        if "Grouped runtime-N compiler seeds and promoted defaults are disabled"
        in record.getMessage()
    ]
    assert len(matching) == 1
    assert version in matching[0].getMessage()
    assert "4.8.1 or 4.9.0" in matching[0].getMessage()
    assert "fall back to typed static-width MMA" in matching[0].getMessage()


@pytest.mark.parametrize("failure", ("missing", "invalid"))
def test_failed_cute_dsl_version_probe_is_shared_and_cached(failure: str) -> None:
    from helion._compiler.cute import cutedsl_compat

    error: Exception
    expected: str
    if failure == "missing":
        error = cutedsl_compat.importlib.metadata.PackageNotFoundError(
            "nvidia-cutlass-dsl"
        )
        expected = "the CuTe DSL is not installed"
    else:
        error = cutedsl_compat.InvalidVersion("not-a-version")
        expected = "the installed CuTe DSL version is invalid"

    cutedsl_compat._installed_cute_dsl_version.cache_clear()
    cutedsl_compat._cute_backend_requirement_error.cache_clear()
    cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback.cache_clear()
    try:
        with patch.object(
            cutedsl_compat.importlib.metadata,
            "version",
            side_effect=error,
        ) as version_probe:
            assert not cutedsl_compat.tcgen05_runtime_n_ptx_compatible()
            assert not cutedsl_compat.tcgen05_runtime_n_ptx_compatible()
            cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback()
            cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback()
            assert expected in str(cutedsl_compat._cute_backend_requirement_error())
            assert version_probe.call_count == 1
    finally:
        cutedsl_compat._installed_cute_dsl_version.cache_clear()
        cutedsl_compat._cute_backend_requirement_error.cache_clear()
        cutedsl_compat.warn_tcgen05_runtime_n_ptx_fallback.cache_clear()


@pytest.mark.cpu_only
def test_default_mma_support_record_spells_out_tcgen05_tf32() -> None:
    # The CPU stand-ins' record leaves the tf32 MMA off by default, as
    # CuteMmaSupport.tcgen05_tf32 defaults, so an fp32 operand takes no
    # tcgen05 MMA; a tf32 bind asks for it.
    assert not mma_support.tcgen05_supports_input_dtype(
        default_cute_mma_support(), torch.float32
    )
    assert mma_support.tcgen05_supports_input_dtype(
        default_cute_mma_support(tcgen05_tf32=True), torch.float32
    )
    # The 16-bit atoms do not depend on it.
    assert mma_support.tcgen05_supports_input_dtype(
        default_cute_mma_support(), torch.bfloat16
    )


def test_mma_support_probe_is_memoized_and_cleared_by_the_seam() -> None:
    device = torch.device("cuda", 0)
    probes = {"count": 0}

    def probe() -> bool:
        probes["count"] += 1
        return True

    mma_support.clear_cute_mma_support_cache()
    with (
        patch.object(mma_support, "_current_cuda_device", return_value=device),
        patch.object(mma_support, "_current_cutlass_arch_name", return_value="sm_100"),
        patch.object(mma_support, "_probe_warp_f16bf16", probe),
        patch.object(mma_support, "_probe_tcgen05_f16bf16", probe),
        patch.object(mma_support, "_probe_tcgen05_tf32", probe),
        patch.object(mma_support, "_probe_tcgen05_f8", return_value=(True, None)),
    ):
        first = mma_support.get_cute_mma_support()
        assert first.tcgen05_f16bf16 and first.universal
        assert probes["count"] == 3
        assert mma_support.get_cute_mma_support() is first
        assert probes["count"] == 3
        # Another DSL arch is another key.
        with patch.object(
            mma_support, "_current_cutlass_arch_name", return_value="sm_90"
        ):
            assert mma_support.get_cute_mma_support() is not first
        assert probes["count"] == 6
        with patch_cute_mma_support():
            pass
        # The seam cleared the memo: the next call probes again.
        assert mma_support.get_cute_mma_support() is not first
        assert probes["count"] == 9
    mma_support.clear_cute_mma_support_cache()
    # Without a device there is nothing to probe and nothing is cached.
    with patch.object(mma_support, "_current_cuda_device", return_value=None):
        assert not mma_support.get_cute_mma_support().supported_impls
