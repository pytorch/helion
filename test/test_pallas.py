from __future__ import annotations

import ast
import contextlib
import gc
import math
import os
import re
import sys
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast
import unittest
import weakref

import torch
from torch import reshape
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import TruncToInt

import helion
from helion._compiler.pallas.dma import DmaResources
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import _bound_test_config
from helion._testing import code_and_output
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import skipIfPallas
from helion._testing import skipIfPallasInterpret
from helion._testing import skipIfPallasTpu
from helion._testing import skipUnlessPallas
from helion._testing import xfailIfPallas
from helion._testing import xfailIfPallasInterpret
from helion._testing import xfailIfPallasTpu
from helion._testing.device_loop_bound_kernels import grid_over_a_size_with_steps
from helion._testing.device_loop_bound_kernels import loop_args
from helion._testing.device_loop_bound_kernels import loop_expected
from helion._testing.device_loop_bound_kernels import (
    tiles_of_explicit_sizes_over_a_size,
)
from helion._testing.host_scalars import FLOAT_ARGUMENTS
from helion._testing.host_scalars import HALFWAY_ARGUMENTS
from helion._testing.host_scalars import LARGE_WHOLE_ARGUMENTS
from helion._testing.host_scalars import REFUSED_ROUNDINGS
from helion._testing.host_scalars import ZERO_ROUNDED_ARGUMENTS
from helion._testing.host_scalars import conditional_quotient
from helion._testing.host_scalars import floor_added
from helion._testing.host_scalars import floor_of_a_quotient
from helion._testing.host_scalars import host_floor_into_integers
from helion._testing.host_scalars import host_floor_into_integers_in_python
from helion._testing.host_scalars import negative_block_quotient
from helion._testing.host_scalars import pytorch_drops
from helion._testing.host_scalars import rounded_and_compared
from helion._testing.host_scalars import rounded_and_compared_in_python
from helion._testing.host_scalars import rounded_into_integers
from helion._testing.host_scalars import rounded_stored_and_inverted
from helion._testing.host_scalars import rounded_stored_and_inverted_in_python
from helion._testing.host_scalars import rounded_to_a_decimal
from helion._testing.host_scalars import rounded_to_the_nearest
from helion._testing.host_scalars import rounding_arithmetic_into_integers
from helion._testing.host_scalars import truncated_float_remainder
from helion._testing.host_scalars import truncated_int_quotient
from helion._testing.max_min_dim_kernels import extremum_rows
from helion._testing.max_min_dim_kernels import mean_decomposed_through_max
from helion.autotuner.accuracy import _chunked_assert_close
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.settings import is_pallas_interpret

_geglu_pallas_example = import_example("geglu")._geglu_pallas
_swiglu_fwd_pallas_example = import_example("swiglu")._swiglu_fwd_pallas

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.autotuner.base_search import PopulationBasedSearch
    from helion.autotuner.base_search import PopulationMember

# N-D-tiled Pallas geglu/swiglu (#2725), re-wrapped on the pallas backend so the
# example kernels get real correctness coverage under pallas interpret / TPU CI.
_geglu_pallas = helion.kernel(
    _geglu_pallas_example.fn, backend="pallas", static_shapes=True
)
_swiglu_fwd_pallas = helion.kernel(
    _swiglu_fwd_pallas_example.fn, backend="pallas", static_shapes=True
)


@helion.kernel(backend="pallas", static_shapes=True)
def add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = torch.broadcast_tensors(x, y)
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] * y[tile]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_relu(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.relu(x[tile])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_fixed_tile_mask(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_rows in hl.tile(x.size(0), block_size=128):
        for tile_cols in hl.tile(x.size(1), block_size=128):
            keep = tile_rows.index[:, None] >= tile_cols.index[None, :]
            values = hl.full([128, 128], 1.0, dtype=x.dtype)
            out[tile_rows, tile_cols] = torch.where(keep, values, 0.0)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_static_conditional_expression(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        [x.size(0), x.size(1) * 2],
        dtype=x.dtype,
        device=x.device,
    )
    for tile_rows in hl.tile(x.size(0)):
        out[tile_rows, :] = torch.cat(
            tuple(
                x[tile_rows, :] if keep else -x[tile_rows, :] for keep in (True, False)
            ),
            dim=-1,
        )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_nested_static_value_slices(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        [128, 128],
        dtype=x.dtype,
        device=x.device,
    )
    for tile_rows in hl.tile(x.size(0), block_size=256):
        values = x[tile_rows, :] * 2
        first_half = values[0:128, :]
        out[:, :] = first_half[:, 128:256]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sin(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sin(x[tile])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sigmoid(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sigmoid(x[tile])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sign(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sign(x[tile])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_pointwise_chain(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sigmoid(torch.sin(torch.relu(x[tile] * y[tile])))
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_affine_scalar_args(
    x: torch.Tensor,
    scale: int,
    bias: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] * scale + bias
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_matmul_broadcast_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], device=x.device, dtype=torch.promote_types(x.dtype, y.dtype)
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc + bias[tile_m, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_matmul_non_pow2_n(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    n = y.size(0)
    out = torch.empty([n, m], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_n, tile_m] = (x[tile_m, :] @ y[tile_n, :].T).T
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_matmul_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """bf16 matmul kernel mirroring the perf harness's helion variant.

    Used by ``test_pallas_matmul_bf16_no_tiling_seed_covers_large_cubes`` to
    exercise the no-tiling ``lax.dot_general`` lowering on bf16 square matmuls.
    """
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], device=x.device, dtype=torch.promote_types(x.dtype, y.dtype)
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_fp8_fp4_matmul(
    x: torch.Tensor, weight: torch.Tensor, output_columns: int
) -> torch.Tensor:
    """Multiply FP8 activations by a packed E2M1 RHS on TPU."""
    output_columns = hl.specialize(output_columns)
    m, k = x.size()
    n = output_columns
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(
                x[tile_m, tile_k],
                weight[tile_k, tile_n],
                acc=acc,
                out_dtype=torch.float32,
            )
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_bmm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    b, m, k = A.size()
    b, k, n = B.size()
    out = torch.empty(
        [b, m, n], device=A.device, dtype=torch.promote_types(A.dtype, B.dtype)
    )
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, A[tile_b, tile_m, tile_k], B[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_bmm_subrange_k(
    A: torch.Tensor, B: torch.Tensor, k_start: int, k_end: int
) -> torch.Tensor:
    """BMM where the K reduction only covers [k_start, k_end)."""
    b, m, k = A.size()
    b2, k2, n = B.size()
    out = torch.zeros(
        [b, m, n], device=A.device, dtype=torch.promote_types(A.dtype, B.dtype)
    )
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k_start, k_end):
            acc = torch.baddbmm(
                acc, A[tile_b, tile_m, tile_k], B[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sum_reduction(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = x[tile_n, :].sum(-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sum_reduce_dim0(x: torch.Tensor) -> torch.Tensor:
    _n, m = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[:, tile_m].sum(0)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sum_reduce_middle(x: torch.Tensor) -> torch.Tensor:
    b, _n, m = x.size()
    out = torch.empty([b, m], dtype=x.dtype, device=x.device)
    for tile_b, tile_m in hl.tile([b, m]):
        out[tile_b, tile_m] = x[tile_b, :, tile_m].sum(1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_sum_reduce_multiple(x: torch.Tensor) -> torch.Tensor:
    b, _n, _m = x.size()
    out = torch.empty([b], dtype=x.dtype, device=x.device)
    for tile_b in hl.tile(b):
        out[tile_b] = x[tile_b, :, :].sum([1, 2])
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_max_reduction(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.amax(x[tile_n, :], dim=-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_min_reduction(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.amin(x[tile_n, :], dim=-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_argmin_reduction(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=torch.int32, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.argmin(x[tile_n, :], dim=-1).to(torch.int32)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_argmax_reduction(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=torch.int32, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.argmax(x[tile_n, :], dim=-1).to(torch.int32)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_max_dim(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, _m = x.size()
    values = torch.empty([n], dtype=x.dtype, device=x.device)
    indices = torch.empty([n], dtype=torch.int32, device=x.device)
    for tile_n in hl.tile(n):
        value, index = torch.max(x[tile_n, :], dim=-1)
        values[tile_n] = value
        indices[tile_n] = index.to(torch.int32)
    return values, indices


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_row_mean(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = x[tile_n, :].mean(-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_discarded_max_dim(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        torch.max(x[tile_n, :], dim=-1)
        _value, _index = torch.min(x[tile_n, :], dim=-1)
        out[tile_n] = torch.amax(x[tile_n, :], dim=-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_tile_begin_end(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + tile.begin - tile.end
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_inplace_add(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + y[tile]


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_add_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(out.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_arange_add(x: torch.Tensor) -> torch.Tensor:
    n, m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        offsets = hl.arange(m)
        out[tile_n, :] = x[tile_n, :] + offsets[None, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_scatter_store(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(values)
    for tile_m, tile_n in hl.tile(values.size()):
        out[indices[tile_m], tile_n] = values[tile_m, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_inner_loop_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Kernel with an outer grid loop and an inner device loop."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_nested_buffered_panel_sum(table: torch.Tensor) -> torch.Tensor:
    """Consume buffered HBM panels from an index chosen by an outer loop."""
    experts, panels, rows, columns = table.size()
    out = torch.empty(
        [experts, rows, columns],
        dtype=table.dtype,
        device=table.device,
    )
    for _ in hl.grid(1):
        for output in hl.tile(experts, block_size=1):
            expert = (output.begin * 3) % experts
            total = hl.zeros([rows, columns], dtype=torch.float32)
            for panel in hl.tile(panels, block_size=1):
                total = total + table[expert, panel.begin, :, :]
            out[output, :, :] = total.to(table.dtype)[None, :, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_nested_buffered_multi_panel_sum(
    expert_ids: torch.Tensor,
    lhs: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    third: torch.Tensor,
    fourth: torch.Tensor,
) -> torch.Tensor:
    """Consume several weight-panel streams selected by one outer index."""
    experts, panels, _, columns = first.size()
    rows = lhs.size(1)
    out = torch.empty(
        [experts, rows, columns],
        dtype=first.dtype,
        device=first.device,
    )
    for _ in hl.grid(1):
        for output in hl.tile(experts, block_size=1):
            expert = expert_ids[output.begin]
            total = hl.zeros([rows, columns], dtype=torch.float32)
            for panel in hl.tile(panels, block_size=1):
                lhs_panel = lhs[panel.begin, :, :]
                first_panel = first[expert, panel.begin, :, :]
                second_panel = second[expert, panel.begin, :, :]
                third_panel = third[expert, panel.begin, :, :]
                fourth_panel = fourth[expert, panel.begin, :, :]
                total = total + hl.dot(lhs_panel, first_panel, out_dtype=torch.float32)
                total = total + hl.dot(lhs_panel, second_panel, out_dtype=torch.float32)
                total = total + hl.dot(lhs_panel, third_panel, out_dtype=torch.float32)
                total = total + hl.dot(lhs_panel, fourth_panel, out_dtype=torch.float32)
            out[output, :, :] = total.to(first.dtype)[None, :, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_inner_loop_newaxis_add(x: torch.Tensor) -> torch.Tensor:
    """Inner-loop load whose logical result has a leading newaxis."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[None, tile_m, tile_n].squeeze(0) + 1
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_direct_jagged_sum(
    x: torch.Tensor, row_lengths: torch.Tensor
) -> torch.Tensor:
    """Dense backing tensor read directly through an ``hl.jagged_tile``."""
    b, _max_k, d = x.size()
    out = torch.empty([b, d], dtype=x.dtype, device=x.device)
    for tile_b in hl.tile(b):
        lengths = row_lengths[tile_b]
        acc = hl.zeros([tile_b, d], dtype=x.dtype)
        for tile_k in hl.jagged_tile(lengths):
            acc = acc + x[tile_b, tile_k, :].sum(dim=1)
        out[tile_b, :] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_direct_jagged_exp_sum(
    x: torch.Tensor, row_lengths: torch.Tensor
) -> torch.Tensor:
    """Exercise a downstream jagged ``_mask_to`` after a nonlinear op."""
    b, _max_k, d = x.size()
    out = torch.empty([b, d], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b):
        lengths = row_lengths[tile_b]
        acc = hl.zeros([tile_b, d], dtype=torch.float32)
        for tile_k in hl.jagged_tile(lengths):
            acc += torch.exp(x[tile_b, tile_k, :].float()).sum(dim=1)
        out[tile_b, :] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_two_pass_reduction(x: torch.Tensor) -> torch.Tensor:
    """Two inner reduction loops over the same dim: reduce to a per-row mean,
    then subtract it from each element.
    """
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        acc = torch.zeros_like(x[tile_m, 0], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
        mean = (acc / n)[:, None]
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] - mean.to(x.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_scalar_lookup_in_pipeline(
    biases: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Per-program scalar lookup from a small 1-D table combined with an
    inner pipeline loop. Each of the ``G`` outer programs reads its own
    ``biases[g]`` and broadcasts it across the inner pipeline body."""
    G = biases.size(0)
    M = x.size(0)
    for g in hl.grid(G):
        b = biases[g]
        for tile_m in hl.tile(M):
            out[tile_m] = x[tile_m] + b
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_inner_loop_add_with_scalar_access(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Kernel that mixes pipeline-tiled and scalar reads of the same tensor."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n] + x[0, 0]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_jagged_segment_add(x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Outer grid over jagged segments + an inner ``hl.tile(start, end)`` loop
    whose begin (``offsets[g]``) is an arbitrary runtime offset. A
    block-aligned BlockSpec index can only address starts that are multiples of
    the block size, so the emit_pipeline path must slice the segment with a
    dynamic ``pl.ds`` (``pl.BoundedSlice`` block)."""
    out = torch.empty_like(x)
    for g in hl.grid(offsets.size(0) - 1):
        start = offsets[g]
        end = offsets[g + 1]
        for tile in hl.tile(start, end):
            out[tile, :] = x[tile, :] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_add_3d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Kernel with an outer grid loop and a 2D inner device loop."""
    b, m, n = x.size()
    out = torch.empty_like(x)
    for tile_b in hl.tile(b):
        for tile_m, tile_n in hl.tile([m, n]):
            out[tile_b, tile_m, tile_n] = (
                x[tile_b, tile_m, tile_n] + y[tile_b, tile_m, tile_n]
            )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_leading_token_sum(x: torch.Tensor) -> torch.Tensor:
    H = hl.specialize(x.size(1))
    D = hl.specialize(x.size(2))
    out = torch.empty([1, H, D], dtype=torch.float32, device=x.device)
    for owner in hl.grid(1):
        acc = hl.zeros([H, D], dtype=torch.float32)
        for tile in hl.tile(x.size(0)):
            acc = acc + x[tile, :, :].to(torch.float32).sum(dim=0)
        out[owner, :, :] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_owner_prefixed_row_slab_sum(
    x: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    G = offsets.size(0) - 1
    H = hl.specialize(x.size(2))
    D = hl.specialize(x.size(3))
    out = torch.empty([G, H, D], dtype=torch.float32, device=x.device)
    for g in hl.grid(G):
        start = offsets[g]
        end = offsets[g + 1]
        acc = hl.zeros([H, D], dtype=torch.float32)
        for tile in hl.tile(start, end):
            acc = acc + x[g, tile, :, :].to(torch.float32).sum(dim=0)
        out[g, :, :] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_literal_prefixed_row_slab_sum(
    x: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    H = hl.specialize(x.size(2))
    D = hl.specialize(x.size(3))
    out = torch.empty([1, H, D], dtype=torch.float32, device=x.device)
    for owner in hl.grid(1):
        start = offsets[0]
        end = offsets[1]
        acc = hl.zeros([H, D], dtype=torch.float32)
        for tile in hl.tile(start, end):
            acc = acc + x[1, tile, :, :].to(torch.float32).sum(dim=0)
        out[owner, :, :] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_attention(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    assert n_dim == v_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    sm_scale = 1.0 / math.sqrt(head_dim)
    qk_scale = sm_scale * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            # scaling Q in-loop on-demand reduces spillage, faster than keeping pre-scaled Q
            q_scaled = q * qk_scale
            k = k_view[tile_b, tile_n, :]
            # Keep scores in fp32 to match SDPA tolerances on bf16/fp16 inputs.
            # same as hl.dot(q, k, out_dtype=torch.float32)
            qk = torch.bmm(q_scaled, k.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            qk = qk - m_ij[:, :, None]
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v = v_view[tile_b, tile_n, :]
            p = p.to(v.dtype)
            acc = torch.baddbmm(acc, p, v)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_row_scale_mul(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Elementwise multiply ``x [M, N]`` by per-row scale ``r [M, 1]``.

    Iterates rows with a two-level tiling: an outer CTA tile and an inner
    ``hl.tile(begin, end)`` that becomes the per-Pallas-loop-type body.
    """
    m, _ = x.shape
    out = torch.empty_like(x)
    for mb_cta in hl.tile(m, block_size=8):
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            out[mb, :] = x[mb, :] * r[mb, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_causal_prefix_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum each row through its causal diagonal using a dependent tile end."""
    n = x.size(0)
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_q in hl.tile(n):
        acc = hl.zeros([tile_q], dtype=torch.float32)
        for tile_k in hl.tile(0, min(x.size(1), tile_q.end)):
            causal = tile_k.index[None, :] <= tile_q.index[:, None]
            acc += torch.where(causal, x[tile_q, tile_k], 0.0).sum(-1)
        out[tile_q] = acc.to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_reduce_non_pow2(x: torch.Tensor) -> torch.Tensor:
    """Softmax over a non-power-of-2 reduction dim.

    Uses amax + exp + sum which forces explicit index/mask generation,
    exercising the RDIM_SIZE code path.
    """
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        max_val = torch.amax(row, dim=-1, keepdim=True)
        exp_val = torch.exp(row - max_val)
        out[tile_n, :] = exp_val / torch.sum(exp_val, dim=-1, keepdim=True)
    return out


def _cumsum_broadcast_ref(
    a: torch.Tensor, b: torch.Tensor, block_k: int = 128
) -> torch.Tensor:
    """Eager reference for cumsum_broadcast kernels.

    running[b,m] accumulates row sums; acc[b,m,d] += running[:,:,None].
    """
    batch, m, k = a.shape
    head_dim = b.shape[-1]
    running = torch.zeros(batch, m, dtype=torch.float32, device=a.device)
    acc = torch.zeros(batch, m, head_dim, dtype=torch.float32, device=a.device)
    for kb in range(0, k, block_k):
        chunk = a[:, :, kb : kb + block_k]
        running = running + chunk.sum(-1).float()
        acc = acc + running[:, :, None]
    return acc.to(a.dtype)


def _scaled_bmm_ref(
    a: torch.Tensor, b: torch.Tensor, block_k: int = 128
) -> torch.Tensor:
    """Eager reference for scaled_bmm kernels.

    m_i[b,m] accumulates row sums; acc[b,m,d] += m_i[:,:,None].
    """
    batch, m, k = a.shape
    head_dim = b.shape[-1]
    m_i = torch.zeros(batch, m, dtype=torch.float32, device=a.device)
    acc = torch.zeros(batch, m, head_dim, dtype=torch.float32, device=a.device)
    for kb in range(0, k, block_k):
        chunk = a[:, :, kb : kb + block_k]
        m_i = m_i + chunk.sum(-1).float()
        acc = acc + m_i[:, :, None]
    return acc.to(a.dtype)


def _running_max_broadcast_ref(
    a: torch.Tensor, b: torch.Tensor, block_k: int = 128
) -> torch.Tensor:
    """Eager reference for running_max_broadcast kernel.

    scale[b,m] = running max of chunk row maxes; acc[b,m,d] += scale[:,:,None].
    """
    batch, m, k = a.shape
    head_dim = b.shape[-1]
    scale = torch.zeros(batch, m, dtype=torch.float32, device=a.device)
    acc = torch.zeros(batch, m, head_dim, dtype=torch.float32, device=a.device)
    for kb in range(0, k, block_k):
        chunk = a[:, :, kb : kb + block_k]
        scale = torch.maximum(scale, chunk.amax(-1).float())
        acc = acc + scale[:, :, None]
    return acc.to(a.dtype)


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_chunked_add(x: torch.Tensor) -> torch.Tensor:
    """Iterates over chunks of rows; uses tile_k.index + tile_chunk.begin * chunk_size
    to compute the global row index (TileIndexWithOffsetPattern)."""
    nrows, ncols = x.shape
    chunk_size = 64
    nchunks = nrows // chunk_size
    out = torch.empty_like(x)
    for tile_col, tile_chunk in hl.tile([ncols, nchunks], block_size=[None, 1]):
        for tile_k in hl.tile(chunk_size, block_size=64):
            row = tile_k.index + tile_chunk.begin * chunk_size
            out[row, tile_col] = x[row, tile_col] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_cat_columns(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    rows = x.size(0)
    out = torch.empty(
        [rows, x.size(1) + y.size(1)],
        dtype=x.dtype,
        device=x.device,
    )
    for tile_rows in hl.tile(rows):
        out[tile_rows, :] = torch.cat((x[tile_rows, :], y[tile_rows, :]), dim=1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_repeat_columns(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.size()
    out = torch.empty(
        [rows, columns * 4],
        dtype=x.dtype,
        device=x.device,
    )
    for tile_rows in hl.tile(rows):
        out[tile_rows, :] = torch.cat([x[tile_rows, :]] * 4, dim=-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_private_local_scratch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    scratch = torch.empty([128, 128], dtype=x.dtype, device=x.device)
    for _program in hl.grid(1):
        scratch[:, :] = x[:, :]
        scratch[:, :] = scratch[:, :] * 2.0 + 1.0
        out[:, :] = scratch[:, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_scalar_selected_panels(
    table: torch.Tensor,
    panel_ids: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty(
        [panel_ids.size(0), table.size(1), table.size(2)],
        dtype=table.dtype,
        device=table.device,
    )
    for work in hl.grid(panel_ids.size(0)):
        panel = panel_ids[work]
        out[work, :, :] = table[panel, :, :] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_rank_reduced_panel_view(x: torch.Tensor) -> torch.Tensor:
    heads, blocks, rows, _columns = x.size()
    out = torch.empty(
        [heads, blocks, rows, 128],
        dtype=x.dtype,
        device=x.device,
    )
    for head, block in hl.grid([heads, blocks]):
        for tile_rows in hl.tile(rows, block_size=128):
            panel = x[head, block, tile_rows, :]
            selected = panel[:, 128:256]
            out[head, block, tile_rows, :] = selected + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_aligned_dynamic_window(
    table: torch.Tensor, starts: torch.Tensor
) -> torch.Tensor:
    rows = hl.specialize(table.size(0))
    out = torch.empty(
        [starts.size(0), rows, 128], dtype=table.dtype, device=table.device
    )
    for tile in hl.tile(starts.size(0), block_size=1):
        begin = starts[tile.begin] * 128
        out[tile, :, :] = table[:, begin + hl.arange(128)][None, :, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_aligned_row_window(x: torch.Tensor) -> torch.Tensor:
    rows = hl.specialize(x.size(0))
    out = torch.empty([rows, 128], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(rows):
        row_indices = tile_m.begin + hl.arange(8)
        window = x[row_indices, :]
        out[tile_m, :] = window[:, hl.arange(128)] + 1
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_bf16_dynamic_window_1d(
    table: torch.Tensor, starts: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([starts.size(0), 128], dtype=table.dtype, device=table.device)
    for tile in hl.tile(starts.size(0), block_size=1):
        begin = starts[tile.begin] * 128
        out[tile, :] = table[begin + hl.arange(128)][None, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_scaled_add_dynamic_window(
    table: torch.Tensor, starts: torch.Tensor
) -> torch.Tensor:
    rows = hl.specialize(table.size(0))
    out = torch.empty(
        [starts.size(0), rows, 128], dtype=table.dtype, device=table.device
    )
    for tile in hl.tile(starts.size(0), block_size=1):
        begin = starts[tile.begin] * 128
        indices = torch.add(hl.arange(128), begin, alpha=2)
        out[tile, :, :] = table[:, indices][None, :, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_fixed_dynamic_window(
    x: torch.Tensor,
    starts: torch.Tensor,
    EXTENT: hl.constexpr,
) -> torch.Tensor:
    """Sum a fixed-size window whose starting row is selected at runtime."""
    A = hl.specialize(x.size(1))
    B = hl.specialize(x.size(2))
    out = torch.empty([1, A, B], dtype=torch.float32, device=x.device)
    for owner in hl.grid(1):
        start = starts[owner]
        end = start + EXTENT
        acc = hl.zeros([A, B], dtype=torch.float32)
        for tile in hl.tile(start, end):
            acc = acc + x[tile, :, :].to(torch.float32).sum(dim=0)
        out[owner, :, :] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_prefetched_aligned_dynamic_window(
    table: torch.Tensor, starts: torch.Tensor
) -> torch.Tensor:
    rows = hl.specialize(table.size(0))
    out = torch.empty(
        [starts.size(0), rows, 128], dtype=table.dtype, device=table.device
    )
    for _ in hl.grid(1):
        for tile in hl.tile(starts.size(0), block_size=1):
            begin = starts[tile.begin] * 128
            out[tile, :, :] = table[:, begin + hl.arange(128)][None, :, :]
    return out


@helion.kernel(
    backend="pallas",
    static_shapes=True,
    config=helion.Config(pallas_loop_type="fori_loop"),
)
def pallas_two_aligned_dynamic_windows(
    table: torch.Tensor, starts: torch.Tensor
) -> torch.Tensor:
    """Read two distinct aligned windows from one HBM tensor per iteration."""
    rows = hl.specialize(table.size(0))
    out = torch.empty(
        [starts.size(0), rows, 128], dtype=table.dtype, device=table.device
    )
    for _ in hl.grid(1):
        for tile in hl.tile(starts.size(0), block_size=1):
            begin = starts[tile.begin] * 128
            first = table[:, begin + hl.arange(128)]
            second = table[:, begin + 128 + hl.arange(128)]
            out[tile, :, :] = (first + second)[None, :, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_computed_static_slice(x: torch.Tensor) -> torch.Tensor:
    rows = x.size(0)
    out = torch.empty([rows, 128], dtype=x.dtype, device=x.device)
    for tile_rows in hl.tile(rows):
        computed = x[tile_rows, :] + 1
        heads = computed.reshape(computed.size(0), 4, 64)
        middle = heads[:, 1 + hl.arange(2), :]
        out[tile_rows, :] = middle.reshape(computed.size(0), 128)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_loaded_static_slice(x: torch.Tensor) -> torch.Tensor:
    rows = x.size(0)
    out = torch.empty([rows, 128], dtype=x.dtype, device=x.device)
    for tile_rows in hl.tile(rows):
        loaded = x[tile_rows, :]
        out[tile_rows, :] = loaded[:, 64 + hl.arange(128)]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_shifted_modulo_row_index(x: torch.Tensor) -> torch.Tensor:
    """Exercise a compound modulo operand whose parentheses are significant."""
    out = torch.empty([4, x.size(1)], dtype=x.dtype, device=x.device)
    for _ in hl.grid(1):
        for tile in hl.tile(4, block_size=1):
            out[tile.begin, :] = x[(tile.begin - 1) % 4, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_shifted_floor_divide_row_index(x: torch.Tensor) -> torch.Tensor:
    """Exercise a compound floor-division operand with significant grouping."""
    out = torch.empty([4, x.size(1)], dtype=x.dtype, device=x.device)
    for _ in hl.grid(1):
        for tile in hl.tile(4, block_size=1):
            out[tile.begin, :] = x[(tile.begin + 1) // 2, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_rand_add(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Kernel that uses hl.rand to generate random values and add them to x."""
    out = torch.empty_like(x)
    (m,) = x.size()
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m] + hl.rand([tile_m], seed=seed)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def kernel_output_index_remapping(
    x: torch.Tensor,  # [batch*heads, seq_len, head_dim]
    batch: int,
    heads: int,
) -> torch.Tensor:
    """Reshapes a [batch*heads, seq_len, head_dim] tensor to [batch, heads, seq_len, head_dim].

    Iterates over the combined batch*heads dimension and the seq_len dimension.
    """
    batch = hl.specialize(batch)
    heads = hl.specialize(heads)
    batch_heads, seq_len, head_dim = x.size()
    out = torch.empty([batch, heads, seq_len, head_dim], dtype=x.dtype, device=x.device)
    for bh in hl.grid(batch_heads):
        b = bh // heads
        h = bh % heads
        for tile_m in hl.tile(seq_len):
            out[b, h, tile_m, :] = x[bh, tile_m, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def kernel_tile_index_is_blockwise(
    x: torch.Tensor,
) -> torch.Tensor:
    seq_len = x.size(0)
    out = torch.empty_like(x)
    for tile_m in hl.tile(seq_len):
        out[tile_m.index] = x[tile_m.index] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def kernel_tile_begin_plus_offset_is_elementwise(
    x: torch.Tensor,
) -> torch.Tensor:
    seq_len = x.size(0)
    out = torch.zeros_like(x)
    for tile_m in hl.tile(seq_len):
        out[tile_m.begin + 5] = x[tile_m.begin + 5] + 1.0
    return out


# Module-level (Helion reads it as a constant, not a closure) so torch.topk's k
# is static; the pallas backend lowers aten.topk to a tallax-style
# divide-and-filter (see test_topk_divide_and_filter_lowering).
_TOPK_TEST_K = 32


@helion.kernel(backend="pallas", static_shapes=True)
def _topk_pallas_kernel(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    b, _v = x.shape
    k = hl.specialize(k)  # static top-k width (num_bins is computed at trace time)
    out_v = torch.empty([b, k], dtype=x.dtype, device=x.device)
    out_i = torch.empty([b, k], dtype=torch.int32, device=x.device)
    for tile_b in hl.tile(b):
        vals, idx = torch.topk(x[tile_b, :], k, dim=-1, largest=True)
        out_v[tile_b, :] = vals
        out_i[tile_b, :] = idx.to(torch.int32)
    return out_v, out_i


@helion.kernel(backend="pallas", static_shapes=True)
def _prefix_sum_pallas_kernel(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    forward = torch.empty_like(x)
    reverse = torch.empty_like(x)
    for _program in hl.grid(1):
        values = x[:]
        forward[:] = torch.cumsum(values, dim=-1, dtype=x.dtype)
        reverse[:] = hl.cumsum(values, dim=-1, reverse=True, dtype=x.dtype)
    return forward, reverse


@helion.kernel(backend="pallas", static_shapes=True)
def _constant_pad_pallas_kernel(x: torch.Tensor) -> torch.Tensor:
    """F.pad -> aten.constant_pad_nd -> jnp.pad on the pallas backend (pad the
    lane dim, mirroring the spec-decode sampler's in-kernel output padding)."""
    rows, cols = x.shape
    out = torch.empty([rows, cols + 128], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        out[tile, :] = torch.nn.functional.pad(x[tile, :], (0, 128), value=0.0)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _constant_pad_neg_inf_pallas_kernel(x: torch.Tensor) -> torch.Tensor:
    """F.pad with a non-finite fill. repr(-inf) is the bare name ``-inf``, which
    is undefined in the generated module, so this must emit ``float('-inf')``."""
    rows, cols = x.shape
    out = torch.empty([rows, cols + 128], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        out[tile, :] = torch.nn.functional.pad(
            x[tile, :], (0, 128), value=float("-inf")
        )
    return out


def _first_true_of(a: object, b: object) -> object:
    """Python's ``or``, called from a kernel."""
    return a or b


# The code of an ``or`` of two symbolic bools: a helper that asks its
# operands, when the code runs, whether Python can decide them.
_OR_OF_BOOLS = r"_or\w* = _helion_or\(\S+, lambda: \S+\)"


@onlyBackends(["triton", "pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallas(TestCase):
    def test_nested_static_value_slices(self) -> None:
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_nested_static_value_slices,
            (x,),
        )
        torch.testing.assert_close(result.cpu(), (x[:128, 128:256] * 2).cpu())

    def test_static_conditional_expression(self) -> None:
        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_static_conditional_expression,
            (x,),
            block_sizes=[128],
        )
        torch.testing.assert_close(result.cpu(), torch.cat((x, -x), dim=-1).cpu())

    def test_fixed_integer_tile_extent(self) -> None:
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.float32)
        expected = torch.where(
            torch.arange(256, device=DEVICE)[:, None]
            >= torch.arange(256, device=DEVICE)[None, :],
            torch.ones_like(x),
            0.0,
        )
        _code, result = code_and_output(pallas_fixed_tile_mask, (x,))
        torch.testing.assert_close(result.cpu(), expected.cpu())

    @skipIfPallasInterpret("device-side comparison requires a real TPU")
    def test_large_autotune_accuracy_check(self) -> None:
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_chunked_add,
            (x,),
            block_sizes=[128],
        )
        expected = x + 1.0

        _chunked_assert_close(
            result,
            expected,
            atol=1e-5,
            rtol=1e-5,
            chunk_size=1024,
            atol_scale="rms",
        )

        incorrect = expected.clone()
        incorrect[-1, -1] += 1.0
        with self.assertRaises(AssertionError):
            _chunked_assert_close(
                result,
                incorrect,
                atol=1e-5,
                rtol=1e-5,
                chunk_size=1024,
            )

    def test_prefix_sum(self) -> None:
        x = torch.arange(256, device=DEVICE, dtype=torch.int32) % 7
        _code, (forward, reverse) = code_and_output(
            _prefix_sum_pallas_kernel,
            (x,),
            block_sizes=[],
        )
        torch.testing.assert_close(forward, torch.cumsum(x, dim=-1).to(x.dtype))
        torch.testing.assert_close(
            reverse,
            torch.flip(torch.cumsum(torch.flip(x, dims=(-1,)), dim=-1), dims=(-1,)).to(
                x.dtype
            ),
        )

    def test_prefix_sum_rejects_unsupported_scan_dtype(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scan(x: torch.Tensor, dtype: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for _program in hl.grid(1):
                out[:] = (torch.cumsum(x[:], dim=-1, dtype=dtype) > 0).to(x.dtype)
            return out

        x = torch.full((256,), 2**30, device=DEVICE, dtype=torch.int32)
        for dtype, expected in [
            (None, r"int64 scans.*dtype=torch\.int32"),
            (torch.float64, "float64 scans"),
        ]:
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(helion.exc.BackendUnsupported, expected),
            ):
                code_and_output(scan, (x, dtype), block_sizes=[])

    def test_cat_columns(self) -> None:
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            pallas_cat_columns,
            (x, y),
            block_sizes=[128],
        )
        self.assertIn("jnp.concatenate((", code)
        torch.testing.assert_close(result.cpu(), torch.cat((x, y), dim=1).cpu())

    def test_repeat_columns(self) -> None:
        x = torch.randn(128, 32, device=DEVICE, dtype=torch.bfloat16)
        _code, result = code_and_output(
            pallas_repeat_columns,
            (x,),
            block_sizes=[128],
        )
        torch.testing.assert_close(result.cpu(), torch.cat([x] * 4, dim=-1).cpu())

    def test_private_local_scratch(self) -> None:
        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_private_local_scratch,
            (x,),
            block_sizes=[],
            pallas_internal_scratch=True,
        )
        torch.testing.assert_close(result.cpu(), (x * 2.0 + 1.0).cpu())

    def test_scalar_selected_panels(self) -> None:
        table = torch.randn(4, 128, 128, device=DEVICE, dtype=torch.float32)
        panel_ids = torch.tensor([2, 0, 3], device=DEVICE, dtype=torch.int32)
        _code, result = code_and_output(
            pallas_scalar_selected_panels,
            (table, panel_ids),
            block_sizes=[],
        )
        torch.testing.assert_close(result.cpu(), (table[panel_ids] + 1.0).cpu())

    def test_rank_reduced_panel_view(self) -> None:
        x = torch.randn(2, 3, 256, 256, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_rank_reduced_panel_view,
            (x,),
            block_sizes=[],
        )
        expected = x[:, :, :, 128:256] + 1.0
        torch.testing.assert_close(result.cpu(), expected.cpu())

    @skipIfPallasInterpret("packed FP4 execution requires a real TPU")
    def test_fp8_fp4_matmul(self) -> None:
        generator = torch.Generator().manual_seed(0)
        m, k, n = 16, 256, 128
        x_cpu = torch.randn(m, k, generator=generator).to(torch.float8_e4m3fn)
        packed_cpu = torch.randint(
            0,
            256,
            (k, n // 2),
            generator=generator,
            dtype=torch.uint8,
        )
        packed = packed_cpu.to(DEVICE)
        weight = torch.empty_like(packed, dtype=torch.float4_e2m1fn_x2)
        weight.copy_(packed.view(dtype=torch.float4_e2m1fn_x2))

        _, result = code_and_output(
            pallas_fp8_fp4_matmul,
            (x_cpu.to(DEVICE), weight, n),
            block_sizes=[16, 128, 256],
        )

        codes = torch.stack(
            (packed_cpu & 0x0F, (packed_cpu >> 4) & 0x0F), dim=-1
        ).reshape(k, n)
        magnitude = codes & 0x07
        decoded = torch.where(
            magnitude < 4,
            magnitude.float() * 0.5,
            torch.where(
                magnitude < 6,
                magnitude.float() - 2,
                magnitude.float() * 2 - 8,
            ),
        )
        decoded = torch.where((codes & 0x08) == 0, decoded, -decoded)
        expected = x_cpu.float() @ decoded
        actual = result.cpu().float()
        difference = (actual - expected).abs()
        relative_mean = difference.mean() / expected.abs().mean().clamp_min(1e-6)
        cosine = torch.nn.functional.cosine_similarity(
            actual.flatten(), expected.flatten(), dim=0
        )
        self.assertLess(relative_mean.item(), 0.01)
        self.assertGreater(cosine.item(), 0.999)

    def test_aligned_dynamic_window_uses_direct_hbm_dma(self) -> None:
        table = torch.randn(8, 512, device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 1, 2, 3], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            pallas_aligned_dynamic_window,
            (table, starts),
            pallas_loop_type="fori_loop",
        )
        expected = torch.stack(
            [table[:, begin : begin + 128] for begin in range(0, 512, 128)]
        )
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_aligned_row_window_uses_direct_hbm_dma(self) -> None:
        x = torch.randn(16, 256, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            pallas_aligned_row_window,
            (x,),
            block_sizes=[8],
        )
        torch.testing.assert_close(result, x[:, :128] + 1)

    @xfailIfPallasTpu("Mosaic cannot prove alignment of single-row BF16 stores")
    def test_dynamic_window_declines_unaligned_1d_dma(self) -> None:
        table = torch.randn(512, device=DEVICE, dtype=torch.bfloat16)
        starts = torch.tensor([0, 1], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            pallas_bf16_dynamic_window_1d,
            (table, starts),
            pallas_loop_type="fori_loop",
        )
        expected = torch.stack((table[:128], table[128:256]))
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_dynamic_window_declines_scaled_add(self) -> None:
        table = torch.randn(8, 512, device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 1], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            pallas_scaled_add_dynamic_window,
            (table, starts),
            pallas_loop_type="fori_loop",
        )
        lanes = torch.arange(128, device=DEVICE)
        expected = torch.stack((table[:, lanes], table[:, 256 + lanes]))
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_dynamic_begin_fixed_extent(self) -> None:
        x = torch.randn(256, 8, 128, device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([3], device=DEVICE, dtype=torch.int32)
        for extent in (128, 127):
            with self.subTest(extent=extent):
                _, result = code_and_output(
                    pallas_fixed_dynamic_window,
                    (x, starts, extent),
                    block_sizes=[16],
                    pallas_loop_type="fori_loop",
                )
                expected = x[3 : 3 + extent].sum(dim=0, keepdim=True)
                torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @skipIfPallasInterpret("dynamic HBM DMA offsets require a real TPU")
    def test_aligned_dynamic_window_prefetch(self) -> None:
        table = torch.randn(8, 512, device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 1, 2, 3], device=DEVICE, dtype=torch.int32)
        expected = torch.stack(
            [table[:, begin : begin + 128] for begin in range(0, 512, 128)]
        )

        for loop_type in ("fori_loop", "unroll"):
            with self.subTest(pallas_loop_type=loop_type):
                _, result = code_and_output(
                    pallas_prefetched_aligned_dynamic_window,
                    (table, starts),
                    pallas_load_buffer_count=[2, 1],
                    pallas_loop_type=loop_type,
                )
                torch.testing.assert_close(result.cpu(), expected.cpu())

    @skipIfPallasInterpret("dynamic HBM DMA offsets require a real TPU")
    def test_two_aligned_dynamic_windows(self) -> None:
        table = torch.randn(8, 640, device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 1, 2, 3], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(pallas_two_aligned_dynamic_windows, (table, starts))
        expected = torch.stack(
            [
                table[:, begin : begin + 128] + table[:, begin + 128 : begin + 256]
                for begin in range(0, 512, 128)
            ]
        )
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_computed_static_slice(self) -> None:
        x = torch.randn(128, 256, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            pallas_computed_static_slice,
            (x,),
            block_sizes=[128],
        )
        expected = (x + 1).reshape(128, 4, 64)[:, 1:3, :].reshape(128, 128)
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_loaded_static_slice(self) -> None:
        x = torch.randn(128, 256, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            pallas_loaded_static_slice,
            (x,),
            block_sizes=[128],
        )
        torch.testing.assert_close(result.cpu(), x[:, 64:192].cpu())

    def test_shifted_modulo_preserves_expression_precedence(self) -> None:
        x = torch.randn(5, 128, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            pallas_shifted_modulo_row_index,
            (x,),
            pallas_loop_type="unroll",
        )
        torch.testing.assert_close(result.cpu(), x[[3, 0, 1, 2]].cpu())

    def test_shifted_floor_divide_preserves_expression_precedence(self) -> None:
        x = torch.randn(4, 128, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            pallas_shifted_floor_divide_row_index,
            (x,),
            pallas_loop_type="unroll",
        )
        torch.testing.assert_close(result.cpu(), x[[0, 1, 1, 2]].cpu())

    def test_a_float_argument_is_rounded_and_compared_as_python_does(self) -> None:
        # ``math.floor(s)`` of a float argument was ``s``: the argument's
        # symbol was named as an integer.  Kept, the rounding is ``jnp``'s,
        # where Inductor's printer calls a Triton helper, and stays a float:
        # a whole float from 2**31, right before, does not fit an int32.
        # A fixed config: the direct calls below would autotune without one.
        config = helion.Config(block_sizes=[8])
        kernel = helion.kernel(
            rounded_and_compared, backend="pallas", static_shapes=True, config=config
        )
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        # A PyTorch that keeps one of these roundings of an integer symbol
        # did not drop it: the kernel ended in a NameError (Inductor's Triton
        # text) there, and is refused by name.
        dropped = all(pytorch_drops(r) for r in (FloorToInt, CeilToInt, TruncToInt))
        kept = r"'pallas'.*scalar expression \w+ToInt\(s\)"
        if dropped:
            # One compiled kernel for every value: a float argument is in no
            # key.
            code, _ = code_and_output(kernel, (x, FLOAT_ARGUMENTS[0]), block_sizes=[8])
            self.assertIn("jnp.floor(s)", code)
            for s in (*FLOAT_ARGUMENTS, *LARGE_WHOLE_ARGUMENTS):
                torch.testing.assert_close(
                    kernel(x, s), rounded_and_compared_in_python(x, s), rtol=0, atol=0
                )
        else:
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, kept):
                code_and_output(kernel, (x, FLOAT_ARGUMENTS[0]), block_sizes=[8])
        # ``round(s)`` was ``libdevice.llrint(s)``, a NameError when the
        # kernel ran: SymPy never dropped it, and it stays an error, by
        # name.
        kernel = helion.kernel(
            rounded_to_the_nearest,
            backend="pallas",
            static_shapes=True,
            config=config,
        )
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            r"'pallas'.*scalar expression RoundToInt\(s\)",
        ):
            code_and_output(kernel, (x, HALFWAY_ARGUMENTS[0]), block_sizes=[8])
        # A rounding's zero is the integer's +0.0: ``jnp.ceil(-0.25)`` is
        # -0.0, whose reciprocal is -inf.  Equal values do not show it.
        kernel = helion.kernel(
            rounded_stored_and_inverted,
            backend="pallas",
            static_shapes=True,
            config=config,
        )
        if not dropped:
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, kept):
                code_and_output(kernel, (x, ZERO_ROUNDED_ARGUMENTS[0]), block_sizes=[8])
            return
        code, _ = code_and_output(
            kernel, (x, ZERO_ROUNDED_ARGUMENTS[0]), block_sizes=[8]
        )
        self.assertIn("jnp.where(jnp.ceil(s) == 0, 0.0, jnp.ceil(s))", code)
        for s in ZERO_ROUNDED_ARGUMENTS:
            result = kernel(x, s)
            expected = rounded_stored_and_inverted_in_python(x, s)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(torch.signbit(result), torch.signbit(expected)))

    def test_an_integer_tensor_refuses_a_rounding_of_a_float_argument(self) -> None:
        # The rounding is an integer to type propagation and stays a float in
        # the text, and a tensor of integers has no right way to take that
        # float: an int32 ref refuses it (JAX's "Invalid dtype for `swap`"
        # when the kernel ran); converted, the floor of -2.5 is 0 in a uint8,
        # where eager's -3 is 253; and arithmetic over it, the atomic's sum
        # with the elements too, is float32 arithmetic, which has lost the
        # integers past 2**24.  The kernel is refused by name.  (Under a
        # PyTorch that keeps the floor of an integer symbol it is refused
        # for the rounding itself, the error that it ended in before.)
        config = helion.Config(block_sizes=[8])
        for dtype in (torch.int32, torch.uint8):
            x = torch.arange(8, device=DEVICE, dtype=dtype)
            refusal = r"'pallas'.*scalar expression FloorToInt\(s\)"
            if pytorch_drops(FloorToInt):
                refusal = (
                    "'pallas'.*scalar expression .* for a tensor of "
                    f"{dtype}.*host statement"
                )
            for fn in (
                rounded_into_integers,
                rounding_arithmetic_into_integers,
                floor_added,
            ):
                kernel = helion.kernel(
                    fn, backend="pallas", static_shapes=True, config=config
                )
                with (
                    self.subTest(kernel=fn.__name__, dtype=dtype),
                    self.assertRaisesRegex(helion.exc.BackendUnsupported, refusal),
                ):
                    kernel(x, 2.5)
            # The way out: the rounding that a host statement computes is the
            # host's integer, a kernel argument, exact past 2**24 as well.
            kernel = helion.kernel(
                host_floor_into_integers,
                backend="pallas",
                static_shapes=True,
                config=config,
            )
            for s in (2.5, 7.0) if dtype == torch.uint8 else (2.5, -2.5, 2.0**24 + 1):
                with self.subTest(kernel="host_floor_into_integers", dtype=dtype, s=s):
                    result = kernel(x, s)
                    self.assertEqual(result.dtype, dtype)
                    self.assertTrue(
                        torch.equal(result, host_floor_into_integers_in_python(x, s))
                    )

    def test_truncation_of_a_quotient_and_a_remainder(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)

        def parity(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + math.trunc(s % r) % 2
            return out

        for fn, cases in (
            (truncated_int_quotient, ((-7, 3, -2),)),
            (truncated_float_remainder, ((7.5, 2.0, 1), (2**32 + 0.5, 2.0**33, 2**32))),
            (parity, ((2**32 + 1.5, 2.0**33, 1), (7.5, -3.0, 1))),
        ):
            kernel = helion.kernel(
                fn,
                backend="pallas",
                static_shapes=True,
                config=helion.Config(block_sizes=[8]),
            )
            for a, b, expected in cases:
                torch.testing.assert_close(
                    kernel(x, a, b), x + expected, atol=0, rtol=0
                )

    @parametrize("branch", [False, True])
    def test_arithmetic_after_truncating_a_float_remainder(self, branch: bool) -> None:
        def shifted(
            x: torch.Tensor, s: float, r: float, branch: hl.constexpr
        ) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                if branch:
                    if x[0] > 0:
                        out[tile] = x[tile] + (math.trunc(s % r) + 1)
                else:
                    out[tile] = x[tile] + (math.trunc(s % r) + 1)
            return out

        x = torch.ones(128, device=DEVICE)
        kernel = helion.kernel(
            shifted,
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128]),
        )
        # Cross int32 at the addition and at the launch. Near an fp32
        # midpoint, rounding before the addition changes the result.
        for s, r in (
            (7.5, 2.0),
            (2.0**31 - 1, 2.0**33),
            (2.0**32, 2.0**33),
            (2.0**32 + 256, 2.0**33),
            (-(2.0**32) - 0.5, -(2.0**33)),
            (2.0**53 + 2**29, 2.0**54),
            (7.5, -3.0),
        ):
            torch.testing.assert_close(
                kernel(x, s, r, branch), x + (math.trunc(s % r) + 1), atol=0, rtol=0
            )
        if branch:
            torch.testing.assert_close(
                kernel(-x, 1.0, 0.0, branch), torch.zeros_like(x)
            )
        else:
            with self.assertRaises(ZeroDivisionError):
                kernel(x, 1.0, 0.0, branch)

    def test_rounded_integer_operands_of_float_fills_and_stores(self) -> None:
        def fills(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
            out = torch.empty((4, x.size(0)), dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                k = math.trunc(s % r) + 1
                out[0, tile] = k
                out[1, tile] = hl.full([tile], k, dtype=x.dtype)
                out[2, tile] = x[tile].masked_fill(x[tile] > 0, k)
                out[3, tile] = x[tile] + ((k * 2 - 1) % 7)
            return out

        x = torch.ones(128, device=DEVICE)
        kernel = helion.kernel(
            fills,
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128]),
        )
        for s in (7.5, 2.0**32 + 256, 2.0**53 + 2**29):
            r = 2.0**54
            k = math.trunc(s % r) + 1
            row = torch.full_like(x, k)
            expected = torch.stack([row, row, row, x + ((k * 2 - 1) % 7)])
            torch.testing.assert_close(kernel(x, s, r), expected, atol=0, rtol=0)

    def test_scalar_quotients_under_control_flow(self) -> None:
        def guarded(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                if n > 0:
                    out[tile] = x[tile] + math.trunc(n / m)
                else:
                    out[tile] = x[tile]
            return out

        x = torch.ones(8, device=DEVICE)
        kernel = helion.kernel(
            guarded,
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[8]),
        )
        torch.testing.assert_close(kernel(x, 7, 3), x + 2)
        torch.testing.assert_close(kernel(x, -7, 0), x)
        with self.assertRaises(ZeroDivisionError):
            kernel(x, 7, 0)

        # Only the device can decide this predicate. A bad divisor must
        # not fail while preparing the arguments of a skipped branch.
        device_guard = helion.kernel(
            conditional_quotient,
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[8]),
        )
        torch.testing.assert_close(device_guard(x, 7, 3), x + 2)
        torch.testing.assert_close(device_guard(-x, 7, 0), -x)

    def test_negative_block_quotients(self) -> None:
        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        kernel = helion.kernel(
            negative_block_quotient,
            backend="pallas",
            static_shapes=True,
            config=helion.Config(),
        )
        torch.testing.assert_close(
            kernel(x), torch.stack([x - 1] * 5 + [x - 5]), atol=0, rtol=0
        )

    def test_a_scalar_function_without_a_pallas_form_is_refused(self) -> None:
        # ``round(s, 1)`` would be Inductor's Triton text, a NameError when
        # the kernel runs.
        kernel = helion.kernel(
            rounded_to_a_decimal, backend="pallas", static_shapes=True
        )
        x = torch.zeros(8, device=DEVICE)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "'pallas'.*scalar expression RoundDecimal"
        ):
            code_and_output(kernel, (x, 0.85), block_sizes=[8])
        # ``s // 0.1`` is the floor of the rounded quotient, one above
        # Python's result where that quotient rounds up to a whole number.
        # It raised NameError here, and stays an error rather than compute
        # that.
        kernel = helion.kernel(
            floor_of_a_quotient, backend="pallas", static_shapes=True
        )
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "'pallas'.*scalar expression FloorToInt"
        ):
            code_and_output(kernel, (x, 1.0), block_sizes=[8])
        # So does every rounding that was Inductor's Triton text here: of a
        # float quotient (float32's ``0.7 / 0.1`` is 7.0, which
        # ``math.trunc`` keeps where Python has 6), of an int times a float,
        # of a quotient of ints, and ``round``.
        for fn, scalars, expression in REFUSED_ROUNDINGS:
            kernel = helion.kernel(fn, backend="pallas", static_shapes=True)
            with (
                self.subTest(kernel=fn.__name__),
                self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    rf"'pallas'.*scalar expression {expression}\(",
                ),
            ):
                code_and_output(kernel, (x, *scalars), block_sizes=[8])

    def test_float_floor_division_keeps_inductors_lowering(self) -> None:
        # Eager's algorithm divides the dividend less its remainder, and XLA
        # compiles a division by a constant as a product with its
        # reciprocal: ``-1469924.75 // 0.1`` came out one below eager's
        # -14699248 that way, where the floor of the quotient is right.
        # KNOWN_GAPS.md, float-floor-division-on-pallas-tileir-flydsl.
        @helion.kernel(backend="pallas", static_shapes=True)
        def floor_divided(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] // 0.1
            return out

        # Quotients with no whole number near them.
        x = torch.full((8, 128), 2.55, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(floor_divided, (x,), block_sizes=[8, 128])
        self.assertIn("jnp.floor(", code)
        self.assertNotIn("jnp.fmod(", code)
        torch.testing.assert_close(result, x // 0.1)

    def test_a_16_bit_difference_of_elements_scaled_by_an_argument(self) -> None:
        # Inductor promotes the 0-dim elements with the scalar argument, a
        # 0-dim fp32 value: the fp32 difference is rounded to the tensor's
        # dtype (the store refused an fp32 value for a bf16 tensor).
        @helion.kernel(backend="pallas", static_shapes=True)
        def scaled_difference(
            x: torch.Tensor, y: torch.Tensor, scale: float
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                out[i] = torch.sub(x[i], y[i], alpha=scale)
            return out

        x = torch.randn(64, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(64, device=DEVICE, dtype=torch.bfloat16)
        _code, result = code_and_output(scaled_difference, (x, y, 0.5))
        self.assertEqual(result.dtype, torch.bfloat16)
        # Half a bf16 value and its difference from another are exact in fp32.
        expected = (x.float() - 0.5 * y.float()).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)

    def test_rsqrt_uses_native_lax_op(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def rsqrt_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = torch.rsqrt(x[tile])
            return out

        x = torch.rand(8, 128, device=DEVICE, dtype=torch.float32) + 0.1
        code, result = code_and_output(rsqrt_kernel, (x,), block_sizes=[8, 128])
        torch.testing.assert_close(result, torch.rsqrt(x))
        self.assertIn("lax.rsqrt", code)
        self.assertNotIn("jnp.sqrt", code)

    def test_constant_powers_keep_the_tile_shape(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def powers(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**0
                out[1, tile] = 1**v
                out[2, tile] = (v**0).sum()
            return out

        for dtype in (torch.float32, torch.int32):
            with self.subTest(dtype=dtype):
                x = torch.arange(128, dtype=dtype, device=DEVICE)
                _code, result = code_and_output(powers, (x,), block_sizes=[128])
                expected = torch.stack((x**0, 1**x, torch.full_like(x, 128)))
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_scalar_exponent_powers_follow_eagers_table(self) -> None:
        """Eager picks a kernel by a scalar exponent: rsqrt for -0.5 and
        ``1 / (x * x)`` for -2, which are not ``pow`` of that exponent at a
        zero, at -inf and where the square overflows.  An exponent that is
        no -0.5 until it is rounded (a float argument in fp32, a literal in
        bf16) is a ``pow``."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def powers(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**-0.5
                out[1, tile] = v**-2
                out[2, tile] = v**p
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def rounded(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**0.501
                out[1, tile] = v**-0.4999
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def copied(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                q = p
                out[0, tile] = x[tile] ** q
                out[1, tile] = x[tile] ** (p * (tile.begin + 1))
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def beyond_fp32(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** 1e39
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def zero_and_half(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**1e-50
                out[1, tile] = v**0.5
            return out

        inf, nan = math.inf, math.nan
        operands = [-0.0, 0.0, -inf, inf, nan, 4.0, 0.25, 2e19]
        rsqrt = [-inf, inf, nan, 0.0, nan, 0.5, 2.0, 2.2360679e-10]
        pow_of_minus_half = [inf, inf, 0.0, 0.0, nan, 0.5, 2.0, 2.2360679e-10]
        pow_of_half = [0.0, 0.0, inf, inf, nan, 2.0, 0.5, 4.4721359e9]
        reciprocal_of_square = [inf, inf, 0.0, 0.0, nan, 0.0625, 16.0, 0.0]

        # A real TPU's ``pow`` loses accuracy as ``|p * log(x)|`` grows:
        # 1.24e-6 relative at 2e19 ** -0.5 (``|p * log(x)|`` about 22) in
        # CI's TPU job, about what ``exp(p * log(x))`` in fp32 loses there.
        pow_rtol = 1e-6 if is_pallas_interpret() else 4e-6

        def check(row: torch.Tensor, expected: list[float], rtol: float) -> None:
            want = torch.tensor(expected, dtype=row.dtype)
            got = row[: len(expected)].cpu()
            torch.testing.assert_close(got, want, rtol=rtol, atol=0, equal_nan=True)
            # assert_close takes -0.0 for +0.0.
            self.assertEqual(
                torch.signbit(got)[~want.isnan()].tolist(),
                torch.signbit(want)[~want.isnan()].tolist(),
            )

        x = torch.ones(128, device=DEVICE, dtype=torch.float32)
        x[: len(operands)] = torch.tensor(operands)
        _code, result = code_and_output(powers, (x, -0.5), block_sizes=[128])
        check(result[0], rsqrt, 1e-6)
        check(result[1], reciprocal_of_square, 1e-6)
        check(result[2], rsqrt, 1e-6)
        # The host compares the double: -0.5000000001 is -0.5 in fp32.
        _code, result = code_and_output(powers, (x, -0.5000000001), block_sizes=[128])
        check(result[2], pow_of_minus_half, pow_rtol)
        # A copy of the argument made in the device loop is the argument.  A
        # scalar that the device loop computes (the argument times 1, with
        # one tile) is fp32 there and selects no root: a pow for the double
        # beside -0.5, as eager has, and for -0.5 itself, as it was.
        _code, result = code_and_output(copied, (x, -0.5), block_sizes=[128])
        check(result[0], rsqrt, 1e-6)
        check(result[1], pow_of_minus_half, pow_rtol)
        _code, result = code_and_output(copied, (x, -0.5000000001), block_sizes=[128])
        check(result[0], pow_of_minus_half, pow_rtol)
        check(result[1], pow_of_minus_half, pow_rtol)

        code, result = code_and_output(
            rounded, (x.to(torch.bfloat16),), block_sizes=[128]
        )
        # On TPU a bf16 logarithm here gave 2**32 for 4.47e9. The
        # interpreter was already accurate, so check the computation dtype
        # too. Both literals round in bf16 before the fp32 power.
        for exponent in ("0.5", "-0.5"):
            self.assertRegex(
                code,
                r"(\w+) = lax.convert_element_type\(v, jnp.float32\)\s+"
                rf"(\w+) = jnp.array\({re.escape(exponent)}, dtype=jnp.float32\)\s+"
                r"(\w+) = jnp.power\(\1, \2\)\s+"
                r"\w+ = lax.convert_element_type\(\3, jnp.bfloat16\)",
            )
        check(result[0], pow_of_half, 1e-2)
        check(result[1], pow_of_minus_half, 1e-2)

        # The table is that of eager's CUDA kernel.  On another device an
        # fp16 power has no kernel but pow (eager's CPU kernel): -0.5 is no
        # rsqrt, as a literal or as an argument, and -2 is the product of
        # two reciprocals, as it was, where the square of 300 overflows.  The
        # fp16 kernels run under the interpreter only: a real TPU's Mosaic
        # loads no float16 vector ("Invalid vector type for load" at the load
        # of ``x``, which these kernels make at upstream main too).
        narrow = torch.ones(128, device=DEVICE, dtype=torch.float16)
        narrow[:8] = torch.tensor([-0.0, 0.0, -inf, inf, nan, 4.0, 0.25, 300.0])
        minus_half = [inf, inf, 0.0, 0.0, nan, 0.5, 2.0, 0.057735]
        if is_pallas_interpret():
            _code, result = code_and_output(powers, (narrow, -0.5), block_sizes=[128])
            check(result[0], minus_half, 2e-3)
            check(result[1], [inf, inf, 0.0, 0.0, nan, 0.0625, 16.0, 1.1111e-5], 5e-3)
            check(result[2], minus_half, 2e-3)
        # The fp32 rows below are subtests, so that one which a real TPU
        # computes otherwise does not hide the others: they are its ``pow``
        # and ``sqrt`` at zeros, infinities and NaN.
        # ... and an fp32 power takes an exponent beyond the largest fp32
        # value, an infinity to its pow, where the CUDA kernel raises.
        with self.subTest(kernel="beyond_fp32"):
            _code, result = code_and_output(beyond_fp32, (x,), block_sizes=[128])
            check(result, [0.0, 0.0, inf, inf, nan, inf, 0.0, inf], 0)
        # A literal that the dtype rounds to zero is eager's pow(x, 0.0): one
        # for every x, computed from the tile. 0.5 is the root
        # at fp32, and eager's CPU pow at fp16: +0.0 and +inf at -0.0 and
        # -inf.
        with self.subTest(kernel="zero_and_half"):
            _code, result = code_and_output(zero_and_half, (x,), block_sizes=[128])
            with self.subTest(row="x ** 1e-50"):
                check(result[0], [1.0] * 8, 0)
            with self.subTest(row="x ** 0.5"):
                check(
                    result[1], [-0.0, 0.0, nan, inf, nan, 2.0, 0.5, 4.4721359e9], 1e-6
                )
        if is_pallas_interpret():
            _code, result = code_and_output(zero_and_half, (narrow,), block_sizes=[128])
            check(result[0], [1.0] * 8, 0)
            check(result[1], [0.0, 0.0, inf, inf, nan, 2.0, 0.5, 17.3205], 2e-3)

    def test_ldexp_rounds_the_power_before_promoting_the_product(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scaled(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.ldexp(x[tile], n[tile])
            return out

        # A half power overflows at 16 even when the eventual product
        # fits. A bf16 power of 0.5 is rounded even in an fp32 product.
        single, half, bf16 = torch.float32, torch.float16, torch.bfloat16
        pairs = [
            (single, bf16),
            (bf16, single),
            (torch.int32, single),
            (torch.int32, torch.int32),
        ]
        if is_pallas_interpret():
            # TPU Mosaic cannot load float16 vectors.
            pairs += [(single, half), (half, single), (bf16, half), (half, half)]
        for dtype, exponent_dtype in pairs:
            with self.subTest(x=dtype, n=exponent_dtype):
                x = torch.tensor([0.5, 0.75, -1.5, 3.0], dtype=dtype).repeat(32)
                n = torch.tensor([16.0, 0.5, 1.5, -2.0], dtype=exponent_dtype).repeat(
                    32
                )
                expected = torch.ldexp(x, n)
                args = (
                    x.to(DEVICE),
                    n.to(DEVICE),
                    torch.empty_like(expected, device=DEVICE),
                )
                _code, result = code_and_output(scaled, args, block_sizes=[128])
                torch.testing.assert_close(result.cpu(), expected, rtol=4e-6, atol=0)

    @skipIfPallasTpu("Mosaic cannot load float16 vectors")
    def test_ldexp_promotes_a_scalar_exponent_before_broadcast(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scaled(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.ldexp(x[tile], n[0])
            return out

        # An fp16 base and bf16 exponent give an fp32 power, in either
        # order. Eager on CPU keeps that scalar in fp32 for the product.
        for dtype, exponent_dtype in (
            (torch.float16, torch.bfloat16),
            (torch.bfloat16, torch.float16),
        ):
            x = torch.full((128,), 0.5, dtype=dtype, device=DEVICE)
            n = torch.full((1,), 16.0, dtype=exponent_dtype, device=DEVICE)
            _code, result = code_and_output(scaled, (x, n), block_sizes=[128])
            torch.testing.assert_close(result, torch.ldexp(x, n[0]), rtol=0, atol=0)

    def test_a_power_by_a_float_that_both_arms_assign_compiles(self) -> None:
        """A float power by a name that both arms of a branch of the device
        loop assign is a power by a scalar of the device loop, as it was:
        the CuTe backend refuses the form, which it never compiled, and the
        backends that compiled it keep it."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def power(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment(choices=(0.5, 1.5)))
                e = h
                if tile.begin < 128:
                    e = e + 0.5
                else:
                    e = e + 1.0
                out[tile] = x[tile] ** e
            return out

        x = torch.linspace(0.5, 4.0, 256, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(power, (x,), block_sizes=[128], h=0.5)
        exponent = torch.full_like(x, 1.0)
        exponent[128:] = 1.5
        torch.testing.assert_close(result, x**exponent, rtol=1e-6, atol=0)

    def test_host_exponent_the_dtype_cannot_hold_raises_as_eager(self) -> None:
        """Eager converts a scalar exponent to the dtype of the power and
        raises when the dtype cannot hold it.  For an argument of the kernel
        the host function does; an infinity converts."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def power(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** p
            return out

        x = torch.full([128], 2.0, device=DEVICE, dtype=torch.bfloat16)
        message = "value cannot be converted to type c10::BFloat16 without overflow"
        if DEVICE.type == "tpu":
            # Eager's pow on a TPU converts no float exponent: neither it nor
            # the host function raises, and the kernel computes eager's power.
            _code, result = code_and_output(power, (x, 1e39), block_sizes=[128])
            self.assertTrue(torch.equal(result.cpu(), (x**1e39).cpu()))
        else:
            with self.assertRaisesRegex(RuntimeError, message):
                x**1e39
            with self.assertRaisesRegex(RuntimeError, message):
                code_and_output(power, (x, 1e39), block_sizes=[128])
        _code, result = code_and_output(power, (x, math.inf), block_sizes=[128])
        self.assertTrue(torch.equal(result.cpu(), (x**math.inf).cpu()))
        # An fp32 power's exponent is converted by eager's CUDA kernel alone.
        # On another device it is an infinity to the pow, as it was.
        wide = torch.full([128], 2.0, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(power, (wide, 1e39), block_sizes=[128])
        self.assertTrue(bool(torch.isinf(result).all()))

        # A power that a branch guards against the exponent is not reached,
        # and eager does not raise: neither does the host function.
        @helion.kernel(backend="pallas", static_shapes=True)
        def guarded(x: torch.Tensor, p: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                if p < 1000.0:
                    out[tile] = x[tile] ** p
                else:
                    out[tile] = x[tile]
            return out

        _code, result = code_and_output(guarded, (x, 1e39), block_sizes=[128])
        self.assertTrue(torch.equal(result.cpu(), x.cpu()))
        _code, result = code_and_output(guarded, (x, 3.0), block_sizes=[128])
        self.assertTrue(torch.equal(result.cpu(), (x**3.0).cpu()))

    def test_integer_powers_match_eager(self) -> None:
        """An integer power whose exponent is no literal is eager's kernel:
        square and multiply over the bits of the exponent, wrapping as the
        dtype does, and for a negative exponent 1, -1 or 0 by the base.  An
        argument of the kernel as the exponent has eager's errors, raised by
        the host function.  A base that the dtype wraps to 1, and ``True``,
        give ones in the shape of their tile."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def powers(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                w = y[tile]
                out[0, tile] = v**w
                out[1, tile] = 3**w
                out[2, tile] = (-2) ** w
                # A base that an int8 tensor wraps to 44.
                out[3, tile] = 300**w
                # 1 or -1, for a negative exponent too.
                out[4, tile] = (-1) ** w
                # A base that an int8 tensor wraps to 1.
                out[5, tile] = 257**w
                out[6, tile] = True**w
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def by_arguments(x: torch.Tensor, base: int, exponent: int) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**exponent
                out[1, tile] = base**v
            return out

        # A bool argument is an exponent or a base of 0 or 1.
        @helion.kernel(backend="pallas", static_shapes=True)
        def by_a_flag(x: torch.Tensor, flag: bool) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                out[0, tile] = v**flag
                out[1, tile] = flag**v
            return out

        def same_powers(
            result: torch.Tensor,
            rows: list[tuple[str, object, object, torch.Tensor]],
        ) -> None:
            # Each row: its name, its base and its exponent (a host tensor or a
            # number) and eager's power of them on the host.
            got = result.cpu()
            expected = torch.stack([want for *_, want in rows])
            if torch.equal(got, expected):
                return

            def at(value: object, i: int) -> int:
                return int(value[i]) if isinstance(value, torch.Tensor) else int(value)

            report = []
            for row, (name, base, exponent, want) in enumerate(rows):
                wrong = (got[row] != want).nonzero().flatten()
                if wrong.numel():
                    i = int(wrong[0])
                    report.append(
                        f"{name}: {wrong.numel()} of {want.numel()} wrong, first "
                        f"{at(base, i)} ** {at(exponent, i)} = {int(got[row, i])}, "
                        f"eager {int(want[i])}"
                    )
            self.fail("; ".join(report))

        exponents = [0, 1, 2, 3, 5, 7, 8, 31, 100, 127, -1, -2, -3, -127, -128, 64]
        # Mosaic does not compile the int8 kernels on a real TPU ("Only
        # vector<i16> and vector<i32> are supported, but got 'i8'"): their
        # 8-bit vector arithmetic is no form of the TPU's.
        dtypes = (torch.int8, torch.int32) if is_pallas_interpret() else (torch.int32,)
        for dtype in dtypes:
            # Every int8 base (and the same values as int32) with exponents
            # at each case of the kernel: 4096 elements.
            x, y = torch.cartesian_prod(
                torch.arange(-128, 128, dtype=dtype, device=DEVICE),
                torch.tensor(exponents, dtype=dtype, device=DEVICE),
            ).unbind(1)
            _code, result = code_and_output(powers, (x, y), block_sizes=[128])
            self.assertEqual(result.dtype, dtype)
            # Eager's powers of host copies: the device's eager may compute
            # its own (a TPU's).
            xc, yc = x.cpu(), y.cpu()
            rows = [
                ("x ** y", xc, yc, xc**yc),
                ("3 ** y", 3, yc, 3**yc),
                ("(-2) ** y", -2, yc, (-2) ** yc),
                ("300 ** y", 300, yc, 300**yc),
                ("(-1) ** y", -1, yc, (-1) ** yc),
                ("257 ** y", 257, yc, 257**yc),
                ("True ** y", True, yc, True**yc),
            ]
            same_powers(result, rows)
            for flag in (True, False):
                _code, result = code_and_output(by_a_flag, (x, flag), block_sizes=[128])
                same_powers(
                    result,
                    [
                        (f"x ** {flag}", xc, flag, xc**flag),
                        (f"{flag} ** x", flag, xc, flag**xc),
                    ],
                )
            _code, result = code_and_output(
                by_arguments, (x, 300, 7), block_sizes=[128]
            )
            same_powers(
                result, [("x ** 7", xc, 7, xc**7), ("300 ** x", 300, xc, 300**xc)]
            )
            with self.assertRaisesRegex(RuntimeError, "negative integer powers"):
                code_and_output(by_arguments, (x, 3, -1), block_sizes=[128])
        with self.assertRaisesRegex(RuntimeError, "int8_t without overflow"):
            code_and_output(by_arguments, (x.to(torch.int8), 3, 128), block_sizes=[128])

    def test_a_bool_power_by_a_bool_of_the_loop_matches_eager(self) -> None:
        """A bool tensor to a bool that the device loop computes is the
        tensor or ones by that bool, and eager has no check of such an
        exponent.  The form compiled here before the checks of a power's
        scalar and keeps compiling: its refusal is that of the backends on
        which it never compiled (``Backend.refuses_bool_power_by_loop_bool``).
        An integer tensor by such a scalar has eager's checks, and is
        refused."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def by_a_flag_of_the_loop(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] ** (n + n > 4)
            return out

        x = torch.arange(256, device=DEVICE) % 3 == 0
        for n in (3, 1):
            _code, result = code_and_output(
                by_a_flag_of_the_loop, (x, n), block_sizes=[128]
            )
            self.assertEqual(result.dtype, torch.bool)
            self.assertTrue(torch.equal(result.cpu(), (x ** (n + n > 4)).cpu()))
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "computed in the device loop"
        ):
            code_and_output(
                by_a_flag_of_the_loop, (x.to(torch.int32), 3), block_sizes=[128]
            )

    def test_slice_addressing_classification(self) -> None:
        """_slice_addressing: major dim -> DIRECT; f32 single-lane-tile sublane
        -> DIRECT; bf16 / wide-lane / unknown-lane sublane -> ALIGNED."""
        from helion._compiler.pallas.backend import SliceAddressing as SA
        from helion._compiler.pallas.backend import _slice_addressing as classify

        f32_2d = torch.empty(16, 128, dtype=torch.float32)
        bf16_2d = torch.empty(16, 128, dtype=torch.bfloat16)
        f32_3d = torch.empty(4, 16, 128, dtype=torch.float32)

        # major (leading) dim -> DIRECT regardless of the lane block
        self.assertIs(classify(f32_3d, 0, 128), SA.DIRECT)
        self.assertIs(classify(f32_3d, 0, None), SA.DIRECT)

        # sublane dim, f32, lane block <= 128 -> DIRECT (single lane tile)
        self.assertIs(classify(f32_2d, 0, 128), SA.DIRECT)
        self.assertIs(classify(f32_3d, 1, 128), SA.DIRECT)
        # sublane dim, f32, lane block > 128 -> ALIGNED (spans >1 lane tile)
        self.assertIs(classify(f32_2d, 0, 256), SA.ALIGNED)
        # sublane dim, f32, unknown lane block -> ALIGNED (conservative)
        self.assertIs(classify(f32_2d, 0, None), SA.ALIGNED)
        # sublane dim, bf16 -> ALIGNED regardless of the lane block
        self.assertIs(classify(bf16_2d, 0, 128), SA.ALIGNED)

    def test_estimate_pallas_vmem_bytes(self) -> None:
        """VMEM OOM: Tests that block sizes and dtypes (fp32, bf16) are correctly estimated."""

        # Test 1: float32 (4 bytes per element)
        # 3 tensors * 2048 * 4096 * 4 bytes * 2 (multiplier) = ~201.3MB (OOM)
        args_f32 = (
            torch.randn(2048, 4096, device=DEVICE, dtype=torch.float32),
            torch.randn(2048, 4096, device=DEVICE, dtype=torch.float32),
        )
        with self.assertRaisesRegex(
            RuntimeError,
            r"Ran out of memory in memory space vmem.*Estimated [0-9.]+MB exceeds",
        ):
            code_and_output(pallas_add_2d, args_f32, block_sizes=[2048, 4096])

        # Test 2: bfloat16 (2 bytes per element)
        # 3 tensors * 1024 * 4096 * 2 bytes * 2 (multiplier) = ~50.3MB (Passes safely under 64MB)
        args_bf16 = (
            torch.randn(1024, 4096, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(1024, 4096, device=DEVICE, dtype=torch.bfloat16),
        )
        try:
            code_and_output(pallas_add_2d, args_bf16, block_sizes=[1024, 4096])
        except Exception as e:
            if "Ran out of memory in memory space vmem" in str(e):
                self.fail(f"bfloat16 incorrectly threw VMEM OOM: {e}")

    def test_estimate_pallas_vmem_bytes_excludes_hbm_specs(self) -> None:
        """Both legacy and current JAX HBM BlockSpecs consume no VMEM."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        from helion.runtime.pallas.launcher import _estimate_pallas_vmem_bytes

        args = (
            torch.empty(1, dtype=torch.float32),
            torch.empty(1, dtype=torch.float32),
        )
        for memory_space in (pl.ANY, pltpu.HBM):
            with self.subTest(memory_space=memory_space):
                spec = pl.BlockSpec(block_shape=(2048, 4096), memory_space=memory_space)
                estimated = _estimate_pallas_vmem_bytes(
                    pl,
                    pltpu,
                    [spec],
                    spec,
                    None,
                    args,
                    [0],
                    [1],
                    None,
                )
                self.assertEqual(estimated, 0)

        vmem_spec = pl.BlockSpec(block_shape=(8, 128), memory_space=pltpu.VMEM)
        estimated = _estimate_pallas_vmem_bytes(
            pl,
            pltpu,
            [vmem_spec],
            None,
            None,
            args,
            [0],
            [],
            None,
        )
        self.assertEqual(estimated, 8 * 128 * 4 * 2)

    def test_estimate_pallas_vmem_bytes_counts_vmem_scratch(self) -> None:
        """VMEM scratch (fori_loop / DMA buffers) counts; DMA semaphores do not."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp

        from helion.runtime.pallas.launcher import _estimate_pallas_vmem_bytes

        estimated = _estimate_pallas_vmem_bytes(
            pl,
            pltpu,
            None,
            None,
            [
                pltpu.VMEM((4096, 2048), jnp.float32),
                pltpu.VMEM((2, 4096, 2048), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
            (),
            [],
            [],
            None,
        )
        self.assertEqual(estimated, 3 * 4096 * 2048 * 4)

    def test_vmem_check_counts_fori_loop_dma_buffers(self) -> None:
        """fori_loop inputs stay in HBM; their VMEM DMA buffers must still count."""
        # Two inputs, two 2048x2048 fp32 DMA buffers each = 128MB of scratch.
        args = (
            torch.randn(2048, 4096, device=DEVICE, dtype=torch.float32),
            torch.randn(2048, 4096, device=DEVICE, dtype=torch.float32),
        )
        with self.assertRaisesRegex(
            RuntimeError,
            r"Ran out of memory in memory space vmem.*Estimated [0-9.]+MB exceeds",
        ):
            code_and_output(
                pallas_inner_loop_add,
                args,
                block_sizes=[2048, 2048],
                pallas_loop_type="fori_loop",
                pallas_load_buffer_count=[2, 2],
            )

    def test_vmem_check_counts_emit_pipeline_buffers(self) -> None:
        """emit_pipeline allocates its block buffers in-kernel; they must count."""
        # x, y and out each get two 2048x2048 fp32 pipeline buffers = 96MB.
        args = (
            torch.randn(2048, 4096, device=DEVICE, dtype=torch.float32),
            torch.randn(2048, 4096, device=DEVICE, dtype=torch.float32),
        )
        code, _ = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[256, 256],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn(f"_pipeline_vmem_bytes={3 * 2 * 256 * 256 * 4}", code)
        with self.assertRaisesRegex(
            RuntimeError,
            r"Ran out of memory in memory space vmem.*Estimated [0-9.]+MB exceeds",
        ):
            code_and_output(
                pallas_inner_loop_add,
                args,
                block_sizes=[2048, 2048],
                pallas_loop_type="emit_pipeline",
            )

    @xfailIfPallasInterpret(
        "torch.float8_e4m3fn has no JAX dtype mapping in interpret mode; "
        "conversion errors before the VMEM check fires"
    )
    def test_estimate_pallas_vmem_bytes_fp8(self) -> None:
        """VMEM OOM at fp8 (1 byte/element)."""
        # 3 tensors * 4096 * 8192 * 1 byte * 2 (multiplier) = ~201.3MB (OOM)
        args_fp8 = (
            torch.randn(4096, 8192, device=DEVICE, dtype=torch.float32).to(
                torch.float8_e4m3fn
            ),
            torch.randn(4096, 8192, device=DEVICE, dtype=torch.float32).to(
                torch.float8_e4m3fn
            ),
        )
        with self.assertRaisesRegex(
            RuntimeError,
            r"Ran out of memory in memory space vmem.*Estimated [0-9.]+MB exceeds",
        ):
            code_and_output(pallas_add_2d, args_fp8, block_sizes=[4096, 8192])

    def test_output_index_remapping_in_pipeline(self) -> None:
        total_elements = 8 * 128 * 128
        x = torch.arange(total_elements, device=DEVICE, dtype=torch.bfloat16).view(
            8, 128, 128
        )
        batch = 2
        heads = 4
        code, result = code_and_output(
            kernel_output_index_remapping,
            (x, batch, heads),
            block_sizes=[32],
            pallas_loop_type="emit_pipeline",
        )
        expected = x.reshape(batch, heads, 128, 128)

        with self.subTest(name="correctness"):
            torch.testing.assert_close(result, expected)

        with self.subTest(name="pipeline_emit"):
            self.assertIn("pltpu.emit_pipeline", code)

        with self.subTest(name="shrunken_blockspec"):
            self.assertIn(
                "pl.BlockSpec((1, 1, _BLOCK_SIZE_1, 128), "
                f"lambda _j: (offset_0 // {heads}, offset_0 % {heads}, _j, 0)",
                code,
            )

        with self.subTest(name="body_vmem_indices"):
            self.assertIn("out_vmem[0, 0, :, :]", code)

    def test_output_index_remapping_in_fori_loop(self) -> None:
        total_elements = 8 * 128 * 128
        x = torch.arange(total_elements, device=DEVICE, dtype=torch.bfloat16).view(
            8, 128, 128
        )
        batch = 2
        heads = 4
        code, result = code_and_output(
            kernel_output_index_remapping,
            (x, batch, heads),
            block_sizes=[32],
            pallas_loop_type="fori_loop",
        )

        with self.subTest(name="correctness"):
            expected = x.reshape(batch, heads, 128, 128)
            torch.testing.assert_close(result, expected)

        with self.subTest(name="fori_loop_emit"):
            self.assertIn("jax.lax.fori_loop", code)

        with self.subTest(name="body_vmem_indices"):
            self.assertIn("out_buf[0, 0, :, :]", code)

        with self.subTest(name="vmem_shape_allocation"):
            self.assertIn("((1, 1, 32, 128), 'jnp.bfloat16', 'vmem')", code)

        with self.subTest(name="hbm_dma_slices"):
            self.assertIn("pl.ds(symnode_0, 1), pl.ds(symnode_1, 1)", code)

    def test_pipeline_kernel_tile_index_is_blockwise(self) -> None:
        x = torch.arange(1024, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            kernel_tile_index_is_blockwise,
            (x,),
            block_sizes=[256],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(result, x + 1.0)
        self.assertNotIn("pltpu.emit_pipeline", code)
        self.assertIn("out[:]", code)

    def test_pipeline_kernel_tile_begin_plus_offset_is_elementwise(self) -> None:
        x = torch.arange(1024, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            kernel_tile_begin_plus_offset_is_elementwise,
            (x,),
            block_sizes=[256],
            pallas_loop_type="emit_pipeline",
        )
        expected = torch.zeros_like(x)
        expected[5::256] = x[5::256] + 1.0
        torch.testing.assert_close(result, expected)
        self.assertNotIn("pltpu.emit_pipeline", code)
        self.assertIn("_smem_arg_indices", code)
        self.assertIn("out[5]", code)

    def test_add_1d(self) -> None:
        args = (torch.randn(1024, device=DEVICE), torch.randn(1024, device=DEVICE))
        code, result = code_and_output(add_kernel, args, block_size=256)
        torch.testing.assert_close(result, args[0] + args[1])

    def test_sign(self) -> None:
        x = torch.linspace(-2, 2, 1024, device=DEVICE)
        _, result = code_and_output(pallas_sign, (x,), block_size=256)
        torch.testing.assert_close(result.cpu(), torch.sign(x).cpu())

    def test_add_large(self) -> None:
        args = (torch.randn(4096, device=DEVICE), torch.randn(4096, device=DEVICE))
        code, result = code_and_output(add_kernel, args, block_size=512)
        torch.testing.assert_close(result, args[0] + args[1])

    def test_geglu_pallas_nd(self) -> None:
        # N-D-tiled GEGLU (#2725): correctness on the pallas backend.
        a = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        b = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(_geglu_pallas, (a, b), block_sizes=[16, 32])
        expected = torch.nn.functional.gelu(a, approximate="tanh") * b
        torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-3)

    def test_swiglu_pallas_nd(self) -> None:
        # N-D-tiled SwiGLU (#2725): correctness on the pallas backend.
        a = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        b = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(_swiglu_fwd_pallas, (a, b), block_sizes=[16, 32])
        expected = torch.nn.functional.silu(a) * b
        torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-3)

    @skipIfPallasInterpret("topk bitonic path doesn't work in interpret mode")
    def test_topk_divide_and_filter_lowering(self) -> None:
        """aten.topk lowers to a tallax-style divide-and-filter (Mosaic has no
        jax.lax.top_k): the generated code calls the helper, the top-1 is exact,
        values come out descending, and recall vs the exact top-k is high
        (approximate, like tallax's approx_max_k)."""
        torch.manual_seed(0)
        x = torch.randn(64, 4096, device=DEVICE, dtype=torch.float32)
        code, (vals, idx) = code_and_output(
            _topk_pallas_kernel, (x, _TOPK_TEST_K), block_sizes=[8]
        )
        # (1) the lowering emits the divide-and-filter helper, not jax.lax.top_k
        self.assertIn("_helion_divide_filter_topk", code)
        self.assertNotIn("lax.top_k", code)
        # (1b) regular output imports the helper from helion; the module parses.
        self.assertIn(
            "from helion._compiler.pallas.topk_impl import divide_filter_topk", code
        )
        ast.parse(code)
        # (1c) the dependency-free output embeds the helper source instead (no helion
        # import) so the standalone is self-contained, and the embed still parses.
        bound = _topk_pallas_kernel.bind((x, _TOPK_TEST_K))
        free = bound.to_code(
            _bound_test_config(bound, block_sizes=[8]),
            options=helion.OutputCodeOptions(allow_helion_deps=False),
        )
        self.assertIn("def divide_filter_topk(", free)
        self.assertIn("_helion_divide_filter_topk = divide_filter_topk", free)
        self.assertNotIn("from helion._compiler.pallas.topk_impl import", free)
        self.assertNotIn("import helion", free)
        ast.parse(free)
        # (2) correctness vs the exact top-k
        ref_v, ref_i = torch.topk(x, _TOPK_TEST_K, dim=-1, largest=True)
        idx_c = idx.cpu()
        vals_c = vals.cpu()
        # top-1 is exact (required so a greedy argmax is unaffected)
        self.assertTrue(torch.equal(idx_c[:, 0], ref_i.cpu()[:, 0].to(torch.int32)))
        # values come out descending
        self.assertTrue(bool((vals_c[:, :-1] - vals_c[:, 1:] >= -1e-4).all()))
        # recall vs the true top-k is high (approximate path, like tallax)
        ref_sets = [set(r.tolist()) for r in ref_i.cpu()]
        recall = (
            sum(
                len(set(idx_c[r].tolist()) & ref_sets[r]) / _TOPK_TEST_K
                for r in range(x.shape[0])
            )
            / x.shape[0]
        )
        self.assertGreater(recall, 0.9)

    @skipIfPallasInterpret("topk bitonic path doesn't work in interpret mode")
    def test_topk_recall_target_default_099(self) -> None:
        """Regression guard for the divide-and-filter default recall_target=0.99.
        At k=64, V=32768 the approximate top-k must recall >=99% of the true
        top-k; with the previous default (0.95) recall is only ~0.98 and this
        FAILS. High recall matters when the top-k feeds an exact threshold (e.g. a
        top-p nucleus, or a rejection sampler's target-prob normalization)."""
        torch.manual_seed(0)
        x = torch.randn(128, 32768, device=DEVICE, dtype=torch.float32)
        _, (_vals, idx) = code_and_output(_topk_pallas_kernel, (x, 64), block_sizes=[8])
        ref_i = torch.topk(x, 64, dim=-1, largest=True)[1].cpu()
        idx_c = idx.cpu()
        ref_sets = [set(r.tolist()) for r in ref_i]
        recall = (
            sum(
                len(set(idx_c[r].tolist()) & ref_sets[r]) / 64
                for r in range(x.shape[0])
            )
            / x.shape[0]
        )
        self.assertGreaterEqual(recall, 0.99)

    @skipIfPallasInterpret("topk bitonic path doesn't work in interpret mode")
    def test_topk_recall_target_is_configurable(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np

        # At k=8, recall 0.99 uses 768 interleaved bins. These two leading
        # candidates collide in bin zero, so the approximate path drops one.
        # Recall 1.0 retains one bin per vocabulary entry and returns exact top-k.
        k = 8
        x_cpu = torch.full((8, 896), -1000.0, dtype=torch.float32)
        leading_indices = torch.tensor([0, 768, 1, 2, 3, 4, 5, 6])
        x_cpu[:, leading_indices] = torch.arange(k, 0, -1, dtype=torch.float32)
        expected_values, expected_indices = torch.topk(x_cpu, k, dim=-1)

        @helion.kernel(
            backend="pallas",
            config=helion.Config(block_sizes=[8]),
            static_shapes=True,
            pallas_topk_recall_target=1.0,
        )
        def exact_topk_kernel(
            x: torch.Tensor,
            out_values: torch.Tensor,
            out_indices: torch.Tensor,
            top_k: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            top_k = hl.specialize(top_k)
            for rows in hl.tile(x.size(0)):
                values, indices = torch.topk(x[rows, :], top_k, dim=-1)
                out_values[rows, :] = values
                out_indices[rows, :] = indices.to(torch.int32)
            return out_values, out_indices

        x = jnp.asarray(x_cpu.numpy())
        topk = jax.jit(exact_topk_kernel.jax_fn, static_argnums=(3,))
        values, indices = jax.block_until_ready(
            topk(
                x,
                jnp.empty((x.shape[0], k), dtype=x.dtype),
                jnp.empty((x.shape[0], k), dtype=jnp.int32),
                k,
            )
        )
        np.testing.assert_array_equal(np.asarray(values), expected_values.numpy())
        np.testing.assert_array_equal(
            np.asarray(indices), expected_indices.to(torch.int32).numpy()
        )

    def test_gather_matches_torch(self) -> None:
        @helion.kernel(
            backend="pallas",
            config=helion.Config(block_sizes=[8]),
        )
        def gather_kernel(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(index, dtype=x.dtype)
            for rows in hl.tile(x.size(0)):
                out[rows, :] = torch.gather(x[rows, :], 1, index[rows, :])
            return out

        x_cpu = torch.arange(8 * 128, dtype=torch.float32).reshape(8, 128)
        rows = torch.arange(8, dtype=torch.int32)[:, None]
        columns = torch.arange(64, dtype=torch.int32)[None, :]
        index_cpu = (rows * 37 + columns * 53) % 128
        index_cpu[:, 0] = 0
        index_cpu[:, 1] = 127
        index_cpu[:, 2] = index_cpu[:, 3]

        x = x_cpu.to(DEVICE)
        index = index_cpu.to(DEVICE)
        result = gather_kernel(x, index)
        expected = torch.gather(x, 1, index.to(torch.int64))
        torch.testing.assert_close(result.cpu(), expected.cpu())

    @skipIfPallasInterpret("topk bitonic path doesn't work in interpret mode")
    def test_topk_bf16_vocab_reduction(self) -> None:
        """bf16 input: the (rows, vocab) reduction buffer stays bf16 (halves the
        scoped VMEM) while each num_bins slice upcasts to f32 for the compare, so
        the top-1 value and a high recall survive."""
        torch.manual_seed(0)
        xf = torch.randn(64, 4096, device=DEVICE, dtype=torch.float32)
        x = xf.to(torch.bfloat16)
        _, (vals, idx) = code_and_output(
            _topk_pallas_kernel, (x, _TOPK_TEST_K), block_sizes=[8]
        )
        # top-1 value matches the true max (index may differ under bf16 ties)
        torch.testing.assert_close(
            vals[:, 0].float().cpu(),
            xf.max(dim=-1).values.cpu(),
            rtol=0.03,
            atol=0.05,
        )
        ref_i = torch.topk(xf, _TOPK_TEST_K, dim=-1, largest=True)[1].cpu()
        idx_c = idx.cpu()
        ref_sets = [set(r.tolist()) for r in ref_i]
        recall = (
            sum(
                len(set(idx_c[r].tolist()) & ref_sets[r]) / _TOPK_TEST_K
                for r in range(xf.shape[0])
            )
            / xf.shape[0]
        )
        self.assertGreater(recall, 0.9)

    def test_constant_pad_nd_lowering(self) -> None:
        """F.pad lowers to aten.constant_pad_nd -> jnp.pad on the pallas backend."""
        torch.manual_seed(0)
        x = torch.randn(16, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            _constant_pad_pallas_kernel, (x,), block_sizes=[8]
        )
        self.assertIn("jnp.pad", code)
        expected = torch.nn.functional.pad(x, (0, 128), value=0.0)
        torch.testing.assert_close(result, expected)

    def test_constant_pad_nd_non_finite_fill(self) -> None:
        """A non-finite fill must be emitted as ``float('-inf')``.

        ``repr(float('-inf'))`` is ``-inf``, which parses as a negated *name*;
        emitting it verbatim made the artifact raise ``NameError: name 'inf' is
        not defined`` at run time.
        """
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                x = torch.randn(16, 128, device=DEVICE, dtype=dtype)
                code, result = code_and_output(
                    _constant_pad_neg_inf_pallas_kernel, (x,), block_sizes=[8]
                )
                self.assertIn("float('-inf')", code)
                self.assertNotIn("constant_values=-inf", code)
                expected = torch.nn.functional.pad(x, (0, 128), value=float("-inf"))
                torch.testing.assert_close(result, expected)

    def test_store_slice_1d(self) -> None:
        """Store value sliced when block_size > tensor dim (1D)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def fill_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = hl.full([tile], 1.0, dtype=x.dtype)
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(fill_kernel, (x,), block_size=4096)
        self.assertIn("[:1024]", code)
        torch.testing.assert_close(result, torch.ones_like(x))

    def test_a_sum_over_a_fill_is_masked_where_its_lanes_are_not_known(self) -> None:
        """The lanes of a fill past the tile's extent hold what the fill
        holds.  A float16 fill of 2049 holds 2048, so the sum of ``fill -
        2049`` over three elements in a block of four needs its mask (-4
        without it); a NaN fill under a reduction raised ``TypeError`` in
        the mask analysis; a sum of -0.0 is eager's +0.0."""

        @helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
        def sums(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0), block_size=4):
                rounded = torch.full_like(x[tile], 2049)
                out[0, tile] = (rounded.float() - 2049).sum()
                nan = torch.full_like(x[tile], float("nan"))
                out[1, tile] = (nan.float() * 2).sum()
                out[2, tile] = torch.full_like(x[tile], -0.0).float().sum()
            return out

        x = torch.zeros(3, device=DEVICE, dtype=torch.float16)
        out = torch.ones((3, 3), device=DEVICE, dtype=torch.float32)
        result = sums(x, out)
        self.assertEqual(result[0].tolist(), [-3.0] * 3)
        self.assertTrue(torch.isnan(result[1]).all())
        self.assertEqual(result[2].tolist(), [0.0] * 3)
        self.assertFalse(torch.signbit(result[2]).any())

    def test_store_slice_2d(self) -> None:
        """Store value sliced on the dim where block_size > tensor dim (2D)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def fill_2d(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([m, n]):
                out[tile_m, tile_n] = hl.full([tile_m, tile_n], 1.0, dtype=x.dtype)
            return out

        # 100 < 128, 256 == 256 → only dim 0 needs slicing
        x = torch.randn(100, 256, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(fill_2d, (x,), block_size=[128, 256])
        self.assertIn("[:100, :]", code)
        torch.testing.assert_close(result, torch.ones_like(x))

        # 100 < 128, 200 < 256 → both dims need slicing
        x2 = torch.randn(100, 200, device=DEVICE, dtype=torch.float32)
        code2, result2 = code_and_output(fill_2d, (x2,), block_size=[128, 256])
        self.assertIn("[:100, :200]", code2)
        torch.testing.assert_close(result2, torch.ones_like(x2))

    def test_inner_loop_partial_store_correctness(self) -> None:
        """A partial outer tile and inner device loop store correctly."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def fill_inner_loop(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    out[tile_m, tile_n] = hl.full([tile_m, tile_n], 1.0, dtype=x.dtype)
            return out

        x = torch.randn(64, 32, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            fill_inner_loop,
            (x,),
            block_size=[128, 64],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result, torch.ones_like(x))

    @skipIfPallasInterpret(
        "data-dependent writeback clamp emits a dynamic-size DMA slice "
        "(pl.ds with a traced size) that JAX interpret mode cannot discharge"
    )
    def test_fori_loop_ragged_sub_block_store(self) -> None:
        """fori_loop store from a data-dependent ``hl.tile(start, end)`` whose
        per-sequence extent is smaller than the block, with several sequences
        packed into one output (the ragged/paged-attention decode shape).

        Regression test for two coupled issues in the fori_loop store path:

        * ``sliced_value_for_store`` clamped the value to ``out.shape[0]`` (the
          whole token dim) on the block-sized VMEM scratch store, so when total
          tokens < block the in-body store raised
          ``Invalid shape for `swap``` (block-sized ref vs sliced value).
        * the writeback DMA copied a full block from each sequence's
          data-dependent begin, overrunning into adjacent sequences' rows; the
          fix clamps the writeback to the per-tile extent.

        The store dim is the *leading* (outer) dim of a 3D tensor, matching the
        ``[tokens, heads, head_dim]`` layout where clamping is alignment-legal.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def ragged_add1(x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
            n_seq = cu_seqlens.size(0) - 1
            out = torch.empty_like(x)
            for s in hl.grid(n_seq):
                start = cu_seqlens[s]
                end = cu_seqlens[s + 1]
                for tile in hl.tile(start, end):
                    out[tile, :, :] = x[tile, :, :] + 1.0
            return out

        # Sequence lengths 1, 7, 4, 13 -> total 25 < block 32, so every tile is
        # a sub-block partial that exercises the scratch-store + writeback clamp.
        cu = torch.tensor([0, 1, 8, 12, 25], dtype=torch.int32, device=DEVICE)
        total = int(cu[-1].item())
        x = torch.randn(total, 8, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            ragged_add1,
            (x, cu),
            block_sizes=[32],
            pallas_loop_type="fori_loop",
        )
        self.assertIn("jax.lax.fori_loop", code)
        self.assertIn("pltpu.make_async_copy", code)
        torch.testing.assert_close(result, x + 1.0)

    def test_fori_loop_last_two_dim_ragged_store_rejected(self) -> None:
        """A ragged (data-dependent) store whose tiled dim is one of the last two
        (lane/sublane) dims is rejected with a clear error.

        Mosaic tile alignment forbids a dynamic-size clamp on the last two dims,
        so such a store would fall back to a full-block writeback from the
        data-dependent begin and silently overrun adjacent rows. Rather than
        emit that, codegen raises; the user should move the ragged dimension
        to a leading position, e.g. ``[tokens, heads, head_dim]``.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def ragged_last_two_dim(
            x: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            n = starts.size(0)
            for g in hl.grid(n):
                st = starts[g]
                en = ends[g]
                for tile in hl.tile(st, en):
                    out[tile, :] = x[tile, :] + 1.0
            return out

        # 2D tensor -> dim 0 is len(shape)-2 (a last-two dim), and the tile bounds
        # are loaded at runtime (data-dependent), so the store is rejected.
        x = torch.randn(8, 128, device=DEVICE, dtype=torch.float32)
        starts = torch.tensor([0, 4], dtype=torch.int32, device=DEVICE)
        ends = torch.tensor([4, 8], dtype=torch.int32, device=DEVICE)
        with self.assertRaisesRegex(Exception, "lane/sublane"):
            code_and_output(
                ragged_last_two_dim,
                (x, starts, ends),
                block_sizes=[8],
                pallas_loop_type="fori_loop",
            )

    def assertNarrowingIsResident(self, code: str) -> None:
        """No narrowing may lower to a materialized dynamic index.

        Mosaic has neither, so their presence would mean a kernel that only
        runs under the Pallas interpreter.
        """
        self.assertNotIn("dynamic_slice_in_dim", code)
        self.assertNotIn("jnp.take", code)

    def test_resident_ref_view_targets_are_explicit(self) -> None:
        """Resident planning uses a semantic allowlist, not a fake backend."""
        from helion._compiler.aten_lowering import reshape_lowering
        from helion._compiler.aten_lowering import squeeze_lowering
        from helion._compiler.aten_lowering import unsqueeze_lowering
        from helion._compiler.aten_lowering import view_lowering
        from helion._compiler.pallas.view_ops import _RESIDENT_REF_ATEN_VIEW_TARGETS
        from helion.language.memory_ops import load
        from helion.language.view_ops import subscript

        self.assertEqual(
            _RESIDENT_REF_ATEN_VIEW_TARGETS,
            {
                torch.ops.aten.reshape.default,
                torch.ops.aten.squeeze.dim,
                torch.ops.aten.unsqueeze.default,
                torch.ops.aten.view.default,
            },
        )
        for lowering in (
            reshape_lowering,
            squeeze_lowering,
            unsqueeze_lowering,
            view_lowering,
        ):
            self.assertNotIn("pallas_ref", lowering.codegen_impls)
        # pyrefly: ignore [missing-attribute]
        self.assertNotIn("pallas_ref", load._codegen)
        # pyrefly: ignore [missing-attribute]
        self.assertNotIn("pallas_ref", subscript._codegen)

    def test_resident_subview_names_unsupported_transform(self) -> None:
        """A transform that breaks Ref composition is reported where it occurs."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def permute_then_narrow(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    transposed = x_block.permute(1, 0, 2)
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        acc += transposed[:, local.begin, :].float()
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        with self.assertRaises(helion.exc.BackendUnsupported) as caught:
            code_and_output(permute_then_narrow, (x, out), pallas_loop_type="fori_loop")
        self.assertIn("aten.permute.default", str(caught.exception))
        self.assertIn("aten.reshape.default", str(caught.exception))

    def test_resident_subview_reports_incompatible_static_view(self) -> None:
        """A fixed physical-layout mismatch reports a backend limitation."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def reshape_then_narrow(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([4, 64], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    reshaped = x_block.reshape(-1, 4, 64)
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        acc += reshaped[local.begin, :, :].float()
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 4, 64, device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            r"aten\.(reshape|view)\.default.*two minor dimensions",
        ):
            code_and_output(reshape_then_narrow, (x, out), pallas_loop_type="fori_loop")

    def test_rank_reduced_resident_subview_handles_padded_tile(self) -> None:
        """Rank-reduced resident views preserve a partial final tile."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_narrowing(x: torch.Tensor, out: torch.Tensor) -> None:
            block_t = hl.register_block_size(2, x.size(0))
            for _request in hl.grid(1):
                acc = hl.zeros([128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=block_t):
                    x_block = x[outer, :, :, :]
                    group = x_block[:, 0, :, :]
                    head = group[:, 0, :]
                    acc += head.float().sum(dim=0)
                out[0, :] = acc.to(out.dtype)

        x = torch.randn(6, 2, 2, 128, device=DEVICE, dtype=torch.float32)
        expected = x[:, 0, 0, :].sum(dim=0, keepdim=True)
        for block_size in (2, 4):
            out = torch.empty(1, 128, device=DEVICE, dtype=torch.float32)
            code_and_output(
                nested_narrowing,
                (x, out),
                block_sizes=[block_size],
                pallas_loop_type="fori_loop",
            )
            torch.testing.assert_close(out.cpu(), expected.cpu())

    def test_resident_subview_masked_boundary_is_structural(self) -> None:
        """A masked boundary outranks a simultaneous config-dependent failure."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def masked_then_narrow(
            x: torch.Tensor, out: torch.Tensor, sink: torch.Tensor
        ) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    for local in hl.tile(4, block_size=2):
                        rows = x_block[local.index, :, :]
                        incompatible = rows.reshape(-1, 4, 64)
                        acc += rows[0, :, :].float()
                        sink[:, :, :] = incompatible
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        sink = torch.empty(2, 4, 64, device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "masked selection.*another narrowing subscript",
        ):
            code_and_output(
                masked_then_narrow, (x, out, sink), pallas_loop_type="fori_loop"
            )

    def test_resident_subview_scalar(self) -> None:
        """One token at a time out of a tile: the shape both target kernels use."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def running_sum(x: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
            tokens, _heads, _width = x.size()
            block_t = hl.register_block_size(2, tokens)
            out = torch.empty_like(x)
            for request in hl.grid(1):
                state = initial[request, :, :].to(torch.float32)
                for outer in hl.tile(tokens, block_size=block_t):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        token = x_block[local.begin, :, :].to(torch.float32)
                        state = state + token
                        out[outer.begin + local.begin, :, :] = state.to(out.dtype)
            return out

        x = torch.randn(9, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        initial = torch.randn(1, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        expected = (initial.float() + x.float().cumsum(dim=0)).bfloat16()
        for loop_type in ("fori_loop", "emit_pipeline"):
            with self.subTest(loop_type=loop_type):
                code, actual = code_and_output(
                    running_sum,
                    (x, initial),
                    block_sizes=[4],
                    pallas_loop_type=loop_type,
                )
                self.assertRegex(code, r"x_block = x\.at\[pl\.ds\(")
                self.assertRegex(code, r"\[pl\.ds\(offset_\d+, 1\), :, :\]\[0, :, :\]")
                self.assertNarrowingIsResident(code)
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_resident_subview_static_unroll(self) -> None:
        """Resident Ref transforms are independent of the loop scheduler."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def static_unroll(x: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(initial)
            for _request in hl.grid(1):
                state = initial[0, :, :].float()
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    for local in hl.tile(4, block_size=1):
                        state += x_block[local.begin, :, :].float()
                out[0, :, :] = state.to(out.dtype)
            return out

        x = torch.randn(8, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        initial = torch.randn(1, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        expected = (initial.float() + x.float().sum(dim=0, keepdim=True)).bfloat16()
        code, actual = code_and_output(
            static_unroll, (x, initial), pallas_loop_type="unroll"
        )
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_resident_subview_keeps_dma_prefetch(self) -> None:
        """Making the block resident must not move the load out of its loop.

        The block is still staged and double-buffered once per outer tile; only
        the read of a single row moves into the inner loop.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def short_conv(
            x: torch.Tensor,
            weight: torch.Tensor,
            initial: torch.Tensor,
            starts: torch.Tensor,
            ends: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            tokens, _heads, _width = x.size()
            block_t = hl.register_block_size(4, tokens)
            out = torch.empty_like(x)
            final = torch.empty_like(initial)
            for request in hl.grid(1):
                start = hl.load(starts, [request])
                end = hl.load(ends, [request])
                state_0 = initial[request, 0, :, :].float()
                state_1 = initial[request, 1, :, :].float()
                state_2 = initial[request, 2, :, :].float()
                weight_0 = weight[0, :, :].float()
                weight_1 = weight[1, :, :].float()
                weight_2 = weight[2, :, :].float()
                weight_3 = weight[3, :, :].float()
                for outer in hl.tile(start, end, block_size=block_t):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        token = x_block[local.begin, :, :].float()
                        acc = state_0 * weight_0 + state_1 * weight_1
                        acc += state_2 * weight_2 + token * weight_3
                        out[outer.begin + local.begin, :, :] = acc.to(out.dtype)
                        state_0 = state_1
                        state_1 = state_2
                        state_2 = token
                final[request, 0, :, :] = state_0.to(final.dtype)
                final[request, 1, :, :] = state_1.to(final.dtype)
                final[request, 2, :, :] = state_2.to(final.dtype)
            return out, final

        x = torch.randn(9, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn(4, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        initial = torch.randn(1, 3, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        starts = torch.tensor([0], dtype=torch.int32, device=DEVICE)
        ends = torch.tensor([9], dtype=torch.int32, device=DEVICE)
        stream = torch.cat((initial[0].float(), x.float()), dim=0)
        expected = sum(
            stream[offset : offset + x.size(0)] * weight[offset].float()
            for offset in range(4)
        ).bfloat16()
        code, (actual, final) = code_and_output(
            short_conv,
            (x, weight, initial, starts, ends),
            block_sizes=[4],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 1, 1, 1, 1],
        )
        self.assertIn("pltpu.make_async_copy(x.at[pl.ds(", code)
        self.assertRegex(code, r"x_block = x_buf\.at\[_j % 2\]")
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(final, x[-3:].unsqueeze(0))

    def test_resident_subview_tile_and_dynamic_runs(self) -> None:
        """A masked inner tile and a data-dependent run out of one block."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def windows(x: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
            tokens, _heads, _width = x.size()
            block_t = hl.register_block_size(4, tokens)
            out = torch.empty_like(initial)
            for request in hl.grid(1):
                state = initial[request, :, :].to(torch.float32)
                for outer in hl.tile(tokens, block_size=block_t):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=2):
                        state = state + x_block[local.index, :, :].float().sum(dim=0)
                    if live >= 3:
                        state = state + x_block[live - 3 : live, :, :].float().sum(
                            dim=0
                        )
                out[request, :, :] = state.to(out.dtype)
            return out

        x = torch.randn(9, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        initial = torch.randn(1, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        expected = initial.float() + x.float().sum(dim=0, keepdim=True)
        expected += x[1:4].float().sum(dim=0, keepdim=True)
        expected += x[5:8].float().sum(dim=0, keepdim=True)
        code, actual = code_and_output(
            windows,
            (x, initial),
            block_sizes=[4],
            pallas_loop_type="fori_loop",
        )
        self.assertRegex(code, r"\[pl\.ds\(offset_\d+, 2\), :, :\]")
        # A data-dependent start is clamped into the block, matching what
        # jax.lax.dynamic_slice does with an out-of-range start.
        self.assertRegex(code, r"\[pl\.ds\(jnp\.clip\([^)]+, 0, 1\), 3\), :, :\]")
        self.assertIn(".astype(jnp.bfloat16)[:, None, None]", code)
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=1e-2, atol=1e-2)

    def test_resident_subview_nonuniform_tail_is_masked(self) -> None:
        """A loop whose extent does not fill the block must mask its last run.

        Three live rows tiled by two: the second run reads a padding row that
        has to be zeroed, and it must be the right row.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def ragged_tail(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(3, block_size=4):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=2):
                        acc = acc + x_block[local.index, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        rows = torch.tensor([1.0, 2.0, 4.0, 8.0], device=DEVICE)
        x = rows[:, None, None].expand(4, 2, 128).contiguous()
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        code, _ = code_and_output(ragged_tail, (x, out), pallas_loop_type="fori_loop")
        self.assertNarrowingIsResident(code)
        # Rows 0..2 only: the fourth row is outside the live extent.
        torch.testing.assert_close(out, torch.full_like(out, 7.0))

    def test_resident_subview_offset_tile_run(self) -> None:
        """A tile run that arrives as arithmetic is still a tile run.

        ``tile.index + 0`` traces to an ``add``, so the run is recognized from
        its ``tile_with_offset`` provenance rather than the node's target.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def offset_index(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(3, block_size=4):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=2):
                        acc = acc + x_block[local.index + 0, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        rows = torch.tensor([1.0, 2.0, 4.0, 8.0], device=DEVICE)
        x = rows[:, None, None].expand(4, 2, 128).contiguous()
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        code, _ = code_and_output(offset_index, (x, out), pallas_loop_type="fori_loop")
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(out, torch.full_like(out, 7.0))

    def test_resident_subview_constant_runs(self) -> None:
        """Constant positions read out of the resident block like any other."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def constants(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    acc = acc + x_block[1, :, :].float()
                    acc = acc + x_block[1:3, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        rows = torch.tensor([1.0, 2.0, 4.0, 8.0], device=DEVICE)
        x = rows[:, None, None].expand(4, 2, 128).contiguous()
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        code, _ = code_and_output(constants, (x, out), pallas_loop_type="fori_loop")
        self.assertNarrowingIsResident(code)
        self.assertIn("[pl.ds(1, 1), :, :]", code)
        self.assertIn("[pl.ds(1, 2), :, :]", code)
        torch.testing.assert_close(out, torch.full_like(out, 8.0))

    def test_resident_fori_loop_scalar_index_uses_current_iteration(self) -> None:
        """A scalar row index into a resident tensor advances with the loop."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def select_rows(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for _request in hl.grid(1):
                for row in hl.tile(x.size(1), block_size=1):
                    hl.store(out, [0, row.begin, slice(None)], x[0, row.begin, :] + 1)
            return out

        x = torch.arange(4 * 128, device=DEVICE, dtype=torch.float32).reshape(1, 4, 128)
        _, actual = code_and_output(
            select_rows,
            (x,),
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[1],
        )
        torch.testing.assert_close(actual, x + 1)

    def test_resident_subview_of_untiled_dimension(self) -> None:
        """A direct run may address any aligned dimension of the resident Ref."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def select_head(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([1, 2, 128], device=x.device, dtype=x.dtype)
            for _request in hl.grid(1):
                state = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :, :]
                    state += x_block[:, 0, :, :].float().sum(dim=0)
                out[0, :, :] = state.to(out.dtype)
            return out

        x = torch.ones(8, 2, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        code, actual = code_and_output(select_head, (x,), pallas_loop_type="fori_loop")
        self.assertIn("[:, pl.ds(0, 1), :, :][:, 0, :, :]", code)
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, torch.full_like(actual, 8))

    def test_resident_subview_aligned_lane_slice(self) -> None:
        """An aligned static lane slice remains an address-only Ref view."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def select_panel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([1, 4, 128], device=x.device, dtype=x.dtype)
            for _request in hl.grid(1):
                state = hl.zeros([4, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    state += x_block[:, :, 128:256].float().sum(dim=0)
                out[0, :, :] = state.to(out.dtype)
            return out

        x = torch.randn(8, 4, 256, device=DEVICE, dtype=torch.bfloat16)
        expected = x[:, :, 128:256].float().sum(dim=0, keepdim=True).bfloat16()
        _, actual = code_and_output(select_panel, (x,), pallas_loop_type="fori_loop")
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_resident_subview_composed_views(self) -> None:
        """Subview and reshape transforms compose without materializing."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def composed_views(x: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
            tokens, chunks, heads, width = x.size()
            assert chunks == 4 and heads == 2 and width == 128
            out = torch.empty_like(initial)
            for request in hl.grid(1):
                state = initial[request, :, :, :].float()
                for outer in hl.tile(tokens, block_size=4):
                    x_block = x[outer, :, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        token = x_block[local.begin, :, :, :]
                        matrix = token.reshape(2, 2, 2, 128)
                        state += matrix[0:1, :, :, :].float().sum(dim=0)
                out[request, :, :, :] = state.to(out.dtype)
            return out

        x = torch.randn(8, 4, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        initial = torch.zeros(1, 2, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        expected = x.float().reshape(8, 2, 2, 2, 128)[:, 0].sum(0, keepdim=True)
        code, actual = code_and_output(
            composed_views, (x, initial), pallas_loop_type="fori_loop"
        )
        self.assertRegex(code, r"\.at\[pl\.ds\(offset_\d+, 1\), :, :, :\]")
        self.assertIn(".reshape((2, 2, 2, 128))", code)
        self.assertIn("[pl.ds(0, 1), :, :, :]", code)
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=1e-2, atol=1e-2)

    def test_resident_subview_materializes_before_incompatible_reshape(self) -> None:
        """A reshape that changes the lane layout keeps ordinary value codegen."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def reshape_fallback(x: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(initial)
            for request in hl.grid(1):
                state = initial[request, :, :].float()
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        token = x_block[local.begin, :, :]
                        state += token.reshape(2, 2, 64).float().sum(dim=0)
                out[request, :, :] = state.to(out.dtype)
            return out

        x = torch.randn(8, 2, 128, device=DEVICE, dtype=torch.bfloat16)
        initial = torch.zeros(1, 2, 64, device=DEVICE, dtype=torch.bfloat16)
        expected = x.float().reshape(8, 2, 2, 64).sum((0, 1)).unsqueeze(0)
        code, actual = code_and_output(
            reshape_fallback, (x, initial), pallas_loop_type="fori_loop"
        )
        self.assertIn("jnp.reshape(", code)
        self.assertNotIn(".reshape((2, 2, 64))", code)
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=1e-2, atol=1e-2)

    def test_resident_subview_index_through_control_flow(self) -> None:
        """An index bound to a name and used across a branch still resolves."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def named_index(x: torch.Tensor, out: torch.Tensor) -> None:
            tokens, _heads, _width = x.size()
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(tokens, block_size=4):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=2):
                        rows = local.index
                        if live >= 2:
                            acc = acc + x_block[rows, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        x = torch.randn(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        code, _ = code_and_output(named_index, (x, out), pallas_loop_type="fori_loop")
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(out[0], x.sum(dim=0), rtol=1e-4, atol=1e-4)

    def test_resident_subview_config_dependent_eligibility(self) -> None:
        """A fixed-width inner run must exactly cover its resident outer block."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def divisible(x: torch.Tensor, out: torch.Tensor) -> None:
            tokens, _heads, _width = x.size()
            # This range is intentionally wider than the semantically valid choice:
            # production code with a fixed four-row body should register (4, 4).
            # Keeping 2..tokens here exercises candidate-local planner rejection.
            block_t = hl.register_block_size(2, tokens)
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(tokens, block_size=block_t):
                    x_block = x[outer, :, :]
                    for local in hl.tile(4, block_size=4):
                        acc = acc + x_block[local.index, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        # A 4-wide run fits a 4-row block.
        code, _ = code_and_output(
            divisible, (x, out), block_sizes=[4], pallas_loop_type="fori_loop"
        )
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(out, torch.full_like(out, 8.0))
        # It does not fit a 2-row block, so the same kernel is rejected.  Block
        # sizes are powers of two, so a run that fits always divides; the width
        # check is the gate that actually varies with config.
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "block holds only 2 rows for this config",
        ):
            code_and_output(
                divisible, (x, out), block_sizes=[2], pallas_loop_type="fori_loop"
            )

    def test_resident_subview_rejects_shifted_live_extent(self) -> None:
        """A related symbolic bound is not proof that every row is live."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def shifted_extent(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live + 4, block_size=1):
                        acc = acc + x_block[local.begin, :, :].float()
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        with self.assertRaises(helion.exc.BackendUnsupported):
            code_and_output(shifted_extent, (x, out), pallas_loop_type="fori_loop")

    def test_resident_subview_names_the_blocking_consumer(self) -> None:
        """Consuming the block whole defeats residency, so say where."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def whole_and_part(x: torch.Tensor, out: torch.Tensor) -> None:
            tokens, _heads, _width = x.size()
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(tokens, block_size=4):
                    x_block = x[outer, :, :]
                    acc = acc + x_block.float().sum(dim=0)
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        acc = acc + x_block[local.begin, :, :].float()
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(Exception, "consumed whole at .*test_pallas.py:"):
            code_and_output(whole_and_part, (x, out), pallas_loop_type="fori_loop")

    def test_resident_subview_declines_when_source_is_written(self) -> None:
        """A store through an alias of the loaded tensor defeats residency.

        A resident block is read where the consumer runs, so it would otherwise
        observe a write issued after the load.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_then_write(
            x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
        ) -> None:
            tokens, _heads, _width = x.size()
            x_alias = x.view_as(x)
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(tokens, block_size=4):
                    x_block = x[outer, :, :]
                    x_alias[outer, :, :] = y[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=1):
                        acc = acc + x_block[local.begin, :, :].float()
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        y = torch.zeros(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(Exception, "also written on device"):
            code_and_output(read_then_write, (x, y, out), pallas_loop_type="fori_loop")

    def test_resident_subview_rejects_unsupported_selections(self) -> None:
        """Selections with no resident lowering are refused with a reason."""

        def build(body: Callable[..., object]) -> Any:
            return helion.kernel(body, backend="pallas", static_shapes=True)

        def shifted_run(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    for local in hl.tile(2, block_size=2):
                        acc = acc + x_block[local.index + 1, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        def strided_run(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    acc = acc + x_block[hl.arange(0, 4, 2), :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        def past_the_end(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    acc = acc + x[outer, :, :][7, :, :].float()
                out[0, :, :] = acc.to(out.dtype)

        def adds_a_dimension(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    x_block = x[outer, :, :]
                    live = outer.end - outer.begin
                    for local in hl.tile(live, block_size=2):
                        acc = acc + x_block[None, local.index, :, :].float().sum(
                            dim=(0, 1)
                        )
                out[0, :, :] = acc.to(out.dtype)

        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        cases = [
            ("shifted run", shifted_run, torch.ones(8, 2, 128, device=DEVICE)),
            ("strided run", strided_run, torch.ones(8, 2, 128, device=DEVICE)),
            ("index past block", past_the_end, torch.ones(8, 2, 128, device=DEVICE)),
            ("adds a dim", adds_a_dimension, torch.ones(8, 2, 128, device=DEVICE)),
        ]
        for name, body, tensor in cases:
            with self.subTest(case=name):
                with self.assertRaises(Exception) as caught:
                    code_and_output(
                        build(body), (tensor, out), pallas_loop_type="fori_loop"
                    )
                self.assertRegex(
                    str(caught.exception), r"resident block|dimension|run|index"
                )

    def test_resident_subview_rejects_negative_bounds(self) -> None:
        """Negative positions are refused at trace time.

        A negative slice bound is shape-undecidable here; a negative scalar has
        a decidable shape and is a deliberate language restriction, because on a
        partly live tile it would name a padding row.
        """

        def negative_slice(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    acc = acc + x[outer, :, :][-3:2, :, :].float().sum(dim=0)
                out[0, :, :] = acc.to(out.dtype)

        def negative_index(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([2, 128], dtype=torch.float32)
                for outer in hl.tile(x.size(0), block_size=4):
                    acc = acc + x[outer, :, :][-1, :, :].float()
                out[0, :, :] = acc.to(out.dtype)

        x = torch.ones(8, 2, 128, device=DEVICE, dtype=torch.float32)
        out = torch.empty(1, 2, 128, device=DEVICE, dtype=torch.float32)
        for name, body in (("slice", negative_slice), ("index", negative_index)):
            with self.subTest(case=name):
                kernel = helion.kernel(body, backend="pallas", static_shapes=True)
                with self.assertRaises(helion.exc.InvalidIndexingType):
                    code_and_output(kernel, (x, out), pallas_loop_type="fori_loop")

    def test_resident_subview_plain_subscripts_unchanged(self) -> None:
        """``None``/``:`` do not narrow and keep their ordinary lowering."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def broadcast(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            (m,) = x.size()
            (n,) = y.size()
            out = torch.empty([m, n], device=x.device, dtype=x.dtype)
            for tile_i, tile_j in hl.tile([m, n]):
                out[tile_i, tile_j] = x[tile_i][:, None] * y[tile_j][None, :]
            return out

        x = torch.randn(64, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)
        code, actual = code_and_output(broadcast, (x, y), block_sizes=[16, 32])
        self.assertNarrowingIsResident(code)
        torch.testing.assert_close(actual, x[:, None] * y[None, :])

    def test_tile_count_inside_fori_loop(self) -> None:
        """``tile.count`` has to honour a non-zero loop begin.

        The pipelined loop types record their own begin/end, so the count is
        ``cdiv(end - begin, block)`` rather than ``cdiv(end, block)``.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def count_tiles(x: torch.Tensor, out: torch.Tensor) -> None:
            for _request in hl.grid(1):
                acc = hl.zeros([1, 128], dtype=torch.float32)
                for outer in hl.tile(4, 12, block_size=4):
                    acc = acc + outer.count
                out[0:1, :] = acc

        x = torch.zeros(16, 128, device=DEVICE, dtype=torch.float32)
        for loop_type in ("unroll", "fori_loop"):
            with self.subTest(loop_type=loop_type):
                out = torch.zeros(1, 128, device=DEVICE, dtype=torch.float32)
                code_and_output(count_tiles, (x, out), pallas_loop_type=loop_type)
                # Two tiles cover [4, 12), and each reports a count of two.
                torch.testing.assert_close(out, torch.full_like(out, 4.0))

    @parametrize("loop_type", ["fori_loop", "emit_pipeline"])
    def test_nested_same_tensor_scratch(self, loop_type: str) -> None:
        """The inner update must read and change only the selected columns."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_same_output(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for _ in hl.grid(1):
                for tile_m in hl.tile(m):
                    out[tile_m, :] = x[tile_m, :] + 1.0
                    for tile_n in hl.tile(n):
                        out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0
            return out

        x = torch.randn(128, 256, device=DEVICE, dtype=torch.float32)
        _, out = code_and_output(
            nested_same_output,
            (x,),
            block_sizes=[128, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(out, x + 3.0)

    def test_emit_pipeline_store_smaller_outer_dim(self) -> None:
        """A 2-D emit_pipeline store whose outer dim is smaller than its block
        size keeps the full block shape when writing to the block-sized
        pipeline VMEM scratch (matching _padded_value_for_load)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def scale_2d(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            out = torch.empty([m, k], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    out[tile_m, tile_k] = x[tile_m, tile_k] * 2.0
            return out

        torch.manual_seed(0)
        x = torch.randn(17, 128, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            scale_2d,
            (x,),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("emit_pipeline", code)
        torch.testing.assert_close(out, x * 2.0, rtol=0.0, atol=0.0)

    def test_direct_tile_load_extra_mask_and_store_refusal(self) -> None:
        """Direct-tile hl.load extra_mask zeros masked-off lanes (including
        under emit_pipeline with outer dim < block_size), while masked
        hl.store raises BackendUnsupported rather than silently writing."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def masked_prefix(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            out = torch.empty([m, k], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    out[tile_m, tile_k] = hl.load(
                        x, [tile_m, tile_k], extra_mask=(tile_k.index < 96)[None, :]
                    )
            return out

        x = torch.ones(17, 256, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            masked_prefix,
            (x,),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("jnp.where(", code)
        expected = torch.cat(
            [torch.ones(17, 96, device=DEVICE), torch.zeros(17, 160, device=DEVICE)],
            dim=1,
        )
        torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)

        @helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
        def masked_store(x: torch.Tensor, out: torch.Tensor) -> None:
            for tile in hl.tile(x.size(0)):
                hl.store(out, [tile], x[tile], extra_mask=tile.index < 64)

        with self.assertRaises(helion.exc.BackendUnsupported):
            masked_store(
                torch.ones(128, device=DEVICE), torch.zeros(128, device=DEVICE)
            )

        # Explicit masked hl.load on a tile.index value also honors extra_mask.
        @helion.kernel(backend="pallas", static_shapes=True)
        def masked_tile_index(out: torch.Tensor) -> None:
            for tile in hl.tile(out.size(0)):
                idx = tile.index
                out[tile] = hl.load(idx, [slice(None)], extra_mask=idx < 64)

        out_idx = torch.empty(128, device=DEVICE, dtype=torch.int32)
        code_idx, _ = code_and_output(masked_tile_index, (out_idx,), block_sizes=[128])
        self.assertIn("jnp.where(", code_idx)
        expected_idx = torch.where(
            torch.arange(128, device=DEVICE, dtype=torch.int32) < 64,
            torch.arange(128, device=DEVICE, dtype=torch.int32),
            torch.zeros(128, device=DEVICE, dtype=torch.int32),
        )
        torch.testing.assert_close(out_idx, expected_idx, rtol=0.0, atol=0.0)

    def test_emit_pipeline_inplace_read_write(self) -> None:
        """In-place read-modify-write tensors inside emit_pipeline stay on the
        outer BlockSpec instead of streaming through write-only out_specs."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def inplace_scale(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    x[tile_m, tile_k] = x[tile_m, tile_k] * 2.0
            return x

        x = torch.arange(32 * 256, device=DEVICE, dtype=torch.float32).reshape(32, 256)
        code, out = code_and_output(
            inplace_scale,
            (x.clone(),),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("emit_pipeline", code)
        self.assertNotIn("out_specs=", code)
        torch.testing.assert_close(out, x * 2.0, rtol=0.0, atol=0.0)

        @helion.kernel(backend="pallas", static_shapes=True)
        def inplace_masked_prefix(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    x[tile_m, tile_k] = (
                        hl.load(
                            x,
                            [tile_m, tile_k],
                            extra_mask=(tile_k.index < 96)[None, :],
                        )
                        * 2.0
                    )
            return x

        x17 = torch.arange(17 * 256, device=DEVICE, dtype=torch.float32).reshape(
            17, 256
        )
        _, out17 = code_and_output(
            inplace_masked_prefix,
            (x17.clone(),),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        expected17 = torch.cat(
            [
                x17[:, :96] * 2.0,
                torch.zeros((17, 160), device=DEVICE, dtype=torch.float32),
            ],
            dim=1,
        )
        torch.testing.assert_close(out17, expected17, rtol=0.0, atol=0.0)

    def test_emit_pipeline_sibling_read_write_agreement(self) -> None:
        """Sibling emit_pipeline loops agree on HBM vs outer BlockSpec."""
        x = torch.arange(32 * 256, device=DEVICE, dtype=torch.float32).reshape(32, 256)

        @helion.kernel(backend="pallas", static_shapes=True)
        def store_then_load_with_sibling(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            tmp = torch.empty_like(x)
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    tmp[tile_m, tile_k] = x[tile_m, tile_k]
                    tmp[tile_m, tile_k] = tmp[tile_m, tile_k] + 1.0
                for tile_j in hl.tile(k):
                    out[tile_m, tile_j] = tmp[tile_m, tile_j] * 2.0
            return out

        code_stl, out_stl = code_and_output(
            store_then_load_with_sibling,
            (x,),
            block_sizes=[32, 128, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("out_specs=", code_stl)
        torch.testing.assert_close(out_stl, (x + 1.0) * 2.0, rtol=0.0, atol=0.0)

        @helion.kernel(backend="pallas", static_shapes=True)
        def inplace_then_sibling_reduce(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            out = torch.empty([m], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    x[tile_m, tile_k] = x[tile_m, tile_k] * 2.0
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_j in hl.tile(k):
                    acc = acc + x[tile_m, tile_j].sum(-1)
                out[tile_m] = acc
            return out

        code_sib, out_sib = code_and_output(
            inplace_then_sibling_reduce,
            (x.clone(),),
            block_sizes=[32, 128, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertNotIn("in_specs=", code_sib)
        torch.testing.assert_close(out_sib, (x * 2.0).sum(-1), rtol=0.0, atol=0.0)

    @parametrize("loop_type", ["fori_loop", "emit_pipeline"])
    def test_loop_shares_windows_with_conditional_accesses(
        self, loop_type: str
    ) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def publish(
            x: torch.Tensor,
            out: torch.Tensor,
            y: torch.Tensor,
            flag: int,
            read_first: hl.constexpr,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            for tm in hl.tile(out.size(0)):
                for tn in hl.tile(out.size(1)):
                    if read_first:
                        if flag > 0:
                            y[tm, tn] = out[tm, tn] * 2.0
                        out[tm, tn] = x[tm, tn]
                    else:
                        y[tm, tn] = out[tm, tn] + x[tm, tn]
                        if flag > 0:
                            out[tm, tn] = y[tm, tn] + 1.0
            return out, y

        for read_first in (True, False):
            out = torch.full((128, 256), 3.0, device=DEVICE)
            x = torch.full_like(out, 5.0)
            _, (result, saved) = code_and_output(
                publish,
                (x, out, torch.zeros_like(x), 1, read_first),
                block_sizes=[128, 128],
                pallas_loop_type=loop_type,
            )
            torch.testing.assert_close(
                result, torch.full_like(result, 5 if read_first else 9)
            )
            torch.testing.assert_close(
                saved, torch.full_like(saved, 6 if read_first else 8)
            )

    def test_emit_pipeline_branch_read_write(self) -> None:
        """If-branch loads before a store exclude out_specs, while loads after
        a dominating unconditional store keep streaming via out_specs."""
        x = torch.arange(32 * 256, device=DEVICE, dtype=torch.float32).reshape(32, 256)

        @helion.kernel(backend="pallas", static_shapes=True)
        def branch_load_before_store(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    if tile_k.begin == 0:
                        value = x[tile_m, tile_k]
                    else:
                        value = x[tile_m, tile_k] + 1.0
                    x[tile_m, tile_k] = value * 2.0
            return x

        code_br, out_br = code_and_output(
            branch_load_before_store,
            (x.clone(),),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertNotIn("out_specs=", code_br)
        expected_br = torch.cat([x[:, :128] * 2.0, (x[:, 128:] + 1.0) * 2.0], dim=1)
        torch.testing.assert_close(out_br, expected_br, rtol=0.0, atol=0.0)

        @helion.kernel(backend="pallas", static_shapes=True)
        def store_then_branch_load(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            tmp = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    tmp[tile_m, tile_k] = x[tile_m, tile_k]
                    if tile_k.begin == 0:
                        value = tmp[tile_m, tile_k] + 1.0
                    else:
                        value = tmp[tile_m, tile_k] + 2.0
                    tmp[tile_m, tile_k] = value
            return tmp

        code_sbr, out_sbr = code_and_output(
            store_then_branch_load,
            (x,),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("out_specs=", code_sbr)
        expected_sbr = torch.cat([x[:, :128] + 1.0, x[:, 128:] + 2.0], dim=1)
        torch.testing.assert_close(out_sbr, expected_sbr, rtol=0.0, atol=0.0)

    def test_emit_pipeline_nested_read_write(self) -> None:
        """Nested store-before-load keeps streaming via out_specs, while nested
        read-before-write keeps out on the outer BlockSpec."""
        x = torch.arange(32 * 256, device=DEVICE, dtype=torch.float32).reshape(32, 256)
        x17 = torch.arange(17 * 256, device=DEVICE, dtype=torch.float32).reshape(
            17, 256
        )

        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_store_then_load(x: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            tmp = torch.empty_like(x)
            for _ in hl.grid(1):
                for tile_m in hl.tile(m):
                    for tile_k in hl.tile(k):
                        tmp[tile_m, tile_k] = x[tile_m, tile_k]
                        tmp[tile_m, tile_k] = tmp[tile_m, tile_k] + 1.0
            return tmp

        code_nstl, out_nstl = code_and_output(
            nested_store_then_load,
            (x,),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("out_specs=", code_nstl)
        torch.testing.assert_close(out_nstl, x + 1.0, rtol=0.0, atol=0.0)

        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_emit_pipeline_rmw(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for _ in hl.grid(1):
                for tile_m in hl.tile(m):
                    out[tile_m, :] = x[tile_m, :] + 1.0
                    for tile_n in hl.tile(n):
                        out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0
            return out

        _, out_nrmw = code_and_output(
            nested_emit_pipeline_rmw,
            (x17,),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(out_nrmw, x17 + 3.0, rtol=0.0, atol=0.0)

    def test_add_does_not_donate_inputs(self) -> None:
        """Verify that read-only inputs are not donated by the kernel.

        Regression test: the codegen used to mark all tensor args as outputs
        (including read-only inputs rebound by broadcast_tensors), causing JAX
        to donate their buffers.  Any external reference to the inputs would
        then fail with "Buffer has been deleted or donated".
        """
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        y = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        # Save copies to compare against after the kernel call.
        x_copy = x.clone()
        y_copy = y.clone()
        code, result = code_and_output(add_kernel, (x, y), block_size=256)
        torch.testing.assert_close(result, x_copy + y_copy)
        # Only the output (index 2) should be in _output_indices, not inputs.
        self.assertIn("_output_indices=[2]", code)
        # The original inputs must still be accessible (not donated).
        torch.testing.assert_close(x, x_copy)
        torch.testing.assert_close(y, y_copy)

    def test_wrapper_gather_before_loop_is_read_only_input(self) -> None:
        """A tensor created by eager wrapper code and only read by Pallas is not output."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def gather_then_tile(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            gathered = x[idx]
            out = torch.empty_like(gathered)
            for tile in hl.tile(out.size()):
                out[tile] = gathered[tile] + 1.0
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        idx = torch.arange(127, -1, -1, device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(gather_then_tile, (x, idx), block_sizes=[128])
        torch.testing.assert_close(result, x[idx] + 1.0)
        self.assertIn("_output_indices=[1]", code)
        self.assertIn("_inplace_indices=[]", code)

    def test_wrapper_gather_and_scatter_around_loop(self) -> None:
        """Eager prologue gather and epilogue scatter compose around Pallas."""

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def gather_tile_scatter(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            gathered = x[idx]
            out = torch.empty_like(gathered)
            for tile in hl.tile(out.size()):
                out[tile] = gathered[tile] + 1.0
            scattered = torch.empty_like(out)
            scattered[idx] = out
            return scattered

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        idx = torch.arange(127, -1, -1, device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(gather_tile_scatter, (x, idx), block_sizes=[128])
        expected = torch.empty_like(x)
        expected[idx] = x[idx] + 1.0
        torch.testing.assert_close(result, expected)
        self.assertIn("_inplace_indices=[]", code)

    def test_add_2d(self) -> None:
        args = (
            torch.randn(64, 512, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 512, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(pallas_add_2d, args, block_sizes=[8, 512])
        torch.testing.assert_close(result, args[0] + args[1])

    def test_arange(self) -> None:
        x = torch.randn(8, 64, device=DEVICE, dtype=torch.float32)
        offsets = torch.arange(64, device=DEVICE, dtype=torch.int32).float()
        code, result = code_and_output(pallas_arange_add, (x,), block_size=8)
        torch.testing.assert_close(result, x + offsets[None, :])
        self.assertIn("jnp.arange", code)

    def test_where_rounds_scalar_before_widening(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, debug_dtype_asserts=False)
        def select(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x, dtype=torch.float32)
            for t in hl.tile(x.size(0)):
                out[t] = torch.where(x[t] < 0, y[0], x[t])
            return out

        x = torch.arange(-64, 64, device=DEVICE, dtype=torch.bfloat16)
        y = torch.full((128,), 0.3, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(select, (x, y), block_size=128)
        # TPU eager keeps the scalar in fp32 here. CPU eager rounds
        # the zero-dimensional tensor to bf16 before widening.
        host = x.cpu()
        expected = torch.where(host < 0, y.cpu()[0], host).float()
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    def test_bool_view_expand_where(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def pallas_bool_view_expand_where(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([m, n]):
                mask = x[tile_m, 0] > 0
                mask_2d = mask.view(tile_m.block_size, 1).expand(
                    tile_m.block_size, tile_n.block_size
                )
                out[tile_m, tile_n] = torch.where(mask_2d, x[tile_m, tile_n], 0.0)
            return out

        x = torch.randn(16, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_bool_view_expand_where,
            (x,),
            block_sizes=[16, 128],
        )

        expected = torch.where(x[:, :1] > 0, x, torch.zeros_like(x))
        torch.testing.assert_close(result, expected)
        self.assertIn("astype(jnp.int32)", code)

    def test_indirect_gather_with_tiled_dim(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def pallas_indirect_gather_with_tiled_dim(
            values: torch.Tensor, indices: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty([indices.size(0), values.size(1)], device=values.device)
            for tile_m, tile_n in hl.tile(out.size()):
                out[tile_m, tile_n] = values[indices[tile_m], tile_n]
            return out

        values = torch.randn(16, 8, device=DEVICE, dtype=torch.float32)
        indices = torch.randperm(16, device=DEVICE).to(torch.int32)
        code, result = code_and_output(
            pallas_indirect_gather_with_tiled_dim,
            (values, indices),
            block_sizes=[4, 4],
        )

        torch.testing.assert_close(result, values[indices.to(torch.int64), :])
        self.assertIn("values[:,", code)

    def test_scatter_store(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = torch.randn(16, 8, device=DEVICE, dtype=dtype)
                indices = torch.randperm(16, device=DEVICE).to(torch.int32)
                code, result = code_and_output(
                    pallas_scatter_store, (values, indices), block_sizes=[4, 4]
                )

                expected = torch.zeros_like(values)
                expected[indices.to(torch.int64)] = values
                torch.testing.assert_close(result, expected)
                self.assertIn("one_hot", code)
                self.assertIn("jnp.triu", code)
                self.assertIn("row_to_lane", code)
                self.assertIn("jnp.swapaxes", code)
                self.assertIn("bitcast_convert_type", code)
                self.assertIn("jnp.where", code)
                self.assertIn("dot_general", code)

    def test_scatter_store_duplicate_indices(self) -> None:
        values = torch.randn(16, 8, device=DEVICE, dtype=torch.float32)
        indices = torch.tensor(
            [0, 1, 1, 2, 4, 4, 4, 8, 8, 9, 10, 10, 12, 13, 14, 14],
            device=DEVICE,
            dtype=torch.int32,
        )
        code, result = code_and_output(
            pallas_scatter_store, (values, indices), block_sizes=[16, 8]
        )

        expected = torch.zeros_like(values)
        expected[indices.to(torch.int64)] = values
        torch.testing.assert_close(result, expected)

    def test_scalar_tensor_index_store(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scalar_tensor_index_store(
            values: torch.Tensor, output_row: torch.Tensor
        ) -> torch.Tensor:
            m, n = values.size()
            out = torch.zeros([4, m, n], dtype=values.dtype, device=values.device)
            row = output_row[0]
            for tile_m, tile_n in hl.tile(values.size()):
                out[row, tile_m, tile_n] = values[tile_m, tile_n]
            return out

        values = torch.randn(8, 128, device=DEVICE, dtype=torch.float32)
        output_row = torch.tensor([2], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            scalar_tensor_index_store,
            (values, output_row),
            block_sizes=[8, 128],
        )

        expected = torch.zeros(4, 8, 128, device=DEVICE)
        expected[2] = values
        torch.testing.assert_close(result, expected)

    def test_computed_scalar_tensor_index_store(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def computed_scalar_tensor_index_store(
            values: torch.Tensor, output_row: torch.Tensor
        ) -> torch.Tensor:
            m, n = values.size()
            out = torch.zeros([4, m, n], dtype=values.dtype, device=values.device)
            row = (output_row[0] + 1) % 4
            for tile_m, tile_n in hl.tile(values.size()):
                out[row, tile_m, tile_n] = values[tile_m, tile_n]
            return out

        values = torch.randn(8, 128, device=DEVICE, dtype=torch.float32)
        output_row = torch.tensor([2], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            computed_scalar_tensor_index_store,
            (values, output_row),
            block_sizes=[8, 128],
        )

        expected = torch.zeros(4, 8, 128, device=DEVICE)
        expected[3] = values
        torch.testing.assert_close(result, expected)

    def test_scalar_tensor_index_loads_metadata(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def load_metadata(values: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [starts.size(0), 8], dtype=values.dtype, device=values.device
            )
            for block in hl.grid(starts.size(0)):
                start = starts[block]
                for lane in hl.static_range(8):
                    out[block, lane] = values[start + lane]
            return out

        values = torch.arange(64, device=DEVICE, dtype=torch.int32)
        starts = torch.tensor([0, 8, 24, 48], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            load_metadata,
            (values, starts),
            pallas_loop_type="fori_loop",
        )

        expected = torch.stack([values[start : start + 8] for start in starts.tolist()])
        torch.testing.assert_close(result, expected)

    def test_computed_scalar_selects_staged_matmul_weight(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def dynamic_weight_matmul(
            values: torch.Tensor,
            weights: torch.Tensor,
            expert_ids: torch.Tensor,
        ) -> torch.Tensor:
            blocks, rows, k = values.size()
            n = weights.size(2)
            out = torch.empty(
                [blocks, rows, n], dtype=values.dtype, device=values.device
            )
            for block in hl.grid(blocks):
                expert = expert_ids[block]
                for tile_m, tile_n in hl.tile([rows, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(
                            acc,
                            values[block, tile_m, tile_k],
                            weights[expert, tile_k, tile_n],
                        )
                    out[block, tile_m, tile_n] = acc
            return out

        values = torch.randn(3, 8, 256, device=DEVICE, dtype=torch.bfloat16)
        weights = torch.randn(4, 256, 128, device=DEVICE, dtype=torch.bfloat16)
        expert_ids = torch.tensor([2, 0, 3], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            dynamic_weight_matmul,
            (values, weights, expert_ids),
            block_sizes=[8, 128, 128],
            pallas_loop_type="fori_loop",
        )

        expected = torch.stack(
            [values[0] @ weights[2], values[1] @ weights[0], values[2] @ weights[3]]
        )
        torch.testing.assert_close(result, expected)

    @skipIfPallasInterpret("JAX Pallas interpret cannot dynamically slice a VMEM Ref")
    def test_scalar_tensor_index_with_minor_dimension_selects(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def select_member_and_minor_dimensions(
            table: torch.Tensor,
            member_ids: torch.Tensor,
        ) -> torch.Tensor:
            blocks = member_ids.size(0)
            rows = table.size(1)
            cols = table.size(3)
            out = torch.empty(
                [blocks, rows, cols], dtype=table.dtype, device=table.device
            )
            for block in hl.grid(blocks):
                member = member_ids[block]
                for tile_m, tile_n in hl.tile([rows, cols]):
                    out[block, tile_m, tile_n] = table[member, tile_m, 0, tile_n, 1]
            return out

        table = torch.randn(4, 8, 2, 128, 2, device=DEVICE, dtype=torch.bfloat16)
        member_ids = torch.tensor([2, 0, 3], device=DEVICE, dtype=torch.int32)
        _, result = code_and_output(
            select_member_and_minor_dimensions,
            (table, member_ids),
            block_sizes=[8, 128],
        )

        expected = torch.stack(
            [table[2, :, 0, :, 1], table[0, :, 0, :, 1], table[3, :, 0, :, 1]]
        )
        torch.testing.assert_close(result, expected)

    def test_tensor_index_atomic_add_raises(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def atomic_add_tensor_index(
            values: torch.Tensor, indices: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(values)
            for tile in hl.tile(values.size(0)):
                hl.atomic_add(out, [indices[tile]], values[tile])
            return out

        values = torch.randn(16, device=DEVICE, dtype=torch.float32)
        indices = torch.randperm(16, device=DEVICE).to(torch.int32)

        with self.assertRaisesRegex(
            NotImplementedError,
            "tensor-indexed memory op is not supported for op=atomic_add",
        ):
            code_and_output(
                atomic_add_tensor_index,
                (values, indices),
                block_size=16,
            )

    @skipIfPallas("indirect access is unsupported by both one-hot and DMA lowering")
    def test_scatter_store_multiple_tensor_indices_raises(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scatter_store_multiple_tensor_indices(
            values: torch.Tensor, row_indices: torch.Tensor, col_indices: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros(
                [values.size(0), values.size(0)],
                dtype=values.dtype,
                device=values.device,
            )
            for tile in hl.tile(values.size(0)):
                out[row_indices[tile], col_indices[tile]] = values[tile, tile]
            return out

        values = torch.randn(16, 16, device=DEVICE, dtype=torch.float32)
        row_indices = torch.randperm(16, device=DEVICE).to(torch.int32)
        col_indices = torch.randperm(16, device=DEVICE).to(torch.int32)

        with self.assertRaisesRegex(
            NotImplementedError,
            "multiple indirect dims are not supported",
        ):
            code_and_output(
                scatter_store_multiple_tensor_indices,
                (values, row_indices, col_indices),
                block_size=16,
            )

    def test_inplace_add(self) -> None:
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        y = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        expected = x + y
        # Use block_size=1024 so grid=1; with grid>1 the full-array
        # access pattern causes inplace mutations to accumulate.
        code, result = code_and_output(pallas_inplace_add, (x, y), block_size=1024)
        # x should be mutated in place
        torch.testing.assert_close(x, expected)

    def test_shared_output_disjoint_rows(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
        def pallas_shared_output_disjoint_rows(x: torch.Tensor) -> torch.Tensor:
            for row in hl.grid(2):
                x[row, :] = x[row, :] + (row + 10)
            return x

        x = torch.zeros([2, 128], device=DEVICE, dtype=torch.float32)
        expected = torch.stack(
            [
                torch.full([128], 10.0, device=DEVICE),
                torch.full([128], 11.0, device=DEVICE),
            ]
        )
        code, result = code_and_output(pallas_shared_output_disjoint_rows, (x,))
        torch.testing.assert_close(result, expected)

    def test_pointwise_mul(self) -> None:
        args = (
            torch.randn(1024, device=DEVICE, dtype=torch.float32),
            torch.randn(1024, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(pallas_mul, args, block_size=256)
        x, y = args
        torch.testing.assert_close(out, x * y)

    def test_pointwise_relu(self) -> None:
        args = (torch.randn(1024, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(pallas_relu, args, block_size=256)
        (x,) = args
        torch.testing.assert_close(out, torch.relu(x))

    def test_pointwise_sin(self) -> None:
        args = (torch.randn(1024, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(pallas_sin, args, block_size=256)
        (x,) = args
        torch.testing.assert_close(out, torch.sin(x))

    def test_pointwise_sigmoid(self) -> None:
        # float16 is not supported by TPU Pallas Mosaic lowering
        # ("Not implemented: offset not aligned to sublanes")
        args = (torch.randn(1024, device=DEVICE, dtype=torch.float32),)
        code, out = code_and_output(pallas_sigmoid, args, block_size=256)
        (x,) = args
        torch.testing.assert_close(out, torch.sigmoid(x), rtol=1e-5, atol=1e-5)

    def test_pointwise_chain(self) -> None:
        args = (
            torch.randn(1024, device=DEVICE, dtype=torch.float32),
            torch.randn(1024, device=DEVICE, dtype=torch.float32),
        )
        code, out = code_and_output(pallas_pointwise_chain, args, block_size=256)
        x, y = args
        expected = torch.sigmoid(torch.sin(torch.relu(x * y)))
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    def test_a_scalar_is_stored_in_the_tensor_s_dtype(self) -> None:
        # A ref takes its own dtype only: an int32 or a bool stored into a
        # float32 tensor, or a float into an int32 one, raised ``Invalid
        # dtype for `swap``` when the kernel ran.  The float for the int32
        # tensor is written in the kernel and the dtype holds it.
        @helion.kernel(backend="pallas", static_shapes=True)
        def stored(x: torch.Tensor, y: torch.Tensor, s: float, n: int):
            a = torch.empty_like(x)
            b = torch.empty_like(x)
            c = torch.empty_like(x)
            d = torch.empty_like(y)
            for tile in hl.tile(x.size(0)):
                a[tile] = n
                b[tile] = s > 1.0
                c[tile] = 3
                d[tile] = 2.5
            return a, b, c, d

        x = torch.zeros(8, device=DEVICE, dtype=torch.float32)
        y = torch.zeros(8, device=DEVICE, dtype=torch.int32)
        code, (a, b, c, d) = code_and_output(stored, (x, y, 2.5, -7), block_sizes=[8])
        self.assertIn("lax.convert_element_type(n, jnp.float32)", code)
        self.assertIn("lax.convert_element_type(2.5, jnp.int32)", code)
        torch.testing.assert_close(a, torch.full_like(x, -7.0))
        torch.testing.assert_close(b, torch.ones_like(x))
        torch.testing.assert_close(c, torch.full_like(x, 3.0))
        # Towards zero, as a float stored into an integer tensor is.
        torch.testing.assert_close(d, torch.full_like(y, 2))

        # A scalar of the tensor's dtype is stored as it is.
        @helion.kernel(backend="pallas", static_shapes=True)
        def same(x: torch.Tensor, y: torch.Tensor, s: float, n: int):
            a = torch.empty_like(x)
            d = torch.empty_like(y)
            for tile in hl.tile(x.size(0)):
                a[tile] = s
                d[tile] = n
            return a, d

        code, (a, d) = code_and_output(same, (x, y, 2.5, -7), block_sizes=[8])
        self.assertNotIn("lax.convert_element_type", code)
        torch.testing.assert_close(a, torch.full_like(x, 2.5))
        torch.testing.assert_close(d, torch.full_like(y, -7))

        # Eager's store raises for a float that the integer dtype does not
        # hold, and generated code would store some value: such a float is
        # refused, and so is a float argument, whose value the compiler does
        # not know.
        def argument(y: torch.Tensor, s: float) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                y[tile] = s
            return y

        def past_the_range(y: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                y[tile] = 1e10
            return y

        def below_zero(u: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                u[tile] = -1.5
            return u

        def wide_int(h: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(h.size(0)):
                h[tile] = 100000
            return h

        def int_argument(h: torch.Tensor, n: int) -> torch.Tensor:
            for tile in hl.tile(h.size(0)):
                h[tile] = n
            return h

        # Eager's store raises for a number past the range of a 16-bit
        # float tensor as well (65504 for float16); a float argument is a
        # float32 and an int argument an int32, which bfloat16 holds.
        bytes_ = torch.zeros(8, device=DEVICE, dtype=torch.uint8)
        half = torch.zeros(8, device=DEVICE, dtype=torch.float16)
        brain = torch.zeros(8, device=DEVICE, dtype=torch.bfloat16)
        refused = (
            (argument, (y, 2.5), "not written in the kernel"),
            (past_the_range, (y,), r"10000000000\.0 .* does not hold it"),
            (below_zero, (bytes_,), r"-1\.5 .* does not hold it"),
            (argument, (half, 2.5), r"(?s)not written in the kernel.*\.float16"),
            (argument, (brain, 2.5), r"(?s)not written in the kernel.*\.bfloat16"),
            (past_the_range, (half,), r"(?s)10000000000\.0.*does not hold it"),
            (wide_int, (half,), r"(?s)100000.*does not hold it"),
            (int_argument, (half, 3), r"(?s)an int scalar.*\.float16"),
        )
        for fn, args, text in refused:
            kernel = helion.kernel(fn, backend="pallas", static_shapes=True)
            with (
                self.subTest(kernel=fn.__name__),
                self.assertRaisesRegex(helion.exc.BackendUnsupported, text),
            ):
                code_and_output(kernel, args, block_sizes=[8])
        # bfloat16 holds both numbers, and an int argument.  Each launch
        # writes a tensor of its own: on a TPU the written tensor is donated,
        # and a lazy clone of one tensor refers to that tensor's buffer.
        for fn, number in ((past_the_range, 1e10), (wide_int, 100000)):
            kernel = helion.kernel(fn, backend="pallas", static_shapes=True)
            fresh = torch.zeros(8, device=DEVICE, dtype=torch.bfloat16)
            _, out = code_and_output(kernel, (fresh,), block_sizes=[8])
            torch.testing.assert_close(out, torch.full_like(brain, number))
        kernel = helion.kernel(int_argument, backend="pallas", static_shapes=True)
        fresh = torch.zeros(8, device=DEVICE, dtype=torch.bfloat16)
        _, out = code_and_output(kernel, (fresh, 100000), block_sizes=[8])
        torch.testing.assert_close(out, torch.full_like(brain, 100000))

        # Whatever the caller's default device: on a meta one
        # ``torch.as_tensor`` makes a tensor without looking at the number.
        kernel = helion.kernel(past_the_range, backend="pallas", static_shapes=True)
        with (
            torch.device("meta"),
            self.assertRaisesRegex(helion.exc.BackendUnsupported, "does not hold it"),
        ):
            kernel.bind((y,)).to_triton_code(helion.Config(block_sizes=[8]))

        # The rule is for tensors of integers: a complex tensor holds every
        # float, written or an argument, and gets the conversion.
        @helion.kernel(backend="pallas", static_shapes=True)
        def into_complex(a: torch.Tensor, b: torch.Tensor, s: float):
            for tile in hl.tile(a.size(0)):
                a[tile] = 2.5
                b[tile] = s
            return a, b

        z = torch.zeros(8, device=DEVICE, dtype=torch.complex64)
        code = into_complex.bind((z, z.clone(), 2.5)).to_triton_code(
            helion.Config(block_sizes=[8])
        )
        self.assertIn("lax.convert_element_type(2.5, jnp.complex64)", code)
        self.assertIn("lax.convert_element_type(s, jnp.complex64)", code)

    def test_an_atomic_converts_only_a_float_that_the_integer_tensor_holds(
        self,
    ) -> None:
        """Reference mode converts an atomic's number with
        ``torch.as_tensor(number, dtype=target.dtype)``, which raises for a
        float that an integer dtype does not hold (``1e10``; a negative
        float for a uint8).  Generated code would give such a float some
        value, so a float is converted only where it is written in the
        kernel and the dtype holds it.  Where the float would be stored
        (every atomic but the sum and the expected value of a
        compare-and-swap), one that the dtype does not hold is refused, and
        so is a scalar argument, whose value the compiler does not know."""

        def exchange(y: torch.Tensor, s: float) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                hl.atomic_xchg(y, [tile], s)
            return y

        def maximum(y: torch.Tensor, s: float) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                hl.atomic_max(y, [tile], s)
            return y

        def minimum(y: torch.Tensor, s: float) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                hl.atomic_min(y, [tile], s * 2.0)
            return y

        def bits(y: torch.Tensor, s: float) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                hl.atomic_or(y, [tile], s)
            return y

        def new_value(y: torch.Tensor, s: float) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                hl.atomic_cas(y, [tile], 44, s)
            return y

        def past_the_range(y: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(y.size(0)):
                hl.atomic_max(y, [tile], 1e10)
            return y

        def below_zero(u: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_xchg(u, [tile], -1.5)
            return u

        ints = torch.full([8], 44, device=DEVICE, dtype=torch.int32)
        bytes_ = torch.full([8], 44, device=DEVICE, dtype=torch.uint8)
        refused = (
            (exchange, (ints, 2.5), "not written in the kernel"),
            (maximum, (ints, 2.5), "not written in the kernel"),
            (minimum, (ints, 2.5), "not written in the kernel"),
            (bits, (ints, 2.5), "not written in the kernel"),
            (new_value, (ints, 2.5), "not written in the kernel"),
            (past_the_range, (ints,), r"10000000000\.0 .* does not hold it"),
            (below_zero, (bytes_,), r"-1\.5 .* does not hold it"),
        )
        for fn, args, text in refused:
            kernel = helion.kernel(fn, backend="pallas", static_shapes=True)
            with (
                self.subTest(kernel=fn.__name__),
                self.assertRaisesRegex(helion.exc.BackendUnsupported, text),
            ):
                code_and_output(kernel, args, block_sizes=[8])

        # In the sum and as the expected value a float is not stored.  One
        # that the dtype does not hold stays a float there: the sum is made
        # in float and converted once, and 300.5 equals no int8 element (as
        # an int8 it would be the 44 and swap).  A float argument is
        # converted, as a written float that the dtype holds is: 44.5
        # expects the element 44.
        @helion.kernel(backend="pallas", static_shapes=True)
        def unstored(y: torch.Tensor, b: torch.Tensor, w: torch.Tensor, s: float):
            for tile in hl.tile(y.size(0)):
                hl.atomic_add(y, [tile], 1e10)
                hl.atomic_cas(b, [tile], 300.5, 9)
                hl.atomic_cas(w, [tile], s, 9)
            return y, b, w

        small = torch.full([8], 44, device=DEVICE, dtype=torch.int8)
        code, (_, b, w) = code_and_output(
            unstored, (ints.clone(), small, small.clone(), 44.5), block_sizes=[8]
        )
        self.assertIn("_prev + jnp.broadcast_to(10000000000.0", code)
        self.assertIn("== jnp.broadcast_to(300.5", code)
        self.assertIn("lax.convert_element_type(s, jnp.int8)", code)
        torch.testing.assert_close(b, torch.full_like(small, 44))
        torch.testing.assert_close(w, torch.full_like(small, 9))

    @parametrize("static_shapes", (True, False))
    @parametrize("loop_type", ("unroll", "fori_loop", "emit_pipeline"))
    def test_int_argument_arithmetic(self, static_shapes: bool, loop_type: str) -> None:
        @helion.kernel(
            backend="pallas",
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=[128], pallas_loop_type=loop_type),
        )
        def compute(x: torch.Tensor, n: int, m: int):
            added = torch.empty_like(x)
            stored = torch.empty_like(x)
            masked = torch.empty_like(x)
            summed = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                added[tile] = x[tile] + n * m
                stored[tile] = n * m
                hl.store(masked, [tile], n * m, extra_mask=True)
                summed[tile] = x[tile] + (n + m)
            return added, stored, masked, summed

        x = torch.ones(128, device=DEVICE, dtype=torch.float32)
        for n, m in (
            (50000, 100000),
            (70000, 70000),
            (2000000000, 2000000000),
            (-50000, 100000),
            (7, 11),
        ):
            added, stored, masked, summed = compute(x, n, m)
            torch.testing.assert_close(added, x + n * m, rtol=0, atol=0)
            torch.testing.assert_close(
                stored, torch.full_like(x, n * m), rtol=0, atol=0
            )
            torch.testing.assert_close(masked, stored, rtol=0, atol=0)
            torch.testing.assert_close(summed, x + (n + m), rtol=0, atol=0)

    def test_int_argument_product_rounds_once(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[128]))
        def add(x: torch.Tensor, n: int, m: int):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + (n * m + 1)
            return out

        x = torch.zeros(128, device=DEVICE)
        # Just past a midpoint that rounds down after conversion to double.
        n, m = 2**30, 2**30 + 64
        expected = torch.full_like(x, n * m + 1)
        torch.testing.assert_close(add(x, n, m), expected, rtol=0, atol=0)

    def test_int_argument_fill_operands(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
        def fill(x: torch.Tensor, n: int, m: int):
            first = torch.empty_like(x)
            second = torch.empty_like(x)
            for t in hl.tile(128, block_size=128):
                first[t] = hl.full([t], n * m, dtype=torch.float32)
                second[t] = torch.full(
                    [128], n * m, dtype=torch.float32, device=x.device
                )
            return first, second

        x = torch.zeros(128, device=DEVICE)
        for n, m in ((50000, 100000), (70000, 70000), (7, 11)):
            expected = torch.full_like(x, n * m)
            torch.testing.assert_close(
                fill(x, n, m), (expected, expected), rtol=0, atol=0
            )

    def test_int_argument_conversion_in_empty_loop(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
        def assign(x: torch.Tensor, end: int, n: int, m: int, k: int):
            for t in hl.tile(end, block_size=128):
                x[t] = n * m * k
            return x

        x = torch.ones(128, device=DEVICE)
        n = 2**22
        torch.testing.assert_close(assign(x, 0, n, n, n), torch.ones_like(x))
        with self.assertRaisesRegex(ValueError, "Overflow"):
            assign(x, 128, n, n, n)
        torch.testing.assert_close(assign(x, 128, 3, 5, 7), torch.full_like(x, 105))

    def test_int_argument_boolean_conversion(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
        def assign(out, n: int, m: int):
            first = torch.empty_like(out)
            second = torch.empty_like(out)
            for t in hl.tile(128, block_size=128):
                out[t] = n * m
                first[t] = hl.full([t], n * m, dtype=torch.bool)
                second[t] = torch.full(
                    [128], n * m, dtype=torch.bool, device=out.device
                )
            return out, first, second

        x = torch.empty(128, device=DEVICE, dtype=torch.bool)
        for n in (65536, 0, -65536):
            expected = torch.full_like(x, n * 65536)
            torch.testing.assert_close(assign(x, n, 65536), (expected,) * 3)

    def test_int_argument_conversion_keeps_the_index(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
        def assign(flags, values, n: int, m: int):
            for _ in hl.grid(1):
                v = n * m
                flags[v] = v
                hl.atomic_add(values, [v], v)
            return flags, values

        values = torch.zeros(128, device=DEVICE)
        expected = torch.arange(128, device=DEVICE) == 6
        torch.testing.assert_close(
            assign(values.bool(), values, 2, 3), (expected, expected.float() * 6)
        )

    def test_int_argument_atomic_operands(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
        def update(x, cas, ints, n: int, m: int):
            for t in hl.tile(128, block_size=128):
                hl.atomic_add(x, [t], n * m)
                hl.atomic_cas(cas, [t], n * m, n * m + 65536)
                hl.atomic_xchg(ints, [t], n * m)
            return x, cas, ints

        x = torch.zeros(128, device=DEVICE)
        for n, m in ((50000, 100000), (-70000, 70000), (7, 11)):
            product = torch.full_like(x, n * m)
            # Integer atomic operands wrap through int64 in reference mode.
            wrapped = torch.full([128], n * m, dtype=torch.int64).int().to(DEVICE)
            torch.testing.assert_close(
                update(x.clone(), product.clone(), x.int(), n, m),
                (product, torch.full_like(x, n * m + 65536), wrapped),
                rtol=0,
                atol=0,
            )

    @parametrize("loop_type", ("fori_loop", "emit_pipeline"))
    def test_int_argument_overflow_preserves_dma_output(self, loop_type: str) -> None:
        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[], pallas_loop_type=loop_type),
        )
        def assign(out, n: int, m: int):
            for _ in hl.grid(1):
                for t in hl.tile(256, block_size=128):
                    out[t] = n * m
            return out

        initial = torch.full([256], -73, device=DEVICE, dtype=torch.int32)
        out = initial.clone()
        self.assertIn("_hbm_arg_indices", assign.bind((out, 7, 11)).to_code())
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            assign(out, 70000, 70000)
        torch.testing.assert_close(out, initial)
        torch.testing.assert_close(assign(out, 7, 11), torch.full_like(out, 77))

    def test_int_argument_store_in_device_branch(self) -> None:
        import jax
        import jax.numpy as jnp

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def assign(x, flags, n: int, m: int):
            for t in hl.tile(256, block_size=128):
                if flags[t.begin] > 0:
                    x[t] = n * m
            return x

        x = torch.zeros(256, device=DEVICE, dtype=torch.int32)
        flags = torch.zeros_like(x)
        torch.testing.assert_close(assign(x, flags, 70000, 70000), torch.zeros_like(x))
        flags[128] = 1
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            assign(x, flags, 70000, 70000)
        torch.testing.assert_close(x, torch.zeros_like(x))
        torch.testing.assert_close(
            assign(x, flags, 7, 11), torch.arange(256, device=DEVICE).ge(128).int() * 77
        )
        call = jax.jit(assign.jax_fn, static_argnums=(2, 3))
        values = jnp.full(256, -73, dtype=jnp.int32)
        skipped = jnp.zeros_like(values)
        self.assertEqual(call(values, skipped, 70000, 70000).tolist(), values.tolist())
        taken = skipped.at[128].set(1)
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            assign.jax_fn(values, taken, 70000, 70000)
        if is_pallas_interpret():
            # The CPU callback error is synchronous at block_until_ready.
            with self.assertRaisesRegex(RuntimeError, "without overflow"):
                jax.block_until_ready(call(values, taken, 70000, 70000))
        self.assertEqual(call(values, taken, 7, 11).tolist(), [-73] * 128 + [77] * 128)

    def test_int_argument_store_overflow(self) -> None:
        @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[128]))
        def assign(x: torch.Tensor, n: int, m: int, end: int):
            for tile in hl.tile(end):
                x[tile] = n * m
            return x

        x = torch.zeros(128, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(assign(x, 7, 11, 128), torch.full_like(x, 77))
        torch.testing.assert_close(assign(x, 70000, 70000, 0), torch.full_like(x, 77))
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            assign(x, 70000, 70000, 128)

    def test_an_atomic_takes_a_scalar_in_the_tensor_s_dtype(self) -> None:
        # The new value of an exchange goes into the ref as a store's value
        # does, and a maximum, a minimum and the new value of a
        # compare-and-swap meet the previous value first: a scalar that
        # leaves the result in another dtype raised ``Invalid dtype for
        # `swap``` when the kernel ran.  ``atomic_add`` casts its sum.  The
        # float of the two integer tensors is written in the kernel: a float
        # argument there is refused (the test above).
        @helion.kernel(backend="pallas", static_shapes=True)
        def atomics(
            x: torch.Tensor, y: torch.Tensor, h: torch.Tensor, s: float, n: int
        ):
            a = torch.zeros_like(x)
            b = torch.zeros_like(x)
            c = torch.zeros_like(y)
            d = torch.zeros_like(h)
            e = torch.zeros_like(h)
            f = torch.zeros_like(h)
            g = torch.zeros_like(y)
            for tile in hl.tile(x.size(0)):
                hl.atomic_xchg(a, [tile], n)
                hl.atomic_xchg(b, [tile], 3)
                hl.atomic_xchg(c, [tile], 2.5)
                hl.atomic_max(d, [tile], s)
                hl.atomic_min(e, [tile], -s)
                hl.atomic_cas(f, [tile], 0.0, s)
                hl.atomic_max(g, [tile], 2.5)
            return a, b, c, d, e, f, g

        # The 16-bit float tensors are float16 in interpret mode and bfloat16
        # on a TPU, whose Mosaic loads no float16 vector ("Invalid vector type
        # for load").
        half = torch.float16 if is_pallas_interpret() else torch.bfloat16
        half_name = str(half).removeprefix("torch.")
        x = torch.zeros(8, device=DEVICE, dtype=torch.float32)
        y = torch.zeros(8, device=DEVICE, dtype=torch.int32)
        h = torch.zeros(8, device=DEVICE, dtype=half)
        code, (a, b, c, d, e, f, g) = code_and_output(
            atomics, (x, y, h, 2.5, -7), block_sizes=[8]
        )
        self.assertIn("lax.convert_element_type(n, jnp.float32)", code)
        self.assertIn(f"lax.convert_element_type(s, jnp.{half_name})", code)
        torch.testing.assert_close(a, torch.full_like(x, -7.0))
        torch.testing.assert_close(b, torch.full_like(x, 3.0))
        # Towards zero, as a float stored into an integer tensor is.
        torch.testing.assert_close(c, torch.full_like(y, 2))
        torch.testing.assert_close(d, torch.full_like(h, 2.5))
        torch.testing.assert_close(e, torch.full_like(h, -2.5))
        torch.testing.assert_close(f, torch.full_like(h, 2.5))
        torch.testing.assert_close(g, torch.full_like(y, 2))

        # A scalar that gives the tensor's dtype is taken as it is: the same
        # dtype in an exchange, and beside the previous value a bool, an int
        # with float32 and a written int with any number.
        @helion.kernel(backend="pallas", static_shapes=True)
        def same(x: torch.Tensor, y: torch.Tensor, s: float, n: int):
            a = torch.zeros_like(x)
            b = torch.zeros_like(x)
            c = torch.zeros_like(x)
            d = torch.zeros_like(y)
            e = torch.zeros_like(x)
            for tile in hl.tile(x.size(0)):
                hl.atomic_xchg(a, [tile], s)
                hl.atomic_max(b, [tile], n)
                hl.atomic_cas(c, [tile], 0.0, n)
                hl.atomic_min(d, [tile], -3)
                hl.atomic_max(e, [tile], s > 1.0)
            return a, b, c, d, e

        code, (a, b, c, d, e) = code_and_output(same, (x, y, 2.5, 7), block_sizes=[8])
        self.assertNotIn("lax.convert_element_type", code)
        torch.testing.assert_close(a, torch.full_like(x, 2.5))
        torch.testing.assert_close(b, torch.full_like(x, 7.0))
        torch.testing.assert_close(c, torch.full_like(x, 7.0))
        torch.testing.assert_close(d, torch.full_like(y, -3))
        torch.testing.assert_close(e, torch.ones_like(x))

        # The expected value of a compare-and-swap is compared with the
        # tensor's elements, so it is taken in their dtype first, as
        # reference mode takes it: 1.5 is 1 for an int32 tensor and 0.1 is
        # the 16-bit float's 0.1.  Compared as float32, neither equals an
        # element.
        @helion.kernel(backend="pallas", static_shapes=True)
        def expected(y: torch.Tensor, h: torch.Tensor, e: float, t: float, s: float):
            for tile in hl.tile(y.size(0)):
                hl.atomic_cas(y, [tile], e, 2.5)
                hl.atomic_cas(h, [tile], t, s)
            return y, h

        ones = torch.ones(8, device=DEVICE, dtype=torch.int32)
        tenths = torch.full([8], 0.1, device=DEVICE, dtype=half)
        code, (a, b) = code_and_output(
            expected, (ones, tenths, 1.5, 0.1, 2.5), block_sizes=[8]
        )
        self.assertIn("lax.convert_element_type(e, jnp.int32)", code)
        self.assertIn(f"lax.convert_element_type(t, jnp.{half_name})", code)
        torch.testing.assert_close(a, torch.full_like(a, 2))
        torch.testing.assert_close(b, torch.full_like(b, 2.5))

        # Every atomic takes its scalar in the tensor's dtype before it
        # combines the two, as reference mode does.  A float added to an
        # integer tensor is truncated first (-3 + 2.75 is -1; the truncated
        # sum is 0), a bitwise atomic takes the truncated float (a written
        # one: a float argument is refused there), and a 16-bit float sum is
        # the sum of two values of that dtype.
        @helion.kernel(backend="pallas", static_shapes=True)
        def first(
            y: torch.Tensor, z: torch.Tensor, h: torch.Tensor, s: float, t: float
        ):
            for tile in hl.tile(y.size(0)):
                hl.atomic_add(y, [tile], s)
                hl.atomic_and(z, [tile], 2.75)
                hl.atomic_add(h, [tile], t)
            return y, z, h

        signed = (torch.arange(1024, device=DEVICE) % 8 - 4).to(torch.int32)
        bits = (torch.arange(1024, device=DEVICE) % 8).to(torch.int32)
        generator = torch.Generator().manual_seed(0)
        halves = (torch.randn(1024, generator=generator) * 3).to(
            device=DEVICE, dtype=half
        )
        # The launches write the tensors they are given, so the expected
        # values are taken from host copies made before each: on a TPU a
        # launch donates a tensor it writes, and a value computed lazily from
        # that tensor refers to its buffer.
        host_signed, host_bits, host_halves = (
            t.cpu().clone() for t in (signed, bits, halves)
        )
        scalar_first = host_halves + torch.as_tensor(0.1, dtype=half)
        sum_first = (host_halves.to(torch.float32) + 0.1).to(half)
        self.assertTrue(bool((scalar_first != sum_first).any()))
        want = (host_signed + 2, host_bits & 2, scalar_first)
        code, (a, b, c) = code_and_output(
            first, (signed, bits, halves, 2.75, 0.1), block_sizes=[1024]
        )
        torch.testing.assert_close(a.cpu(), want[0])
        torch.testing.assert_close(b.cpu(), want[1])
        self.assertTrue(torch.equal(c.cpu(), want[2]))

        # A tensor operand of another dtype is cast to the tensor's dtype
        # before the operation, as reference mode casts it.  A float tensor
        # added to an integer tensor is truncated first.  The maximum of the
        # uint8 element 1 and the int32 operand -2 is 254, the operand as a
        # uint8 (the two as int32 would leave 1).  The expected tensor of a
        # compare-and-swap is compared as the elements' dtype has it: 1.5
        # expects the int32 element 1, and the int32 300 the int8 element
        # 44.  One sum is left as it was: a float32 tensor into a 16-bit
        # float tensor is added in float32 and rounded once.  The maximum of
        # the uint8 tensor is made in int32 and narrowed: a TPU has no
        # maximum of 8-bit vectors (Mosaic does not legalize arith.maxui).
        @helion.kernel(backend="pallas", static_shapes=True)
        def operands(
            y: torch.Tensor,
            z: torch.Tensor,
            u: torch.Tensor,
            w: torch.Tensor,
            b: torch.Tensor,
            h: torch.Tensor,
            v: torch.Tensor,
            n: torch.Tensor,
        ):
            for tile in hl.tile(y.size(0)):
                hl.atomic_add(y, [tile], v[tile])
                hl.atomic_max(z, [tile], v[tile])
                hl.atomic_max(u, [tile], n[tile])
                hl.atomic_cas(w, [tile], v[tile], 2)
                hl.atomic_cas(b, [tile], n[tile], 2)
                hl.atomic_add(h, [tile], v[tile])
            return y, z, u, w, b, h

        minus = torch.full([1024], -3, device=DEVICE, dtype=torch.int32)
        zeros = torch.zeros(1024, device=DEVICE, dtype=torch.int32)
        bytes_ = torch.ones(1024, device=DEVICE, dtype=torch.uint8)
        ones = torch.ones(1024, device=DEVICE, dtype=torch.int32)
        wrapped = torch.full([1024], 44, device=DEVICE, dtype=torch.int8)
        tenths = (torch.randn(1024, generator=generator) * 0.1).to(DEVICE)
        tenths[:8] = 2.75
        tenths[8:16] = 1.5
        ints = torch.full([1024], -2, device=DEVICE, dtype=torch.int32)
        ints[8:16] = 300
        # ``halves`` holds the sums of the launch above.
        host = [
            t.cpu().clone()
            for t in (minus, zeros, bytes_, ones, wrapped, halves, tenths, ints)
        ]
        h_minus, h_zeros, h_bytes, h_ones, h_wrapped, h_halves, h_tenths, h_ints = host
        rounded_once = (h_halves.to(torch.float32) + h_tenths).to(half)
        want = (
            h_minus + h_tenths.to(torch.int32),
            torch.maximum(h_zeros, h_tenths.to(torch.int32)),
            torch.maximum(h_bytes, h_ints.to(torch.uint8)),
            torch.where(h_ones == h_tenths.to(torch.int32), 2, h_ones),
            torch.where(h_wrapped == h_ints.to(torch.int8), 2, h_wrapped),
            rounded_once,
        )
        self.assertEqual(want[0][0].item(), -1)
        self.assertEqual(want[2][0].item(), 254)
        self.assertEqual([want[3][0].item(), want[3][8].item()], [1, 2])
        self.assertEqual([want[4][0].item(), want[4][8].item()], [44, 2])
        code, got = code_and_output(
            operands,
            (minus, zeros, bytes_, ones, wrapped, halves, tenths, ints),
            block_sizes=[1024],
        )
        self.assertRegex(
            code,
            r"lax\.convert_element_type\(jnp\.maximum\("
            r"lax\.convert_element_type\(_prev\w*, jnp\.int32\), "
            r"lax\.convert_element_type\(lax\.convert_element_type\(\w+, "
            r"jnp\.uint8\), jnp\.int32\)\), jnp\.uint8\)",
        )
        for result, expected_result in zip(got, want, strict=True):
            self.assertTrue(torch.equal(result.cpu(), expected_result))

        # Into an int8 or a uint8 tensor every sum, maximum, minimum, and, or
        # and xor is made in int32 and narrowed: a TPU's Mosaic has no 8-bit
        # add ("Only vector<i16> and vector<i32> are supported") and no 8-bit
        # maximum (arith.maxui, arith.maxsi).  Both sides are widened from
        # their unsigned bits, the order of int8 values kept by flipping their
        # sign bits: from two sign extensions MLIR folds the maximum back to
        # 8 bits.  An int argument, a tensor of another dtype (cast first:
        # -150 is the uint8 106), a tensor of the same dtype and written ints,
        # which wrap into the dtype first as JAX's promotion and reference
        # mode take them (300 is the int8 44, -1 the uint8 255); sums wrap as
        # they do in 8 bits (250 + 10 is 4).  One launch per form, so that a
        # TPU tells each; the tensors are made on the host, the expected
        # values eager PyTorch's there, and each launch takes device tensors
        # of its own: it donates what it writes on a TPU.
        def add_int(u: torch.Tensor, n: int) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_add(u, [tile], n)
            return u

        def max_int(u: torch.Tensor, n: int) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_max(u, [tile], n)
            return u

        def min_int(u: torch.Tensor, n: int) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_min(u, [tile], n)
            return u

        def xor_int(u: torch.Tensor, n: int) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_xor(u, [tile], n)
            return u

        def add_tensor(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_add(u, [tile], v[tile])
            return u

        def max_tensor(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_max(u, [tile], v[tile])
            return u

        def and_tensor(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_and(u, [tile], v[tile])
            return u

        def min_7(u: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_min(u, [tile], 7)
            return u

        def max_300(u: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_max(u, [tile], 300)
            return u

        def max_minus_1(u: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_max(u, [tile], -1)
            return u

        steps = torch.arange(1024)
        u8 = (steps % 256).to(torch.uint8)
        i8 = (steps % 256 - 128).to(torch.int8)
        ints = (steps * 7 % 600 - 150).to(torch.int32)
        other_u8 = ((steps + 77) % 256).to(torch.uint8)
        other_i8 = ((steps * 3 + 5) % 256 - 128).to(torch.int8)

        def wrapped(number: int, like: torch.Tensor) -> torch.Tensor:
            return torch.full_like(like, number, dtype=torch.int64).to(like.dtype)

        cases = (
            ("uint8 + int argument", add_int, u8, 10, lambda h: h + wrapped(10, h)),
            ("int8 + int argument", add_int, i8, 100, lambda h: h + wrapped(100, h)),
            (
                "int8 max int argument",
                max_int,
                i8,
                -3,
                lambda h: torch.maximum(h, wrapped(-3, h)),
            ),
            (
                "int8 min int argument",
                min_int,
                i8,
                -3,
                lambda h: torch.minimum(h, wrapped(-3, h)),
            ),
            ("uint8 xor int argument", xor_int, u8, 5, lambda h: h ^ wrapped(5, h)),
            (
                "uint8 + int32 tensor",
                add_tensor,
                u8,
                ints,
                lambda h: h + ints.to(torch.uint8),
            ),
            (
                "uint8 max int32 tensor",
                max_tensor,
                u8,
                ints,
                lambda h: torch.maximum(h, ints.to(torch.uint8)),
            ),
            (
                "int8 and int32 tensor",
                and_tensor,
                i8,
                ints,
                lambda h: h & ints.to(torch.int8),
            ),
            (
                "uint8 + uint8 tensor",
                add_tensor,
                u8,
                other_u8,
                lambda h: h + other_u8,
            ),
            (
                "int8 max int8 tensor",
                max_tensor,
                i8,
                other_i8,
                lambda h: torch.maximum(h, other_i8),
            ),
            ("uint8 min 7", min_7, u8, None, lambda h: torch.minimum(h, wrapped(7, h))),
            (
                "int8 max 300",
                max_300,
                i8,
                None,
                lambda h: torch.maximum(h, wrapped(300, h)),
            ),
            (
                "uint8 max -1",
                max_minus_1,
                u8,
                None,
                lambda h: torch.maximum(h, wrapped(-1, h)),
            ),
        )
        self.assertEqual((u8 + wrapped(10, u8))[250].item(), 4)
        self.assertEqual(wrapped(300, i8)[0].item(), 44)
        self.assertEqual(wrapped(-1, u8)[0].item(), 255)
        unwidened = r"\(_prev\w* [+&|^]|jnp\.(maximum|minimum)\(_prev"
        for name, fn, target, operand, expect in cases:
            with self.subTest(form=name):
                kernel = helion.kernel(fn, backend="pallas", static_shapes=True)
                want = expect(target.clone())
                args: tuple[object, ...] = (target.clone().to(DEVICE),)
                if isinstance(operand, torch.Tensor):
                    args = (*args, operand.clone().to(DEVICE))
                elif operand is not None:
                    args = (*args, operand)
                code, got = code_and_output(kernel, args, block_sizes=[1024])
                self.assertIn("jnp.int32", code)
                self.assertNotRegex(code, unwidened)
                if target.dtype == torch.int8 and fn in (
                    max_int,
                    min_int,
                    max_tensor,
                    max_300,
                ):
                    self.assertIn("^ 128", code)
                self.assertTrue(torch.equal(got.cpu(), want))

        # A written float that the dtype does not hold stays a float in a
        # sum, which is made in float and converted once (-0.5 into the
        # uint8 2 is 1; reference mode raises for it), not on int32 lanes.
        @helion.kernel(backend="pallas", static_shapes=True)
        def float_sum(u: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_add(u, [tile], -0.5)
            return u

        bound = float_sum.bind((torch.full([8], 2, device=DEVICE, dtype=torch.uint8),))
        code = bound.to_triton_code(_bound_test_config(bound, block_size=8))
        self.assertIn("_prev + jnp.broadcast_to(-0.5", code)
        self.assertNotIn("jnp.int32", code)

        # A sum whose target dtype PyTorch does not promote compiles, as it
        # did (interpret mode cannot launch a uint32 tensor).
        @helion.kernel(backend="pallas", static_shapes=True)
        def histogram(hist: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(hist.size(0)):
                hl.atomic_add(hist, [tile], counts[tile])
            return hist

        hist = torch.zeros(8, device=DEVICE, dtype=torch.uint32)
        bound = histogram.bind((hist, torch.ones(8, device=DEVICE, dtype=torch.int32)))
        code = bound.to_triton_code(_bound_test_config(bound, block_size=8))
        self.assertIn("jnp.uint32", code)

    def test_an_atomic_casts_a_tensor_operand_as_reference_mode_does(self) -> None:
        """An atomic's tensor operand of another dtype is cast to the
        tensor's dtype before the operation, in reference mode as in
        compiled code.  Five cases in which the cast and the promotion of
        the two dtypes part, each against the same function in reference
        mode: the maximum of the uint8 element 1 and the int32 operand -2
        (254; as int32, 1) and the float32 operand -2.0 (254; converted
        straight to uint8 it is 0), the or of the uint8 element 1 and the
        float32 operand 2.75 (3; JAX has no or of a float), a
        compare-and-swap of the int32 element 1 that expects the float32 1.5
        (swapped; as float32, not), and one of the int8 element 44 that
        expects the int32 300 (swapped; as int32, not).  The maximum and the
        or of the uint8 tensor are made in int32 and narrowed: a TPU's Mosaic
        has no maximum of 8-bit vectors (``arith.maxui``).
        """

        def extremum(u: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_max(u, [tile], n[tile])
            return u

        def bits(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(u.size(0)):
                hl.atomic_or(u, [tile], v[tile])
            return u

        def expects_a_float(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(w.size(0)):
                hl.atomic_cas(w, [tile], v[tile], 2)
            return w

        def expects_an_int(b: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(b.size(0)):
                hl.atomic_cas(b, [tile], n[tile], 2)
            return b

        def full(value: float, dtype: torch.dtype) -> torch.Tensor:
            return torch.full([8], value, dtype=dtype)

        # A float tensor goes into uint8 through int32, as PyTorch takes it
        # through int64: -2.0 is 254, where a direct conversion saturates.
        cases = (
            ("extremum", extremum, full(1, torch.uint8), full(-2, torch.int32), 254),
            (
                "extremum of a float",
                extremum,
                full(1, torch.uint8),
                full(-2.0, torch.float32),
                254,
            ),
            ("bits", bits, full(1, torch.uint8), full(2.75, torch.float32), 3),
            (
                "expects_a_float",
                expects_a_float,
                full(1, torch.int32),
                full(1.5, torch.float32),
                2,
            ),
            (
                "expects_an_int",
                expects_an_int,
                full(44, torch.int8),
                full(300, torch.int32),
                2,
            ),
        )
        for name, fn, target, operand, value in cases:
            with self.subTest(kernel=name):
                compiled = helion.kernel(fn, backend="pallas", static_shapes=True)
                reference = helion.kernel(
                    fn, static_shapes=True, ref_mode=helion.RefMode.EAGER
                )
                # The tensors are made on the host.  Reference mode runs there
                # (on a TPU it would read the device's RNG state, which
                # torch_tpu does not hand out), and before the launch, which
                # takes device tensors of its own: it donates what it writes,
                # and a copy taken from a donated buffer fails.
                want = reference(target.clone(), operand.clone())
                code, got = code_and_output(
                    compiled,
                    (target.clone().to(DEVICE), operand.to(DEVICE)),
                    block_sizes=[8],
                )
                if fn in (extremum, bits):
                    self.assertRegex(
                        code, r"lax\.convert_element_type\(_prev\w*, jnp\.int32\)"
                    )
                self.assertTrue(torch.equal(got.cpu(), want))
                self.assertTrue(torch.equal(want, torch.full_like(want, value)))

    def test_scalar_args(self) -> None:
        args = (
            torch.randn(1024, device=DEVICE, dtype=torch.float32),
            3,
            1.25,
        )
        code, out = code_and_output(pallas_affine_scalar_args, args, block_size=256)
        x, scale, bias = args
        torch.testing.assert_close(out, x * scale + bias, rtol=1e-5, atol=1e-5)

    def test_and_of_two_numbers_is_refused(self) -> None:
        """Python's ``n and m`` is one of its operands (``5 and 7`` is 7); the
        ``&`` that ``and`` becomes here is right for two bools only (5).  A
        Python value on the left keeps Python's ``and``."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def and_of_numbers(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (n and m)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def and_after_a_block_size(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = x[tile] + (tile.block_size and n)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def and_of_ors_of_numbers(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + ((n or m) and (m or n))
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def and_of_bools(x: torch.Tensor, p: bool, q: bool) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (p and q)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def and_after_a_python_value(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (True and x[tile]) + (True and (x[tile] > 0))
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        # (7, 5) is refused with the rest: ``7 & 5`` happens to be Python's 5,
        # by the bits of the two values, in the kernel that is wrong for (5, 7).
        # A block size on the left is an int while the kernel is traced, and
        # ``256 & 7`` is 0 all the same.  The ``or`` of two numbers has a bool
        # for its fake value and is a number.
        for kernel, n, m in (
            (and_of_numbers, 5, 7),
            (and_of_numbers, 7, 5),
            (and_after_a_block_size, 7, 4),
            (and_of_ors_of_numbers, 2, 4),
        ):
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported, "`and` of numbers in device code"
            ):
                code_and_output(kernel, (x, n, m), block_size=256)
        for p, q in ((True, True), (True, False), (False, True)):
            _code, out = code_and_output(and_of_bools, (x, p, q), block_size=256)
            torch.testing.assert_close(out, x + (p and q))
        # ``True and`` a float tile is the tile (``&`` does not take a float);
        # beside a bool tensor the code stays ``True & ...``.
        code, out = code_and_output(and_after_a_python_value, (x,), block_size=256)
        torch.testing.assert_close(out, x + x + (x > 0))
        self.assertEqual(len(re.findall(r"_and\w* = True and ", code)), 1)
        self.assertEqual(len(re.findall(r"_and\w* = True & ", code)), 1)

    def test_and_of_shared_bools_is_judged_once(self) -> None:
        """Whether an ``and`` has two bools is asked of its operands' own
        operands.  Below, both operands of each line's last ``and`` reach the
        line before it.  Asked again on every path, the 36 ``and`` of these 12
        lines take 98,112 questions, and twice that with every further line;
        asked once per node, 1,308."""
        from unittest.mock import patch

        from helion._compiler.pallas import tracing_ops

        def shared_operands(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                v = n > 0
                v = (v and n > 1) and (v and m > 1)
                v = (v and n > 2) and (v and m > 2)
                v = (v and n > 3) and (v and m > 3)
                v = (v and n > 4) and (v and m > 4)
                v = (v and n > 5) and (v and m > 5)
                v = (v and n > 6) and (v and m > 6)
                v = (v and n > 7) and (v and m > 7)
                v = (v and n > 8) and (v and m > 8)
                v = (v and n > 9) and (v and m > 9)
                v = (v and n > 10) and (v and m > 10)
                v = (v and n > 11) and (v and m > 11)
                v = (v and n > 12) and (v and m > 12)
                out[tile] = x[tile] + v
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        kernel = helion.kernel(shared_operands, backend="pallas", static_shapes=True)
        for n, m in ((30, 40), (30, 7)):
            code, out = code_and_output(kernel, (x, n, m), block_size=256)
            torch.testing.assert_close(out, x + (n > 12 and m > 12))
            self.assertEqual(code.count(" & "), 36)
        # Counted while a second kernel of the function is bound: a process's
        # first bind loads the backend's code generators again, which would
        # undo the patch.
        again = helion.kernel(shared_operands, backend="pallas", static_shapes=True)
        with patch.object(
            tracing_ops, "_is_symbolic_bool", wraps=tracing_ops._is_symbolic_bool
        ) as judge:
            bound = again.bind((x, 30, 40))
            code = bound.to_triton_code(_bound_test_config(bound, block_size=256))
        self.assertEqual(code.count(" & "), 36)
        self.assertGreater(judge.call_count, 0)
        self.assertLess(judge.call_count, 5000)

    def test_or_of_two_bools_takes_a_traced_bool(self) -> None:
        """``p or q`` of two bools calls the helper that asks its left operand
        when the code runs: Python's own ``or`` asks a traced bool for its
        truth, which it does not give, and the helper takes ``|`` for it.
        Numbers and a Python value on the left keep Python's ``or``, which
        hands back an operand."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_of_bools(
            x: torch.Tensor, p: bool, q: bool, n: int, m: int
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (p or q) + (n > 1 or m > 9)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_in_a_test(x: torch.Tensor, p: bool, q: bool, n: int) -> torch.Tensor:
            # The body's ``or`` reads its bools from the graph around it.
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                above = n > 5
                if p or q:
                    out[tile] = x[tile] + (p or n > 1) + (above or q)
                else:
                    out[tile] = x[tile] - 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_of_nested_bools(
            x: torch.Tensor, p: bool, q: bool, n: int, m: int
        ) -> torch.Tensor:
            # An ``or`` and an ``and`` of bools are bools, and so is a ``not``,
            # of a number as well: of a traced one and of one that Python
            # decides (the block size).
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = (
                    x[tile]
                    + ((p or q) or (n > 1))
                    + ((p and q) or (m > 9))
                    + ((not n) or p)
                    + ((not (tile.block_size or n)) or q)
                )
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_of_python_bools(x: torch.Tensor, p: bool) -> torch.Tensor:
            # A comparison of a block size or of a tunable is a Python bool
            # while the kernel is traced.
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = (
                    x[tile]
                    + ((tile.block_size > 4) or p)
                    + ((width > 2) or p)
                    + ((width > 2) or (tile.block_size > 4))
                )
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_of_a_python_bool_in_a_test(x: torch.Tensor, p: bool) -> torch.Tensor:
            # Python decides the left operand of the first test, which is
            # Python's ``True`` as it was with Python's ``or``; the second
            # test's left operand is traced.
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                if (tile.block_size > 4) or p:
                    out[tile] = x[tile] + 1
                else:
                    out[tile] = x[tile] - 1
                if p or (tile.block_size > 999):
                    out[tile] = out[tile] + 2
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_of_a_bool_and_a_number(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + ((n > 1) or m)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_after_a_block_size(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = x[tile] + (tile.block_size or n)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_of_traced_numbers(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (n or m)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def or_after_a_python_value(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (False or x[tile]) + (False or (x[tile] > 0))
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        for p, q, n, m in (
            (True, False, 5, 7),
            (False, False, 0, 7),
            (False, True, 0, 10),
            (True, True, 0, 7),
        ):
            code, out = code_and_output(or_of_bools, (x, p, q, n, m), block_size=256)
            torch.testing.assert_close(out, x + (p or q) + (n > 1 or m > 9))
            self.assertEqual(len(re.findall(_OR_OF_BOOLS, code)), 2)
            _code, out = code_and_output(or_in_a_test, (x, p, q, n), block_size=256)
            torch.testing.assert_close(
                out, x + ((p or n > 1) + (n > 5 or q) if (p or q) else -1)
            )
            code, out = code_and_output(
                or_of_nested_bools, (x, p, q, n, m), block_size=256
            )
            torch.testing.assert_close(
                out,
                x
                + ((p or q) or (n > 1))
                + ((p and q) or (m > 9))
                + ((not n) or p)
                + q,  # the block size is true, so its ``not`` is False
            )
            self.assertEqual(len(re.findall(_OR_OF_BOOLS, code)), 5)
            self.assertIn("= _BLOCK_SIZE_0 or n", code)
            _code, out = code_and_output(or_of_python_bools, (x, p), block_size=256)
            torch.testing.assert_close(out, x + True + p + True)
            _code, out = code_and_output(
                or_of_a_python_bool_in_a_test, (x, p), block_size=256
            )
            torch.testing.assert_close(out, x + 1 + (2 if p else 0))
        # A comparison beside a number is refused before any backend sees it.
        with self.assertRaisesRegex(helion.exc.TypeInferenceError, "Or not supported"):
            code_and_output(or_of_a_bool_and_a_number, (x, 5, 7), block_size=256)
        code, out = code_and_output(or_after_a_block_size, (x, 7), block_size=256)
        torch.testing.assert_close(out, x + 256)
        self.assertIn("_BLOCK_SIZE_0 or n", code)
        code, out = code_and_output(or_after_a_python_value, (x,), block_size=256)
        torch.testing.assert_close(out, x + x + (x > 0))
        self.assertEqual(len(re.findall(r"_or\w* = False or ", code)), 2)
        # Rendered only: two traced numbers keep Python's ``or``, which raises
        # JAX's error when the kernel is traced (KNOWN_GAPS.md,
        # and-or-of-symbolic-numbers-in-device-code).  Through the helper,
        # whose form for a traced operand is ``|``, it would be 7 for (5, 7),
        # where Python has 5.
        bound = or_of_traced_numbers.bind((x, 5, 7))
        code = bound.to_triton_code(_bound_test_config(bound, block_size=256))
        self.assertIn("= n or m", code)

    def test_or_of_numbers_is_not_handed_on_as_a_bool(self) -> None:
        """The fake value of an ``or`` of two symbolic numbers is a bool, and
        Python's value is one of the numbers: ``(tile.block_size - 256) or n``
        is the traced ``n`` at the block size of 256 below, and
        ``(width - 2) or m`` the traced ``m`` for the tunable 2.  The lowering
        of ``or`` judges such a node by its operands and believes the fake
        value of every other node, so no other node may hand that fake on:
        the helper of an ``or`` of two bools takes ``|`` for a traced left
        operand, and ``n | m`` is 7 for (5, 7), where Python's ``n or m`` is
        5.  (A number that Python decides, as the block size in
        ``tile.block_size or n``, would come out right: for it the helper is
        Python's ``or``.)

        Every way to hand it on is refused ahead of the ``or`` that would
        read it: while the device IR is built, or when the code of the nested
        graph's own copy of the value is generated.  A tuple hands on the
        nodes themselves, which keep Python's ``or``.  A change that makes one
        of the refused kernels compile has to give an ``or`` of numbers a
        number for its fake value first (KNOWN_GAPS.md,
        and-or-of-symbolic-numbers-in-device-code)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def merged_by_an_if(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                a = (tile.block_size - 256) or n
                b = (width - 2) or m
                if m > 0:
                    c = a
                    d = b
                else:
                    c = a
                    d = b
                out[tile] = x[tile] + (c or d)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def carried_around_a_loop(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                a = (tile.block_size - 256) or n
                b = (width - 2) or m
                for _ in hl.grid(2):
                    a = a or b
                out[tile] = x[tile] + (a or b)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_after_its_loop(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                for _ in hl.grid(2):
                    a = (tile.block_size - 256) or n
                    b = (width - 2) or m
                out[tile] = x[tile] + (a or b)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_after_its_if(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                if m > 0:
                    a = (tile.block_size - 256) or n
                    b = (width - 2) or m
                out[tile] = x[tile] + (a or b)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_in_a_nested_if(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                a = (tile.block_size - 256) or n
                b = (width - 2) or m
                if m > 0:
                    out[tile] = x[tile] + (a or b)
                else:
                    out[tile] = x[tile]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_in_a_nested_loop(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                a = (tile.block_size - 256) or n
                b = (width - 2) or m
                for _ in hl.grid(2):
                    out[tile] = x[tile] + (a or b)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def beside_a_bool(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = x[tile] + (((tile.block_size - 256) or n) or (m > 9))
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def a_traced_number_alone(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = x[tile] + ((tile.block_size - 256) or n)
            return out

        # The two below hand on numbers that Python decides, the block size
        # (256) and the tunable (2): that is what makes them right.
        @helion.kernel(backend="pallas", static_shapes=True)
        def through_a_tuple(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                pair = (tile.block_size or n, width or m)
                out[tile] = x[tile] + (pair[0] or pair[1])
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def through_a_called_function(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            width = hl.register_tunable("width", EnumFragment((2, 4)))
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = x[tile] + _first_true_of(
                    _first_true_of(tile.block_size, n), _first_true_of(width, m)
                )
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        for kernel, error, text in (
            # Two symbolic bools do not merge, even one value in both arms.
            (
                merged_by_an_if,
                helion.exc.CantCombineTypesInControlFlow,
                "Cannot combine types for 'c' in control flow",
            ),
            (
                carried_around_a_loop,
                helion.exc.CantCombineTypesInControlFlow,
                "Cannot combine types for 'a' in control flow",
            ),
            (
                read_after_its_loop,
                helion.exc.CrossRootDeviceValue,
                "Device value 'a' cannot be carried",
            ),
            (
                read_after_its_if,
                helion.exc.CrossRootDeviceValue,
                "Device value 'a' cannot be carried",
            ),
            # The nested graph asks for the origin of the fake's symbol, and an
            # unbacked symbol has none.
            (read_in_a_nested_if, helion.exc.InductorLoweringError, "no origin"),
            (read_in_a_nested_loop, helion.exc.InductorLoweringError, "no origin"),
            # The type of an ``or`` of numbers is a number, which does not
            # combine with a bool.
            (beside_a_bool, helion.exc.TypeInferenceError, "Or not supported"),
        ):
            with self.assertRaisesRegex(error, text):
                code_and_output(kernel, (x, 7, 4), block_size=256)
        # The value that these kernels hand on is the traced ``n``: Python
        # decides the left operand, 0, while the kernel is traced.
        code, out = code_and_output(a_traced_number_alone, (x, 7, 4), block_size=256)
        torch.testing.assert_close(out, x + 7)
        self.assertRegex(code, r"_or\w* = \S+ or n\n")
        # A tuple hands on the nodes themselves: three times Python's ``or``.
        code, out = code_and_output(through_a_tuple, (x, 7, 4), block_size=256)
        torch.testing.assert_close(out, x + 256)
        self.assertEqual(len(re.findall(r"_or\w* = \S+ or \S+", code)), 3)
        self.assertNotIn(" | ", code)
        # A called function's ``or`` is Python's, on the values the kernel is
        # compiled with: it makes no node.
        code, out = code_and_output(
            through_a_called_function, (x, 7, 4), block_size=256
        )
        torch.testing.assert_close(out, x + 256)
        self.assertEqual(re.findall(r"_or\w* = ", code), [])

    def test_or_of_bools_that_python_decides_is_pythons(self) -> None:
        """In a statically unrolled loop that buffers its loads, an ``if``
        without outputs whose test names only the loop's own positions is a
        plain Python ``if``: Python decides its test while the kernel is
        traced, and the test has to be a Python bool.  Where Python decides
        the left operand of an ``or``, the code computes what Python's ``or``
        does: ``True or y`` is ``True`` whatever ``y`` is."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def two_comparisons(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    if cols.begin == 0 or cols.begin == 128:
                        out[rows, cols] = x[rows, cols] + 1
                    else:
                        out[rows, cols] = x[rows, cols] - 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def true_or_a_not(x: torch.Tensor) -> torch.Tensor:
            # As ``True | <the not>`` the test was a JAX value while the code
            # of a ``not`` was ``jnp.logical_not``, a JAX value also for
            # Python's bools.  The ``not`` of such a bool is a Python bool now
            # (``_helion_not``), and the helper never reaches it here.
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    if cols.block_size >= 128 or not (cols.begin == 0):  # noqa: SIM201
                        out[rows, cols] = x[rows, cols] + 1
                    else:
                        out[rows, cols] = x[rows, cols] - 1
            return out

        x = torch.randn(16, 384, device=DEVICE, dtype=torch.float32)
        begin = (torch.arange(384, device=DEVICE) // 128 * 128).expand(16, 384)
        for kernel, selected in (
            (two_comparisons, (begin == 0) | (begin == 128)),
            (true_or_a_not, begin >= 0),
        ):
            code, out = code_and_output(
                kernel,
                (x,),
                block_sizes=[8, 128],
                pallas_loop_type="unroll",
                pallas_load_buffer_count=[2],
            )
            torch.testing.assert_close(out, torch.where(selected, x + 1, x - 1))
            self.assertRegex(code, _OR_OF_BOOLS)
            self.assertRegex(code, r"\n\s+if _or\w*:\n")

    def test_sum_reduction(self) -> None:
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_sum_reduction, (x,), block_size=16)
        self.assertIn("jnp.sum", code)
        torch.testing.assert_close(result, x.sum(-1), rtol=1e-4, atol=1e-4)

    def test_sum_reduction_large(self) -> None:
        x = torch.randn(8, 16384, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_sum_reduction, (x,), block_size=1)
        self.assertIn("jnp.sum", code)
        torch.testing.assert_close(result, x.sum(-1), rtol=1e-3, atol=1e-3)

    def test_a_printed_and_or_not_takes_a_traced_bool(self) -> None:
        """Some ``and`` / ``or`` / ``not`` of bools reach the code as a
        printed expression and not as the node of the operator: a name read
        inside a nested ``if`` or loop, whose graph derives the value again,
        and a ``|`` / ``&`` of two comparisons.  Printed as Python's ``or`` /
        ``and`` / ``not``, they asked a traced bool for its truth."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_in_a_nested_if(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                either = n > 1 or m > 9
                both = n > 1 and m > 3
                neither = not (n > 1 or m > 9)
                # Python decides the block size's half while the kernel is
                # traced: these two compiled before, the first as ``n > 1``
                # and the second as Python's ``True``.
                undecided = tile.block_size > 999 or n > 1
                decided = tile.block_size > 4 or n > 1
                if m > 0:
                    out[tile] = x[tile] + either + both + neither + undecided + decided
                else:
                    out[tile] = x[tile]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_in_an_inner_loop(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                either = n > 1 or m > 9
                for _ in hl.grid(2):
                    out[tile] = x[tile] + either
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def tested_in_a_nested_if(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                either = n > 1 or m > 9
                if m > 0:
                    if either:
                        out[tile] = x[tile] + 1
                    else:
                        out[tile] = x[tile] - 1
                else:
                    out[tile] = x[tile]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def bitwise_of_comparisons(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + ((n > 1) | (m > 9)) + ((n > 1) & (m > 3))
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        for n, m in ((5, 7), (0, 10), (0, 2), (5, 2)):
            either, both = n > 1 or m > 9, n > 1 and m > 3
            code, out = code_and_output(read_in_a_nested_if, (x, n, m), block_size=256)
            # ``undecided`` is ``n > 1`` and ``decided`` is true.
            torch.testing.assert_close(
                out, x + either + both + (not either) + (n > 1) + 1
            )
            # Each of the five names is derived again in the branch, by a
            # helper that asks its operands when the code runs.
            derived = [
                line
                for line in code.splitlines()
                if re.match(r"\s+symnode_\w+ = ", line)
            ]
            self.assertEqual(len(derived), 5)
            for line in derived:
                self.assertRegex(line, r" = _helion_(?:or|and|not)\(")
            self.assertIn(
                "from helion._compiler.pallas.truth_ops import _helion_or\n", code
            )
            _code, out = code_and_output(
                read_in_an_inner_loop, (x, n, m), block_size=256
            )
            torch.testing.assert_close(out, x + either)
            _code, out = code_and_output(
                tested_in_a_nested_if, (x, n, m), block_size=256
            )
            torch.testing.assert_close(out, x + (1 if either else -1))
            _code, out = code_and_output(
                bitwise_of_comparisons, (x, n, m), block_size=256
            )
            torch.testing.assert_close(out, x + either + both)
        # The dependency-free output embeds the helpers it calls in place of
        # their imports.
        bound = read_in_a_nested_if.bind((x, 5, 7))
        free = bound.to_code(
            _bound_test_config(bound, block_size=256),
            options=helion.OutputCodeOptions(allow_helion_deps=False),
        )
        for helper in ("_helion_or", "_helion_and", "_helion_not"):
            self.assertEqual(free.count(f"\ndef {helper}("), 1)
        self.assertNotIn("import helion", free)
        self.assertNotIn("from helion", free)
        ast.parse(free)

    def test_a_printed_test_of_a_plain_if_is_pythons(self) -> None:
        """In a statically unrolled loop that buffers its loads, an ``if``
        without outputs whose test names only the loop's own positions is a
        plain Python ``if``: Python decides its test while the kernel is
        traced.  Kernels rely on Python's own operators there: the test has
        to stay a Python bool, and ``and`` / ``or`` stop at the operand that
        decides, so the first block below never divides by zero."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def not_of_an_or(x: torch.Tensor, gate: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    selected = not (cols.begin == 0 or cols.begin == 128)
                    if gate > 0:
                        if selected:
                            out[rows, cols] = x[rows, cols] + 1
                        else:
                            out[rows, cols] = x[rows, cols] - 1
                    else:
                        out[rows, cols] = x[rows, cols]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def a_guarded_and(x: torch.Tensor, gate: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    selected = cols.begin > 0 and x.size(1) // cols.begin > 1
                    if gate > 0:
                        if selected:
                            out[rows, cols] = x[rows, cols] + 1
                        else:
                            out[rows, cols] = x[rows, cols] - 1
                    else:
                        out[rows, cols] = x[rows, cols]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def a_guarded_or(x: torch.Tensor, gate: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    selected = cols.begin == 0 or x.size(1) % cols.begin == 0
                    if gate > 0:
                        if selected:
                            out[rows, cols] = x[rows, cols] + 1
                        else:
                            out[rows, cols] = x[rows, cols] - 1
                    else:
                        out[rows, cols] = x[rows, cols]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def not_of_a_guarded_and(x: torch.Tensor, gate: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    selected = not (cols.begin > 0 and x.size(1) // cols.begin > 1)
                    if gate > 0:
                        if selected:
                            out[rows, cols] = x[rows, cols] + 1
                        else:
                            out[rows, cols] = x[rows, cols] - 1
                    else:
                        out[rows, cols] = x[rows, cols]
            return out

        x = torch.randn(16, 384, device=DEVICE, dtype=torch.float32)
        begin = (torch.arange(384, device=DEVICE) // 128 * 128).expand(16, 384)
        # 384 // 128 is 3 and 384 // 256 is 1; 384 % 128 is 0 and 384 % 256 is not.
        for kernel, selected in (
            (not_of_an_or, begin == 256),
            (a_guarded_and, begin == 128),
            (a_guarded_or, begin < 256),
            (not_of_a_guarded_and, begin != 128),
        ):
            code, out = code_and_output(
                kernel,
                (x, 1),
                block_sizes=[8, 128],
                pallas_loop_type="unroll",
                pallas_load_buffer_count=[2],
            )
            torch.testing.assert_close(out, torch.where(selected, x + 1, x - 1))
            self.assertRegex(code, r"\n\s+if symnode_\w+:\n")

    def test_a_printed_and_stops_at_what_python_decides_behind_a_traced_bool(
        self,
    ) -> None:
        """A printed ``and`` whose first operand is traced and whose second is
        one that Python decides: where the second is false, the third is not
        evaluated, as with Python's ``and`` (the first block would divide by
        zero).  SymPy orders the operands; the test names the order it needs."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def a_guard_behind_a_traced_bool(
            x: torch.Tensor, n: int, gate: int
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    selected = n > 1 and cols.begin > 0 and x.size(1) // cols.begin > 1
                    if gate > 0:
                        if selected:
                            out[rows, cols] = x[rows, cols] + 1
                        else:
                            out[rows, cols] = x[rows, cols] - 1
                    else:
                        out[rows, cols] = x[rows, cols]
            return out

        x = torch.randn(16, 384, device=DEVICE, dtype=torch.float32)
        begin = (torch.arange(384, device=DEVICE) // 128 * 128).expand(16, 384)
        for n in (5, 0):
            code, out = code_and_output(
                a_guard_behind_a_traced_bool,
                (x, n, 1),
                block_sizes=[8, 128],
                pallas_loop_type="unroll",
                pallas_load_buffer_count=[2],
            )
            # 384 // 128 is 3 and 384 // 256 is 1.
            selected = (begin == 128) & (n > 1)
            torch.testing.assert_close(out, torch.where(selected, x + 1, x - 1))
            self.assertRegex(
                code,
                r" = _helion_and\(n > 1, lambda: offset_\w+ > 0, "
                r"lambda: 384 // offset_\w+ > 1\)\n",
            )

    def test_a_not_in_the_test_of_a_plain_if_is_pythons(self) -> None:
        """A ``not`` written in the test of a plain ``if`` (a statically
        unrolled loop that buffers its loads) has to be a Python bool:
        ``jnp.logical_not`` of the Python bool that the loop's position gives
        is a JAX value.  A traced operand keeps ``jnp.logical_not``."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def a_position(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for rows in hl.tile(x.size(0)):
                for cols in hl.tile(x.size(1)):
                    if not (cols.begin == 0):  # noqa: SIM201
                        out[rows, cols] = x[rows, cols] + 1
                    else:
                        out[rows, cols] = x[rows, cols] - 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def an_argument(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                if not (n > 1):
                    out[tile] = x[tile] + 1
                else:
                    out[tile] = x[tile] - 1
                out[tile] = out[tile] + (not (n > 5))
            return out

        x = torch.randn(16, 384, device=DEVICE, dtype=torch.float32)
        begin = (torch.arange(384, device=DEVICE) // 128 * 128).expand(16, 384)
        code, out = code_and_output(
            a_position,
            (x,),
            block_sizes=[8, 128],
            pallas_loop_type="unroll",
            pallas_load_buffer_count=[2],
        )
        torch.testing.assert_close(out, torch.where(begin != 0, x + 1, x - 1))
        self.assertRegex(code, r"_not\w* = _helion_not\(")
        self.assertRegex(code, r"\n\s+if _not\w*:\n")
        y = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        for n in (0, 3, 9):
            _code, out = code_and_output(an_argument, (y, n), block_size=256)
            torch.testing.assert_close(out, y + (1 if not n > 1 else -1) + (not n > 5))

    def test_sum_reduce_dim0(self) -> None:
        x = torch.randn(64, 32, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_sum_reduce_dim0, (x,), block_size=16)
        self.assertIn("jnp.sum", code)
        torch.testing.assert_close(result, x.sum(0), rtol=1e-4, atol=1e-4)

    def test_sum_reduce_middle(self) -> None:
        x = torch.randn(4, 64, 32, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_sum_reduce_middle, (x,), block_sizes=[2, 16]
        )
        self.assertIn("jnp.sum", code)
        torch.testing.assert_close(result, x.sum(1), rtol=1e-4, atol=1e-4)

    def test_sum_reduce_multiple(self) -> None:
        x = torch.randn(4, 32, 64, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(pallas_sum_reduce_multiple, (x,), block_sizes=[2])
        torch.testing.assert_close(result, x.sum((1, 2)))

    def test_max_reduction(self) -> None:
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_max_reduction, (x,), block_size=16)
        self.assertIn("jnp.max", code)
        torch.testing.assert_close(result, torch.amax(x, dim=-1), rtol=1e-4, atol=1e-4)

    def test_min_reduction(self) -> None:
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_min_reduction, (x,), block_size=16)
        self.assertIn("jnp.min", code)
        torch.testing.assert_close(result, torch.amin(x, dim=-1), rtol=1e-4, atol=1e-4)

    def test_argmin_reduction(self) -> None:
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_argmin_reduction, (x,), block_size=16)
        self.assertNotIn("jnp.argmin", code)
        torch.testing.assert_close(result, torch.argmin(x, dim=-1).to(torch.int32))

    def test_argmax_reduction_returns_the_first_of_equal_maxima(self) -> None:
        # Native Mosaic reduce_index returned the last tie and 127 for
        # the 28-wide row of -inf. Keep the exact CI input on both paths.
        x = extremum_rows()
        x = torch.where(x.isnan(), 7.0, x)
        code, result = code_and_output(
            pallas_argmax_reduction, (x.to(DEVICE),), block_size=8
        )
        self.assertNotIn("jnp.argmax", code)
        self.assertIn("jnp.min(", code)
        torch.testing.assert_close(result.cpu(), torch.argmax(x, -1).to(torch.int32))

    def test_argreduce_nan_and_infinity_ties(self) -> None:
        x = extremum_rows()
        x[-1].fill_(math.inf)
        for kernel, op in (
            (pallas_argmax_reduction, torch.argmax),
            (pallas_argmin_reduction, torch.argmin),
        ):
            _, result = code_and_output(kernel, (x.to(DEVICE),), block_size=8)
            torch.testing.assert_close(result.cpu(), op(x, -1).to(torch.int32))

    def test_max_dim_reduction(self) -> None:
        x = extremum_rows()
        _, (values, indices) = code_and_output(
            pallas_max_dim, (x.to(DEVICE),), block_size=8
        )
        expected, positions = x.max(-1)
        torch.testing.assert_close(values.cpu(), expected, equal_nan=True)
        torch.testing.assert_close(values.cpu().signbit()[4:6], expected.signbit()[4:6])
        torch.testing.assert_close(indices.cpu(), positions.int())
        with mean_decomposed_through_max():
            _, maximum = code_and_output(pallas_row_mean, (x.to(DEVICE),), block_size=8)
        torch.testing.assert_close(maximum.cpu(), expected, equal_nan=True)

    def test_min_dim_reduction(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def minimum(x):
            values = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
            indices = torch.empty_like(values, dtype=torch.int32)
            for t in hl.tile(x.size(0)):
                v, i = torch.min(x[t, :], dim=-1)
                values[t] = v
                indices[t] = i.to(torch.int32)
            return values, indices

        x = extremum_rows()
        _, (values, indices) = code_and_output(minimum, (x.to(DEVICE),), block_size=8)
        expected, positions = x.min(-1)
        torch.testing.assert_close(values.cpu(), expected, equal_nan=True)
        torch.testing.assert_close(values.cpu().signbit()[6:8], expected.signbit()[6:8])
        torch.testing.assert_close(indices.cpu(), positions.int())

    def test_discarded_max_dim_compiles(self) -> None:
        """Unused max/min pairs should emit no index reduction."""
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_discarded_max_dim, (x,), block_size=16)
        self.assertNotIn("jnp.argm", code)
        self.assertNotIn("jnp.min(", code)
        torch.testing.assert_close(result, torch.amax(x, dim=-1))

    def test_tile_begin_end(self) -> None:
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        from helion.runtime.config import Config

        bound = pallas_tile_begin_end.bind((x,))
        code = bound.to_code(Config(block_size=256))
        self.assertIn("pl.program_id", code)

    def test_tile_end_dynamic_tail(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def add_tile_end(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + tile.end
            return out

        for size in (127, 128, 129, 131):
            x = torch.arange(size, dtype=torch.int32, device=DEVICE)
            _, actual = code_and_output(add_tile_end, (x,), block_size=128)
            expected = x.clone()
            expected[:128] += min(size, 128)
            expected[128:] += size
            torch.testing.assert_close(actual, expected)

        # Mosaic can issue a short final DMA on TPU. Physical padding is a
        # workaround for the CPU interpreter, not part of the native call.
        native = helion.kernel(
            backend="pallas", static_shapes=False, pallas_interpret=False
        )(add_tile_end.fn)
        native_code = native.bind((x,)).to_code(helion.Config(block_size=128))
        self.assertNotIn("_ds_pad_dims", native_code)

    def test_tile_end_near_int32_min_with_loaded_start(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def edges(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for segment in hl.grid(starts.size(0)):
                for tile in hl.tile(starts[segment], -(2**31) + 2, block_size=4):
                    out[segment] = tile.end
            return out

        # Only the first segment enters. The output uses the segment ordinal,
        # so these large coordinates never index a tensor or a large grid.
        low = torch.iinfo(torch.int32).min
        starts = torch.tensor([low, low + 2], dtype=torch.int32, device=DEVICE)
        out = torch.full_like(starts, -73)
        _, actual = code_and_output(edges, (starts, out), block_sizes=[])
        torch.testing.assert_close(
            actual, torch.tensor([low + 2, -73], device=DEVICE, dtype=torch.int32)
        )

    def test_tile_end_tensor_segment_bounds(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def tile_ends(offsets: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for segment in hl.grid(offsets.size(0) - 1):
                for tile in hl.tile(offsets[segment], offsets[segment + 1]):
                    out[tile.begin] = out[tile.begin] + tile.end
            return out

        # Nonaligned starts 1 and 6, an empty segment, and untouched rows.
        bounds = torch.tensor([1, 6, 6, 9], dtype=torch.int32, device=DEVICE)
        out = torch.full((10,), -73, dtype=torch.int32, device=DEVICE)
        _, actual = code_and_output(
            tile_ends, (bounds, out), block_size=4, pallas_loop_type="fori_loop"
        )
        torch.testing.assert_close(
            actual, out.new_tensor([-73, -68, -73, -73, -73, -67, -64, -73, -73, -73])
        )

    def test_dynamic_scalar_no_recompile(self) -> None:
        """Verify that changing dynamic scalar values does not trigger recompilation."""
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        pallas_affine_scalar_args.reset()

        # First call - triggers compilation
        result1 = pallas_affine_scalar_args(x, 3, 1.25)
        self.assertEqual(len(pallas_affine_scalar_args._bound_kernels), 1)

        # Second call with different scalar values - should NOT recompile
        result2 = pallas_affine_scalar_args(x, 5, 2.5)
        self.assertEqual(len(pallas_affine_scalar_args._bound_kernels), 1)

        # Verify correctness
        torch.testing.assert_close(result1, x * 3 + 1.25, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result2, x * 5 + 2.5, rtol=1e-5, atol=1e-5)

    def test_inner_loop_add(self) -> None:
        """Test kernel with outer grid loop and inner device loop."""
        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_inner_loop_add, args, block_sizes=[8, 128]
        )
        self.assertIn("for ", code)
        torch.testing.assert_close(result, args[0] + args[1])

    def test_matmul_broadcast_bias(self) -> None:
        """Regression: bias [1, N] must not iterate grid dim 0.

        Without the dim_size <= block_size guard in _compute_block_spec_info,
        the bias BlockSpec maps grid dim i to its 1-row axis, causing an
        out-of-bounds DMA read that crashes the TPU.
        """
        x = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(1, 1024, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            pallas_matmul_broadcast_bias, (x, y, bias), block_sizes=[64, 128, 128]
        )
        expected = (x.float() @ y.float() + bias.float()).to(torch.bfloat16)
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)
        # The bias block_spec_info must have None for dim 0 (not a grid index).
        self.assertIn("(None, 1)", code)

    @parametrize("n,expected_min", [(20, 32), (100, 128)])
    def test_dot_extent_below_min_dot_size_runs(
        self, n: int, expected_min: int
    ) -> None:
        """A non-power-of-two N matches eager at its rounded-up block-size floor."""
        torch.manual_seed(0)
        x = torch.randint(-4, 5, (16, 16), device=DEVICE).float()
        y = torch.randint(-4, 5, (n, 16), device=DEVICE).float()
        expected = (x @ y.T).T
        spec = pallas_matmul_non_pow2_n.bind((x, y)).config_spec
        self.assertEqual(spec.block_sizes[1].min_size, expected_min)
        _, at_min = code_and_output(
            pallas_matmul_non_pow2_n, (x, y), block_sizes=[16, expected_min]
        )
        torch.testing.assert_close(at_min, expected, atol=0, rtol=0)

    def test_pallas_launcher_fast_path_hits_on_repeat_invocations(self) -> None:
        """Repeat calls on a cached static-shape kernel take the launcher fast path.

        On the first call the launcher seeds a grid-keyed cache on the inner
        device function; every later call hits ``cache is not None and
        cache[0] == grid`` and reuses the precomputed ``_LauncherFastPath``
        instead of recomputing the per-call dtype check + ds-pad + output-only
        loop.  The launcher branches deterministically on the cache, so a
        populated cache after the first call means the fast path is taken; the
        test asserts that and that the output stays correct.
        """

        # Define the kernel inside the test so its launcher cache -- which lives
        # on the inner generated function, not the decorator object -- is unique
        # to this run, avoiding cross-test pollution.
        @helion.kernel(backend="pallas", static_shapes=True)
        def _matmul_launcher_fast_path_pin(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty(
                [m, n],
                device=x.device,
                dtype=torch.promote_types(x.dtype, y.dtype),
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        torch.manual_seed(1)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)

        bound = _matmul_launcher_fast_path_pin.bind((x, y))
        config = bound.config_spec.default_config()
        compiled_fn = bound.compile_config(config)

        expected = (x.float() @ y.float()).to(torch.bfloat16)

        # First call seeds the launcher cache; subsequent calls take the fast
        # path off it.  Output must stay correct throughout.
        for _ in range(5):
            result = compiled_fn(x, y)
            torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

        # The launcher stores its grid-keyed cache on the inner device-kernel
        # object as ``_pallas_cache``, reachable via the compiled function's
        # module globals.  A populated cache means repeat calls took the
        # fast-path branch.
        cache_attrs = ("_pallas_cache",)
        cached = [
            value
            for value in compiled_fn.__globals__.values()
            if any(getattr(value, a, None) is not None for a in cache_attrs)
        ]
        self.assertTrue(
            cached,
            "Repeat calls on a cached static-shape kernel must populate the "
            "launcher fast-path cache on the inner device function.",
        )

    @skipIfPallasInterpret(
        "direct call_custom_kernel dispatch is torch_tpu/TPU-only; the "
        "_DirectCallKernel snapshot is not built in JAX interpret mode"
    )
    def test_pallas_call_custom_kernel_direct_matches_jaxcallable_output(
        self,
    ) -> None:
        """Direct ``call_custom_kernel`` dispatch must produce bitwise-identical
        output to the JaxCallable path on bf16 matmul (pin against silent
        divergence from a refactor)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def _matmul_direct_correctness(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty(
                [m, n],
                device=x.device,
                dtype=torch.promote_types(x.dtype, y.dtype),
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        torch.manual_seed(1)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)

        bound = _matmul_direct_correctness.bind((x, y))
        config = bound.config_spec.default_config()
        compiled_fn = bound.compile_config(config)

        # First call: slow path (JaxCallable wrapper).  Saves the reference.
        reference = compiled_fn(x, y).clone()

        # Subsequent calls: direct ``call_custom_kernel`` dispatch.  Each output
        # must be bitwise identical to the reference.
        for i in range(3):
            result = compiled_fn(x, y)
            self.assertTrue(
                torch.equal(result, reference),
                f"Direct-dispatch call {i + 1} output diverged from the "
                f"JaxCallable-path reference (max_abs_diff="
                f"{(result.float() - reference.float()).abs().max().item()}).",
            )

        # Confirm the direct-call snapshot was actually built (slot 5 of the
        # launcher cache), so the equality above exercised the direct path and
        # is not a trivial slow-path-vs-slow-path comparison.
        caches = [
            value._pallas_cache
            for value in compiled_fn.__globals__.values()
            if getattr(value, "_pallas_cache", None) is not None
        ]
        self.assertTrue(
            caches and caches[0][5] is not None,
            "Repeat calls must build the _DirectCallKernel snapshot "
            "(direct-dispatch path engaged), not stay on the slow path.",
        )

    @skipIfPallasInterpret(
        "direct call_custom_kernel dispatch is torch_tpu/TPU-only; the "
        "_DirectCallKernel snapshot is not built in JAX interpret mode"
    )
    def test_pallas_direct_call_sig_check_locks_on_static_shapes(self) -> None:
        """Repeat direct-dispatch calls flip ``_DirectCallKernel.sig_locked`` to
        ``True``, eliding the per-call sig check on a static-shape kernel."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def _matmul_sig_lock_pin(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty(
                [m, n],
                device=x.device,
                dtype=torch.promote_types(x.dtype, y.dtype),
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        torch.manual_seed(1)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)

        bound = _matmul_sig_lock_pin.bind((x, y))
        config = bound.config_spec.default_config()
        compiled_fn = bound.compile_config(config)

        reference = compiled_fn(x, y).clone()
        for _ in range(5):
            result = compiled_fn(x, y)
            self.assertTrue(
                torch.equal(result, reference),
                "Sig-locked direct-dispatch call output diverged "
                "(max_abs_diff="
                f"{(result.float() - reference.float()).abs().max().item()}).",
            )

        # Slot 5 of the launcher cache holds the _DirectCallKernel snapshot.
        cache_attrs = ("_pallas_cache",)
        caches = [
            getattr(value, a)
            for value in compiled_fn.__globals__.values()
            for a in cache_attrs
            if getattr(value, a, None) is not None
        ]
        self.assertTrue(caches, "Launcher cache was not populated.")
        direct_call = caches[0][5]
        self.assertIsNotNone(direct_call, "Direct-call snapshot was not built.")
        self.assertTrue(
            direct_call.sig_locked,
            "Repeat direct-dispatch calls must flip sig_locked to True.",
        )

    def test_pallas_launcher_caches_output_tensor(self) -> None:
        """Static-shape kernel caches the output ``device='meta'`` placeholder and
        reuses the same object across calls (no per-call re-allocation)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def _matmul_output_meta_pin(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty(
                [m, n],
                device=x.device,
                dtype=torch.promote_types(x.dtype, y.dtype),
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        torch.manual_seed(1)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)

        bound = _matmul_output_meta_pin.bind((x, y))
        config = bound.config_spec.default_config()
        compiled_fn = bound.compile_config(config)

        reference = compiled_fn(x, y).clone()
        owners = [
            value
            for value in compiled_fn.__globals__.values()
            if getattr(value, "_helion_output_meta_cache_0", None) is not None
        ]
        self.assertTrue(owners, "Output meta placeholder was not cached.")
        cached_meta = owners[0]._helion_output_meta_cache_0

        # Repeat calls must reuse the same placeholder object and keep the output.
        n_repeats = 10
        for _ in range(n_repeats):
            result = compiled_fn(x, y)
            self.assertTrue(
                torch.equal(result, reference),
                "Output diverged after cached meta-placeholder reuse "
                f"(max_abs_diff="
                f"{(result.float() - reference.float()).abs().max().item()}).",
            )
            self.assertIs(
                owners[0]._helion_output_meta_cache_0,
                cached_meta,
                "Repeat calls must reuse the cached placeholder, not re-allocate.",
            )

        # Bitwise-identical to a fresh-compiled baseline: the cache holds only the
        # zero-storage meta placeholder, not output bytes.
        @helion.kernel(backend="pallas", static_shapes=True)
        def _matmul_output_meta_baseline(
            x: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty(
                [m, n],
                device=x.device,
                dtype=torch.promote_types(x.dtype, y.dtype),
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        bound_baseline = _matmul_output_meta_baseline.bind((x, y))
        baseline_fn = bound_baseline.compile_config(
            bound_baseline.config_spec.default_config()
        )
        baseline_result = baseline_fn(x, y)
        self.assertTrue(
            torch.equal(reference, baseline_result),
            "Cached-meta result diverged from fresh-compiled baseline "
            f"(max_abs_diff="
            f"{(reference.float() - baseline_result.float()).abs().max().item()}).",
        )

    def test_pallas_launcher_cache_does_not_leak_arguments(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scale_rows(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty_like(x)
            for _g in hl.grid(1):
                for outer in hl.tile(4, m, block_size=8):
                    for inner in hl.tile(outer.begin, outer.end):
                        out[inner, :] = x[inner, :] + bias[:, :]
            return out

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(1, 128, device=DEVICE, dtype=torch.float32)
        fn = scale_rows.bind((x, bias)).compile_config(
            helion.Config(block_sizes=[8], pallas_loop_type="fori_loop")
        )
        x_ref = weakref.ref(x)
        bias_ref = weakref.ref(bias)
        torch.testing.assert_close(fn(x, bias)[4:], (x + bias)[4:])
        del x, bias
        gc.collect()
        self.assertIsNone(x_ref())
        self.assertIsNone(bias_ref())

    def test_pallas_autotuner_final_pick_picks_true_best_on_noisy_initial_rank(
        self,
    ) -> None:
        """Final-pick re-ranks past a noisy initial measurement.

        ``[512, 1024, 512]`` looks fastest on its noisy initial ``perf`` but
        rebenches slower than ``[512, 512, 512]``, so
        ``run_final_pick_verification`` must re-pick ``[512, 512, 512]``.
        """
        from unittest.mock import patch

        from helion.autotuner.base_search import PopulationBasedSearch
        from helion.autotuner.base_search import PopulationMember
        from helion.runtime.config import Config

        def member(block_sizes: list[int], noisy_ms: float) -> PopulationMember:
            return PopulationMember(
                fn=lambda *a, **kw: None,
                perfs=[noisy_ms],
                flat_values=block_sizes,
                config=Config(block_sizes=block_sizes),
                status="ok",
                compile_time=0.0,
            )

        # noisy_best wins the noisy initial rank (0.220) but rebenches slowest
        # (0.232); true_best looks slower initially (0.232) but is truly fastest
        # (0.180).  true_ms is what the rebenchmark reveals.
        noisy_best = member([512, 1024, 512], 0.220)
        true_best = member([512, 512, 512], 0.232)
        true_ms = {id(noisy_best): 0.232, id(true_best): 0.180}

        search = PopulationBasedSearch.__new__(PopulationBasedSearch)
        search.population = [noisy_best, true_best]
        search.best_perf_so_far = min(m.perf for m in search.population)
        search.log = lambda *a, **kw: None  # pyrefly: ignore[bad-assignment]

        def fake_rebenchmark(
            to_bench: list[PopulationMember], *, desc: str = ""
        ) -> None:
            for m in to_bench:
                m.perfs.append(true_ms[id(m)])

        with patch.object(search, "rebenchmark", side_effect=fake_rebenchmark):
            final = search.run_final_pick_verification(noisy_best, top_k=5)
        self.assertEqual(list(final.config["block_sizes"]), [512, 512, 512])

    def test_pallas_matmul_bf16_no_tiling_seed_covers_large_cubes(self) -> None:
        """No-tiling seed fires on each bf16 cube in ``_PALLAS_NO_TILING_DIMS``.

        Per cube N, ``PallasMatmulNoTilingSeedHeuristic`` is eligible and plants
        the ``[N, N, N] unroll pb=True`` compiler seed; a cube outside the set
        (256) is refused so the seed stays scoped to ablation-validated shapes.
        """
        from helion._compiler.autotuner_heuristics.pallas import _PALLAS_NO_TILING_DIMS
        from helion._compiler.autotuner_heuristics.pallas import (
            PallasMatmulNoTilingSeedHeuristic,
        )

        self.assertEqual(sorted(_PALLAS_NO_TILING_DIMS), [1024, 2048, 4096])

        for dim in sorted(_PALLAS_NO_TILING_DIMS):
            x = torch.empty(dim, dim, device=DEVICE, dtype=torch.bfloat16)
            y = torch.empty(dim, dim, device=DEVICE, dtype=torch.bfloat16)
            bound = pallas_matmul_bf16.bind((x, y))

            self.assertTrue(
                PallasMatmulNoTilingSeedHeuristic.is_eligible(
                    bound.env, bound.host_function.device_ir
                ),
                f"heuristic must fire on bf16 {dim}-cube",
            )
            seeded = [
                (
                    tuple(cfg.config.get("block_sizes", ())),
                    cfg.config.get("pallas_loop_type"),
                    cfg.config.get("pallas_pre_broadcast"),
                )
                for cfg in bound.config_spec.compiler_seed_configs
            ]
            self.assertIn(
                ((dim, dim, dim), "unroll", True),
                seeded,
                f"compiler seeds must include the no-tiling entry on bf16 {dim}-cube",
            )

        # 256-cube is outside the set, so the heuristic must refuse it.
        small_x = torch.empty(256, 256, device=DEVICE, dtype=torch.bfloat16)
        small_y = torch.empty(256, 256, device=DEVICE, dtype=torch.bfloat16)
        small_bound = pallas_matmul_bf16.bind((small_x, small_y))
        self.assertFalse(
            PallasMatmulNoTilingSeedHeuristic.is_eligible(
                small_bound.env, small_bound.host_function.device_ir
            ),
            "heuristic must refuse cubes outside _PALLAS_NO_TILING_DIMS",
        )

    def test_pallas_autotuner_compiler_seed_survives_final_pick(self) -> None:
        """Compiler-seeded members are re-considered during final-pick.

        The search prunes a seed that looked average on its noisy initial bench;
        ``capture_compiler_seed_members`` snapshots it and merges it back into the
        final-pick pool so it is re-benched against the search's best.
        """
        from unittest.mock import patch

        from helion.autotuner.base_search import PopulationBasedSearch
        from helion.autotuner.base_search import PopulationMember
        from helion.runtime.config import Config

        # Last-gen survivors (~0.205 ms) plus a compiler seed that scored a noisy
        # 0.215 ms initially (so the search dropped it) but rebenches at a
        # true-fastest 0.190 ms.  (config, noisy initial ms, true rebench ms):
        last_gen = [
            (Config(block_sizes=[1024, 256, 1024]), 0.205, 0.204),
            (Config(block_sizes=[256, 256, 256]), 0.210, 0.209),
        ]
        compiler_seed = (
            Config(
                block_sizes=[512, 512, 512],
                pallas_loop_type="emit_pipeline",
                pallas_pre_broadcast=False,
            ),
            0.215,
            0.190,
        )

        def make_member(config: Config, noisy_perf: float) -> PopulationMember:
            return PopulationMember(
                fn=lambda *a, **kw: None,
                perfs=[noisy_perf],
                flat_values=[id(config)],  # opaque -- never read by the test
                config=config,
                status="ok",
                compile_time=0.0,
            )

        last_gen_members = [make_member(cfg, noisy) for cfg, noisy, _true in last_gen]
        seed_member = make_member(compiler_seed[0], compiler_seed[1])
        true_perf_by_id = {
            id(m): true
            for m, (_cfg, _noisy, true) in zip(last_gen_members, last_gen, strict=True)
        }
        true_perf_by_id[id(seed_member)] = compiler_seed[2]

        search = PopulationBasedSearch.__new__(PopulationBasedSearch)
        search.population = last_gen_members  # seed NOT in last-gen population
        search.best_perf_so_far = min(m.perf for m in last_gen_members)
        search._compiler_seed_members = [seed_member]
        search.log = lambda *a, **kw: None  # pyrefly: ignore[bad-assignment]

        def fake_rebenchmark(
            members: list[PopulationMember], *, desc: str = ""
        ) -> None:
            for member in members:
                member.perfs.append(true_perf_by_id[id(member)])

        with patch.object(search, "rebenchmark", side_effect=fake_rebenchmark):
            initial_best = min(last_gen_members, key=lambda m: m.perf)
            self.assertEqual(
                list(initial_best.config["block_sizes"]),
                [1024, 256, 1024],
                "Precondition: search's running best is one of the last-gen members.",
            )
            final_best = search.run_final_pick_verification(initial_best, top_k=10)

        self.assertEqual(
            list(final_best.config["block_sizes"]),
            [512, 512, 512],
            "Compiler-seeded [512, 512, 512] must be re-benched and re-rank "
            "ahead of the last-gen best once its true 0.190 ms perf is measured.",
        )

    def _make_device_micros_search(
        self,
        specs: list[tuple[str, list[int], float, float]],
    ) -> tuple[PopulationBasedSearch, dict[str, PopulationMember]]:
        """Device-µs final-pick scaffold from ``(key, block_sizes, wall_ms,
        device_micros)`` specs, with a fake Pallas backend reporting the scripted
        device µs.
        """
        from helion.autotuner.base_search import PopulationBasedSearch
        from helion.autotuner.base_search import PopulationMember
        from helion.runtime.config import Config

        def _new_fn() -> Callable[..., object]:
            def _fn() -> None:
                return None

            return _fn

        device_micros_by_fn: dict[int, float] = {}
        members: dict[str, PopulationMember] = {}
        for key, block_sizes, wall_ms, device_micros in specs:
            fn = _new_fn()
            cfg = Config(block_sizes=block_sizes)
            device_micros_by_fn[id(fn)] = device_micros
            members[key] = PopulationMember(
                fn=fn,
                perfs=[wall_ms],
                flat_values=[id(cfg)],
                config=cfg,
                status="ok",
                compile_time=0.0,
            )

        def fake_device_micros_bench(
            fns: list[Callable[..., object]],
            reference_fn: Callable[..., object],
            *,
            desc: str | None = None,
        ) -> list[tuple[float, float]]:
            ref = device_micros_by_fn[id(getattr(reference_fn, "func", reference_fn))]
            vals = [device_micros_by_fn[id(getattr(fn, "func", fn))] for fn in fns]
            return [(v, v - ref) for v in vals]

        class _Backend:
            @staticmethod
            def get_paired_device_micros_bench() -> Callable[
                ..., list[tuple[float, float]]
            ]:
                return fake_device_micros_bench

        class _ConfigSpec:
            backend = _Backend()

        class _Settings:
            autotune_benchmark_fn: Callable[..., list[float]] | None = None
            autotune_progress_bar: bool = False
            static_shapes: bool = True

        class _Kernel:
            class env:
                process_group_name: str | None = None

        class _BenchProvider:
            mutated_arg_indices: tuple[int, ...] = ()

        search = PopulationBasedSearch.__new__(PopulationBasedSearch)
        search.population = list(members.values())
        search.best_perf_so_far = min(m.perf for m in search.population)
        search.log = lambda *a, **kw: None  # pyrefly: ignore[bad-assignment]
        search.args = ()
        search.kernel = _Kernel()  # pyrefly: ignore[bad-assignment]
        search.benchmark_provider = _BenchProvider()  # pyrefly: ignore[bad-assignment]
        search.settings = _Settings()  # pyrefly: ignore[bad-assignment]
        search.config_spec = _ConfigSpec()  # pyrefly: ignore[bad-assignment]
        search._compiler_seed_members = []
        return search, members

    def test_pallas_autotuner_final_pick_reranks_by_device_micros(self) -> None:
        """Final-pick ranks by on-device µs, not wall-clock.

        ``fast`` is 10µs on-device but 125µs wall-clock; ``slow`` is 30µs
        on-device but 124µs wall-clock (1µs "faster"). The re-rank must pick
        ``fast`` despite its slower wall-clock.
        """
        from unittest.mock import patch

        search, m = self._make_device_micros_search(
            [
                ("fast", [1024, 1024, 1024], 0.125, 10.0),
                ("slow", [128, 1024, 1024], 0.124, 30.0),
            ]
        )
        with patch.dict(os.environ, {"HELION_AUTOTUNE_PALLAS_RANK_BY": "device_time"}):
            final = search.run_final_pick_verification(m["slow"], top_k=5)
        self.assertEqual(list(final.config["block_sizes"]), [1024, 1024, 1024])

    @skipIfPallasInterpret(
        "device-µs ranking needs a real TPU; CPU-interpret has no /device:TPU events"
    )
    def test_pallas_paired_device_micros_bench_finite_on_large_compute_bound_shape(
        self,
    ) -> None:
        """``paired_device_micros_bench`` stays finite on a 4096³ compute-bound shape.

        Guards the ``count >= _MIN_TRACE_EVENTS`` predicate (vs an exact
        ``== n_calls``): on large shapes the ``stop_trace`` flush drops a few tail
        events, so an exact match would return ``+inf`` and silently route the
        autotuner to its wall-clock fallback. Two structurally-identical jit_fns
        must yield finite device µs and a near-zero paired delta.
        """
        import jax
        import jax.numpy as jnp

        from helion.autotuner.benchmarking import _pallas_device_micros_for_fn
        from helion.autotuner.benchmarking import paired_device_micros_bench

        m = k = n = 4096
        k1, k2 = jax.random.split(jax.random.PRNGKey(0))
        x = jax.random.normal(k1, (m, k), dtype=jnp.bfloat16)
        y = jax.random.normal(k2, (k, n), dtype=jnp.bfloat16)

        @jax.jit
        def matmul(a: object, b: object) -> object:
            return jax.lax.dot_general(a, b, dimension_numbers=(((1,), (0,)), ((), ())))

        def _device_micros_fn(fn: Callable[[], object]) -> float:
            return _pallas_device_micros_for_fn(fn, n_calls=50, n_warmup=2)

        results = paired_device_micros_bench(
            [lambda: matmul(x, y)],
            lambda: matmul(x, y),
            device_micros_fn=_device_micros_fn,
        )
        median_micros, delta_micros = results[0]
        self.assertTrue(
            math.isfinite(median_micros) and median_micros > 0,
            f"candidate device µs must be finite + positive on 4096³; got {median_micros!r}",
        )
        self.assertTrue(
            math.isfinite(delta_micros),
            f"paired delta must be finite on 4096³; got {delta_micros!r}",
        )
        self.assertLess(
            abs(delta_micros),
            5.0,
            f"identical jit_fns should give a near-zero paired delta; got {delta_micros!r}",
        )

    @skipIfPallasInterpret(
        "device-µs ranking needs a real TPU; CPU-interpret has no /device:TPU events"
    )
    def test_pallas_device_micros_waits_for_torch_launched_kernel(self) -> None:
        from helion.autotuner.benchmarking import _pallas_device_micros_for_fn

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[256, 1024]),
        )
        def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out

        x = torch.randn(32768, 4096, device=DEVICE)  # 512 MiB per operand
        y = torch.randn(32768, 4096, device=DEVICE)
        micros = _pallas_device_micros_for_fn(
            lambda: add(x, y), n_calls=100, n_warmup=5
        )
        self.assertTrue(
            math.isfinite(micros) and micros > 0,
            f"device µs must be finite for a torch-launched kernel; got {micros!r}",
        )

    def test_wall_clock_benches_time_failed_executions_as_inf(self) -> None:
        from unittest.mock import patch

        from helion.autotuner import benchmarking

        with patch.object(benchmarking, "_execution_failed", return_value=True):
            for probe_long_kernel in (False, True):
                self.assertEqual(
                    benchmarking.do_bench_generic(
                        lambda: None,
                        return_mode="median",
                        fixed_repetitions=None if probe_long_kernel else 3,
                        probe_long_kernel=probe_long_kernel,
                    ),
                    math.inf,
                )

        ok_calls = 0
        failing_calls = 0

        def ok() -> str:
            nonlocal ok_calls
            ok_calls += 1
            return "ok"

        def failing() -> str:
            nonlocal failing_calls
            failing_calls += 1
            return "failed"

        with patch.object(
            benchmarking,
            "_execution_failed",
            side_effect=lambda output: output == "failed",
        ):
            timings = benchmarking.interleaved_bench_generic([ok, failing], repeat=5)
        self.assertTrue(math.isfinite(timings[0]), timings)
        # Only the candidate whose output fails on the device is scored as inf.
        self.assertEqual(timings[1], math.inf)
        # 1 warm-up + 5 timed repeats for ok; 1 warm-up + 1 failed timed run
        # for failing (not re-run after failing).
        self.assertEqual(ok_calls, 6)
        self.assertEqual(failing_calls, 2)

    @skipIfPallasInterpret(
        "device-sync semantics need a real TPU; CPU-interpret executes synchronously"
    )
    def test_device_sync_waits_for_compiled_output(self) -> None:
        """``torch.accelerator.synchronize()`` must block on a ``torch.compile`` op.

        Regression guard for torch_tpu#2402: when the device-wide sync returns
        before a compiled graph finishes, the wall-clock benchmark measures a
        ``torch.compile`` baseline as ~0ms and its deferred work is charged to
        the next candidate's timing window (the flash_attention dashboard
        inflation investigated in the benchmarking fix).

        Non-flaky by construction: instead of an absolute time bound, it compares
        the device-wide sync against a per-output wait on the *same* heavy
        compiled op. If the sync materializes the op the two are comparable; if
        it returns early the ratio collapses (~600x gap observed), so the 0.5x
        threshold has a large margin.
        """
        import time

        import torch.nn.functional as F

        from helion.autotuner.benchmarking import synchronize_device

        q, k, v = (
            torch.randn(8, 32, 8192, 256, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(3)
        )
        compiled = torch.compile(F.scaled_dot_product_attention)
        for _ in range(5):  # warm up / trigger compilation
            compiled(q, k, v)
        synchronize_device()

        def best_ms(stop: Callable[[object], None]) -> float:
            best = math.inf
            for _ in range(3):
                synchronize_device()  # drain before timing
                start = time.perf_counter()
                out = compiled(q, k, v)
                stop(out)
                best = min(best, (time.perf_counter() - start) * 1000)
            return best

        from torch_tpu._internal.sync import (
            synchronize as tpu_sync,  # pyrefly: ignore[missing-import]
        )

        device_sync_ms = best_ms(lambda out: synchronize_device())
        per_output_ms = best_ms(lambda out: tpu_sync(out, wait=True))
        self.assertGreater(
            device_sync_ms,
            0.5 * per_output_ms,
            f"torch.accelerator.synchronize() returned before the compiled op "
            f"finished (device_sync={device_sync_ms:.2f}ms vs "
            f"per_output_wait={per_output_ms:.2f}ms) — torch_tpu#2402",
        )

    def test_pallas_matmul_dot_general_lowering_fires_on_no_tiling(self) -> None:
        """No-tiling 2-input matmul emits ``lax.dot_general``, not ``pl.pallas_call``.

        Spies on ``_build_matmul_dot_general_jit_fn``: it runs once on first
        compile (not on cache-hit repeats) and the output matches the
        ``pl.pallas_call`` path.
        """
        from unittest.mock import patch

        from helion.runtime.config import Config
        from helion.runtime.pallas import launcher as pallas_launcher

        @helion.kernel(backend="pallas", static_shapes=True)
        def _matmul_dot_general_pin(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty(
                [m, n],
                device=x.device,
                dtype=torch.promote_types(x.dtype, y.dtype),
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        torch.manual_seed(1)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)

        # Force the no-tiling config (block_sizes match input dims).
        bound = _matmul_dot_general_pin.bind((x, y))
        no_tiling_cfg = Config(block_sizes=[256, 256, 256])

        with patch.object(
            pallas_launcher,
            "_build_matmul_dot_general_jit_fn",
            wraps=pallas_launcher._build_matmul_dot_general_jit_fn,
        ) as build_spy:
            compiled_fn = bound.compile_config(no_tiling_cfg)
            result_no_tiling = compiled_fn(x, y)
            for _ in range(3):
                compiled_fn(x, y)
        self.assertEqual(
            build_spy.call_count,
            1,
            "Pure matmul + no-tiling config must lower via ``lax.dot_general`` "
            "exactly once (first cache-build); cache hits must not rebuild.",
        )

        # Tiled config must keep the pl.pallas_call path (builder not run), and
        # its output must match the no-tiling dot_general path within bf16 tol.
        bound_ref = _matmul_dot_general_pin.bind((x, y))
        tiled_cfg = Config(block_sizes=[128, 128, 128])
        with patch.object(
            pallas_launcher,
            "_build_matmul_dot_general_jit_fn",
            wraps=pallas_launcher._build_matmul_dot_general_jit_fn,
        ) as build_spy_tiled:
            compiled_ref = bound_ref.compile_config(tiled_cfg)
            result_tiled = compiled_ref(x, y)
        self.assertEqual(
            build_spy_tiled.call_count,
            0,
            "tiled config (block_size < input_dim) must not run the dot_general builder",
        )
        max_abs_diff = (
            (result_no_tiling.float() - result_tiled.float()).abs().max().item()
        )
        self.assertLess(
            max_abs_diff,
            5e-2,
            f"dot_general output diverged from pallas_call by {max_abs_diff}",
        )

    def test_pallas_matmul_dot_general_lowering_needs_a_pure_matmul_body(
        self,
    ) -> None:
        """The no-tiling ``lax.dot_general`` shortcut replaces the whole
        kernel, so it only fires on exactly ``out = x @ y``: a transposed
        operand (``x.T @ g``) or an epilogue (``relu``) keeps the
        ``pl.pallas_call`` path and the result stays correct; an argument
        order that differs from the operand order still takes the shortcut
        with the operands oriented by the matmul, not by position.
        """
        from unittest.mock import patch

        from helion.runtime.config import Config
        from helion.runtime.pallas import launcher as pallas_launcher

        @helion.kernel(backend="pallas", static_shapes=True)
        def _transposed_lhs(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([n, n], device=x.device, dtype=x.dtype)
            for tile_n1, tile_n2 in hl.tile([n, n]):
                acc = hl.zeros([tile_n1, tile_n2], dtype=torch.float32)
                for tile_m in hl.tile(m):
                    acc = torch.addmm(acc, x[tile_m, tile_n1].T, g[tile_m, tile_n2])
                out[tile_n1, tile_n2] = acc.to(x.dtype)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def _relu_epilogue(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def _operands_swapped(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        torch.manual_seed(0)
        x = torch.randn(128, 128, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(128, 128, device=DEVICE, dtype=torch.bfloat16)
        no_tiling_cfg = Config(block_sizes=[128, 128, 128])
        cases = [
            (_transposed_lhs, (x, y), x.float().T @ y.float(), 0),
            (_relu_epilogue, (x, y), torch.relu(x.float() @ y.float()), 0),
            (_operands_swapped, (y, x), x.float() @ y.float(), 1),
        ]
        for kernel, args, expected, builds in cases:
            with (
                self.subTest(kernel=kernel.name),
                patch.object(
                    pallas_launcher,
                    "_build_matmul_dot_general_jit_fn",
                    wraps=pallas_launcher._build_matmul_dot_general_jit_fn,
                ) as build_spy,
            ):
                result = kernel.bind(args).compile_config(no_tiling_cfg)(*args)
                self.assertEqual(build_spy.call_count, builds)
                torch.testing.assert_close(
                    result.float(), expected, atol=5e-2, rtol=5e-2
                )

    def test_pallas_matmul_dot_general_lowering_pins_default_precision(self) -> None:
        """The no-tiling dot-general shortcut must not inherit JAX global precision."""
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp

        from helion.runtime.pallas import launcher as pallas_launcher

        spec: dict[str, object] = {
            "lhs_tensor_arg_index": 0,
            "rhs_tensor_arg_index": 1,
            "out_dtype": "jnp.float32",
            "f32_accumulator": False,
        }
        with (
            patch.object(jax, "jit", lambda fn: fn),
            patch.object(jax.lax, "dot_general", wraps=jax.lax.dot_general) as dot_spy,
        ):
            fn = pallas_launcher._build_matmul_dot_general_jit_fn(spec)
            result = cast(
                "Any",
                fn(
                    jnp.ones((2, 3), dtype=jnp.float32),
                    jnp.ones((3, 4), dtype=jnp.float32),
                ),
            )

        self.assertEqual(result.shape, (2, 4))
        self.assertEqual(dot_spy.call_args.kwargs["precision"], "default")

    def test_bmm(self) -> None:
        """Test BMM with default config — exercises size_matches fix.

        Without the size_matches fix, adjust_block_size_constraints cannot
        match block dims to tensor dims (4 block dims vs 3D tensors), causing
        the default config to pick block sizes that violate TPU alignment.
        """
        a = torch.randn(4, 128, 256, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 256, 128, device=DEVICE, dtype=torch.bfloat16)
        # No explicit block_sizes — uses default_config() which runs
        # adjust_block_size_constraints and depends on size_matches.
        _code, result = code_and_output(pallas_bmm, (a, b))
        expected = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

    def test_bmm_fori_loop_buffered_non_divisible_k(self) -> None:
        """Buffered fori_loop BMM handles a partial final K tile."""
        a = torch.randn(4, 128, 384, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 384, 128, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            pallas_bmm,
            (a, b),
            block_sizes=[4, 128, 128, 256],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 2],
        )
        self.assertEqual(code.count("((2,), None, 'dma_semaphore')"), 2)
        expected = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

    def test_bmm_emit_pipeline_non_divisible_k(self) -> None:
        """Test emit_pipeline bmm where BLOCK_K=256 doesn't evenly divide K=384."""
        a = torch.randn(4, 128, 384, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 384, 128, device=DEVICE, dtype=torch.bfloat16)
        _code, result = code_and_output(
            pallas_bmm,
            (a, b),
            block_sizes=[4, 128, 128, 256],
            pallas_loop_type="emit_pipeline",
        )
        expected = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

    def test_pallas_autotune_filters_excessive_static_unroll(self) -> None:
        """Autotuning avoids large generated programs but keeps explicit configs."""
        args = (
            torch.randn(8, 16384, device=DEVICE, dtype=torch.float32),
            torch.randn(8, 16384, device=DEVICE, dtype=torch.float32),
        )
        bound = pallas_inner_loop_add.bind(args)
        backend = bound.config_spec.backend
        excessive = helion.Config(
            block_sizes=[8, 128],
            pallas_loop_type="unroll",
        )
        bounded = helion.Config(
            block_sizes=[8, 1024],
            pallas_loop_type="unroll",
        )

        self.assertFalse(
            backend.autotune_config_is_viable(bound.config_spec, excessive)
        )
        self.assertTrue(backend.autotune_config_is_viable(bound.config_spec, bounded))

        # The autotune-only guard does not alter explicit configurations.
        result = bound.compile_config(
            helion.Config(
                block_sizes=[8, 16384],
                pallas_loop_type="unroll",
            )
        )(*args)
        torch.testing.assert_close(result, (args[0] + args[1]).to(result.device))

    def test_pallas_autotune_filters_excessive_low_level_pipeline(self) -> None:
        """Autotuning bounds low-level scheduler work using grouped steps."""
        args = (
            torch.randn(8, 16384, device=DEVICE, dtype=torch.float32),
            torch.randn(8, 16384, device=DEVICE, dtype=torch.float32),
        )
        bound = pallas_inner_loop_add.bind(args)
        backend = bound.config_spec.backend
        excessive = helion.Config(
            block_sizes=[8, 128],
            pallas_emit_pipeline_group_size=1,
            pallas_loop_type="emit_pipeline",
            pallas_use_low_level_scheduler=True,
        )
        bounded = helion.Config(
            block_sizes=[8, 256],
            pallas_emit_pipeline_group_size=2,
            pallas_loop_type="emit_pipeline",
            pallas_use_low_level_scheduler=True,
        )

        self.assertFalse(
            backend.autotune_config_is_viable(bound.config_spec, excessive)
        )
        self.assertTrue(backend.autotune_config_is_viable(bound.config_spec, bounded))

        result = bound.compile_config(bounded)(*args)
        torch.testing.assert_close(result, (args[0] + args[1]).to(result.device))

    @skipIfPallasInterpret("large-grid admission requires a real TPU")
    def test_pallas_autotune_bounds_total_grid_programs(self) -> None:
        """Pallas admits imbalanced grids within one total-program limit."""
        x = torch.randn(256, 32768, device=DEVICE, dtype=torch.float32)
        y = torch.randn_like(x)
        bound = pallas_add_2d.bind((x, y))
        backend = bound.config_spec.backend
        policy = backend.autotune_grid_policy(bound.config_spec)

        self.assertFalse(policy.raise_independent_axis_block_size_minimums)
        self.assertIsNotNone(policy.max_programs_per_root_grid)
        self.assertEqual(
            [spec.autotuner_min for spec in bound.config_spec.block_sizes],
            [1, 1],
        )

        max_programs = policy.max_programs_per_root_grid
        assert max_programs is not None
        max_column_programs = max_programs // x.size(0)
        self.assertGreater(max_column_programs, 1)
        minimum_column_block = math.ceil(x.size(1) / max_column_programs)
        accepted_column_block = 1 << (minimum_column_block - 1).bit_length()
        accepted = helion.Config(block_sizes=[1, accepted_column_block])
        oversized = helion.Config(block_sizes=[1, accepted_column_block // 2])
        self.assertTrue(backend.autotune_config_is_viable(bound.config_spec, accepted))
        self.assertFalse(
            backend.autotune_config_is_viable(bound.config_spec, oversized)
        )

        numerical_config = helion.Config(block_sizes=[1, 4096])
        self.assertTrue(
            backend.autotune_config_is_viable(bound.config_spec, numerical_config)
        )
        result = bound.compile_config(numerical_config)(x, y)
        torch.testing.assert_close(result, (x + y).to(result.device))

    @parametrize("loop_type", ("fori_loop", "emit_pipeline"))
    def test_outer_loop_short_extent_padded(self, loop_type: str) -> None:
        """A partial final tile of an outer device loop yields correct output.

        N = 192 is not a multiple of block_n = 128, so the last iteration of
        the outer hl.tile(N) loop covers only 64 columns of b and out.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def static_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            M, K = a.shape
            _, N = b.shape
            out = torch.empty([M, N], dtype=a.dtype, device=a.device)
            for mt in hl.tile(M):
                for nt in hl.tile(N):
                    acc = hl.zeros([mt, nt], dtype=torch.float32)
                    for kt in hl.tile(K):
                        acc = acc + torch.matmul(a[mt, kt], b[kt, nt])
                    out[mt, nt] = acc.to(a.dtype)
            return out

        a = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(128, 192, device=DEVICE, dtype=torch.bfloat16)
        _code, out = code_and_output(
            static_matmul,
            (a, b),
            block_sizes=[32, 128, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(out, a @ b, rtol=1e-2, atol=1e-2)

    @parametrize("loop_type", ("fori_loop", "unroll", "emit_pipeline"))
    def test_two_loops_tiling_same_dim_pad_to_both_blocks(self, loop_type: str) -> None:
        """Two inner loops tile N with different block sizes; pad covers both.

        N = 1536 is a multiple of 256 but not of 1024.  Padding x only for
        the second loop's 256 block lets the first loop's last 1024 tile read
        past the end of x.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def row_center(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n):
                    acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
                mean = acc / n
                for tile_n in hl.tile(n):
                    out[tile_m, tile_n] = x[tile_m, tile_n] - mean[:, None]
            return out

        x = torch.randn(16, 1536, device=DEVICE, dtype=torch.float32)
        code, out = code_and_output(
            row_center,
            (x,),
            block_sizes=[8, 1024, 256],
            pallas_loop_type=loop_type,
        )
        self.assertIn("(0, 1, 1024, 0), (0, 1, 256, 0)", code)
        torch.testing.assert_close(out, x - x.mean(dim=-1, keepdim=True))

    @parametrize("loop_type", ("fori_loop", "unroll", "emit_pipeline"))
    def test_consecutive_root_grids(self, loop_type: str) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def independent(x: torch.Tensor, y: torch.Tensor):
            for t in hl.tile(x.size(0), block_size=128):
                x[t] += 1
            for t in hl.tile(y.size(0), block_size=128):
                y[t] += 2
            return x, y

        @helion.kernel(backend="pallas", static_shapes=True)
        def stepped(x: torch.Tensor, y: torch.Tensor):
            for i in hl.grid(4):
                x[i, :] += 1
            for i in hl.grid(2):
                for j in hl.grid(0, 12, step=4):
                    y[i, j, :, :] += 2
            return x, y

        x = torch.arange(256, device=DEVICE, dtype=torch.int32)
        y = x[:128].clone()
        code, (a, b) = code_and_output(
            independent, (x.clone(), y.clone()), pallas_loop_type=loop_type
        )
        self.assertEqual(code.count("_launcher("), 2)
        torch.testing.assert_close(a, x + 1)
        torch.testing.assert_close(b, y + 2)

        x = y.repeat(4, 1)
        y = y.repeat(2, 12, 8, 1)
        _, (a, b) = code_and_output(
            stepped, (x.clone(), y.clone()), pallas_loop_type=loop_type
        )
        torch.testing.assert_close(a, x + 1)
        y[:, ::4] += 2
        torch.testing.assert_close(b, y)

    def test_consecutive_root_scan(self) -> None:
        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def scan(x, y):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0), block_size=8):
                out[t, :] = torch.cumsum(x[t, :], dim=-1)
            for t in hl.tile(y.size(0), block_size=128):
                y[t] += 1
            return out, y

        x = torch.ones(16, 128, device=DEVICE)
        y = torch.zeros(128, device=DEVICE)
        torch.testing.assert_close(scan(x, y), (x.cumsum(-1), torch.ones_like(y)))
        with self.assertRaisesRegex(NotImplementedError, "single Pallas launch"):
            scan.bind((x, y)).to_code(
                options=helion.OutputCodeOptions(allow_helion_deps=False, jax_fn=True)
            )

    @parametrize("loop_type", ("fori_loop", "unroll", "emit_pipeline"))
    def test_stepped_grid_inside_a_root_loop(self, loop_type: str) -> None:
        """A grid with steps inside a root loop visits the elements its steps
        name, whether it stores at each of them or carries a value past its
        end.

        For a stepped loop the last argument of the loop node is its steps.
        fori_loop and emit_pipeline took it for the values the loop takes
        and ended in an assertion, and the stepped loop's handler dropped
        the values a lowering hands on, so a value carried out of the loop
        ended in another.
        """

        # The grid's second index addresses the rows of a (16, 128) pair of
        # last dims and no index the last dim: on a TPU an index into the
        # last dim of a stored ref is one Mosaic must prove a multiple of
        # 128 (E2003).
        @helion.kernel(backend="pallas", static_shapes=True)
        def list_of_steps(
            x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            m, n = w.size(0), w.size(1)
            for tile_b in hl.tile(x.size(0)):
                for i, j in hl.grid([0, 0], [m, n], [2, 2]):
                    out[tile_b, i, j, :] = x[tile_b, i, j, :] * w[i, j, :] + 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def tuple_of_steps(
            x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            m, n = w.size(0), w.size(1)
            for tile_b in hl.tile(x.size(0)):
                for i, j in hl.grid([0, 0], [m, n], (2, 2)):
                    out[tile_b, i, j, :] = x[tile_b, i, j, :] * w[i, j, :] + 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def list_over_leading_dims(
            x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            m, n = w.size(0), w.size(1)
            for tile_b in hl.tile(x.size(0)):
                for i, j in hl.grid([0, 0], [m, n], [2, 2]):
                    out[tile_b, i, j, :, :] = x[tile_b, i, j, :, :] * w[i, j, :, :] + 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def carried_past_a_scalar_step(x: torch.Tensor) -> torch.Tensor:
            b, m, n = x.size()
            out = torch.empty([b, n], dtype=x.dtype, device=x.device)
            for tile_b in hl.tile(b):
                acc = hl.zeros([tile_b, n], dtype=torch.float32)
                for i in hl.grid(1, m, 3):
                    acc = acc + x[tile_b, i, :]
                out[tile_b, :] = acc
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def carried_past_a_list_of_steps(x: torch.Tensor) -> torch.Tensor:
            b, m, n = x.size()
            out = torch.empty([b, n], dtype=x.dtype, device=x.device)
            for tile_b in hl.tile(b):
                acc = hl.zeros([tile_b, n], dtype=torch.float32)
                for (i,) in hl.grid([1], [m], [3]):
                    acc = acc + x[tile_b, i, :]
                out[tile_b, :] = acc
            return out

        # Small integers: the products and the sums are exact.
        x = torch.arange(4 * 6 * 16 * 128, device=DEVICE, dtype=torch.float32)
        w = torch.arange(6 * 16 * 128, device=DEVICE, dtype=torch.float32)
        x, w = (x % 97).reshape(4, 6, 16, 128), (w % 13).reshape(6, 16, 128) + 1
        expected = torch.zeros_like(x)
        expected[:, ::2, ::2] = (x * w + 1)[:, ::2, ::2]
        for fn in (list_of_steps, tuple_of_steps):
            with self.subTest(fn=fn.__name__):
                _code, result = code_and_output(
                    fn,
                    (x, w, torch.zeros_like(x)),
                    block_sizes=[4],
                    pallas_loop_type=loop_type,
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
        if loop_type == "emit_pipeline":
            # The grid's indices address the two leading dims of whole
            # (8, 128) tiles, which the pipeline gives BlockSpec blocks of
            # one element each.
            x = torch.arange(4 * 6 * 4 * 8 * 128, device=DEVICE, dtype=torch.float32)
            w = torch.arange(6 * 4 * 8 * 128, device=DEVICE, dtype=torch.float32)
            x = (x % 97).reshape(4, 6, 4, 8, 128)
            w = (w % 13).reshape(6, 4, 8, 128) + 1
            expected = torch.zeros_like(x)
            expected[:, ::2, ::2] = (x * w + 1)[:, ::2, ::2]
            with self.subTest(fn="list_over_leading_dims"):
                _code, result = code_and_output(
                    list_over_leading_dims,
                    (x, w, torch.zeros_like(x)),
                    block_sizes=[4],
                    pallas_loop_type=loop_type,
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
        rows = torch.arange(4 * 61 * 32, device=DEVICE, dtype=torch.float32)
        rows = (rows % 97).reshape(4, 61, 32)
        for fn in (carried_past_a_scalar_step, carried_past_a_list_of_steps):
            with self.subTest(fn=fn.__name__):
                _code, result = code_and_output(
                    fn, (rows,), block_sizes=[2], pallas_loop_type=loop_type
                )
                torch.testing.assert_close(
                    result, rows[:, 1::3, :].sum(1), rtol=0, atol=0
                )
        # Two more routes took the steps for the loop's values, under unroll
        # as well: a grid bounded by an enclosing tile, and a loop whose
        # loads are double buffered.
        with self.subTest(fn="stepped_inside_a_tile"):

            @helion.kernel(backend="pallas", static_shapes=True)
            def stepped_inside_a_tile(x: torch.Tensor) -> torch.Tensor:
                out = torch.zeros_like(x)
                for tile_m in hl.tile(x.size(0), block_size=8):
                    for i in hl.grid(tile_m.begin, tile_m.end, 3):
                        out[i, :] = x[i, :] * 2
                return out

            # 30 rows: the last tile is partial.
            tiled = rows[0, :30, :]
            _code, result = code_and_output(
                stepped_inside_a_tile, (tiled,), pallas_loop_type=loop_type
            )
            doubled = torch.zeros_like(tiled)
            for begin in range(0, 30, 8):
                doubled[begin : begin + 8 : 3] = tiled[begin : begin + 8 : 3] * 2
            torch.testing.assert_close(result, doubled, rtol=0, atol=0)
        with self.subTest(fn="carried_past_a_scalar_step, double buffered"):
            _code, result = code_and_output(
                carried_past_a_scalar_step,
                (rows,),
                block_sizes=[2],
                pallas_loop_type=loop_type,
                pallas_load_buffer_count=[2],
            )
            torch.testing.assert_close(result, rows[:, 1::3, :].sum(1), rtol=0, atol=0)

    @parametrize("loop_type", ("fori_loop", "emit_pipeline"))
    def test_stepped_grid_with_a_step_argument_is_refused(self, loop_type: str) -> None:
        """A grid inside a root loop whose step is an int argument, or an
        expression of one, is refused by name.

        The inner-loop lowerings shape a loop's masks and VMEM buffers by its
        block size when the kernel is compiled, and the block of a grid is
        sized by its step.  A step that is a value of the call has no number
        there: the kernel ended in a bare assertion.
        """

        def step_argument(
            x: torch.Tensor, out: torch.Tensor, begin: int, end: int, step: int
        ) -> torch.Tensor:
            for j in hl.grid(x.size(1)):
                for i in hl.grid(begin, end, step):
                    out[i, j] = x[i, j]
            return out

        def step_expression(
            x: torch.Tensor, out: torch.Tensor, begin: int, end: int, step: int
        ) -> torch.Tensor:
            for j in hl.grid(x.size(1)):
                for i in hl.grid(begin, end, 2 * step):
                    out[i, j] = x[i, j]
            return out

        x = torch.arange(8 * 4, device=DEVICE, dtype=torch.float32).reshape(8, 4)
        # Each first call binds a kernel of its own.  A first step of 1 is
        # refused as well; its text may name the value in the step's place.
        for fn, call, source in (
            (step_argument, (0, 6, 2), r"\(step\)"),
            (step_argument, (6, 0, -2), r"\(step\)"),
            (step_expression, (0, 6, 1), r"\(2 ?\* ?step\)"),
            (step_argument, (0, 6, 1), ""),
        ):
            with self.subTest(fn=fn.__name__, call=call):
                kernel = helion.kernel(fn, backend="pallas", static_shapes=True)
                with self.assertRaisesRegex(
                    helion.exc.BackendUnsupported,
                    "an inner loop whose step or block size is a value of "
                    rf"the call {source}",
                ):
                    code_and_output(
                        kernel,
                        (x, torch.zeros_like(x), *call),
                        pallas_loop_type=loop_type,
                    )

    @parametrize("loop_type", ("fori_loop", "unroll", "emit_pipeline"))
    def test_loop_over_a_size_inside_a_root_loop(self, loop_type: str) -> None:
        """A loop inside a root loop takes a ``torch.Size`` as its bounds: a
        grid over one with a tuple of steps, and tiles of explicit sizes
        over one.

        unroll takes the common path, where a tuple as a bound ended in an
        assertion of the strategy that generates the loop.
        """
        if loop_type != "unroll" and not is_pallas_interpret():
            # Each kernel's inner loop indexes the 32-wide last dim at an
            # offset that varies in a fori_loop or a pipeline, which a TPU's
            # Mosaic cannot prove a multiple of 128 (E2003); unrolled, the
            # offsets are constants.
            self.skipTest("Mosaic E2003: a varying offset into the last dim")
        for fn in (grid_over_a_size_with_steps, tiles_of_explicit_sizes_over_a_size):
            with self.subTest(fn=fn.__name__):
                x, w, out = loop_args(fn, DEVICE, size=(64, 32))
                _code, result = code_and_output(
                    helion.kernel(fn, backend="pallas", static_shapes=True),
                    (x, w, out),
                    block_sizes=[4],
                    pallas_loop_type=loop_type,
                )
                torch.testing.assert_close(
                    result, loop_expected(fn, x, w), rtol=0, atol=0
                )

    @xfailIfPallas("Non-zero begin K reduction: DMA offset not tile-aligned")
    def test_bmm_nonzero_k_begin(self) -> None:
        """BMM with K reduction starting at non-zero offset, across all loop types."""
        a = torch.randn(4, 128, 384, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 384, 128, device=DEVICE, dtype=torch.bfloat16)
        k_start, k_end = 128, 384
        expected = torch.bmm(
            a[:, :, k_start:k_end].float(), b[:, k_start:k_end, :].float()
        ).to(torch.bfloat16)
        for loop_type in ("unroll", "fori_loop", "emit_pipeline"):
            with self.subTest(pallas_loop_type=loop_type):
                _code, result = code_and_output(
                    pallas_bmm_subrange_k,
                    (a, b, k_start, k_end),
                    block_sizes=[4, 128, 128, 256],
                    pallas_loop_type=loop_type,
                )
                torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

    def test_emit_pipeline_codegen(self) -> None:
        """Test that pallas_loop_type='emit_pipeline' generates correct emit_pipeline code."""
        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[8, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn("pl.BlockSpec", code)
        torch.testing.assert_close(result, args[0] + args[1])
        # out is output-only, excluded from pallas_call inputs
        self.assertIn("_inplace_indices=[]", code)

    def test_fori_loop_codegen(self) -> None:
        """Test that pallas_loop_type='fori_loop' generates correct fori_loop code."""
        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[8, 128],
            pallas_loop_type="fori_loop",
        )
        self.assertIn("jax.lax.fori_loop", code)
        self.assertIn("pltpu.make_async_copy", code)
        self.assertNotIn("pltpu.emit_pipeline", code)
        torch.testing.assert_close(result, args[0] + args[1])
        # out is output-only, excluded from pallas_call inputs
        self.assertIn("_inplace_indices=[]", code)

    def _assert_load_buffer_count_noop(
        self,
        kernel: helion.Kernel,
        args: tuple[object, ...],
        block_sizes: list[int],
        buffer_counts: list[int],
    ) -> str:
        bound = kernel.bind(args)
        baseline = bound.to_code(
            helion.Config(block_sizes=block_sizes, pallas_loop_type="fori_loop")
        )
        preferred = bound.to_code(
            helion.Config(
                block_sizes=block_sizes,
                pallas_loop_type="fori_loop",
                pallas_load_buffer_count=buffer_counts,
            )
        )
        self.assertEqual(preferred, baseline)
        return preferred

    def test_fori_loop_tensor_load_buffering_codegen(self) -> None:
        """A selected tensor is primed and prefetched on its existing DMA route."""
        args = (
            torch.randn(64, 256, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 256, device=DEVICE, dtype=torch.float32),
        )
        depth_one_code = self._assert_load_buffer_count_noop(
            pallas_inner_loop_add, args, [8, 128], [1, 1]
        )
        self.assertNotIn("_prime_fori_loads", depth_one_code)
        self.assertNotIn("_prefetch_fori_loads", depth_one_code)
        code, result = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[8, 128],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 1],
        )

        self.assertIn("def _prime_fori_loads", code)
        self.assertIn("def _prefetch_fori_loads", code)
        self.assertIn("((2, 8, 128), 'jnp.float32', 'vmem')", code)
        self.assertIn("((2,), None, 'dma_semaphore')", code)
        self.assertRegex(code, r"\.at\[\(_j(?:_\d+)? \+ 1\) % 2\]")
        self.assertRegex(code, r"\.at\[_j(?:_\d+)? % 2\]")

        # The prime starts stage zero before entering the loop and deliberately
        # does not wait. The body starts the next stage before any current-stage
        # wait, then waits for both the ordinary depth-one load and selected load
        # before consuming the selected stage.
        prime_start = code.index("def _prime_fori_loads")
        fori_call = code.index("jax.lax.fori_loop", prime_start)
        prime = code[prime_start:fori_call]
        self.assertIn(".start()", prime)
        self.assertNotIn(".wait()", prime)

        module = ast.parse(code)
        body = next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.FunctionDef)
            and node.name.startswith("_fori_body_0")
        )
        statements = [ast.unparse(statement) for statement in body.body]
        prefetch = next(
            i
            for i, statement in enumerate(body.body)
            if isinstance(statement, ast.FunctionDef)
            and statement.name.startswith("_prefetch_fori_loads")
        )
        compute = next(
            i
            for i, text in enumerate(statements)
            if "% 2" in text and "_buf" in text and "make_async_copy" not in text
        )
        waits = [i for i, text in enumerate(statements) if ".wait()" in text]
        self.assertLess(prefetch, min(waits))
        self.assertGreaterEqual(sum(i < compute for i in waits), 2)
        torch.testing.assert_close(result, args[0] + args[1])

    def test_static_unroll_tensor_load_buffering(self) -> None:
        """Static unroll retains the selected depth-two DMA pipeline."""
        args = (
            torch.randn(64, 256, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 256, device=DEVICE, dtype=torch.float32),
        )
        _, result = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[8, 128],
            pallas_loop_type="unroll",
            pallas_load_buffer_count=[2, 1],
        )

        torch.testing.assert_close(result.cpu(), (args[0] + args[1]).cpu())

    @skipIfPallasInterpret("nested HBM DMA pipeline requires a real TPU")
    def test_nested_fori_buffered_load_correctness(self) -> None:
        table = torch.randn(
            4,
            2,
            8,
            128,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        _, result = code_and_output(
            pallas_nested_buffered_panel_sum,
            (table,),
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2],
        )
        expected = torch.stack(
            [
                table[(output * 3) % table.size(0)]
                .to(torch.float32)
                .sum(dim=0)
                .to(table.dtype)
                for output in range(4)
            ]
        )
        torch.testing.assert_close(result.cpu(), expected.cpu())

    @skipIfPallasInterpret("nested HBM DMA pipeline requires a real TPU")
    def test_nested_fori_shared_address_correctness(self) -> None:
        expert_ids = torch.tensor(
            [2, 0, 3, 1],
            device=DEVICE,
            dtype=torch.int32,
        )
        lhs = torch.randn(
            2,
            8,
            128,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        tables = tuple(
            torch.randn(
                4,
                2,
                128,
                128,
                device=DEVICE,
                dtype=torch.bfloat16,
            )
            for _ in range(4)
        )
        _, result = code_and_output(
            pallas_nested_buffered_multi_panel_sum,
            (expert_ids, lhs, *tables),
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[1, 1, 2, 2, 2, 2],
        )
        expected = torch.stack(
            [
                sum(
                    (
                        torch.matmul(
                            lhs.to(torch.float32),
                            table[expert_ids[output]].to(torch.float32),
                        )
                        for table in tables
                    ),
                    start=torch.zeros(
                        2,
                        8,
                        128,
                        device=DEVICE,
                        dtype=torch.float32,
                    ),
                )
                .sum(dim=0)
                .to(tables[0].dtype)
                for output in range(4)
            ]
        )
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_static_unroll_uses_python_if_for_tile_predicate(self) -> None:
        """A static tile predicate does not leave a side-effectful lax.cond."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def alternating_add(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    if tile_n.begin == 0:
                        out[tile_m, tile_n] = x[tile_m, tile_n] + 1
                    else:
                        out[tile_m, tile_n] = x[tile_m, tile_n] + 2
            return out

        x = torch.randn(16, 256, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            alternating_add,
            (x,),
            block_sizes=[8, 128],
            pallas_loop_type="unroll",
            pallas_load_buffer_count=[2],
        )

        expected = x.clone()
        expected[:, :128] += 1
        expected[:, 128:] += 2
        torch.testing.assert_close(result.cpu(), expected.cpu())

    def test_fori_loop_repeated_loads_share_buffer(self) -> None:
        """Repeated loads of one input reuse its tensor-keyed DMA route."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def load_twice(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    out[tile_m, tile_n] = x[tile_m, tile_n] + x[tile_m, tile_n]
            return out

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            load_twice,
            (x,),
            block_sizes=[8, 128],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2],
        )
        self.assertIn("((2, 8, 128), 'jnp.float32', 'vmem')", code)
        self.assertEqual(code.count("((2,), None, 'dma_semaphore')"), 1)
        self.assertRegex(code, r"x_buf\.at\[_j(?:_\d+)? % 2\]")
        self.assertNotRegex(code, r"x_buf_\d+")
        torch.testing.assert_close(result, x + x)

    def test_pallas_load_with_newaxis(self) -> None:
        """Newaxis normalization preserves fori and emit_pipeline indexing."""
        x = torch.randn(64, 256, device=DEVICE, dtype=torch.float32)
        cases = (("fori_loop", [2]), ("emit_pipeline", None))
        for loop_type, buffer_counts in cases:
            with self.subTest(loop_type=loop_type):
                code, result = code_and_output(
                    pallas_inner_loop_newaxis_add,
                    (x,),
                    block_sizes=[8, 128],
                    pallas_loop_type=loop_type,
                    pallas_load_buffer_count=buffer_counts,
                )
                marker = (
                    "((2, 8, 128), 'jnp.float32', 'vmem')"
                    if buffer_counts
                    else "pltpu.emit_pipeline"
                )
                self.assertIn(marker, code)
                torch.testing.assert_close(result, x + 1)

    def test_fori_loop_load_buffering_falls_back_for_stored_input(self) -> None:
        """A requested count of two is ignored for mutable storage."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_inplace_add(x: torch.Tensor, y: torch.Tensor) -> None:
            m, n = x.size()
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    x[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]

        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        self._assert_load_buffer_count_noop(nested_inplace_add, args, [8, 128], [2, 1])

    def test_fori_loop_load_buffering_falls_back_for_atomic_input(self) -> None:
        """Atomic use of selected storage also keeps the ordinary route."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def load_then_atomic_add(x: torch.Tensor) -> None:
            m, n = x.size()
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    value = x[tile_m, tile_n]
                    hl.atomic_add(x, [tile_m, tile_n], value)

        source = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        code = self._assert_load_buffer_count_noop(
            load_then_atomic_add, (source,), [8, 128], [2]
        )
        self.assertNotIn("_prime_fori_loads", code)
        self.assertNotIn("_prefetch_fori_loads", code)

    def test_fori_loop_direct_jagged_tile(self) -> None:
        """Staged jagged loads handle eager and downstream nonlinear masks."""
        lengths = torch.tensor([0, 1, 9, 16], dtype=torch.int32, device=DEVICE)
        x = torch.randn(4, 16, 128, device=DEVICE, dtype=torch.float32)
        cases = (
            ("load", pallas_direct_jagged_sum, lambda values: values),
            ("nonlinear", pallas_direct_jagged_exp_sum, torch.exp),
        )
        load_code = ""
        for name, kernel, transform in cases:
            with self.subTest(mask=name):
                expected = torch.stack(
                    [
                        (
                            transform(x[row, : int(lengths[row].item()), :]).sum(dim=0)
                            if int(lengths[row].item()) > 0
                            else torch.zeros_like(x[row, 0, :])
                        )
                        for row in range(4)
                    ]
                )
                code, result = code_and_output(
                    kernel,
                    (x, lengths),
                    block_sizes=[2, 8],
                    pallas_loop_type="fori_loop",
                    pallas_load_buffer_count=[2, 1],
                )
                torch.testing.assert_close(result, expected)
                self.assertIn("def _prime_fori_loads", code)
                if name == "load":
                    load_code = code

        self.assertIn("((2, 4, 8, 128), 'jnp.float32', 'vmem')", load_code)
        self.assertIn("((2,), None, 'dma_semaphore')", load_code)
        self.assertIn("pltpu.make_async_copy(x.at", load_code)
        self.assertNotIn("one_hot", load_code)
        self.assertRegex(load_code, r"mask_\d+\.astype\(jnp\.float32\)\[:, :, None\]")

    @xfailIfPallasInterpret(
        "dynamic pl.ds / pl.BoundedSlice BlockSpecs are not supported by JAX's "
        "Pallas interpret mode (concrete-shape requirement); runs on real TPU."
    )
    def test_emit_pipeline_data_dependent_begin_uses_dynamic_ds(self) -> None:
        """A data-dependent ``hl.tile(start, end)`` inner loop under
        ``pallas_loop_type='emit_pipeline'`` must address the jagged segment
        with a dynamic ``pl.ds`` slice + ``pl.BoundedSlice`` block, not a
        block-aligned ``// block_size`` index (which only addresses starts that
        are exact multiples of the block size). Regression test for the
        "emit_pipeline fails on unaligned dims" limitation.
        """
        # Arbitrary, deliberately non-block-aligned segment bounds covering
        # [0, 48) so the output is fully written (out = x + 1 everywhere).
        offsets = torch.tensor([0, 10, 31, 48], device=DEVICE, dtype=torch.int32)
        x = torch.randn(48, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_jagged_segment_add,
            (x, offsets),
            block_sizes=[16],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("pltpu.emit_pipeline", code)
        # The fix: dynamic ds slice + BoundedSlice block for the runtime begin.
        self.assertIn("pl.BoundedSlice", code)
        self.assertIn("pl.ds(", code)
        # A direct input load keeps the padded full-block transfer: its mask is
        # multiplicative, so a short DMA could otherwise expose a stale NaN/Inf
        # tail.  The output spec still clamps to the LOOP end so a short final
        # tile writes only valid rows instead of overrunning the next segment.
        in_part, _, out_part = code.partition("out_specs=")
        self.assertIn("in_specs=", in_part)
        self.assertNotIn("jnp.clip(", in_part)
        self.assertIn("jnp.minimum", out_part)  # output: clamped to the loop
        self.assertIn("_ds_pad_dims=", code)
        torch.testing.assert_close(result, x + 1.0, rtol=1e-5, atol=1e-5)

    def test_emit_pipeline_static_begin_keeps_block_index(self) -> None:
        """Control: a static (zero-begin) inner loop must NOT switch to the
        dynamic ds/BoundedSlice path, so aligned/static kernels are unchanged.
        """
        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[8, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertNotIn("pl.BoundedSlice", code)
        torch.testing.assert_close(result, args[0] + args[1])

    def _check_scalar_lookup_in_pipeline(self, loop_type: str) -> None:
        torch.manual_seed(0)
        x = torch.randn(256, device=DEVICE, dtype=torch.float32)
        # Run with several distinct bias vectors; each invocation's
        # observable output is the last program's read of biases[-1], so a
        # fresh value of biases[-1] per call exercises the dynamic SMEM
        # load with different runtime values rather than a fixed offset.
        for biases_list in (
            [1.0, 2.0, 3.0, 4.0],
            [-7.5, 11.0, 0.0, 1234.5],
            [100.0, -50.0, 25.0, -12.5],
        ):
            biases = torch.tensor(biases_list, device=DEVICE, dtype=torch.float32)
            out = torch.zeros_like(x)
            _code, result = code_and_output(
                pallas_scalar_lookup_in_pipeline,
                (biases, x, out),
                block_sizes=[64],
                pallas_loop_type=loop_type,
            )
            torch.testing.assert_close(
                result, x + biases[-1].item(), rtol=1e-5, atol=1e-5
            )

    def test_scalar_lookup_with_emit_pipeline(self) -> None:
        """``hl.grid`` outer + scalar lookup ``biases[g]`` + inner pipeline body
        runs end-to-end under ``pallas_loop_type='emit_pipeline'``.

        The scalar load index is per-program runtime, so ``biases`` has to
        live in SMEM — Mosaic rejects a dynamic vector load from a small
        VMEM ref because dim 0 isn't provably aligned to 128 lanes.
        """
        self._check_scalar_lookup_in_pipeline("emit_pipeline")

    def test_scalar_lookup_with_fori_loop(self) -> None:
        """Same kernel as :meth:`test_scalar_lookup_with_emit_pipeline`
        compiled under ``pallas_loop_type='fori_loop'``."""
        self._check_scalar_lookup_in_pipeline("fori_loop")

    def test_nested_non_grid_outer_loop_emit_pipeline(self) -> None:
        """Grid (``tile_m``) → non-grid device loop (``tile_n``) wrapping
        an inner emit_pipeline (``tile_k``) whose body reads
        ``w[tile_k, tile_n]`` compiles and produces correct matmul output.
        Mirrors the epilogue structure of ``squeeze_and_excitation_net``.

        ``n`` must exceed the effective ``bs_n`` (128 lanes on TPU) so the
        inner BlockSpec for ``w`` is actually block-sized rather than
        coincidentally equalling the full ``n`` dim.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n = w.size(1)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
                    out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        m, k, n = 32, 256, 256
        x = torch.randn(m, k, device=DEVICE, dtype=torch.float32)
        w = torch.randn(k, n, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            kernel,
            (x, w),
            block_sizes=[16, 128, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("pltpu.emit_pipeline", code)
        torch.testing.assert_close(result, x @ w, rtol=1e-2, atol=1e-2)

    def test_two_pass_reduction_emit_pipeline(self) -> None:
        """Two inner reduction loops over the same dim compile and run under
        ``pallas_loop_type='emit_pipeline'``.
        """
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_two_pass_reduction,
            (x,),
            block_sizes=[128, 128, 128],
            pallas_loop_type="emit_pipeline",
        )
        expected = x - x.mean(dim=-1, keepdim=True)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_two_pass_reduction_fori_loop(self) -> None:
        """One tensor count applies to each separately admitted fori route."""
        x = torch.randn(256, 384, device=DEVICE, dtype=torch.float32)
        expected = x - x.mean(dim=-1, keepdim=True)
        code, result = code_and_output(
            pallas_two_pass_reduction,
            (x,),
            block_sizes=[128, 128, 128],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2],
        )
        self.assertEqual(code.count("((2,), None, 'dma_semaphore')"), 2)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_pipeline_tensor_with_scalar_access(self) -> None:
        """A pipeline tensor with scalar access should keep HBM, not be overridden to SMEM."""
        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        expected = args[0] + args[1] + args[0][0, 0]
        code, result = code_and_output(
            pallas_inner_loop_add_with_scalar_access,
            args,
            block_sizes=[8, 128],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn("_hbm_arg_indices=", code)
        torch.testing.assert_close(result, expected)

    def test_invalid_pallas_loop_type_raises(self) -> None:
        """Invalid pallas_loop_type values must raise instead of silently falling back."""
        args = (
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 128, device=DEVICE, dtype=torch.float32),
        )
        with self.assertRaisesRegex(ValueError, "Invalid pallas_loop_type 'pipeline'"):
            code_and_output(
                pallas_inner_loop_add,
                args,
                block_sizes=[8, 128],
                pallas_loop_type="pipeline",
            )

    def test_flattened_root_tile_with_explicit_block_sizes(self) -> None:
        """``flatten_loops`` for a root tile with explicit block sizes.

        With one size explicit the flattened tile stepped through its dim a
        block at a time and wrote a block at each step.  With a size that
        Pallas does not tile a dim with (the second dim of a 64 x 32 tensor
        in blocks of 16), its index code asks the tile for its offset along
        that dim, which a flattened loop does not have: the config is
        refused, where code generation ended in an internal error.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def one_explicit(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(out.size(), block_size=[8, None]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def both_explicit(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(out.size(), block_size=[8, 16]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def other_explicit(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(out.size(), block_size=[None, 16]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        x = torch.arange(64 * 32, device=DEVICE, dtype=torch.float32).reshape(64, 32)
        _code, result = code_and_output(
            one_explicit, (x,), block_sizes=[16], flatten_loops=[True]
        )
        torch.testing.assert_close(result, x * 2.0, rtol=0, atol=0)
        for fn, block_sizes in ((both_explicit, []), (other_explicit, [8])):
            with (
                self.subTest(fn=fn.__name__),
                self.assertRaisesRegex(
                    helion.exc.InvalidConfig,
                    "flatten_loops is not supported for this loop",
                ),
            ):
                code_and_output(fn, (x,), block_sizes=block_sizes, flatten_loops=[True])
            # Unflattened, the kernel reads 16 of the 32 elements of a row
            # from the offset ``pid * 16``, which a TPU's Mosaic cannot prove
            # a multiple of 128 (E2003): it launches in interpret mode only.
            if is_pallas_interpret():
                _code, result = code_and_output(fn, (x,), block_sizes=block_sizes)
                torch.testing.assert_close(result, x * 2.0, rtol=0, atol=0)

    def test_attention_unroll_fp32(self) -> None:
        """Test attention with unroll (for-loop) inner loop."""
        query = torch.randn(1, 4, 32, 64, dtype=torch.float32, device=DEVICE)
        key = torch.randn(1, 4, 32, 64, dtype=torch.float32, device=DEVICE)
        val = torch.randn(1, 4, 32, 64, dtype=torch.float32, device=DEVICE)
        args = (query, key, val)

        _code, result = code_and_output(
            pallas_attention,
            args,
            block_sizes=[1, 32, 32],
            pallas_loop_type="unroll",
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

        # test that we're not manually allocating and donating out tensor HBM,
        # but are instead taking over tensor returned by torch_tpu JaxCallable
        self.assertIn("torch.empty_like(q_view, device='meta')", _code)
        self.assertIn("out = _launcher(", _code)

    def test_attention_reshape_merge_scratch_size(self) -> None:
        """Reshape-merged tiled dims size loop-carried scratch by block product.

        A ``reshape([-1, d])`` that merges several tiled dims gives a leading
        size that is a *product* of block-size symbols. The scratch must resolve
        to that product (here m_block=64), not the symbol's size hint (the full
        2*2*64=262144 extent) which would over-size the buffer and crash.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def attn_merge(
            q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
        ) -> torch.Tensor:
            bq, hq, m, n = (
                q_in.size(0),
                q_in.size(1),
                q_in.size(2),
                k_in.size(2),
            )
            d = hl.specialize(q_in.size(3))
            out = torch.empty_like(q_in)
            scale = (1.0 / math.sqrt(d)) * 1.44269504
            for tb, th, tm in hl.tile([bq, hq, m]):
                qt = q_in[tb, th, tm, :].reshape([-1, d])
                m_i = hl.full([qt.size(0)], float("-inf"), dtype=torch.float32)
                l_i = hl.full([qt.size(0)], 1.0, dtype=torch.float32)
                acc = hl.zeros([qt.size(0), d], dtype=torch.float32)
                for tn in hl.tile(n):
                    kt = k_in[tb, th, tn, :].reshape([-1, d])
                    qk = hl.dot(qt * scale, kt.transpose(0, 1), out_dtype=torch.float32)
                    m_ij = torch.maximum(m_i, torch.amax(qk, -1))
                    p = torch.exp2(qk - m_ij[:, None])
                    l_i = l_i * torch.exp2(m_i - m_ij) + torch.sum(p, -1)
                    acc = acc * torch.exp2(m_i - m_ij)[:, None]
                    vt = v_in[tb, th, tn, :].reshape([-1, d])
                    acc = torch.addmm(acc, p.to(vt.dtype), vt)
                    m_i = m_ij
                out[tb, th, tm, :] = (
                    (acc / l_i[:, None]).to(out.dtype).reshape([1, 1, -1, d])
                )
            return out

        query = torch.randn(2, 2, 64, 32, dtype=torch.float32, device=DEVICE)
        key = torch.randn(2, 2, 64, 32, dtype=torch.float32, device=DEVICE)
        val = torch.randn(2, 2, 64, 32, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            attn_merge,
            (query, key, val),
            block_sizes=[1, 1, 64, 32],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn(
            "_scratch_shapes=["
            "((64,), 'jnp.float32', 'vmem'), "
            "((64,), 'jnp.float32', 'vmem'), "
            "((64, 32), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_hl_zeros_outer_arithmetic_emit_pipeline(self) -> None:
        """``hl.zeros`` results must support arithmetic at outer (non-inner-loop) scope.

        Regression test: ``acc = hl.zeros(...); acc += x`` written before an
        inner emit_pipeline / fori_loop must work.  Previously, the Pallas
        codegen for hl.zeros returned a bare VMEM scratch ref, so the outer
        ``acc + x`` emitted ``scratch + x`` and JAX raised
        ``'AbstractRef' object has no attribute '_add'`` at trace time.
        Inner-loop bodies dodged the issue via ``_remap_args_to_scratch``;
        outer scope had no equivalent remap.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, n], dtype=torch.float32)
                # Outer-scope arithmetic on the hl.zeros result with a
                # scalar.  Previously, this emitted ``scratch + 1.0`` and
                # JAX raised the AbstractRef ``_add`` error.
                acc += 1.0
                # Inner emit_pipeline forces the previously-buggy scratch
                # path inside ``hl.zeros`` codegen.
                for tile_k in hl.tile(n):
                    acc += x[tile_m, tile_k].to(torch.float32).sum(dim=-1, keepdim=True)
                out[tile_m, :] = acc.to(x.dtype)
            return out

        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            kernel,
            (x,),
            block_sizes=[32, 128],
            pallas_loop_type="emit_pipeline",
        )
        ref = 1.0 + x.sum(dim=-1, keepdim=True).expand(-1, 128)
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    def test_attention_emit_pipeline_correctness(self) -> None:
        """Test emit_pipeline attention with loop-carried state and pre-broadcast."""
        query = torch.randn(2, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        key = torch.randn(2, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        val = torch.randn(2, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            pallas_attention,
            (query, key, val),
            block_sizes=[4, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        # m_i and l_i last dim 128 is the pre-broadcast trailing dim;
        # acc last dim 128 is head_dim (unchanged)
        self.assertIn(
            "_scratch_shapes=["
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 128), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_attention_emit_pipeline_correctness_head_dim_64(self) -> None:
        """Pre-broadcast state can feed consumers narrower than 128 lanes."""
        query = torch.randn(2, 2, 128, 64, dtype=torch.bfloat16, device=DEVICE)
        key = torch.randn(2, 2, 128, 64, dtype=torch.bfloat16, device=DEVICE)
        value = torch.randn(2, 2, 128, 64, dtype=torch.bfloat16, device=DEVICE)
        _, result = code_and_output(
            pallas_attention,
            (query, key, value),
            block_sizes=[4, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), value.float().cpu()
        ).to(dtype=query.dtype, device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_attention_grouped_emit_pipeline_correctness(self) -> None:
        """One DMA stage may contain several consecutive compute tiles."""
        query = torch.randn(1, 1, 128, 128, dtype=torch.float32, device=DEVICE)
        key = torch.randn(1, 1, 512, 128, dtype=torch.float32, device=DEVICE)
        val = torch.randn(1, 1, 512, 128, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(
            pallas_attention,
            (query, key, val),
            block_sizes=[1, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
            pallas_emit_pipeline_group_size=4,
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_grouped_emit_pipeline_output_correctness(self) -> None:
        """Grouped stages slice pipelined output buffers by compute tile."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            rows, columns = x.size()
            out = torch.empty_like(x)
            for tile_rows in hl.tile(rows):
                for tile_columns in hl.tile(columns):
                    out[tile_rows, tile_columns] = x[tile_rows, tile_columns] * 2.0
            return out

        x = torch.randn(128, 512, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(
            kernel,
            (x,),
            block_sizes=[128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_emit_pipeline_group_size=4,
        )
        torch.testing.assert_close(result, x * 2.0)

    @skipIfPallasInterpret(
        "a nonzero pipeline start uses pl.BoundedSlice, whose size is traced "
        "by the HLO interpreter"
    )
    def test_grouped_emit_pipeline_static_offset_correctness(self) -> None:
        """Grouped stages advance by a full DMA window from a nonzero start."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([1, x.size(1), x.size(2)], device=x.device)
            for owner in hl.grid(1):
                acc = hl.zeros([x.size(1), x.size(2)], dtype=torch.float32)
                for rows in hl.tile(128, x.size(0)):
                    acc = acc + x[rows, :, :].sum(dim=0)
                out[owner, :, :] = acc
            return out

        x = torch.ones(1152, 8, 128, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(
            kernel,
            (x,),
            block_sizes=[128],
            pallas_loop_type="emit_pipeline",
            pallas_emit_pipeline_group_size=4,
        )
        torch.testing.assert_close(result, x[128:].sum(dim=0, keepdim=True))

    def test_attention_low_level_scheduler_correctness(self) -> None:
        """The optional TPU low-level scheduler preserves numerical results."""
        query = torch.randn(1, 1, 128, 128, dtype=torch.float32, device=DEVICE)
        key = torch.randn(1, 1, 256, 128, dtype=torch.float32, device=DEVICE)
        val = torch.randn(1, 1, 256, 128, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(
            pallas_attention,
            (query, key, val),
            block_sizes=[1, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
            pallas_use_low_level_scheduler=True,
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_attention_static_unroll_scheduler_options(self) -> None:
        """Pallas scheduling options also preserve static-unroll results."""
        generator = torch.Generator().manual_seed(0)
        query_cpu = torch.randn(
            1, 1, 128, 128, dtype=torch.bfloat16, generator=generator
        )
        key_cpu = torch.randn(1, 1, 256, 128, dtype=torch.bfloat16, generator=generator)
        val_cpu = torch.randn(1, 1, 256, 128, dtype=torch.bfloat16, generator=generator)
        query = query_cpu.to(DEVICE)
        key = key_cpu.to(DEVICE)
        val = val_cpu.to(DEVICE)
        _, result = code_and_output(
            pallas_attention,
            (query, key, val),
            block_sizes=[1, 128, 128],
            pallas_loop_type="unroll",
            pallas_pre_broadcast=False,
            pallas_use_low_level_scheduler=True,
            pallas_fold_dot_lhs_cast=True,
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            query_cpu.float(), key_cpu.float(), val_cpu.float()
        ).to(device=DEVICE, dtype=query.dtype)
        torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=1e-2, atol=1e-2)

    def test_attention_folded_dot_lhs_cast_correctness(self) -> None:
        """Folding an f32-to-bf16 dot cast preserves attention results."""
        query = torch.randn(1, 1, 128, 128, dtype=torch.bfloat16, device=DEVICE)
        key = torch.randn(1, 1, 256, 128, dtype=torch.bfloat16, device=DEVICE)
        val = torch.randn(1, 1, 256, 128, dtype=torch.bfloat16, device=DEVICE)
        args = (query, key, val)
        common_config = {
            "block_sizes": [1, 128, 128],
            "pallas_loop_type": "emit_pipeline",
            "pallas_pre_broadcast": True,
            "pallas_use_low_level_scheduler": True,
        }
        bound = pallas_attention.bind(args)
        field = bound.config_spec._flat_fields()["pallas_fold_dot_lhs_cast"]
        self.assertIsInstance(field, BooleanFragment)
        assert isinstance(field, BooleanFragment)
        self.assertEqual(field.search_values(), [False, True])
        pointwise = torch.randn(128, 128, dtype=torch.bfloat16, device=DEVICE)
        pointwise_fields = pallas_inner_loop_add.bind(
            (pointwise, pointwise)
        ).config_spec._flat_fields()
        self.assertNotIn("pallas_fold_dot_lhs_cast", pointwise_fields)
        _, expected = code_and_output(pallas_attention, args, **common_config)
        _, result = code_and_output(
            pallas_attention,
            args,
            **common_config,
            pallas_fold_dot_lhs_cast=True,
        )
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=2e-3)

    def test_attention_fori_loop_correctness(self) -> None:
        """Fori attention buffers K/V while loop-invariant Q remains unchanged."""
        query = torch.randn(2, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        key = torch.randn(2, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        val = torch.randn(2, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        args = (query, key, val)
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        code, result = code_and_output(
            pallas_attention,
            args,
            block_sizes=[4, 128, 128],
            pallas_loop_type="fori_loop",
            pallas_pre_broadcast=True,
            pallas_load_buffer_count=[2, 2, 2],
        )
        self.assertIn("jax.lax.fori_loop", code)
        self.assertIn("pltpu.make_async_copy", code)
        self.assertIn("def _prime_fori_loads", code)
        # The first three entries are pre-broadcast loop-carried state. K and V
        # then receive two VMEM stages and two semaphore slots each.
        self.assertIn(
            "_scratch_shapes=["
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 4, 128, 128), 'jnp.float32', 'vmem'), "
            "((2,), None, 'dma_semaphore'), "
            "((2, 4, 128, 128), 'jnp.float32', 'vmem'), "
            "((2,), None, 'dma_semaphore')]",
            code,
        )
        self.assertIn("_hbm_arg_indices=[1, 2]", code)
        self.assertNotIn("q_view_buf", code)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_attention_emit_pipeline_correctness_head_dim_256(self) -> None:
        """Test emit_pipeline attention pre-broadcast with head_dim > PRE_BROADCAST_SIZE."""
        query = torch.randn(2, 2, 128, 256, dtype=torch.float32, device=DEVICE)
        key = torch.randn(2, 2, 128, 256, dtype=torch.float32, device=DEVICE)
        val = torch.randn(2, 2, 128, 256, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            pallas_attention,
            (query, key, val),
            block_sizes=[4, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        # m_i and l_i scratches get pre-broadcast trailing dim 128;
        # acc scratch keeps head_dim=256
        self.assertIn(
            "_scratch_shapes=["
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 256), 'jnp.float32', 'vmem')]",
            code,
        )
        self.assertIn("jnp.tile(", code)
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_attention_fori_loop_correctness_head_dim_256(self) -> None:
        """Test fori_loop attention pre-broadcast with head_dim > PRE_BROADCAST_SIZE."""
        query = torch.randn(2, 2, 128, 256, dtype=torch.float32, device=DEVICE)
        key = torch.randn(2, 2, 128, 256, dtype=torch.float32, device=DEVICE)
        val = torch.randn(2, 2, 128, 256, dtype=torch.float32, device=DEVICE)
        args = (query, key, val)
        code, result = code_and_output(
            pallas_attention,
            args,
            block_sizes=[4, 128, 128],
            pallas_loop_type="fori_loop",
            pallas_pre_broadcast=True,
        )
        self.assertIn("jax.lax.fori_loop", code)
        # m_i and l_i scratches get pre-broadcast trailing dim 128;
        # acc scratch keeps head_dim=256; extra entries are DMA buffers/semaphores
        self.assertIn(
            "_scratch_shapes=["
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 128), 'jnp.float32', 'vmem'), "
            "((4, 128, 256), 'jnp.float32', 'vmem'), "
            "((4, 128, 256), 'jnp.float32', 'vmem'), "
            "((), None, 'dma_semaphore'), "
            "((4, 128, 256), 'jnp.float32', 'vmem'), "
            "((), None, 'dma_semaphore')]",
            code,
        )
        self.assertIn("jnp.tile(", code)
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_indirect_consumer(self) -> None:
        """Pre-broadcast tile must propagate through indirect consumers.

        When a pre-broadcast node (2D, trailing dim 128) feeds an intermediate
        op (e.g. running + 1.0, rsqrt) before reaching a wider-dim consumer
        (e.g. acc * scale where acc has head_dim=256), the tile-insertion pass
        must tile the intermediate result, not just direct pre-broadcast nodes.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def outer_chain_scale(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = hl.specialize(b.size(-1))
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                running = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    running = running + torch.sum(chunk, -1)
                    acc = acc + running[:, :, None]
                scale = torch.rsqrt(running[:, :, None] + 1.0)
                out[tile_b, tile_m, :] = (acc * scale).to(out.dtype)
            return out

        def ref_outer_chain_scale(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            # With k=128 and block_k=128, there's 1 tile iteration:
            # running = sum(a, dim=-1), acc = running[:,:,None] (broadcast to 256)
            running = a.sum(-1)
            acc = running[:, :, None].expand(-1, -1, b.shape[-1]).clone()
            scale = torch.rsqrt(running[:, :, None] + 1.0)
            return (acc * scale).to(a.dtype)

        a = torch.rand(4, 64, 128, dtype=torch.float32, device=DEVICE)
        b = torch.rand(4, 64, 256, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            outer_chain_scale,
            (a, b),
            block_sizes=[4, 64, 128],
            pallas_loop_type="fori_loop",
            pallas_pre_broadcast=True,
        )
        ref = ref_outer_chain_scale(a, b)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_attention_emit_pipeline_non_divisible(self) -> None:
        """Test emit_pipeline with seq_kv not divisible by block_k.

        Uses _explicit_indices to pass iteration index into body for
        proper mask computation on partial tiles.  Pre-broadcast still
        applies since block_k=256 is a multiple of 128.
        """
        # seq=384, block_k=256 -> 2 tiles, last is partial (128/256)
        query = torch.randn(1, 2, 128, 128, dtype=torch.float32, device=DEVICE)
        key = torch.randn(1, 2, 384, 128, dtype=torch.float32, device=DEVICE)
        val = torch.randn(1, 2, 384, 128, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            pallas_attention,
            (query, key, val),
            block_sizes=[2, 128, 256],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertIn("_explicit_indices=True", code)
        # m_i and l_i last dim 128 is the pre-broadcast trailing dim;
        # acc last dim 128 is head_dim (unchanged)
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            query.float().cpu(), key.float().cpu(), val.float().cpu()
        ).to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_symnode_index_in_emit_pipeline_body(self) -> None:
        """A SymInt expression derived from an outer tile index
        (e.g. ``tile_h.begin // 2``, as in GQA's
        ``h_idx // num_groups``) must be usable as an index inside an
        inner ``hl.tile`` loop on the Pallas backend.
        """

        @helion.kernel(static_shapes=True)
        def k(x: torch.Tensor) -> torch.Tensor:
            H, N = x.size()
            out = torch.empty_like(x)
            for tile_h in hl.tile(H, block_size=1):
                h_kv = tile_h.begin // 2
                for tile_n in hl.tile(N):
                    out[tile_h.begin, tile_n] = x[h_kv, tile_n]
            return out

        x = torch.randn(4, 8, dtype=torch.float32, device=DEVICE)
        code_and_output(k, (x,))

    def test_tile_index_broadcast_mask(self) -> None:
        """Two 1D ``tile.index`` tensors must broadcast into a 2D mask via
        ``[:, None]`` / ``[None, :]`` indexing — the natural PyTorch idiom
        for causal / sliding-window mask construction.
        """

        @helion.kernel(static_shapes=True)
        def k(x: torch.Tensor) -> torch.Tensor:
            M, N = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(M):
                for tile_n in hl.tile(N):
                    mask = tile_m.index[:, None] >= tile_n.index[None, :]
                    out[tile_m, tile_n] = torch.where(
                        mask, x[tile_m, tile_n], torch.zeros_like(x[tile_m, tile_n])
                    )
            return out

        x = torch.randn(8, 8, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(k, (x,))
        idx = torch.arange(8, device=DEVICE)
        ref = torch.where(idx[:, None] >= idx[None, :], x, torch.zeros_like(x))
        torch.testing.assert_close(result, ref)

    def test_emit_pipeline_loop_order(self) -> None:
        """Test emit_pipeline with loop_order reordering.

        Without the fix, program_id mapping uses logical grid_block_ids
        order instead of pid_info order (which reflects loop_order),
        producing wrong results.
        """
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(1, 256, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(
            pallas_matmul_broadcast_bias,
            (x, y, bias),
            block_sizes=[16, 128, 64],
            loop_orders=[[1, 0]],
            pallas_loop_type="emit_pipeline",
        )
        expected = (x.float() @ y.float() + bias.float()).to(torch.bfloat16)
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

    def test_reduce_non_pow2(self) -> None:
        """Reduction over non-power-of-2 dim should use exact size, not rounded."""
        x = torch.randn(128, 1000, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_reduce_non_pow2, (x,), block_size=128)
        expected = torch.nn.functional.softmax(x, dim=-1)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_scalar_access_1D_constexpr(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            (n,) = x.size()
            out = torch.zeros_like(x)
            for _ in hl.tile(n, block_size=4):
                out[0] = x[0]
                out[1] = x[1]
                out[2] = x[2]
                out[3] = x[3]
            return out

        x = torch.tensor([1, 2, 3, 4], device=DEVICE, dtype=torch.float32)
        result = fn(x)
        torch.testing.assert_close(result, x)

    @skipIfPallasInterpret("SMEM preload copy is too expensive in JAX interpret mode")
    def test_scalar_access_2D_constexpr(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            n, m = x.size()
            out = torch.zeros_like(x)
            for _ in hl.tile([n, m], block_size=[128, 128]):
                out[42, 79] = x[42, 79]
            return out

        x = torch.ones((128, 128), device=DEVICE, dtype=torch.float32)
        result = fn(x)
        expected = torch.zeros((128, 128), device=DEVICE, dtype=torch.float32)
        expected[42, 79] = x[42, 79]
        torch.testing.assert_close(result, expected)

    def test_scalar_index_transpose(self) -> None:
        """Scalar .begin index should collapse the dimension.

        When .begin is used as a scalar subscript, the indexed
        dimension should be eliminated from the result so that
        .T produces a correct 2D permutation.
        """

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[32, 32, 1]),
        )
        def scalar_index_transpose(x: torch.Tensor) -> torch.Tensor:
            B, M, N = x.shape
            out = torch.empty([B, N, M], dtype=x.dtype, device=x.device)
            for tile_m, tile_n, tile_b in hl.tile([M, N, B]):
                # tile_b has block_size=1, so .begin is used as a scalar index
                out[tile_b.begin, tile_n, tile_m] = x[tile_b.begin, tile_m, tile_n].T
            return out

        x = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(scalar_index_transpose, (x,))
        expected = x.permute(0, 2, 1)
        torch.testing.assert_close(result, expected)

    def test_tile_index_with_symbolic_offset(self) -> None:
        """tile.index + tile.begin * constant should codegen valid variable names.

        The offset in TileIndexWithOffsetPattern can be a sympy expression
        (e.g. tile_chunk.begin * chunk_size). The codegen must use literal_expr()
        to translate sympy symbols to their codegen variable names, otherwise
        the generated code contains undefined variables like 'u8'.

        Pattern from mamba2_chunk_state: iterates over chunks of rows, and
        within each chunk uses tile_k.index + tile_chunk.begin * chunk_size
        to compute the global row index.
        """
        # 4 chunks of 64 rows, 128 columns
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_chunked_add, (x,), block_sizes=[128])
        expected = x + 1.0
        torch.testing.assert_close(result, expected)
        # tile_k.index + offset uses TileIndexWithOffsetPattern — the
        # pl.multiple_of hint should NOT be applied to offset expressions
        self.assertNotIn("pl.multiple_of(", code)

    def test_tile_index_with_symbolic_offset_emit_pipeline(self) -> None:
        """Same kernel under pallas_loop_type='emit_pipeline'.

        emit_pipeline must emit offset_<bid>/indices_<bid> in the body
        prologue so kernel code that references tile.index sees defined
        symbols.  Without the prologue emission, the body raises
        ``NameError: name 'indices_2' is not defined`` at trace time.
        """
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            pallas_chunked_add,
            (x,),
            block_sizes=[128],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(result, x + 1.0)

    def test_tile_index_with_symbolic_offset_fori_loop(self) -> None:
        """Same kernel under pallas_loop_type='fori_loop'.

        fori_loop has the same prologue gap as emit_pipeline: without
        unconditional offset_<bid>/indices_<bid> emission, kernels that
        reference tile.index inside a divisible inner loop raise
        ``NameError: name 'indices_2' is not defined`` at trace time.
        """
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_chunked_add,
            (x,),
            block_sizes=[128],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2],
        )
        self.assertIn("def _prime_fori_loads", code)
        self.assertIn("((2, 256, 128), 'jnp.float32', 'vmem')", code)
        self.assertIn("((2,), None, 'dma_semaphore')", code)
        torch.testing.assert_close(result, x + 1.0)

    def test_mixed_scalar_and_slice_access(self) -> None:
        """Tensor accessed both as scalar and slice should not be placed in SMEM.

        When a tensor has one access that is all-scalar (e.g. x[i, j, k])
        and another that uses a slice (e.g. x[i, j, tile]), placing it in
        SMEM causes 'Can only load scalars from SMEM' at runtime. The tensor
        must stay in VMEM to support both access patterns.
        """

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
        )
        def mixed_access(x: torch.Tensor) -> torch.Tensor:
            B, N = x.shape
            out = torch.empty_like(x)
            for tile_b, tile_n in hl.tile([B, N], block_size=[1, None]):
                # scalar access: x[tile_b.begin, N-1]
                last_val = x[tile_b.begin, N - 1]
                # slice access: x[tile_b.begin, tile_n]
                out[tile_b.begin, tile_n] = x[tile_b.begin, tile_n] + last_val
            return out

        x = torch.randn(4, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(mixed_access, (x,), block_sizes=[128])
        # x has mixed access (scalar + slice), so it must stay in VMEM
        self.assertNotIn("_smem_arg_indices", code)
        expected = x + x[:, -1:]
        torch.testing.assert_close(result, expected)

    @skipIfPallasInterpret("slicing error in JAX interpret mode")
    def test_scalar_row_ragged_col_store(self) -> None:
        """A store with a scalar row index and a ragged-tile column on the
        same tensor must not misalign the value slice with the tensor's dims.

        ``sliced_value_for_store`` clamp-slices a ``TilePattern`` dim whose
        last tile is narrower than ``block_size`` (here ``m=20`` -> a
        remainder tile of 108 against ``block_size=128``). The literal ``0`` row
        index is a scalar (``ArbitraryIndexPattern``): it consumes a tensor
        dim but is squeezed out of the *value*'s shape, so it must not get a
        slice entry of its own -- otherwise the clamp slice is built against
        the wrong dimension of the (lower-rank) value and Pallas rejects it
        with "Too many indices".
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def scalar_row_ragged_col_store(x: torch.Tensor) -> torch.Tensor:
            _n, m = x.shape
            out = torch.zeros_like(x)
            for tile_m in hl.tile(m):
                out[0, tile_m] = x[0, tile_m] * 2.0
            return out

        x = torch.randn(1, 20, device=DEVICE)
        _, result = code_and_output(
            scalar_row_ragged_col_store, (x,), block_sizes=[128]
        )
        torch.testing.assert_close(result, x * 2.0)

    @xfailIfPallasTpu(
        "Mixed scalar write + slice needs tensor duplication into SMEM and VMEM"
    )
    def test_mixed_scalar_write_and_slice_access(self) -> None:
        """Tensor with both scalar write and slice access is unsupported.

        SMEM only supports scalar access; VMEM doesn't support scalar writes.
        A tensor that needs both would require duplication into SMEM (for the
        scalar write) and VMEM (for the slice access), which is not yet
        implemented.
        """

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
        )
        def mixed_write(x: torch.Tensor) -> torch.Tensor:
            B, N = x.shape
            out = torch.empty_like(x)
            for tile_b, tile_n in hl.tile([B, N], block_size=[1, None]):
                # slice read
                out[tile_b.begin, tile_n] = x[tile_b.begin, tile_n]
                # scalar write to same tensor
                out[tile_b.begin, N - 1] = x[tile_b.begin, 0]
            return out

        x = torch.randn(4, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(mixed_write, (x,), block_sizes=[128])
        expected = x.clone()
        expected[:, -1] = x[:, 0]
        torch.testing.assert_close(result, expected)

    def test_scalar_access_hl_grid(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            (n,) = x.size()
            out = torch.zeros_like(x)
            for i in hl.grid(n):
                out[i] = x[i] + 0.5
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        result = fn(x)
        expected = x + 0.5
        torch.testing.assert_close(result, expected)

    def test_scalar_access_hl_grid_inplace(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            for i in hl.grid(x.size(0)):
                x[i] = x[i] + 1
            return x

        x = torch.arange(128, device=DEVICE, dtype=torch.float32)
        expected = x + 1
        result = fn(x)
        torch.testing.assert_close(result, expected)

    def test_scalar_access_hl_grid_offset(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            (n,) = x.size()
            out = torch.empty(n // 2, device=DEVICE, dtype=torch.float32)
            for i in hl.grid(n // 2):
                out[i] = x[i + n // 2] + 0.5
            return out

        x = torch.randn(256, device=DEVICE, dtype=torch.float32)
        result = fn(x)
        expected = x[x.shape[0] // 2 :] + 0.5
        torch.testing.assert_close(result, expected)

    @skipIfPallasInterpret(
        "2D SMEM preload copy is too expensive in JAX interpret mode"
    )
    def test_scalar_access_hl_grid_2d(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            (n, m) = x.size()
            out = torch.zeros_like(x)
            for i, j in hl.grid([n, m]):
                out[i, j] = x[i, j] + 0.5
            return out

        x = torch.randn((128, 128), device=DEVICE, dtype=torch.float32)
        expected = x + 0.5

        _, result = code_and_output(fn, (x,), loop_order=[0, 1])
        torch.testing.assert_close(result, expected)

        _, result = code_and_output(fn, (x,), loop_order=[1, 0])
        torch.testing.assert_close(result, expected)

    @skipIfPallasInterpret(
        "2D SMEM preload copy is too expensive in JAX interpret mode"
    )
    def test_scalar_access_hl_grid_2d_nested(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            (n, m) = x.size()
            out = torch.zeros_like(x)
            for i in hl.grid(n):
                for j in hl.grid(m):
                    out[i, j] = x[i, j] + 0.5
            return out

        x = torch.randn((128, 128), device=DEVICE, dtype=torch.float32)
        result = fn(x)
        expected = x + 0.5
        torch.testing.assert_close(result, expected)

    def test_tensor_access_tile_index_offset(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            (n,) = x.size()
            out = torch.zeros(n, device=DEVICE, dtype=torch.float32)
            for tile in hl.tile(n // 2):
                out[tile] = x[tile]
                out[tile.index + n // 2] = y[tile.index + n // 2]
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)
        result = fn(x, y)
        torch.testing.assert_close(result, torch.concat((x[:64], y[64:])))

    def test_tensor_access_tile_index_offset_2d(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            (n, m) = x.size()
            out = torch.zeros(x.size(), device=DEVICE, dtype=torch.float32)
            for tile1, tile2 in hl.tile([n // 2, m // 2]):
                out[tile1, tile2] = x[tile1, tile2]
                out[tile1.index + n // 2, tile2] = y[tile1.index + n // 2, tile2]
                out[tile1, tile2 + m // 2] = x[tile1, tile2 + m // 2]
                out[tile1.index + n // 2, tile2 + m // 2] = y[
                    tile1.index + n // 2, tile2 + m // 2
                ]
            return out

        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(fn, (x, y), block_size=[128, 128])
        torch.testing.assert_close(result, torch.concat((x[:64, :], y[64:, :])))

    def test_tensor_access_tile_id(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(x.shape[0] // 2, device=DEVICE, dtype=torch.float32)
            for t in hl.tile(x.shape[0], block_size=2):
                out[t.id] = x[t.id]
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        result = fn(x)
        torch.testing.assert_close(result, x[: x.shape[0] // 2])

    def test_tensor_access_tile_begin_end(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True, config=helion.Config())
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(x.shape[0], device=DEVICE, dtype=torch.float32)
            for t in hl.tile(x.shape[0], block_size=2):
                out[t.begin] = x[t.id]
                out[t.end - 1] = x[t.id]
            return out

        x = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=DEVICE, dtype=torch.float32)
        result = fn(x)
        expected = torch.tensor(
            [0, 0, 1, 1, 2, 2, 3, 3], device=DEVICE, dtype=torch.float32
        )
        torch.testing.assert_close(result, expected)

    def test_output_only_not_inplace(self) -> None:
        """Output-only tensors should not appear in _inplace_indices.

        When _output_indices has more entries than _inplace_indices, the
        extra outputs are excluded from pallas_call inputs and
        input_output_aliases, eliminating the OpSplitMode::kSplitBoth
        graph split in torch_tpu.
        """
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(pallas_relu, (x,), block_sizes=[1024])
        torch.testing.assert_close(result, torch.relu(x))
        # out is in _output_indices but not _inplace_indices, so it's
        # excluded from pallas_call inputs (no donation, no graph split).
        self.assertIn("_output_indices=[1]", code)
        self.assertIn("_inplace_indices=[]", code)
        # Output-only allocation retargeted to device='meta' (no real HBM).
        self.assertIn("device='meta'", code)
        # Launcher return captured into output variable.
        self.assertIn("out = _launcher(", code)

    def test_output_first_scalar_device_uses_input(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def stride_from_container(values):
            out = torch.empty_like(values[0])
            for row, column in hl.tile(out.shape):
                out[row, column] = values[0][row, column] + values[0].stride(0)
            return out

        x = torch.arange(12, device=DEVICE, dtype=torch.float32).reshape(3, 4)
        code, result = code_and_output(
            stride_from_container, ([x],), block_sizes=[4, 4]
        )
        torch.testing.assert_close(result, x + x.stride(0))
        self.assertIn("_output_indices=[0]", code)
        self.assertIn("device='meta'", code)
        self.assertIn("device=values[0].device", code)

    @parametrize("size", [8, 5])
    def test_scalar_store_broadcast(self, size: int) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def filled_output(value: float, size: hl.constexpr, device: torch.device):
            out = torch.empty((size,), device=device)
            for tile in hl.tile(out.shape):
                out[tile] = value
            return out

        _, result = code_and_output(
            filled_output, (2.5, size, torch.device(DEVICE)), block_sizes=[8]
        )
        torch.testing.assert_close(result, torch.full((size,), 2.5, device=DEVICE))

    def test_singleton_store_broadcast(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def repeat_rows(x: torch.Tensor):
            out = torch.empty((3, x.numel()), device=x.device, dtype=x.dtype)
            for rows, columns in hl.tile(out.shape):
                out[rows, columns] = x[None, columns]
            return out

        x = torch.arange(8, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(repeat_rows, (x,), block_sizes=[4, 8])
        torch.testing.assert_close(result, x.expand(3, 8))

    def test_output_only_scalar_device_uses_backend_default(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def filled_output(value: float, device: torch.device):
            out = torch.empty((8,), device=device)
            for tile in hl.tile(out.numel()):
                out[tile] = hl.full((tile,), value)
            return out

        code, result = code_and_output(
            filled_output, (2.5, torch.device(DEVICE)), block_sizes=[8]
        )
        torch.testing.assert_close(result, torch.full((8,), 2.5, device=DEVICE))
        self.assertIn("_output_indices=[0]", code)
        self.assertIn("device='meta'", code)
        self.assertNotIn("device=out.device", code)

    def test_new_empty_output_only(self) -> None:
        """new_empty allocations should also be recognized as output-only."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def new_empty_relu(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty(x.shape)
            for tile in hl.tile(out.size()):
                out[tile] = torch.relu(x[tile])
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(new_empty_relu, (x,), block_sizes=[1024])
        torch.testing.assert_close(result, torch.relu(x))
        self.assertIn("_inplace_indices=[]", code)
        self.assertIn("device='meta'", code)
        self.assertIn("out = _launcher(", code)

    def test_mixed_inplace_and_output_only(self) -> None:
        """Kernel with both an inplace-mutated input and an output-only tensor.

        Verifies that _inplace_indices contains only the inplace-mutated
        input (index 0), not the output-only tensor.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def inplace_and_output(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + 1.0
                out[tile] = x[tile] * 2.0
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        expected_out = (x + 1.0) * 2.0
        code, result = code_and_output(inplace_and_output, (x,), block_sizes=[1024])
        torch.testing.assert_close(result, expected_out)
        # 2 outputs (x and out), but only x is aliased (inplace).
        # out is excluded from pallas_call inputs.
        self.assertIn("_output_indices=[0, 1]", code)
        self.assertIn("_inplace_indices=[0]", code)
        self.assertIn("device='meta'", code)
        self.assertIn("out = _launcher(", code)

    def test_empty_like_read_stays_inplace(self) -> None:
        """An empty_like output that is also read should stay in _inplace_indices."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def read_write_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile]
                out[tile] = out[tile] + 1.0
            return out

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(read_write_kernel, (x,), block_sizes=[1024])
        torch.testing.assert_close(result, x + 1.0)
        # out is read after write, so it must be in _inplace_indices
        self.assertIn("_inplace_indices=[1]", code)
        # Not output-only, so no device='meta' retargeting.
        self.assertNotIn("device='meta'", code)

    def test_int64_tensor_raises(self) -> None:
        """Passing int64 tensors to a Pallas kernel should raise TypeError."""
        x = torch.arange(256, device=DEVICE, dtype=torch.int64)
        y = torch.arange(256, device=DEVICE, dtype=torch.int64)
        with self.assertRaises(TypeError, msg="does not support"):
            code_and_output(add_kernel, (x, y), block_size=128)

    def test_multiple_output_only(self) -> None:
        """Kernel returning two output-only tensors."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def two_outputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out1 = torch.empty_like(x)
            out2 = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out1[tile] = x[tile] + 1.0
                out2[tile] = x[tile] * 2.0
            return out1, out2

        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        code, (result1, result2) = code_and_output(
            two_outputs, (x,), block_sizes=[1024]
        )
        torch.testing.assert_close(result1, x + 1.0)
        torch.testing.assert_close(result2, x * 2.0)
        # Both outputs are output-only: 2 outputs, 0 aliases
        self.assertIn("_output_indices=[1, 2]", code)
        self.assertIn("_inplace_indices=[]", code)
        self.assertIn("device='meta'", code)
        self.assertIn("out1, out2 = _launcher(", code)

    def test_fori_loop_multidim(self) -> None:
        """Test fori_loop with a 2D inner loop (nested iteration)."""
        args = (
            torch.randn(4, 64, 128, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 64, 128, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_add_3d,
            args,
            block_sizes=[1, 8, 128],
            pallas_loop_type="fori_loop",
        )
        self.assertGreaterEqual(code.count("jax.lax.fori_loop"), 2)
        torch.testing.assert_close(result, args[0] + args[1])

    def test_unroll_loop_multidim_non_divisible(self) -> None:
        """Unroll loop with 2D inner loop where both dims are non-divisible.

        Regression test: when an output tensor is padded on multiple dims,
        _pallas_apply_ds_padding must save the original tensor reference
        only once (on the first dim), not overwrite it with the partially-
        padded tensor on subsequent dims.
        """
        args = (
            torch.randn(4, 70, 130, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 70, 130, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_add_3d,
            args,
            block_sizes=[1, 8, 128],
            pallas_loop_type="unroll",
        )
        torch.testing.assert_close(result, args[0] + args[1])

    @parametrize("loop_type", ("fori_loop", "emit_pipeline"))
    def test_inner_loop_scalar_carry(self, loop_type: str) -> None:
        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[8], h=0.25, pallas_loop_type=loop_type),
        )
        def loop(x, s: float):
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for t in hl.tile(x.size(0)):
                h = hl.register_tunable("h", EnumFragment((0.25, 0.5)))
                a = s * 1.0
                total = x[t]
                for i in hl.grid(2):
                    out[i, t] = x[t] * ((a + h) - h)
                    total = total + x[t] * a
                    a = a + h
                out[2, t] = total + a
            return out

        x = torch.ones(8, dtype=torch.float32, device=DEVICE)
        torch.testing.assert_close(
            loop(x, 1.5), torch.stack((x * 1.5, x * 1.75, x * 6.25))
        )

    def test_fori_loop_multidim_partial_tile(self) -> None:
        """A nested partial tile primes the inner axis inside the outer loop."""
        args = (
            torch.randn(4, 70, 130, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 70, 130, device=DEVICE, dtype=torch.float32),
        )
        code, result = code_and_output(
            pallas_add_3d,
            args,
            block_sizes=[1, 8, 128],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 1],
        )
        torch.testing.assert_close(result, args[0] + args[1])

        module = ast.parse(code)
        outer_body = next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.FunctionDef)
            and node.name.startswith("_fori_body_0")
            and any(
                isinstance(statement, ast.FunctionDef)
                and statement.name.startswith("_fori_body_1")
                for statement in node.body
            )
        )
        statements = [ast.unparse(statement) for statement in outer_body.body]
        inner_body = next(
            i for i, text in enumerate(statements) if "_fori_body_1" in text
        )
        num_iterations = next(
            i for i, text in enumerate(statements) if text.startswith("_num_iterations")
        )
        prime = next(
            i for i, text in enumerate(statements) if "def _prime_fori_loads" in text
        )
        inner_call = next(
            i
            for i, text in enumerate(statements)
            if text.startswith("jax.lax.fori_loop")
        )
        self.assertLess(inner_body, num_iterations)
        self.assertLess(num_iterations, prime)
        self.assertLess(prime, inner_call)
        self.assertIn("_j0", statements[prime])

    def test_fori_loop_unaligned_inner_block_correctness(self) -> None:
        """fori_loop remains correct for rows narrower than DMA alignment."""
        args = (
            torch.randn(64, 16, device=DEVICE, dtype=torch.float32),
            torch.randn(64, 16, device=DEVICE, dtype=torch.float32),
        )
        _, result = code_and_output(
            pallas_inner_loop_add,
            args,
            block_sizes=[8, 16],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 1],
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_fori_loop_multidim_unaligned_correctness(self) -> None:
        """Nested fori_loop remains correct for 64-byte rows."""
        args = (
            torch.randn(4, 32, 16, device=DEVICE, dtype=torch.float32),
            torch.randn(4, 32, 16, device=DEVICE, dtype=torch.float32),
        )
        _, result = code_and_output(
            pallas_add_3d,
            args,
            block_sizes=[1, 8, 16],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_emit_pipeline_dma_uses_byte_aligned_rows(self) -> None:
        """DMA row alignment depends on bytes rather than element count."""
        for dtype, columns in (
            (torch.bfloat16, 64),
            (torch.float32, 32),
        ):
            with self.subTest(dtype=dtype):
                args = (
                    torch.randn(64, columns, device=DEVICE, dtype=dtype),
                    torch.randn(64, columns, device=DEVICE, dtype=dtype),
                )
                _, result = code_and_output(
                    pallas_inner_loop_add,
                    args,
                    block_sizes=[8, columns],
                    pallas_loop_type="emit_pipeline",
                )
                torch.testing.assert_close(result, args[0] + args[1])

    def test_fori_loop_static_begin_leading_token_load_stays_resident(self) -> None:
        """Static-begin packed-token rows keep the existing non-DMA behavior."""
        x = torch.randn(64, 4, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_leading_token_sum,
            (x,),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        self.assertNotIn("pltpu.make_async_copy", code)
        self.assertNotIn("_hbm_arg_indices=", code)
        torch.testing.assert_close(
            result, x.sum(dim=0, keepdim=True), rtol=1e-3, atol=1e-3
        )

    def test_pallas_loop_prefixed_row_slab_streams(self) -> None:
        x = torch.randn(3, 48, 4, 128, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([0, 0, 11, 37], device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            pallas_owner_prefixed_row_slab_sum,
            (x, offsets),
            block_sizes=[8],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 1],
        )
        self.assertIn("_hbm_arg_indices=", code)
        self.assertIn("pltpu.make_async_copy(x.at", code)
        self.assertIn("def _prime_fori_loads", code)
        self.assertIn("def _prefetch_fori_loads", code)
        self.assertIn("((2, 1, 8, 4, 128), 'jnp.float32', 'vmem')", code)
        self.assertIn("((2,), None, 'dma_semaphore')", code)
        num_iterations = [
            node.value
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.startswith("_num_iterations")
        ]
        self.assertEqual(len(num_iterations), 1)
        trip_count = ast.unparse(num_iterations[0])
        self.assertIn("end", trip_count)
        self.assertIn("start", trip_count)
        self.assertIn("_BLOCK_SIZE", trip_count)
        self.assertNotIn("amax", trip_count)
        ref = torch.stack(
            [
                (
                    x[g, int(offsets[g]) : int(offsets[g + 1])].sum(dim=0)
                    if int(offsets[g + 1]) > int(offsets[g])
                    else torch.zeros_like(x[g, 0])
                )
                for g in range(3)
            ]
        )
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

        code = pallas_owner_prefixed_row_slab_sum.bind((x, offsets)).to_triton_code(
            helion.Config(block_sizes=[8], pallas_loop_type="emit_pipeline")
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn("pl.BoundedSlice", code)
        self.assertIn("pipeline_mode=pl.Buffered", code)
        self.assertIn("_hbm_arg_indices=[1]", code)
        self.assertNotIn("pltpu.make_async_copy", code)

        offsets = torch.tensor([3, 29], device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            pallas_literal_prefixed_row_slab_sum,
            (x, offsets),
            block_sizes=[8],
            pallas_loop_type="fori_loop",
        )
        self.assertIn("_hbm_arg_indices=", code)
        self.assertIn("pltpu.make_async_copy(x.at", code)
        torch.testing.assert_close(
            result,
            x[1, int(offsets[0]) : int(offsets[1])].sum(dim=0, keepdim=True),
            rtol=1e-3,
            atol=1e-3,
        )

        code = pallas_literal_prefixed_row_slab_sum.bind((x, offsets)).to_triton_code(
            helion.Config(block_sizes=[8], pallas_loop_type="emit_pipeline")
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn("pl.BlockSpec((1, pl.BoundedSlice", code)
        # Preserve the literal owner and transfer a full block. Negative
        # starts count from the 48 logical rows, before DMA padding.
        row = "start + _j * _BLOCK_SIZE_1"
        self.assertIn(
            "lambda _j: (1, pl.ds(jnp.minimum(jnp.maximum("
            f"jnp.where({row} < 0, {row} + 48, {row}), 0), 48 - 1), _BLOCK_SIZE_1)",
            code,
        )
        self.assertIn("pipeline_mode=pl.Buffered", code)
        self.assertIn("_hbm_arg_indices=[1]", code)
        self.assertNotIn("pltpu.make_async_copy", code)

    def test_tile_id_per_block_accumulator(self) -> None:
        """Writing to ``out[tile.id, :]`` stores one row per outer grid iter.

        This is the multi-block partial-reduction pattern used e.g. in
        ``rms_norm_bwd``: each outer grid iter computes a per-block
        accumulator and writes it into its own row of a ``[num_blocks, N]``
        output tensor, which the host then sums across ``dim=0``.

        Each grid iter ``i`` must land in row ``i``, so the kernel must
        correctly interpret the scalar ``tile.id`` index against a tensor
        whose outer dim has extent ``num_blocks`` (not ``M``).
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def per_block_reduction(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            m_block = hl.register_block_size(x.size(0))
            out = x.new_empty(
                [(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32
            )
            for mb_cta in hl.tile(m, block_size=m_block):
                acc = x.new_zeros([n], dtype=torch.float32)
                for mb in hl.tile(mb_cta.begin, mb_cta.end):
                    acc += x[mb, :].to(torch.float32).sum(0)
                out[mb_cta.id, :] = acc
            return out

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            per_block_reduction,
            (x,),
            block_sizes=[8, 8],
            pallas_loop_type="fori_loop",
        )
        ref = x.view(8, 8, 128).sum(1)
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    def test_full_slice_matches_non_power_of_two_factory_dim(self) -> None:
        """Non-pow2 full slices must match concrete factory-created dims."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def per_block_reduction(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            m_block = hl.register_block_size(x.size(0))
            out = x.new_empty(
                [(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32
            )
            for mb_cta in hl.tile(m, block_size=m_block):
                acc = x.new_zeros([n], dtype=torch.float32)
                for mb in hl.tile(mb_cta.begin, mb_cta.end):
                    acc += x[mb, :].to(torch.float32).sum(0)
                out[mb_cta.id, :] = acc
            return out

        x = torch.randn(64, 384, device=DEVICE, dtype=torch.float32)
        _code, result = code_and_output(
            per_block_reduction,
            (x,),
            block_sizes=[8, 8],
            pallas_loop_type="fori_loop",
        )
        ref = x.view(8, 8, 384).sum(1)
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    def test_dependent_tile_end_unroll_uses_resident_value_carry(self) -> None:
        x = torch.randn(256, 256, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_causal_prefix_sum,
            (x,),
            block_sizes=[128, 128],
            pallas_loop_type="unroll",
        )

        self.assertIn("def _dynamic_unroll_body", code)
        self.assertIn("jax.lax.fori_loop", code)
        self.assertNotIn("pltpu.make_async_copy", code)
        self.assertNotIn("dma_semaphore", code)
        self.assertNotIn("scratch_", code)
        torch.testing.assert_close(result, torch.tril(x).sum(-1))

    def test_direct_tile_end_unroll_handles_partial_outer_tile(self) -> None:
        x = torch.randn(70, 128, device=DEVICE, dtype=torch.float32)
        r = torch.randn(70, 1, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_row_scale_mul,
            (x, r),
            block_sizes=[8],
            pallas_loop_type="unroll",
        )

        self.assertIn("def _dynamic_unroll_body", code)
        self.assertNotIn("pltpu.make_async_copy", code)
        torch.testing.assert_close(result, x * r)

    def test_dynamic_unroll_rejects_ordered_carry(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def dependent_row_map(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for mb_cta in hl.tile(m, block_size=8):
                for mb in hl.tile(mb_cta.begin, mb_cta.end):
                    for nb in hl.tile(n):
                        out[mb, nb] = x[mb, nb] * 2
            return out

        x = torch.randn(16, 128, dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig, "does not support ordered carry"
        ):
            dependent_row_map.bind((x,)).to_code(
                helion.Config(block_sizes=[8, 128], pallas_loop_type="unroll")
            )

    def test_dependent_tile_end_composes_with_streaming_loop_types(self) -> None:
        x = torch.randn(192, 192, device=DEVICE, dtype=torch.float32)
        bound = pallas_causal_prefix_sum.bind((x,))
        for loop_type, marker in (
            ("fori_loop", "jax.lax.fori_loop"),
            ("emit_pipeline", "pltpu.emit_pipeline"),
        ):
            with self.subTest(loop_type=loop_type):
                code = bound.to_triton_code(
                    helion.Config(
                        block_sizes=[128, 128],
                        pallas_loop_type=loop_type,
                    )
                )
                self.assertIn(marker, code)
                self.assertIn("(0, 0, 128, 0)", code)

    def test_emit_pipeline_per_tensor_pipelined_mixed(self) -> None:
        """An emit_pipeline body can mix pipelined and non-pipelined tensors.

        Aligned tensors pass through ``pltpu.emit_pipeline``'s ``pl.Buffered``
        BlockSpecs, while unaligned ones stay on the outer pallas_call
        BlockSpec and are closure-read from the body via ``pl.ds``.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def from_zero(x, r):
            out = torch.empty_like(x)
            for _ in hl.grid(1):
                for mb in hl.tile(x.size(0)):
                    out[mb, :] = x[mb, :] * r[mb, :]
            return out

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        r = torch.randn(64, 1, device=DEVICE, dtype=torch.float32)
        # The interpreter keeps shifted operands resident. Also exercise
        # a mixed transfer with several buffered windows and a resident ref.
        for kernel, rows in (
            (pallas_row_scale_mul, 64),
            (from_zero, 8),
            (from_zero, 64),
        ):
            code, result = code_and_output(
                kernel,
                (x[:rows], r[:rows]),
                block_sizes=[8],
                pallas_loop_type="emit_pipeline",
            )
            self.assertIn("pltpu.emit_pipeline", code)
            self.assertIn("pl.ds(", code)
            if kernel is from_zero:
                self.assertIn("pl.Buffered(", code)
            torch.testing.assert_close(result, x[:rows] * r[:rows])

    def test_no_pipeline_outer_inner_shared_dim(self) -> None:
        """Don't pipeline a tensor whose dim is shared between outer and inner tiles.

        Regression test: when a kernel reads a tensor at outer scope using
        an outer block_id (e.g. ``T[tile_m, tile_n]``) and *also* inside an
        inner emit_pipeline / fori_loop using a different inner block_id on
        the same dim (e.g. ``T[tile_m, tile_k]``), the kernel needs outer
        ``pl.ds`` slicing for the shared dim.  Pipelining the tensor turns
        it into an HBM ref, which can't be sliced with ``pl.ds`` -- the
        body then either crashes or generates the wrong offset.  The
        classifier (shared between both inner-loop codegens) must keep
        such tensors on the outer BlockSpec.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = x[tile_m, tile_n].to(torch.float32)  # outer-scope use of n
                # inner loop shares x's n dim with the outer tile via a
                # different block_id -> x's n dim has both tile_n_bid
                # (outer) and tile_k_bid (inner).
                for tile_k in hl.tile(n):
                    acc += x[tile_m, tile_k].to(torch.float32).sum(dim=-1, keepdim=True)
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        expected = x + x.sum(dim=1, keepdim=True)
        for loop_type, loop_marker in (
            ("emit_pipeline", "pltpu.emit_pipeline"),
            ("fori_loop", "jax.lax.fori_loop"),
        ):
            with self.subTest(pallas_loop_type=loop_type):
                buffer_counts = [2] if loop_type == "fori_loop" else None
                code, result = code_and_output(
                    fn,
                    (x,),
                    block_sizes=[32, 128, 128],
                    pallas_loop_type=loop_type,
                    pallas_load_buffer_count=buffer_counts,
                )
                self.assertIn(loop_marker, code)
                self.assertNotIn("_hbm_arg_indices=[0", code)
                if buffer_counts:
                    self.assertNotIn("_prime_fori_loads", code)
                    self.assertNotIn("_prefetch_fori_loads", code)
                torch.testing.assert_close(result, expected)

    def test_no_pipeline_outer_summary_read(self) -> None:
        """Don't pipeline a tensor that's read at outer scope as a per-row
        summary, even when no inner block_id appears alongside an outer/grid
        block_id on any dim of the tensor.

        Outer scope reads ``T[tile_m, :]`` to compute a per-row summary;
        inner loop reads ``T[tile_m, tile_k]`` for per-tile work.  Pipelining
        T would replace its outer BlockSpec with HBM, and the outer-scope
        ``T[tile_m, :]`` load then fails with ``"Loads are only allowed on
        VMEM and SMEM references."``.  Companion to
        ``test_no_pipeline_outer_inner_shared_dim`` -- both exercise the
        outer-scope-access exclusion in ``_classify_pipelined_tensors`` but
        through different access patterns (this one uses ``:`` on the inner
        loop's dim; the other uses an outer-grid block_id on it).
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def fn(T: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            aux = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                # outer-scope read of T -- a per-row summary
                aux[tile_m] = T[tile_m, :].sum(dim=-1)
                for tile_k in hl.tile(n):
                    # inner-scope read of T -- per-tile elementwise work
                    out[tile_m, tile_k] = T[tile_m, tile_k] * x[tile_m, tile_k]
            return out

        T = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            fn,
            (T, x),
            block_sizes=[128, 128],
            pallas_loop_type="emit_pipeline",
        )
        # T (arg index 0) must NOT be pipelined — its outer-scope load
        # would otherwise hit HBM after the BlockSpec is replaced.
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertNotIn("_hbm_arg_indices=[0", code)
        torch.testing.assert_close(result, T * x, rtol=1e-3, atol=1e-3)

    def test_fori_loop_per_tensor_dma_mixed(self) -> None:
        """Buffering an eligible tensor does not affect an ineligible peer.

        Aligned tensors take ``pltpu.make_async_copy`` scratch buffers; the
        unaligned tensor stays in its outer BlockSpec VMEM ref and is read
        via ``pl.ds``.
        """
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        r = torch.randn(64, 1, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_row_scale_mul,
            (x, r),
            block_sizes=[8],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 2],
        )
        self.assertIn("pltpu.make_async_copy", code)
        self.assertIn("pl.ds(", code)
        self.assertIn("def _prime_fori_loads", code)
        self.assertEqual(code.count("((2,), None, 'dma_semaphore')"), 1)
        self.assertIn("_hbm_arg_indices=", code)
        torch.testing.assert_close(result, x * r)

    def test_nested_pipeline_blockspec_records_dynamic_row_padding(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_pipeline_copy(
            offsets: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for group in hl.grid(offsets.size(0) - 1):
                begin = offsets[group]
                end = offsets[group + 1]
                for tile_m in hl.tile(begin, end):
                    for tile_n in hl.tile(n):
                        out[tile_m, tile_n] = x[tile_m, tile_n] * 2
            return out

        offsets = torch.tensor([0, 13, 25], device=DEVICE, dtype=torch.int32)
        x = torch.randn(25, 128, device=DEVICE, dtype=torch.bfloat16)
        code = nested_pipeline_copy.bind((offsets, x)).to_code(
            helion.Config(
                block_sizes=[16, 128],
                pallas_loop_type="emit_pipeline",
            )
        )
        pad_dims = re.search(r"_ds_pad_dims=(\[.*?\])", code)
        self.assertIsNotNone(pad_dims, "expected _ds_pad_dims in the launcher call")
        # Entries are (arg index, dim, block size, extra pad). The row dim of
        # both the input (arg 1) and the output (arg 2) is sliced only by the
        # nested pipeline, whose dynamic begin needs block_size - 1 = 15 rows.
        self.assertIn("(1, 0, 16, 15)", pad_dims.group(1))
        self.assertIn("(2, 0, 16, 15)", pad_dims.group(1))

    def test_pipeline_begin_aligned_skips_pad(self) -> None:
        # A block-aligned inner begin (the outer tile's offset) needs no boundary
        # pad, so _ds_pad_dims must report extra_pad == 0 rather than block_size-1.
        # Locks the pad-skip optimization (would be block_size-1 if it regressed).
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        r = torch.randn(64, 1, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            pallas_row_scale_mul,
            (x, r),
            block_sizes=[8],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result, x * r)
        match = re.search(r"_ds_pad_dims=(\[[^\]]*\])", code)
        self.assertIsNotNone(match, "expected _ds_pad_dims in the launcher call")
        pad_dims = ast.literal_eval(
            match.group(1)
        )  # [(arg, dim, block_size, extra_pad)]
        self.assertTrue(pad_dims, "expected pl.ds pad dims to be present")
        self.assertTrue(
            all(extra_pad == 0 for *_, extra_pad in pad_dims),
            f"block-aligned begin should skip the pad (extra_pad==0), got {pad_dims}",
        )

    @parametrize(
        "kernel_name,begin,expected_extra_pad",
        (("from_zero", 0, 0), ("from_four", 4, 7)),
    )
    def test_device_loop_begin_aligned_skips_pad(
        self, kernel_name: str, begin: int, expected_extra_pad: int
    ) -> None:
        # Like test_pipeline_begin_aligned_skips_pad, but the outer tile is a
        # device loop under a grid rather than a grid dim, so its begin is a
        # literal. An inner tile starting at the outer offset needs no pad when
        # that literal is 0, and the conservative block_size - 1 otherwise.
        @helion.kernel(backend="pallas", static_shapes=True)
        def from_zero(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty_like(x)
            for _g in hl.grid(1):
                for mb_cta in hl.tile(0, m, block_size=8):
                    for mb in hl.tile(mb_cta.begin, mb_cta.end):
                        out[mb, :] = x[mb, :] * r[mb, :]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def from_four(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            m, _ = x.shape
            out = torch.empty_like(x)
            for _g in hl.grid(1):
                for mb_cta in hl.tile(4, m, block_size=8):
                    for mb in hl.tile(mb_cta.begin, mb_cta.end):
                        out[mb, :] = x[mb, :] * r[mb, :]
            return out

        kernel = locals()[kernel_name]
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        r = torch.randn(64, 1, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            kernel, (x, r), block_sizes=[8], pallas_loop_type="fori_loop"
        )
        torch.testing.assert_close(result[begin:], (x * r)[begin:])
        match = re.search(r"_ds_pad_dims=(\[[^\]]*\])", code)
        self.assertIsNotNone(match)
        pad_dims = ast.literal_eval(match.group(1))
        self.assertTrue(pad_dims)
        self.assertTrue(
            all(pad == expected_extra_pad for *_, pad in pad_dims),
            f"expected extra_pad == {expected_extra_pad}, got {pad_dims}",
        )

    def test_squeeze_slice_access(self) -> None:
        """Test for the [None, :] indexing pattern (subscript index for slice >= tensor_ndim)"""

        @helion.kernel(backend="pallas", static_shapes=True)
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            (N,) = x.shape
            (M,) = y.shape
            out = torch.empty((N, M), dtype=x.dtype)
            for tile in hl.tile([N], block_size=[M]):
                out[tile, :] = (x[tile][:, None] < y[None, :]).to(torch.float32)
            return out

        N = 1024
        M = 128
        x = torch.randn(N, device=DEVICE, dtype=torch.float32)
        y = torch.randn(M, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(fn, (x, y))
        expected = (x[:, None] < y[None, :]).to(torch.float32)
        torch.testing.assert_close(result, expected)

    def test_matmul_1d_bias_closure(self) -> None:
        """Verifies that ops in a closure also constrain the chosen block size."""

        @helion.kernel(backend="pallas")
        def matmul_custom(
            x: torch.Tensor, y: torch.Tensor, epilogue: Callable
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = epilogue(acc, (tile_m, tile_n))
            return out

        x = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(1024, device=DEVICE, dtype=torch.bfloat16)

        code, result = code_and_output(
            matmul_custom, (x, y, lambda acc, tile: acc + bias[tile[1]])
        )

        expected = x.float() @ y.float() + bias.float()
        torch.testing.assert_close(
            result, expected.to(torch.bfloat16), rtol=1e-2, atol=1e-2
        )

    def test_pre_broadcast_emit_pipeline_codegen(self) -> None:
        """Pre-broadcast with emit_pipeline: scratch shapes get extra trailing dim."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def cumsum_broadcast(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = hl.specialize(b.size(-1))
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                running = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    running = running + torch.sum(chunk, -1)
                    acc = acc + running[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            cumsum_broadcast,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = _cumsum_broadcast_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_fori_loop_codegen(self) -> None:
        """Pre-broadcast with fori_loop: same transform applies."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def cumsum_broadcast(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = hl.specialize(b.size(-1))
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                running = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    running = running + torch.sum(chunk, -1)
                    acc = acc + running[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            cumsum_broadcast,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="fori_loop",
            pallas_pre_broadcast=True,
        )
        self.assertIn("jax.lax.fori_loop", code)
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((), None, 'dma_semaphore')]",
            code,
        )
        ref = _cumsum_broadcast_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_narrow_consumer_correctness(self) -> None:
        """Pre-broadcast state can feed a 64-wide consumer correctly."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def cumsum_broadcast_d64(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = hl.specialize(b.size(-1))
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                running = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    running = running + torch.sum(chunk, -1)
                    acc = acc + running[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 64, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            cumsum_broadcast_d64,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        ref = _cumsum_broadcast_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_no_broadcast_no_transform(self) -> None:
        """Pre-broadcast is a no-op when loop-carried state has no broadcast usage."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def accum_sum(x: torch.Tensor) -> torch.Tensor:
            n, m = x.size()
            out = torch.empty([n], device=x.device, dtype=x.dtype)
            for tile_n in hl.tile(n):
                acc = hl.zeros([tile_n], dtype=torch.float32)
                for tile_m in hl.tile(m):
                    acc = acc + torch.sum(x[tile_n, tile_m], -1)
                out[tile_n] = acc.to(out.dtype)
            return out

        x = torch.randn(128, 256, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            accum_sum,
            (x,),
            block_sizes=[128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertNotIn("jnp.tile(", code)
        self.assertIn(
            "_scratch_shapes=[((128,), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = x.sum(-1)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_correctness_emit_pipeline(self) -> None:
        """Pre-broadcast correctness with emit_pipeline using a bespoke kernel."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def scaled_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            _, _, n = b.size()
            head_dim = hl.specialize(n)
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                m_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    row_sum = torch.sum(chunk, -1)
                    m_i = m_i + row_sum
                    acc = acc + m_i[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            scaled_bmm,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = _scaled_bmm_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_correctness_fori_loop(self) -> None:
        """Pre-broadcast correctness with fori_loop using a bespoke kernel."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def scaled_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            _, _, n = b.size()
            head_dim = hl.specialize(n)
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                m_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    row_sum = torch.sum(chunk, -1)
                    m_i = m_i + row_sum
                    acc = acc + m_i[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            scaled_bmm,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="fori_loop",
            pallas_pre_broadcast=True,
        )
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((), None, 'dma_semaphore')]",
            code,
        )
        ref = _scaled_bmm_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_keeps_the_dtype_of_an_in_place_method(self) -> None:
        """An in-place method keeps the tensor's dtype where pre-broadcast
        prepares a node's lowering a second time.  ``m_i.ge_(0)`` is the
        compare and a ``copy_`` of its bool into the float32 ``m_i``, and the
        first preparation takes the destination out of the ``copy_`` node;
        ``m_i.logical_not_()`` is lowered as ``torch.logical_not`` with its
        result converted, and its target is the functional one by then.  A
        bool in ``m_i`` would make ``m_i + m_i`` a logical or."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def counted(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            _, _, n = b.size()
            head_dim = hl.specialize(n)
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                m_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    row_sum = torch.sum(chunk, -1)
                    m_i = m_i + row_sum
                    m_i.ge_(0)
                    m_i = m_i + m_i
                    acc = acc + m_i[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def negated(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            _, _, n = b.size()
            head_dim = hl.specialize(n)
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                m_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    row_sum = torch.sum(chunk, -1)
                    m_i = m_i + row_sum
                    m_i = m_i - m_i
                    m_i.logical_not_()
                    m_i = m_i + m_i
                    acc = acc + m_i[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.ones(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.ones(2, 256, 128, device=DEVICE, dtype=torch.float32)
        # Two tiles of k: each adds the comparison's 1.0, or the negation of
        # a zero, twice.
        for method, kernel in (("ge_", counted), ("logical_not_", negated)):
            with self.subTest(method=method):
                _, result = code_and_output(
                    kernel,
                    (a, b),
                    block_sizes=[2, 128, 128],
                    pallas_loop_type="fori_loop",
                    pallas_pre_broadcast=True,
                )
                torch.testing.assert_close(result, torch.full_like(result, 4.0))

    def test_pre_broadcast_reduction_unsqueeze(self) -> None:
        """Pre-broadcast inserts unsqueeze for reduction results feeding pre-broadcast ops.

        The inner-loop reduction torch.amax(chunk, -1) produces a 2D result
        that feeds into torch.maximum(scale, ...) where scale is a pre-broadcast
        node (3D after transform).  Step 4 of _annotate_pre_broadcast must
        unsqueeze the reduction result to [..., 1] so JAX broadcast works.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def running_max_broadcast(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = hl.specialize(b.size(-1))
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                scale = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    row_max = torch.amax(chunk, -1)
                    scale = torch.maximum(scale, row_max)
                    acc = acc + scale[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            running_max_broadcast,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem')]",
            code,
        )
        self.assertIn("unsqueeze_default = row_max[:, :, None]", code)
        ref = _running_max_broadcast_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_dynamic_shapes(self) -> None:
        """Pre-broadcast with static_shapes=False exercises the SymInt codegen path.

        When head_dim is not specialized, the inner FX graph carries it as a
        backed SymInt.  The _pre_broadcast_tile codegen must handle SymInt
        target_size and emit a valid tile expression.
        """

        @helion.kernel(backend="pallas", static_shapes=False)
        def cumsum_broadcast_dynamic(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = b.size(-1)
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                running = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    running = running + torch.sum(chunk, -1)
                    acc = acc + running[:, :, None]
                out[tile_b, tile_m, :] = acc.to(out.dtype)
            return out

        # head_dim=256 > PRE_BROADCAST_SIZE=128 and a multiple of it
        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 256, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            cumsum_broadcast_dynamic,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 256), 'jnp.float32', 'vmem')]",
            code,
        )
        ref = _cumsum_broadcast_ref(a, b, block_k=128)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_pre_broadcast_keeps_an_implicit_trailing_dimension(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scan(x: torch.Tensor, mixed: hl.constexpr) -> torch.Tensor:
            out = torch.empty((x.size(0), 8, 8), device=x.device, dtype=x.dtype)
            for b in hl.tile(x.size(0)):
                running = hl.zeros([b, 8], dtype=torch.float32)
                acc = hl.zeros([b, 8, 8], dtype=torch.float32)
                for k in hl.tile(x.size(2)):
                    running = running + x[b, :, k].sum(-1)
                    if mixed:
                        acc = acc + running[:, :, None]
                    else:
                        acc = acc + running[:, None]
                out[b, :, :] = acc + running[:, None]
            return out

        x = (
            torch.arange(8, device=DEVICE, dtype=torch.float32)[None, :, None]
            .expand(8, 8, 256)
            .contiguous()
        )
        acc = x[:, :, :128].sum(-1) + x.sum(-1)
        for mixed in (False, True):
            expected = (acc[:, :, None] if mixed else acc[:, None]) + x.sum(-1)[:, None]
            for pre in (False, True):
                code, result = code_and_output(
                    scan,
                    (x, mixed),
                    block_sizes=[8, 128],
                    pallas_loop_type="emit_pipeline",
                    pallas_pre_broadcast=pre,
                )
                if mixed and pre:
                    self.assertIn("((8, 8, 128), 'jnp.float32', 'vmem')", code)
                else:
                    self.assertIn("running[:, None, :]", code)
                torch.testing.assert_close(result, expected.expand_as(result))

    def test_pre_broadcast_mixed_subscripts_with_a_later_carry(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scan(
            x: torch.Tensor, unit: hl.constexpr, stepped: hl.constexpr
        ) -> torch.Tensor:
            out = torch.empty((x.size(0), 8, 8), device=x.device, dtype=x.dtype)
            for b in hl.tile(x.size(0)):
                if unit:
                    running = hl.zeros([b, 1], dtype=torch.float32)
                else:
                    running = hl.zeros([b, 8], dtype=torch.float32)
                acc = hl.zeros([b, 8, 8], dtype=torch.float32)
                for k in hl.tile(x.size(2)):
                    if unit:
                        running = running + 1.0
                    else:
                        running = running + x[b, :, k].sum(-1)
                    acc = acc + running[:, :, None] + running[:, None]
                if stepped:
                    for _col in hl.grid(0, 4, 2):
                        running = running + 1.0
                else:
                    for _col in hl.tile(x.size(2)):
                        running = running + 1.0
                out[b, :, :] = acc + running[:, None]
            return out

        x = torch.ones(8, 8, 256, device=DEVICE)
        for unit, stepped in ((False, False), (True, False), (True, True)):
            with self.subTest(unit=unit, stepped=stepped):
                code, actual = code_and_output(
                    scan,
                    (x, unit, stepped),
                    block_sizes=[8, 128] if stepped else [8, 128, 128],
                    pallas_loop_type="fori_loop",
                    pallas_pre_broadcast=True,
                )
                step = 1 if unit else 128
                torch.testing.assert_close(
                    actual, torch.full_like(actual, 8 * step + 2)
                )

    def test_pre_broadcast_mixed_subscripts_in_one_loop(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scan(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty((x.size(0), 8, 8), device=x.device, dtype=x.dtype)
            for b in hl.tile(x.size(0)):
                running = hl.zeros([b, 8], dtype=torch.float32)
                acc = hl.zeros([b, 8, 8], dtype=torch.float32)
                for k in hl.tile(x.size(2)):
                    running = running + x[b, :, k].sum(-1)
                    acc = acc + running[:, :, None] + running[:, None]
                out[b, :, :] = acc + running[:, :, None] + running[:, None]
            return out

        x = torch.randn(8, 8, 256, device=DEVICE)
        code, result = code_and_output(
            scan,
            (x,),
            block_sizes=[8, 128],
            pallas_loop_type="fori_loop",
            pallas_pre_broadcast=True,
        )
        self.assertIn("((8, 8, 128), 'jnp.float32', 'vmem')", code)
        expected = x[:, :, :128].sum(-1) + 2 * x.sum(-1)
        torch.testing.assert_close(
            result, expected[:, :, None] + expected[:, None], atol=1e-4, rtol=1e-4
        )

    def test_pre_broadcast_preserves_earlier_unit_axis(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def scan(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty((x.size(0), 3, 2, 128), device=x.device, dtype=x.dtype)
            for b in hl.tile(x.size(0)):
                running = hl.zeros([b, 2], dtype=torch.float32)
                acc = hl.zeros([b, 3, 2, 128], dtype=torch.float32)
                for k in hl.tile(x.size(2)):
                    running = running + x[b, :, k].sum(-1)
                    acc = acc + running[:, None, :, None]
                out[b, :, :, :] = acc + running[:, None, :, None]
            return out

        x = torch.randn(8, 2, 256, device=DEVICE)
        for mode in ("fori_loop", "emit_pipeline"):
            code, result = code_and_output(
                scan,
                (x,),
                block_sizes=[8, 128],
                pallas_loop_type=mode,
                pallas_pre_broadcast=True,
            )
            self.assertIn("((8, 2, 128), 'jnp.float32', 'vmem')", code)
            expected = x[:, :, :128].sum(-1) + 2 * x.sum(-1)
            torch.testing.assert_close(
                result,
                expected[:, None, :, None].expand_as(result),
                atol=1e-4,
                rtol=1e-4,
            )

    def test_pre_broadcast_double_outer_use(self) -> None:
        """Pre-broadcast value used twice via [:, :, None] in the outer scope.

        Regression test: the outer rewrite must not append PRE_BROADCAST_SIZE
        to the same base node twice when it has multiple subscript users.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def double_use(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            batch, m, k = a.size()
            head_dim = hl.specialize(b.size(-1))
            out = torch.empty([batch, m, head_dim], device=a.device, dtype=a.dtype)
            for tile_b, tile_m in hl.tile([batch, m]):
                running = hl.zeros([tile_b, tile_m], dtype=torch.float32)
                acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    chunk = a[tile_b, tile_m, tile_k]
                    running = running + torch.sum(chunk, -1)
                    acc = acc + running[:, :, None]
                result = acc + running[:, :, None] * running[:, :, None]
                out[tile_b, tile_m, :] = result.to(out.dtype)
            return out

        a = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.float32)
        b = torch.randn(2, 256, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            double_use,
            (a, b),
            block_sizes=[2, 128, 128],
            pallas_loop_type="emit_pipeline",
            pallas_pre_broadcast=True,
        )
        self.assertIn("pltpu.emit_pipeline", code)
        self.assertIn(
            "_scratch_shapes=["
            "((2, 128, 128), 'jnp.float32', 'vmem'), "
            "((2, 128, 128), 'jnp.float32', 'vmem')]",
            code,
        )
        # Eager reference
        block_k = 128
        running = torch.zeros(2, 128, dtype=torch.float32, device=a.device)
        acc_ref = torch.zeros(2, 128, 128, dtype=torch.float32, device=a.device)
        for kb in range(0, 256, block_k):
            chunk = a[:, :, kb : kb + block_k]
            running = running + chunk.sum(-1).float()
            acc_ref = acc_ref + running[:, :, None]
        ref = (acc_ref + running[:, :, None] * running[:, :, None]).to(a.dtype)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_data_dependent_loop_bounds(self) -> None:
        """Data-dependent loop: hl.tile(0, n) where n comes from a tensor."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def data_dependent_sum(
            data: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            B = lengths.size(0)
            out = torch.zeros([B], dtype=data.dtype, device=data.device)
            for seg in hl.grid(B):
                n = lengths[seg]
                acc = hl.zeros([1], dtype=data.dtype)
                for tile in hl.tile(0, n):
                    acc = acc + data[tile].sum(dim=0).unsqueeze(0)
                out[seg] = acc.squeeze(0)
            return out

        N = 256
        B = 4
        data = torch.randn(N, device=DEVICE, dtype=torch.float32)
        lengths = torch.tensor([128, 256, 128, 256], device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            data_dependent_sum,
            (data, lengths),
        )
        ref = torch.stack([data[: lengths[i]].sum() for i in range(B)])
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-4)

    @staticmethod
    def _non_zero_tile_begin_kernels() -> tuple[object, object]:
        @helion.kernel(backend="pallas", static_shapes=True)
        def sum_with_constant_offset(
            data: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            B = offsets.size(0) - 1
            out = torch.zeros([B], dtype=data.dtype, device=data.device)
            for seg in hl.grid(B):
                acc = hl.zeros([1], dtype=data.dtype)
                for tile in hl.tile(3, 128, block_size=16):
                    acc = acc + data[tile, :, :].sum(dim=0).sum(dim=0).sum(
                        dim=0
                    ).unsqueeze(0)
                out[seg] = acc.squeeze(0)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def sum_with_dynamic_offset(
            data: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            B = offsets.size(0) - 1
            out = torch.zeros([B], dtype=data.dtype, device=data.device)
            for seg in hl.grid(B):
                start = offsets[seg]
                end = offsets[seg + 1]
                acc = hl.zeros([1], dtype=data.dtype)
                for tile in hl.tile(start, end, block_size=16):
                    acc = acc + data[tile, :, :].sum(dim=0).sum(dim=0).sum(
                        dim=0
                    ).unsqueeze(0)
                out[seg] = acc.squeeze(0)
            return out

        return sum_with_constant_offset, sum_with_dynamic_offset

    def test_non_zero_tile_begin(self) -> None:
        """pl.ds() reads from a non-zero begin can overshoot the tensor boundary.

        Constant-bounds path is pinned to ``unroll``; dynamic-bounds path uses
        ``fori_loop`` via ``set_default``.  The emit_pipeline variant of the
        constant-bounds case is exercised as a separate xfail test below.
        """
        sum_with_constant_offset, sum_with_dynamic_offset = (
            self._non_zero_tile_begin_kernels()
        )
        N, A, B = 128, 8, 256
        data = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([3, 128], device=DEVICE, dtype=torch.int32)
        ref = data[3:128].sum().unsqueeze(0)

        _code1, result1 = code_and_output(
            sum_with_constant_offset, (data, offsets), pallas_loop_type="unroll"
        )
        torch.testing.assert_close(result1, ref, rtol=1e-3, atol=1e-3)

        _code2, result2 = code_and_output(sum_with_dynamic_offset, (data, offsets))
        torch.testing.assert_close(result2, ref, rtol=1e-3, atol=1e-3)

    def test_non_zero_tile_begin_emit_pipeline(self) -> None:
        """Same kernel as ``test_non_zero_tile_begin`` but pinned to emit_pipeline.

        The non-zero ``tile.begin`` is now carried by a dynamic ``pl.ds``
        BlockSpec index_map on TPU. The interpreter slices the resident
        array at the same offset.
        """
        sum_with_constant_offset, _ = self._non_zero_tile_begin_kernels()
        N, A, B = 128, 8, 256
        data = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([3, 128], device=DEVICE, dtype=torch.int32)
        ref = data[3:128].sum().unsqueeze(0)

        _code, result = code_and_output(
            sum_with_constant_offset, (data, offsets), pallas_loop_type="emit_pipeline"
        )
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    @staticmethod
    def _dma_buffer_offset_nested_tile_kernel() -> helion.Kernel:
        @helion.kernel(backend="pallas", static_shapes=True)
        def outer_in_inner(
            x: torch.Tensor, y: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            A = hl.specialize(x.size(1))
            B = hl.specialize(x.size(2))
            num_segs = offsets.size(0) - 1
            out = torch.zeros([num_segs, A, B], dtype=x.dtype, device=x.device)
            for seg in hl.grid(num_segs):
                start = offsets[seg]
                end = offsets[seg + 1]
                for tile_i in hl.tile(start, end):
                    for tile_j in hl.tile(start, end):
                        out[seg, :, :] = (
                            out[seg, :, :]
                            + x[tile_i, :, :].sum(dim=0)
                            + y[tile_j, :, :].sum(dim=0)
                        )
            return out

        return outer_in_inner

    def test_dma_resource_refs(self) -> None:
        single = DmaResources("scratch", "semaphore", 1)
        self.assertEqual(single.scratch_ref(None), "scratch")
        self.assertEqual(single.semaphore_ref(None), "semaphore")

        double = DmaResources("scratch", "semaphore", 2)
        self.assertEqual(double.scratch_ref("stage"), "scratch.at[stage]")
        self.assertEqual(double.semaphore_ref("stage"), "semaphore.at[stage]")

    def test_dma_buffer_offset_nested_tile_codegen(self) -> None:
        """A read-modify-write output must be loaded before its nested update."""
        kernel = self._dma_buffer_offset_nested_tile_kernel()
        args = (
            torch.empty(128, 8, 256, device=DEVICE, dtype=torch.float32),
            torch.empty(128, 8, 256, device=DEVICE, dtype=torch.float32),
            torch.tensor([0, 64, 128], device=DEVICE, dtype=torch.int32),
        )
        code = kernel.bind(args).to_code(
            helion.Config(block_sizes=[32, 32], pallas_loop_type="fori_loop")
        )

        load = "pltpu.make_async_copy(out.at["
        nested_update = "out_buf[0, :, :] ="
        self.assertIn(load, code)
        self.assertIn(nested_update, code)
        self.assertLess(code.index(load), code.index(nested_update))

    def test_dma_buffer_offset_nested_tile(self) -> None:
        """Inner loop reading outer-tiled tensor must use ':' not absolute offset."""
        outer_in_inner = self._dma_buffer_offset_nested_tile_kernel()
        N, A, B = 128, 8, 256
        x = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        y = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([0, 64, 128], device=DEVICE, dtype=torch.int32)

        _code, result = code_and_output(
            outer_in_inner,
            (x, y, offsets),
            block_sizes=[32, 32],
            pallas_loop_type="fori_loop",
        )

        block = 32
        ref = torch.zeros(offsets.size(0) - 1, A, B, device=DEVICE, dtype=x.dtype)
        for seg in range(offsets.size(0) - 1):
            s, e = int(offsets[seg]), int(offsets[seg + 1])
            for i in range(0, e - s, block):
                for j in range(0, e - s, block):
                    ref[seg] += x[s + i : s + i + block].sum(dim=0) + y[
                        s + j : s + j + block
                    ].sum(dim=0)
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    def test_jagged_sum_3d(self) -> None:
        """3D jagged sum with load-time masking for out-of-bounds data."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def jagged_sum_3d(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            num_rows = x_offsets.size(0) - 1
            out = torch.zeros([num_rows], dtype=x_data.dtype, device=x_data.device)
            for seq_index in hl.grid(num_rows):
                start = x_offsets[seq_index]
                end = x_offsets[seq_index + 1]
                row_sums = hl.zeros([1], dtype=x_data.dtype)
                for tile in hl.tile(start, end):
                    vals = x_data[tile, :, :]
                    row_sums = row_sums + vals.sum(dim=0).sum(dim=0).sum(
                        dim=0
                    ).unsqueeze(0)
                out[seq_index] = row_sums.squeeze(0)
            return out

        num_segments, A, B, max_seqlen = 8, 8, 256, 64
        seq_lengths = torch.randint(
            1, max_seqlen + 1, (num_segments,), dtype=torch.int32
        )
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32),
                torch.cumsum(seq_lengths, dim=0).to(torch.int32),
            ]
        ).to(DEVICE)
        N = int(x_offsets[-1])
        x_data = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            jagged_sum_3d,
            (x_data, x_offsets),
        )
        ref = torch.stack(
            [
                x_data[x_offsets[i] : x_offsets[i + 1], :, :].sum()
                for i in range(num_segments)
            ]
        )
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    def test_nested_fori_loop_scratch_scoping(self) -> None:
        """Nested hl.tile(start, end) with inner accumulator"""

        @helion.kernel(backend="pallas", static_shapes=True)
        def nested_tile_sum(
            x: torch.Tensor, y: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            A = hl.specialize(x.size(1))
            B = hl.specialize(x.size(2))
            num_segs = offsets.size(0) - 1
            out = torch.zeros([num_segs, A, B], dtype=x.dtype, device=x.device)
            for seg in hl.grid(num_segs):
                start = offsets[seg]
                end = offsets[seg + 1]
                acc = hl.zeros([1, A, B], dtype=x.dtype)
                for tile_i in hl.tile(start, end):
                    inner_acc = hl.zeros([1, A, B], dtype=x.dtype)
                    for tile_j in hl.tile(start, end):
                        inner_acc = inner_acc + (x[tile_i, :, :] * y[tile_j, :, :]).sum(
                            dim=0
                        ).unsqueeze(0)
                    acc = acc + inner_acc
                out[seg, :, :] = acc.squeeze(0)
            return out

        N, A, B = 128, 8, 256
        x = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        y = torch.randn(N, A, B, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([0, 64, 128], device=DEVICE, dtype=torch.int32)

        _code, result = code_and_output(
            nested_tile_sum,
            (x, y, offsets),
            block_sizes=[32, 32],
            pallas_loop_type="fori_loop",
        )

        block = 32
        ref = torch.zeros(offsets.size(0) - 1, A, B, device=DEVICE, dtype=x.dtype)
        for seg in range(offsets.size(0) - 1):
            s, e = int(offsets[seg]), int(offsets[seg + 1])
            for i in range(0, e - s, block):
                for j in range(0, e - s, block):
                    ref[seg] += (
                        x[s + i : s + i + block] * y[s + j : s + j + block]
                    ).sum(dim=0)
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-3)

    def test_nested_tile_matmul_mask_cast(self) -> None:
        """Two nested data-dependent tiles with matmul need float mask expansion."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def jagged_kernel(
            x: torch.Tensor, y: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            num_segs = offsets.size(0) - 1
            out = torch.zeros([num_segs], dtype=x.dtype, device=x.device)
            for seg in hl.grid(num_segs):
                start = offsets[seg]
                end = offsets[seg + 1]
                acc = hl.zeros([1], dtype=x.dtype)
                for tile_i in hl.tile(start, end):
                    for tile_j in hl.tile(start, end):
                        gram = torch.matmul(
                            x[tile_i, :], y[tile_j, :].transpose(-2, -1)
                        )
                        acc = acc + gram.sum(dim=0).sum(dim=0).unsqueeze(0)
                out[seg] = acc.squeeze(0)
            return out

        N, D = 128, 128
        x = torch.randn(N, D, device=DEVICE, dtype=torch.float32)
        y = torch.randn(N, D, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([0, 64, 128], device=DEVICE, dtype=torch.int32)

        _code, result = code_and_output(
            jagged_kernel,
            (x, y, offsets),
            block_sizes=[32, 32],
            pallas_loop_type="fori_loop",
        )

        ref = torch.zeros(offsets.size(0) - 1, device=DEVICE, dtype=x.dtype)
        for i in range(offsets.size(0) - 1):
            s, e = int(offsets[i]), int(offsets[i + 1])
            ref[i] = (x[s:e] @ y[s:e].T).sum()
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    @staticmethod
    def _transpose_operand_producer(code: str) -> str | None:
        """The source line producing the operand fed to the first
        ``jnp.transpose(...)``, or None if there is no transpose."""
        m = re.search(r"\b\w+ = jnp\.transpose\((\w+),", code)
        if m is None:
            return None
        producer = re.search(
            rf"^[ \t]*{re.escape(m.group(1))} = .*$", code, re.MULTILINE
        )
        return producer.group(0) if producer else None

    def test_relayout_targets_exclude_reshape(self) -> None:
        """Guard: ``view``/``reshape`` must NOT be deferrable relayouts.  They can
        regroup the masked dim's elements (e.g. ``[B, 2]`` -> ``[2, B]``), so a
        consumer-layout mask would select different lanes than the load mask; only
        pure axis permutations are safe to defer through."""
        from helion._compiler.node_masking import _RELAYOUT_TARGETS

        self.assertIn(torch.ops.aten.permute.default, _RELAYOUT_TARGETS)
        self.assertNotIn(torch.ops.aten.view.default, _RELAYOUT_TARGETS)
        self.assertNotIn(torch.ops.aten.reshape.default, _RELAYOUT_TARGETS)

    @skipIfPallasInterpret(
        "JAX interpret mode does not support pl.Element block specs "
        "(compact_worklist subtest); a failed interpret launch poisons "
        "later tests, so skip rather than xfail"
    )
    def test_transpose_dot_defers_pallas_load_mask(self) -> None:
        """A masked load consumed via ``transpose`` -> dot defers its mask to the
        consumer layout: a raw load + a post-transpose ``jnp.where``, not an eager
        multiplicative load mask.

        The deferral is an FX-graph pass, so it is independent of worklist
        flattening -- asserted here for ordinary ``fori_loop`` and flattened
        ``unroll`` on a generic per-token jagged projection whose partial tiles
        make the mask load-bearing.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def jagged_proj(
            x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for seg in hl.grid(offsets.size(0) - 1):
                wb = w[:, :, :]
                for tile in hl.tile(offsets[seg], offsets[seg + 1]):
                    # masked load -> transpose -> dot: the deferral target.
                    xb = x[tile, :, :].transpose(0, 1)
                    out[tile, :, :] = torch.bmm(xb, wb).transpose(0, 1)
            return out

        H, D, block = 2, 16, 16
        # Packed jagged offsets with partial final tiles (none a multiple of the
        # block; one < block) so the deferred mask is load-bearing.
        offsets = torch.tensor([0, 10, 33, 40, 80], device=DEVICE, dtype=torch.int32)
        torch.manual_seed(0)
        x = torch.randn(80, H, D, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(H, D, D, device=DEVICE, dtype=torch.bfloat16)

        ref = torch.empty_like(x)
        for i in range(offsets.size(0) - 1):
            s, e = int(offsets[i]), int(offsets[i + 1])
            ref[s:e] = torch.bmm(x[s:e].transpose(0, 1), w).transpose(0, 1)

        for loop_type, grouping in (("fori_loop", 0), ("unroll", 1)):
            with self.subTest(loop_type=loop_type, grouping=grouping):
                code, out = code_and_output(
                    jagged_proj,
                    (x, w, offsets),
                    block_sizes=[block],
                    pallas_loop_type=loop_type,
                    pallas_worklist_grouping=grouping,
                )
                # x's masked load is raw (no eager select by its mask), feeds a
                # transpose, and the mask reappears as a post-transpose
                # ``jnp.where``.
                producer = self._transpose_operand_producer(code)
                self.assertIsNotNone(producer)
                self.assertRegex(producer, r"= x\[")
                self.assertNotIn("jnp.where", producer)
                self.assertIn("jnp.where", code)
                # Worklist flattening matches the eager reference on the partial
                # tiles. fori_loop miscompiles jagged tiles in pallas interpret
                # (a pre-existing, unrelated issue), so it is not a sound numeric
                # oracle here; for it we assert only the codegen above.
                if grouping == 1:
                    torch.testing.assert_close(
                        out.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2
                    )

    def test_direct_dot_partial_tile_correctness(self) -> None:
        """A direct dot masks its partial input tile correctly."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def direct_dot(
            y: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            num_segs = offsets.size(0) - 1
            d = w.size(1)
            out = torch.zeros([num_segs, d], dtype=y.dtype, device=y.device)
            for seg in hl.grid(num_segs):
                start = offsets[seg]
                end = offsets[seg + 1]
                acc = hl.zeros([d], dtype=y.dtype)
                for tile_j in hl.tile(start, end):
                    # y[tile_j, :] is the lhs of the dot with no relayout.
                    acc = acc + torch.matmul(y[tile_j, :], w[:, :]).sum(dim=0)
                out[seg, :] = acc
            return out

        N, D, P = 128, 96, 48
        y = torch.randn(N, D, device=DEVICE, dtype=torch.float32)
        w = torch.randn(D, P, device=DEVICE, dtype=torch.float32)
        offsets = torch.tensor([0, 50], device=DEVICE, dtype=torch.int32)

        _, result = code_and_output(
            direct_dot,
            (y, w, offsets),
            block_sizes=[32],
            pallas_loop_type="fori_loop",
        )

        s, e = 0, 50
        ref = (y[s:e] @ w).sum(dim=0).reshape(1, P)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    def test_multi_consumer_load_keeps_eager_mask(self) -> None:
        """A 3-D masked load whose Q axis is major (so the positional gate would
        otherwise allow deferral) but which ALSO feeds a non-re-masking consumer
        (an elementwise add) must keep its eager mask: the traversal finds a use
        that never reaches a ``_mask_to`` and refuses to defer."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def proj_plus_skip(
            y: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(y)
            for seg in hl.grid(offsets.size(0) - 1):
                wb = w[:, :, :]
                for tile in hl.tile(offsets[seg], offsets[seg + 1]):
                    yj = y[tile, :, :]  # [tile, H, D]; tile is the major axis
                    proj = torch.bmm(yj.transpose(0, 1), wb).transpose(0, 1)
                    # yj is used transposed (-> bmm) AND directly (elementwise add).
                    out[tile, :, :] = (proj + yj).to(out.dtype)
            return out

        H, D = 4, 16
        offsets = torch.tensor([0, 50], device=DEVICE, dtype=torch.int32)
        torch.manual_seed(0)
        y = torch.randn(50, H, D, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(H, D, D, device=DEVICE, dtype=torch.bfloat16)

        code, out = code_and_output(
            proj_plus_skip,
            (y, w, offsets),
            block_sizes=[32],
            pallas_loop_type="fori_loop",
        )
        # Not deferred (the elementwise consumer doesn't re-mask) -> eager mask kept.
        self.assertRegex(code, r"= jnp\.where\(mask_\d+\.astype[^\n]*, y\[")

        ref = torch.empty_like(y)
        s, e = 0, 50
        ref[s:e] = torch.bmm(y[s:e].transpose(0, 1), w).transpose(0, 1) + y[s:e]
        torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)

    def test_opposite_direction_transpose_keeps_eager_mask(self) -> None:
        """Mirror image of the deferral win.  Here the masked Q axis is already in
        the last-two (sublane) dims at the load and the transpose moves it to a
        major dim, so deferring would relocate the mask onto the more expensive
        axis.  The positional gate must NOT defer -- the eager (sublane) load mask
        is kept."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def opposite(y: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            h = y.size(0)
            out = torch.empty([y.size(1), h, h], dtype=y.dtype, device=y.device)
            for seg in hl.grid(offsets.size(0) - 1):
                for tile in hl.tile(offsets[seg], offsets[seg + 1]):
                    yj = y[:, tile, :]  # [H, tile, D]; tile is a last-two (sublane) dim
                    a = yj.transpose(0, 1)  # [tile, H, D]; tile -> major
                    b = yj.permute(1, 2, 0)  # [tile, D, H]; tile -> major
                    out[tile, :, :] = torch.bmm(a, b).to(out.dtype)
            return out

        H, D = 4, 16
        offsets = torch.tensor([0, 10], device=DEVICE, dtype=torch.int32)
        torch.manual_seed(0)
        y = torch.randn(H, 10, D, device=DEVICE, dtype=torch.float32)

        code, out = code_and_output(
            opposite,
            (y, offsets),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        # Masked axis is sublane at the load -> eager mask is cheap; deferring
        # would move it to the major axis, so the gate keeps the eager load mask.
        self.assertRegex(code, r"= jnp\.where\(mask_\d+\.astype[^\n]*, y\[")

        s, e = 0, 10
        ref = torch.bmm(y[:, s:e, :].transpose(0, 1), y[:, s:e, :].permute(1, 2, 0))
        torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)

    def test_loop_carry_update_from_partial_tile_loads(self) -> None:
        """A carry with a dim on its loop's own block keeps its value in the
        padded lanes of a partial tile, which would each add exp(0), also in
        the branch of a runtime ``if`` that adds exp(x): the other branch's
        constant reaches them."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def exp_sum(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            block_n = hl.register_block_size(n)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_n):
                    acc = acc + torch.exp(x[tile_m, tile_n])
                out[tile_m] = acc.sum(dim=1)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def exp_or_one(x: torch.Tensor, beta: float) -> torch.Tensor:
            m, n = x.shape
            block_n = hl.register_block_size(n)
            out = torch.empty([m], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_n):
                    if beta > 0:
                        acc = acc + torch.exp(x[tile_m, tile_n])
                    else:
                        acc = acc + 1.0
                out[tile_m] = acc.sum(dim=1)
            return out

        # 200 columns end in a tile of 72 of 128.
        x = -torch.randint(2, 10, [16, 200], device=DEVICE).float()
        code, result = code_and_output(exp_sum, (x,), block_sizes=[128, 8])
        self.assertRegex(
            code,
            r"_mask_select\w* = jnp\.where\(.*, jnp\.full\(\[\], 0, jnp\.float32\)\)",
        )
        torch.testing.assert_close(
            result, torch.exp(x).sum(dim=1), rtol=1e-5, atol=1e-5
        )
        for beta, expected in ((1.0, torch.exp(x).sum(dim=1)), (-1.0, 256.0)):
            _, result = code_and_output(exp_or_one, (x, beta), block_sizes=[128, 8])
            torch.testing.assert_close(
                result, torch.zeros_like(result) + expected, rtol=1e-5, atol=1e-5
            )

    def test_if_branch_intermediate_outputs(self) -> None:
        """Branch intermediates must survive in _if output list."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def if_with_intermediate(x: torch.Tensor, flag: float) -> torch.Tensor:
            n, m = x.shape
            block_n = hl.register_block_size(n)
            block_m = hl.register_block_size(m)
            out = torch.empty([n], device=x.device, dtype=torch.float32)
            for tile_n in hl.tile(n, block_size=block_n):
                acc = hl.zeros([tile_n, block_m], dtype=torch.float32)
                for tile_m in hl.tile(m, block_size=block_m):
                    v = x[tile_n, tile_m]
                    if flag == 0.0:
                        doubled = v * 2
                        acc += doubled + 1
                    else:
                        acc += v
                out[tile_n] = torch.sum(acc, dim=1)
            return out

        x = torch.randn(64, 64, device=DEVICE, dtype=torch.float32)

        # else-branch
        code, result = code_and_output(
            if_with_intermediate,
            (x, 0.5),
            block_sizes=[1, 64],
        )
        self.assertIn("lax.cond", code)
        torch.testing.assert_close(result, torch.sum(x, dim=1))

        # if-branch
        _, result = code_and_output(
            if_with_intermediate,
            (x, 0.0),
            block_sizes=[1, 64],
        )
        torch.testing.assert_close(result, torch.sum(x * 2 + 1, dim=1))

    def test_branch_nonlocal_write(self) -> None:
        """Branch intermediates must survive in _if output list."""

        @helion.kernel(backend="pallas", static_shapes=True, print_output_code=True)
        def fn(x: torch.Tensor, flag: float, coeffs: torch.Tensor) -> torch.Tensor:
            (n,) = x.shape
            block_n = hl.register_block_size(n)
            out = torch.empty([n], device=x.device, dtype=torch.float32)
            for tile_n in hl.tile(n, block_size=block_n):
                coeff_a = coeffs[0]
                coeff_b = coeffs[1]
                if flag == 1.0:
                    coeff_a = coeffs[2]
                    coeff_new = coeffs[3]
                else:
                    coeff_b = coeffs[4]
                    coeff_new = coeffs[5]
                out[tile_n] = x[tile_n] * coeff_a * coeff_b * coeff_new
            return out

        x = torch.ones(64, device=DEVICE, dtype=torch.float32)
        coeffs = torch.arange(6, device=DEVICE, dtype=torch.float32)

        # if-branch
        code, result = code_and_output(
            fn,
            (x, 1.0, coeffs),
            block_sizes=[64],
        )
        torch.testing.assert_close(result, x * coeffs[2] * coeffs[1] * coeffs[3])

        # else-branch
        code, result = code_and_output(
            fn,
            (x, 0.0, coeffs),
            block_sizes=[64],
        )
        torch.testing.assert_close(result, x * coeffs[0] * coeffs[4] * coeffs[5])

    def test_rand_add(self) -> None:
        """Test kernel using hl.rand (RNG ops) passes _rng_seed_buffer correctly.

        Regression test: the Pallas launcher previously inserted _rng_seed_buffer
        at position -1 (before _inplace_indices), which put it between
        _output_indices and _inplace_indices. The fix places _rng_seed_buffer
        before both _output_indices and _inplace_indices so the Pallas runtime
        receives arguments in the correct order.
        """
        x = torch.randn(1024, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(
            pallas_rand_add,
            (x, 42),
            block_sizes=[1024],
        )
        # Verify shape and dtype are correct
        self.assertEqual(result.shape, x.shape)
        self.assertEqual(result.dtype, x.dtype)
        # The result should differ from x (random values added)
        self.assertFalse(torch.allclose(result, x))
        # All added random values should be in [0, 1), so result >= x and < x + 1
        self.assertTrue(torch.all(result >= x))
        self.assertTrue(torch.all(result < x + 1.0))

    def test_broadcast_mask_size1_first_dim(self) -> None:
        """Mask must not be applied to size-1 broadcast dims (first dim)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def k(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [x.size(0), bias.size(0)],
                device=x.device,
                dtype=x.dtype,
            )
            for tile_m, tile_n in hl.tile(out.size()):
                out[tile_m, tile_n] = x[tile_m, tile_n] + bias[tile_n]
            return out

        x = torch.randn(1, 10, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(10, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(k, (x, bias), block_sizes=[16, 16])
        expected = x + bias
        torch.testing.assert_close(result, expected)

    def test_broadcast_mask_size1_last_dim(self) -> None:
        """Mask must not be applied to size-1 broadcast dims (last dim)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def k(x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> None:
            for tile_m, tile_n in hl.tile(out.size()):
                out[tile_m, tile_n] = x[tile_m, tile_n] + bias[tile_n]

        x = torch.randn(10, 1, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(10, device=DEVICE, dtype=torch.float32)
        out = torch.zeros(10, 10, device=DEVICE, dtype=torch.float32)
        code, _result = code_and_output(k, (x, bias, out), block_sizes=[16, 16])
        expected = x + bias[None, :]
        torch.testing.assert_close(out, expected)

    def test_broadcast_mask_size1_multiple_dims(self) -> None:
        """Mask must not be applied to size-1 broadcast dims (multiple dims)."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def k(x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> None:
            for tile_0, tile_1, tile_2 in hl.tile(out.size()):
                tmp0 = x[tile_0, tile_1, tile_2]
                tmp1 = bias[tile_2].unsqueeze(0).unsqueeze(0)
                out[tile_0, tile_1, tile_2] = tmp0 + tmp1.to(torch.float32)

        x = torch.randn(1, 10, 1, device=DEVICE, dtype=torch.float32)
        bias = torch.arange(10, device=DEVICE, dtype=torch.int32)
        out = torch.zeros(1, 10, 10, device=DEVICE, dtype=torch.float32)
        code, _result = code_and_output(k, (x, bias, out), block_sizes=[1, 16, 16])
        expected = x + bias.float()
        torch.testing.assert_close(out, expected)

    def test_inner_tile_alignment_propagates_to_outer(self) -> None:
        """Inner tile alignment min must propagate to the bounding outer tile."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def k(x: torch.Tensor) -> torch.Tensor:
            M = x.size(0)
            out = torch.empty_like(x)
            m_block = hl.register_block_size(M)
            for tile_outer in hl.tile(M, block_size=m_block):
                for tile_inner in hl.tile(tile_outer.begin, tile_outer.end):
                    out[tile_inner, :] = x[tile_inner, :] * 2
            return out

        args = (torch.randn([1024, 256], device=DEVICE, dtype=torch.bfloat16),)
        spec = k.bind(args).config_spec
        outer_min = spec.block_sizes[0].min_size
        inner_min = spec.block_sizes[1].min_size
        self.assertGreaterEqual(outer_min, inner_min)

    def test_boundary_mask_with_squeezed_leading_dims(self) -> None:
        """Boundary mask generation succeeds when leading dimensions are squeezed."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def high_rank_kernel(x: torch.Tensor) -> torch.Tensor:
            B, H, M, D = x.size()
            out = torch.zeros_like(x)
            for tile_b, tile_h in hl.tile([B, H], block_size=[1, 1]):
                b_idx = tile_b.begin
                h_idx = tile_h.begin
                for tile_m in hl.tile(16, M, block_size=128):
                    slice_x = x[b_idx, h_idx, tile_m, :]
                    out[b_idx, h_idx, tile_m, :] = slice_x
            return out

        B, H, M, D = 2, 8, 250, 128
        x = torch.randn(B, H, M, D, device=DEVICE, dtype=torch.bfloat16)
        _code, result = code_and_output(
            high_rank_kernel, (x,), pallas_loop_type="fori_loop"
        )

        torch.testing.assert_close(result[:, :, 16:, :], x[:, :, 16:, :])

    def test_pallas_0d_tensor_arg(self) -> None:
        """0D tensor arguments shouldn't cause positional argument shift in block specs."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel_with_0d_arg(
            x: torch.Tensor, scalar: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_x, tile_y in hl.tile(
                [x.size(0), x.size(1)], block_size=[128, 128]
            ):
                out[tile_x, tile_y] = (
                    x[tile_x, tile_y] * hl.load(scalar, []) + y[tile_x, tile_y]
                )
            return out

        M, N = 256, 256
        x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
        y = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
        scalar = torch.tensor(2.0, device=DEVICE, dtype=torch.float32)

        from helion.runtime import Config

        config = Config(pallas_loop_type="fori_loop")
        code = kernel_with_0d_arg.bind((x, scalar, y)).to_code(config)

        self.assertIn(
            "_block_spec_info=[((128, 128), (0, 1)), None, ((128, 128), (0, 1)), ((128, 128), (0, 1))]",
            code,
        )


instantiate_parametrized_tests(TestPallas)


@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasIndirectGather(TestCase):
    @staticmethod
    def _config_choices(bound: Any, name: str) -> tuple[object, ...]:
        field = bound.env.config_spec._flat_fields()[name]
        assert isinstance(field, EnumFragment)
        return field.choices

    @staticmethod
    def _gather_2d_kernel(static_shapes: bool = True):
        @helion.kernel(backend="pallas", static_shapes=static_shapes)
        def gather(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), table.size(1)],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b, tile_e in hl.tile([indices.size(0), table.size(1)]):
                out[tile_b, tile_e] = table[indices[tile_b], tile_e]
            return out

        return gather

    @parametrize("static_shapes", (True, False))
    def test_gather_fp32_projects_exact_fields(self, static_shapes: bool) -> None:
        gather = self._gather_2d_kernel(static_shapes=static_shapes)
        table = torch.randn(16, 64, device=DEVICE, dtype=torch.float32)
        indices = torch.randint(0, 16, (256,), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(gather, (indices, table), block_sizes=[128, 64])
        self.assertIn("one_hot", code)
        self.assertEqual(code.count("Precision.DEFAULT"), 3)
        self.assertIn("bitcast_convert_type", code)
        if not static_shapes:
            self.assertIn(".shape[0]", code)
        ref = table.cpu()[indices.long().cpu()].to(device=DEVICE)
        torch.testing.assert_close(result, ref)

    @parametrize("static_shapes", (True, False))
    def test_gather_bf16_skips_highest(self, static_shapes: bool) -> None:
        gather = self._gather_2d_kernel(static_shapes=static_shapes)
        table = torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16)
        indices = torch.randint(0, 16, (256,), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(gather, (indices, table), block_sizes=[128, 64])
        self.assertIn("one_hot", code)
        self.assertEqual(code.count("Precision.DEFAULT"), 2)
        self.assertNotIn("astype(jnp.float32)", code)
        if not static_shapes:
            self.assertIn(".shape[0]", code)
        ref = table.cpu()[indices.long().cpu()].to(device=DEVICE)
        torch.testing.assert_close(result, ref)

    def test_one_hot_projection_preserves_nonfinite_and_signed_zero(self) -> None:
        gather = self._gather_2d_kernel()
        # Row 7 is never read. The earlier writer to row 8 loses a duplicate
        # within the tile. Neither may affect any projected element.
        indices = torch.arange(128, dtype=torch.int32)
        indices[7] = 8
        indices[9] = -119
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                table = torch.randn(128, 128, dtype=dtype)
                table[7, 3] = table[8, 4] = float("nan")
                table[7, 5] = table[8, 9] = float("inf")
                table[9, 7] = -float("inf")
                table[10, 1] = -0.0
                table[11, 2] = torch.finfo(dtype).max
                args = (indices.to(DEVICE), table.to(DEVICE))
                gather_code, rows = code_and_output(
                    gather, args, block_sizes=[128, 128]
                )
                scatter_code, stored = code_and_output(
                    pallas_scatter_store, args[::-1], block_sizes=[128, 128]
                )
                if dtype == torch.float16:
                    # Interpret mode accepts FP16 vector loads and stores.
                    # Mosaic requires the bitcast on the refs themselves.
                    for code, source in (
                        (gather_code, "table"),
                        (scatter_code, "values"),
                    ):
                        self.assertIn(f"{source}.bitcast(jnp.int16)[:, :]", code)
                        self.assertIn("out.bitcast(jnp.int16)[:, :] =", code)
                        self.assertNotIn("jnp.float16", code)
                expected = table.clone()
                expected[7].zero_()
                for actual, ref in ((rows, table[indices.long()]), (stored, expected)):
                    actual = actual.cpu()
                    torch.testing.assert_close(
                        actual, ref, equal_nan=True, rtol=0, atol=0
                    )
                    zeros = ref == 0
                    self.assertTrue(
                        torch.equal(actual[zeros].signbit(), ref[zeros].signbit())
                    )

    @skipIfPallasTpu("Exercises the CPU interpreter's partial pipeline transfers")
    @parametrize("rows,cols", ((128, 129), (131, 255), (131, 128)))
    def test_fp16_projection_partial_tiles(self, rows: int, cols: int) -> None:
        # Neither kernel reads tile.end. The column tail affects both sides
        # of the transfer. With a row tail alone, only the scatter inputs
        # need padding since the output keeps its entire row axis resident.
        bits = torch.arange(rows * cols, dtype=torch.int32).short().reshape(rows, cols)
        table = bits.view(torch.float16)
        indices = torch.arange(rows, dtype=torch.int32) - 1
        gather = self._gather_2d_kernel(static_shapes=False)
        _, gathered = code_and_output(gather, (indices, table), block_sizes=[128, 128])
        _, stored = code_and_output(
            pallas_scatter_store, (table, indices), block_sizes=[128, 128]
        )

        # The negative index must address the logical last row. A padded
        # index of zero must not overwrite the real writer to row zero.
        expected = torch.empty_like(bits)
        expected[indices.long()] = bits
        for actual, ref in ((gathered, bits[indices.long()]), (stored, expected)):
            self.assertEqual(actual.dtype, torch.float16)
            torch.testing.assert_close(actual.view(torch.int16), ref, check_stride=True)

    @parametrize("integer_storage", (True, False))
    def test_fp16_projection_odd_table_and_eight_row_windows(
        self, integer_storage: bool
    ) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def project(table, values, dst):
            out = torch.empty_like(values)
            for m, n in hl.tile(values.shape):
                index = (m.index * 7 + 3) % table.size(0) - table.size(0)
                out[m, n] = table[index, n]
                dst[index, n] = values[m, n]
            return out, dst

        def upload(words):
            if integer_storage:
                return words.to(DEVICE).view(torch.float16)
            return words.view(torch.float16).to(DEVICE)

        # Include words that would be subnormals and NaNs in BF16.
        bits = torch.arange(17 * 128, dtype=torch.int32).short().reshape(17, 128)
        bits[1] = bits[0] + 0x7F80
        bits[2, 0] = -32768
        table = upload(bits)
        values = upload(bits[:16].flip(0))
        # The untouched row must survive the initial in-place copy too.
        stored = bits[0].repeat(17, 1)
        dst = upload(stored.clone())
        indices = (torch.arange(16) * 7 + 3) % 17 - 17
        expected = bits[indices]
        stored[indices] = bits[:16].flip(0)
        _, (out, result) = code_and_output(
            project, (table, values, dst), block_sizes=[8, 128]
        )
        for actual, ref in ((out, expected), (result, stored)):
            self.assertEqual(actual.dtype, torch.float16)
            if integer_storage or actual.device.type == "cpu":
                torch.testing.assert_close(actual.view(torch.int16).cpu(), ref)
            else:
                # A TPU FP16 transfer can canonicalize NaNs. Require the
                # same NaN positions and exact bits everywhere else.
                words = actual.cpu().view(torch.int16)
                nan = ref.view(torch.float16).isnan()
                torch.testing.assert_close(words.view(torch.float16).isnan(), nan)
                torch.testing.assert_close(words[~nan], ref[~nan])

    def test_fp16_projection_integer_storage(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def project(table, values, dst):
            out = torch.empty_like(values)
            for m, n in hl.tile(values.shape):
                index = (m.index * 37 + 13) % values.size(0) - table.size(0)
                out[m, n] = table[index, n]
                dst[index, n] = values[m, n]
            return out, dst

        # Keep the underlying buffers integer from upload through readback.
        # This isolates the kernel from any FP16 canonicalization by XLA.
        # All 65,536 encodings cross both the odd byte and paired row layouts.
        bits = torch.arange(513 * 128, dtype=torch.int32).short().reshape(513, 128)
        values = bits[:512].flip(0)
        dst = torch.full_like(bits, 0x7FFF)
        indices = (torch.arange(512) * 37 + 13) % 512
        expected = dst.clone()
        expected[indices] = values
        args = tuple(x.to(DEVICE).view(torch.float16) for x in (bits, values, dst))
        _, (out, result) = code_and_output(project, args, block_sizes=[128, 128])
        self.assertIs(result, args[2])
        for actual, ref in ((out, bits[indices]), (result, expected)):
            self.assertEqual(actual.dtype, torch.float16)
            torch.testing.assert_close(actual.view(torch.int16).cpu(), ref)

    def test_fp16_projection_scatter_into_a_padded_table(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def permute(table, rows):
            for m, n in hl.tile(table.shape):
                table[rows[m], n] = table[m, n]
            return table

        # The direct read pads the resident table to 32 rows. The scatter
        # in this one program must still count backwards from 17.
        table = torch.arange(17 * 128, dtype=torch.float32).reshape(17, 128).half()
        rows = torch.arange(-1, -18, -1, dtype=torch.int32)
        _, result = code_and_output(
            permute, (table.clone().to(DEVICE), rows.to(DEVICE)), block_sizes=[32, 128]
        )
        self.assertTrue(torch.equal(result.cpu(), table.flip(0)))

    def test_fp16_projection_keeps_masked_rows_in_place(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def copy_rows(table, indices, out):
            for rows, cols in hl.tile([indices.size(0) - 1, table.size(1)]):
                index = indices[rows]
                out[index, cols] = table[index, cols]
            return out

        # The masked lane reads index zero. It must neither displace row
        # zero's writer nor overwrite the original bits of the last row.
        indices = torch.arange(128, dtype=torch.int32)
        indices[-1] = 0
        table = torch.full((128, 128), 1.25, dtype=torch.float16)
        table[0, 0] = -0.0
        initial = torch.full_like(table, -3.5)
        initial[-1, 1] = -0.0
        args = (table.to(DEVICE), indices.to(DEVICE), initial.clone().to(DEVICE))
        _, result = code_and_output(copy_rows, args, block_sizes=[128, 128])
        expected = table.clone()
        expected[-1] = initial[-1]
        self.assertTrue(
            torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16))
        )

    @staticmethod
    def _state_args(
        count: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.arange(count, device=DEVICE, dtype=torch.int32) % 512
        table = torch.empty(
            512,
            3,
            4,
            128,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        return indices, table

    @staticmethod
    def _persistent_state_gather_kernel():
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather_state(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    out[tile_b, :, :, :] = table[indices[tile_b], :, :, :]
            return out

        return gather_state

    @staticmethod
    def _grid_state_gather_kernel():
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather_state(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b in hl.tile(indices.size(0)):
                out[tile_b, :, :, :] = table[indices[tile_b], :, :, :]
            return out

        return gather_state

    @staticmethod
    def _state_roundtrip_kernel():
        @helion.kernel(backend="pallas", static_shapes=True)
        def roundtrip_state(
            indices: torch.Tensor, table: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty(
                [indices.size(0), *table.shape[2:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    selected_indices = hl.load(indices, [tile_b])
                    selected = hl.load(
                        table,
                        [selected_indices, slice(None), slice(None), slice(None)],
                    )
                    state_0 = selected[:, 0, :, :]
                    state_1 = selected[:, 1, :, :]
                    state_2 = selected[:, 2, :, :]
                    out[tile_b, :, :] = state_0 + state_1 + state_2
                    history = hl.arange(3)[None, :, None, None]
                    updated = torch.where(
                        history == 0,
                        state_1[:, None, :, :],
                        torch.where(
                            history == 1,
                            state_2[:, None, :, :],
                            state_0[:, None, :, :],
                        ),
                    )
                    hl.store(
                        table,
                        [selected_indices, slice(None), slice(None), slice(None)],
                        updated,
                    )
            return out, table

        return roundtrip_state

    @skipIfPallasInterpret("grouped HBM DMA requires TPU lowering")
    def test_indirect_access_mode_is_autotuned(self) -> None:
        gather_state = self._persistent_state_gather_kernel()
        indices, table = self._state_args()
        bound = gather_state.bind((indices, table))
        self.assertEqual(
            self._config_choices(bound, "pallas_indirect_access_mode"),
            ("one_hot", "dma"),
        )

        common = {
            "block_sizes": [128],
            "pallas_loop_type": "fori_loop",
            "pallas_load_buffer_count": [1, 2],
        }
        dma_code = bound.to_code(
            helion.Config(**common, pallas_indirect_access_mode="dma")
        )
        one_hot_code = bound.to_code(
            helion.Config(**common, pallas_indirect_access_mode="one_hot")
        )
        self.assertIn("table_gather_buf", dma_code)
        self.assertIn("_prefetch_fori_loads", dma_code)
        self.assertNotIn("one_hot", dma_code)
        self.assertNotIn("table_gather_buf", one_hot_code)
        self.assertIn("one_hot", one_hot_code)

        gather_2d = self._gather_2d_kernel(static_shapes=True)
        matrix = torch.empty(16, 64, device=DEVICE, dtype=torch.bfloat16)
        matrix_indices = torch.arange(128, device=DEVICE, dtype=torch.int32) % 16
        one_hot_only = gather_2d.bind((matrix_indices, matrix))
        self.assertEqual(
            self._config_choices(one_hot_only, "pallas_indirect_access_mode"),
            ("one_hot",),
        )

        oversized_table = torch.empty(
            8192,
            3,
            4,
            128,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        dma_indices = torch.arange(384, device=DEVICE, dtype=torch.int32) % 8192
        dma_only = gather_state.bind((dma_indices, oversized_table))
        self.assertEqual(
            self._config_choices(dma_only, "pallas_indirect_access_mode"), ("dma",)
        )
        self.assertEqual(
            self._config_choices(dma_only, "pallas_loop_type"), ("fori_loop",)
        )
        default_config = dma_only.config_spec.default_config()
        self.assertEqual(default_config.config["pallas_indirect_access_mode"], "dma")
        dma_only_code = dma_only.to_code(default_config)
        self.assertIn("table_gather_buf", dma_only_code)
        self.assertNotIn("one_hot", dma_only_code)

    @skipIfPallasInterpret("grouped HBM DMA copies require TPU lowering")
    def test_fori_indirect_gather_tpu_correctness(self) -> None:
        gather_state = self._persistent_state_gather_kernel()
        indices, table = self._state_args()
        table.normal_()
        code, result = code_and_output(
            gather_state,
            (indices, table),
            block_sizes=[128],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[1, 2],
            pallas_indirect_access_mode="dma",
        )
        self.assertIn("_prefetch_fori_loads", code)
        torch.testing.assert_close(
            result,
            table.cpu()[indices.long().cpu()].to(device=DEVICE),
        )

    @skipIfPallasInterpret("computed grouped HBM DMA requires TPU lowering")
    def test_computed_fori_indirect_gather_tpu_correctness(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather_state(table: torch.Tensor) -> torch.Tensor:
            rows = 32
            out = torch.empty(
                [rows, *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(rows, block_size=8):
                    selected = ((tile_b.index * 3 + 5) % table.size(0)).to(torch.int32)
                    out[tile_b, :, :, :] = hl.load(
                        table,
                        [selected, slice(None), slice(None), slice(None)],
                    )
            return out

        table = torch.randn(
            512,
            3,
            4,
            128,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        _, result = code_and_output(
            gather_state,
            (table,),
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[1],
            pallas_indirect_access_mode="dma",
        )
        indices = (torch.arange(32) * 3 + 5) % table.size(0)
        torch.testing.assert_close(result.cpu(), table.cpu()[indices])

    @skipIfPallasInterpret("grouped HBM DMA requires TPU lowering")
    def test_indirect_roundtrip_uses_shared_state_scratch(self) -> None:
        roundtrip_state = self._state_roundtrip_kernel()
        indices, table = self._state_args()
        bound = roundtrip_state.bind((indices, table))
        self.assertEqual(
            self._config_choices(bound, "pallas_indirect_access_mode"), ("dma",)
        )

        code = bound.to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="fori_loop",
                pallas_load_buffer_count=[1, 2],
            )
        )
        self.assertIn("table_gather_buf", code)
        self.assertNotIn("table_scatter_buf", code)
        self.assertIn("[:, pl.ds(0, 1), :, :]", code)
        self.assertNotIn("_prefetch_fori_loads", code)
        self.assertLess(code.index("_scatter_copy"), code.index("_scatter_wait"))

    @skipIfPallasInterpret("root HBM DMA requires TPU lowering")
    def test_grid_indirect_dma_and_one_hot_routes(self) -> None:
        gather_state = self._grid_state_gather_kernel()
        indices, table = self._state_args()
        bound = gather_state.bind((indices, table))
        dma_code = bound.to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="unroll",
                pallas_indirect_access_mode="dma",
            )
        )
        one_hot_code = bound.to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="unroll",
                pallas_indirect_access_mode="one_hot",
            )
        )
        self.assertIn("table_gather_buf", dma_code)
        self.assertIn("_gather_copy", dma_code)
        self.assertIn("_gather_wait", dma_code)
        self.assertNotIn("table_gather_buf", one_hot_code)
        self.assertIn("one_hot", one_hot_code)

    @skipIfPallasInterpret("root HBM DMA requires TPU lowering")
    def test_grid_indirect_dma_fixed_slices(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def aligned(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), 2, table.size(2), table.size(3)],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b in hl.tile(indices.size(0)):
                out[tile_b, :, :, :] = table[indices[tile_b], 0:2, :, :]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def unaligned(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), table.size(1), table.size(2), 128],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b in hl.tile(indices.size(0)):
                out[tile_b, :, :, :] = table[indices[tile_b], :, :, 1:129]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def strided(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), table.size(1), 2, table.size(3)],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b in hl.tile(indices.size(0)):
                out[tile_b, :, :, :] = table[indices[tile_b], :, 0:2, :]
            return out

        indices, table = self._state_args()
        aligned_code = aligned.bind((indices, table)).to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="unroll",
                pallas_indirect_access_mode="dma",
            )
        )
        wide_table = torch.empty(512, 3, 4, 256, device=DEVICE, dtype=torch.bfloat16)
        unaligned_bound = unaligned.bind((indices[:128], wide_table))
        self.assertEqual(
            self._config_choices(unaligned_bound, "pallas_indirect_access_mode"),
            ("one_hot",),
        )
        self.assertEqual(
            self._config_choices(
                strided.bind((indices[:128], table)), "pallas_indirect_access_mode"
            ),
            ("one_hot",),
        )
        self.assertIn("(128, 2, 4, 128)", aligned_code)
        self.assertIn("table_gather_buf", aligned_code)
        with self.assertRaisesRegex(helion.exc.InvalidConfig, "must be one of"):
            unaligned_bound.to_code(
                helion.Config(
                    block_sizes=[128],
                    pallas_loop_type="unroll",
                    pallas_indirect_access_mode="dma",
                )
            )

    @skipIfPallasInterpret("grouped HBM DMA requires TPU lowering")
    def test_indirect_dma_declines_unsafe_accesses(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def partial(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    out[tile_b, :, :, :] = table[indices[tile_b], :, :, :]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def mixed(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    out[tile_b, :, :, :] = (
                        table[indices[tile_b], :, :, :] + table[0, :, :, :]
                    )
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def eligible_and_mixed(
            indices: torch.Tensor,
            eligible: torch.Tensor,
            mixed_table: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *eligible.shape[1:]],
                dtype=eligible.dtype,
                device=eligible.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    out[tile_b, :, :, :] = (
                        eligible[indices[tile_b], :, :, :]
                        + mixed_table[indices[tile_b], :, :, :]
                        + mixed_table[0, :, :, :]
                    )
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def eligible_and_impossible_one_hot(
            indices: torch.Tensor,
            eligible: torch.Tensor,
            one_hot_only: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *eligible.shape[1:]],
                dtype=eligible.dtype,
                device=eligible.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    fallback = one_hot_only[indices[tile_b], 0]
                    out[tile_b, :, :, :] = (
                        eligible[indices[tile_b], :, :, :]
                        + fallback[:, None, None, None]
                    )
            return out

        _, table = self._state_args()
        partial_indices = torch.arange(384, device=DEVICE, dtype=torch.int32)
        partial_bound = partial.bind((partial_indices, table))
        self.assertEqual(
            self._config_choices(partial_bound, "pallas_indirect_access_mode"),
            ("one_hot", "dma"),
        )
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig, "does not divide scheduler extent"
        ):
            partial_bound.to_code(
                helion.Config(
                    block_sizes=[256],
                    pallas_loop_type="fori_loop",
                    pallas_indirect_access_mode="dma",
                )
            )
        partial_dma_code = partial_bound.to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="fori_loop",
                pallas_indirect_access_mode="dma",
            )
        )
        self.assertIn("table_gather_buf", partial_dma_code)
        self.assertNotIn("one_hot", partial_dma_code)

        indices = torch.arange(128, device=DEVICE, dtype=torch.int32)
        mixed_bound = mixed.bind((indices, table))
        self.assertEqual(
            self._config_choices(mixed_bound, "pallas_indirect_access_mode"),
            ("one_hot",),
        )
        with self.assertRaisesRegex(helion.exc.InvalidConfig, "must be one of"):
            mixed_bound.to_code(
                helion.Config(
                    block_sizes=[128],
                    pallas_loop_type="fori_loop",
                    pallas_indirect_access_mode="dma",
                )
            )

        eligible_table = torch.empty_like(table)
        eligible_and_mixed_bound = eligible_and_mixed.bind(
            (indices, eligible_table, table)
        )
        self.assertEqual(
            self._config_choices(
                eligible_and_mixed_bound, "pallas_indirect_access_mode"
            ),
            ("one_hot", "dma"),
        )
        combined_code = eligible_and_mixed_bound.to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="fori_loop",
                pallas_indirect_access_mode="dma",
            )
        )
        self.assertIn("eligible_gather_buf", combined_code)
        self.assertIn("one_hot", combined_code)

        impossible_one_hot_table = torch.empty(
            4_194_305,
            1,
            device=DEVICE,
            dtype=torch.float32,
        )
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "minimum resident one-hot block.*not eligible for indirect DMA",
        ):
            eligible_and_impossible_one_hot.bind(
                (indices, eligible_table, impossible_one_hot_table)
            )

    @skipIfPallasInterpret("grouped HBM DMA requires TPU lowering")
    def test_indirect_dma_pairs_exact_store_alias(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather_and_store(
            indices: torch.Tensor, table: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0)):
                    selected_indices = hl.load(indices, [tile_b])
                    selected = hl.load(
                        table,
                        [selected_indices, slice(None), slice(None), slice(None)],
                    )
                    out[tile_b, :, :, :] = selected
                    hl.store(
                        table,
                        [selected_indices, slice(None), slice(None), slice(None)],
                        selected,
                    )
            return out, table

        indices, table = self._state_args(128)
        bound = gather_and_store.bind((indices, table))
        self.assertEqual(
            self._config_choices(bound, "pallas_indirect_access_mode"),
            ("one_hot", "dma"),
        )
        code = bound.to_code(
            helion.Config(
                block_sizes=[128],
                pallas_loop_type="fori_loop",
                pallas_load_buffer_count=[1, 2],
                pallas_indirect_access_mode="dma",
            )
        )
        self.assertNotIn("one_hot", code)
        self.assertIn("table_gather_buf", code)
        self.assertNotIn("table_scatter_buf", code)
        self.assertNotIn("_prefetch_fori_loads", code)
        self.assertLess(code.index("_scatter_copy"), code.index("_scatter_wait"))

    def test_indirect_dma_rejects_nested_and_shifted_metadata(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def nested(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for _outer in hl.tile(2, block_size=1):
                    for tile_b in hl.tile(indices.size(0)):
                        out[tile_b, :, :, :] = table[indices[tile_b], :, :, :]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def shifted(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0) - 1, *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for _ in hl.grid(1):
                for tile_b in hl.tile(indices.size(0) - 1):
                    out[tile_b, :, :, :] = table[indices[tile_b + 1], :, :, :]
            return out

        indices, table = self._state_args()
        for kernel in (nested, shifted):
            with self.subTest(kernel=kernel.fn.__name__):
                bound = kernel.bind((indices, table))
                self.assertEqual(
                    self._config_choices(bound, "pallas_indirect_access_mode"),
                    ("one_hot",),
                )

    def test_indirect_gather_rejects_extra_mask(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def masked(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), *table.shape[1:]],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b in hl.tile(indices.size(0)):
                selected = indices[tile_b]
                out[tile_b, :, :, :] = hl.load(
                    table,
                    [selected, slice(None), slice(None), slice(None)],
                    extra_mask=(selected >= 0)[:, None, None, None],
                )
            return out

        indices, table = self._state_args(128)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported, "unsupported by both one-hot and DMA"
        ):
            masked.bind((indices, table))

    @skipIfPallasInterpret("grouped HBM DMA requires TPU lowering")
    def test_fori_rpa_shaped_page_gather_uses_group_dma(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def gather_pages(page_table: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
            batch, pages = page_table.size()
            _, page_size, heads, head_dim = cache.size()
            out = torch.empty(
                (batch, pages, page_size, heads, head_dim),
                dtype=cache.dtype,
                device=cache.device,
            )
            for sequence in hl.grid(batch):
                for page_tile in hl.tile(pages, block_size=4):
                    out[sequence, page_tile, :, :, :] = cache[
                        page_table[sequence, page_tile], :, :, :
                    ]
            return out

        cache = torch.empty(
            64,
            8,
            2,
            128,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        page_table = torch.arange(32, device=DEVICE, dtype=torch.int32).reshape(2, 16)
        code = gather_pages.bind((page_table, cache)).to_code(
            helion.Config(
                pallas_loop_type="fori_loop",
                pallas_load_buffer_count=[1, 2],
                pallas_indirect_access_mode="dma",
            )
        )
        self.assertIn("cache_gather_buf", code)
        self.assertIn("page_table.at[offset_0, pl.ds", code)

    @parametrize("static_shapes", (True, False))
    def test_gather_2d_index_tile(self, static_shapes: bool) -> None:
        """Regression: 2D index tile must contract the last axis, not axis 1."""

        @helion.kernel(backend="pallas", static_shapes=static_shapes)
        def gather(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), indices.size(1), table.size(1)],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b, tile_s, tile_e in hl.tile(
                [indices.size(0), indices.size(1), table.size(1)]
            ):
                out[tile_b, tile_s, tile_e] = table[indices[tile_b, tile_s], tile_e]
            return out

        table = torch.randn(16, 128, device=DEVICE, dtype=torch.bfloat16)
        indices = torch.randint(0, 16, (8, 128), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            gather, (indices, table), block_sizes=[8, 128, 128]
        )
        self.assertIn("one_hot", code)
        if not static_shapes:
            self.assertIn(".shape[0]", code)
        ref = table.cpu()[indices.long().cpu()].to(device=DEVICE)
        torch.testing.assert_close(result, ref)

    @parametrize("static_shapes", (True, False))
    def test_gather_over_vmem_budget_raises(self, static_shapes: bool) -> None:
        """Table above VMEM budget fails fast with a clear message."""
        gather = self._gather_2d_kernel(static_shapes=static_shapes)
        table = torch.randn(65537, 64, device=DEVICE, dtype=torch.float32)
        indices = torch.randint(0, 65537, (256,), device=DEVICE, dtype=torch.int32)
        if static_shapes:
            with self.assertRaisesRegex(
                helion.exc.BackendUnsupported,
                "minimum resident one-hot block.*not eligible for indirect DMA",
            ):
                code_and_output(gather, (indices, table), block_sizes=[128, 64])
        else:
            # Dynamic shape tables bypass static VMEM check
            pass

    def test_gather_selected_block_over_vmem_budget_is_invalid_config(self) -> None:
        """A bad tile is skippable when a smaller legal tile exists."""
        gather = self._gather_2d_kernel(static_shapes=True)
        table = torch.randn(8192, 1024, device=DEVICE, dtype=torch.float32)
        indices = torch.randint(0, 8192, (256,), device=DEVICE, dtype=torch.int32)
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig, "exceeds the .* VMEM threshold"
        ):
            code_and_output(gather, (indices, table), block_sizes=[128, 1024])

    def test_gather_fixed_block_over_vmem_budget_is_unsupported(self) -> None:
        """An oversized fixed tile is a structural backend limitation."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def gather(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [indices.size(0), table.size(1)],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b, tile_e in hl.tile(
                [indices.size(0), table.size(1)],
                block_size=[128, 1024],
            ):
                out[tile_b, tile_e] = table[indices[tile_b], tile_e]
            return out

        table = torch.empty(8192, 1024, device=DEVICE, dtype=torch.float32)
        indices = torch.randint(0, 8192, (256,), device=DEVICE, dtype=torch.int32)
        with self.assertRaisesRegex(
            helion.exc.BackendUnsupported,
            "minimum resident one-hot block.*not eligible for indirect DMA",
        ):
            gather.bind((indices, table))

    @parametrize("static_shapes", (True, False))
    def test_gather_vmem_budget_uses_block_size(self, static_shapes: bool) -> None:
        """Tiling broadcast dims shrinks the VMEM block.

        Full table is over the threshold but the resident block after tiling
        the broadcast dim fits, so the check must pass.
        """
        gather = self._gather_2d_kernel(static_shapes=static_shapes)
        # Full table = 8192 * 1024 * 4 = 32 MiB (over the 16 MiB limit).
        # Resident VMEM block with BE=256 = 8192 * 256 * 4 = 8 MiB, fits.
        table = torch.randn(8192, 1024, device=DEVICE, dtype=torch.float32)
        indices = torch.randint(0, 8192, (256,), device=DEVICE, dtype=torch.int32)
        code_and_output(gather, (indices, table), block_sizes=[128, 256])

    @parametrize("static_shapes", (True, False))
    def test_gather_int32_table_uses_select_reduce(self, static_shapes: bool) -> None:
        """Gather on int32 tables uses select-reduce instead of dot."""
        gather = self._gather_2d_kernel(static_shapes=static_shapes)
        table = torch.randint(0, 100, (16, 64), device=DEVICE, dtype=torch.int32)
        indices = torch.randint(0, 16, (256,), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(gather, (indices, table), block_sizes=[128, 64])
        self.assertIn("one_hot", code)
        self.assertIn("dtype=jnp.int32", code)
        self.assertNotIn("dot_general", code)
        ref = table.cpu()[indices.long().cpu()].to(device=DEVICE)
        torch.testing.assert_close(result, ref)

    @parametrize("static_shapes", (True, False))
    def test_gather_int32_5d_table_broadcasts_mask(self, static_shapes: bool) -> None:
        """Gather on higher-rank int32 tables broadcasts the select mask."""

        @helion.kernel(backend="pallas", static_shapes=static_shapes)
        def gather(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [
                    indices.size(0),
                    table.size(1),
                    table.size(2),
                    table.size(3),
                    table.size(4),
                ],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_b, tile_i, tile_j, tile_k, tile_l in hl.tile(
                [
                    indices.size(0),
                    table.size(1),
                    table.size(2),
                    table.size(3),
                    table.size(4),
                ]
            ):
                out[tile_b, tile_i, tile_j, tile_k, tile_l] = table[
                    indices[tile_b], tile_i, tile_j, tile_k, tile_l
                ]
            return out

        table = torch.randint(0, 100, (8, 2, 4, 4, 8), device=DEVICE, dtype=torch.int32)
        indices = torch.randint(0, 8, (8,), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            gather,
            (indices, table),
            block_sizes=[8, 2, 4, 4, 8],
        )
        self.assertEqual(code.count("expand_dims"), 4)
        self.assertNotIn("dot_general", code)
        ref = table.cpu()[indices.long().cpu()].to(device=DEVICE)
        torch.testing.assert_close(result, ref)

    @parametrize("static_shapes", (True, False))
    def test_gather_1d_index_bumps_block_to_tpu_alignment(
        self, static_shapes: bool
    ) -> None:
        """Block size on a 1D int32 index must be bumped to 128."""
        gather = self._gather_2d_kernel(static_shapes=static_shapes)
        table = torch.randn(1024, 256, device=DEVICE, dtype=torch.bfloat16)
        indices = torch.randint(0, 1024, (1024,), device=DEVICE, dtype=torch.int32)
        # If the bump didn't happen, the generated code would slice with
        # `pl.ds(offset_0, 8)`. That string must not appear.
        code, result = code_and_output(gather, (indices, table), block_sizes=[8, 64])
        self.assertNotIn("pl.ds(offset_0, 8)", code)
        ref = table.cpu()[indices.long().cpu()].to(device=DEVICE)
        torch.testing.assert_close(result, ref, rtol=1e-2, atol=1e-2)

    @parametrize("static_shapes", (True, False))
    def test_gather_mid_dim_3d_float(self, static_shapes: bool) -> None:
        """Float gather on mid dim of a 3D table emits moveaxis."""

        @helion.kernel(backend="pallas", static_shapes=static_shapes)
        def gather(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [table.size(0), indices.size(0), table.size(2)],
                dtype=table.dtype,
                device=table.device,
            )
            for tile_a, tile_b, tile_c in hl.tile(
                [table.size(0), indices.size(0), table.size(2)]
            ):
                out[tile_a, tile_b, tile_c] = table[tile_a, indices[tile_b], tile_c]
            return out

        table = torch.randn(8, 16, 32, device=DEVICE, dtype=torch.bfloat16)
        indices = torch.randint(0, 16, (64,), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            gather, (indices, table), block_sizes=[8, 64, 32]
        )
        self.assertIn("dot_general", code)
        self.assertIn("moveaxis", code)
        torch.testing.assert_close(result, table[:, indices.long(), :])

    @parametrize("static_shapes", (True, False))
    def test_gather_mid_dim_2d_index(self, static_shapes: bool) -> None:
        """Float gather with 2D index on mid dim exercises full moveaxis formula."""

        @helion.kernel(backend="pallas", static_shapes=static_shapes)
        def gather(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            A, _, C = table.size(0), table.size(1), table.size(2)
            B, S = indices.size(0), indices.size(1)
            out = torch.empty([A, B, S, C], dtype=table.dtype, device=table.device)
            for tile_a, tile_b, tile_s, tile_c in hl.tile([A, B, S, C]):
                out[tile_a, tile_b, tile_s, tile_c] = table[
                    tile_a, indices[tile_b, tile_s], tile_c
                ]
            return out

        table = torch.randn(4, 8, 16, device=DEVICE, dtype=torch.bfloat16)
        indices = torch.randint(0, 8, (2, 4), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(
            gather, (indices, table), block_sizes=[4, 2, 4, 16]
        )
        self.assertIn("dot_general", code)
        self.assertIn("moveaxis", code)
        torch.testing.assert_close(result, table[:, indices.long(), :])


instantiate_parametrized_tests(TestPallasIndirectGather)


# Module-level so Helion lifts it into a host-wrapper torch.tensor([...]) kernel
# arg (see test_jax_fn_lifted_constant).
_JAXFN_LIFTED_CONST = 0.5


@skipUnlessPallas("JAX/Pallas TPU not available")
@instantiate_parametrized_tests
class TestPallasJaxFn(TestCase):
    """End-to-end tests for the ``Kernel.jax_fn`` pure-JAX export path.

    Covers all three ``pallas_loop_type`` flavours plus a multi-kernel
    composition test, each exercising the kernel inside a ``jax.jit``
    boundary with non-trivial pure-JAX prologue / epilogue around it.
    """

    def _import_jax(self) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp

        return jax, jnp

    def test_jax_fn_emit_pipeline_with_x64(self) -> None:
        """jax_fn drives an emit_pipeline kernel under JAX x64 and ``jax.jit``."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(
                block_sizes=[128, 128], pallas_loop_type="emit_pipeline"
            ),
        )
        def add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        jax_kernel = add_kernel.jax_fn

        @jax.jit
        def f(a: Any, b: Any, scale: float) -> Any:
            # prologue (pure jax)
            a = a * scale
            b = jnp.tanh(b)
            # kernel
            c = jax_kernel(a, b)
            # epilogue (pure jax)
            return jnp.sum(c) + jnp.mean(c) * 0.5

        a = jnp.ones((128, 128), dtype=jnp.float32)
        b = jnp.full((128, 128), 0.5, dtype=jnp.float32)
        scale = 2.0

        # Applications may enable x64 globally before tracing Helion kernels.
        # Pallas indices must remain int32 without changing that setting.
        with jax.enable_x64(True):
            result = float(f(a, b, scale))
            self.assertTrue(jax.config.jax_enable_x64)

        # Reference: same prologue/epilogue, eager addition
        ref_a = a * scale
        ref_b = jnp.tanh(b)
        ref_c = ref_a + ref_b
        ref = float(jnp.sum(ref_c) + jnp.mean(ref_c) * 0.5)
        self.assertAlmostEqual(result, ref, places=2)

    def test_jax_fn_lifted_constant(self) -> None:
        """jax_fn handles a Python float constant that Helion lifts into a
        host-wrapper ``torch.tensor([...])`` kernel arg (regression: the launcher
        assumed every tensor arg was a ``_JaxExportTensor`` -> AttributeError
        ``_jax_arr``)."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128]),
        )
        def thresh_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                v = x[tile]
                out[tile] = torch.where(v > _JAXFN_LIFTED_CONST, v, 0.0)
            return out

        f = jax.jit(thresh_kernel.jax_fn)
        a = (jnp.arange(128 * 128, dtype=jnp.float32) / (128 * 128)).reshape(128, 128)
        result = jax.block_until_ready(f(a))
        ref = jnp.where(a > _JAXFN_LIFTED_CONST, a, 0.0)
        self.assertTrue(bool(jnp.allclose(result, ref, atol=1e-5)))

    def test_jax_fn_unroll(self) -> None:
        """jax_fn drives an unroll kernel inside ``jax.jit``."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128], pallas_loop_type="unroll"),
        )
        def relu_add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = torch.relu(x[tile]) + y[tile]
            return out

        jax_kernel = relu_add_kernel.jax_fn

        @jax.jit
        def f(a: Any, b: Any) -> Any:
            a = a - 0.25
            b = b * b
            c = jax_kernel(a, b)
            return jnp.sum(c * c)

        a = jnp.linspace(-1.0, 1.0, 128 * 128, dtype=jnp.float32).reshape((128, 128))
        b = jnp.full((128, 128), 0.3, dtype=jnp.float32)

        result = float(f(a, b))

        ref_a = a - 0.25
        ref_b = b * b
        ref_c = jnp.maximum(ref_a, 0.0) + ref_b
        ref = float(jnp.sum(ref_c * ref_c))
        self.assertAlmostEqual(result, ref, places=1)

    def test_jax_fn_fori_loop(self) -> None:
        """jax_fn drives a fori_loop kernel inside ``jax.jit``."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128], pallas_loop_type="fori_loop"),
        )
        def mul_add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                for tile_n in hl.tile(x.size(1)):
                    out[tile_m, tile_n] = x[tile_m, tile_n] * 1.5 + y[tile_m, tile_n]
            return out

        jax_kernel = mul_add_kernel.jax_fn

        @jax.jit
        def f(a: Any, b: Any) -> Any:
            a = a * 0.5 + 1.0
            b = jnp.exp(b * 0.1)
            c = jax_kernel(a, b)
            return jnp.mean(c)

        a = jnp.full((128, 128), 2.0, dtype=jnp.float32)
        b = jnp.zeros((128, 128), dtype=jnp.float32)

        result = float(f(a, b))

        ref_a = a * 0.5 + 1.0
        ref_b = jnp.exp(b * 0.1)
        ref_c = ref_a * 1.5 + ref_b
        ref = float(jnp.mean(ref_c))
        self.assertAlmostEqual(result, ref, places=2)

    def test_jax_fn_multi_kernel_in_one_jit(self) -> None:
        """A single ``jax.jit`` function uses two distinct Helion kernels."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128]),
        )
        def add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128]),
        )
        def mul_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] * y[tile]
            return out

        add_jax = add_kernel.jax_fn
        mul_jax = mul_kernel.jax_fn

        @jax.jit
        def f(a: Any, b: Any, c: Any) -> Any:
            # prologue
            a = a + 1.0
            # first kernel: a + b
            ab = add_jax(a, b)
            # middle pure-jax transform
            ab = jnp.tanh(ab)
            # second kernel: (tanh result) * c
            out = mul_jax(ab, c)
            # epilogue
            return jnp.sum(out)

        a = jnp.full((128, 128), 0.5, dtype=jnp.float32)
        b = jnp.full((128, 128), 0.25, dtype=jnp.float32)
        c = jnp.full((128, 128), 2.0, dtype=jnp.float32)

        result = float(f(a, b, c))

        ref_a = a + 1.0
        ref_ab = jnp.tanh(ref_a + b)
        ref_out = ref_ab * c
        ref = float(jnp.sum(ref_out))
        self.assertAlmostEqual(result, ref, places=2)

    @parametrize("static_shapes", (True, False))
    def test_jax_fn_local_output_writeback(self, static_shapes: bool) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=[]),
        )
        def write_three(x: torch.Tensor):
            y = torch.full((4,), -73, dtype=x.dtype, device=x.device)
            view = y.reshape(2, 2)
            z = torch.empty((4,), dtype=x.dtype, device=x.device)
            z = torch.full((4,), -73, dtype=x.dtype, device=x.device)
            annotated: torch.Tensor = torch.empty((3,), dtype=x.dtype, device=x.device)
            initialized: torch.Tensor = torch.full_like(x, -73)
            for t in hl.tile(3, block_size=1):
                y[t] = 17
                z[t] = 17
                annotated[t] = 17
                initialized[t] = 17
            return view, z, annotated, initialized, y[:3], view.T

        x = torch.ones(4, device=DEVICE, dtype=torch.int32)
        expected = torch.tensor([17, 17, 17, -73], dtype=x.dtype)
        for result in write_three(x):
            torch.testing.assert_close(
                result.cpu().flatten(), expected[: result.numel()]
            )
        a = jnp.ones(4, dtype=jnp.int32)
        for call in (write_three.jax_fn, jax.jit(write_three.jax_fn)):
            for result in call(a):
                self.assertEqual(
                    result.flatten().tolist(), expected[: result.size].tolist()
                )

    def test_jax_fn_chunks_of_unnamed_local_output(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            left, right = torch.full_like(x, -73).chunk(2, dim=0)
            for _ in hl.grid(1):
                left[1, :] = x[0, :]
                right[0, :] = left[1, :] + 1
            return left, right

        compiled = jax.jit(update.jax_fn)
        for rows in (4, 5):
            x = torch.arange(rows * 128, device=DEVICE, dtype=torch.int32).reshape(
                rows, 128
            )
            expected = torch.full_like(x, -73).chunk(2, dim=0)
            expected[0][1] = x[0]
            expected[1][0] = x[0] + 1
            torch.testing.assert_close(update(x), expected)
            for call in (update.jax_fn, compiled):
                result = call(jnp.asarray(x.cpu().numpy()))
                for actual, ref in zip(result, expected, strict=True):
                    self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_transposed_local_output_across_grids(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            y = torch.full((128, 8), -73, dtype=x.dtype, device=x.device)
            source = y.T
            dest = y.t()
            # Only the strides distinguish the square's last two axes.
            # The leading singleton axes have identical sizes and strides.
            square = y[None, None, :8, :]
            out = torch.empty_like(source)
            for _ in hl.grid(1):
                dest[1, :] = x[0, :]
            for _ in hl.grid(1):
                out[:, :] = source[:, :] + 1
            return (
                y,
                torch.t(y),
                out,
                y.swapdims(0, -1),
                torch.swapaxes(input=square, axis0=-2, axis1=-1),
            )

        x = torch.arange(8 * 128, device=DEVICE, dtype=torch.int32).reshape(8, 128)
        y = torch.full_like(x.T, -73)
        y[:, 1] = x[0]
        expected = (y, y.T, y.T + 1, y.T, y[:8].T[None, None])
        torch.testing.assert_close(update(x), expected)
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            result = call(jnp.asarray(x.cpu().numpy()))
            for actual, ref in zip(result, expected, strict=True):
                self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_permuted_local_output_across_grids(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x):
            y = torch.full_like(x, -73)
            view = y.permute(1, -1, 0)
            source = torch.transpose(y, 0, 1)
            out = torch.empty_like(source)
            for _ in hl.grid(1):
                view[:, :, 1] = x[0, :, :]
            for _ in hl.grid(1):
                out[:, :, :] = source[:, :, :] + 1
            return y, y.transpose(0, 1), out, y.mT, torch.moveaxis(y, 0, -1)

        x = torch.arange(3 * 8 * 128, device=DEVICE, dtype=torch.int32).reshape(
            3, 8, 128
        )
        y = torch.full_like(x, -73)
        y[1] = x[0]
        expected = (
            y,
            y.transpose(0, 1),
            y.transpose(0, 1) + 1,
            y.mT,
            y.permute(1, 2, 0),
        )
        torch.testing.assert_close(update(x), expected)
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            result = call(jnp.asarray(x.cpu().numpy()))
            for actual, ref in zip(result, expected, strict=True):
                self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_preserves_views_and_reshape_copies(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def write(x):
            y = torch.full_like(x, -1)
            z = torch.empty_like(x)
            saved = y[:, :2].reshape(-1)
            live = y[::2, :].view(4, 128)
            alias = z.reshape(2, -1)
            for t in hl.tile(8, block_size=8):
                y[t, :] = x[t, :] + 1
                z[t, :] = x[t, :] + 2
            return saved, live, alias

        x = torch.arange(1024, device=DEVICE, dtype=torch.float32).reshape(8, 128)
        expected = (
            torch.full_like(x[:, :2], -1).flatten(),
            x[::2] + 1,
            x.reshape(2, -1) + 2,
        )
        torch.testing.assert_close(write(x), expected)
        for call in (write.jax_fn, jax.jit(write.jax_fn)):
            actual = call(jnp.arange(1024, dtype=jnp.float32).reshape(8, 128))
            for result, ref in zip(actual, expected, strict=True):
                self.assertEqual(result.tolist(), ref.cpu().tolist())

    def test_jax_fn_dtype_views_share_writes_in_both_directions(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x, y):
            live = x.view(torch.int32)
            words = y.view(torch.int32)
            for t in hl.tile(128, block_size=128):
                x[t] += 1.0
                words[t] = 1065353216
            return live, x.view(torch.int16), y

        x = torch.zeros(128, device=DEVICE)
        ones = torch.ones_like(x)
        expected = (ones.view(torch.int32), ones.view(torch.int16), ones)
        torch.testing.assert_close(update(x.clone(), x.clone()), expected)
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            a = jnp.zeros(128, dtype=jnp.float32)
            actual = call(a, a)
            for result, ref in zip(actual, expected, strict=True):
                self.assertEqual(result.dtype, jnp.dtype(ref.cpu().numpy().dtype))
                self.assertEqual(result.tolist(), ref.cpu().tolist())

    @parametrize("static_shapes", [True, False])
    def test_jax_fn_base_and_dtype_view_share_one_output(
        self, static_shapes: bool
    ) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=[]),
        )
        def update(x):
            words = x.view(torch.int32)
            for _ in hl.grid(1):
                x[0, :] = 1.0
                words[1, :] = 1073741824
                x[2, :] = x[1, :] + 3.0
                # Restoring the original bits is a write too.
                words[2, :] = 0
                x[3, :] = x[1, :] + x[2, :]
            return x, words

        x = torch.zeros(4, 128, device=DEVICE)
        expected = x.clone()
        expected[0] = 1
        expected[1] = expected[3] = 2
        refs = (expected, expected.view(torch.int32))
        torch.testing.assert_close(update(x), refs)
        torch.testing.assert_close(x, expected)
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            result = call(jnp.zeros(x.shape, dtype=jnp.float32))
            for actual, ref in zip(result, refs, strict=True):
                self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_overlapping_siblings_of_local_output(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x):
            out = torch.full_like(x, -73)
            left = out[:2]
            right = out[1:].view(torch.int32)
            for _ in hl.grid(1):
                left[1, :] = 1.0
                right[1, :] = right[0, :] + 8388608
            return out

        x = torch.zeros(3, 128, device=DEVICE)
        expected = torch.full_like(x, -73)
        expected[1] = 1
        expected[2] = 2
        torch.testing.assert_close(update(x), expected)
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            actual = call(jnp.zeros(x.shape, dtype=jnp.float32))
            self.assertEqual(actual.tolist(), expected.cpu().tolist())

    def test_jax_fn_siblings_survive_rebinding_the_allocation(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x):
            buf = torch.full_like(x, -73)
            left = buf[:2]
            right = buf[2:]
            buf = x
            for _ in hl.grid(1):
                left[0, :] = 1.0
                right[0, :] = 2.0
            return left, right

        x = torch.zeros(4, 128, device=DEVICE)
        expected = torch.full_like(x, -73)
        expected[0] = 1
        expected[2] = 2
        refs = (expected[:2], expected[2:])
        torch.testing.assert_close(update(x), refs)
        torch.testing.assert_close(x, torch.zeros_like(x))
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            result = call(jnp.zeros(x.shape, dtype=jnp.float32))
            for actual, ref in zip(result, refs, strict=True):
                self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_saves_unpacked_allocation_before_rebinding(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            buf, other = torch.full_like(x, -73), x
            left = buf[:2]
            right = buf[2:]
            buf = other
            for _ in hl.grid(1):
                left[0, :] = 1.0
                right[0, :] = 2.0
            return left, right, buf

        x = torch.zeros(4, 128, device=DEVICE)
        expected = torch.full_like(x, -73)
        expected[0] = 1
        expected[2] = 2
        refs = expected[:2], expected[2:], torch.zeros_like(x)
        torch.testing.assert_close(update(x), refs)
        result = jax.jit(update.jax_fn)(jnp.zeros(x.shape, dtype=jnp.float32))
        for actual, ref in zip(result, refs, strict=True):
            self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_saves_starred_allocation_before_rebinding(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            first, *buffers, other = x, x, (torch.full_like(x, -73), x), x
            left = buffers[1][0][:2]
            right = buffers[1][0][2:]
            buffers = [first, other]
            for _ in hl.grid(1):
                left[0, :] = 1.0
                right[0, :] = 2.0
            return left, right, buffers[0]

        x = torch.zeros(4, 128, device=DEVICE)
        expected = torch.full_like(x, -73)
        expected[0] = 1
        expected[2] = 2
        refs = expected[:2], expected[2:], torch.zeros_like(x)
        torch.testing.assert_close(update(x), refs)
        result = jax.jit(update.jax_fn)(jnp.zeros(x.shape, dtype=jnp.float32))
        for actual, ref in zip(result, refs, strict=True):
            self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_writes_through_an_expanded_view(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            rows = x.expand(2, 128)
            previous = torch.empty_like(rows)
            for _ in hl.grid(1):
                rows[1, :] = 2.0
            for t in hl.tile(2, block_size=4):
                previous[t, :] = hl.atomic_add(rows, [t, slice(None)], 1.0)
            return x, rows, previous

        x = torch.zeros(1, 128, device=DEVICE)
        # Both live lanes address the same storage. The second sees
        # the first's update and the two padding lanes do nothing.
        expected = torch.full_like(x, 4)
        old = torch.cat((torch.full_like(x, 2), torch.full_like(x, 3)))
        refs = expected, expected.expand(2, 128), old
        torch.testing.assert_close(update(x), refs)
        torch.testing.assert_close(x, expected)
        result = jax.jit(update.jax_fn)(jnp.zeros(x.shape, dtype=jnp.float32))
        for actual, ref in zip(result, refs, strict=True):
            self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_selected_expanded_rows_write_back_to_owner(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            rows = x.expand(2, 256)
            row = rows[1]
            words = rows.view(torch.int32)
            odd = words[0, 1::2]
            # Neither selection has a zero stride. Each launch sees
            # just that selection, and the other row must stay live.
            for _ in hl.grid(1):
                row[:] = 2.0
            for _ in hl.grid(1):
                odd[:] = 1065353216
            return x, rows, row

        x = torch.zeros(1, 256, device=DEVICE)
        expected = torch.full_like(x, 2)
        expected[:, 1::2] = 1
        refs = expected, expected.expand(2, 256), expected[0]
        torch.testing.assert_close(update(x), refs)
        for call in (update.jax_fn, jax.jit(update.jax_fn)):
            result = call(jnp.zeros(x.shape, dtype=jnp.float32))
            for actual, ref in zip(result, refs, strict=True):
                self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_jax_fn_saves_input_before_rebinding_across_grids(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            left = x[:2]
            right = x[2:]
            x = torch.full_like(x, -73)
            for _ in hl.grid(1):
                left[0, :] = 1.0
                right[0, :] = 2.0
            for _ in hl.grid(1):
                left[1, :] = right[0, :] + 1
            return left.flatten(), right, x

        x = torch.zeros(4, 128, device=DEVICE)
        expected = x.clone()
        expected[0] = 1
        expected[1] = 3
        expected[2] = 2
        refs = expected[:2].flatten(), expected[2:], torch.full_like(x, -73)
        torch.testing.assert_close(update(x), refs)
        torch.testing.assert_close(x, expected)
        result = jax.jit(update.jax_fn)(jnp.zeros(x.shape, dtype=jnp.float32))
        for actual, ref in zip(result, refs, strict=True):
            self.assertEqual(actual.tolist(), ref.cpu().tolist())

    def test_writable_reshape_switches_between_view_and_copy(self) -> None:
        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x):
            flat = x.reshape(-1)
            for _ in hl.grid(1):
                x[1, :] = 1.0
                flat[0] = 2.0
            return x, flat

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def imported(x):
            flat = reshape(x, (-1,))
            for _ in hl.grid(1):
                x[1, :] = 1.0
                flat[0] = 2.0
            return x, flat

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def saved_method(x):
            method = x.reshape
            flat = method(-1)
            for _ in hl.grid(1):
                x[1, :] = 1.0
                flat[0] = 2.0
            return x, flat

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def saved_function(x):
            function = reshape
            flat = function(x, (-1,))
            for _ in hl.grid(1):
                x[1, :] = 1.0
                flat[0] = 2.0
            return x, flat

        base = torch.zeros(3, 128, device=DEVICE)
        transposed = torch.zeros(128, 3, device=DEVICE).T
        for kernel in (update, imported, saved_method, saved_function):
            first, second = (
                (transposed, base) if kernel is saved_method else (base, transposed)
            )
            for sample in (first, second, first):
                expected = sample.clone()
                flat = expected.reshape(-1)
                expected[1] = 1
                flat[0] = 2
                torch.testing.assert_close(kernel(sample.clone()), (expected, flat))

    def test_jax_fn_wider_word_view_of_prefix(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x):
            # Only the selected prefix has a whole number of int32 words.
            words = x[0, :4].view(torch.int32)
            for _ in hl.grid(1):
                x[1, :] = 1
                words[0] = 0
            return x

        x = torch.full((2, 5), 3, dtype=torch.int8, device=DEVICE)
        expected = x.clone()
        expected[1] = 1
        expected[0, :4] = 0
        torch.testing.assert_close(update(x), expected)
        actual = jax.jit(update.jax_fn)(jnp.full(x.shape, 3, dtype=jnp.int8))
        self.assertEqual(actual.tolist(), expected.cpu().tolist())

    @skipIfPallasTpu("One-element tensor bounds tested under the interpreter")
    def test_jax_tensor_grid_needs_concrete_bound(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x, end):
            for t in hl.tile(end, block_size=128):
                x[t] += 1
            return x

        args = (
            torch.zeros(256, device=DEVICE),
            torch.tensor([3], device=DEVICE, dtype=torch.int32),
        )
        with self.assertRaisesRegex(NotImplementedError, "tensor-valued root"):
            update.bind(args).to_code(
                options=helion.OutputCodeOptions(allow_helion_deps=False, jax_fn=True)
            )
        x = jnp.zeros(256, dtype=jnp.float32)
        end = jnp.array([3], dtype=jnp.int32)
        self.assertEqual(update.jax_fn(x, end).tolist(), [1] * 3 + [0] * 253)
        with self.assertRaisesRegex(NotImplementedError, "concrete root loop bound"):
            jax.jit(update.jax_fn)(x, end)

    def test_jax_fn_rebinds_inplace_output(self) -> None:
        """A mutated input must surface as a new JAX value after launch."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128]),
        )
        def increment_inplace(x: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + 1.0
            return x

        f = jax.jit(increment_inplace.jax_fn)
        x = jnp.zeros((128, 128), dtype=jnp.float32)
        result = jax.block_until_ready(f(x))
        self.assertTrue(bool(jnp.all(result == 1.0)))

    def test_jax_fn_consecutive_writes(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def update(x: torch.Tensor, n: int):
            out = torch.full_like(x, -1)
            for t in hl.tile(n, block_size=128):
                out[t] = x[t] + 1
            for t in hl.tile(x.size(0), block_size=128):
                out[t] += 2
            return out

        x = torch.arange(256, device=DEVICE, dtype=torch.int32)
        call = jax.jit(update.jax_fn, static_argnums=(1,))
        for n in (128, 0, 256):
            expected = torch.ones_like(x)
            expected[:n] = x[:n] + 3
            torch.testing.assert_close(update(x, n), expected)
            self.assertEqual(
                call(jnp.arange(256, dtype=jnp.int32), n).tolist(),
                expected.cpu().tolist(),
            )

    def test_jax_fn_rebinds_reshaped_output_to_base(self) -> None:
        """A launch through an output view must update the returned base."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128]),
        )
        def write_through_view(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            out_view = out.reshape(x.size(0), 1, x.size(1))
            x_view = x.reshape(x.size(0), 1, x.size(1))
            for tile_m in hl.tile(x.size(0)):
                out_view[tile_m, :, :] = x_view[tile_m, :, :] + 1.0
            return out

        f = jax.jit(write_through_view.jax_fn)
        x = jnp.zeros((128, 128), dtype=jnp.float32)
        result = jax.block_until_ready(f(x))
        self.assertTrue(bool(jnp.all(result == 1.0)))

    def test_jax_fn_slices_ds_padded_output(self) -> None:
        """An output-only tensor padded for dynamic row slices returns its unpadded shape."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[16, 128], pallas_loop_type="fori_loop"),
        )
        def add_one_per_group(x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(0), x.size(1), dtype=x.dtype, device=x.device)
            for g in hl.grid(offsets.size(0) - 1):
                for tile_m in hl.tile(offsets[g], offsets[g + 1]):
                    for tile_n in hl.tile(x.size(1)):
                        out[tile_m, tile_n] = x[tile_m, tile_n] + 1.0
            return out

        f = jax.jit(add_one_per_group.jax_fn)
        x = jnp.arange(40 * 128, dtype=jnp.float32).reshape(40, 128)
        offsets = jnp.asarray([0, 5, 5, 23, 40], dtype=jnp.int32)
        result = jax.block_until_ready(f(x, offsets))
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(bool(jnp.all(result == x + 1.0)))

    @contextlib.contextmanager
    def _standalone_module(self, code: str) -> Iterator[types.ModuleType]:
        name = f"_precompiled_{self._testMethodName}"
        module = types.ModuleType(name)
        sys.modules[name] = module
        try:
            exec(compile(code, name, "exec"), module.__dict__)
            yield module
        finally:
            sys.modules.pop(name, None)

    def test_jax_standalone_preserves_unvisited_grid_panels(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def update(x: torch.Tensor) -> torch.Tensor:
            for i in hl.grid(1, x.size(0), 2):
                x[i, :, :] = x[i, :, :] + 1
            return x

        sample = torch.zeros(6, 8, 128, device=DEVICE)
        code = update.bind((sample,)).to_code(
            options=helion.OutputCodeOptions(allow_helion_deps=False, jax_fn=True)
        )
        with self._standalone_module(code) as module:
            x = jnp.arange(sample.numel(), dtype=jnp.float32).reshape(sample.shape)
            out = jax.block_until_ready(jax.jit(module.update)(x))
            self.assertTrue(bool(jnp.all(out == x.at[1::2].add(1))))

    def test_jax_standalone_rechecks_a_dynamic_prefix(self) -> None:
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas", static_shapes=False, config=helion.Config(block_sizes=[])
        )
        def copy(x, out):
            for t in hl.tile(out.size(0), block_size=128):
                out[t] = x[t.index]
            return out

        # An ordinary cached launch knows the prefix fits. The exported
        # function can be called at other sizes without Helion dispatch.
        args = (
            torch.arange(512, device=DEVICE, dtype=torch.float32),
            torch.zeros(384, device=DEVICE),
        )
        bound = copy.bind(args)
        torch.testing.assert_close(copy(*args), args[0][:384])
        code = bound.to_code(
            options=helion.OutputCodeOptions(allow_helion_deps=False, jax_fn=True)
        )
        with self._standalone_module(code) as module:
            x = jnp.arange(135, dtype=jnp.float32)
            out = jax.jit(module.copy)(x, jnp.zeros(384, dtype=x.dtype))
            self.assertTrue(bool(jnp.all(out == jnp.minimum(jnp.arange(384), 134))))

    def test_jax_standalone_captures_inplace_scratch_and_output_only(self) -> None:
        """Metadata capture mirrors the launcher's output-only return contract."""
        jax, jnp = self._import_jax()

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[128, 128]),
        )
        def mutate_and_scale(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                scratch[tile] = x[tile] + 1.0
                out[tile] = scratch[tile] * 2.0
            return out

        sample = torch.zeros(128, 128, device=DEVICE)
        code = mutate_and_scale.bind((sample, torch.empty_like(sample))).to_code(
            options=helion.OutputCodeOptions(
                allow_helion_deps=False,
                jax_fn=True,
            )
        )
        with self._standalone_module(code) as module:
            x = jnp.zeros((128, 128), dtype=jnp.float32)
            out = jax.block_until_ready(
                jax.jit(module.mutate_and_scale)(x, jnp.empty_like(x))
            )
            self.assertTrue(bool(jnp.all(out == 2.0)))


@onlyBackends(["pallas"])
def test_a_narrow_scalar_power_rounded_to_one_preserves_rows():
    @helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
    def power(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=128):
            out[t] = (1.001 ** x[t]).sum()
        return out

    x = torch.ones(128, device=DEVICE, dtype=torch.bfloat16)
    code, result = code_and_output(power, (x,))
    torch.testing.assert_close(result, torch.full_like(x, 128), rtol=0, atol=0)
    # The interpreter also accepts a scalar bf16 comparison. Mosaic needs
    # the sum to stay in fp32 until after the check for a zero result.
    assert re.search(r"jnp\.sum\(\w+, axis=0, dtype=jnp\.float32\)", code)


@onlyBackends(["pallas"])
def test_rounded_decimal_point_uses_division():
    @helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
    def rnd(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=128):
            out[t] = torch.round(x[t], decimals=2)
        return out

    x = torch.full((128,), 0.15, device=DEVICE)
    torch.testing.assert_close(rnd(x), torch.round(x, decimals=2), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
