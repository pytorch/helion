from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import operator
import os
import re
import tempfile
from typing import Any
from typing import Callable
from typing import NamedTuple
import unittest
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._inductor import config as inductor_config
from torch._inductor.codecache import FxGraphCache
from torch._inductor.codecache import PyCodeCache
from torch._inductor.compile_fx import compile_fx
from torch._inductor.exc import InductorError
from torch._inductor.ir import MutationOutput
from torch._inductor.lowering import lowerings
from torch._inductor.utils import fresh_cache
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.fx.immutable_collections import immutable_list
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize
from torch.utils._ordered_set import OrderedSet

import helion
from helion._compat import requires_torch_version
from helion._compat import supports_block_ptr
from helion._compat import supports_tensor_descriptor
from helion._compat import supports_torch_compile_fusion
from helion._compat import supports_torch_compile_template_lowering
from helion._compat import torch_uses_template_producer_fusion
from helion._compiler._dynamo.variables import _TRUNC_OF_FLOAT_REMAINDER_DROPPED
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.device_ir import DeviceIR
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import onlyBackends
from helion._testing import skipIfCute
from helion._testing import skipIfFn
from helion._testing import skipIfTileIR
import helion.language as hl


def _scaled(x: torch.Tensor) -> torch.Tensor:
    # The value shows which config runs.
    factor = hl.register_tunable("factor", helion.autotuner.EnumFragment((1, 2, 3)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _captured_as_hop() -> bool:
    """Whether torch.compile captures kernels on this backend as the Helion HOP."""
    return torch_compile_captures_kernel_hop(_get_backend())


def _inline_capture_loses_view_writes() -> bool:
    backend = get_backend_class(_get_backend())()
    return backend.dynamo_inline_capture_loses_view_writes


def _view_writes_captured_as_hop() -> bool:
    """Whether torch.compile captures a kernel call that writes an input
    through a view as the Helion HOP: always on a HOP backend, and wherever
    the template lowering exists on one whose inline capture loses them."""
    return _captured_as_hop() or (
        supports_torch_compile_template_lowering()
        and _inline_capture_loses_view_writes()
    )


skipIfViewWritesLost = skipIfFn(
    lambda: _inline_capture_loses_view_writes() and not _view_writes_captured_as_hop(),
    "Dynamo's inline capture of a Triton launch loses its writes through a "
    "view; this build lacks Helion's template lowering to capture them as the HOP",
)


def _backend_fuses() -> bool:
    """Whether this backend splices Inductor prologues/epilogues into kernels."""
    return get_backend_class(_get_backend())().supports_inductor_fusion


_LOWERS_UNFUSED = (
    "this backend lowers kernels unfused under torch.compile: Inductor's "
    "prologue/epilogue fusion splices Triton code into the kernel"
)
skipUnlessBackendFuses = skipIfFn(lambda: not _backend_fuses(), _LOWERS_UNFUSED)


def requires_fusion_support(test_fn):
    """Decorator: when this build cannot fuse a backend that would, assert the
    upgrade error instead of running."""

    @functools.wraps(test_fn)
    def wrapper(self, *args, **kwargs):
        ctx = (
            contextlib.nullcontext()
            if supports_torch_compile_fusion() or not _backend_fuses()
            else self.assertRaisesRegex(
                RuntimeError,
                "torch_compile_fusion=True requires PyTorch nightly build",
            )
        )
        with ctx:
            test_fn(self, *args, **kwargs)

    return wrapper


def _check_same_rows(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.size(0) != b.size(0):
        raise ValueError("row mismatch")


def _half_remainder(value: int) -> float:
    return (value / 2) % 2.0


def _halved_half_remainder(value: int) -> float:
    return (value / 2) % 2.0 / 2


def _remainder_of_doubled_bucket(value: int) -> int:
    return (2 * math.trunc(value / 2 % 2.0)) % 3


def _asin_of_tenth(rows: int) -> float:
    # Undefined at 64 rows.
    return torch._sym_asin(rows / 10)


def _quotient_by_distance_to_64(rows: int) -> int:
    return 128 // (rows - 64)


def _cosh_of_twelve_times_distance_to_3(rows: int) -> float:
    # math.cosh overflows at 64 rows, where SymPy's returns a number.
    return torch._sym_cosh((rows - 3) * 12)


def _quotient_by_stride_minus_one(stride: int) -> int:
    return 128 // (stride - 1)


def _half_as_float(rows: int) -> float:
    return float(rows) * 0.5


def _more_than_40(rows: int) -> bool:
    return rows > 40


def _one_if_even(rows: int) -> int:
    return 1 if rows % 2 == 0 else 2


def _eleven_if_below(rows: int, cols: int) -> int:
    return 11 if rows < cols else 12


def _eleven_if_ceiled_remainder_below(rows: int, cols: int) -> int:
    return 11 if math.ceil(rows / 2 % 2.0) + 3 < cols else 12


def _trunc_of_half_remainder(rows: int) -> int:
    return math.trunc(rows / 2 % 2.0)


def _eleven_at_three(rows: int) -> int:
    return 11 if rows == 3 else 12


def _eleven_beyond_root_five(rows: int) -> int:
    # The root of a negative number at 64 rows.
    return 11 if torch.sym_sqrt(rows - 100) > 5 else 12


def _ceil_of_trunc_mod(value: float, period: float) -> int:
    return math.ceil(math.trunc(value % period))


def _floor_mod(value: float, period: float) -> int:
    return math.floor(value % period)


def _floored_half_remainder_plus_one(value: int) -> int:
    return math.floor(value / 2 % 2.0) + 1


def _rows_by_cosine(rows: int) -> int:
    return math.floor(torch._sym_cos(rows) * 4) + 6


def _trunc_mod(value: float, period: float) -> int:
    # A helper: Helion traces a remainder written in the kernel as a host
    # value of its own, but this one as an expression of the sizes.
    return math.trunc(value % period)


# -----------------------------------------------------------------------------
# Basic Operations (no mutation, return new tensor)
# -----------------------------------------------------------------------------


@helion.kernel(autotune_effort="none")
def k_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


def k_add_ref(x, y):  # noqa: FURB118
    return x + y


class _RowOptions(NamedTuple):
    widths: list[int]
    addend: int


def _local_option_width(kind, n):
    return kind(n).width


@helion.kernel(autotune_effort="none")
def k_add_list_arg(x: torch.Tensor, y: torch.Tensor, shape: list[int]) -> torch.Tensor:
    assert shape[0] == x.size(1), f"{shape} for columns {x.size(1)}"
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_add_sized_out(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``k_add`` whose host code reads only ``x``'s size."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=torch.float32, device=y.device)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_add_out_like_y(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``k_add`` whose host code reads ``x`` only in the grid bounds."""
    out = torch.empty_like(y)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_clone_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``k_add`` whose host code reads ``x``'s values."""
    out = x.clone()
    for tile in hl.tile(out.size()):
        out[tile] = out[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_add_out_dtype_of_y(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``k_add`` whose host code reads ``x``'s size and ``y``'s dtype."""
    out = torch.empty(x.size(), dtype=y.dtype, device=x.device)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_dead_load_of_x(y: torch.Tensor, x: torch.Tensor, /) -> torch.Tensor:
    """Adds one to ``y``; its load of ``x`` is dead.  Positional-only, as
    the generated host function keeps those parameters too."""
    out = torch.empty_like(y)
    for tile in hl.tile(y.size()):
        unused = x[tile]  # noqa: F841
        out[tile] = y[tile] + 1
    return out


@helion.kernel(autotune_effort="none")
def k_add_masked_twice(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Adds ``x``, its even elements and ``y``: ``x`` is loaded twice, the
    second time with a mask."""
    out = torch.empty_like(y)
    for tile in hl.tile(y.size(0)):
        even = (tile.index % 2) == 0
        out[tile] = x[tile] + hl.load(x, [tile], extra_mask=even) + y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_center_rows(x: torch.Tensor) -> torch.Tensor:
    """Subtracts each row's sum from it: ``x`` is loaded in two loops."""
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(x.size(1)):
            acc = acc + x[tile_m, tile_n].sum(-1)
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = x[tile_m, tile_n] - acc[:, None]
    return out


@helion.kernel(autotune_effort="none")
def k_nested_reloads(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Reloads ``x[tile]`` in a branch and in an inner loop inside its first
    load's block."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        if tile.begin == 0:
            a = a + x[tile]
        for _ in hl.tile(y.size(0)):
            a = a + x[tile]
        out[tile] = a
    return out


@helion.kernel(autotune_effort="none")
def k_nested_reloads_at_a_grid_index(x: torch.Tensor, begin: int) -> torch.Tensor:
    """Reloads ``x[i, tile]`` in a branch inside its first load's block.
    ``i`` is the index of a grid that begins at an int argument: its sign is
    known only when the kernel runs."""
    out = torch.zeros_like(x)
    for i in hl.grid(begin, x.size(0)):
        for tile in hl.tile(x.size(1)):
            a = x[i, tile]
            if tile.begin == 0:
                a = a + x[i, tile]
            out[i, tile] = a
    return out


@helion.kernel(autotune_effort="none")
def k_sum_merged_dims(x: torch.Tensor) -> torch.Tensor:
    """Sums dims 1 and 2, which merge_reduction_dims loads through
    ``x.flatten(1, 2)``."""
    out = x.new_empty([x.size(0)])
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :, :].sum(dim=(1, 2))
    return out


@helion.kernel(autotune_effort="none")
def k_sum_unrolled_cols(x: torch.Tensor) -> torch.Tensor:
    """Sums columns 1 and 2: ``x[tile, i]`` is a load per unrolled iteration."""
    out = x.new_zeros([x.size(0)])
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for i in hl.static_range(1, 3):
            acc = acc + x[tile, i]
        out[tile] = acc
    return out


@helion.kernel(config=helion.Config(block_sizes=[1], reduction_loops=[16]))
def k_softmax_looped(x: torch.Tensor) -> torch.Tensor:
    """A row softmax whose one source-level load of ``x`` becomes one load
    per reduction loop (the max, the sum and the output loops)."""
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = torch.nn.functional.softmax(x[tile_m, :], dim=1)
    return out


@helion.kernel(autotune_effort="none", static_shapes=False)
def k_add_dynamic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(autotune_effort="none", static_shapes=False)
def k_half_rows_count(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """A compound output size and stride (Max(1, m // 2)) and a compound scalar."""
    b, m, n = x.shape
    out = x.new_empty([b, m // 2, n])
    for tile_b, tile_m, tile_n in hl.tile([b, m // 2, n]):
        out[tile_b, tile_m, tile_n] = x[tile_b, tile_m, tile_n] + 1
    return out, 2 * m + 1


def k_half_rows_count_ref(x: torch.Tensor) -> torch.Tensor:
    m = x.size(1)
    return (x.detach()[:, : m // 2] + 1) * (2 * m + 1)


def half_rows_times_count(x: torch.Tensor) -> torch.Tensor:
    out, count = k_half_rows_count(x)
    return out * count


class HalfRowsTimesCount(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return half_rows_times_count(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> None:
        return None


@helion.kernel(autotune_effort="none", static_shapes=False)
def k_scale_by(x: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * k
    return out


@helion.kernel(autotune_effort="none")
def k_scale_two(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale two tensors of potentially different shapes."""
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tile in hl.tile(x.size()):
        out_x[tile] = x[tile] * 2.0
    for tile in hl.tile(y.size()):
        out_y[tile] = y[tile] * 3.0
    return out_x, out_y


def k_scale_two_ref(x, y):
    return x * 2.0, y * 3.0


@helion.kernel(autotune_effort="none")
def k_scale_with_scalar_output(
    x: torch.Tensor, scale: float
) -> tuple[torch.Tensor, int]:
    """2D elementwise kernel: returns x * scale and scalar 42."""
    m, n = x.size()
    out = torch.empty_like(x)

    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :]
        out[tile_m, :] = x_tile * scale

    return out, 42


def k_scale_with_scalar_output_ref(x, scale):
    return x * scale, 42


@helion.kernel(autotune_effort="none")
def k_tensor_scalar_tensor(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Return (tensor, scalar, tensor) - exercises multi-output with interspersed scalar."""
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tile in hl.tile(x.size()):
        out_x[tile] = x[tile] * scale
    for tile in hl.tile(y.size()):
        out_y[tile] = y[tile] * scale
    return out_x, 7, out_y


def k_tensor_scalar_tensor_ref(x, y, scale):
    return x * scale, 7, y * scale


@helion.kernel(autotune_effort="none")
def k_single_element_tuple(x: torch.Tensor) -> tuple[torch.Tensor]:
    """Return a single-element tuple."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * 2.0
    return (out,)


def k_single_element_tuple_ref(x):
    return (x * 2.0,)


@helion.kernel(autotune_effort="none")
def k_sum_rows(x: torch.Tensor) -> torch.Tensor:
    """Sum each row of x."""
    m, _ = x.size()
    out = torch.empty([m], device=x.device, dtype=x.dtype)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1).to(x.dtype)
    return out


def k_sum_rows_ref(x):
    return x.to(torch.float32).sum(-1).to(x.dtype)


@helion.kernel(autotune_effort="none")
def k_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS normalization: returns (out, residual)."""
    m, n = x.size()
    assert weight.size(0) == n
    out = torch.empty_like(x)
    residual = torch.empty_like(x)

    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :].to(torch.float32)
        x_squared = x_tile * x_tile
        mean_x_squared = torch.mean(x_squared, dim=-1)
        inv_rms_tile = torch.rsqrt(mean_x_squared + eps)
        normalized = x_tile * inv_rms_tile[:, None]
        result = normalized * weight[:].to(torch.float32)
        out[tile_m, :] = result.to(out.dtype)
        residual[tile_m, :] = normalized.to(out.dtype)

    return out, residual


def k_rms_norm_ref(x, weight, eps=1e-5):
    x_float = x.to(torch.float32)
    x_squared = x_float * x_float
    mean_x_squared = torch.mean(x_squared, dim=-1)
    inv_rms = torch.rsqrt(mean_x_squared + eps)
    normalized = x_float * inv_rms[:, None]
    result = normalized * weight.to(torch.float32)
    out = result.to(x.dtype)
    residual = normalized.to(x.dtype)
    return out, residual


@helion.kernel(autotune_effort="none")
def k_inline_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Add using inline_triton."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.shape):
        x_val = x[tile]
        y_val = y[tile]
        result = hl.inline_triton(
            """
            tmp = {lhs} + {rhs}
            tmp
            """,
            args={"lhs": x_val, "rhs": y_val},
            output_like=x_val,
        )
        out[tile] = result
    return out


# -----------------------------------------------------------------------------
# Mutations
# -----------------------------------------------------------------------------


@helion.kernel(autotune_effort="none")
def k_add_inplace(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + y[tile]
    return x


def _store_a_row(out: torch.Tensor, rows: torch.Tensor, value: torch.Tensor) -> None:
    out[rows, :] = value


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[1, 1], reduction_loops=[2, None]),
)
def k_add_one_beside_a_wider_row(
    src: torch.Tensor,
    y: torch.Tensor,
    dst: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
) -> None:
    for rows in hl.tile(src.size(0)):
        _store_a_row(dst, rows, src[rows, :] + 1)
        p[rows, :] = y[rows, 0][:, None].expand(-1, y.size(1))
    for rows in hl.tile(y.size(0)):
        s[rows, :] = y[rows, :] * 2


def k_add_inplace_ref(x, y):
    x.add_(y)
    return x


@helion.kernel(autotune_effort="none")
def k_mutate_both(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile in hl.tile(x.size(0)):
        x[tile], y[tile] = x[tile] + 1, y[tile] * 2
    return x, y


def k_mutate_both_ref(x, y):
    x.add_(1)
    y.mul_(2)
    return x, y


@helion.kernel(autotune_effort="none")
def k_mutate_via_view(x: torch.Tensor) -> torch.Tensor:
    """Create view internally and mutate through it."""
    y = x.view(x.size())
    for tile in hl.tile(y.size()):
        y[tile] = y[tile] + 1
    return x


def k_mutate_via_view_ref(x):
    x.add_(1)
    return x


@helion.kernel(autotune_effort="none")
def k_add_to_both(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Add 1 to x and 2 to y (which may alias)."""
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + 1
        y[tile] = y[tile] + 2
    return x


@helion.kernel(autotune_effort="none")
def k_store(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.store(x, [tile], y[tile] * 2)
    return x


def k_store_ref(x, y):
    x.copy_(y * 2)
    return x


@helion.kernel(autotune_effort="none")
def k_atomic_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(x, [tile], y[tile])
    return x


def k_atomic_add_ref(x, y):
    x.add_(y)
    return x


@helion.kernel(autotune_effort="none")
def k_mutate_with_out(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + 1
        out[tile] = x[tile] + y[tile]
    return x, out


def k_mutate_with_out_ref(x, y):
    x.add_(1)
    out = x + y
    return x, out


@helion.kernel(autotune_effort="none")
def k_mutate_return_new(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + 1
        out[tile] = y[tile] * 2
    return out


def k_mutate_return_new_ref(x, y):
    x.add_(1)
    return y * 2


@helion.kernel(autotune_effort="none")
def k_mutate_two_return_new(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Mutate both x and y, return a new tensor computed from z."""
    out = torch.empty_like(z)
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + 1.0
        y[tile] = y[tile] * 2.0
        out[tile] = z[tile] + x[tile] + y[tile]
    return out


def k_mutate_two_return_new_ref(x, y, z):
    x.add_(1.0)
    y.mul_(2.0)
    return z + x + y


# -----------------------------------------------------------------------------
# Pre-allocated/External Output
# -----------------------------------------------------------------------------


@helion.kernel(autotune_effort="none")
def k_add_into_out(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Add x and y, store result in pre-allocated out tensor."""
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


def k_add_into_out_ref(x, y, out):
    out.copy_(x + y)
    return out


@helion.kernel(autotune_effort="none")
def k_atomic_add_to_out(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Atomically add x and y to out."""
    for tile in hl.tile(x.size()):
        hl.atomic_add(out, tile, x[tile])
        hl.atomic_add(out, tile, y[tile])
    return out


def k_atomic_add_to_out_ref(x, y, out):
    out.add_(x)
    out.add_(y)
    return out


# -----------------------------------------------------------------------------
# View/Slice Operations
# -----------------------------------------------------------------------------


@helion.kernel(autotune_effort="none")
def k_slice_mutate(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mutate a slice of x and return that slice (indirect alias)."""
    x_slice = x[:2, :4]
    for tile in hl.tile(x_slice.size()):
        x_slice[tile] = x_slice[tile] + y[tile]
    return x_slice


@helion.kernel(autotune_effort="none")
def k_mutate_slice_return_other(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mutate a slice of x taken in host code, but return a new tensor."""
    x_slice = x[:2, :4]
    out = torch.empty_like(y)
    for tile in hl.tile(x_slice.size()):
        x_slice[tile] = x_slice[tile] + y[tile]
        out[tile] = y[tile] * 3.0
    return out


@helion.kernel(autotune_effort="none")
def k_slice_return_other(
    x_slice: torch.Tensor, y: torch.Tensor, x_full: torch.Tensor
) -> torch.Tensor:
    """Process one slice but return a different slice of the same tensor."""
    for tile in hl.tile(x_slice.size()):
        x_slice[tile] = x_slice[tile] + y[tile]
    return x_full[2:4, 4:8]


@helion.kernel(autotune_effort="none")
def k_mutate_permuted(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mutate 3D tensor and return permuted view."""
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + y[tile]
    return x.permute(2, 0, 1)


def k_mutate_permuted_ref(x, y):
    x.add_(y)
    return x.permute(2, 0, 1)


@helion.kernel(autotune_effort="none")
def k_mutate_return_view(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mutate x and return both x and a view of x."""
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + y[tile]
    return x, x.view(-1)


@helion.kernel(autotune_effort="none")
def k_create_return_view(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Create intermediate tensor, mutate it, return a view."""
    intermediate = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        intermediate[tile] = x[tile] + y[tile]
    return intermediate.view(-1)


def k_create_return_view_ref(x, y):
    return (x + y).view(-1)


GLOBAL_SCALE_FACTOR = 2.5
LOWERING_STATE_TENSOR = torch.empty(0)


def _select_input_for_default_dtype(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x if torch.get_default_dtype() == torch.float32 else y


def _apply_global_scale(value: torch.Tensor) -> torch.Tensor:
    return value * GLOBAL_SCALE_FACTOR


@helion.kernel(autotune_effort="none")
def k_scale_with_global_var(x: torch.Tensor) -> torch.Tensor:
    """Scale x by a captured global variable."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * GLOBAL_SCALE_FACTOR
    return out


def k_scale_with_global_var_ref(x):
    return x * GLOBAL_SCALE_FACTOR


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[64]),
    torch_compile_fusion=True,
)
def k_default_dtype_output(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device)
    value = 2.0 if out.dtype == torch.float64 else 1.0
    for tile in hl.tile(out.size(0)):
        out[tile] = value
    return out


@helion.kernel(autotune_effort="none")
def k_apply_callable(fn: Callable, x: torch.Tensor) -> torch.Tensor:
    """Apply a callable (traced into the device code) elementwise."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = fn(x[tile])
    return out


@helion.kernel(autotune_effort="none")
def k_host_applies_callable(fn: Callable, x: torch.Tensor) -> torch.Tensor:
    """Apply a callable in host code, then copy the result on device."""
    y = fn(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = y[tile]
    return out


@helion.kernel(autotune_effort="none")
def k_bits_to_float(bits: torch.Tensor) -> torch.Tensor:
    """Converts integer bits to float32 values (for bitcast view inputs)."""
    out = torch.empty(bits.size(), dtype=torch.float32, device=bits.device)
    for tile in hl.tile(bits.size()):
        out[tile] = bits[tile].to(torch.float32)
    return out


def sin_plus_one(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(x) + 1.0


@torch.library.custom_op("helion_test::sin_plus_one", mutates_args=())
def sin_plus_one_op(x: torch.Tensor) -> torch.Tensor:
    return sin_plus_one(x)


# Not named ``_``: kernels in this module assign ``_`` inside device loops, and
# a module-level ``_`` would make that an assignment to a host variable.
@sin_plus_one_op.register_fake
def _sin_plus_one_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def lower_through_callable_kernel(kernel: object) -> Callable[[object], object]:
    """An Inductor lowering of ``helion_test::sin_plus_one`` as a call of
    ``kernel(sin_plus_one, x)``, the way a lowering hands a Helion kernel a
    traced callable (FlexAttention's score_mod subgraph, for one)."""
    from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table
    from helion._compiler._dynamo.variables import infer_output_spec
    from helion._compiler._inductor.template_buffer import lower_helion_kernel

    def lower(x: object) -> object:
        with V.fake_mode:
            fake_x = torch.empty_strided(
                [int(s) for s in x.get_size()],  # pyrefly: ignore[missing-attribute]
                [int(s) for s in x.get_stride()],  # pyrefly: ignore[missing-attribute]
                dtype=x.get_dtype(),  # pyrefly: ignore[missing-attribute]
                device=x.get_device(),  # pyrefly: ignore[missing-attribute]
            )
        (out,) = lower_helion_kernel(
            kernel_idx=helion_kernel_side_table.add_kernel(kernel),
            constant_args={"fn": sin_plus_one},
            tensor_args={"x": x},
            output_spec=infer_output_spec(kernel, (sin_plus_one, fake_x)),
        )
        return out

    return lower


# =============================================================================
# Test Class
# =============================================================================


# Tests that assert nothing on their unfused leg (they pass
# expected_num_kernels=None when allow_torch_compile_fusion is False and use
# the flag nowhere else) only re-check the opaque lowering that the other
# parametrized tests cover, so they run the fused leg alone; three such tests
# keep both legs as representatives (test_transpose_then_view_to_3d_epilogue,
# test_epilogue_broadcast_bias, test_prologue_flip_plus_bias_fused). Tests of
# container and bitcast inputs use it too: those inputs are never fused, so
# the unfused leg renders the same call.
_FUSED_ONLY = (True,)


@onlyBackends(["triton", "cute"])
class TestTorchCompile(RefEagerTestDisabled, TestCase):
    def _compile_and_count_kernels(self, f, test_args, dynamic=False):
        """Compile f with torch.compile and return (result, source_codes, count)."""
        helion_kernel_side_table = None
        if supports_torch_compile_template_lowering():
            from helion._compiler._dynamo.higher_order_ops import (
                helion_kernel_side_table,
            )

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        # torch.compile fusion is controlled by an env var in these tests.
        # Clear both Python code artifacts and the guarded FX graph cache so
        # we don't accidentally reuse a graph compiled under a different mode.
        # Reset the HOP side table when available so earlier test modules can't
        # leak kernel indices into the current trace.
        FxGraphCache.clear()
        PyCodeCache.cache_clear()
        # Clear fusion config cache to prevent cross-test pollution.
        if supports_torch_compile_template_lowering():
            from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

            HelionTemplateBuffer._fusion_config_cache.clear()
        if helion_kernel_side_table is not None:
            helion_kernel_side_table.reset_table()

        with fresh_cache():
            # Warmup
            warmup_args = tuple(
                a.clone() if isinstance(a, torch.Tensor) else a for a in test_args
            )
            _ = f(*warmup_args)

            # Compile and run
            compiled_f = torch.compile(
                f, fullgraph=True, backend="inductor", dynamic=dynamic
            )
            run_args = tuple(
                a.clone() if isinstance(a, torch.Tensor) else a for a in test_args
            )
            actual, source_codes = run_and_get_code(compiled_f, *run_args)

        # Count kernels (Inductor's are Triton; Helion's follow the backend)
        kernel_count = sum(
            code.count("@triton.jit") + code.count("@cute.kernel")
            for code in source_codes
        )

        # Verify no graph breaks
        graph_breaks = torch._dynamo.utils.counters["graph_break"]
        self.assertEqual(len(graph_breaks), 0, f"Graph breaks: {dict(graph_breaks)}")

        return actual, source_codes, kernel_count

    def _run_compile_test(
        self,
        f,
        test_args: tuple,
        kernels: list,
        rtol: float | None = None,
        atol: float | None = None,
        expected_error: tuple[type[Exception], str] | None = None,
        dynamic: bool = False,
        allow_torch_compile_fusion: bool = False,
        compare_fn=None,
        expected_num_kernels: int | None = None,
        expected_num_compilations: list[int] | None = None,
        kernels_ref: list | None = None,
        expected_num_kernels_ref: int | None = None,
        ref_on_fusion_leg: bool = False,
    ):
        """Run torch.compile test comparing eager vs compiled execution."""
        # The upgrade-error path for fusion on unsupported builds is covered
        # once by test_fusion_unsupported_raises_upgrade_error; skip the many
        # parametrized fusion legs that would otherwise all re-check it.  A
        # backend that lowers unfused takes no upgrade error and runs them.
        if (
            allow_torch_compile_fusion
            and not supports_torch_compile_fusion()
            and _backend_fuses()
        ):
            self.skipTest("torch.compile fusion not supported by this PyTorch build")

        # Reset specific kernels and configure fusion setting
        for kernel in kernels:
            self.addCleanup(
                setattr,
                kernel.settings,
                "torch_compile_fusion",
                kernel.settings.torch_compile_fusion,
            )
            kernel.settings.torch_compile_fusion = allow_torch_compile_fusion
            kernel.reset()

        # Handle expected errors
        if expected_error is not None:
            helion_kernel_side_table = None
            if supports_torch_compile_template_lowering():
                from helion._compiler._dynamo.higher_order_ops import (
                    helion_kernel_side_table,
                )

            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            FxGraphCache.clear()
            PyCodeCache.cache_clear()
            if helion_kernel_side_table is not None:
                helion_kernel_side_table.reset_table()
            error_type, error_pattern = expected_error
            with fresh_cache():
                # Warmup
                warmup_args = tuple(
                    a.clone() if isinstance(a, torch.Tensor) else a for a in test_args
                )
                _ = f(*warmup_args)
                compiled_f = torch.compile(
                    f, fullgraph=True, backend="inductor", dynamic=dynamic
                )
                compiled_args = tuple(
                    a.clone() if isinstance(a, torch.Tensor) else a for a in test_args
                )
                with self.assertRaisesRegex(error_type, error_pattern):
                    compiled_f(*compiled_args)
            return

        # Get expected result (eager)
        expected_args = tuple(
            a.clone() if isinstance(a, torch.Tensor) else a for a in test_args
        )
        expected = f(*expected_args)

        # Compile helion version and count kernels
        actual, source_codes, kernel_count = self._compile_and_count_kernels(
            f, test_args, dynamic=dynamic
        )

        # Compare results
        if compare_fn is not None:
            compare_fn(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

        # Assert helion kernel count. A backend without Inductor fusion lowers
        # its kernels unfused, so the fusion leg's expected count does not apply.
        if expected_num_kernels is not None and (
            not allow_torch_compile_fusion or _backend_fuses()
        ):
            self.assertEqual(
                kernel_count,
                expected_num_kernels,
                f"Expected {expected_num_kernels} triton kernel(s), got {kernel_count}",
            )

        # Ref baseline kernel count check. The *_ref baselines are pure torch
        # (no helion kernels), so this compile is identical on both fusion
        # legs; check it on only one leg to avoid duplicate compiles. Tests
        # that skip their fusion=False leg opt in via ref_on_fusion_leg.
        if (
            expected_num_kernels_ref is not None
            and allow_torch_compile_fusion == ref_on_fusion_leg
        ):
            assert kernels_ref is not None, (
                "kernels_ref must be provided when expected_num_kernels_ref is set"
            )
            ref_f = functools.partial(f, _kernels=tuple(kernels_ref))
            _, _, ref_kernel_count = self._compile_and_count_kernels(
                ref_f, test_args, dynamic=dynamic
            )
            self.assertEqual(
                ref_kernel_count,
                expected_num_kernels_ref,
                f"Ref baseline: expected {expected_num_kernels_ref} "
                f"triton kernel(s), got {ref_kernel_count}",
            )

        # Verify helion compilation count (no unexpected recompilation)
        if expected_num_compilations is not None:
            assert len(expected_num_compilations) == len(kernels)
            for kernel, expected in zip(
                kernels, expected_num_compilations, strict=True
            ):
                self.assertEqual(
                    len(kernel._bound_kernels),
                    expected,
                    f"Expected {expected} helion compilation(s) for {kernel}, "
                    f"got {len(kernel._bound_kernels)}",
                )

    @skipUnlessBackendFuses
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_fusion_unsupported_raises_upgrade_error(self):
        """Fusion requested on a build without fusion support: eager still
        works, but torch.compile raises the upgrade error at trace time."""
        if supports_torch_compile_fusion():
            self.skipTest("this PyTorch build supports torch.compile fusion")

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return k_add(x, y)

        self.addCleanup(
            setattr,
            k_add.settings,
            "torch_compile_fusion",
            k_add.settings.torch_compile_fusion,
        )
        k_add.settings.torch_compile_fusion = True
        k_add.reset()
        torch._dynamo.reset()
        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        torch.testing.assert_close(f(x, y), x + y)
        with self.assertRaisesRegex(
            RuntimeError,
            "torch_compile_fusion=True requires PyTorch nightly build",
        ):
            torch.compile(f, fullgraph=True, backend="inductor")(x, y)

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_add_kernel(self, allow_torch_compile_fusion):
        """Test: basic addition kernel with prologue/epilogue ops."""

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0](x, y)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_constant_list_arg(self):
        """A list argument reaches the kernel as the list it was called with,
        where FX holds it as an immutable_list: in Inductor's lowering, and
        in the dense HOP that runs an autograd.Function's forward graph."""
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")
        from helion._compiler._dynamo.higher_order_ops import plain_constant_args

        # Lists come back plain, including beside a mixed container.
        plain = plain_constant_args(
            {"shape": immutable_list([8]), "dims": (immutable_list([1]),)}
        )
        self.assertIs(type(plain["shape"]), list)
        self.assertIs(type(plain["dims"][0]), list)
        plain_beside_container = plain_constant_args(
            {"shape": immutable_list([8]), "__container_specs": {"arg": ""}}
        )
        self.assertIs(type(plain_beside_container["shape"]), list)

        class AddListArg(torch.autograd.Function):
            @staticmethod
            def forward(ctx: object, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return k_add_list_arg(x, y, [x.size(1)])

            @staticmethod
            def backward(ctx: object, grad: torch.Tensor) -> tuple[torch.Tensor, ...]:
                return grad, grad

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        torch._dynamo.reset()
        with fresh_cache():
            compiled = torch.compile(
                lambda x, y: k_add_list_arg(x, y, [8]) + 1.0,
                fullgraph=True,
                backend="inductor",
            )
            torch.testing.assert_close(compiled(x, y), x + y + 1.0)
        x.requires_grad_()
        y.requires_grad_()
        out = torch.compile(AddListArg.apply, fullgraph=True, backend="eager")(x, y)
        torch.testing.assert_close(out, x + y)
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    @skipUnlessBackendFuses
    def test_prologue_fusion_survives_a_codegen_retry(self):
        """A backend's retry policy (the CuTe register-tile fallback) throws a
        first codegen pass away and generates the kernel again through the
        same memory transforms.  The prologue transform's record of emitted
        fused-input placeholders belongs to the pass; a stale record would
        make the retried kernel skip the placeholder and read an undefined
        variable."""
        from helion._compiler import generate_ast as generate_ast_module
        from helion._compiler.backend import Backend
        from helion._compiler.cute.register_tile_admission import (
            RegisterTileUnsupported,
        )
        from helion._compiler.emitter_protocols import RetryPolicy

        repairs: list[BaseException] = []

        @dataclasses.dataclass(frozen=True)
        class RetryOnce(RetryPolicy):
            signals: tuple[type[BaseException], ...] = (RegisterTileUnsupported,)

            def repair(self, signal, config, *, caller_graphs):
                # One repair only: a second signal propagates and fails the
                # test instead of regenerating forever.
                if repairs:
                    return None
                repairs.append(signal)
                return config

        generate = generate_ast_module._generate_ast
        fused_passes: list[object] = []

        def generate_failing_once(*args, **kwargs):
            module = generate(*args, **kwargs)
            if kwargs.get("load_transform") is not None:
                fused_passes.append(module)
                if len(fused_passes) == 1:
                    raise RegisterTileUnsupported("the test rejects the first pass")
            return module

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0](x, y)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        with (
            patch.object(generate_ast_module, "_generate_ast", generate_failing_once),
            patch.object(Backend, "retry_policy", return_value=RetryOnce()),
        ):
            self._run_compile_test(
                f,
                (x, y),
                kernels=[k_add],
                allow_torch_compile_fusion=True,
                expected_num_kernels=1,
            )
        self.assertGreaterEqual(len(fused_passes), 2)

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_basic_elementwise_kernel(self, allow_torch_compile_fusion):
        """Test: multi-input elementwise ops with complex prologue/epilogue."""

        def f(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, *, _kernels=(k_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            z = z * 2.0
            a = x * 2.0
            b = y + z
            result = _kernels[0](a, b)
            result = result * 0.5
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        z = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, z),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mutation_multi_input_return_used(self, allow_torch_compile_fusion):
        """Test: kernel with multiple inputs that mutates and returns one."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
            *,
            _kernels=(k_add_inplace,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            scaled_y = y * scale
            result = _kernels[0](x, scaled_y)
            result = result + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_multiple_outputs(self, allow_torch_compile_fusion):
        """Test: kernel with multiple differently-shaped outputs."""

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_scale_two,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            scaled_x, scaled_y = _kernels[0](x, y)
            scaled_x = torch.relu(scaled_x) + 1.0
            scaled_y = torch.relu(scaled_y) + 1.0
            return scaled_x, scaled_y

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_scale_two],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_two_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_keyword_arg_styles_all_keyword(self, allow_torch_compile_fusion):
        """Test: all keyword argument passing."""

        def f(x, y, z, *, _kernels=(k_add,)):
            x = x * 2.0
            y = y * 2.0
            z = z * 2.0
            result = _kernels[0](y=y + z, x=x) * 0.5
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        z = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, z),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_keyword_arg_styles_mixed(self, allow_torch_compile_fusion):
        """Test: mixed positional/keyword argument passing."""

        def f(x, y, z, *, _kernels=(k_add,)):
            x = x * 2.0
            y = y * 2.0
            z = z * 2.0
            result = _kernels[0](x, y=y + z) - 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        z = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, z),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_default_params(self, allow_torch_compile_fusion):
        """Test: kernel with default vs custom parameter values."""

        def f_with_default_scale(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor, *, _kernels=(k_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            bias = bias * 2.0
            biased_x = x + bias
            # Inline scaling (default scale=2.0) before kernel
            result = _kernels[0](biased_x, y * 2.0)
            result = result * 0.5
            return torch.relu(result) + 1.0

        def f_with_custom_scale(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor, *, _kernels=(k_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            bias = bias * 2.0
            biased_x = x + bias
            # Inline scaling (custom scale=3.0) before kernel
            result = _kernels[0](biased_x, y * 3.0)
            result = result * 0.5
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)

        # Test with default scale
        self._run_compile_test(
            f_with_default_scale,
            (x, y, bias),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

        # Test with custom scale
        self._run_compile_test(
            f_with_custom_scale,
            (x, y, bias),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_constant_scalar_args(self, allow_torch_compile_fusion):
        """Test: scalar constants in prologue/epilogue operations."""

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            # Apply scale and shift as prologue operations
            a = x * 2.5 + 1.0
            b = y * 2.5 + 1.0
            result = _kernels[0](a, b)
            result = result - 0.5
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_transposed_input(self, allow_torch_compile_fusion):
        """Test: transposed (non-contiguous) tensor input."""

        def f(
            x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor, *, _kernels=(k_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            a = x.T * scale
            b = y.T
            result = _kernels[0](a, b)
            result = result + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(8, 4, device=DEVICE, dtype=torch.float32)
        y = torch.randn(8, 4, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_called_twice(self, allow_torch_compile_fusion):
        """Test: same kernel called twice with different inputs."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor,
            scale: torch.Tensor,
            *,
            _kernels=(k_add,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            z = z * 2.0
            scale = scale * 2.0
            scaled_x = x * scale
            a = _kernels[0](scaled_x, y)
            b = _kernels[0](a, z)
            result = b + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        z = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, z, scale),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_same_tensor_as_two_different_args(self, allow_torch_compile_fusion):
        """Test: same tensor passed as two different arguments."""

        def f(
            x: torch.Tensor, bias: torch.Tensor, *, _kernels=(k_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            bias = bias * 2.0
            scaled = x * 2.0 + bias
            result = _kernels[0](scaled, scaled)
            result = result.mean(dim=-1)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, bias),
            kernels=[k_add],
            rtol=1e-2,
            atol=1e-2,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_atomic_add_mutation(self, allow_torch_compile_fusion):
        """Test: mutation via atomic operations."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            out: torch.Tensor,
            *,
            _kernels=(k_atomic_add_to_out,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            a = x * 0.5
            b = y.abs()
            result = _kernels[0](a, b, out)
            result = result + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        out = torch.zeros(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, out),
            kernels=[k_atomic_add_to_out],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_atomic_add_to_out_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfViewWritesLost
    def test_indirect_output_alias(self, allow_torch_compile_fusion):
        """Test: output is a slice/view of input (indirect alias with different shape)."""

        def k_slice_mutate_ref(x, y):
            x[:2, :4].add_(y)
            return x[:2, :4]

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
            *,
            _kernels=(k_slice_mutate,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            scaled_y = y * scale
            result = _kernels[0](x, scaled_y)
            result = result + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_slice_mutate],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else 4,
            kernels_ref=[k_slice_mutate_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_empty_tensor(self, allow_torch_compile_fusion):
        """Test: tensors with zero-size dimensions."""

        def f(
            x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor, *, _kernels=(k_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            scaled_x = x * scale
            result = _kernels[0](scaled_x, y)
            result = result + 1.0
            return torch.relu(result) + 1.0

        # Test with zero-size first dimension
        x = torch.randn(0, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(0, 8, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(0, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=0 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=0,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_reduction_sum(self, allow_torch_compile_fusion):
        """Test: kernel with reduction dimension (sum along axis)."""

        def f(
            x: torch.Tensor, weight: torch.Tensor, *, _kernels=(k_sum_rows,)
        ) -> torch.Tensor:
            x = x * 2.0
            weight = weight * 2.0
            scaled = x * weight
            # Helion kernel with reduction
            row_sums = _kernels[0](scaled)
            result = row_sums.softmax(dim=0)
            return torch.relu(result) + 1.0

        x = torch.randn(8, 16, device=DEVICE, dtype=torch.float32)
        weight = torch.randn(8, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, weight),
            kernels=[k_sum_rows],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_sum_rows_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfCute("hl.inline_triton embeds Triton source; CuTe cannot lower it")
    def test_inline_triton_mutation(self, allow_torch_compile_fusion):
        """Test: kernel using inline_triton marks all inputs as potentially mutated."""

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_inline_add,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            a = x.exp()
            b = y.log1p()
            # Helion kernel with inline_triton
            result = _kernels[0](a, b)
            result = result * 2.0
            return torch.relu(result) + 1.0

        x = torch.randn(32, device=DEVICE, dtype=torch.float32).abs()
        y = torch.randn(32, device=DEVICE, dtype=torch.float32).abs()
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_inline_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_single_argument_kernel_mutation(self, allow_torch_compile_fusion):
        """Test: kernel with mutation on first argument (tests mutation pattern)."""

        def f(
            x: torch.Tensor, bias: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> torch.Tensor:
            x = x * 2.0
            bias = bias * 2.0
            scaled = (x * 2.0 + bias).contiguous()
            ones = torch.ones_like(scaled)
            # Helion kernel with mutation
            result = _kernels[0](scaled, ones)
            result = result * 0.5
            return torch.relu(result) + 1.0

        x = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
        torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, bias),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_view_input_mutate_different_view(self, allow_torch_compile_fusion):
        """Test: passing both view and base as separate args raises error."""

        def f(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            scaled_y = y * scale
            result = k_slice_return_other(x[:2, :4], scaled_y, x)
            return torch.relu(result + 1.0) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_slice_return_other],
            expected_error=(
                torch._dynamo.exc.InternalTorchDynamoError,
                "does not support multiple mutated arguments that share storage",
            )
            if _view_writes_captured_as_hop()
            else None,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_permute_view(self, allow_torch_compile_fusion):
        """Test: output is permuted view of input."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
            *,
            _kernels=(k_mutate_permuted,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            scaled_y = y * scale
            result = _kernels[0](x, scaled_y)
            result = result + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(2, 4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 4, 8, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(2, 4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_mutate_permuted],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_permuted_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_alias_view_as_two_args(self, allow_torch_compile_fusion):
        """Test: passing x and aliased view of x as two different arguments."""

        def f(a: torch.Tensor, *, _kernels=(k_add_inplace,)) -> torch.Tensor:
            a = a * 2.0
            x = a * 2
            y = x.view(-1).view(8, 8)  # Reshape to maintain 2D, aliased with x
            result = _kernels[0](x, y)
            result = result + 1.0
            return torch.relu(result) + 1.0

        a = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (a,),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_aliasing_inputs_used_after(self, allow_torch_compile_fusion):
        """Test: view of input used after kernel mutation."""

        def f(x: torch.Tensor, *, _kernels=(k_add_inplace,)) -> torch.Tensor:
            x = x * 2.0
            y = x.view(-1)  # View before kernel
            ones = torch.ones_like(x)
            _ = _kernels[0](x, ones)  # Mutate x
            result = y + 1  # Use view after - should see mutation
            return torch.relu(result) + 1.0

        x = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
        torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mutation_through_internal_view(self, allow_torch_compile_fusion):
        """Test: kernel that creates a view inside the kernel and mutates through it."""

        def f(x: torch.Tensor, *, _kernels=(k_mutate_via_view,)) -> torch.Tensor:
            x = x * 2.0
            x = x - 1  # Prologue
            result = _kernels[0](x)
            result = result * 2  # Epilogue
            return torch.relu(result) + 1.0

        x = torch.randn(64, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_mutate_via_view],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_via_view_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_multiple_mutated_inputs(self, allow_torch_compile_fusion):
        """Test: kernel that mutates multiple input tensors independently."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor,
            *,
            _kernels=(k_mutate_two_return_new,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            z = z * 2.0
            result = _kernels[0](x, y, z)
            result = result - 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        z = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, z),
            kernels=[k_mutate_two_return_new],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_two_return_new_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_detached_input(self, allow_torch_compile_fusion):
        """Test: input is detached from grad-tracking tensor."""

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            y = y * 2.0
            # Detach x before passing to kernel
            x_detached = x.detach()
            result = _kernels[0](x_detached, y)
            result = result * 2.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32, requires_grad=True)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_module_forward_with_kernel(self, allow_torch_compile_fusion):
        """Test: Helion kernel called inside nn.Module.forward()."""

        class SimpleModule(torch.nn.Module):
            def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
                super().__init__()
                self.weight = torch.nn.Parameter(weight)
                self.bias = torch.nn.Parameter(bias)

            def forward(self, x: torch.Tensor, kernel_fn) -> torch.Tensor:
                return kernel_fn(x * self.weight, self.bias)

        def f(module, x, *, _kernels=(k_add,)):
            x = x * 2.0
            result = module(x, _kernels[0])
            return torch.relu(result) + 1.0

        weight = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        module = SimpleModule(weight.clone(), bias.clone())
        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (module, x),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mutation_with_chained_prologue_epilogue_ops(
        self, allow_torch_compile_fusion
    ):
        """Test: mutation with prologue/epilogue operations."""

        def f(
            x: torch.Tensor, bias: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> torch.Tensor:
            x = x * 2.0
            bias = bias * 2.0
            biased = x + bias
            ones = torch.ones_like(biased)
            result = _kernels[0](biased, ones)
            result = result + 1.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, bias),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate(self, allow_torch_compile_fusion):
        """Test: clone tensor, mutate clone, verify original unchanged."""

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            # Apply epilogue only to result, not to x (which we're verifying stayed unchanged)
            result = torch.relu(result) + 1.0
            return result, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_preallocated_output(self, allow_torch_compile_fusion):
        """Test: kernel fills pre-allocated output tensor passed as argument."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            out: torch.Tensor,
            *,
            _kernels=(k_add_into_out,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            a = x * 2.0
            b = y + 1.0
            result = _kernels[0](a, b, out)
            result = result * 0.5
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        out = torch.empty(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, out),
            kernels=[k_add_into_out],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_into_out_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_multiple_outputs_same_storage(self, allow_torch_compile_fusion):
        """Test: multiple outputs that share the same underlying storage raises error."""

        def f(
            x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            scaled_y = y * scale
            out_2d, out_1d = k_mutate_return_view(x, scaled_y)
            out_2d = torch.relu(out_2d + 1.0) + 1.0
            out_1d = torch.relu(out_1d * 2.0) + 1.0
            return out_2d, out_1d

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_mutate_return_view],
            expected_error=(
                RuntimeError,
                r"Returning multiple outputs that share storage.*not yet supported",
            )
            if _captured_as_hop()
            else None,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_aliased_storage_different_shape(self, allow_torch_compile_fusion):
        """Test: inputs share storage but have different shapes."""

        def f(base: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            base = base * 2.0
            # Create two views of base with different strides
            x = base[::2]  # Every other element: shape [16]
            y = base[1::2]  # Every other element offset by 1: shape [16]
            result = _kernels[0](x, y)
            result = result + 1.0
            return torch.relu(result) + 1.0

        base = torch.randn(32, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (base,),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfViewWritesLost
    def test_host_slice_mutation_not_returned(self, allow_torch_compile_fusion):
        """Test: the kernel writes x through a slice its host code takes and
        returns a new tensor; the write to x must still reach the caller."""

        def f(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            out = k_mutate_slice_return_other(x, y)
            return x + 1.0, out

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_mutate_slice_return_other],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfViewWritesLost
    def test_partial_tensor_mutation(self, allow_torch_compile_fusion):
        """Test: mutate only a slice of tensor, rest remains unchanged."""

        def f(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # Take a slice, mutate it, return both slice result and full tensor
            x_slice = x[:2, :4]  # First 2 rows, first 4 cols
            result = k_add_inplace(x_slice, y)
            # Apply epilogue only to result, not to x (which shows mutation pattern)
            result = torch.relu(result) + 1.0
            return result, x  # x should have mutation in slice region

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else 5,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_output_aliases_intermediate(self, allow_torch_compile_fusion):
        """Test: output aliases tensor created inside the kernel."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: torch.Tensor,
            *,
            _kernels=(k_create_return_view,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            scale = scale * 2.0
            a = x * scale
            b = y + 1.0
            result = _kernels[0](a, b)
            result = result * 2.0
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, scale),
            kernels=[k_create_return_view],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_create_return_view_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_inference_mode(self, allow_torch_compile_fusion):
        """Test: kernel works correctly inside inference_mode context."""

        def f(x, y, *, _kernels=(k_add_inplace,)):
            x = x * 2.0
            y = y * 2.0
            z = x + 0.5  # prologue
            result = _kernels[0](z, y)
            result = result * 2  # epilogue
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)

        with torch.inference_mode():
            self._run_compile_test(
                f,
                (x, y),
                kernels=[k_add_inplace],
                allow_torch_compile_fusion=allow_torch_compile_fusion,
                expected_num_kernels=3 if allow_torch_compile_fusion else None,
                kernels_ref=[k_add_inplace_ref],
                expected_num_kernels_ref=1,
            )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_identical_aliased_inputs(self, allow_torch_compile_fusion):
        """Test: same tensor passed twice as different mutated arguments raises error."""
        if not allow_torch_compile_fusion:
            self.skipTest(
                "Aliased mutation only detected with torch.compile fusion enabled"
            )

        def f(z):
            z = z * 2.0
            a = z.clone()
            result = k_add_to_both(a, a)
            return torch.relu(result) + 1.0, z

        z = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (z,),
            kernels=[k_add_to_both],
            expected_error=(
                torch._dynamo.exc.InternalTorchDynamoError,
                "does not support multiple mutated arguments that share storage",
            )
            if _captured_as_hop()
            else None,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_graph_input_is_view_with_kernel(self, allow_torch_compile_fusion):
        """Test: graph input is a view, kernel operates on derived view."""

        def f(x, y, *, _kernels=(k_add_inplace,)):
            x = x * 2.0
            y = y * 2.0
            # x is already a view (passed from outside), take a 2D slice
            a = x[:2]  # 2D slice of view
            result = _kernels[0](a.clone(), y[:2])
            return torch.relu(result) + 1.0

        base = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        x = base[1:]  # view with shape [3, 8]
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mutation_return_assigned(self, allow_torch_compile_fusion):
        """Test: mutation where return value is assigned to a variable."""

        def fn(x, *, _kernels=(k_add_inplace,)):
            x = x * 2.0
            x = x * 2
            ones = torch.ones_like(x)
            x = _kernels[0](x, ones)
            result = x + 1
            return torch.relu(result) + 1.0

        x = torch.randn(64, device=DEVICE)
        torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x,),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mutation_return_discarded(self, allow_torch_compile_fusion):
        """Test: mutation where return value is discarded (not assigned)."""

        def fn(x, *, _kernels=(k_add_inplace,)):
            x = x * 2.0
            x = x * 2
            ones = torch.ones_like(x)
            _kernels[0](x, ones)  # return ignored; still mutates x
            result = x + 1
            return torch.relu(result) + 1.0

        x = torch.randn(64, device=DEVICE)
        torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x,),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_two_mutated(self, allow_torch_compile_fusion):
        """Test: kernel that mutates two inputs and returns both."""

        def fn(x, y, *, _kernels=(k_mutate_both,)):
            x = x * 2.0
            y = y * 2.0
            x, y = x + 1, y - 1
            x, y = _kernels[0](x, y)
            rx, ry = x * 2, y * 2
            rx = torch.relu(rx) + 1.0
            ry = torch.relu(ry) + 1.0
            return rx, ry

        x, y = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_mutate_both],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_both_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_one_mutated(self, allow_torch_compile_fusion):
        """Test: kernel that mutates one input."""

        def fn(x, y, *, _kernels=(k_add_inplace,)):
            x = x * 2.0
            y = y * 2.0
            y = y * 2
            x = _kernels[0](x, y)
            result = x - 1
            return torch.relu(result) + 1.0

        x, y = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @unittest.skipUnless(
        supports_torch_compile_fusion(),
        "torch_compile_fusion=True requires PyTorch nightly build",
    )
    def test_mutating_template_prologue_fusion_respects_allowed_inputs(self):
        """Only independent non-mutated inputs may prologue-fuse into mutation.

        The hook returns True when Inductor should block prologue fusion.  Helion
        should allow an independent producer feeding a non-mutated input, but
        still block aliases, real mutations, and producers tied to mutated data.
        """
        from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

        class FakeInput:
            def __init__(self, name, reads):
                self._name = name
                self._reads = OrderedSet(reads)

            def get_name(self):
                return self._name

            def get_read_names(self):
                return self._reads

        class FakeOutput:
            def __init__(self, *, aliases=(), mutations=(), node=None):
                self._aliases = aliases
                self._mutations = mutations
                self.node = node

            def get_aliases(self):
                return self._aliases

            def get_mutations(self):
                return self._mutations

        class FakeSchedulerNode:
            def __init__(self, outputs):
                self._outputs = outputs

            def get_outputs(self):
                return self._outputs

        mutation_output = object.__new__(MutationOutput)
        mutating_outputs = [FakeOutput(mutations=("x",), node=mutation_output)]

        def blocks_prologue_fusion(
            *,
            input_name="y_prologue",
            reads=("y",),
            outputs=None,
        ) -> bool:
            template: Any = object.__new__(HelionTemplateBuffer)
            template.inputs = [FakeInput(input_name, reads)]
            node = FakeSchedulerNode(mutating_outputs if outputs is None else outputs)
            if torch_uses_template_producer_fusion():
                template.load_input_fusion_allowed_inputs = OrderedSet((input_name,))
                return template.has_aliasing_or_mutation_for_producer_fusion(node)
            template.allowed_prologue_inps = OrderedSet((input_name,))
            return template.has_aliasing_or_mutation_for_prologue_fusion(node)

        cases = [
            (
                "allow independent non-mutated prologue",
                False,
                {},
            ),
            (
                "block prologue that replaces mutated input",
                True,
                {"input_name": "x", "reads": ("x",)},
            ),
            (
                "block prologue that reads mutated input",
                True,
                {"reads": ("x",)},
            ),
            (
                "block aliasing template output",
                True,
                {"outputs": [FakeOutput(aliases=("x",))]},
            ),
            (
                "block real non-synthetic mutation",
                True,
                {"outputs": [FakeOutput(mutations=("x",), node=object())]},
            ),
        ]

        for name, expected, kwargs in cases:
            with self.subTest(name):
                self.assertIs(
                    blocks_prologue_fusion(**kwargs),
                    expected,
                )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mut_and_out(self, allow_torch_compile_fusion):
        """Test: kernel that mutates input and also returns new tensor."""

        def fn(x, y, *, _kernels=(k_mutate_with_out,)):
            x = x * 2.0
            y = y * 2.0
            x, y = x + 1, y + 1
            x, out = _kernels[0](x, y)
            x = torch.relu(x) + 1.0
            out = torch.relu(out) + 1.0
            return x, out

        x, y = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_mutate_with_out],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_with_out_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_mutation_input_reused_after_call(self, allow_torch_compile_fusion):
        """Test: mutated input is used after kernel call, but kernel returns a different tensor."""

        def fn(x, y, *, _kernels=(k_mutate_return_new,)):
            x = x * 2.0
            y = y * 2.0
            x = x + 1
            out = _kernels[0](x, y)
            rx, rout = x + 1, out  # use mutated input after kernel
            rx = torch.relu(rx) + 1.0
            rout = torch.relu(rout) + 1.0
            return rx, rout

        x, y = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_mutate_return_new],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_return_new_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_store_operation(self, allow_torch_compile_fusion):
        """Test hl.store write operation."""

        def fn(x, y, *, _kernels=(k_store,)):
            x = x * 2.0
            y = y * 2.0
            y = y + 1
            x = _kernels[0](x, y)
            result = x - 1
            return torch.relu(result) + 1.0

        x = torch.zeros(64, device=DEVICE)
        y = torch.randn(64, device=DEVICE)
        torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_store],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_store_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_atomic_add_operation(self, allow_torch_compile_fusion):
        """Test hl.atomic_add write operation."""

        def fn(x, y, *, _kernels=(k_atomic_add,)):
            x = x * 2.0
            y = y * 2.0
            y = y * 2
            x = _kernels[0](x, y)
            result = x + 1
            return torch.relu(result) + 1.0

        x = torch.zeros(64, device=DEVICE)
        y = torch.ones(64, device=DEVICE)
        torch.ones(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_atomic_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_atomic_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_no_mutation(self, allow_torch_compile_fusion):
        """Test: pure function kernel with no input mutations."""

        def fn(x, y, *, _kernels=(k_add,)):
            x = x * 2.0
            y = y * 2.0
            x, y = x * 2, y * 2
            out = _kernels[0](x, y)
            result = out + 1
            return torch.relu(result) + 1.0

        x, y = torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)
        self._run_compile_test(
            fn,
            (x, y),
            kernels=[k_add],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_basic_prologue_epilogue_tuple(self, allow_torch_compile_fusion):
        """Test: prologue/epilogue with tuple (tensor, scalar) output."""
        kernel_scale = 2.0

        def f(x, out_bias, *, _kernels=(k_scale_with_scalar_output,)):
            # Prologue: ops before kernel
            x_processed = torch.sigmoid(x) * 1.5
            out, info = _kernels[0](x_processed, kernel_scale)
            # Epilogue: ops after kernel
            out_processed = torch.relu(out) + out_bias
            return out_processed, info

        m, n = 64, 128
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        out_bias = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, out_bias),
            kernels=[k_scale_with_scalar_output],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_with_scalar_output_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_basic_prologue_epilogue_single(self, allow_torch_compile_fusion):
        """Test: prologue/epilogue with single tensor output."""

        def f(x, out_bias, *, _kernels=(k_add,)):
            # Prologue: ops before kernel
            x_processed = torch.tanh(x) * 2.0
            # Use k_add with processed input added to itself (equivalent to *2)
            out = _kernels[0](x_processed, x_processed)
            # Epilogue: ops after kernel
            return torch.relu(out) + out_bias

        m, n = 64, 128
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        out_bias = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, out_bias),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_prologue_epilogue_chained_ops(self, allow_torch_compile_fusion):
        """Test: prologue/epilogue with chained ops on both sides."""
        kernel_scale = 2.0

        def f(x, out_bias, out_scale, *, _kernels=(k_scale_with_scalar_output,)):
            # Prologue: chained ops before kernel
            x_processed = torch.relu(x) + 0.1
            out, info = _kernels[0](x_processed, kernel_scale)
            # Epilogue: chained ops after kernel
            out_relu = torch.relu(out)
            out_tanh = torch.tanh(out_relu)
            out_biased = out_tanh + out_bias
            out_scaled = out_biased * out_scale
            return out_scaled, info

        m, n = 64, 128
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        out_bias = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        out_scale = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, out_bias, out_scale),
            kernels=[k_scale_with_scalar_output],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_with_scalar_output_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_rms_norm_prologue_epilogue(self, allow_torch_compile_fusion):
        """Test: prologue/epilogue with multi-output RMS norm kernel."""

        def f(x, weight, out_bias, res_bias, *, _kernels=(k_rms_norm,)):
            # Prologue: ops before kernel
            x_processed = torch.relu(x) + 0.5
            out, residual = _kernels[0](x_processed, weight, 1e-5)
            # Epilogue: ops after kernel (different epilogue per output)
            return torch.relu(out) + out_bias, torch.sigmoid(residual) + res_bias

        m, n = 128, 256
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        weight = torch.randn(n, device=DEVICE, dtype=torch.float32)
        out_bias = torch.randn(n, device=DEVICE, dtype=torch.float32)
        res_bias = torch.randn(n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, weight, out_bias, res_bias),
            kernels=[k_rms_norm],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_rms_norm_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_transpose_then_view_to_3d_epilogue(self, allow_torch_compile_fusion):
        """Test: prologue/epilogue with transpose and reshape view ops."""
        d1, d2, d3 = 8, 16, 32
        kernel_scale = 2.0

        def f(x, epilogue_bias, *, _kernels=(k_scale_with_scalar_output,)):
            # Prologue view ops: mirror of epilogue (3D->2D then transpose)
            x_3d = x.T.reshape(d3, d1, d2)  # (m, n) -> (n, m) -> (d3, d1, d2)
            x_2d = x_3d.reshape(
                d3, d1 * d2
            ).T  # (d3, d1, d2) -> (d3, m) -> (m, d3) = (m, n)
            out, info = _kernels[0](x_2d, kernel_scale)
            # Epilogue view ops: transpose then 2D->3D
            out_t = out.T
            out_3d = out_t.reshape(d3, d1, d2)
            out_processed = torch.relu(out_3d) + epilogue_bias
            return out_processed, info

        m, n = d1 * d2, d3
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        epilogue_bias = torch.randn(d3, d1, d2, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, epilogue_bias),
            kernels=[k_scale_with_scalar_output],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_with_scalar_output_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_fp16_prologue_epilogue_dtype_promotion_simple(
        self, allow_torch_compile_fusion
    ):
        """Test: fp16 kernel with fp32 epilogue (simple dtype promotion)."""
        m, n = 64, 128

        def f(x, y, *, _kernels=(k_add,)):
            # Prologue: ops before kernel (stays fp16)
            x_processed = torch.relu(x) * 1.2
            # Use k_add with x_processed added to itself (equivalent to *2)
            out = _kernels[0](x_processed, x_processed)
            # Epilogue: simple ops with dtype promotion
            out_sigmoid = torch.sigmoid(out)
            return out_sigmoid + y  # fp16 + fp32 -> fp32

        x = torch.randn(m, n, device=DEVICE, dtype=HALF_DTYPE)
        y = torch.randn(n, device=DEVICE, dtype=torch.float32)
        torch.relu(x) * 1.2
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            # Prologue not fused due to inductor's low-precision heuristic
            # (check_prologue_fusion_heuristics_fusable blocks fp32 prologues
            # on fp16 templates). Epilogue still fuses -> 2 kernels.
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_fp16_prologue_epilogue_dtype_promotion_chained(
        self, allow_torch_compile_fusion
    ):
        """Test: fp16 kernel with fp32 epilogue (chained dtype promotion)."""
        m, n = 64, 128

        def f(x, y, *, _kernels=(k_add,)):
            # Prologue: ops before kernel (stays fp16)
            x_processed = torch.sigmoid(x) + 0.1
            # Use k_add with x_processed added to itself (equivalent to *2)
            out = _kernels[0](x_processed, x_processed)
            # Epilogue: chained ops after kernel
            out = torch.sigmoid(out)
            out = torch.relu(out)
            out = torch.tanh(out)
            return out * y  # fp16 * fp32 -> fp32

        x = torch.randn(m, n, device=DEVICE, dtype=HALF_DTYPE)
        y = torch.randn(n, device=DEVICE, dtype=torch.float32)
        torch.sigmoid(x) + 0.1
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            # Prologue not fused due to inductor's low-precision heuristic.
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_original_twice_in_output(
        self, allow_torch_compile_fusion
    ):
        """Test: same unmutated original appears twice in output tuple.

        This tests that when the same FX node appears multiple times as a graph
        output, all references correctly read from the preserved original buffer.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            result = torch.relu(result) + 1.0
            # Return x twice - both should be unchanged
            return result, x, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_view_of_original_as_output(
        self, allow_torch_compile_fusion
    ):
        """Test: view of original is output alongside clone-then-mutate.

        This tests that views derived from the original also see the preserved
        pre-mutation value.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_view = x.view(-1)  # view of original
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            result = torch.relu(result) + 1.0
            # Both x and view of x should be unchanged
            return result, x, x_view

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_transform_original(self, allow_torch_compile_fusion):
        """Test: original undergoes computation before being output.

        This tests that computations on the original (like x + 1) use the
        pre-mutation value, not the mutated value.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            result = torch.relu(result) + 1.0
            # x + 1 should use pre-mutation value of x
            return result, x + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_chained_kernels(self, allow_torch_compile_fusion):
        """Test: two kernel calls, each with clone-then-mutate pattern.

        This tests complex graphs with multiple HOPs where each needs
        independent cloning to preserve originals.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # First kernel: mutate clone of x
            x_clone1 = x.clone()
            result1 = _kernels[0](x_clone1, y)
            # Second kernel: mutate the result of first kernel
            ones = torch.ones_like(result1)
            result2 = _kernels[0](result1, ones)
            result2 = torch.relu(result2) + 1.0
            # Both x and y should be unchanged
            return result2, x, y

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=6 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_of_view_then_mutate(self, allow_torch_compile_fusion):
        """Test: clone a view, mutate the clone, original unchanged.

        This tests that cloning a view and mutating the clone doesn't affect
        the original base tensor.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # Create a view, clone it, mutate the clone
            x_view = x.view(-1)
            x_view_clone = x_view.clone()
            result = _kernels[0](x_view_clone, y.view(-1))
            result = torch.relu(result) + 1.0
            # Original x should be unchanged
            return result, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_multiple_clones_same_tensor(self, allow_torch_compile_fusion):
        """Test: multiple clones of same tensor, each mutated independently.

        This tests that when the same original is cloned multiple times and
        each clone is mutated, the original remains unchanged.
        """

        def f(
            x: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            # Create two clones
            x_clone1 = x.clone()
            x_clone2 = x.clone()
            # Mutate first clone
            ones = torch.ones_like(x_clone1)
            result1 = _kernels[0](x_clone1, ones)
            # Mutate second clone
            twos = ones * 2
            result2 = _kernels[0](x_clone2, twos)
            result1 = torch.relu(result1) + 1.0
            result2 = torch.relu(result2) + 1.0
            # x should be unchanged
            return result1, result2, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_transposed(self, allow_torch_compile_fusion):
        """Test: clone transposed tensor, mutate clone, original unchanged.

        This tests non-contiguous tensor handling in the clone-then-mutate pattern.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # Transpose x, clone the transpose, mutate
            x_t = x.T
            x_t_clone = x_t.clone()
            y_t = y.T
            result = _kernels[0](x_t_clone, y_t)
            result = torch.relu(result) + 1.0
            # Original x should be unchanged (not transposed)
            return result, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_with_inplace_epilogue(self, allow_torch_compile_fusion):
        """Test: in-place PyTorch op on mutated result.

        This tests interaction between Helion mutation and PyTorch in-place ops.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            result = result.mul_(2.0)  # in-place PyTorch op
            result = torch.relu(result) + 1.0
            return result, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_result_used_twice(self, allow_torch_compile_fusion):
        """Test: mutated result is used in multiple computations.

        This tests that the mutated clone can be used multiple times while
        the original remains unchanged.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            # Use result in two different computations
            out1 = torch.relu(result) + 1.0
            out2 = result.sum()
            return out1, out2, x

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_identical_aliased_three_args(self, allow_torch_compile_fusion):
        """Test: same tensor passed as three different mutated arguments raises error."""
        if not allow_torch_compile_fusion:
            self.skipTest(
                "Aliased mutation only detected with torch.compile fusion enabled"
            )

        @helion.kernel(autotune_effort="none")
        def k_add_to_three(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            """Add 1 to x, 2 to y, 3 to z (which may all alias)."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + 1
                y[tile] = y[tile] + 2
                z[tile] = z[tile] + 3
            return x

        def f(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            w = w * 2.0
            a = w.clone()
            result = k_add_to_three(a, a, a)
            return torch.relu(result) + 1.0, w

        w = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (w,),
            kernels=[k_add_to_three],
            expected_error=(
                torch._dynamo.exc.InternalTorchDynamoError,
                "does not support multiple mutated arguments that share storage",
            )
            if _captured_as_hop()
            else None,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_original_reduction_as_output(
        self, allow_torch_compile_fusion
    ):
        """Test: reduction of original as output alongside mutation.

        This tests that reductions (like sum) on the original use the
        pre-mutation value.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            result = torch.relu(result) + 1.0
            # sum of x should use pre-mutation value
            return result, x.sum()

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_mutate_both_inputs_as_outputs(self, allow_torch_compile_fusion):
        """Test: clone x, mutate clone, return result along with both x and y unchanged.

        This tests that non-mutated inputs (y) are also correctly handled
        when mutated inputs have clone-then-mutate pattern.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            x_clone = x.clone()
            result = _kernels[0](x_clone, y)
            result = torch.relu(result) + 1.0
            # Both x and y should be unchanged
            return result, x, y

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_multiple_chained_views_mutate(self, allow_torch_compile_fusion):
        """Test: clone then many chained view ops, mutate, original unchanged.

        This tests that clone detection correctly traces through multiple
        consecutive view operations: clone -> t -> contiguous -> view -> flatten -> mutate
        """

        @helion.kernel(autotune_effort="none")
        def k_add_inplace_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """1D in-place add."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + y[tile]
            return x

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace_1d,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # Clone then multiple chained views
            x_clone = x.clone()
            x_t = x_clone.t()  # (8, 4)
            x_contig = x_t.contiguous()  # Makes a copy since t() is non-contiguous!
            x_view = x_contig.view(32)  # (32,)
            y_flat = y.flatten()
            result = _kernels[0](x_view, y_flat)
            result = torch.relu(result) + 1.0
            # x.sum() should use pre-mutation value of x
            return result, x.sum()

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace_1d],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_with_multiple_views_one_mutated(self, allow_torch_compile_fusion):
        """Test: clone with multiple views, only one is mutated.

        This tests that when a clone has multiple views and only one is mutated,
        the other view correctly sees the mutation (since both views share the
        same clone's storage in eager mode).

        The fix works by detecting whether the original tensor (before clone) has
        direct (non-view) uses in the output. If all uses of the original go through
        views (sibling views of the mutated input), we don't clone at Inductor level,
        allowing the mutation to propagate correctly to sibling views.
        """

        @helion.kernel(autotune_effort="none")
        def k_add_inplace_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """1D in-place add."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + y[tile]
            return x

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace_1d,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # Clone then create two different views
            x_clone = x.clone()
            x_flat = x_clone.flatten()  # view 1 - will be mutated
            x_transposed = x_clone.t()  # view 2 - not mutated, used in output
            y_flat = y.flatten()
            result = _kernels[0](x_flat, y_flat)
            result = torch.relu(result) + 1.0
            # x_transposed should use pre-mutation value (same as x.t() since clone was made)
            return result, x_transposed.sum()

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace_1d],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_two_clones_of_same_tensor_both_mutated(self, allow_torch_compile_fusion):
        """Test: create two clones of same tensor, pass both to kernel, both mutated.

        This tests that when two independent clones are made from the same tensor
        and both are passed to the kernel as different arguments, the original
        tensor remains unchanged and both clones receive independent mutations.
        """

        @helion.kernel(autotune_effort="none")
        def k_add_two_inplace(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """Add 1 to x and 2 to y (mutates both)."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + 1
                y[tile] = y[tile] + 2
            return x + y

        def k_add_two_inplace_ref(x, y):
            x.add_(1)
            y.add_(2)
            return x + y

        def f(
            x: torch.Tensor, *, _kernels=(k_add_two_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            # Create two independent clones of x
            clone1 = x.clone()
            clone2 = x.clone()
            # Both clones are mutated
            result = _kernels[0](clone1, clone2)
            result = torch.relu(result) + 1.0
            # x should be unchanged (both mutations happened to clones)
            return result, x.sum()

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_two_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_two_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_passed_to_two_kernels(self, allow_torch_compile_fusion):
        """Test: same clone passed to two different kernels in sequence.

        The first kernel mutates the clone, then a second kernel uses it.
        The original tensor should remain unchanged.

        Uses graph-level clone cache to share clones across kernels.
        """

        @helion.kernel(autotune_effort="none")
        def k_add_one(x: torch.Tensor) -> torch.Tensor:
            """Add 1 to x."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + 1
            return x

        @helion.kernel(autotune_effort="none")
        def k_mul_two(x: torch.Tensor) -> torch.Tensor:
            """Multiply x by 2."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] * 2
            return x

        def k_add_one_ref(x):
            x.add_(1)
            return x

        def k_mul_two_ref(x):
            x.mul_(2)
            return x

        def f(
            x: torch.Tensor, *, _kernels=(k_add_one, k_mul_two)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            x_clone = x.clone()
            # First kernel mutates clone
            _ = _kernels[0](x_clone)
            # Second kernel mutates same clone
            result = _kernels[1](x_clone)
            result = torch.relu(result) + 1.0
            # x.sum() should use pre-mutation value of x
            return result, x.sum()

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        warmup1 = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        warmup2 = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        k_add_one.reset()
        k_mul_two.reset()
        _ = k_add_one(warmup1)
        _ = k_mul_two(warmup2)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_one, k_mul_two],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=5 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_one_ref, k_mul_two_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_clone_then_repeat_mutate(self, allow_torch_compile_fusion):
        """Test: clone then repeat (expansion), mutate.

        repeat(1,1) is a no-op that may be optimized away. Clone detection
        traces through no-op repeats to find the underlying clone.
        """

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add_inplace,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            # Clone then repeat (repeat creates a new tensor, not a view)
            x_clone = x.clone()
            x_repeated = x_clone.repeat(1, 1)  # Same shape, but new tensor
            result = _kernels[0](x_repeated, y)
            result = torch.relu(result) + 1.0
            # x.sum() should use pre-mutation value of x
            return result, x.sum()

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_dynamic_shapes_rejects_static_shapes(self, allow_torch_compile_fusion):
        """Regression: static_shapes=True must be rejected with dynamic=True.

        When torch.compile(dynamic=True) is used, tensor dimensions are
        symbolic.  A kernel with static_shapes=True would bake placeholder
        sizes (e.g. 64) into the generated Triton code instead of the real
        sizes, producing wrong results at runtime.  We now raise a clear
        error instead.
        """

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            return _kernels[0](x, y)

        x = torch.randn(2, 3, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 3, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            dynamic=True,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_error=(RuntimeError, "static_shapes=True.*dynamic=True")
            if _captured_as_hop()
            else None,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_basic(self, allow_torch_compile_fusion):
        """Test: kernel with dynamic shapes enabled."""

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0](x, y)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        # dynamic=True requires static_shapes=False on the kernel
        self.addCleanup(
            setattr, k_add.settings, "static_shapes", k_add.settings.static_shapes
        )
        k_add.settings.static_shapes = False
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            dynamic=True,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfFn(
        lambda: not _captured_as_hop(),
        "only the HOP capture checks the host trace between capture and lowering",
    )
    def test_dynamic_kernel_static_and_sliced_dims(self, allow_torch_compile_fusion):
        """Test: a static_shapes=False kernel captured as the HOP binds the
        same host trace at capture and lowering, with dims Dynamo keeps
        static (dynamic=False at (4, 8)) and with a slice's compound size
        (x[1:] under dynamic=True)."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def k_row_scale(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m, tile_n] = x[tile_m, tile_n] * w[tile_n]
            return out

        def f(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return k_row_scale(x * 2.0, w) + 1.0

        def f_sliced(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return k_row_scale(x[1:] * 2.0, w) + 1.0

        w = torch.randn(8, device=DEVICE, dtype=torch.float32)
        for fn, rows in ((f, 4), (f_sliced, 5)):
            x = torch.randn(rows, 8, device=DEVICE, dtype=torch.float32)
            for dynamic in (False, True):
                with self.subTest(fn=fn.__name__, dynamic=dynamic):
                    self._run_compile_test(
                        fn,
                        (x, w),
                        kernels=[k_row_scale],
                        dynamic=dynamic,
                        allow_torch_compile_fusion=allow_torch_compile_fusion,
                    )

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_compound_output_exprs(self):
        """Compound sizes, strides and scalar results must stay symbolic."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def resize(
            x: torch.Tensor,
        ) -> tuple[torch.Tensor, int, float, int, int, int, int]:
            b, m, n = x.shape
            out = x.new_empty((b, m // 2, 2 * n))
            for k, i, j in hl.tile(out.shape):
                out[k, i, j] = x[k, i, j.index % n]
            return (
                out,
                (b - n) % 3 + 1,
                round(b / 3, 1),
                round(n / 3),
                math.floor(n / 3),
                math.ceil(n / 3),
                math.trunc(-n / 3),
            )

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            fn = torch.compile(
                lambda x: resize(x[:, 1:, :] * 2),
                backend=counter,
                fullgraph=True,
                dynamic=True,
            )
            for b, m, n in ((3, 7, 13), (5, 9, 17)):
                x = torch.randn((b, m + 1, n), device=DEVICE)
                rows = x[:, 1 : 1 + m // 2, :] * 2
                expected = torch.cat([rows, rows], dim=-1)
                torch.testing.assert_close(
                    fn(x),
                    (
                        expected,
                        (b - n) % 3 + 1,
                        round(b / 3, 1),
                        round(n / 3),
                        n // 3,
                        (n + 2) // 3,
                        -(n // 3),
                    ),
                    check_stride=True,
                )
        self.assertEqual(counter.frame_count, 1)

    def _check_nested_compound_results(
        self, fn: Callable[[torch.Tensor], torch.Tensor]
    ) -> CompileCounterWithBackend:
        """Run ``fn``, in which a nested tracer calls k_half_rows_count as
        the first use of its operand, at two shapes under Inductor."""
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
            for b, m, n in ((2, 6, 4), (3, 9, 5)):
                x = torch.randn(b, m, n, device=DEVICE, requires_grad=True)
                torch.testing.assert_close(compiled(x), k_half_rows_count_ref(x))
        return counter

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_compound_results_in_cond(self):
        """The operand is lifted into the branch before the result spec is
        built: the compound size and scalar stay symbolic.  PyTorch before
        2.14 rejects the stride n * Max(1, m // 2) of any contiguous branch
        output, so there the size m is specialized instead."""
        counter = self._check_nested_compound_results(
            lambda x: torch.cond(
                x.sum() > 0, half_rows_times_count, half_rows_times_count, (x,)
            )
        )
        self.assertEqual(
            counter.frame_count, 1 if requires_torch_version("2.14") else 2
        )

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_compound_results_in_nested_compile_region(self):
        """The operand is lifted into the region before the result spec is built."""
        region = torch.compiler.nested_compile_region(half_rows_times_count)
        counter = self._check_nested_compound_results(region)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_compound_results_in_autograd_function(self):
        """The operand is lifted into the forward before the result spec is built."""
        counter = self._check_nested_compound_results(HalfRowsTimesCount.apply)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_export_compound_results(self):
        """Strict export binds the inputs' sizes, of the program and of a
        cond branch, to rebuild a compound size and scalar, also through a
        slice."""

        class Exported(torch.nn.Module):
            def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
                super().__init__()
                self.fn = fn

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fn(x)

        def in_cond(
            fn: Callable[[torch.Tensor], torch.Tensor],
        ) -> Callable[[torch.Tensor], torch.Tensor]:
            return lambda x: torch.cond(x.sum() > 0, fn, fn, (x,))

        def sliced(x: torch.Tensor) -> torch.Tensor:
            return half_rows_times_count(x[:, 1:])

        cases = (
            (sliced, True),
            # Before 2.14, cond rejects the Max(1, m // 2) stride (see above).
            (in_cond(half_rows_times_count), requires_torch_version("2.14")),
            (in_cond(sliced), requires_torch_version("2.14")),
        )
        for index, (fn, dynamic) in enumerate(cases):
            with self.subTest(case=index):
                torch._dynamo.reset()
                program = torch.export.export(
                    Exported(fn),
                    (torch.randn(2, 7, 4, device=DEVICE),),
                    dynamic_shapes={"x": {1: torch.export.Dim.AUTO}},
                    strict=True,
                )
                self.assertEqual(bool(program.range_constraints), dynamic)
                for m in (7, 10) if dynamic else (7,):
                    x = torch.randn(2, m, 4, device=DEVICE)
                    expected = k_half_rows_count_ref(x[:, 1:] if index != 1 else x)
                    torch.testing.assert_close(program.module()(x), expected)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_compound_input_size_arithmetic(self):
        """Host arithmetic on an input size that is compound in the caller
        folds alike at capture and at the Inductor lowering: ``(m - 1) + 1``
        for ``x[1:]``, and ``(m // 2) // 2`` for a kernel fed by another
        kernel's ``m // 2`` rows."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def shrink(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            m, n = x.shape
            out = x.new_empty((m // 2, n))
            for i, j in hl.tile(out.shape):
                out[i, j] = x[i, j] + 1
            return out, m + 1

        def sliced(x: torch.Tensor) -> torch.Tensor:
            out, rows = shrink(x[1:])
            return out * rows

        def chained(x: torch.Tensor) -> torch.Tensor:
            out, rows = shrink(shrink(x)[0])
            return out * rows

        def sliced_ref(x: torch.Tensor) -> torch.Tensor:
            return (x[1 : 1 + (x.size(0) - 1) // 2] + 1) * x.size(0)

        def chained_ref(x: torch.Tensor) -> torch.Tensor:
            return (x[: x.size(0) // 4] + 2) * (x.size(0) // 2 + 1)

        # chained at 2 rows binds the single row of the first result as a
        # literal, as Dynamo binds a size of 1; 16 and 21 share one graph.
        for fn, ref, sizes, frames in (
            (sliced, sliced_ref, (8, 11), 1),
            (chained, chained_ref, (2, 16, 21), 2),
        ):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in sizes:
                    x = torch.randn(m, 4, device=DEVICE)
                    torch.testing.assert_close(compiled(x), ref(x))
            self.assertEqual(counter.frame_count, frames)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_empty_like_of_compound_size(self):
        """empty_like proves the layout of an input whose inner size is
        compound in the caller (another kernel's ``m // 2`` rows, or
        ``x[:, 1:] * 2``): Dynamo guards that the size is above 1, and one
        compile serves every such size, with the graph backend that runs the
        kernel and with Inductor."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            b, m, n = x.shape
            out = x.new_empty([b, m // 2, n])
            for tb, tm, tn in hl.tile(out.shape):
                out[tb, tm, tn] = x[tb, tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def double(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2
            return out

        for backend in ("eager", "inductor"):
            for fn, ref in (
                (
                    lambda x: double(half_rows(x)),
                    lambda x: (x[:, : x.size(1) // 2] + 1) * 2,
                ),
                (lambda x: double(x[:, 1:] * 2), lambda x: x[:, 1:] * 4),
            ):
                torch._dynamo.reset()
                counter = CompileCounterWithBackend(backend)
                with fresh_cache():
                    compiled = torch.compile(
                        fn, backend=counter, fullgraph=True, dynamic=True
                    )
                    for shape in ((2, 8, 6), (3, 11, 5), (2, 14, 6)):
                        x = torch.randn(shape, device=DEVICE)
                        torch.testing.assert_close(compiled(x), ref(x))
                self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_strides_of_views(self):
        """Strides that are symbols of their own.  A result of static sizes
        whose stride reads a sliced input's size keeps that stride in the
        graph (the lowering's own symbol for it is not Inductor's), and a
        host read of the stride of a stepped view, a caller symbol that no
        size names, is one symbol at capture and at lowering."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def spaced(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_strided(
                [3, 2], [x.size(0) + 2, 1], dtype=x.dtype, device=x.device
            )
            for ti, tj in hl.tile([3, 2]):
                out[ti, tj] = (ti.index[:, None] * 10 + tj.index[None, :]).to(x.dtype)
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def stride_of(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = x.new_empty([x.size(0), x.size(1)])
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + 1
            return out, x.stride(0)

        def stride_added(x: torch.Tensor) -> torch.Tensor:
            out, stride = stride_of(x[:, ::2])
            return out + stride

        grid = torch.tensor([[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]], device=DEVICE)
        for fn, ref in (
            (lambda x: spaced(x[1:]) * 1.0, lambda x: grid),
            (stride_added, lambda x: x[:, ::2] + 1 + x.size(1)),
        ):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m, n in ((6, 9), (10, 13)):
                    x = torch.randn(m, n, device=DEVICE)
                    torch.testing.assert_close(compiled(x), ref(x))
            self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_code_on_another_kernels_rows(self):
        """A kernel fed by another kernel's ``m // 2`` rows, a size that the
        caller's ShapeEnv cannot solve for ``m``.  A result that capture
        cannot rebuild (a float remainder whose trunc SymPy drops, PyTorch
        2.15 and later) and hl.specialize of the size each fix it: every
        size compiles and is right, also under Inductor, whose lowering
        binds a placeholder for a size that capture left a symbol.  A
        cosine of the rows is rebuilt, and host code that decides as the
        placeholder does fixes nothing: one compile each."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def cosine(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, torch._sym_cos(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def bucketed(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _trunc_mod(x.size(0) / 2, 2.0)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def bounded(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            rows = min(x.size(0), 4096)
            out = torch.empty_like(x)
            for tile in hl.tile([rows, x.size(1)]):
                out[tile] = x[tile] + 1
            return out, x.size(0) + 1

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def specialized(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            rows = hl.specialize(x.size(0))
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, rows

        # 6, 7 and 12, 13 have the same rows: one compile each where the
        # rows are fixed.
        for kernel, count, sizes, frames in (
            (cosine, math.cos, (6, 14, 7, 12, 13), 1),
            (
                bucketed,
                lambda rows: math.trunc(rows / 2 % 2.0),
                (6, 14, 7, 12, 13),
                3 if _TRUNC_OF_FLOAT_REMAINDER_DROPPED else 1,
            ),
            (bounded, lambda rows: rows + 1, (6, 14, 7, 12, 13), 1),
            (specialized, lambda rows: rows, (6, 14, 7, 12, 13), 3),
        ):

            def fn(x: torch.Tensor, kernel=kernel) -> torch.Tensor:
                out, value = kernel(half_rows(x))
                return out + value

            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in sizes:
                    x = torch.randn(m, 4, device=DEVICE)
                    torch.testing.assert_close(
                        compiled(x), x[: m // 2] + 2 + count(m // 2)
                    )
            self.assertEqual(counter.frame_count, frames)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_decision_against_the_lowering_placeholder(self):
        """A kernel fed by another kernel's ``m // 2`` rows whose host code
        decides on them otherwise than the Inductor lowering's placeholder
        of 64 rows would (min(rows, 5) below 5 rows, an equality, a quotient
        or a root that is undefined there).  The lowering would refuse that
        trace, where the rows were the first call's literal before results
        were rebuilt, so capture fixes them: each row count compiles and is
        right."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def capped(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, min(x.size(0), 5) + 1

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def eleven_at_three(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _eleven_at_three(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def near_placeholder(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            # Undefined at the lowering's placeholder of 64 rows.
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, min(128 // (x.size(0) - 64), 5)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def far_from_hundred(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _eleven_beyond_root_five(x.size(0))

        # The capped count takes its constant arm at 7 rows, under a guard
        # of the caller: the 2 rows after it are captured again.
        for kernel, count, sizes, frames in (
            (capped, lambda rows: min(rows, 5) + 1, (6, 7, 14, 4), 3),
            (eleven_at_three, lambda rows: 11 if rows == 3 else 12, (6, 7, 8), 2),
            (near_placeholder, lambda rows: min(128 // (rows - 64), 5), (160, 162), 2),
            (
                far_from_hundred,
                lambda rows: 11 if math.sqrt(rows - 100) > 5 else 12,
                (272, 250),
                2,
            ),
        ):

            def fn(x: torch.Tensor, kernel=kernel) -> torch.Tensor:
                out, value = kernel(half_rows(x))
                return out + value

            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in sizes:
                    x = torch.randn(m, 4, device=DEVICE)
                    torch.testing.assert_close(
                        compiled(x), x[: m // 2] + 2 + count(m // 2)
                    )
            self.assertEqual(counter.frame_count, frames)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_decision_on_a_view_or_without_a_result(self):
        """A host decision that the Inductor lowering's placeholder would
        take the other way fixes a view of another kernel's ``m // 2`` rows
        as it fixes the rows, also in a kernel without a result."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def near_placeholder(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            # Undefined at the lowering's placeholder of 64 rows.
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, min(128 // (x.size(0) - 64), 5)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def fill_head(x: torch.Tensor, out: torch.Tensor) -> None:
            rows = min(x.size(0), 5)
            for tm, tn in hl.tile([rows, x.size(1)]):
                out[tm, tn] = x[tm, tn] + 1

        def of_view(x: torch.Tensor) -> torch.Tensor:
            out, value = near_placeholder(half_rows(x)[1:])
            return out + value

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(
                of_view, backend=counter, fullgraph=True, dynamic=True
            )
            for m in (162, 166):
                x = torch.randn(m, 4, device=DEVICE)
                rows = m // 2 - 1
                torch.testing.assert_close(
                    compiled(x), x[1 : m // 2] + 2 + min(128 // (rows - 64), 5)
                )
        self.assertEqual(counter.frame_count, 2)

        # A kernel without a result.
        def filled(x: torch.Tensor) -> torch.Tensor:
            half = half_rows(x)
            out = torch.zeros_like(half)
            fill_head(half, out)
            return out

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(
                filled, backend=counter, fullgraph=True, dynamic=True
            )
            for m in (6, 8, 7):
                x = torch.randn(m, 4, device=DEVICE)
                torch.testing.assert_close(compiled(x), x[: m // 2] + 2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_number_undefined_at_the_lowering_placeholder(self):
        """A kernel fed by another kernel's ``m // 2`` rows that returns a
        number which the Inductor lowering cannot compute at its placeholder
        of 64 rows, under no comparison of the kernel's: an arcsine of
        rows / 10, a quotient by rows - 64, a hyperbolic cosine that
        overflows.  The lowering would fail there, where the rows were the
        first call's literal before results were rebuilt, so capture fixes
        them: each row count compiles and is right."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def arcsine(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _asin_of_tenth(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def quotient(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _quotient_by_distance_to_64(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def overflowing(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _cosh_of_twelve_times_distance_to_3(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def towering(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, 1 << (1 << (x.size(0) - 30))

        for kernel, count, sizes in (
            (arcsine, lambda rows: math.asin(rows / 10), (6, 8, 7)),
            (quotient, lambda rows: 128 // (rows - 64), (160, 162, 161)),
            (overflowing, lambda rows: math.cosh((rows - 3) * 12), (6, 8, 7)),
        ):

            def fn(x: torch.Tensor, kernel=kernel) -> torch.Tensor:
                out, value = kernel(half_rows(x))
                return out + value

            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in sizes:
                    x = torch.randn(m, 4, device=DEVICE)
                    torch.testing.assert_close(
                        compiled(x), x[: m // 2] + 2 + count(m // 2)
                    )
            self.assertEqual(counter.frame_count, 2)

        # 1 << 2**34 at the placeholder: the check stops at int64 and builds
        # no such integer.
        def shifted_twice(x: torch.Tensor) -> torch.Tensor:
            out, value = towering(half_rows(x))
            return out + value

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            shifted_twice, backend=counter, fullgraph=True, dynamic=True
        )
        for m in (62, 64):
            x = torch.randn(m, 4, device=DEVICE)
            torch.testing.assert_close(
                compiled(x), x[: m // 2] + 2 + (1 << (1 << (m // 2 - 30)))
            )
        self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_size_undefined_at_the_lowering_placeholder(self):
        """A kernel fed by another kernel's ``m // 2`` rows that allocates a
        tensor whose size is no size at the Inductor lowering's placeholder
        of 64 rows: rows - 100 rows, as its result or beside it, which torch
        refuses as negative, and 1 << (rows - 134) rows, a negative shift.
        The rows were the first call's literal before results were rebuilt,
        so capture fixes them: each row count compiles and is right."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def beyond_hundred(x: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros([x.size(0) - 100, x.size(1)])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def with_scratch(x: torch.Tensor) -> torch.Tensor:
            scratch = x.new_zeros([x.size(0) - 100, x.size(1)])
            out = torch.empty_like(x)
            for tm, tn in hl.tile(scratch.shape):
                scratch[tm, tn] = x[tm, tn] + 1
            for tm, tn in hl.tile(x.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def shifted(x: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros([1 << (x.size(0) - 134), x.size(1)])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        for kernel, rows_of_result in (
            (beyond_hundred, lambda rows: rows - 100),
            (with_scratch, lambda rows: rows),
            (shifted, lambda rows: 1 << (rows - 134)),
        ):

            def fn(x: torch.Tensor, kernel=kernel) -> torch.Tensor:
                return kernel(half_rows(x)) + 1

            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in (272, 280, 273):
                    x = torch.randn(m, 4, device=DEVICE)
                    torch.testing.assert_close(
                        compiled(x), x[: rows_of_result(m // 2)] + 3
                    )
            self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_rebuilt_rows_reached_another_way(self):
        """Another kernel's rebuilt size reaches a kernel as a stride, after
        an equality guard of the graph replaced its symbol, and as the
        bound of a slice by that kernel's number.  Host code that decides
        or divides otherwise at the Inductor lowering's placeholder fixes
        it in each: every size compiles and is right."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def with_half_count(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, x.size(0) // 2

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_cols(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m, n // 2])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def by_stride(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _quotient_by_stride_minus_one(x.stride(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def capped(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, min(x.size(0), 5) + 1

        def stride_of_cols(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            # The stride of the [4, n // 2] result is n // 2, and 1 at the
            # lowering's placeholder.
            out, value = by_stride(half_cols(x.T))
            return (out + value).T

        def after_equality(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            # The addition guards m - 4 == w's rows, which turns m into
            # those rows + 4: y has w // 2 + 2 rows then, and its view
            # w // 2 + 1.
            y = half_rows(x)
            total = (x[4:] + w).sum()
            out, value = capped(y[1:])
            return out + value + total * 0

        def sliced_by_number(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            # No tensor has m // 2 rows before the slice.
            same_rows, count = with_half_count(x)
            out, value = capped(same_rows[:count])
            return out + value

        for fn, expected in (
            (stride_of_cols, lambda x, m: x[: m // 2] + 2 + 128 // (m // 2 - 1)),
            (
                after_equality,
                lambda x, m: x[1 : m // 2] + 2 + min(m // 2 - 1, 5) + 1,
            ),
            (sliced_by_number, lambda x, m: x[: m // 2] + 2 + min(m // 2, 5) + 1),
        ):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in (8, 10):
                    x = torch.randn(m, 4, device=DEVICE)
                    w = torch.randn(m - 4, 4, device=DEVICE)
                    torch.testing.assert_close(compiled(x, w), expected(x, m))
            self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_kernel_that_needs_literal_rows(self):
        """A kernel that cannot be traced for a symbolic size (an ``if`` on
        it in the kernel's body, ``float()`` of it, a comparison of it as
        the result, ``torch.empty_like`` of a slice from it) got another
        kernel's ``m // 2`` rows as the first call's literal before results
        were rebuilt.  Capture now traces it for the rows' value under a
        guard: one graph per row count, each right."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def branches(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            if x.size(0) > 40:
                value = 1
            else:
                value = 2
            return out, value

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def converts(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _half_as_float(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def compares(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _more_than_40(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def tail(x: torch.Tensor) -> torch.Tensor:
            rows = x.size(0)
            out = torch.empty_like(x[rows - 2 :])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        def with_number(kernel: Any) -> Any:
            def fn(x: torch.Tensor) -> torch.Tensor:
                out, value = kernel(half_rows(x))
                return out + value

            return fn

        for fn, expected, backend in (
            (
                with_number(branches),
                lambda x, rows: x[:rows] + 2 + (1 if rows > 40 else 2),
                "inductor",
            ),
            (
                with_number(converts),
                lambda x, rows: x[:rows] + 2 + rows * 0.5,
                "eager",
            ),
            (
                with_number(compares),
                lambda x, rows: x[:rows] + 2 + (rows > 40),
                "eager",
            ),
            (
                lambda x: tail(half_rows(x)) * 2,
                lambda x, rows: (x[:2] + 2) * 2,
                "eager",
            ),
        ):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend(backend)
            with (
                fresh_cache(),
                self.assertLogs("helion._compiler._dynamo.variables", "INFO") as logs,
            ):
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in (8, 90, 10):
                    x = torch.randn(m, 4, device=DEVICE)
                    torch.testing.assert_close(compiled(x), expected(x, m // 2))
            self.assertEqual(counter.frame_count, 3)
            # The error that the symbolic rows raised is logged.
            self.assertIn("is traced for the values", logs.output[0])

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_decision_fixes_no_other_size(self):
        """Only a size that a capture rebuilt for another kernel's result is
        fixed for a host decision that the lowering's placeholder would
        take the other way.  Any other size keeps what it had: one compile
        with the eager graph backend."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def near_placeholder(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            # Undefined at the lowering's placeholder of 64 rows.
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, min(128 // (x.size(0) - 64), 5)

        # A result size that cancels to a number is no rebuilt size: a
        # later size that holds that number is not fixed.
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def tail(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros(x.size(0) - y.size(0))
            for t in hl.tile(out.size(0)):
                out[t] = x[t] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def bounded_sum(x: torch.Tensor) -> torch.Tensor:
            rows = min(x.size(0), 32)
            out = x.new_zeros([32])
            for t in hl.tile(rows):
                out[t] = x[t] + 1
            return out

        def tail_then_doubled(x: torch.Tensor) -> torch.Tensor:
            two = tail(x, x[2:])
            return bounded_sum(torch.cat((x, x)))[:2] + two

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            tail_then_doubled, backend=counter, fullgraph=True, dynamic=True
        )
        for m in (5, 6, 7):
            x = torch.randn(m, device=DEVICE)
            torch.testing.assert_close(compiled(x), x[:2] + 1 + x[:2] + 1)
        self.assertEqual(counter.frame_count, 1)

        # A plain size keeps what it had: no size is fixed, and a comparison
        # that is undefined at the placeholder is not evaluated there.
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            lambda x: near_placeholder(x)[1],
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for m in (80, 82):
            self.assertEqual(compiled(torch.randn(m, 4, device=DEVICE)), 5)
        self.assertEqual(counter.frame_count, 1)

        # Nor is a size that only shares a function with a rebuilt value:
        # m // 2 rows of a slice beside another kernel's number m // 2 + 1.
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def with_count(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, x.size(0) // 2 + 1

        def beside_a_number(x: torch.Tensor) -> torch.Tensor:
            plus_one, _ = with_count(x)
            return bounded_sum(x[: x.size(0) // 2])[:4] + plus_one[:4]

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            beside_a_number, backend=counter, fullgraph=True, dynamic=True
        )
        for m in range(10, 28, 2):
            x = torch.randn(m, device=DEVICE)
            torch.testing.assert_close(compiled(x), 2 * x[:4] + 2)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_decision_on_rebuilt_rows_is_guarded(self):
        """A host decision on another kernel's ``m // 2`` rows becomes a guard
        of the caller, and one that comes out otherwise than at the Inductor
        lowering's placeholder fixes the rows as well: a helper's parity
        test is right at 7, 6, 9 and 8 rows, with one graph for the even
        ones.  On data-dependent rows it keeps its outcome, as before."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def by_parity(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _one_if_even(x.size(0))

        def fn(x: torch.Tensor) -> torch.Tensor:
            out, value = by_parity(half_rows(x))
            return out + value

        for backend in ("eager", "inductor"):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend(backend)
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m in (14, 12, 18, 16):
                    x = torch.randn(m, 4, device=DEVICE)
                    rows = m // 2
                    torch.testing.assert_close(
                        compiled(x), x[:rows] + 2 + (1 if rows % 2 == 0 else 2)
                    )
            self.assertEqual(counter.frame_count, 3)

        # No guard can say a decision on data-dependent rows, and no size is
        # there to fix: a loop bound of min(rows, 5) runs as before, right
        # while the rows stay at 5 or more.
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def head_sum(x: torch.Tensor) -> torch.Tensor:
            rows = min(x.size(0), 5)
            out = x.new_zeros([5, x.size(1)])
            for tm, tn in hl.tile([rows, x.size(1)]):
                out[tm, tn] = x[tm, tn] + 1
            return out

        torch._dynamo.reset()
        compiled = torch.compile(
            lambda x: head_sum(half_rows(x)) + 1,
            backend="eager",
            fullgraph=True,
            dynamic=True,
        )
        for m in (20, 24):
            x = torch.randn(m, 4, device=DEVICE)
            torch._dynamo.decorators.mark_unbacked(x, 0)
            torch.testing.assert_close(compiled(x), x[:5] + 3)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_decision_between_rebuilt_and_plain_sizes(self):
        """A host comparison of another kernel's ``m // 2`` rows with the
        columns of the same tensor is a guard of the caller, also where the
        rows are fixed because the Inductor lowering's placeholders (64
        rows, 64 columns) decide otherwise: the comparison then reads the
        columns alone.  Shapes (6, 7), (6, 2) and (8, 7) are each right.  A
        comparison that capture cannot rebuild over the caller's values (a
        float remainder that may have lost a trunc) fixes the columns as
        well as the rows."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_rows(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = x.new_empty([m // 2, n])
            for tm, tn in hl.tile(out.shape):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def below_cols(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _eleven_if_below(x.size(0), x.size(1))

        def fn(x: torch.Tensor) -> torch.Tensor:
            out, value = below_cols(half_rows(x))
            return out + value

        for backend in ("eager", "inductor"):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend(backend)
            with fresh_cache():
                compiled = torch.compile(
                    fn, backend=counter, fullgraph=True, dynamic=True
                )
                for m, n in ((6, 7), (6, 2), (8, 7)):
                    x = torch.randn(m, n, device=DEVICE)
                    torch.testing.assert_close(
                        compiled(x), x[: m // 2] + 2 + (11 if m // 2 < n else 12)
                    )
            self.assertEqual(counter.frame_count, 3)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def remainder_below_cols(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out, _eleven_if_ceiled_remainder_below(x.size(0), x.size(1))

        def unrebuildable(x: torch.Tensor) -> torch.Tensor:
            out, value = remainder_below_cols(half_rows(x))
            return out + value

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            unrebuildable, backend=counter, fullgraph=True, dynamic=True
        )
        # 3 rows: ceil(1.5) + 3 is 5, below 7 columns and not below 4.
        for n, value in ((7, 11), (4, 12), (7, 11)):
            x = torch.randn(6, n, device=DEVICE)
            torch.testing.assert_close(compiled(x), x[:3] + 2 + value)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_piecewise_with_int_argument(self):
        """A choice between a size and an int argument stays symbolic."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def head(x: torch.Tensor, cap: int) -> tuple[torch.Tensor, int, float]:
            n = x.size(0)
            out = x.new_empty([torch.sym_ite(n < cap, n, cap)])
            for t in hl.tile(out.size(0)):
                out[t] = x[t] + 1
            return (
                out,
                x[:cap].size(0) + 1,
                torch.sym_ite(n < cap, torch.sym_float(n), torch.sym_float(cap)),
            )

        def call(x: torch.Tensor) -> tuple[torch.Tensor, int, int, float]:
            out, rows, value = head(x, 5)
            return out * 2, out.size(0), rows, value

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            fn = torch.compile(call, backend=counter, fullgraph=True, dynamic=True)
            for n in (3, 8):
                x = torch.randn(n, device=DEVICE)
                rows = min(n, 5)
                torch.testing.assert_close(
                    fn(x), ((x[:rows] + 1) * 2, rows, rows + 1, float(rows))
                )
        self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_unrebuildable_results_specialize(self):
        """Results that capture cannot rebuild from the caller's sizes
        specialize: one compile per size of x.  Where the trunc stays
        (PyTorch 2.14 and earlier) everything is rebuilt, in one compile."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def bucket(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, int, float]:
            m = x.size(0)
            # SymPy drops the trunc of a float remainder (PyTorch 2.15 and
            # later); the cosine is rebuilt.
            out = x.new_zeros([_trunc_mod(m / 2, 2.0) + 2])
            for t in hl.tile(out.size(0)):
                out[t] = out[t] + 1
            return out, _trunc_mod(m / 2, 2.0), torch._sym_cos(y.size(0))

        def call(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, int, int, float]:
            out, index, cos = bucket(x, y)
            return out * 2, out.size(0), index, cos

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            fn = torch.compile(call, backend=counter, fullgraph=True, dynamic=True)
            for m, n in ((7, 10), (9, 11)):
                out, rows, index, cos = fn(
                    torch.randn(m, device=DEVICE), torch.randn(n, device=DEVICE)
                )
                expected = math.trunc(m / 2 % 2.0)
                self.assertIs(type(index), int)
                self.assertEqual(index, expected)
                self.assertEqual(rows, expected + 2)
                torch.testing.assert_close(
                    out, torch.full((expected + 2,), 2.0, device=DEVICE)
                )
                self.assertEqual(cos, math.cos(n))
        self.assertEqual(
            counter.frame_count, 2 if _TRUNC_OF_FLOAT_REMAINDER_DROPPED else 1
        )

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_truncated_float_remainder_specializes(self):
        """Where SymPy drops the trunc of a float remainder (PyTorch 2.15
        and later), what is left agrees with the result where the remainder
        is whole: at 6 rows, and not at 7 (0.75 for 0.5).  A float remainder
        fixes the sizes it reads there, whatever the first call's are.
        Where the trunc stays, one graph is right for every size, and so it
        is for the floor of the remainder, which is its trunc.  The ceil
        of the trunc is not the ceil of the remainder (1 and 2 at 7 rows):
        it fixes its sizes like the trunc."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def half_bucket(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _trunc_mod(x.size(0) / 2, 2.0) / 2

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        fn = torch.compile(
            lambda x: half_bucket(x)[1], backend=counter, fullgraph=True, dynamic=True
        )
        sizes = (6, 7, 8, 10)
        for m in sizes:
            self.assertEqual(
                fn(torch.randn(m, device=DEVICE)), math.trunc(m / 2 % 2.0) / 2
            )
        self.assertEqual(
            counter.frame_count,
            len(sizes) if _TRUNC_OF_FLOAT_REMAINDER_DROPPED else 1,
        )

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def floored_bucket(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _floor_mod(x.size(0) / 2, 2.0)

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        fn = torch.compile(
            lambda x: floored_bucket(x)[1],
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for m in sizes:
            self.assertEqual(fn(torch.randn(m, device=DEVICE)), math.floor(m / 2 % 2.0))
        self.assertEqual(counter.frame_count, 1)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def ceiled_bucket(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _ceil_of_trunc_mod(x.size(0) / 2, 2.0)

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        fn = torch.compile(
            lambda x: ceiled_bucket(x)[1],
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for m in sizes:
            self.assertEqual(
                fn(torch.randn(m, device=DEVICE)),
                math.ceil(math.trunc(m / 2 % 2.0)),
            )
        self.assertEqual(
            counter.frame_count,
            len(sizes) if _TRUNC_OF_FLOAT_REMAINDER_DROPPED else 1,
        )

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_result_without_a_size_to_fix(self):
        """A result that reads no size a guard could fix.  A trigonometric
        function, for which torch's analysis has no handler, is rebuilt
        like any other: of a number argument, of a stride, of a caller's
        size that holds one, and of data-dependent rows, as a number and in
        the size of a tensor.  A float remainder that may have lost its
        trunc (PyTorch 2.15 and later) is not: of number arguments, alone
        it is the remainder as the result's type, and inside a larger
        expression it is refused, since nothing tells whether it was
        truncated (its floor is its trunc: no refusal); as a number of
        data-dependent rows it is refused.  A compound result of a
        container call over data-dependent rows is refused as before."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def of_number(x: torch.Tensor, k: int) -> tuple[torch.Tensor, float, float]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, torch._sym_cos(k), _half_remainder(k)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def halved_remainder(x: torch.Tensor, k: int) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _halved_half_remainder(k)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def floored_remainder(x: torch.Tensor, k: int) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _floored_half_remainder_plus_one(k)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def remainder_of_remainder(x: torch.Tensor, k: int) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _remainder_of_doubled_bucket(k)

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def cos_of_stride(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, torch._sym_cos(x.stride(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def cos_of_rows(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, torch._sym_cos(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def bucket_of_rows(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, _trunc_of_half_remainder(x.size(0))

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def rows_by_cosine(x: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros([_rows_by_cosine(x.size(0))])
            for t in hl.tile(out.size(0)):
                out[t] = out[t] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def rows_plus_one_of(items: list[torch.Tensor]) -> tuple[torch.Tensor, int]:
            x = items[0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out, x.size(0) + 1

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def plus_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out

        def compile_eager(fn):
            torch._dynamo.reset()
            return torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)

        for fn, number in (
            (lambda x: of_number(x, 7)[1:], lambda n: 7),
            (lambda x: of_number(x, x.size(0))[1:], lambda n: n),
        ):
            compiled = compile_eager(fn)
            for n in (7, 4):
                k = number(n)
                self.assertEqual(
                    compiled(torch.randn(n, device=DEVICE)),
                    (math.cos(k), (k / 2) % 2.0),
                )

        # The floor of a remainder is its trunc: no refusal.
        compiled = compile_eager(lambda x: floored_remainder(x, x.size(0))[1])
        self.assertEqual(compiled(torch.randn(7, device=DEVICE)), 2)

        for kernel, value in ((halved_remainder, 0.75), (remainder_of_remainder, 2)):
            compiled = compile_eager(lambda x, kernel=kernel: kernel(x, x.size(0))[1])
            if _TRUNC_OF_FLOAT_REMAINDER_DROPPED:
                with self.assertRaisesRegex(Exception, "cannot recover a result"):
                    compiled(torch.randn(7, device=DEVICE))
            else:
                # PyTorch 2.14 and earlier keep each trunc in the expression.
                self.assertEqual(compiled(torch.randn(7, device=DEVICE)), value)

        compiled = compile_eager(lambda x: cos_of_stride(x)[1])
        for rows in (3, 5):
            self.assertEqual(compiled(torch.randn(rows, 8, device=DEVICE)), math.cos(8))

        # A size of the caller with a cosine in it, passed through.
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        passed = torch.compile(
            lambda x: plus_one(x.new_zeros(8 + math.floor(math.cos(x.size(0))))),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for n in (3, 6):
            rows = 8 + math.floor(math.cos(n))
            torch.testing.assert_close(
                passed(torch.randn(n, device=DEVICE)), torch.ones(rows, device=DEVICE)
            )
        self.assertEqual(counter.frame_count, 1)

        def sized(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            y = rows_by_cosine(x[x >= 0])
            return y, y.size(0)

        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            # Data-dependent rows: the tensor and the size the caller reads.
            compiled = compile_eager(sized)
            for n in (4, 7):
                rows = math.floor(math.cos(n) * 4) + 6
                out, size = compiled(torch.arange(float(n), device=DEVICE))
                torch.testing.assert_close(out, torch.ones(rows, device=DEVICE))
                self.assertEqual(size, rows)

            compiled = compile_eager(lambda x: cos_of_rows(x[x >= 0])[1])
            for n in (4, 7):
                self.assertEqual(
                    compiled(torch.arange(float(n), device=DEVICE)), math.cos(n)
                )

            compiled = compile_eager(lambda x: rows_plus_one_of([x[x >= 0]])[1])
            with self.assertRaisesRegex(Exception, "data-dependent output shape"):
                compiled(torch.arange(4.0, device=DEVICE))

            compiled = compile_eager(lambda x: bucket_of_rows(x[x >= 0])[1])
            if _TRUNC_OF_FLOAT_REMAINDER_DROPPED:
                with self.assertRaisesRegex(Exception, "data-dependent output shape"):
                    compiled(torch.arange(7.0, device=DEVICE))
            else:
                # PyTorch 2.14 and earlier keep the trunc: rebuilt.
                self.assertEqual(compiled(torch.arange(7.0, device=DEVICE)), 1)

            # A size of the caller that the proxies cannot give the value
            # of (a float remainder that may have lost a trunc) fixes the
            # caller's sizes, and is refused over data-dependent rows.
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("eager")
            ceiled = torch.compile(
                lambda x: plus_one(x.new_zeros(8 + math.ceil(x.size(0) / 2 % 2.0))),
                backend=counter,
                fullgraph=True,
                dynamic=True,
            )
            for n in (6, 7, 9):
                rows = 8 + math.ceil(n / 2 % 2.0)
                torch.testing.assert_close(
                    ceiled(torch.randn(n, device=DEVICE)),
                    torch.ones(rows, device=DEVICE),
                )
            self.assertEqual(
                counter.frame_count, 3 if _TRUNC_OF_FLOAT_REMAINDER_DROPPED else 1
            )
            if _TRUNC_OF_FLOAT_REMAINDER_DROPPED:
                unbacked = torch.arange(6.0, device=DEVICE)
                torch._dynamo.decorators.mark_unbacked(unbacked, 0)
                with self.assertRaisesRegex(Exception, "data-dependent output shape"):
                    ceiled(unbacked)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_checked_output_size_stays_symbolic(self):
        """torch's checks of a new size (``m - m // 3 >= 0``) choose no result."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def rows(x: torch.Tensor) -> torch.Tensor:
            m = x.size(0)
            out = x.new_zeros([math.trunc(-m / 3) + m])
            for t in hl.tile(out.size(0)):
                out[t] = out[t] + 1
            return out

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("eager")
        fn = torch.compile(
            lambda x: rows(x).size(0), backend=counter, fullgraph=True, dynamic=True
        )
        for m in (7, 10):
            self.assertEqual(fn(torch.randn(m, device=DEVICE)), m - m // 3)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_host_equality_of_sliced_and_plain_rows(self):
        """A helper that compares a size that is compound in the caller
        (``x[1:]``) with a plain one fixes neither: capture and lowering take
        the same branch, in one compile."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def add_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            _check_same_rows(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(
                lambda x, y: add_rows(x[1:], y),
                backend=counter,
                fullgraph=True,
                dynamic=True,
            )
            for m in (17, 25, 33):
                x = torch.randn(m, 4, device=DEVICE)
                y = torch.randn(m - 1, 4, device=DEVICE)
                torch.testing.assert_close(compiled(x, y), x[1:] + y)
        self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_result_that_is_empty_at_lowering_placeholders(self):
        """The Inductor lowering binds every dynamic size at one placeholder
        value, where a result of ``m - n`` elements is empty.  Generating
        the kernel must not guard that: the launch grid was 0 then, and the
        result stayed as allocated."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def tail(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros(x.size(0) - y.size(0))
            for t in hl.tile(out.size(0)):
                out[t] = x[t] + 1
            return out

        for name, fn, ref in (
            (
                "independent",
                lambda x, y: tail(x, y),
                lambda x, y: x[: x.size(0) - y.size(0)] + 1,
            ),
            # x[2:] is a size of its own in the kernel's trace.
            ("sliced", lambda x, y: tail(x, x[2:]), lambda x, y: x[:2] + 1),
        ):
            with self.subTest(name):
                torch._dynamo.reset()
                counter = CompileCounterWithBackend("inductor")
                with fresh_cache():
                    compiled = torch.compile(
                        fn, backend=counter, fullgraph=True, dynamic=True
                    )
                    for m, n in ((8, 5), (11, 4)):
                        x = torch.arange(m, device=DEVICE, dtype=torch.float32)
                        y = torch.arange(n, device=DEVICE, dtype=torch.float32)
                        torch.testing.assert_close(compiled(x, y), ref(x, y))
                self.assertEqual(counter.frame_count, 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_symbolic_scalar_argument(self):
        """A symbolic scalar argument, such as another kernel's compound
        result or a size, is guarded and passed as a constant: Dynamo
        recompiles when its value changes, and not for other sizes.  The
        guard on the count, ``2 * m + 1``, fixes m in the caller after the
        first kernel was captured with m as a symbol, so the argument ``m``
        is a constant then; the lowering binds it as captured."""

        def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out, count = k_half_rows_count(x)
            return out, k_scale_by(x, k=count) - k_scale_by(x, x.size(1))

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
            for b, m, n in ((2, 6, 4), (3, 6, 5), (2, 9, 4)):
                x = torch.randn(b, m, n, device=DEVICE)
                expected = (x[:, : m // 2] + 1, x * (m + 1))
                torch.testing.assert_close(compiled(x), expected)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_specialize_after_other_kernel(self):
        """hl.specialize guards a size that an earlier kernel's capture traced
        as a symbol; lowering binds it as a symbol too, as captured."""
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + 1
            return out

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def scale_rows(x: torch.Tensor) -> torch.Tensor:
            m = hl.specialize(x.size(0))
            out = torch.empty_like(x)
            for t in hl.tile(m):
                out[t] = x[t] * 2
            return out

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(
                lambda x: scale_rows(add_one(x)),
                backend=counter,
                fullgraph=True,
                dynamic=True,
            )
            for n in (8, 9):
                x = torch.randn(n, device=DEVICE)
                torch.testing.assert_close(compiled(x), (x + 1) * 2)
        self.assertEqual(counter.frame_count, 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_specialize(self):
        """hl.specialize on dynamic dims installs Dynamo guards and matches lowering."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def k_add_d(x: torch.Tensor) -> torch.Tensor:
            m, d = x.shape
            d = hl.specialize(d)
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :] + d
            return out

        compile_dynamic = functools.partial(
            torch.compile, fullgraph=True, backend="inductor", dynamic=True
        )
        torch._dynamo.reset()
        with fresh_cache():
            # Start at d=64 (Inductor's placeholder default), then d=32 to catch
            # both missing Dynamo guards (stale 64) and capture/lowering mismatch.
            compiled = compile_dynamic(k_add_d)
            for m, d in ((4, 64), (7, 32)):
                x = torch.randn(m, d, device=DEVICE)
                torch.testing.assert_close(compiled(x), x + d)

            compiled_sliced = compile_dynamic(lambda x: k_add_d(x[:, 1:].contiguous()))
            for m, d in ((4, 17), (6, 33)):
                x = torch.randn(m, d, device=DEVICE)
                torch.testing.assert_close(compiled_sliced(x), x[:, 1:] + (d - 1))

            @helion.kernel(autotune_effort="none", static_shapes=False)
            def k_add_stride(x: torch.Tensor) -> torch.Tensor:
                m, n = x.shape
                s0 = hl.specialize(x.stride(0))
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tile_m, tile_n in hl.tile([m, n]):
                    out[tile_m, tile_n] = x[tile_m, tile_n] + s0
                return out

            compiled_stride = compile_dynamic(
                lambda backing: k_add_stride(backing[:, :16])
            )
            for m, cols in ((8, 32), (10, 48)):
                backing = torch.randn(m, cols, device=DEVICE)
                torch.testing.assert_close(
                    compiled_stride(backing), backing[:, :16] + cols
                )

            # A compound stride, which no size of the view carries.
            compiled_strided = compile_dynamic(
                lambda backing: k_add_stride(
                    backing.as_strided((2, 2), (backing.size(0) // 2, 1))
                )
            )
            for length in (10, 14):
                backing = torch.randn(length, device=DEVICE)
                torch.testing.assert_close(
                    compiled_strided(backing),
                    backing.as_strided((2, 2), (length // 2, 1)) + length // 2,
                )

            @helion.kernel(autotune_effort="none", static_shapes=False)
            def k_add_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                total = hl.specialize(a.size(0) + b.size(0))
                out = torch.empty_like(a)
                for tile_n in hl.tile(a.size(0)):
                    out[tile_n] = a[tile_n] + total
                return out

            compiled_sum = compile_dynamic(k_add_sum)
            for na, nb in ((10, 20), (12, 25)):
                a = torch.randn(na, device=DEVICE)
                b = torch.randn(nb, device=DEVICE)
                torch.testing.assert_close(compiled_sum(a, b), a + (na + nb))

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_shared_dim_in_device_ir(self, allow_torch_compile_fusion):
        """Two inputs sharing a dynamic dim used in device IR match fingerprints."""

        @helion.kernel(autotune_effort="none", static_shapes=False)
        def k_add_n(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            n = a.size(0)
            out = torch.empty_like(a)
            for tile in hl.tile(n):
                out[tile] = a[tile] + b[tile] + n
            return out

        def f(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return k_add_n(a, b) + 1.0

        a = torch.randn(8, device=DEVICE, dtype=torch.float32)
        b = torch.randn(8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (a, b),
            kernels=[k_add_n],
            dynamic=True,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_dynamic_shapes_size_one_input(self, allow_torch_compile_fusion):
        """Test: a dynamic kernel first compiled at a size-1 input carries a
        guard fact in its dispatch key, which dynamo must be able to trace."""

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add,)) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0](x, y)
            return torch.relu(result) + 1.0

        x = torch.randn(1, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(1, 8, device=DEVICE, dtype=torch.float32)
        self.addCleanup(
            setattr, k_add.settings, "static_shapes", k_add.settings.static_shapes
        )
        k_add.settings.static_shapes = False
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            dynamic=True,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_no_return(self, allow_torch_compile_fusion):
        """Test: kernel with no return statement (pure mutation, returns None).

        This tests that when a kernel only mutates inputs and has no explicit
        return statement, the compilation handles it correctly.
        """

        @helion.kernel(autotune_effort="none")
        def k_mutate_no_return(x: torch.Tensor, y: torch.Tensor) -> None:
            """Mutate x in-place with no return."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + y[tile]

        def k_mutate_no_return_ref(x, y):
            x.add_(y)

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_mutate_no_return,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            _kernels[0](x, y)
            # Use x after mutation
            return torch.relu(x) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_mutate_no_return],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_mutate_no_return_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_optional_tensor_parameter(self, allow_torch_compile_fusion):
        """Test: kernel with Optional[torch.Tensor] parameter.

        Verifies that kernels with Optional[torch.Tensor] parameters work correctly
        with torch.compile. The typing import is added dynamically when Optional
        is detected in the generated code.
        """

        @helion.kernel(autotune_effort="none")
        def k_add_optional(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            """Add x + y, optionally adding bias."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                result = x[tile] + y[tile]
                if bias is not None:
                    result = result + bias[tile]
                out[tile] = result
            return out

        def k_add_optional_ref(x, y, bias=None):
            result = x + y
            return result + bias if bias is not None else result

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            bias: torch.Tensor,
            *,
            _kernels=(k_add_optional,),
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            bias = bias * 2.0
            result = _kernels[0](x, y, bias)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, bias),
            kernels=[k_add_optional],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_optional_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_annotated_with_unimported_name(self, allow_torch_compile_fusion):
        """Test: kernel annotated with a name Inductor's output does not import.

        The host function lands in Inductor's output module, which imports only
        the libraries the generated code reads; ``Tensor`` (``from torch import
        Tensor``) is not one of them, so its annotations are dropped.
        """

        @helion.kernel(autotune_effort="none")
        def k_add_one_annotated(x: Tensor) -> Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1.0
            return out

        def f(x: torch.Tensor, *, _kernels=(k_add_one_annotated,)) -> torch.Tensor:
            return torch.relu(_kernels[0](x * 2.0)) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_one_annotated],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @skipIfFn(
        lambda: not supports_torch_compile_template_lowering(),
        "needs Helion's Inductor template lowering",
    )
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_lowering_passes_none_for_traced_callable(self):
        """Test: an Inductor lowering lowers a kernel call with a callable arg.

        The kernel traces the callable into its device code, so the host
        function never reads it and the generated call passes None.
        """
        x = torch.randn(1024, device=DEVICE)
        op = torch.ops.helion_test.sin_plus_one.default
        torch._dynamo.reset()
        with (
            patch.dict(
                lowerings, {op: lower_through_callable_kernel(k_apply_callable)}
            ),
            fresh_cache(),
        ):
            actual, (code,) = run_and_get_code(
                torch.compile(lambda x: op(x) * 2.0, fullgraph=True), x
            )
        torch.testing.assert_close(actual, sin_plus_one(x) * 2.0)
        self.assertIn("_helion_k_apply_callable", code)

    @skipIfFn(
        lambda: not supports_torch_compile_template_lowering(),
        "needs Helion's Inductor template lowering",
    )
    def test_lowering_rejects_callable_read_in_host_code(self):
        """Test: a callable arg the host code calls cannot be lowered."""
        x = torch.randn(1024, device=DEVICE)
        op = torch.ops.helion_test.sin_plus_one.default
        torch._dynamo.reset()
        lower = lower_through_callable_kernel(k_host_applies_callable)
        with (
            patch.dict(lowerings, {op: lower}),
            fresh_cache(),
            self.assertRaisesRegex(InductorError, "reads its callable argument 'fn'"),
        ):
            torch.compile(lambda x: op(x) * 2.0, fullgraph=True)(x)

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_same_kernel_different_shapes(self, allow_torch_compile_fusion):
        """Test: same kernel called twice with different input shapes.

        This tests that when the same Helion kernel is called multiple times with
        different input shapes, each instance gets unique inner Triton kernel names.
        Without proper name uniquification, the second inner kernel would overwrite
        the first in the generated code, causing incorrect results.
        """

        @helion.kernel(autotune_effort="none")
        def k_scale(x: torch.Tensor) -> torch.Tensor:
            """Scale x by 2."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return out

        def k_scale_by_2_ref(x):
            return x * 2.0

        def f(x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_scale,)) -> torch.Tensor:
            # Apply same kernel to two tensors of different shapes
            scaled1 = _kernels[0](x)  # 4x8
            scaled2 = _kernels[0](y)  # 2x4
            return scaled1.sum() + scaled2.sum()

        def warmup():
            # Warmup both shapes separately (kernel takes single tensor)
            k_scale.reset()
            k_scale(torch.randn(4, 8, device=DEVICE, dtype=torch.float32))
            k_scale(torch.randn(2, 4, device=DEVICE, dtype=torch.float32))

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_scale],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=4 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_by_2_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_captured_global_variable(self, allow_torch_compile_fusion):
        """Test: kernel using captured global variable from module scope.

        This tests that when a Helion kernel references a global variable defined
        in the module scope (GLOBAL_SCALE_FACTOR), the generated Inductor code
        correctly imports _source_module to resolve the captured variable.
        """

        def f(x: torch.Tensor, *, _kernels=(k_scale_with_global_var,)) -> torch.Tensor:
            return _kernels[0](x)

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_scale_with_global_var],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_with_global_var_ref],
            expected_num_kernels_ref=1,
        )

    @requires_fusion_support
    def test_fused_lowering_revalidates_eager_bound_host_trace(self):
        def f(x: torch.Tensor) -> torch.Tensor:
            return k_default_dtype_output(x)

        original_default_dtype = torch.get_default_dtype()
        x = torch.randn(8, device=DEVICE, dtype=torch.float32)
        try:
            torch.set_default_dtype(torch.float32)
            k_default_dtype_output.reset()
            warm = k_default_dtype_output(x)
            self.assertEqual(warm.dtype, torch.float32)
            warm_bound = next(iter(k_default_dtype_output._bound_kernels.values()))

            torch.set_default_dtype(torch.float64)
            torch._dynamo.reset()
            with fresh_cache():
                actual = torch.compile(f, fullgraph=True, backend="inductor")(x)

            torch.testing.assert_close(
                actual,
                torch.full((8,), 2.0, device=DEVICE, dtype=torch.float64),
            )
            self.assertIs(
                next(iter(k_default_dtype_output._bound_kernels.values())),
                warm_bound,
            )
        finally:
            torch.set_default_dtype(original_default_dtype)
            k_default_dtype_output.reset()
            torch._dynamo.reset()

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfFn(
        lambda: not _captured_as_hop(),
        "only the HOP capture searches configs during Inductor's lowering",
    )
    def test_autotune_while_compiling(self):
        # Compiled before any eager call, so the config search runs inside
        # Inductor's lowering. Which binding gets the config is the point, not
        # the search, so the search is stubbed to pick the first config.
        @helion.kernel(
            configs=[
                helion.Config(block_sizes=[32]),
                helion.Config(block_sizes=[64]),
            ],
        )
        def k_add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = x[tile] + 1
            return out

        def f(x: torch.Tensor) -> torch.Tensor:
            return k_add_one(x * 2) - 3

        def first_config(backend, bound_kernel, args, *, force=True, **kwargs):
            return bound_kernel.kernel.configs[0]

        x = torch.randn(1024, device=DEVICE)
        torch._dynamo.reset()
        with (
            fresh_cache(),
            patch.object(get_backend_class(_get_backend()), "autotune", first_config),
        ):
            actual = torch.compile(f, fullgraph=True, backend="inductor")(x)
        torch.testing.assert_close(actual, x * 2 + 1 - 3)
        (bound,) = k_add_one._bound_kernels.values()
        if get_backend_class(_get_backend())().binds_inductor_call_facts:
            # The lowering tuned a binding of its own, so the cached one, which
            # serves eager calls, has no config compiled under its facts.
            self.assertIsNone(bound._config)
        else:
            self.assertIsNotNone(bound._config)

    @requires_fusion_support
    def test_fused_lowering_revalidates_changed_index_dtype(self):
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            index_dtype=torch.int32,
            torch_compile_fusion=True,
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def f(x: torch.Tensor) -> torch.Tensor:
            return add_one(x)

        x = torch.randn(128, device=DEVICE)
        try:
            add_one(x)
            warm_bound = next(iter(add_one._bound_kernels.values()))
            self.assertEqual(warm_bound.env.index_dtype, torch.int32)

            add_one.settings.index_dtype = torch.int64
            torch._dynamo.reset()
            with fresh_cache():
                actual, (code,) = run_and_get_code(
                    torch.compile(f, fullgraph=True, backend="inductor"),
                    x,
                )

            torch.testing.assert_close(actual, x + 1)
            self.assertIn(
                "cutlass.Int64(cute.arch.block_idx()[0])"
                if _get_backend() == "cute"
                else "tl.program_id(0).to(tl.int64)",
                code,
            )
            self.assertIs(next(iter(add_one._bound_kernels.values())), warm_bound)
        finally:
            add_one.settings.index_dtype = torch.int32
            add_one.reset()
            torch._dynamo.reset()

    @requires_fusion_support
    @parametrize("static_shapes", (True, False))
    def test_fused_lowering_rejects_host_trace_change_during_compile(
        self, static_shapes
    ):
        @helion.kernel(
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=True,
        )
        def default_dtype_output(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            selected = _select_input_for_default_dtype(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(out.size(0)):
                out[tile] = selected[tile]
            return out

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return default_dtype_output(x, y)

        def backend(gm, example_inputs):
            self.assertEqual(torch.get_default_dtype(), torch.float32)
            torch.set_default_dtype(torch.float64)
            try:
                return compile_fx(gm, example_inputs)
            finally:
                torch.set_default_dtype(torch.float32)

        original_default_dtype = torch.get_default_dtype()
        x = torch.randn(7, device=DEVICE, dtype=torch.float32)
        y = torch.randn(11, device=DEVICE, dtype=torch.float32)
        try:
            torch.set_default_dtype(torch.float32)
            torch._dynamo.reset()
            with fresh_cache():
                compiled = torch.compile(
                    f,
                    fullgraph=True,
                    backend=backend,
                    dynamic=not static_shapes,
                )
                with self.assertRaisesRegex(
                    InductorError,
                    "Helion kernel trace or compile environment differed",
                ):
                    compiled(x, y)
        finally:
            torch.set_default_dtype(original_default_dtype)
            default_dtype_output.reset()
            torch._dynamo.reset()

    @requires_fusion_support
    def test_fused_lowering_rejects_container_argument_alias_change(self):
        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=True,
        )
        def default_dtype_output(
            tensors: tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            selected = _select_input_for_default_dtype(tensors[0], tensors[1])
            out = torch.empty_like(tensors[0])
            for tile in hl.tile(out.size(0)):
                out[tile] = selected[tile]
            return out

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return default_dtype_output((x, y))

        def backend(gm, example_inputs):
            self.assertEqual(torch.get_default_dtype(), torch.float32)
            torch.set_default_dtype(torch.float64)
            try:
                return compile_fx(gm, example_inputs)
            finally:
                torch.set_default_dtype(torch.float32)

        original_default_dtype = torch.get_default_dtype()
        x = torch.randn(7, device=DEVICE, dtype=torch.float32)
        y = torch.randn(11, device=DEVICE, dtype=torch.float32)
        try:
            torch.set_default_dtype(torch.float32)
            torch._dynamo.reset()
            with fresh_cache():
                compiled = torch.compile(
                    f,
                    fullgraph=True,
                    backend=backend,
                    dynamic=True,
                )
                with self.assertRaisesRegex(
                    InductorError,
                    "Helion kernel trace or compile environment differed",
                ):
                    compiled(x, y)
        finally:
            torch.set_default_dtype(original_default_dtype)
            default_dtype_output.reset()
            torch._dynamo.reset()

    @requires_fusion_support
    def test_fused_lowering_isolates_user_global_bound(self):
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=True,
        )
        def global_size_output(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [LOWERING_STATE_TENSOR.size(0)],
                dtype=x.dtype,
                device=x.device,
            )
            for tile in hl.tile(out.size(0)):
                out[tile] = 1.0
            return out

        def f(x: torch.Tensor) -> torch.Tensor:
            return global_size_output(x)

        original_state_size = LOWERING_STATE_TENSOR.size(0)
        x = torch.randn(8, device=DEVICE, dtype=torch.float32)
        try:
            LOWERING_STATE_TENSOR.resize_(3)
            warm = global_size_output(x)
            self.assertEqual(warm.shape, torch.Size([3]))
            warm_bound = next(iter(global_size_output._bound_kernels.values()))

            LOWERING_STATE_TENSOR.resize_(5)
            torch._dynamo.reset()
            with fresh_cache():
                actual = torch.compile(f, fullgraph=True, backend="inductor")(x)

            torch.testing.assert_close(
                actual,
                torch.ones(5, device=DEVICE, dtype=x.dtype),
            )
            self.assertIs(
                next(iter(global_size_output._bound_kernels.values())),
                warm_bound,
            )
        finally:
            LOWERING_STATE_TENSOR.resize_(original_state_size)
            global_size_output.reset()
            torch._dynamo.reset()

    @requires_fusion_support
    def test_fused_lowering_rejects_dynamic_user_global_change(self):
        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=True,
        )
        def global_size_output(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [LOWERING_STATE_TENSOR.size(0)],
                dtype=x.dtype,
                device=x.device,
            )
            for tile in hl.tile(out.size(0)):
                out[tile] = 1.0
            return out

        def f(x: torch.Tensor) -> torch.Tensor:
            return global_size_output(x)

        def backend(gm, example_inputs):
            self.assertEqual(LOWERING_STATE_TENSOR.size(0), 3)
            LOWERING_STATE_TENSOR.resize_(5)
            try:
                return compile_fx(gm, example_inputs)
            finally:
                LOWERING_STATE_TENSOR.resize_(3)

        original_state_size = LOWERING_STATE_TENSOR.size(0)
        x = torch.randn(8, device=DEVICE, dtype=torch.float32)
        try:
            LOWERING_STATE_TENSOR.resize_(3)
            torch._dynamo.reset()
            with fresh_cache():
                compiled = torch.compile(
                    f,
                    fullgraph=True,
                    backend=backend,
                    dynamic=True,
                )
                with self.assertRaisesRegex(
                    InductorError,
                    "Helion kernel trace or compile environment differed",
                ):
                    compiled(x)
        finally:
            LOWERING_STATE_TENSOR.resize_(original_state_size)
            global_size_output.reset()
            torch._dynamo.reset()

    @requires_fusion_support
    def test_fused_lowering_rejects_device_constant_change(self):
        global GLOBAL_SCALE_FACTOR

        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=True,
        )
        def scale_with_global(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = _apply_global_scale(x[tile])
            return out

        def f(x: torch.Tensor) -> torch.Tensor:
            return scale_with_global(x)

        def backend(gm, example_inputs):
            global GLOBAL_SCALE_FACTOR

            self.assertEqual(GLOBAL_SCALE_FACTOR, 2.5)
            GLOBAL_SCALE_FACTOR = 3.5
            try:
                return compile_fx(gm, example_inputs)
            finally:
                GLOBAL_SCALE_FACTOR = 2.5

        original_scale = GLOBAL_SCALE_FACTOR
        x = torch.randn(8, device=DEVICE, dtype=torch.float32)
        try:
            GLOBAL_SCALE_FACTOR = 2.5
            torch._dynamo.reset()
            with fresh_cache():
                compiled = torch.compile(
                    f,
                    fullgraph=True,
                    backend=backend,
                    dynamic=True,
                )
                with self.assertRaisesRegex(
                    InductorError,
                    "Helion kernel trace or compile environment differed",
                ):
                    compiled(x)
        finally:
            GLOBAL_SCALE_FACTOR = original_scale
            scale_with_global.reset()
            torch._dynamo.reset()

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfViewWritesLost
    def test_overlapping_views_both_mutated(self, allow_torch_compile_fusion):
        """Test: two overlapping views of the same tensor, both mutated."""

        def f(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            view1 = x[:3, :]  # First 3 rows
            view2 = x[1:4, :]  # Rows 1-3 (overlaps with view1)
            ones = torch.ones_like(view1)
            result1 = k_add_inplace(view1, ones)
            twos = torch.ones_like(view2) * 2
            result2 = k_add_inplace(view2, twos)
            return result1, result2

        x = torch.randn(5, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_inplace],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=5 if allow_torch_compile_fusion else 6,
        )

    @onlyBackends("triton")
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @skipIfViewWritesLost
    def test_a_row_in_chunks_reads_no_store_through_another_view(self):
        """A call that stores through a helper keeps its inputs, which overlap here.

        In chunks of 2 of the 4 columns, the second one would load what the first one
        has stored a column further."""

        def f(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
            p, s = torch.zeros_like(y), torch.zeros_like(y)
            k_add_one_beside_a_wider_row(x[:, :4], y, x[:, 1:], p, s)
            return x * 1, p, s

        y = torch.arange(120.0, device=DEVICE).view(5, 24)
        # (Two rows this short do not roll beside each other.)
        with patch.object(DeviceIR, "_no_tile_holds_the_rows", lambda device_ir: True):
            self._run_compile_test(
                f,
                (torch.zeros(5, 5, device=DEVICE), y),
                kernels=[k_add_one_beside_a_wider_row],
                rtol=0,
                atol=0,
            )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_none_in_tuple(self, allow_torch_compile_fusion):
        """Test: kernel that returns None as part of a tuple."""

        @helion.kernel(autotune_effort="none")
        def k_compute_with_none(
            x: torch.Tensor, flag: int
        ) -> tuple[torch.Tensor, None, int]:
            """Return (tensor, None, scalar)."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return out, None, flag * 2

        def k_compute_with_none_ref(x, flag):
            return x * 2.0, None, flag * 2

        def f(
            x: torch.Tensor, *, _kernels=(k_compute_with_none,)
        ) -> tuple[torch.Tensor, None, int]:
            x = x * 2.0
            result, none_val, scalar = _kernels[0](x, 21)
            result = torch.relu(result) + 1.0
            return result, none_val, scalar

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_compute_with_none],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_compute_with_none_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_none_first_in_tuple(self, allow_torch_compile_fusion):
        """Test: kernel that returns None as first element of tuple."""

        @helion.kernel(autotune_effort="none")
        def k_compute_none_first(
            x: torch.Tensor, flag: int
        ) -> tuple[None, torch.Tensor, int]:
            """Return (None, tensor, scalar)."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return None, out, flag * 2

        def k_compute_none_first_ref(x, flag):
            return None, x * 2.0, flag * 2

        def f(
            x: torch.Tensor, *, _kernels=(k_compute_none_first,)
        ) -> tuple[None, torch.Tensor, int]:
            x = x * 2.0
            none_val, result, scalar = _kernels[0](x, 21)
            result = torch.relu(result) + 1.0
            return none_val, result, scalar

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_compute_none_first],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_compute_none_first_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_kernel_returns_tuple_of_scalars(self, allow_torch_compile_fusion):
        """Test: kernel returning only scalars works with fusion (constants inlined)."""

        @helion.kernel(autotune_effort="none")
        def k_two_scalars(x: torch.Tensor, a: int, b: int) -> tuple[int, int]:
            """Return two scalars based on input args."""
            for tile in hl.tile(x.size()):
                _ = x[tile]
            return a * 2, b * 3

        def k_two_scalars_ref(x, a, b):
            _ = x
            return a * 2, b * 3

        def f(x: torch.Tensor, *, _kernels=(k_two_scalars,)) -> tuple[int, int]:
            x = x * 2.0
            s1, s2 = _kernels[0](x, 10, 20)
            return s1, s2

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_two_scalars],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=0 if allow_torch_compile_fusion else None,
            kernels_ref=[k_two_scalars_ref],
            expected_num_kernels_ref=0,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_same_tensor_twice(self, allow_torch_compile_fusion):
        """Test: kernel returns the same tensor as multiple outputs raises error."""

        @helion.kernel(autotune_effort="none")
        def k_return_same_twice(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Add x+y and return the result twice."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out, out

        def k_return_same_twice_ref(x, y):
            out = x + y
            return out, out

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_return_same_twice,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            result1, result2 = _kernels[0](x, y)
            return torch.relu(result1) + 1.0, torch.relu(result2) + 2.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_return_same_twice],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_return_same_twice_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_same_local_twice_alias_input(
        self, allow_torch_compile_fusion
    ):
        """Test: kernel assigns input to local and returns local twice raises error."""

        @helion.kernel(autotune_effort="none")
        def k_alias_return_twice(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Mutate x, assign to local, return local twice."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + y[tile]
            result = x
            return result, result

        def k_alias_return_twice_ref(x, y):
            x.add_(y)
            return x, x

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_alias_return_twice,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            result1, result2 = _kernels[0](x, y)
            return torch.relu(result1) + 1.0, torch.relu(result2) + 2.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_alias_return_twice],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_alias_return_twice_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_input_via_local_alias(self, allow_torch_compile_fusion):
        """Test: kernel assigns input to local variable and returns it."""

        @helion.kernel(autotune_effort="none")
        def k_local_alias(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """Mutate x, assign to local, return the local."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] + y[tile]
            result = x
            return result  # noqa: RET504

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_local_alias,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            out = _kernels[0](x, y)
            return torch.relu(out) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_local_alias],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_inplace_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_list_return(self, allow_torch_compile_fusion):
        """Test: kernel returns a list of tensors works with fusion."""

        @helion.kernel(autotune_effort="none")
        def k_return_list(x: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
            """Add x+y and return both results in a list."""
            out1 = torch.empty_like(x)
            out2 = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out1[tile] = x[tile] + y[tile]
                out2[tile] = x[tile] - y[tile]
            return [out1, out2]

        def k_return_list_ref(x, y):
            return [x + y, x - y]

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_return_list,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            result_list = _kernels[0](x, y)
            return torch.relu(result_list[0]) + 1.0, torch.relu(result_list[1]) + 2.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_return_list],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_return_list_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_nested_tuple_return(self, allow_torch_compile_fusion):
        """Test: kernel returns a nested tuple works with fusion."""

        @helion.kernel(autotune_effort="none")
        def k_nested(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            """Return nested structure."""
            out1 = torch.empty_like(x)
            out2 = torch.empty_like(x)
            out3 = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out1[tile] = x[tile] + y[tile]
                out2[tile] = x[tile] - y[tile]
                out3[tile] = x[tile] * y[tile]
            return out1, (out2, out3)

        def k_nested_ref(x, y):
            return x + y, (x - y, x * y)

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_nested,)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            a, (b, c) = _kernels[0](x, y)
            return torch.relu(a) + 1.0, torch.relu(b) + 2.0, torch.relu(c) + 3.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_nested],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_nested_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_float_scalar(self, allow_torch_compile_fusion):
        """Test: kernel returns a float scalar (not int)."""

        @helion.kernel(autotune_effort="none")
        def k_float_scalar(x: torch.Tensor) -> tuple[torch.Tensor, float]:
            """Return tensor and a float scalar."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return out, math.pi

        def k_float_scalar_ref(x):
            return x * 2.0, math.pi

        def f(
            x: torch.Tensor, *, _kernels=(k_float_scalar,)
        ) -> tuple[torch.Tensor, float]:
            x = x * 2.0
            result, scalar = _kernels[0](x)
            result = torch.relu(result) + 1.0
            return result, scalar

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_float_scalar],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_float_scalar_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_scalar_literal_in_compile_region_no_recompilation(
        self, allow_torch_compile_fusion
    ):
        """Test: kernel returning (tensor, scalar) called twice with different scalar literals
        inside the compile region. Verifies no helion recompilation."""
        if not allow_torch_compile_fusion and not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        def f(
            x: torch.Tensor, *, _kernels=(k_scale_with_scalar_output,)
        ) -> torch.Tensor:
            result1, s1 = _kernels[0](x, 2.0)
            result2, s2 = _kernels[0](x, 5.0)
            return result1 + s1 + result2 + s2

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_scale_with_scalar_output],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            expected_num_compilations=[1],
            kernels_ref=[k_scale_with_scalar_output_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_scalar_input_to_compile_region_used_in_kernel_output(
        self, allow_torch_compile_fusion
    ):
        """Test: scalar input from outside torch.compile region is used in kernel that returns (tensor, scalar, tensor)."""

        def f(
            x: torch.Tensor,
            y: torch.Tensor,
            scale: float,
            *,
            _kernels=(k_tensor_scalar_tensor,),
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = x * 2.0
            y = y * 2.0
            result_x, scalar_val, result_y = _kernels[0](x, y, scale)
            # Use all outputs: both tensors and the scalar
            return torch.relu(result_x) + scalar_val, torch.relu(result_y) + scalar_val

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y, 3.0),
            kernels=[k_tensor_scalar_tensor],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_tensor_scalar_tensor_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_single_element_tuple_return(self, allow_torch_compile_fusion):
        """Test: kernel returning (out,) works with fusion."""

        def f(x: torch.Tensor, *, _kernels=(k_single_element_tuple,)) -> torch.Tensor:
            x = x * 2.0
            (result,) = _kernels[0](x)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_single_element_tuple],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_single_element_tuple_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_list(self, allow_torch_compile_fusion):
        """Test: kernel returning a list works with fusion."""

        @helion.kernel(autotune_effort="none")
        def k_list_return(x: torch.Tensor) -> list[torch.Tensor]:
            """Return a list of tensors."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return [out]  # type: ignore[return-value]

        def k_list_return_ref(x):
            return [x * 2.0]

        def f(x: torch.Tensor, *, _kernels=(k_list_return,)) -> torch.Tensor:
            [result] = _kernels[0](x)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_list_return],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_list_return_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_nested_tuple(self, allow_torch_compile_fusion):
        """Test: kernel returning nested tuple works with fusion."""

        @helion.kernel(autotune_effort="none")
        def k_nested_return(
            x: torch.Tensor,
        ) -> tuple[tuple[torch.Tensor], torch.Tensor]:
            """Return nested tuple."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return (out,), out  # type: ignore[return-value]

        def k_nested_return_ref(x):
            out = x * 2.0
            return (out,), out

        def f(x: torch.Tensor, *, _kernels=(k_nested_return,)) -> torch.Tensor:
            (inner,), outer = _kernels[0](x)
            return torch.relu(inner) + torch.relu(outer)

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_nested_return],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_nested_return_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_deep_nested_structure(self, allow_torch_compile_fusion):
        """Test: kernel returning ((tensor_a, tensor_b), scalar, tensor_c) exercises multi-level access paths."""

        @helion.kernel(autotune_effort="none")
        def k_deep_nested(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[tuple[torch.Tensor, torch.Tensor], int, torch.Tensor]:
            """Return a deeply nested structure with tensors and scalar."""
            out_a = torch.empty_like(x)
            out_b = torch.empty_like(x)
            out_c = torch.empty_like(y)
            for tile in hl.tile(x.size()):
                out_a[tile] = x[tile] * 2.0
                out_b[tile] = x[tile] * 3.0
            for tile in hl.tile(y.size()):
                out_c[tile] = y[tile] * 4.0
            return (out_a, out_b), 7, out_c  # type: ignore[return-value]

        def k_deep_nested_ref(x, y):
            return (x * 2.0, x * 3.0), 7, y * 4.0

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_deep_nested,)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            (a, b), scalar_val, c = _kernels[0](x, y)
            return torch.relu(a) + torch.relu(b) + scalar_val, torch.relu(
                c
            ) + scalar_val

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(2, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_deep_nested],
            atol=1e-3,
            rtol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_deep_nested_ref],
            expected_num_kernels_ref=2,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_kernel_returns_only_scalars(self, allow_torch_compile_fusion):
        """Test: kernel returning only scalars works with fusion (constants inlined)."""

        @helion.kernel(autotune_effort="none")
        def k_scalar_only(x: torch.Tensor) -> tuple[int, float]:
            """Return only scalars."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return 42, math.pi

        def k_scalar_only_ref(x):
            return 42, math.pi

        def f(x: torch.Tensor, *, _kernels=(k_scalar_only,)) -> tuple[int, float]:
            return _kernels[0](x)

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_scalar_only],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=0 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scalar_only_ref],
            expected_num_kernels_ref=0,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_scalar_return_depends_on_parameter(self, allow_torch_compile_fusion):
        """Test: scalar return that references a kernel parameter raises error with fusion."""

        @helion.kernel(autotune_effort="none")
        def k_param_scalar(x: torch.Tensor, scale: float) -> tuple[torch.Tensor, float]:
            """Return tensor and a parameter-dependent scalar."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * scale
            return out, scale

        def k_param_scalar_ref(x, scale):
            return x * scale, scale

        def f(
            x: torch.Tensor, scale: float, *, _kernels=(k_param_scalar,)
        ) -> tuple[torch.Tensor, float]:
            return _kernels[0](x, scale)

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, 2.0),
            kernels=[k_param_scalar],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_param_scalar_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_reassigns_parameter_to_new_tensor(self, allow_torch_compile_fusion):
        """Test: kernel reassigns parameter to new tensor and returns it."""

        @helion.kernel(autotune_effort="none")
        def k_reassign(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """Reassign x to a new tensor and return it."""
            x = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                x[tile] = y[tile] * 2.0
            return x

        def k_reassign_ref(x, y):
            return y * 2.0

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_reassign,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0](x, y)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_reassign],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_reassign_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_local_variable_from_expression(
        self, allow_torch_compile_fusion
    ):
        """Test: kernel returns local variable assigned from expression."""

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k_local_return(x: torch.Tensor) -> torch.Tensor:
            """Assign expression to local, return local."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return out.sum(dim=1)

        def k_local_return_ref(x):
            return (x * 2.0).sum(dim=1)

        def f(x: torch.Tensor, *, _kernels=(k_local_return,)) -> torch.Tensor:
            x = x * 2.0
            result = _kernels[0](x)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_local_return],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_local_return_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_local_variable_from_control_flow(
        self, allow_torch_compile_fusion
    ):
        """Test: kernel returns local variable assigned in if-else control flow."""

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k_control_flow(x: torch.Tensor, use_sum: bool) -> torch.Tensor:
            """Assign expression to local based on condition, return local."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            if use_sum:
                result = out.sum(dim=1)
            else:
                result = out.mean(dim=1)
            return result

        def k_control_flow_ref(x, use_sum):
            out = x * 2.0
            return out.sum(dim=1) if use_sum else out.mean(dim=1)

        def f(
            x: torch.Tensor, use_sum: bool, *, _kernels=(k_control_flow,)
        ) -> torch.Tensor:
            x = x * 2.0
            result = _kernels[0](x, use_sum)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, True),
            kernels=[k_control_flow],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_control_flow_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    def test_kernel_with_multiple_return_statements_in_branches(
        self, allow_torch_compile_fusion
    ):
        """Test: kernel has multiple return statements in if-else branches raises error."""

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k_multi_return(x: torch.Tensor, use_sum: bool) -> torch.Tensor:
            """Multiple return statements in branches."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            if use_sum:
                return out.sum(dim=1)
            return out.mean(dim=1)

        def k_multi_return_ref(x, use_sum):
            out = x * 2.0
            return out.sum(dim=1) if use_sum else out.mean(dim=1)

        def f(
            x: torch.Tensor, use_sum: bool, *, _kernels=(k_multi_return,)
        ) -> torch.Tensor:
            x = x * 2.0
            result = _kernels[0](x, use_sum)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, True),
            kernels=[k_multi_return],
            expected_error=(
                RuntimeError,
                r"Return statements inside control flow.*not supported",
            )
            if _captured_as_hop()
            else None,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            kernels_ref=[k_multi_return_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_augmented_assignment_in_return(
        self, allow_torch_compile_fusion
    ):
        """Test: kernel uses augmented assignment and returns that variable.

        When a variable is defined with augmented assignment (e.g., result += 1)
        and then returned, the _find_variable_definitions function only handles
        ast.Assign, not ast.AugAssign. This could cause issues if the variable
        is not found in var_defs.
        """

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k_augassign(x: torch.Tensor) -> torch.Tensor:
            """Use augmented assignment before return."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            # Start with initial value, then modify with augmented assignment
            result = out.sum(dim=1)  # 1D tensor
            return result + 1.0  # NOT augmented assignment, regular assignment

        def k_augassign_ref(x):
            return (x * 2.0).sum(dim=1) + 1.0

        def f(x: torch.Tensor, *, _kernels=(k_augassign,)) -> torch.Tensor:
            x = x * 2.0
            result = _kernels[0](x)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_augassign],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_augassign_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_annotated_assignment(self, allow_torch_compile_fusion):
        """Test: kernel uses annotated assignment (result: Tensor = ...).

        When a variable is defined with annotated assignment (PEP 526 style),
        the _find_variable_definitions function must handle ast.AnnAssign
        in addition to ast.Assign.
        """

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k_annotated(x: torch.Tensor) -> torch.Tensor:
            """Use annotated assignment."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            # Annotated assignment
            result: torch.Tensor = out.sum(dim=1)  # 1D tensor
            return result

        def k_annotated_ref(x):
            return (x * 2.0).sum(dim=1)

        def f(x: torch.Tensor, *, _kernels=(k_annotated,)) -> torch.Tensor:
            x = x * 2.0
            result = _kernels[0](x)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_annotated],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_annotated_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_adjacent_non_overlapping_slices(
        self, allow_torch_compile_fusion
    ) -> None:
        """Test: multiple views of same base raises error."""
        if not allow_torch_compile_fusion:
            self.skipTest(
                "Overlapping view mutation only detected with torch.compile fusion enabled"
            )

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            """Mutate a and b (adjacent slices of same base), return a+b."""
            for tile in hl.tile(a.size()):
                a[tile] = a[tile] * 2.0
            for tile in hl.tile(b.size()):
                b[tile] = b[tile] * 3.0
            return a.sum() + b.sum()

        def f(base: torch.Tensor) -> torch.Tensor:
            base = base * 2.0
            slice_a = base[:2, :]
            slice_b = base[2:4, :]
            result = k(slice_a, slice_b)
            return result + base.sum()

        base = torch.randn(4, 4, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (base,),
            kernels=[k],
            expected_error=(
                torch._dynamo.exc.InternalTorchDynamoError,
                "does not support multiple mutated arguments that share storage",
            )
            if _captured_as_hop()
            else None,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_transposed_input_through_kernel_chain(self, allow_torch_compile_fusion):
        """Test: chain of kernels with transposed intermediate tensors.

        This test verifies that transposed (non-contiguous) tensor inputs are
        handled correctly when compiled through torch.compile. The kernel must
        preserve the input strides in the output tensor layout.
        """

        @helion.kernel(autotune_effort="none")
        def k_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * scale
            return out

        k_scale_with_param_ref = operator.mul

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_add, k_scale)
        ) -> torch.Tensor:
            # First kernel on transposed input
            x_t = x.T
            result = _kernels[0](x_t, y.T)
            # Second kernel on result
            result = _kernels[1](result, 2.0)
            return result.T

        def warmup():
            k_add.reset()
            k_scale.reset()
            warmup_x = torch.randn(8, 4, device=DEVICE, dtype=torch.float32)
            warmup_y = torch.randn(8, 4, device=DEVICE, dtype=torch.float32)
            k_add(warmup_x, warmup_y)
            k_scale(warmup_x, 2.0)

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_scale, k_add],
            rtol=1e-2,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            # Both outputs retain the transposed strides, so the final T is a view.
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref, k_scale_with_param_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_scalar_first_then_aliased_tensor_output(self, allow_torch_compile_fusion):
        """Test: kernel returns (scalar, aliased_tensor).

        This tests the edge case in multi-output handling where the first output
        is a scalar (make_layout returns None) and the second is an aliased tensor.
        The fallback layout logic might have issues here.
        """

        @helion.kernel(autotune_effort="none")
        def k_scalar_and_mutate(
            x: torch.Tensor, scale: float
        ) -> tuple[int, torch.Tensor]:
            """Return a scalar and the mutated input tensor."""
            for tile in hl.tile(x.size()):
                x[tile] = x[tile] * scale
            return 99, x  # Scalar first, aliased tensor second

        def k_scalar_and_mutate_ref(x, scale):
            x.mul_(scale)
            return 99, x

        def f(
            x: torch.Tensor, *, _kernels=(k_scalar_and_mutate,)
        ) -> tuple[int, torch.Tensor]:
            scalar, result = _kernels[0](x, 2.0)
            return scalar, result + 0.5

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_scalar_and_mutate],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=3 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scalar_and_mutate_ref],
            expected_num_kernels_ref=1,
        )

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_nested_container_tracks_dynamic_input_shape(self):
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(
            arg: tuple[torch.Tensor, list[int]],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x, dims = arg
            assert x.size(1) == dims[0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, x

        def call(x):
            result, alias = rows((x, [8]))
            return result, alias is x

        compiled = torch.compile(call, fullgraph=True, dynamic=True)
        for count in (3, 4):
            x = torch.randn(count, 8, device=DEVICE)
            result, same = compiled(x)
            self.assertTrue(same)
            torch.testing.assert_close(result, x + 1)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_local_named_tuple_constant_keeps_property(self):
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        class Options(NamedTuple):
            n: int

            @property
            def width(self) -> int:
                return 2 * self.n

        default = Options(3)

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def add(x, spec=default):
            width = _local_option_width(type(spec), spec.n)
            out = torch.empty_like(x)
            for t in hl.tile(x.numel(), block_size=4):
                out[t] = x[t] + width
            return out

        def call(x):
            return add(x, Options(2)), add(x)

        x = torch.arange(4.0, device=DEVICE)
        got = torch.compile(call, backend="inductor", fullgraph=True)(x)
        torch.testing.assert_close(got, (x + 4, x + 6))

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_named_tuple_constant_with_dynamic_result(self):
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(x, options):
            assert type(options) is _RowOptions
            assert x.size(1) == options.widths[0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size(), block_size=[4, 8]):
                out[t] = x[t] + options.addend
            return out, x.size(0) + 1

        def call(x):
            value, count = rows(x, _RowOptions([8], 2))
            return value + count

        compiled = torch.compile(call, fullgraph=True, dynamic=True)
        for n in (3, 4):
            x = torch.randn(n, 8, device=DEVICE)
            torch.testing.assert_close(compiled(x), x + 2 + (n + 1))

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_container_and_separate_constant_with_compound_result(self):
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(arg, dims):
            x = arg[0]
            assert x.size(1) == dims[0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, x.size(0) + 1

        def call(x):
            value, count = rows((x,), [8])
            return value + count

        compiled = torch.compile(call, fullgraph=True, dynamic=True)
        for count in (3, 4):
            x = torch.randn(count, 8, device=DEVICE)
            torch.testing.assert_close(compiled(x), x + 1 + (count + 1))

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_container_call_fixes_sizes_of_compound_results(self):
        """A call with a container argument fixes the sizes that its compound
        results read, as it did before such results were rebuilt.  A count
        that the builtin min decides at the hint is
        then right for each row count below the cap; a result of twice the
        columns compiles once per column count, whatever the rows; a rounded
        quotient is the exact value; and a kernel whose store offset adds a
        size beside a loop-local alias, which compiles for literal sizes
        only, still compiles."""
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def head_rows_of(items):
            x = items[0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, min(x.size(0), 5) + 1

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def bounded_wide(items):
            x = items[0]
            m, n = x.shape
            rows = min(m, 4096)
            out = x.new_zeros([m, 2 * n])
            for tm, tn in hl.tile([rows, n]):
                out[tm, tn] = x[tm, tn] + 1
            return out

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rounded_of(items):
            x = items[0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, round(x.size(0) / 3, 1)

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def doubled_through_alias(items):
            x = items[0]
            m, n = x.size()
            out = x.new_empty([m, 2 * n])
            for tm, tn in hl.tile([m, n]):
                src = x
                v = src[tm, tn]
                out[tm, tn] = v
                out[tm, tn + n] = v
            return out, m + n

        def head(x):
            value, count = head_rows_of((x,))
            return value + count

        def wide(x):
            return bounded_wide((x,)) * 2

        def wide_ref(x):
            return torch.cat([x + 1, torch.zeros_like(x)], dim=1) * 2

        def rounded(x):
            return rounded_of((x,))[1]

        def doubled(x):
            value, count = doubled_through_alias((x,))
            return value + count

        def doubled_ref(x):
            return torch.cat([x, x], dim=1) + x.size(0) + x.size(1)

        for fn, ref, shapes, frames, backends in (
            # 7 rows take the constant arm.
            (
                head,
                lambda x: x + 1 + min(x.size(0), 5) + 1,
                ((3, 4), (4, 4), (3, 4), (7, 4)),
                3,
                ("eager", "inductor"),
            ),
            (
                wide,
                wide_ref,
                ((3, 4), (9, 4), (6, 4), (3, 6)),
                2,
                ("eager", "inductor"),
            ),
            (
                rounded,
                lambda x: round(x.size(0) / 3, 1),
                ((10, 4), (13, 4)),
                2,
                ("eager", "inductor"),
            ),
            # The eager graph backend runs the kernel's own bind, with
            # symbolic sizes.
            (doubled, doubled_ref, ((8, 4), (11, 4)), 2, ("inductor",)),
        ):
            for backend in backends:
                with self.subTest(fn=fn.__name__, backend=backend):
                    torch._dynamo.reset()
                    counter = CompileCounterWithBackend(backend)
                    with fresh_cache():
                        compiled = torch.compile(
                            fn, fullgraph=True, dynamic=True, backend=counter
                        )
                        for shape in shapes:
                            x = torch.randn(*shape, device=DEVICE)
                            got, want = compiled(x), ref(x)
                            if isinstance(want, torch.Tensor):
                                torch.testing.assert_close(got, want)
                            else:
                                self.assertEqual(got, want)
                    self.assertEqual(counter.frame_count, frames)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_nested_container_tracks_sliced_size(self):
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(items):
            x = items[0][0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, x.size(0) + 1

        def call(x):
            result, count = rows(([x[1:]],))
            return result + count

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        with fresh_cache():
            compiled = torch.compile(
                call, fullgraph=True, dynamic=True, backend=counter
            )
            for n in (2, 8, 9, 8):
                x = torch.randn(n, device=DEVICE)
                torch.testing.assert_close(compiled(x), x[1:] + 1 + n)
        # A container call fixes the size that the compound count reads.
        self.assertEqual(counter.frame_count, 3)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_nested_container_tracks_explicit_stride(self):
        if not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(items):
            x = items[0][0]
            out = torch.empty_like(x)
            for t in hl.tile(x.size()):
                out[t] = x[t] + 1
            return out, x.stride(0) + 1

        def call(x):
            result, count = rows(([x],))
            return result + count

        compiled = torch.compile(call, fullgraph=True, dynamic=True, backend="eager")
        for cols in (8, 9):
            x = torch.randn(3, cols, device=DEVICE)
            torch.testing.assert_close(compiled(x), x + 1 + (cols + 1))

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_tuple_input(self, allow_torch_compile_fusion):
        """Test: kernel with tuple of tensors as input."""
        if not allow_torch_compile_fusion and not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(autotune_effort="none")
        def k_sum_tuple(tensors: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            """Sum two tensors from a tuple."""
            out = torch.empty_like(tensors[0])
            for tile in hl.tile(tensors[0].size()):
                out[tile] = tensors[0][tile] + tensors[1][tile]
            return out

        def k_sum_tuple_ref(tensors):
            return tensors[0] + tensors[1]

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_sum_tuple,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0]((x, y))
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_sum_tuple],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_sum_tuple_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_tuple_input_views(self, allow_torch_compile_fusion):
        """Test: a tuple of tensors holding two slices of one buffer, the
        second at a storage offset, passes each slice (not the buffer)."""

        @helion.kernel(autotune_effort="none")
        def k_sum_tuple(tensors: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            out = torch.empty_like(tensors[0])
            for tile in hl.tile(tensors[0].size()):
                out[tile] = tensors[0][tile] + tensors[1][tile]
            return out

        def f(x: torch.Tensor, *, _kernels=(k_sum_tuple,)) -> torch.Tensor:
            x = x * 2.0
            result = _kernels[0]((x[:, :8], x[:, 8:]))
            return torch.relu(result) + 1.0

        x = torch.randn(4, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_sum_tuple],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_tuple_input_bitcast_view(self, allow_torch_compile_fusion):
        """Test: a bitcast view inside a tuple of tensors keeps its dtype."""

        @helion.kernel(autotune_effort="none")
        def k_add_bits(tensors: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            out = torch.empty_like(tensors[0])
            for tile in hl.tile(tensors[0].size()):
                out[tile] = tensors[0][tile] + tensors[1][tile].to(torch.float32)
            return out

        def f(x: torch.Tensor, *, _kernels=(k_add_bits,)) -> torch.Tensor:
            x = x * 2.0
            return _kernels[0]((x, (x + 1).view(torch.int32)))

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add_bits],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_bitcast_view_input(self, allow_torch_compile_fusion):
        """Test: a bitcast view argument keeps its dtype, and the producer of
        its buffer is not fused into the kernel (which would read the
        producer's source through the view's dtype)."""

        def f(x: torch.Tensor, *, _kernels=(k_bits_to_float,)) -> torch.Tensor:
            return _kernels[0]((x + 1).view(torch.int32))

        x = torch.randn(4, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_bits_to_float],
            rtol=0,
            atol=0,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            # x + 1 runs as its own kernel rather than fused into the Helion one.
            expected_num_kernels=2,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_view_of_bitcast_input(self, allow_torch_compile_fusion):
        """Test: a slice of a bitcast view gives the right values. On PyTorch
        builds whose DtypeView cannot reindex (2.13), Inductor copies such a
        view into a buffer of its own (one more kernel), which create() keeps
        out of prologue fusion like any input read through a bitcast."""

        def f(x: torch.Tensor, *, _kernels=(k_bits_to_float,)) -> torch.Tensor:
            return _kernels[0]((x + 1).view(torch.int32)[:, 8:])

        x = torch.randn(4, 16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_bits_to_float],
            rtol=0,
            atol=0,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_constexpr_parameter(self, allow_torch_compile_fusion):
        """Test: kernel with hl.constexpr parameter.

        Tests that kernels with compile-time constant parameters are
        correctly handled by torch.compile.
        """

        @helion.kernel(autotune_effort="none")
        def k_scale_constexpr(x: torch.Tensor, scale: hl.constexpr) -> torch.Tensor:
            """Scale x by a compile-time constant."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * scale
            return out

        k_scale_constexpr_ref = operator.mul

        def f(x: torch.Tensor, *, _kernels=(k_scale_constexpr,)) -> torch.Tensor:
            x = x * 2.0
            # Pass 3.0 as constexpr parameter
            result = _kernels[0](x, 3.0)
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_scale_constexpr],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_scale_constexpr_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_with_dict_input(self, allow_torch_compile_fusion):
        """Test: kernel with dict of tensors as input."""
        if not allow_torch_compile_fusion and not _captured_as_hop():
            self.skipTest("fullgraph capture requires the Helion kernel HOP")

        @helion.kernel(autotune_effort="none")
        def k_sum_dict(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
            """Sum two tensors from a dict."""
            out = torch.empty_like(tensors["a"])
            for tile in hl.tile(tensors["a"].size()):
                out[tile] = tensors["a"][tile] + tensors["b"][tile]
            return out

        def k_sum_dict_ref(tensors):
            return tensors["a"] + tensors["b"]

        def f(
            x: torch.Tensor, y: torch.Tensor, *, _kernels=(k_sum_dict,)
        ) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            result = _kernels[0]({"a": x, "b": y})
            return torch.relu(result) + 1.0

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_sum_dict],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_sum_dict_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_kernel_returns_string(self, allow_torch_compile_fusion):
        """Test: kernel that returns a string as part of a tuple."""
        if not allow_torch_compile_fusion:
            self.skipTest(
                "String return type only detected with torch.compile fusion enabled"
            )

        @helion.kernel(
            autotune_effort="none",
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        def k_returns_string(x: torch.Tensor) -> tuple[torch.Tensor, str]:
            """Return tensor and string."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return out, "hello"

        def k_returns_string_ref(x):
            return x * 2.0, "hello"

        def f(
            x: torch.Tensor, *, _kernels=(k_returns_string,)
        ) -> tuple[torch.Tensor, str]:
            return _kernels[0](x)

        # Custom compare needed because torch.testing.assert_close doesn't support str values.
        def compare(actual, expected):
            self.assertEqual(len(actual), len(expected))
            torch.testing.assert_close(actual[0], expected[0])
            self.assertEqual(actual[1], expected[1])

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_returns_string],
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            compare_fn=compare,
            kernels_ref=[k_returns_string_ref],
            expected_num_kernels_ref=1,
            # This test skips its fusion=False leg, so check the ref here.
            ref_on_fusion_leg=True,
        )

    @requires_fusion_support
    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_symint_return_from_tensor_shape(self, allow_torch_compile_fusion):
        """Test: kernel returning SymInt (tensor shape) with dynamic shapes."""
        if not allow_torch_compile_fusion:
            self.skipTest("Only testing with torch.compile fusion enabled")

        @helion.kernel(
            autotune_effort="none", static_shapes=False, torch_compile_fusion=True
        )
        def k_return_size(x: torch.Tensor) -> tuple[torch.Tensor, int]:
            """Return a computed tensor and x.size(0) as a SymInt scalar."""
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] * 2.0
            return out, x.size(0)

        def f(x: torch.Tensor) -> torch.Tensor:
            out, n = k_return_size(x)
            return out + n

        k_return_size.reset()
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        # Warmup
        x0 = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        _ = f(x0.clone())

        compiled_f = torch.compile(f, fullgraph=True, backend="inductor", dynamic=True)

        # Test with multiple shapes to exercise dynamic SymInt return values
        for nrows in (4, 16, 32):
            x = torch.randn(nrows, 8, device=DEVICE, dtype=torch.float32)
            expected = f(x.clone())
            actual = compiled_f(x.clone())
            torch.testing.assert_close(actual, expected)

    @parametrize("indexing", ("pointer", "block_ptr", "tensor_descriptor"))
    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_prologue_epilogue_indexing_strategies(
        self, allow_torch_compile_fusion, indexing
    ):
        """Test: prologue/epilogue with different indexing strategies."""
        if indexing == "tensor_descriptor" and not supports_tensor_descriptor():
            self.skipTest("Tensor descriptor support is required")
        if indexing == "block_ptr" and not supports_block_ptr():
            self.skipTest("Block pointer support is required")

        @helion.kernel(
            config=helion.Config(block_sizes=[64, 128], indexing=indexing),
            autotune_effort="none",
        )
        def k_add_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.size()):
                out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
            return out

        def f(x, out_bias, *, _kernels=(k_add_2d,)):
            x_processed = torch.sigmoid(x) * 1.5
            out = _kernels[0](x_processed, x_processed)
            return torch.relu(out) + out_bias

        m, n = 64, 128
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        out_bias = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        run_kwargs = {
            "f": f,
            "test_args": (x, out_bias),
            "kernels": [k_add_2d],
            "rtol": 1e-3,
            "atol": 1e-3,
            "allow_torch_compile_fusion": allow_torch_compile_fusion,
            "expected_num_kernels": 1 if allow_torch_compile_fusion else None,
            "kernels_ref": [k_add_ref],
            "expected_num_kernels_ref": 1,
        }
        if indexing == "tensor_descriptor":
            # Tensor descriptor lowering queries CUDA target info during compilation.
            # Force single-threaded compile here to avoid forking CUDA-initialized state.
            with inductor_config.patch({"compile_threads": 1}):
                self._run_compile_test(**run_kwargs)
        else:
            self._run_compile_test(**run_kwargs)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_lowering_examples_keep_input_alignment(self):
        """Inductor lowers the kernel against example inputs, and the Triton
        tensor-descriptor key reads their 16-byte base alignment.  A misaligned
        graph input, an aligned-looking slice of one, and a misaligned slice of
        an aligned input must not get a descriptor (a misaligned TMA base
        faults)."""
        if not supports_tensor_descriptor():
            self.skipTest("Tensor descriptor support is required")
        if not _captured_as_hop():
            self.skipTest("only the Helion kernel HOP lowers against examples")

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[16, 64], indexing="tensor_descriptor"),
        )
        def k_double(w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(w)
            for tile in hl.tile(w.size()):
                out[tile] = w[tile] * 2
            return out

        big = torch.randn(64, 264, device=DEVICE, dtype=torch.float32)
        # (graph input, slice start inside the graph)
        cases = {
            "aligned_input": (big[:, 4:260], 0),
            "misaligned_input": (big[:, 1:257], 0),
            "aligned_slice_of_misaligned_input": (big[:, 1:], 4),
            "misaligned_slice": (big, 1),
        }
        for name, (graph_input, start) in cases.items():
            with self.subTest(case=name):

                def f(x: torch.Tensor, start: int = start) -> torch.Tensor:
                    return k_double(x[:, start : start + 256]) + 1

                torch._dynamo.reset()
                # Tensor descriptor lowering queries CUDA target info.
                with fresh_cache(), inductor_config.patch({"compile_threads": 1}):
                    out = torch.compile(f, fullgraph=True, backend="inductor")(
                        graph_input
                    )
                torch.testing.assert_close(
                    out, graph_input[:, start : start + 256] * 2 + 1
                )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_epilogue_reads_kernel_output_with_different_indices(
        self, allow_torch_compile_fusion
    ):
        """Epilogue that reads kernel output with different index patterns.

        out + out.T reads the kernel output at (i,j) AND (j,i). Fusion must
        not intercept both reads identically, which would give 2*out instead
        of out + out.T.
        """

        def f(x, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return out + out.T

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_epilogue_full_reduction_not_fused(self, allow_torch_compile_fusion):
        """Full reduction (scalar output): out.sum().

        Full reductions produce a scalar and cannot be fused into the kernel.
        """

        def f(x, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return out.sum()

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_epilogue_broadcast_bias(self, allow_torch_compile_fusion):
        """Epilogue with broadcast: out + bias where bias is (1, N).

        The bias is a separate buffer (not the kernel output), so the
        epilogue only reads the kernel output once -- fusion is correct.
        """

        n = 64

        def f(x, bias, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return out + bias

        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(1, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, bias),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_epilogue_self_read(self, allow_torch_compile_fusion):
        """Epilogue with same-index self-read: relu(out) + out.

        Both reads of kernel output use the same index, so fusion should
        be allowed and produce correct results.
        """

        def f(x, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return torch.relu(out) + out

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_epilogue_matmul_with_transposed_self(self, allow_torch_compile_fusion):
        """Epilogue that computes out @ out.T on a non-square tensor.

        The kernel output (buf1) is consumed twice: once as the left operand
        of mm and once as the right (transposed).  Two-store mode keeps the
        original output buffer live while also writing the epilogue target,
        so the fused kernel is correct with just 1 Triton kernel.
        """

        def f(x, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return out @ out.T

        x = torch.randn(32, 128, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_epilogue_transposed_contiguous(self, allow_torch_compile_fusion):
        """Epilogue that reads kernel output at transposed indices: out.T.contiguous().

        The epilogue's read index (j, i) differs from the store index (i, j),
        so fusion must not substitute the non-transposed value.
        """

        def f(x, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return out.T.contiguous()

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_epilogue_gather_not_fused(self, allow_torch_compile_fusion):
        """Epilogue that gathers from kernel output at non-trivial indices.

        gather reads kernel output at index-dependent positions (i, idx[i,j]),
        so fusion must not substitute the store-position value for each access.
        """

        def f(x, idx, *, _kernels=(k_add,)):
            out = _kernels[0](x, x)
            return torch.gather(out, 1, idx)

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        idx = torch.randint(0, n, (n, n), device=DEVICE)
        self._run_compile_test(
            f,
            (x, idx),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=2 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_prologue_flip_fused(self, allow_torch_compile_fusion):
        """Prologue that flips the input tensor is correctly inlined.

        _kernels[0](x.flip(0), x) has x.flip(0) as a prologue with index remapping:
        the prologue reads source[N-1-i, j] while writing out[i, j]. The
        remapped load (N-1-i) must be preserved, producing flip(x)+x correctly.
        """

        def f(x, *, _kernels=(k_add,)):
            return _kernels[0](x.flip(0), x)

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_epilogue_triu_fused(self, allow_torch_compile_fusion):
        """Epilogue using triu (index_expr) is fused via _Handler.index_expr."""

        def f(x, *, _kernels=(k_add,)):
            return torch.triu(_kernels[0](x, x))

        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x,),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", (True, False))
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_prologue_flip_plus_bias_fused(self, allow_torch_compile_fusion):
        """A prologue reading two buffers (``flip(x) + b``) fuses.

        The kernel call passes one source of the prologue for the kernel's
        ``x`` and the other as an extra input.  The host code reads ``x``
        (``torch.empty_like(x)``), so it must get ``x``, the source with the
        same layout.  The choice used to follow the order of Inductor's
        frozenset of sources, so under some string hash seeds ``b`` was passed
        and the output came back with b's shape.
        """
        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        y = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        b = torch.randn(n, device=DEVICE, dtype=torch.float32)

        def f(x, y, *, _kernels=(k_add,)):
            return _kernels[0](x.flip(0) + b, y)

        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    @parametrize("allow_torch_compile_fusion", _FUSED_ONLY)
    def test_prologue_multi_read_fused(self, allow_torch_compile_fusion):
        """Both prologues of ``k_add(flip(x), y + b)`` fuse.

        ``y + b`` reads two buffers: one is passed for ``y``, the other as an
        extra input.
        """
        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        y = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        b = torch.randn(n, device=DEVICE, dtype=torch.float32)

        def f(x, y, *, _kernels=(k_add,)):
            return _kernels[0](x.flip(0), y + b)

        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            rtol=1e-3,
            atol=1e-3,
            allow_torch_compile_fusion=allow_torch_compile_fusion,
            expected_num_kernels=1 if allow_torch_compile_fusion else None,
            kernels_ref=[k_add_ref],
            expected_num_kernels_ref=1,
        )

    # Cases on one axis: each is a distinct way the generated code reads a
    # parameter, so each would catch a different wrong fusion decision.
    @parametrize(
        "case",
        (
            # Unfused: no source can stand in for what the host code reads.
            "size_mismatch",
            "dtype_mismatch",
            "sourceless",
            "values_read",
            "two_params_one_producer",
            # Fused: a source matches everything the generated code reads.
            "loaded_only",
            "size_read_only",
            "grid_bounds_only",
            "dynamic_loaded_only",
            "sourceless_dead_load",
        ),
    )
    @skipUnlessBackendFuses
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_prologue_needs_a_host_stand_in(self, case):
        """A producer fuses into a parameter only when one of its sources can
        stand in for the parameter wherever the generated code reads it.

        A fused prologue's output is never allocated: the kernel call passes
        a source of the prologue for the parameter, or drops the parameter
        when the prologue reads none, and only the parameter's device loads
        are replaced.  ``k_add``'s host code reads ``x``'s layout
        (``torch.empty_like(x)``): a slice, an upcast and a sourceless
        producer used to give an output of the source's shape or dtype, or a
        NameError.  ``k_clone_add`` reads ``x``'s values, which no source
        has.  One source is passed for every parameter a buffer feeds, so it
        must match what is read of all of them.  The fused cases read
        nothing the source lacks: ``y`` only loaded, only ``x``'s size,
        ``x`` only in the grid bounds (constant under static shapes), and
        under dynamic shapes a loaded ``y``'s size and strides but not its
        dtype; a sourceless producer fuses into a parameter whose only load
        is dead, as nothing else of it is read.
        """
        n = 64
        x = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        y = torch.randn(n, n, device=DEVICE, dtype=torch.float32)
        b = torch.randn(n, device=DEVICE, dtype=torch.float32)
        h = torch.randn(n, n, device=DEVICE, dtype=HALF_DTYPE)

        def one_producer_for_both(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            # h matches x's size and b y's dtype, but one source is passed
            # for both parameters.
            t = h.float() + b
            return k_add_out_dtype_of_y(t, t)

        cases = {
            "size_mismatch": (
                k_add,
                lambda x, y: k_add(x[:, : n // 2] * 2, y[:, : n // 2]),
                2,
            ),
            "dtype_mismatch": (k_add, lambda x, y: k_add(h.float(), y), 2),
            "sourceless": (
                k_add,
                lambda x, y: k_add(torch.full((n, n), 2.0, device=x.device), y),
                2,
            ),
            "values_read": (k_clone_add, lambda x, y: k_clone_add(x * 2, y), 2),
            "two_params_one_producer": (k_add_out_dtype_of_y, one_producer_for_both, 2),
            "loaded_only": (k_add, lambda x, y: k_add(y, b.expand(n, n) * 2), 1),
            "size_read_only": (
                k_add_sized_out,
                lambda x, y: k_add_sized_out(h.float(), y),
                1,
            ),
            "grid_bounds_only": (
                k_add_out_like_y,
                lambda x, y: k_add_out_like_y(b.expand(n, n) * 2, y),
                1,
            ),
            "dynamic_loaded_only": (
                k_add_dynamic,
                lambda x, y: k_add_dynamic(x, h.float()),
                1,
            ),
            # The dead load drops out before the prologue replaces it, so the
            # host function keeps ``x``, which is passed None.
            "sourceless_dead_load": (
                k_dead_load_of_x,
                lambda x, y: k_dead_load_of_x(
                    y, torch.full((n, n), 2.0, device=y.device)
                ),
                1,
            ),
        }
        kernel, f, expected_num_kernels = cases[case]
        self._run_compile_test(
            f,
            (x, y),
            kernels=[kernel],
            allow_torch_compile_fusion=True,
            expected_num_kernels=expected_num_kernels,
        )

    @parametrize(
        "case",
        (
            "masked_second_load",
            "load_in_two_loops",
            "load_in_static_range",
            "load_through_merged_dims",
        ),
    )
    @skipUnlessBackendFuses
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_prologue_into_a_parameter_loaded_two_ways(self, case):
        """A fused prologue replaces one form of load of its parameter, so a
        parameter loaded in two (another mask, index, loop or branch, or an
        index per hl.static_range iteration) stays unfused: the second load
        used to get the first load's mask, a wrong result, or failed to
        compile. So does one merge_reduction_dims loads through a flattened
        view, whose loads the prologue did not replace (the producer was
        dropped)."""
        n = 64
        x = torch.randn(n, device=DEVICE, dtype=torch.float32)
        y = torch.randn(n, device=DEVICE, dtype=torch.float32)
        rows = torch.randn(n, 2 * n, device=DEVICE, dtype=torch.float32)
        kernel, f, args = {
            "masked_second_load": (
                k_add_masked_twice,
                lambda x, y: k_add_masked_twice(x * 2, y),
                (x, y),
            ),
            "load_in_two_loops": (
                k_center_rows,
                lambda rows: k_center_rows(rows * 2),
                (rows,),
            ),
            "load_in_static_range": (
                k_sum_unrolled_cols,
                lambda rows: k_sum_unrolled_cols(rows * 2),
                (rows,),
            ),
            "load_through_merged_dims": (
                k_sum_merged_dims,
                lambda cube: k_sum_merged_dims(cube * 2),
                (torch.randn(8, 4, 16, device=DEVICE, dtype=torch.float32),),
            ),
        }[case]
        self._run_compile_test(
            f,
            args,
            kernels=[kernel],
            allow_torch_compile_fusion=True,
            expected_num_kernels=2,
        )

    @skipUnlessBackendFuses
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_prologue_from_a_mutated_buffer(self):
        """A producer reading a buffer an earlier kernel mutated in place
        (index_put_ with accumulate) reads it under the MutationOutput's name,
        which names no tensor: the kernel call passes the mutated buffer (a
        NameError at run time before, a compile error once the stand-in check
        ran)."""

        def f(x, y):
            t = x * 3
            idx = torch.arange(0, 64, 2, device=x.device)
            t.index_put_((idx,), torch.ones(64, device=x.device), accumulate=True)
            return k_add(t * 2, y)

        x = torch.randn(64, 64, device=DEVICE, dtype=torch.float32)
        y = torch.randn(64, 64, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            f,
            (x, y),
            kernels=[k_add],
            allow_torch_compile_fusion=True,
            # t * 2 fused into k_add.
            expected_num_kernels=3,
        )

    @skipUnlessBackendFuses
    def test_prologue_into_nested_reloads(self):
        """Reloads of x[tile] in blocks inside its first load's are one form
        of load: the producer fuses, and the inner loads reuse the prologue's
        result."""
        x = torch.randn(64, device=DEVICE, dtype=torch.float32)
        y = torch.randn(16, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            lambda x, y: k_nested_reloads(x * 2, y),
            (x, y),
            kernels=[k_nested_reloads],
            allow_torch_compile_fusion=True,
            expected_num_kernels=1,
        )

    @skipUnlessBackendFuses
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_prologue_into_nested_reloads_at_an_index_that_may_be_negative(self):
        """The loads of a fused input are checked to have one subscript by the
        text of their indexes.  The index of a grid that begins at an int
        argument may be negative and is counted from the end of its dim by a
        select: written as a statement, the select had another name at each
        load, and the reload was taken for another subscript (an error at
        compile time).  The fusion asks for the select as an expression."""
        x = torch.randn(8, 64, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            lambda x, begin: k_nested_reloads_at_a_grid_index(x * 2, begin),
            (x, 0),
            kernels=[k_nested_reloads_at_a_grid_index],
            allow_torch_compile_fusion=True,
        )

    @skipUnlessBackendFuses
    def test_prologue_into_reduction_loops(self):
        """Reduction loops emit one load of x per loop: the fused prologue is
        emitted in each (its result variable was read out of scope in the
        second loop, a NameError at compile time)."""
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)
        self._run_compile_test(
            lambda x: k_softmax_looped(x * 2),
            (x,),
            kernels=[k_softmax_looped],
            allow_torch_compile_fusion=True,
            expected_num_kernels=1,
        )

    # --- Shared helpers for autotune-with-fusion tests ---

    _EPILOGUE_PATTERN = "maximum"  # relu → triton_helpers.maximum
    _PROLOGUE_PATTERN = "tl.full([1], 2.0"  # mul-by-2 scalar constant

    def _make_autotune_kernel(
        self, autotune_with_torch_compile_fusion=True, torch_compile_fusion=True
    ):
        """Create a simple add kernel with two configs for autotuning."""

        @helion.kernel(
            configs=[
                helion.Config(block_sizes=[32]),
                helion.Config(block_sizes=[64]),
            ],
            torch_compile_fusion=torch_compile_fusion,
            autotune_with_torch_compile_fusion=autotune_with_torch_compile_fusion,
            # The fused and unfused config stores are under test, not the
            # benchmark worker: a standalone call's two-config search in the
            # worker costs several seconds of spawn per test.
            autotune_benchmark_subprocess=False,
        )
        def k_add_autotune(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out

        return k_add_autotune

    def _make_code_capture(self, kernel_name="k_add_autotune"):
        """Return (captured_codes, patch_context) for intercepting PyCodeCache.load."""
        from torch._inductor.codecache import PyCodeCache

        captured_codes: list[str] = []
        original_load = PyCodeCache.load

        def patched_load(code, *args, **kwargs):
            if kernel_name in code:
                captured_codes.append(code)
            return original_load(code, *args, **kwargs)

        return captured_codes, patch.object(PyCodeCache, "load", patched_load)

    # --- Autotune-with-fusion tests ---

    @requires_fusion_support
    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    @parametrize("autotune_with_fusion", (True, False))
    def test_autotune_fusion_aware_vs_default(self, autotune_with_fusion):
        """When fusion-aware autotuning is on, each config is benchmarked as fused code;
        when off, the pre-existing BoundKernel config is reused without recompilation."""
        if autotune_with_fusion and not _backend_fuses():
            self.skipTest(_LOWERS_UNFUSED)

        kernel = self._make_autotune_kernel(
            autotune_with_torch_compile_fusion=autotune_with_fusion
        )
        captured_codes, patch_ctx = self._make_code_capture()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            return torch.relu(kernel(x, y)) + 1.0

        kernel.reset()
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        # Standalone call populates BoundKernel cache
        result_standalone = kernel(x.clone(), y.clone())
        torch.testing.assert_close(result_standalone, x + y, rtol=1e-4, atol=1e-4)
        self.assertEqual(len(kernel._bound_kernels), 1)

        # torch.compile — cache reuse depends on autotune_with_fusion
        with patch_ctx:
            compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
            result = compiled_f(x.clone(), y.clone())

        expected = torch.relu((x * 2.0) + (y * 2.0)) + 1.0
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

        ep = self._EPILOGUE_PATTERN
        pp = self._PROLOGUE_PATTERN
        fused_codes = [c for c in captured_codes if ep in c and pp in c]
        unfused_codes = [c for c in captured_codes if ep not in c and pp not in c]

        if autotune_with_fusion:
            self.assertEqual(len(fused_codes), 2, "2 fused compiles (one per config)")
            self.assertEqual(len(set(fused_codes)), 2, "Distinct fused kernels")
            self.assertEqual(
                len(unfused_codes),
                0,
                "No unfused compiles (bench_compile_config handles all configs)",
            )
        else:
            self.assertEqual(
                len(captured_codes),
                0,
                "Without fusion-aware autotuning, BoundKernel is reused",
            )

        # Direct call still works (extra_params not leaked)
        result_direct = kernel(x.clone(), y.clone())
        torch.testing.assert_close(result_direct, x + y)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_autotune_with_fusion_needs_fusion(self):
        """Without torch_compile_fusion the config of an eager call stays."""
        if not _captured_as_hop():
            self.skipTest("Dynamo traces into the kernel's call")
        kernel = self._make_autotune_kernel(torch_compile_fusion=False)
        captured_codes, patch_ctx = self._make_code_capture()
        kernel.reset()
        torch._dynamo.reset()
        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)
        kernel.bind((x, y)).set_config(helion.Config(block_sizes=[64]))

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.relu(kernel(x, y))

        with patch_ctx:
            result = torch.compile(f, fullgraph=True, backend="inductor")(x, y)
        torch.testing.assert_close(result, torch.relu(x + y), rtol=1e-4, atol=1e-4)
        self.assertEqual(captured_codes, [], "No config is searched again")

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_the_graph_cache_knows_the_config(self):
        """A process finds no code of an earlier one whose kernel had another config."""
        if not _captured_as_hop():
            self.skipTest("Dynamo traces into the kernel's call")
        # Needs a PyTorch that captures the call.
        from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table

        x = torch.ones(128, device=DEVICE)
        counters.clear()
        caches = {"fx_graph_cache": True, "force_disable_caches": False}
        with fresh_cache(), inductor_config.patch(caches):
            # The declared factor, and the one of set_config(), whose code is for
            # its process alone.
            runs = (2, None), (3, None), (3, None), (3, 1), (3, None), (3, 2)
            for declared, chosen in runs:
                # As in a new process, which counts its kernels from 0.
                helion_kernel_side_table.reset_table()
                torch._dynamo.reset()
                kernel = helion.kernel(
                    _scaled, config=helion.Config(block_sizes=[32], factor=declared)
                )
                if chosen is not None:
                    kernel.bind((x,)).set_config(
                        helion.Config(block_sizes=[32], factor=chosen)
                    )

                def fn(x: torch.Tensor, kernel=kernel) -> torch.Tensor:
                    return kernel(x) + 1

                result = torch.compile(fn, backend="inductor", fullgraph=True)(x)
                torch.testing.assert_close(result, x * (chosen or declared) + 1)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 2)

    @skipIfTileIR("torch.compile missing kernel metadata on tileir")
    def test_a_config_that_is_set_behind_the_capture_is_not_cached(self):
        """PyTorch lowers a backward graph at its first run.  The graph's key does not
        know a set_config() ahead of that, so the code has the declared config."""
        if not _captured_as_hop():
            self.skipTest("Dynamo traces into the kernel's call")
        kernel = helion.kernel(
            _scaled, config=helion.Config(block_sizes=[32], factor=2)
        )

        class ScaledGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:
                return x + 1

            @staticmethod
            def backward(ctx: object, grad: torch.Tensor) -> torch.Tensor:
                return kernel(grad)

        x = torch.ones(128, device=DEVICE, requires_grad=True)
        bound = kernel.bind((x.detach(),))
        other = helion.Config(block_sizes=[32], factor=3)
        with fresh_cache():
            compiled = torch.compile(
                lambda x: ScaledGradient.apply(x) * 1,
                backend="inductor",
                fullgraph=True,
            )
            result = compiled(x)
            bound.set_config(other)
            result.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))

        # Another thread, while PyTorch compiles the function.
        from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

        kernel.reset()
        torch._dynamo.reset()
        bound = kernel.bind((x.detach(),))
        render = HelionTemplateBuffer._render_with_hooks

        def set_and_render(*args: object) -> object:
            bound.set_config(other)
            return render(*args)

        with (
            fresh_cache(),
            patch.object(HelionTemplateBuffer, "_render_with_hooks", set_and_render),
            self.assertRaisesRegex(InductorError, "was given another config"),
        ):
            torch.compile(lambda x: kernel(x) + 1, backend="inductor")(x.detach())

    @skipUnlessBackendFuses
    @requires_fusion_support
    def test_autotune_fusion_recompile(self):
        """Recompile with shared BoundKernel still produces fused code."""

        kernel = self._make_autotune_kernel()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            return torch.relu(kernel(x, y)) + 1.0

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)
        ep = self._EPILOGUE_PATTERN
        pp = self._PROLOGUE_PATTERN

        # First compile — creates BoundKernel and autotuning config.
        kernel.reset()
        torch._dynamo.reset()
        _, (code,) = run_and_get_code(
            torch.compile(f, fullgraph=True, backend="inductor"),
            x.clone(),
            y.clone(),
        )
        self.assertIn(ep, code, "Must have epilogue fusion")
        self.assertIn(pp, code, "Must have prologue fusion")

        # Recompile — only reset Dynamo, keep BoundKernel cache intact.
        # This tests that Inductor re-codegen with a shared BoundKernel
        # still produces fused output with a single kernel.
        torch._dynamo.reset()
        _, (code,) = run_and_get_code(
            torch.compile(f, fullgraph=True, backend="inductor"),
            x.clone(),
            y.clone(),
        )
        self.assertIn(ep, code, "Must have epilogue fusion")
        self.assertIn(pp, code, "Must have prologue fusion")
        self.assertEqual(code.count("@triton.jit"), 1, "Single fused kernel")

    @skipUnlessBackendFuses
    @requires_fusion_support
    def test_autotune_different_epilogues(self):
        """Different epilogues (relu vs sigmoid) trigger separate autotuning."""
        kernel = self._make_autotune_kernel()
        captured_codes, patch_ctx = self._make_code_capture()

        def g(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.relu(kernel(x, y))  # relu epilogue
            b = torch.sigmoid(kernel(x, y))  # sigmoid epilogue
            return a, b

        kernel.reset()
        torch._dynamo.reset()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            compiled_g = torch.compile(g, fullgraph=True, backend="inductor")
            result_a, result_b = compiled_g(x.clone(), y.clone())

        torch.testing.assert_close(result_a, torch.relu(x + y), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(result_b, torch.sigmoid(x + y), rtol=1e-4, atol=1e-4)

        ep = self._EPILOGUE_PATTERN
        sigmoid_pattern = "tl.sigmoid"
        relu_only = [c for c in captured_codes if ep in c and sigmoid_pattern not in c]
        sigmoid_only = [
            c for c in captured_codes if sigmoid_pattern in c and ep not in c
        ]
        self.assertGreater(len(relu_only), 0, "Must have relu-only kernel(s)")
        self.assertGreater(len(sigmoid_only), 0, "Must have sigmoid-only kernel(s)")

        # Different epilogues must produce separate fusion-context cache entries
        from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

        bk = next(iter(kernel._bound_kernels.values()))
        bk_cache = HelionTemplateBuffer._fusion_config_cache.get(bk)
        self.assertIsNotNone(
            bk_cache, "Fusion config cache must have entries for the BoundKernel"
        )
        self.assertGreater(
            len(bk_cache),
            1,
            "Different epilogues must produce separate fusion-context entries",
        )

        # Re-running reuses cached kernels
        captured_codes.clear()
        with patch_ctx:
            result_a2, result_b2 = compiled_g(x.clone(), y.clone())
        torch.testing.assert_close(result_a2, torch.relu(x + y), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            result_b2, torch.sigmoid(x + y), rtol=1e-4, atol=1e-4
        )
        self.assertEqual(len(captured_codes), 0, "Re-run must reuse cached kernels")

    @skipUnlessBackendFuses
    @requires_fusion_support
    def test_autotune_different_shapes(self):
        """Different input shapes trigger re-autotuning with fused kernels."""

        kernel = self._make_autotune_kernel()
        captured_codes, patch_ctx = self._make_code_capture()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            return torch.relu(kernel(x, y)) + 1.0

        kernel.reset()
        torch._dynamo.reset()
        ep = self._EPILOGUE_PATTERN
        pp = self._PROLOGUE_PATTERN

        # First compile with shape 128.
        x128 = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y128 = torch.randn(128, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
            result128 = compiled_f(x128.clone(), y128.clone())

        expected128 = torch.relu((x128 * 2.0) + (y128 * 2.0)) + 1.0
        torch.testing.assert_close(result128, expected128, rtol=1e-4, atol=1e-4)

        first_fused_count = len([c for c in captured_codes if ep in c and pp in c])
        self.assertGreater(first_fused_count, 0, "Shape-128 must produce fused kernels")

        # Second compile with shape 256 — keep BoundKernel cache intact.
        # A new shape creates a new BoundKernel, so fusion autotuning must
        # run again (not reuse the shape-128 result).
        captured_codes.clear()
        torch._dynamo.reset()

        x256 = torch.randn(256, device=DEVICE, dtype=torch.float32)
        y256 = torch.randn(256, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            result256 = compiled_f(x256.clone(), y256.clone())

        expected256 = torch.relu((x256 * 2.0) + (y256 * 2.0)) + 1.0
        torch.testing.assert_close(result256, expected256, rtol=1e-4, atol=1e-4)

        second_fused_count = len([c for c in captured_codes if ep in c and pp in c])
        self.assertGreater(
            second_fused_count, 0, "New shape must trigger new fused compilations"
        )

    @skipUnlessBackendFuses
    @requires_fusion_support
    def test_autotune_same_epilogue_cache(self):
        """Same kernel + same epilogue called twice → second hits fusion cache."""

        kernel = self._make_autotune_kernel()
        captured_codes, patch_ctx = self._make_code_capture()
        ep = self._EPILOGUE_PATTERN

        # First compile with relu epilogue — populates _fusion_config_cache.
        def f_single(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.relu(kernel(x, y)) + 1.0

        kernel.reset()
        torch._dynamo.reset()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            compiled_single = torch.compile(
                f_single, fullgraph=True, backend="inductor"
            )
            result_single = compiled_single(x.clone(), y.clone())

        torch.testing.assert_close(
            result_single, torch.relu(x + y) + 1.0, rtol=1e-4, atol=1e-4
        )
        single_call_fused_count = len([c for c in captured_codes if ep in c])
        self.assertGreater(single_call_fused_count, 0, "First compile must autotune")

        # Second compile with same epilogue + different inputs (prevents CSE).
        # Keep BoundKernel cache intact (no kernel.reset()) so the
        # _fusion_config_cache entry from the first compile is available.
        def f_double(
            x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.relu(kernel(x, y)) + 1.0
            b = torch.relu(kernel(x, z)) + 1.0
            return a, b

        torch._dynamo.reset()
        captured_codes.clear()

        z = torch.randn(128, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            compiled_double = torch.compile(
                f_double, fullgraph=True, backend="inductor"
            )
            result_a, result_b = compiled_double(x.clone(), y.clone(), z.clone())

        torch.testing.assert_close(
            result_a, torch.relu(x + y) + 1.0, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            result_b, torch.relu(x + z) + 1.0, rtol=1e-4, atol=1e-4
        )

        # The second compile should not have triggered new fused compilations
        # because the fusion cache already has an entry for this epilogue.
        double_call_fused_count = len([c for c in captured_codes if ep in c])
        self.assertEqual(
            double_call_fused_count,
            0,
            f"Same epilogue with shared BoundKernel must hit fusion cache "
            f"(got {double_call_fused_count} new fused compilations)",
        )

    @requires_fusion_support
    def test_standalone_call_after_fusion_triggers_autotuning(self):
        """Standalone call after torch.compile with fusion must trigger its own autotuning.

        When the first use of a kernel is through torch.compile with fusion,
        the fusion-aware autotuner picks a config optimized for the fused
        workload.  A subsequent direct call must trigger autotuning for
        the unfused context rather than silently reusing the fused config.
        """

        kernel = self._make_autotune_kernel()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            return torch.relu(kernel(x, y)) + 1.0

        kernel.reset()
        torch._dynamo.reset()

        torch.manual_seed(0)
        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        # First use is through torch.compile with fusion — no prior standalone call.
        compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
        result_fused = compiled_f(x.clone(), y.clone())
        expected_fused = torch.relu((x * 2.0) + (y * 2.0)) + 1.0
        torch.testing.assert_close(result_fused, expected_fused, rtol=1e-4, atol=1e-4)

        # Spy on compile_config to verify the standalone call triggers autotuning.
        from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
        from helion.runtime.kernel import BoundKernel

        compile_config_calls: list[bool] = []
        original_compile_config = BoundKernel.compile_config

        def tracking_compile_config(self_bk, *args, **kwargs):
            compile_config_calls.append(True)
            return original_compile_config(self_bk, *args, **kwargs)

        # Now do a standalone call — must produce correct results and
        # establish its own config for the unfused context.
        with patch.object(BoundKernel, "compile_config", tracking_compile_config):
            result = kernel(x.clone(), y.clone())
        torch.testing.assert_close(result, x + y, rtol=1e-4, atol=1e-4)

        # The standalone call must have triggered compile_config (autotuning).
        self.assertGreater(
            len(compile_config_calls),
            0,
            "Standalone call must trigger its own autotuning via compile_config",
        )

        # Verify _config is set and fusion cache has separate entries.
        bk = next(iter(kernel._bound_kernels.values()))
        self.assertIsNotNone(
            bk._config,
            "Standalone call must establish its own unfused config",
        )
        bk_cache = HelionTemplateBuffer._fusion_config_cache.get(bk)
        self.assertIsNotNone(
            bk_cache,
            "Fusion config cache should have entries from the torch.compile call",
        )

    @requires_fusion_support
    def test_autotune_fused_vs_unfused_config_stored_separately(self):
        """Unfused config (bk._config) and fused config (_fusion_config_cache) are independent."""
        from helion.runtime.config import Config

        kernel = self._make_autotune_kernel()

        kernel.reset()
        torch._dynamo.reset()

        if supports_torch_compile_template_lowering():
            from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

            HelionTemplateBuffer._fusion_config_cache.clear()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        # Standalone call — unfused autotuning, sets bk._config.
        standalone_result = kernel(x.clone(), y.clone())
        torch.testing.assert_close(standalone_result, x + y, rtol=1e-4, atol=1e-4)

        bk = next(iter(kernel._bound_kernels.values()))
        unfused_config = bk._config
        self.assertIsNotNone(unfused_config, "Standalone must set bk._config")
        self.assertIsInstance(unfused_config, Config)

        # torch.compile with fusion — fused autotuning, stores in _fusion_config_cache.
        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            return torch.relu(kernel(x, y)) + 1.0

        torch._dynamo.reset()
        compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
        result = compiled_f(x.clone(), y.clone())
        expected = torch.relu((x * 2.0) + (y * 2.0)) + 1.0
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

        # Verify both storage locations independently.
        self.assertIsNotNone(
            bk._config, "bk._config must still hold the unfused config"
        )
        bk_cache = HelionTemplateBuffer._fusion_config_cache.get(bk)
        self.assertIsNotNone(
            bk_cache, "Fusion config cache must have entries for this BoundKernel"
        )
        self.assertGreater(len(bk_cache), 0, "Must have at least one fusion entry")
        # Each fusion cache entry must be a Config instance.
        for fusion_key, fused_cfg in bk_cache.items():
            self.assertIsInstance(
                fused_cfg,
                Config,
                f"Fusion cache entry {fusion_key!r} must be a Config",
            )

    @skipUnlessBackendFuses
    @requires_fusion_support
    def test_autotune_epilogue_only_fusion(self):
        """Fusion-aware autotuning works with epilogue only (no prologue)."""

        kernel = self._make_autotune_kernel()
        captured_codes, patch_ctx = self._make_code_capture()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.relu(kernel(x, y)) + 1.0  # epilogue only, no prologue

        kernel.reset()
        torch._dynamo.reset()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
            result = compiled_f(x.clone(), y.clone())

        expected = torch.relu(x + y) + 1.0
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

        ep = self._EPILOGUE_PATTERN
        pp = self._PROLOGUE_PATTERN
        fused = [c for c in captured_codes if ep in c]
        self.assertGreater(len(fused), 0, "Must have epilogue-fused kernel(s)")
        for code in fused:
            self.assertNotIn(pp, code, "Must NOT have prologue in epilogue-only test")

    @skipUnlessBackendFuses
    @requires_fusion_support
    def test_autotune_prologue_only_fusion(self):
        """Fusion-aware autotuning works with prologue only (no epilogue)."""

        kernel = self._make_autotune_kernel()
        captured_codes, patch_ctx = self._make_code_capture()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x * 2.0
            y = y * 2.0
            return kernel(x, y)  # prologue only, no epilogue

        kernel.reset()
        torch._dynamo.reset()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        with patch_ctx:
            compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
            result = compiled_f(x.clone(), y.clone())

        expected = (x * 2.0) + (y * 2.0)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

        ep = self._EPILOGUE_PATTERN
        pp = self._PROLOGUE_PATTERN
        fused = [c for c in captured_codes if pp in c]
        self.assertGreater(len(fused), 0, "Must have prologue-fused kernel(s)")
        for code in fused:
            self.assertNotIn(ep, code, "Must NOT have epilogue in prologue-only test")

    @requires_fusion_support
    def test_autotune_bare_kernel_no_prologue_epilogue(self):
        """Fusion-aware autotuning does not break when Inductor has no prologue or epilogue to fuse."""

        kernel = self._make_autotune_kernel()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return kernel(x, y)  # no prologue, no epilogue

        kernel.reset()
        torch._dynamo.reset()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
        result = compiled_f(x.clone(), y.clone())
        torch.testing.assert_close(result, x + y, rtol=1e-4, atol=1e-4)

        # Direct call still works afterward (extra_params not leaked).
        result_direct = kernel(x.clone(), y.clone())
        torch.testing.assert_close(result_direct, x + y, rtol=1e-4, atol=1e-4)

    # Two real autotunes (unfused, then fused) with a wall-clock budget each
    # plus two torch.compile passes; the slow tier, with a generous per-test
    # timeout for a shared or slower runner (XPU).
    @pytest.mark.slow
    @pytest.mark.timeout(300)
    @skipUnlessBackendFuses
    def test_autotune_no_configs_uses_fusion_context(self):
        """Without explicit configs, fusion autotuning must benchmark the fused kernel.

        Without explicit configs, Backend.autotune falls through to the full
        search path which wraps the search in BaseCache.  The adapter must
        pass the is_cacheable() guard in BaseCache, and the autotuner must
        use the fusion context hash to avoid returning a stale config from
        a prior unfused run.
        """
        if not supports_torch_compile_fusion():
            self.skipTest(
                "torch.compile fusion requires ExternalTritonTemplateKernel support"
            )

        # This test needs a fused cache miss after its own unfused warmup.
        # An ambient cache may already contain the same valid fused key.
        helion_cache_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, HELION_CACHE_DIR=helion_cache_dir))
        self.enterContext(fresh_cache())

        @helion.kernel(
            torch_compile_fusion=True,
            autotune_with_torch_compile_fusion=True,
            autotune_max_generations=1,
            autotune_effort="quick",
            # The search only has to reach the fused benchmark path (one
            # bench_compile_config call is asserted below); a few seconds of
            # wall clock cover the first candidates and keep a shared-GPU
            # runner from stretching the search.
            autotune_budget_seconds=5,
        )
        def k_add_no_configs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + y[tile]
            return out

        k_add_no_configs.reset()
        torch._dynamo.reset()

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, device=DEVICE, dtype=torch.float32)

        # Standalone call — runs real unfused autotuning, populates disk cache.
        standalone_result = k_add_no_configs(x.clone(), y.clone())
        torch.testing.assert_close(standalone_result, x + y, rtol=1e-4, atol=1e-4)

        # torch.compile with fusion — must not crash and must not silently
        # reuse the cached unfused config.
        torch._dynamo.reset()

        def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.relu(k_add_no_configs(x, y)) + 1.0

        from helion._compiler._inductor.template_buffer import _FusionAutotuneAdapter

        bench_compile_called: list[bool] = []
        original_bench = _FusionAutotuneAdapter.bench_compile_config

        def tracking_bench(adapter_self, config=None, **kwargs):
            bench_compile_called.append(True)
            return original_bench(adapter_self, config, **kwargs)

        with patch.object(
            _FusionAutotuneAdapter, "bench_compile_config", tracking_bench
        ):
            compiled_f = torch.compile(f, fullgraph=True, backend="inductor")
            result = compiled_f(x.clone(), y.clone())

        expected = torch.relu(x + y) + 1.0
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

        # bench_compile_config must have been called, proving the fusion
        # autotuner benchmarked the fused kernel rather than silently
        # returning the cached unfused config.
        self.assertGreater(
            len(bench_compile_called),
            0,
            "Fusion autotuner must benchmark the fused kernel via "
            "bench_compile_config, not reuse the cached unfused config",
        )

    @skipUnlessBackendFuses
    @requires_fusion_support
    @patch.object(k_rms_norm.settings, "torch_compile_fusion", True)
    def test_inductor_output_code_has_helion_generated_triton_kernel(self):
        """Verify Helion-specific patterns appear in inductor output code."""

        def f(x, weight, out_bias, res_bias):
            x_processed = torch.relu(x) + 0.5
            out, residual = k_rms_norm(x_processed, weight, 1e-5)
            return torch.relu(out) + out_bias, torch.sigmoid(residual) + res_bias

        m, n = 128, 256
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        weight = torch.randn(n, device=DEVICE, dtype=torch.float32)
        out_bias = torch.randn(n, device=DEVICE, dtype=torch.float32)
        res_bias = torch.randn(n, device=DEVICE, dtype=torch.float32)
        args = (x, weight, out_bias, res_bias)

        k_rms_norm.reset()
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        _, (code,) = run_and_get_code(
            torch.compile(f, fullgraph=True, backend="inductor"),
            *(a.clone() if isinstance(a, torch.Tensor) else a for a in args),
        )

        # Helion-specific patterns
        self.assertIn("_helion_", code, "Should contain _helion_ prefix")
        self.assertIn("@triton.jit", code, "Should contain @triton.jit decorator")
        self.assertIn("_launcher", code, "Should contain _launcher call")
        self.assertIn("tl.load", code, "Should contain tl.load")
        self.assertIn("tl.store", code, "Should contain tl.store")

        # All ops should be fused into one Helion kernel
        num_triton_kernels = len(re.findall(r"@triton\.jit", code))
        self.assertEqual(
            num_triton_kernels,
            1,
            f"Expected exactly 1 Triton kernel (all ops fused), found {num_triton_kernels}",
        )


instantiate_parametrized_tests(TestTorchCompile)


@onlyBackends(["triton", "cute"])
class TestMakeFxSymbolicTracing(RefEagerTestDisabled, TestCase):
    def test_hop_preserves_symbolic_shapes(self):
        """Verify _trace_hop_proxy preserves symbolic shapes as FX Node references.

        When helion_kernel_wrapper_mutation is called inside make_fx with
        tracing_mode="symbolic", the output_spec may contain SymInts from
        FakeTensor shapes. _trace_hop_proxy must convert these to FX Node
        references so downstream passes see correct symbolic relationships.
        """
        if not requires_torch_version("2.11"):
            self.skipTest("HOP infrastructure requires PyTorch >= 2.11")

        from torch.fx import Node as FxNode
        from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing
        from torch.fx.experimental.proxy_tensor import make_fx

        from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table
        from helion._compiler._dynamo.higher_order_ops import (
            helion_kernel_wrapper_mutation,
        )

        helion_kernel_side_table.reset_table()
        kernel_idx = helion_kernel_side_table.add_kernel(k_add)

        def call_hop(x, y):
            with disable_proxy_modes_tracing():
                fake_out = torch.empty_like(x)
            output_spec = {
                "leaf_specs": [
                    {
                        "type": "tensor",
                        "shape": list(fake_out.shape),
                        "stride": list(fake_out.stride()),
                        "dtype": fake_out.dtype,
                        "device": str(fake_out.device),
                    },
                    {"type": "scalar", "scalar_value": x.size(0)},
                    {"type": "scalar", "scalar_value": 42},
                ],
                "tree_spec_str": "",
            }
            return helion_kernel_wrapper_mutation(
                kernel_idx=kernel_idx,
                constant_args={},
                tensor_args={"x": x, "y": y},
                output_spec=output_spec,
            )

        x = torch.randn(4, 8, device=DEVICE)
        y = torch.randn(4, 8, device=DEVICE)
        gm = make_fx(call_hop, tracing_mode="symbolic")(x, y)

        hop_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is helion_kernel_wrapper_mutation
        ]
        self.assertEqual(len(hop_nodes), 1)
        node = hop_nodes[0]

        specs = node.kwargs["output_spec"]["leaf_specs"]
        tensor_spec = specs[0]

        self.assertTrue(
            any(isinstance(s, FxNode) for s in tensor_spec["shape"]),
            "Expected symbolic dimensions as FX Node references in shape",
        )
        self.assertIsInstance(specs[1]["scalar_value"], FxNode)
        self.assertEqual(specs[2]["scalar_value"], 42)

        hop_val = node.meta["val"]
        self.assertTrue(
            all(isinstance(s, torch.SymInt) for s in hop_val[0].shape),
        )


if __name__ == "__main__":
    unittest.main()
