"""Resident feature rows whose length is no power of two, and rows too wide
for a thread's registers.

The normalization backward kernels keep one accumulator of a row's length per
CTA (``weight.new_zeros(n)``).  A factory tensor of static dims pads them to
powers of two, and at a row length that is none the padded accumulators split
the feature axis into two reduction dims, which no resident schedule owns.
For the loop nest the resident family schedules (``serial_row_nest``), device
IR types the accumulators on the row's own dim, and threads that tile the row
run it unpadded: whole warps, of any count.

A resident row's second pass reads values of each feature that its first pass
computed, from registers.  Past the registers a thread has, they spill; with
``cute_reduction_reloads`` ``"gmem"`` the second pass computes them again
from the row, which it reads in the stage or loads once more.

The IR, the layouts, the refusals and the seeds are checked on CPU; the
``cuda`` tests run the kernels against eager autograd.
"""

from __future__ import annotations

import ast
from collections import Counter
import functools
import math
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics import cute_resident_reductions
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    CuteResidentReductionHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import _spills
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    _staged_rows,
)
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    _tiled_entries,
)
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    _tiled_threads,
)
from helion._compiler.cute.serial_row_nest import serial_row_nest
from helion._compiler.cute.target_facts import SM8X_STATIC_SMEM_LIMIT_BYTES
from helion._compiler.cute.unpadded_rows import resident_row_layout
from helion._compiler.factory_extents import _nest_function
from helion._compiler.factory_extents import _nest_method
from helion._compiler.tensor_utils import patch_tensor_factories
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import kernel_body
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_layer_norm_bwd = import_example("layer_norm").layer_norm_bwd.fn
_rms_norm_bwd = import_example("rms_norm").rms_norm_bwd.fn

# The shared memory an sm100 CTA can opt into, which the staged rows budget.
_SMEM_BYTES = 232448


def _two_row_loops(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The RMS norm backward nest with its row loop split in two."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            acc += (x_m * do_m * rsqrt[mb, :].to(torch.float32)).sum(0)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _language_call(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The RMS norm backward nest with a language call in its row loop."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = (
                rsqrt[mb, :].to(torch.float32)
                + hl.tile_index(mb).to(torch.float32)[:, None] * 0.0
            )
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _arange_call(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The nest with ``hl.arange``: a plain function of the language, where
    ``hl.tile_index`` is an API function."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32) + hl.arange(n)[None, :] * 0.0
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _unscaled(row: torch.Tensor) -> torch.Tensor:
    return row * 1.0


def _helper_call(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The nest with a helper function, whose body the host AST leaves out."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = _unscaled(rsqrt[mb, :].to(torch.float32))
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _matmul_operator(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The nest with a matrix product of its rows and its accumulator."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32) + (x_m @ acc[:, None]) * 0.0
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _torch_arange(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The nest with the index tensor of ``_arange_call`` spelled in torch."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            index = torch.arange(n, device=x.device)
            r_m = rsqrt[mb, :].to(torch.float32) + index[None, :] * 0.0
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _saved_method(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The matrix product of ``_matmul_operator`` as a method that the nest
    saved under a name: its call names no ``mm``."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            product = x_m.mm
            r_m = rsqrt[mb, :].to(torch.float32) + product(acc[:, None]) * 0.0
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _factories(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The RMS norm backward nest, its accumulator the sum of a zero tensor
    from every tensor factory that pads a static size.  The uninitialized
    ones give their shape to zeros: their values are not read."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        zero = x.new_zeros(n, dtype=torch.float32)
        acc = (
            zero
            + torch.zeros(n, device=x.device, dtype=torch.float32)
            + torch.ones(n, device=x.device, dtype=torch.float32) * zero
            + torch.full([n], 0.0, device=x.device, dtype=torch.float32)
            + torch.zeros_like(torch.empty(n, device=x.device, dtype=torch.float32))
            + x.new_ones(n, dtype=torch.float32) * zero
            + x.new_full([n], 0.0, dtype=torch.float32)
            + torch.zeros_like(x.new_empty(n, dtype=torch.float32))
            + hl.zeros([n], dtype=torch.float32)
            + hl.full([n], 0.0, dtype=torch.float32)
        )
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32)
            acc += (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb_cta.id, :] = acc
    return grad_x, partial.sum(0)


def _while_row_loop(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A padded accumulator over a ``while`` loop whose trip count the
    kernel reads from a tensor (a constant one is unrolled away)."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    for mb in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        steps = weight[0] * 0.0
        while steps < 1.0:
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32)
            acc = acc + (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
            steps = steps + 1.0
        partial[mb.id, :] = acc
    return grad_x, partial.sum(0)


def _sequence_row_loop(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A padded accumulator over a ``for`` loop of a Python tuple, which the
    kernel unrolls: a device loop to type propagation, and no row loop."""
    m_block = hl.register_block_size(x.size(0))
    grad_x = torch.empty_like(x)
    partial = x.new_empty(
        [(x.size(0) + m_block - 1) // m_block, *weight.shape], dtype=torch.float32
    )
    n = hl.specialize(weight.size(0))
    passes = (1,)
    for mb in hl.tile(x.size(0), block_size=m_block):
        acc = weight.new_zeros(n, dtype=torch.float32)
        for _ in passes:
            x_m = x[mb, :].to(torch.float32)
            do_m = grad_out[mb, :].to(torch.float32)
            r_m = rsqrt[mb, :].to(torch.float32)
            acc = acc + (x_m * do_m * r_m).sum(0)
            w_m = weight[None, :].to(torch.float32)
            grad_x[mb, :] = (
                w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
            ).to(x.dtype)
        partial[mb.id, :] = acc
    return grad_x, partial.sum(0)


def _one_loop(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rsqrt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A padded accumulator in a single loop over the rows."""
    grad_x = torch.empty_like(x)
    partial = x.new_empty([x.size(0), *weight.shape], dtype=torch.float32)
    n = hl.specialize(weight.size(0))
    for mb in hl.tile(x.size(0)):
        acc = weight.new_zeros(n, dtype=torch.float32)
        x_m = x[mb, :].to(torch.float32)
        do_m = grad_out[mb, :].to(torch.float32)
        r_m = rsqrt[mb, :].to(torch.float32)
        acc += (x_m * do_m * r_m).sum(0)
        w_m = weight[None, :].to(torch.float32)
        grad_x[mb, :] = (
            w_m * do_m * r_m - x_m * r_m**3 * (w_m * do_m * x_m).mean(-1)[:, None]
        ).to(x.dtype)
        partial[mb.id, :] = acc
    return grad_x, partial.sum(0)


# "layer_no_bias" is the layer norm kernel called without a bias: the branches
# of its constant ``compute_bias_grad`` are not part of the kernel.
_KERNELS: dict[str, Callable[..., object]] = {
    "layer": _layer_norm_bwd,
    "layer_no_bias": _layer_norm_bwd,
    "rms": _rms_norm_bwd,
    "two_row_loops": _two_row_loops,
    "language_call": _language_call,
    "arange_call": _arange_call,
    "torch_arange": _torch_arange,
    "helper_call": _helper_call,
    "matmul_operator": _matmul_operator,
    "saved_method": _saved_method,
    "factories": _factories,
    "while_row_loop": _while_row_loop,
    "sequence_row_loop": _sequence_row_loop,
    "one_loop": _one_loop,
}


def _kernel(kind: str) -> helion.Kernel:
    return helion.kernel(
        _KERNELS[kind],
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.TensorOperationInWrapper, exc.FastMathUnused],
    )


def _args(
    kind: str,
    rows: int,
    columns: int,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
) -> tuple[object, ...]:
    """Arguments of a kernel of ``_KERNELS``: random on ``device``, or
    uninitialized on the CPU, where a bind reads their shapes and dtypes."""
    if device is None:
        grad_out, x = (torch.empty(rows, columns, dtype=dtype) for _ in range(2))
        weight = torch.empty(columns, dtype=dtype)
        if kind in ("layer", "layer_no_bias"):
            bias = kind == "layer"
            return (grad_out, x, torch.empty(rows), torch.empty(rows), weight, bias)
        return (grad_out, x, weight, torch.empty(rows, 1))
    generator = torch.Generator().manual_seed(rows * 100003 + columns)

    def tensor(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    grad_out, x, weight = tensor(rows, columns), tensor(rows, columns), tensor(columns)
    precise = x.float()
    if kind in ("layer", "layer_no_bias"):
        mean = precise.mean(-1)
        rstd = torch.rsqrt(precise.var(-1, unbiased=False) + 1e-5)
        return (grad_out, x, mean, rstd, weight, kind == "layer")
    rsqrt = torch.rsqrt(precise.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (grad_out, x, weight, rsqrt)


@functools.cache
def _bind(
    kind: str, columns: int, dtype: torch.dtype = torch.float32, rows: int = 64
) -> BoundKernel:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES):
        return cpu_bind(_kernel(kind), _args(kind, rows, columns, dtype))


def _reduction_dims(bound: BoundKernel) -> list[int]:
    return sorted(
        int(block.numel) for block in bound.env.block_sizes if block.reduction
    )


def _layout(
    bound: BoundKernel,
    *,
    threads: int,
    vec: int,
    coarse: int = 32,
    **overrides: object,
) -> helion.Config:
    """``threads`` threads of ``vec``-wide feature vectors over the row, the
    row group staged one ahead (each sequence spelled by its block ids)."""
    assert bound.host_function is not None
    spec = bound.config_spec
    with bound.env:
        plan = CuteResidentReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None
    values = dict(spec.default_config().config) | {
        "block_sizes": [
            coarse if item.block_id == plan.coarse_block else 1
            for item in spec.block_sizes
        ],
        "num_threads": [
            threads if item.block_id == plan.reduction_block else 1
            for item in spec.num_threads
        ],
        "cute_vector_widths": [
            vec if item.block_id == plan.reduction_block else 1
            for item in spec.cute_vector_widths
        ],
        "cute_lane_layouts": ["strided" for _ in spec.cute_lane_layouts],
        "cute_reduction_reloads": ["register" for _ in spec.cute_reduction_reloads],
        "cute_reduction_schedule": "pipelined",
        "cute_reduction_group_rows": 1,
        "cute_cluster_n": 1,
    }
    return helion.Config.from_dict(values | overrides)


def _render(bound: BoundKernel, config: helion.Config) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES):
        return bound.to_code(config)


@pytest.mark.parametrize("kind", ["layer", "layer_no_bias", "rms"])
def test_the_nest_keeps_the_row_on_one_dim(kind: str) -> None:
    bound = _bind(kind, 2560)
    assert bound.host_function is not None
    assert serial_row_nest(bound.host_function)
    # The accumulators are typed on the row's dim instead of the 4096 their
    # factory padded them to: one reduction dim, which the resident plan owns.
    assert bound.env.factory_joined_extents == {2560}
    assert _reduction_dims(bound) == [2560]
    with bound.env:
        plan = CuteResidentReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None and plan.features == 2560


def test_a_power_of_two_row_has_nothing_to_join() -> None:
    bound = _bind("rms", 4096)
    assert bound.env.factory_joined_extents == set()
    assert _reduction_dims(bound) == [4096]


# One nest per reason the join is withheld: each reads another branch of
# ``serial_row_nest``.
@pytest.mark.parametrize(
    "kind",
    [
        "two_row_loops",
        "language_call",
        "arange_call",
        "torch_arange",
        "helper_call",
        "matmul_operator",
        "saved_method",
        "while_row_loop",
        "sequence_row_loop",
        "one_loop",
    ],
)
def test_other_nests_keep_the_padded_extent(kind: str) -> None:
    # A second row loop, a call of the language (an API function, a plain
    # one), a torch function outside the list, a helper, a matmul as an
    # operator and as a method saved under a name, a ``while`` loop for the
    # rows, a ``for`` loop over a Python tuple in their place, a loop without
    # a row loop: lowerings outside the resident family read the padded
    # literal, so the accumulators keep the dim of their own next to the
    # row's.
    bound = _bind(kind, 2560)
    assert bound.host_function is not None
    assert not serial_row_nest(bound.host_function)
    assert bound.env.factory_joined_extents == set()
    assert _reduction_dims(bound) == [2560, 4096]


def test_a_while_row_loop_renders_as_it_did() -> None:
    # The resident family plans no ``while`` loop, and the lowering that
    # runs one does not take the joined dim ("lane reduction under a guard
    # whose thread uniformity cannot be proven"): with its padded literal
    # the default config renders.
    bound = _bind("while_row_loop", 2560)
    assert "while " in _render(bound, bound.config_spec.default_config())


def test_the_functions_a_nest_may_call() -> None:
    # The loops and factories of the language, the listed torch functions
    # and Python's own; no other callable of the language, no helper, and no
    # torch function outside the list: a matrix product in any spelling, an
    # index tensor, a function of another torch namespace.
    for function in (
        hl.tile,
        hl.grid,
        hl.zeros,
        hl.full,
        torch.sum,
        torch.rsqrt,
        torch.zeros,
        len,
        math.sqrt,
    ):
        assert _nest_function(function), function
    for function in (
        hl.arange,
        hl.tile_index,
        hl.dot,
        torch.matmul,
        torch.mm,
        torch.bmm,
        torch.addmm,
        torch.baddbmm,
        torch.addbmm,
        torch.einsum,
        torch.arange,
        torch.nn.functional.linear,
        _unscaled,
    ):
        assert not _nest_function(function), function
    for method in ("sum", "mean", "to", "new_zeros", "size"):
        assert _nest_method(method), method
    for method in ("mm", "matmul", "bmm", "addmm", "baddbmm", "view", "index_select"):
        assert not _nest_method(method), method


def test_a_factory_with_a_memory_format_keeps_its_padded_literal() -> None:
    # The zeros twin of an uninitialized tensor takes no memory format, so a
    # tensor that asks for one is not joined: it keeps the padded literal
    # and the strides of its format.  A kernel cannot spell a memory format
    # (type propagation refuses the value), so the mode is called directly.
    bound = _bind("layer", 2560)
    assert bound.env.factory_joined_extents == {2560}
    with bound.env, patch_tensor_factories():
        formatted = torch.empty((1, 2560, 2, 2), memory_format=torch.channels_last)
    assert formatted.shape == (1, 4096, 2, 2)
    assert formatted.is_contiguous(memory_format=torch.channels_last)


def test_every_factory_takes_the_joined_dim() -> None:
    # Zeros, ones and full tensors are lowered on the row's dim.  An
    # uninitialized one is lowered from a literal size: it is created as
    # zeros of the dim instead (``patch_tensor_factories``).
    bound = _bind("factories", 2560)
    assert bound.host_function is not None
    assert serial_row_nest(bound.host_function)
    assert bound.env.factory_joined_extents == {2560}
    assert _reduction_dims(bound) == [2560]
    assert "4096" not in _render(bound, bound.config_spec.default_config())


@pytest.mark.parametrize(
    ("kind", "columns", "dtype", "padded"),
    [("layer", 2560, torch.float32, 4096), ("rms", 6144, torch.bfloat16, 8192)],
)
def test_the_default_config_renders_the_row_on_one_dim(
    kind: str, columns: int, dtype: torch.dtype, padded: int
) -> None:
    # The joined dim is every config's, not the resident schedules' alone.
    # The default config walks the row in masked lanes of its own length; on
    # two dims no lowering owned its reductions ("reduction marker is nested
    # in a different lane owner").
    bound = _bind(kind, columns, dtype)
    code = _render(bound, bound.config_spec.default_config())
    assert "_cute_resident_sums" not in code, code
    assert f"< {columns}" in code, code
    assert str(padded) not in code, code


@pytest.mark.parametrize(
    ("threads", "numel", "expected"),
    [
        # Whole warps that tile the row, of any count.
        (160, 2560, True),
        (128, 2560, True),
        (992, 15872, True),
        (256, 2560, True),
        # Warps that do not tile it, and threads that are no whole warps.
        (192, 2560, False),
        (48, 96, False),
        # At most one warp: a power of two, which one warp reduction sums.
        (32, 96, True),
        (16, 96, True),
        (24, 96, False),
        (0, 96, False),
        (None, 96, False),
    ],
)
def test_resident_row_layout(threads: object, numel: int, expected: bool) -> None:
    assert resident_row_layout(threads, numel) is expected


@pytest.mark.parametrize(
    ("threads", "vec", "schedule"),
    [(160, 4, "pipelined"), (320, 8, "resident"), (128, 4, "pipelined")],
)
def test_threads_that_tile_the_row_run_it_unpadded(
    threads: int, vec: int, schedule: str
) -> None:
    bound = _bind("layer", 2560)
    code = _render(
        bound,
        _layout(bound, threads=threads, vec=vec, cute_reduction_schedule=schedule),
    )
    assert f"block=({threads}, 1, 1)" in code, code
    assert f"_cute_resident_sums(resident_partials, {threads})" in code, code
    # Nothing is sized or masked by the padded extent.
    assert "4096" not in code, code


@pytest.mark.parametrize("columns", [2560, 2500])
def test_threads_that_do_not_tile_the_row_guard_their_last_vector(columns: int) -> None:
    # 256 threads in 4-wide vectors: two whole steps of 1024 features, and
    # one that only the first 128 (of 2560 features) or 113 (of 2500, which
    # no whole lanes of the threads cover) have.  No lane is masked.
    bound = _bind("layer", columns)
    code = _render(bound, _layout(bound, threads=256, vec=4))
    assert "block=(256, 1, 1)" in code, code
    assert "_cute_resident_sums(resident_partials, 256)" in code, code
    # Two chunks for every thread and the third under its guard, in each of
    # the feature loops: two sweeps, the state's first values and its store.
    assert code.count("in cutlass.range_constexpr(2, 3)") == 4, code
    assert len(re.findall(rf"if resident_base\w* < {columns}:", code)) == 4, code
    assert not re.search(r"\bmask_\d", code), code


def test_the_local_tree_needs_a_power_of_two_of_lanes() -> None:
    # The tree pairs complete subtrees of a thread's lanes: 16 lanes have
    # them, the 20 of 128 threads do not.
    bound = _bind("layer", 2560)
    tree = {"cute_reduction_local_tree": True}
    assert "resident_tree" in _render(bound, _layout(bound, threads=160, vec=4, **tree))
    with pytest.raises(exc.BackendUnsupported, match="resident reduction"):
        _render(bound, _layout(bound, threads=128, vec=4, **tree))


def test_a_staged_row_is_whole_copies() -> None:
    # 2564 float16 elements end in half a 16-byte copy, which would stage
    # past the row into the next slot: the row moves in 8-byte copies.  The
    # slots start at a multiple of 16 bytes all the same.
    bound = _bind("layer", 2564, torch.float16)
    code = _render(bound, _layout(bound, threads=4, vec=1))
    copies = re.findall(r"_cute_resident_copy_async\((\w+), .*, (\d+)\)", code)
    # (one element of the row's own mean and scale)
    assert {(tensor in ("mean", "rstd"), width) for tensor, width in copies} == {
        (False, "4"),
        (True, "1"),
    }, code
    assert f"cute.make_layout({2 * 2568})" in code, code


def test_tiled_threads_are_the_whole_warps_nearest_256_and_512() -> None:
    assert _tiled_threads(7680) == [256, 512]
    assert _tiled_threads(15872) == [256, 512]
    # 384 = 12 warps: 192 threads tile it, 256 do not, and 384 have one value each.
    assert _tiled_threads(384) == [192]
    # 3360 = 105 warps, whose divisors give 224 and 480 threads.
    assert _tiled_threads(3360) == [224, 480]
    # One count is the nearest to both; no whole warps tile 1000 features.
    assert _tiled_threads(96) == [32]
    assert _tiled_threads(1000) == []


def test_tiled_entries_follow_the_rows_the_stage_holds() -> None:
    staged, unstaged = "pipelined", "resident"
    # Eleven rows of 2560 fp32 features in two tensors fit the shared
    # memory: a group of four and the four fetched ahead lead.  The widest
    # of 4-, 2- and 1-wide vectors tiles a thread's 10 and 5 features.
    assert _tiled_entries(2560, 11) == [
        (32, 256, 2, 4, staged),
        (32, 256, 2, 1, staged),
        (32, 256, 2, 1, unstaged),
        (32, 512, 1, 1, staged),
        (32, 512, 1, 1, unstaged),
    ]
    # Four rows: a group of two.  Three: single rows.
    assert _tiled_entries(6144, 4)[:2] == [
        (32, 256, 4, 2, staged),
        (32, 256, 4, 1, staged),
    ]
    assert _tiled_entries(7680, 3) == [
        (32, 256, 2, 1, staged),
        (32, 256, 2, 1, unstaged),
        (32, 512, 1, 1, staged),
        (32, 512, 1, 1, unstaged),
    ]
    # One row: nothing is fetched ahead, and no count is seeded staged.
    assert _tiled_entries(15872, 1) == [
        (32, 256, 2, 1, unstaged),
        (32, 512, 1, 1, unstaged),
    ]
    # An unknown stage keeps both schedules and no group.
    assert _tiled_entries(7680, None) == _tiled_entries(7680, 3)
    # The lattice's power-of-two thread counts tile a power of two.
    assert _tiled_entries(4096, 7) == []
    assert _tiled_entries(1000, None) == []


@pytest.mark.parametrize(
    ("columns", "dtype", "rows"),
    [
        (2560, torch.float32, 11),
        (14336, torch.float32, 2),
        (15872, torch.float32, 1),
        (15872, torch.bfloat16, 3),
    ],
)
def test_staged_rows_count_the_tensors_loaded_by_row(
    columns: int, dtype: torch.dtype, rows: int
) -> None:
    # The gradient and the input are loaded by row; the weight and the
    # per-row statistics hold no row of features.
    bound = _bind("layer", columns, dtype)
    assert bound.host_function is not None
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES), bound.env:
        assert _staged_rows(bound.env, bound.host_function.device_ir, columns) == rows


def test_a_target_below_sm90_seeds_the_stage_its_static_shared_memory_holds() -> None:
    # Below sm_90 the per-block check holds a stage to the 48 KiB of static
    # shared memory that libNVVM compiles, whatever a block opts in to
    # (166912 bytes on an A100): two rows of 2560 fp32 features, where an
    # sm100 CTA stages eleven.  The primary seed is then the one-row stage,
    # and it renders.
    capability = (8, 0)
    with cpu_render_target(
        capability=capability,
        smem_capacity_bytes=166912,
        reduction_smem_budget_bytes=166912,
    ):
        bound = cpu_bind(
            _kernel("layer"),
            _args("layer", 4096, 2560, torch.float32),
            capability=capability,
        )
        assert bound.host_function is not None
        with bound.env:
            assert _staged_rows(bound.env, bound.host_function.device_ir, 2560) == 2
        assert _seeds(bound)[0] == (256, "pipelined", 1, False)
        primary = next(
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_reduction_schedule") == "pipelined"
        )
        assert "_cute_resident_copy_async" in bound.to_code(primary)


def _seeds(bound: BoundKernel) -> list[tuple[int, str, int, bool]]:
    """(feature threads, schedule, row group, local tree) of each resident
    seed."""
    assert bound.host_function is not None
    spec = bound.config_spec
    with bound.env:
        plan = CuteResidentReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None
    result = []
    for seed in spec.compiler_seed_configs:
        values = seed.config
        if values.get("cute_reduction_schedule") not in ("pipelined", "resident"):
            continue
        (threads,) = (
            count
            for item, count in zip(spec.num_threads, values["num_threads"], strict=True)
            if item.block_id == plan.reduction_block
        )
        result.append(
            (
                threads,
                str(values["cute_reduction_schedule"]),
                int(values["cute_reduction_group_rows"]),
                bool(values.get("cute_reduction_local_tree", False)),
            )
        )
    return result


def test_a_row_no_power_of_two_seeds_the_thread_counts_that_tile_it() -> None:
    seeds = _seeds(_bind("layer", 2560))
    # The primary seed: 256 threads, the four-row group its stage holds.
    assert seeds[0] == (256, "pipelined", 4, False)
    for threads in (256, 512):
        for schedule in ("pipelined", "resident"):
            assert (threads, schedule, 1, False) in seeds
    # The lattice's 128 threads stay.  They carry 20 features each, the
    # seeded counts 10 and 5: no local tree pairs them.  The 8-wide entries'
    # 320 threads carry one vector each, a complete tree.
    assert (128, "pipelined", 1, False) in seeds
    assert not any(
        tree for threads, *_rest, tree in seeds if threads in (128, 256, 512)
    )
    assert (320, "pipelined", 4, True) in seeds


def test_an_occupancy_twin_stages_the_rows_its_cta_runs() -> None:
    # 256 rows on 148 SMs: the coarse tile that fills them is two rows a
    # CTA, so the twin of the primary seed's four-row group stages two.
    bound = _bind("layer", 2560, rows=256)
    assert bound.host_function is not None
    spec = bound.config_spec
    with bound.env:
        plan = CuteResidentReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None
    staged = set()
    for seed in spec.compiler_seed_configs:
        values = seed.config
        if values.get("cute_reduction_schedule") != "pipelined":
            continue
        (coarse,) = (
            size
            for item, size in zip(spec.block_sizes, values["block_sizes"], strict=True)
            if item.block_id == plan.coarse_block
        )
        (threads,) = (
            count
            for item, count in zip(spec.num_threads, values["num_threads"], strict=True)
            if item.block_id == plan.reduction_block
        )
        staged.add((coarse, threads, int(values["cute_reduction_group_rows"])))
    assert (32, 256, 4) in staged
    assert (2, 256, 2) in staged
    assert not any(group > coarse for coarse, _threads, group in staged)


def test_a_row_past_the_stage_leads_with_an_unstaged_seed() -> None:
    # Two staged rows of 15872 fp32 features exceed the shared memory: the
    # primary seed is unstaged, and its staged twin stages one of the two inputs.
    bound = _bind("layer", 15872, rows=4096)
    assert _seeds(bound)[0] == (256, "resident", 1, False)
    primary = bound.config_spec.compiler_seed_configs[0]
    code = _render(bound, primary)
    assert "_cute_resident_sums(resident_partials, 256)" in code, code
    staged = helion.Config.from_dict(
        dict(primary.config) | {"cute_reduction_schedule": "pipelined"}
    )
    copied = re.compile(r"_cute_resident_copy_async\((x|grad_out),")
    assert set(copied.findall(_render(bound, staged))) == {"x"}
    # With the shared memory doubled (the plan's budget and the per-block
    # maximum) it stages both.
    with cpu_render_target(
        smem_capacity_bytes=2 * _SMEM_BYTES,
        reduction_smem_budget_bytes=2 * _SMEM_BYTES,
    ):
        assert set(copied.findall(bound.to_code(staged))) == {"grad_out", "x"}


def _reloads(bound: BoundKernel, mode: str) -> list[str]:
    """``cute_reduction_reloads`` with ``mode`` for the row's reduction."""
    assert bound.host_function is not None
    with bound.env:
        plan = CuteResidentReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None
    return [
        mode if item.block_id == plan.reduction_block else "register"
        for item in bound.config_spec.cute_reduction_reloads
    ]


def _feature_registers(code: str) -> list[int]:
    """The lengths of the register fragments that hold, for each feature of a
    thread, a value of the row's first pass for its second."""
    return [
        int(length)
        for length in re.findall(
            r"resident_value(?:_\d+)? = cute\.make_rmem_tensor\((\d+),",
            kernel_body(code),
        )
    ]


def _vector_loads(code: str) -> Counter[str]:
    """How many of the kernel's statements load a vector of each tensor."""
    return Counter(re.findall(r"_cute_resident_load_vector\((\w+),", kernel_body(code)))


@pytest.mark.parametrize(
    ("kind", "columns", "threads", "vec", "schedule", "held", "reloading"),
    [
        # A staged row: the second pass reads the row's two tensors in the
        # stage again.  Nothing more is copied or loaded from global memory.
        (
            "layer",
            12800,
            256,
            2,
            "pipelined",
            {"weight": 1, "resident_shared": 1, "resident_shared_1": 1},
            {"weight": 1, "resident_shared": 2, "resident_shared_1": 2},
        ),
        # An unstaged row: the second pass loads the row once more.
        (
            "rms",
            32768,
            1024,
            4,
            "resident",
            {"x": 1, "grad_out": 1, "weight": 1},
            {"x": 2, "grad_out": 2, "weight": 2},
        ),
    ],
)
def test_a_reloading_row_holds_no_feature_values_in_registers(
    kind: str,
    columns: int,
    threads: int,
    vec: int,
    schedule: str,
    held: dict[str, int],
    reloading: dict[str, int],
) -> None:
    bound = _bind(kind, columns, rows=2048)
    register, gmem = (
        _render(
            bound,
            _layout(
                bound,
                threads=threads,
                vec=vec,
                cute_reduction_schedule=schedule,
                cute_reduction_reloads=_reloads(bound, mode),
            ),
        )
        for mode in ("register", "gmem")
    )
    # Two values for each of a thread's features wait for the row's sums.
    assert _feature_registers(register) == [columns // threads] * 2
    assert _feature_registers(gmem) == []
    assert _vector_loads(register) == held
    assert _vector_loads(gmem) == reloading
    copies = "_cute_resident_copy_async("
    assert register.count(copies) == gmem.count(copies)


def test_a_deferred_row_keeps_its_registers() -> None:
    # The deferred row schedule retires a slot without a barrier after the
    # second pass, so the pass may not read the stage: "gmem" changes nothing.
    # The serial schedule keeps the barrier, and its rows reload.
    bound = _bind("layer", 2560)

    def render(row_schedule: str, mode: str) -> str:
        return _render(
            bound,
            _layout(
                bound,
                threads=160,
                vec=4,
                cute_reduction_row_schedule=row_schedule,
                cute_reduction_reloads=_reloads(bound, mode),
            ),
        )

    assert render("serial_deferred", "gmem") == render("serial_deferred", "register")
    assert _feature_registers(render("serial", "register")) == [16, 16]
    assert _feature_registers(render("serial", "gmem")) == []


def test_registers_spill_past_a_thread_s_share_of_the_file() -> None:
    # A thread addresses 255 registers: five values for each of its 50
    # features, beside the 20 of its own, do not fit.
    assert not _spills(10752, 256, 5)
    assert _spills(12800, 256, 5)
    # 1024 threads share the 65536 of an SM's file, 64 each: three values
    # for each of 16 features fit 256 threads and not 1024.
    assert not _spills(16384, 256, 3)
    assert _spills(16384, 1024, 3)


def _family_seeds(bound: BoundKernel, *, reloads: bool = True) -> list[helion.Config]:
    """The seeds of the resident family's own list; without ``reloads``, as
    a kernel whose loads and stores are unknown is seeded."""
    assert bound.host_function is not None
    feature_values = (
        cute_resident_reductions._feature_values
        if reloads
        else lambda device_ir, features: None
    )
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM_BYTES),
        bound.env,
        patch.object(cute_resident_reductions, "_feature_values", feature_values),
    ):
        seeds = CuteResidentReductionHeuristic._seed_configs(
            bound.env, bound.host_function.device_ir, with_vector_rows=True
        )
    assert seeds is not None
    return seeds


def _reloading(bound: BoundKernel) -> list[tuple[int, int, int, int, str]]:
    """(coarse tile, feature threads, feature vector, row group, schedule) of
    each seed of the family's list whose row reloads."""
    assert bound.host_function is not None
    spec = bound.config_spec
    with bound.env:
        plan = CuteResidentReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None

    def entry(seed: helion.Config, key: str, block: int) -> object:
        (value,) = (
            value
            for item, value in zip(getattr(spec, key), seed.config[key], strict=True)
            if item.block_id == block
        )
        return value

    return [
        (
            int(entry(seed, "block_sizes", plan.coarse_block)),
            int(entry(seed, "num_threads", plan.reduction_block)),
            int(entry(seed, "cute_vector_widths", plan.reduction_block)),
            int(seed.config["cute_reduction_group_rows"]),
            str(seed.config["cute_reduction_schedule"]),
        )
        for seed in _family_seeds(bound)
        if entry(seed, "cute_reduction_reloads", plan.reduction_block) == "gmem"
    ]


def test_rows_past_the_registers_seed_a_reloading_twin() -> None:
    staged, unstaged = "pipelined", "resident"
    # 12800 fp32 features of layer_norm_bwd: 50, 25 and 100 a thread, five
    # values each.  The staged seeds reload in their layout, and the unstaged
    # ones over the most warps that tile the row in 16-byte vectors.
    assert _reloading(_bind("layer", 12800, rows=4096)) == [
        (32, 256, 2, 1, staged),
        (32, 800, 4, 1, unstaged),
        (32, 512, 1, 1, staged),
        (32, 128, 4, 1, staged),
    ]
    # 32768 features of rms_norm_bwd pass the stage: unstaged only, at the
    # lattice's coarse tile and at the one that fills the SMs.
    assert _reloading(_bind("rms", 32768, rows=2048)) == [
        (32, 1024, 4, 1, unstaged),
        (16, 1024, 4, 1, unstaged),
    ]
    # The rule is a twin for each seed whose row passes its threads'
    # registers, so the widths above are no thresholds.  The lattice's
    # 128-thread staged entry passes them from 60 features a thread of
    # rms_norm_bwd (an estimated four values each) and from 48 of
    # layer_norm_bwd (five),
    # and a row that only 32 threads tile (3104 = 32 x 97) does in both of
    # its staged entries, with no unstaged twin: no more warps tile it.
    assert _reloading(_bind("rms", 7680, rows=2048)) == [
        (32, 128, 4, 1, staged),
        (16, 128, 4, 1, staged),
    ]
    assert _reloading(_bind("layer", 10752, rows=4096)) == [(32, 128, 4, 1, staged)]
    assert _reloading(_bind("layer", 6144, rows=4096)) == [(32, 128, 4, 1, staged)]
    assert _reloading(_bind("layer", 3104, rows=4096)) == [
        (32, 32, 1, 4, staged),
        (32, 32, 1, 1, staged),
    ]
    # A row that its threads' registers hold seeds none.
    assert _reloading(_bind("layer", 2560)) == []
    assert _reloading(_bind("layer", 5120, rows=4096)) == []
    assert _reloading(_bind("rms", 4096, rows=2048)) == []
    assert _reloading(_bind("rms", 6144, rows=2048)) == []


@pytest.mark.parametrize(("kind", "columns"), [("layer", 12800), ("rms", 32768)])
def test_the_reloading_twins_follow_the_other_seeds(kind: str, columns: int) -> None:
    bound = _bind(kind, columns, rows=4096)
    old, new = _family_seeds(bound, reloads=False), _family_seeds(bound)
    # The seeds of before keep their rank, and none of them reloads.  (The same
    # estimate tells which of them has registers for a weight of the block.)
    once = "cute_reduction_repeated_loads"
    for before, after in zip(old, new, strict=False):
        assert before.config.keys() - {once} == after.config.keys() - {once}
        assert all(
            before.config[key] == after.config[key]
            for key in before.config
            if key != once
        )
    reloads = [seed.config["cute_reduction_reloads"] for seed in new]
    assert all("gmem" not in modes for modes in reloads[: len(old)])
    assert reloads[len(old) :]
    assert all("gmem" in modes for modes in reloads[len(old) :])


@pytest.mark.parametrize(("columns", "once"), [(4096, True), (32768, False)])
def test_a_seed_holds_the_weight_only_in_registers_that_a_thread_has(
    columns: int, once: bool
) -> None:
    # 4096 features over 256 threads: 16 values of each tensor.  32768 of them:
    # 128, of which three already fill the registers.
    held = [
        seed.config.get("cute_reduction_repeated_loads")
        for seed in _family_seeds(_bind("rms", columns, rows=4096))
        if seed.config["cute_reduction_reloads"] == ["register"]
        and max(seed.config["num_threads"]) == 256
    ]
    assert held and all((mode == "block") is once for mode in held)


def _reference(kind: str, args: tuple[object, ...]) -> tuple[torch.Tensor, ...]:
    """The gradients by eager autograd, in fp32 like the kernels' arithmetic."""
    layer = kind in ("layer", "layer_no_bias")
    if layer:
        grad_out, x, _mean, _rstd, weight, _bias = args
    else:
        grad_out, x, weight, _rsqrt = args
    assert isinstance(grad_out, torch.Tensor) and isinstance(x, torch.Tensor)
    assert isinstance(weight, torch.Tensor)
    # Copies: the arguments are shared by the configs of a kernel
    # (``_cuda_case``), and a gradient accumulates in its leaf.
    x = x.detach().float().clone().requires_grad_(True)
    weight = weight.detach().float().clone().requires_grad_(True)
    if layer:
        bias = torch.zeros_like(weight).requires_grad_(True) if _bias else None
        out = torch.nn.functional.layer_norm(x, [x.size(1)], weight, bias, 1e-5)
        out.backward(grad_out.float())
        assert x.grad is not None and weight.grad is not None
        if bias is None:
            return x.grad, weight.grad
        assert bias.grad is not None
        return x.grad, weight.grad, bias.grad
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight
    out.backward(grad_out.float())
    assert x.grad is not None and weight.grad is not None
    return x.grad, weight.grad


@functools.cache
def _cuda_case(
    kind: str, columns: int, dtype: torch.dtype
) -> tuple[tuple[object, ...], BoundKernel]:
    """Random arguments on the device and the kernel bound to them, shared
    by the configs of one kernel.  37 rows in coarse tiles of 8: the last
    CTA's tile is partial."""
    args = _args(kind, 37, columns, dtype, DEVICE)
    return args, _kernel(kind)._bind_isolated(args)


def _assert_gradients(
    kind: str,
    dtype: torch.dtype,
    bound: BoundKernel,
    config: helion.Config,
    args: tuple[object, ...],
) -> None:
    # Without a bias the layer norm kernel returns None for its gradient.
    outputs = [
        output for output in bound.compile_config(config)(*args) if output is not None
    ]
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    for actual, expected in zip(outputs, _reference(kind, args), strict=True):
        error = (actual.float() - expected).norm() / expected.norm()
        assert float(error) < tolerance, (kind, config, float(error))


# The layouts the device runs.  Each staged row's two slots fit the static
# shared memory that libNVVM compiles below sm_90 (48 KiB), the least of the
# targets: ``test_a_device_case_fits_the_smallest_static_shared_memory``.
_CUDA_CASES = [
    # Five warps over 16 lanes each, staged; ten warps of one vector,
    # unstaged; the serial row schedule's sums on their own scratch slots.
    ("layer", 2560, torch.float32, 160, 4, {}),
    ("layer", 2560, torch.float32, 320, 8, {"cute_reduction_schedule": "resident"}),
    ("layer", 2560, torch.float32, 160, 4, {"cute_reduction_row_schedule": "serial"}),
    # Eleven warps of 16-bit rows; one warp over three lanes a thread.
    ("rms", 5632, torch.bfloat16, 352, 8, {}),
    ("rms", 96, torch.float32, 32, 1, {}),
    # Four warps of 5 lanes a thread, in a four-row group.
    ("layer", 640, torch.float32, 128, 1, {"cute_reduction_group_rows": 4}),
    # An accumulator of every tensor factory.
    ("factories", 2560, torch.float32, 160, 4, {}),
    # The layer norm kernel without a bias: one accumulator.
    ("layer_no_bias", 2560, torch.float32, 160, 4, {}),
]
_CUDA_CASE_NAMES = ("kind", "columns", "dtype", "threads", "vec", "overrides")


def _static_smem_bytes(code: str) -> int:
    """The shared memory that the kernel of rendered module ``code``
    allocates statically."""
    element_bytes = {"Float32": 4, "BFloat16": 2, "Float16": 2}
    total = 0
    for node in ast.walk(ast.parse(code)):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "cute.arch.alloc_smem"
        ):
            dtype, count = node.args[:2]
            assert isinstance(dtype, ast.Attribute)
            assert isinstance(count, ast.Constant)
            total += element_bytes[dtype.attr] * count.value
    return total


@pytest.mark.parametrize(_CUDA_CASE_NAMES, _CUDA_CASES)
def test_a_device_case_fits_the_smallest_static_shared_memory(
    kind: str,
    columns: int,
    dtype: torch.dtype,
    threads: int,
    vec: int,
    overrides: dict[str, object],
) -> None:
    bound = _bind(kind, columns, dtype, rows=37)
    config = _layout(bound, threads=threads, vec=vec, coarse=8, **overrides)
    staged = config.config["cute_reduction_schedule"] == "pipelined"
    allocated = _static_smem_bytes(_render(bound, config))
    assert (allocated > 0) is staged
    assert allocated <= SM8X_STATIC_SMEM_LIMIT_BYTES


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(_CUDA_CASE_NAMES, _CUDA_CASES)
def test_cuda_gradients_match_eager_autograd(
    kind: str,
    columns: int,
    dtype: torch.dtype,
    threads: int,
    vec: int,
    overrides: dict[str, object],
) -> None:
    args, bound = _cuda_case(kind, columns, dtype)
    config = _layout(bound, threads=threads, vec=vec, coarse=8, **overrides)
    assert f"block=({threads}, 1, 1)" in bound.to_code(config)
    _assert_gradients(kind, dtype, bound, config, args)


# Reloading rows on the device: the stage read twice, of a row whose slots
# fit the smallest static shared memory as the cases above do; the row
# loaded twice, by 25 warps and by 32.
_CUDA_RELOAD_CASES = [
    ("layer", 2048, 256, 4, "pipelined"),
    ("layer", 12800, 800, 4, "resident"),
    ("rms", 32768, 1024, 4, "resident"),
]
_CUDA_RELOAD_CASE_NAMES = ("kind", "columns", "threads", "vec", "schedule")


def _reloading_layout(
    bound: BoundKernel, threads: int, vec: int, schedule: str
) -> helion.Config:
    return _layout(
        bound,
        threads=threads,
        vec=vec,
        coarse=8,
        cute_reduction_schedule=schedule,
        cute_reduction_reloads=_reloads(bound, "gmem"),
    )


@pytest.mark.parametrize(_CUDA_RELOAD_CASE_NAMES, _CUDA_RELOAD_CASES)
def test_a_reloading_device_case_fits_the_smallest_static_shared_memory(
    kind: str, columns: int, threads: int, vec: int, schedule: str
) -> None:
    bound = _bind(kind, columns, rows=37)
    config = _reloading_layout(bound, threads, vec, schedule)
    allocated = _static_smem_bytes(_render(bound, config))
    assert (allocated > 0) is (schedule == "pipelined")
    assert allocated <= SM8X_STATIC_SMEM_LIMIT_BYTES


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(_CUDA_RELOAD_CASE_NAMES, _CUDA_RELOAD_CASES)
def test_cuda_reloading_rows_match_eager_autograd(
    kind: str, columns: int, threads: int, vec: int, schedule: str
) -> None:
    args, bound = _cuda_case(kind, columns, torch.float32)
    config = _reloading_layout(bound, threads, vec, schedule)
    assert _feature_registers(bound.to_code(config)) == []
    _assert_gradients(kind, torch.float32, bound, config, args)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("kind", ["layer", "factories"])
def test_cuda_default_config_matches_eager_autograd(kind: str) -> None:
    # The default config runs the joined row too, in one warp's masked lanes.
    args, bound = _cuda_case(kind, 2560, torch.float32)
    config = bound.config_spec.default_config()
    assert "_cute_resident_sums" not in bound.to_code(config)
    _assert_gradients(kind, torch.float32, bound, config, args)
