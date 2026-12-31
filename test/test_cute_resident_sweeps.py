"""Resident rows whose reductions depend on each other.

``test_cute_resident_reductions.py`` covers the rows of the LayerNorm and
RMSNorm examples: one sweep that adds the row's sums, one that stores the
row.  The kernels here are the split-row form of a LayerNorm backward that
centers the gradient itself: the second sum of a row reads the first one, the
row stores three tensors, and the partials of a split go into the halves of
one tensor.  Each row then takes three sweeps over its features
(``resident_reductions._row_sweeps``).

The second half runs them on a GPU against eager, over row lengths that the
threads divide and that they do not.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import itertools
import operator
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    _any_length_entries,
)
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    _staged_rows,
)
from helion._compiler.cute.resident_reduction_runtime import _copy_elements
from helion._compiler.cute.resident_reduction_runtime import _cute_resident_copy_async
from helion._compiler.cute.resident_reduction_runtime import _elements_as
from helion._compiler.cute.resident_reductions import ResidentPassContext
from helion._compiler.cute.resident_reductions import ResidentReductionLayout
from helion._compiler.cute.resident_reductions import ResidentReductionOptions
from helion._compiler.cute.resident_reductions import _dtype
from helion._compiler.cute.resident_reductions import _known_region
from helion._compiler.cute.resident_reductions import _stores_apart
from helion._compiler.cute.resident_reductions import _vector_accesses
from helion._compiler.cute.resident_reductions import _window_access
from helion._compiler.cute.resident_reductions import feature_index_expression
from helion._compiler.cute.resident_reductions import materialize_resident_reductions
from helion._compiler.cute.resident_windows import FeatureWindow
from helion._compiler.cute.resident_windows import feature_window
from helion._compiler.cute.scalar_integer import _integer_expression
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_resident_reductions import staged_tensors
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Mapping

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_SPLITS, _ROWS = 3, 5
# The shared memory that the reductions of the modelled B200 may take.
_SMEM = 232448
# The elements of a run of the padded rows, and those of it that a row reads.
_RUN, _KEPT = 64, 62


def _centered_rows(
    grad: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """The backward of ``weight * x * scale`` behind a mean subtraction."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(grad)
    centered_out = torch.empty_like(x)
    dots = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partials = torch.empty([2, splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        weight_sum = hl.zeros([tile_s, hidden], dtype=torch.float32)
        bias_sum = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            g = grad[tile_s, tile_r, :].to(torch.float32)
            x_hat = x[tile_s, tile_r, :] * scale[tile_s, tile_r][:, :, None]
            weighted = g * weight[None, None, :]
            mean = torch.sum(weighted, dim=-1, keepdim=True) / hidden
            centered = weighted - mean
            dot = torch.sum(centered * x_hat, dim=-1) / hidden
            out[tile_s, tile_r, :] = (centered - x_hat * dot[:, :, None]).to(out.dtype)
            centered_out[tile_s, tile_r, :] = centered
            dots[tile_s, tile_r] = dot
            weight_sum = weight_sum + torch.sum(g * x_hat, dim=1)
            bias_sum = bias_sum + torch.sum(centered, dim=1)
        partials[0, tile_s, :] = weight_sum
        partials[1, tile_s, :] = bias_sum
    return out, centered_out, dots, partials


def _padded_rows(
    x: torch.Tensor, flat: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``flat`` in runs of 64 elements, of which the row reads 62."""
    splits, rows, hidden = x.shape
    pitch = 64 * ((hidden + 61) // 62)
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            column = hl.arange(hidden)
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            values = flat[64 * (column // 62) + column % 62 + pitch * row].to(
                torch.float32
            )
            product = values * x[tile_s, tile_r, :]
            total = torch.sum(product * weight[None, None, :], dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = values - total
            acc = acc + torch.sum(product, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _permuted_rows(
    x: torch.Tensor, flat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Five chunks of each row, stored chunk first instead of row first."""
    splits, rows, hidden = x.shape
    chunk = hidden // 5
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            r = hl.arange(hidden)
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            at = (r // chunk) * (splits * rows * chunk) + row * chunk + r % chunk
            values = flat[at].float()
            product = values * x[tile_s, tile_r, :]
            total = torch.sum(product, dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = values - total
            acc = acc + torch.sum(product, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _reversed_rows(
    x: torch.Tensor, flat: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows and runs of ``_padded_rows`` from the end of ``flat``, whose
    first element is the last row's last one."""
    splits, rows, hidden = x.shape
    pitch = 64 * ((hidden + 61) // 62) + 2
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            column = hl.arange(hidden)
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            values = flat[
                flat.size(0) - 1 - (64 * (column // 62) + column % 62) - pitch * row
            ].to(torch.float32)
            product = values * x[tile_s, tile_r, :]
            total = torch.sum(product * weight[None, None, :], dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = values - total
            acc = acc + torch.sum(product, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _looked_up_rows(
    x: torch.Tensor, table: torch.Tensor, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``table`` that a loaded index names, from the end when it is
    negative."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            index = ids[tile_s, tile_r]
            index = torch.where(index < 0, index + table.size(0), index)
            row = x[tile_s, tile_r, :] + table[index, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _bounded_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The row's sum reads the magnitudes of its features."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            size = torch.sum(row / (1.0 + torch.abs(row)), dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = row - size
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _activated_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The partials add a value that a sum of the row scales, so no order of the
    loops but the staged one is right.  Each function is a call whose dtype the
    resident pass has to know, and that it has to know as pure
    (``scalar_recipe.PURE_HELPERS``)."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            size = torch.copysign(torch.hypot(row, 2.0 * row), row) + torch.abs(row)
            size = size + torch.nn.functional.gelu(row)
            size = size + torch.nn.functional.softplus(torch.fmax(row, 0.5 * row))
            size = size + torch.nn.functional.elu(row) + torch.erfc(row)
            total = torch.sum(size, dim=-1, keepdim=True) / hidden
            out[tile_s, tile_r, :] = size * total
            acc = acc + torch.sum(size * total, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _composed_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each step reads the one before it more than once: written out, the last
    value is too large for a proof to expand.  No address depends on it."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            value = x[tile_s, tile_r, :]
            value = torch.logaddexp(torch.maximum(value, -value), 0.5 * value)
            value = torch.logaddexp(torch.maximum(value, 1.0 - value), 0.5 * value)
            value = torch.nn.functional.silu(value) - torch.tanh(value)
            total = torch.sum(value, dim=-1, keepdim=True) / hidden
            out[tile_s, tile_r, :] = value * total
            acc = acc + torch.sum(value * total, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _dropped_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every third row of all splits is stored as it is: a condition on the
    row's index, which the sweep behind the row's sum reads."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            values = x[tile_s, tile_r, :]
            total = torch.sum(values, dim=-1, keepdim=True)
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            out[tile_s, tile_r, :] = torch.where(row % 3 == 0, values, values - total)
            acc = acc + torch.sum(values, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _scaled_splits(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows of a split share its scale."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :] * scale[tile_s, None, None]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _last_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every row of a split stores to the same elements: the last one stays."""
    splits, rows, hidden = x.shape
    last = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = torch.sum(x[tile_s, tile_r, :], dim=1)
            last[tile_s, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + row
        partial[tile_s, :] = acc
    return last, partial


def _row_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sum a cast and its square across the row while adding up the rows."""
    splits, rows, hidden = x.shape
    sums = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    squares = torch.empty_like(sums)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :].float()
            sums[tile_s, tile_r] = torch.sum(row, dim=-1)
            squares[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return sums, squares, partial


def _spread_sums(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The row's second sum adds the first one, once for each feature, and its
    third one a value computed from it."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            first = torch.sum(row, dim=-1, keepdim=True)
            second = torch.sum(first.expand_as(row), dim=-1, keepdim=True)
            third = torch.sum((second * 0.5).expand_as(row), dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = row - third / (hidden * hidden)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _masked_rows(
    x: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The store reads a mask of the features behind the row's sum."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            own = scale[tile_s, tile_r][:, :, None].to(torch.float32)
            row = x[tile_s, tile_r, :] * own
            total = torch.sum(row, dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = torch.where(
                mask[tile_s, tile_r, :], row - total, 0.0
            )
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _multiplied_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two rows of one length, of any types and starts."""
    splits, rows, hidden = x.shape
    out = torch.empty([splits, rows, hidden], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            other = y[tile_s, tile_r, :].to(torch.float32)
            row = x[tile_s, tile_r, :].to(torch.float32) * other
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _late_carry(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The row's store reads the partials of the rows so far beside the row's
    sum: a sweep behind the one that updates them."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            acc = acc + torch.sum(row, dim=1)
            out[tile_s, tile_r, :] = (
                row - torch.sum(row, dim=-1, keepdim=True) + acc[:, None, :]
            )
        partial[tile_s, :] = acc
    return out, partial


def _short_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of bf16 rows and columns, neither of which reads the other."""
    splits, rows, hidden = x.shape
    sums = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :].to(torch.float32)
            sums[tile_s, tile_r] = torch.sum(row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return sums, partial


_KERNELS = {
    fn.__name__: helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    for fn in (
        _centered_rows,
        _padded_rows,
        _permuted_rows,
        _reversed_rows,
        _looked_up_rows,
        _last_rows,
        _bounded_rows,
        _activated_rows,
        _composed_rows,
        _dropped_rows,
        _scaled_splits,
        _row_moments,
        _spread_sums,
        _masked_rows,
        _multiplied_rows,
        _late_carry,
        _short_rows,
    )
}


def _integer(term: ast.expr, names: set[str], dtypes: Mapping[str, str]) -> bool:
    return _integer_expression(term, "", names, integer_tensors=dtypes.keys())


def _args(
    name: str, hidden: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(hidden)

    def rand(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(dtype).to(device)

    shape = (_SPLITS, _ROWS, hidden)
    if name == "_short_rows":
        return (rand(*shape, dtype=torch.bfloat16),)
    if name == "_row_moments":
        x = rand(_SPLITS, _ROWS, hidden + 4, dtype=torch.bfloat16)
        x[..., hidden:] = float("inf")
        x[0, 0] = -0.0
        return (x[..., :hidden],)
    if name == "_centered_rows":
        return (
            rand(*shape, dtype=torch.bfloat16),
            rand(*shape),
            rand(hidden),
            rand(_SPLITS, _ROWS),
        )
    if name == "_permuted_rows":
        dtype = torch.float32 if hidden == 60 else torch.bfloat16
        return rand(*shape), rand(_SPLITS * _ROWS * hidden, dtype=dtype)
    if name in ("_padded_rows", "_reversed_rows"):
        # ``flat`` holds nothing past the last row's last element.
        last = _pitch(name, hidden) * (_SPLITS * _ROWS - 1) + _window_end(hidden)
        flat = rand(last + 1, dtype=torch.bfloat16)
        return rand(*shape), flat, rand(hidden)
    if name == "_looked_up_rows":
        ids = torch.randint(-9, 9, shape[:2], generator=generator).to(device)
        return rand(*shape), rand(9, hidden), ids
    if name == "_scaled_splits":
        return rand(*shape), rand(_SPLITS)
    if name == "_masked_rows":
        # Each row's scale starts on two bytes.
        scale = rand(_SPLITS * _ROWS + 1, dtype=torch.bfloat16)[1:]
        return rand(*shape), rand(*shape) > 0, scale.view(_SPLITS, _ROWS)
    if name == "_multiplied_rows":
        y = torch.randint(-5, 6, shape, generator=generator, dtype=torch.int32)
        return rand(*shape, dtype=torch.bfloat16), y.to(device)
    return (rand(*shape),)


def _pitch(name: str, hidden: int) -> int:
    """The elements between two rows of ``flat``."""
    return _RUN * -(-hidden // _KEPT) + (2 if name == "_reversed_rows" else 0)


def _window_end(hidden: int) -> int:
    return _RUN * ((hidden - 1) // _KEPT) + (hidden - 1) % _KEPT


def _bind(name: str, hidden: int) -> BoundKernel:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        return _KERNELS[name].bind(_args(name, hidden))


def _config(
    bound: BoundKernel,
    threads: int,
    vec: int,
    schedule: str = "pipelined",
    rows: int = 1,
    reload: str = "register",
    **knobs: object,
) -> helion.Config:
    """A CTA per split, ``rows`` of its rows at a time on ``threads`` threads
    that load ``vec``-wide packets."""
    spec = bound.config_spec
    (reduction,) = spec.cute_resident_reduction_blocks

    def per_block(sequence: Any, value: object) -> list[object]:
        return [value if item.block_id == reduction else 1 for item in sequence]

    config: dict[str, object] = {
        "block_sizes": [1, 1],
        "num_threads": per_block(spec.num_threads, threads),
        "cute_vector_widths": per_block(spec.cute_vector_widths, vec),
        "cute_lane_layouts": ["strided" for _ in spec.cute_lane_layouts],
        "cute_reduction_schedule": schedule,
        "cute_reduction_group_rows": rows,
        "cute_reduction_reloads": [reload for _ in spec.cute_reduction_reloads],
        **knobs,
    }
    return spec.normalized_config(helion.Config(**config))  # type: ignore[arg-type]


def _render(name: str, hidden: int, *args: Any, **knobs: Any) -> str:
    bound = _bind(name, hidden)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        return bound.to_code(_config(bound, *args, **knobs))


def _row_loop(code: str) -> tuple[str, str]:
    """The text ahead of the loop over the row groups, and that loop's."""
    (loop,) = (
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "resident_row_group"
    )
    text = ast.unparse(loop)
    kernel = next(
        ast.unparse(node)
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.decorator_list
    )
    head = kernel[: kernel.index("for resident_row_group in")]
    return head, text


@pytest.mark.parametrize("rows", [1, 2])
def test_a_sum_that_reads_a_sum_takes_a_sweep_of_its_own(rows: int) -> None:
    in_registers = {"cute_reduction_row_values": "register"}
    head, loop = _row_loop(
        _render("_centered_rows", 1024, 64, 4, rows=rows, **in_registers)
    )
    sums = re.findall(r"(resident_sums\w*) = (\w+)\(", loop)
    assert [helper for _name, helper in sums] == ["_cute_resident_sums_disjoint"] * 2
    first, second = (loop.index(f"{name} = _cute") for name, _helper in sums)
    # The terms of the second sum and the partial that sums them are computed
    # behind the first one, and the stores behind the second.
    assert first < loop.index("resident_sum_1 = resident_sum_1 +") < second
    assert loop.index("_store_vector(out,") > second
    assert "_store_vector(centered_out," in loop
    # The row's own element is one thread's store.
    owner = loop.index("if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:")
    assert second < owner < loop.index("(dots.iterator")
    # Each sum has scratch of its own: the threads that publish the terms of
    # one have read the other, so no barrier follows either, and none ends
    # the group: the sweep behind the last sum reads no slot of the stage.
    assert head.count("resident_reduce_shared") == 2
    assert loop.count("cute.arch.sync_threads()") == 1
    # One warp combines its sums without a barrier: the group ends in one,
    # ahead of the copies into the slot it read.
    _head, loop = _row_loop(
        _render("_centered_rows", 96, 32, 8, rows=rows, **in_registers)
    )
    assert loop.count("cute.arch.sync_threads()") == 2


@pytest.mark.parametrize(
    ("name", "offered"),
    [
        ("_centered_rows", True),
        ("_looked_up_rows", True),
        # The split's own scale is the same for every row.
        ("_scaled_splits", False),
        ("_last_rows", False),
    ],
)
def test_the_place_of_a_rows_own_values_is_searched_where_a_row_has_one(
    name: str, offered: bool
) -> None:
    spec = _bind(name, 1024).config_spec
    assert spec.cute_resident_reduction_blocks
    assert ("cute_reduction_row_values" in spec._flat_fields()) is offered


def test_rows_that_overlap_need_a_barrier_between_them() -> None:
    # The stage's, or that of the sums of more than one warp.
    for hidden, threads, schedule in (
        (96, 32, "pipelined"),
        (1024, 64, "resident"),
        (1024, 64, "pipelined"),
    ):
        assert "resident_state" in _render("_last_rows", hidden, threads, 4, schedule)
    for hidden, threads, schedule, rows in (
        (96, 32, "resident", 1),
        (1024, 64, "pipelined", 2),
    ):
        with pytest.raises(exc.BackendUnsupported, match="resident reduction"):
            _render("_last_rows", hidden, threads, 4, schedule, rows)


def test_a_row_invariant_load_runs_once() -> None:
    """The weight of ``_centered_rows``, which every row reads."""
    load = "_load_vector(weight,"
    once = {"cute_reduction_repeated_loads": "block"}
    # Without the option each row loads it, whatever the mode and the schedule.
    for schedule, reload in itertools.product(
        ("pipelined", "resident"), ("register", "auto", "gmem")
    ):
        head, loop = _row_loop(
            _render("_centered_rows", 1024, 64, 4, schedule, reload=reload)
        )
        assert load not in head and load in loop
    head, loop = _row_loop(_render("_centered_rows", 1024, 64, 4, **once))
    assert load in head and "weight," not in loop
    # ``auto`` keeps it in shared memory, one copy for all rows of the CTA.
    head, loop = _row_loop(
        _render("_centered_rows", 1024, 64, 4, reload="auto", **once)
    )
    assert "_cute_resident_copy_async(weight," in head and "weight," not in loop
    # A row that is not staged reads it again instead.
    for schedule, reload, held in (
        ("resident", "register", True),
        ("resident", "gmem", False),
    ):
        head, loop = _row_loop(
            _render("_centered_rows", 1024, 64, 4, schedule, reload=reload, **once)
        )
        assert (load in head) is held and (load in loop) is not held


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def _typed_rows(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of any type under a weight of any type, stored once as they are and
    once doubled, both into one tensor."""
    splits, rows, hidden = x.shape
    out = torch.empty([2, *x.shape], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            scale = weight[None, None, :].to(torch.float32)
            row = x[tile_s, tile_r, :].to(torch.float32) * scale
            row = row - row.sum(-1, keepdim=True)
            out[0, tile_s, tile_r, :] = row
            out[1, tile_s, tile_r, :] = row * 2.0
            acc = acc + row.sum(1)
        partial[tile_s, :] = acc
    return out, partial


def _typed_args(
    dtype: torch.dtype, first: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Small integers in rows that start ``first`` elements into their buffer."""
    generator = torch.Generator().manual_seed(0)
    unsigned = (torch.bool, torch.uint8, torch.uint32, torch.uint64)
    low = 0 if dtype in unsigned else -5
    x = torch.randint(low, 6, (_SPLITS, _ROWS, 256), generator=generator)
    weight = torch.randint(low, 6, (240,), generator=generator)
    x = x.to(dtype).to(device)
    return x[..., first : first + 240], weight.to(dtype).to(device)


# The bytes of an element, and where in a packet of 16 bytes a row starts, say how
# many elements one copy into the stage moves.
_COPIED = [
    (torch.float32, 0, 4),
    (torch.float32, 2, 2),
    (torch.float32, 1, 1),
    (torch.bfloat16, 0, 8),
    (torch.bfloat16, 2, 2),
    (torch.bfloat16, 1, 0),
    (torch.float16, 0, 8),
    (torch.float64, 0, 2),
    (torch.float64, 1, 1),
    (torch.float8_e5m2, 0, 16),
    # A thread loads such a value as its byte.
    (torch.float8_e4m3fn, 0, 16),
    (torch.float8_e4m3fn, 8, 8),
    (torch.float8_e4m3fn, 1, 0),
    (torch.int64, 0, 2),
    (torch.uint64, 1, 1),
    (torch.int32, 0, 4),
    (torch.uint32, 2, 2),
    (torch.int16, 4, 4),
    (torch.int8, 0, 16),
    (torch.uint8, 8, 8),
    (torch.bool, 0, 16),
]


@pytest.mark.parametrize(("dtype", "first", "packet"), _COPIED)
def test_a_row_of_any_type_is_staged_in_the_copies_that_its_start_allows(
    dtype: torch.dtype, first: int, packet: int
) -> None:
    """A row that no copy of 4 bytes can move has no stage. Without one its sweep
    loads it, as the row of any other type and start."""
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _typed_rows.bind(_typed_args(dtype, first))
        assert "resident_state" in bound.to_code(_config(bound, 32, 4, "resident"))
        config = _config(bound, 32, 4, rows=2)
        if not packet:
            with pytest.raises(exc.BackendUnsupported, match="resident reduction"):
                bound.to_code(config)
            return
        code = bound.to_code(config)
    copied = re.findall(
        r"_cute_resident_copy_async\(x, .* \+ resident_stage_column\w*, (\d+)", code
    )
    assert {*map(int, copied)} == {packet}
    # Read from the stage, an fp8 value is an unsigned byte too, for the DSL's compares.
    named = re.search(r"_load_vector\(resident_shared.*, 4, cutlass\.Uint8\)", code)
    assert bool(named) is (dtype is torch.float8_e4m3fn)


@pytest.mark.parametrize("include_fixed", [False, True])
def test_resident_packets_require_a_proven_wrapper_offset(include_fixed: bool) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.TensorOperationInWrapper],
    )
    def sums(x: torch.Tensor, both: hl.constexpr) -> tuple[torch.Tensor, torch.Tensor]:
        storage = x.clone()
        fixed = storage.as_strided((3, 5, 256), (1280, 256, 1), 0)
        shifted = storage.as_strided((3, 5, 256), (1280, 256, 1), x.storage_offset())
        norm = torch.empty([3, 5], dtype=torch.float32, device=x.device)
        partial = torch.empty([3, 256], dtype=torch.float32, device=x.device)
        for s in hl.tile(3):
            acc = hl.zeros([s, 256], dtype=torch.float32)
            for r in hl.tile(5):
                row = shifted[s, r, :].float()
                if both:
                    row = row + fixed[s, r, :].float()
                norm[s, r] = row.sum(-1)
                acc = acc + row.sum(1)
            partial[s, :] = acc
        return norm, partial

    # Both views start at zero in the trace. In the mixed case shifted
    # starts two bytes into the clone. A saved pipeline for shifted alone
    # must still compile even if this particular call happens to be aligned.
    offset = 1 if include_fixed else 8
    x = torch.empty(3 * 5 * 256 + 2 * offset, dtype=torch.bfloat16)[offset:]
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = sums.bind((x, include_fixed))
        assert bound.host_function is not None
        code = bound.to_code(_config(bound, 32, 4))
        assert "resident_state" in code
        assert staged_tensors(code) == ({"fixed"} if include_fixed else set())
        assert "_cute_resident_load_vector(shifted," not in code
        _, loop = _row_loop(code)
        assert "shifted.iterator" in loop
        assert "cute.arch.sync_threads()" in loop
        with bound.env:
            rows = _staged_rows(bound.env, bound.host_function.device_ir, 256)
        # After the 2 KiB reserved for scratch, each staged row uses 512 bytes.
        assert rows == ((_SMEM - 2048) // 512 if include_fixed else 0)


# Each type that a staged row can have, at starts that take copies of 16, 8 and 4
# bytes and none; with the weight once in registers for all rows and once in the stage.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("reload", ["register", "auto"])
@pytest.mark.parametrize(("dtype", "first", "packet"), _COPIED[1:])
def test_rows_of_any_type_match_eager(
    dtype: torch.dtype, first: int, packet: int, reload: str
) -> None:
    x, weight = _typed_args(dtype, first, DEVICE)
    bound = _typed_rows.bind((x, weight))
    once = {"cute_reduction_repeated_loads": "block"}
    schedule = "pipelined" if packet else "resident"
    config = _config(bound, 32, 4, schedule, rows=2, reload=reload, **once)
    assert "resident_state" in bound.to_code(config)
    out, partial = bound.compile_config(config)(x, weight)
    row = x.float() * weight.float()
    row = row - row.sum(-1, keepdim=True)
    assert torch.equal(out, torch.stack((row, row * 2.0)))
    assert torch.equal(partial, row.sum(1))


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def _compared_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The elements of a row above 0.3, their number by column, and a copy of the row."""
    splits, rows, hidden = x.shape
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    copy = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            read = x[tile_s, tile_r, :]
            row = (read > 0.3).to(torch.float32)
            copy[tile_s, tile_r, :] = read
            out[tile_s, tile_r, :] = row - row.sum(-1, keepdim=True)
            acc = acc + row.sum(1)
        partial[tile_s, :] = acc
    return out, partial, copy


@functools.cache
def _compared_plainly() -> tuple[torch.Tensor, ...]:
    """Every fp8 value in turn, and the outputs of a config that keeps no row."""
    x = torch.arange(_SPLITS * _ROWS * 256, device=DEVICE).to(torch.uint8)
    x = x.view(_SPLITS, _ROWS, 256).view(torch.float8_e4m3fn)
    plain = helion.Config(block_sizes=[1, 1])
    return x, *_compared_rows.bind((x,)).compile_config(plain)(x)


# With and without a stage, one element and four at a time.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("vector", [1, 4])
@pytest.mark.parametrize("schedule", ["resident", "pipelined"])
def test_a_compared_fp8_row_has_one_result_in_all_configs(
    schedule: str, vector: int
) -> None:
    """The DSL compares two such values by their bytes, as unsigned ones where the row
    is read as it is.  Shared memory gives a signed byte, for which 0x80 is below 0.3.
    (The compare itself is KNOWN_GAPS.md, compares-and-float-tests-of-fp8-tensors.)"""
    x, plain, plain_partial, _ = _compared_plainly()
    bound = _compared_rows.bind((x,))
    config = _config(bound, 32, vector, schedule, rows=2)
    assert "resident_state" in bound.to_code(config)
    out, partial, copy = bound.compile_config(config)(x)
    assert torch.equal(out, plain)
    assert torch.equal(partial, plain_partial)
    assert torch.equal(copy.view(torch.uint8), x.view(torch.uint8))


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def _stored_rows(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """One row stored as fp64, fp8 and each integer type."""
    splits, rows, hidden = x.shape
    f8 = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    e4 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    e5 = torch.empty(x.shape, dtype=torch.float8_e5m2, device=x.device)
    b1 = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    i1 = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    u1 = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    i2 = torch.empty(x.shape, dtype=torch.int16, device=x.device)
    i4 = torch.empty(x.shape, dtype=torch.int32, device=x.device)
    u4 = torch.empty(x.shape, dtype=torch.uint32, device=x.device)
    i8 = torch.empty(x.shape, dtype=torch.int64, device=x.device)
    u8 = torch.empty(x.shape, dtype=torch.uint64, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            rest = row.sum(-1, keepdim=True) - row
            f8[tile_s, tile_r, :] = rest.to(torch.float64)
            e4[tile_s, tile_r, :] = rest.to(torch.float8_e4m3fn)
            e5[tile_s, tile_r, :] = rest.to(torch.float8_e5m2)
            b1[tile_s, tile_r, :] = (rest - 1.0).to(torch.bool)
            i1[tile_s, tile_r, :] = (-rest).to(torch.int8)
            u1[tile_s, tile_r, :] = rest.to(torch.uint8)
            i2[tile_s, tile_r, :] = (-rest).to(torch.int16)
            i4[tile_s, tile_r, :] = (-rest).to(torch.int32)
            u4[tile_s, tile_r, :] = rest.to(torch.uint32)
            i8[tile_s, tile_r, :] = (-rest).to(torch.int64)
            u8[tile_s, tile_r, :] = rest.to(torch.uint64)
            acc = acc + row.sum(1)
        partial[tile_s, :] = acc
    return f8, e4, e5, b1, i1, u1, i2, i4, u4, i8, u8, partial


@pytest.mark.parametrize("schedule", ["resident", "pipelined"])
def test_rows_stored_as_any_type_move_in_packets(schedule: str) -> None:
    """As those of fp32 and fp16 do."""
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _stored_rows.bind((torch.zeros(_SPLITS, _ROWS, 256),))
        code = bound.to_code(_config(bound, 32, 4, schedule))
    stored = set(re.findall(r"_cute_resident_store_vector\((\w+),", code))
    assert stored == {
        *("f8", "e4", "e5", "b1", "i1", "u1", "i2", "i4", "u4", "i8", "u8", "partial")
    }


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("schedule", ["resident", "pipelined"])
def test_rows_stored_as_any_type_match_eager(schedule: str) -> None:
    # (two ones in the first row and three in the others, so ``rest - 1`` is 0 for
    # some elements, and each result is exact in every type)
    x = torch.zeros(_SPLITS, _ROWS, 256, device=DEVICE)
    x[..., 5] = x[..., 250] = 1.0
    x[:, 1:, 77] = 1.0
    bound = _stored_rows.bind((x,))
    *outs, partial = bound.compile_config(_config(bound, 32, 4, schedule))(x)
    rest = x.sum(-1, keepdim=True) - x
    for out in outs:
        signed = out.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
        value = -rest if signed else rest - 1.0 if out.dtype == torch.bool else rest
        assert torch.equal(out.float(), value.to(out.dtype).float()), out.dtype
    assert torch.equal(partial, x.sum(1))


@pytest.mark.parametrize("schedule", ["serial", "serial_deferred"])
def test_a_slot_is_free_behind_its_last_read(schedule: str) -> None:
    """The next group's copies land in the slot that this group has read: a
    barrier follows a window's load behind the row's sum, under
    "serial_deferred" as well, which leaves it out of other rows.  Without it a
    slow thread reads the next row."""
    layout = ResidentReductionLayout(0, 256, 64, 4, 4, "r")
    # (runs of 4 of 8 elements)
    offset = "cutlass.Int32(row) * 512 + 8 * (cutlass.Int32(r) // 4) + _cute_python_mod(cutlass.Int32(r), 4)"
    load = f"(x.iterator + cutlass.Int32({offset})).load()"

    def render(late: bool) -> str:
        source = f"""for lane in cutlass.range_constexpr(4):
    r = {feature_index_expression(layout, "lane")}
    acc = cutlass.Float32(0)
    for row in range(cutlass.Int32(0), cutlass.Int32(8)):
        a = (y.iterator + (cutlass.Int32(row) * 256 + cutlass.Int32(r))).load()
        {"" if late else f"b = {load}"}
        total = cutlass.Float32(_helion_lane_reduce(a, 'sum', cutlass.Float32(0), threads_in_group=64))
        acc = acc + total * {load if late else "b"}
    (z.iterator + cutlass.Int32(r)).store(acc)
"""
        names = ("x", "y", "z")
        counter = itertools.count()
        result = materialize_resident_reductions(
            list(ast.parse(source).body),
            layouts={"lane": layout},
            context=ResidentPassContext(
                tensor_dtypes=dict.fromkeys(names, "cutlass.Float32"),
                rename_groups={},
                disjoint_pairs={
                    frozenset(pair) for pair in itertools.combinations(names, 2)
                },
                uniform_names={*names},
                new_var=lambda hint: f"{hint}_{next(counter)}",
                tensor_alignments=dict.fromkeys(names, 16),
                tensor_extents=dict.fromkeys(names, 8 * 512),
            ),
            options=ResidentReductionOptions(
                pipelined=True, row_schedule=schedule, shared_memory_budget=100000
            ),
        )
        return ast.unparse(ast.Module(body=result, type_ignores=[]))  # type: ignore[arg-type]

    codes = [render(late) for late in (False, True)]
    assert all("_cute_resident_copy_async(x," in code for code in codes)
    early, late = (
        code[code.index("total = cutlass.Float32(resident_sums") :] for code in codes
    )
    assert "(resident_shared" not in early and "(resident_shared" in late
    assert late.count("sync_threads()") == 1
    assert early.count("sync_threads()") == (schedule == "serial")


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[exc.TensorOperationInWrapper],
)
def _scaled_rows(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row has a scale of its own."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :].to(torch.float32) * scale[tile_s, tile_r, None]
            out[tile_s, tile_r, :] = (row - row.sum(-1, keepdim=True)).to(x.dtype)
            acc = acc + row.sum(1)
        partial[tile_s, :] = acc
    return out, partial


def _scaled_rows_config(
    bound: BoundKernel, group: int, row_values: str, depth: int
) -> helion.Config:
    return _config(
        bound,
        32,
        8,
        rows=group,
        cute_reduction_row_values=row_values,
        cute_reduction_pipeline_depth=depth,
    )


def test_a_rows_own_value_is_defined_on_every_path() -> None:
    """ptxas moved a register that only one path of an ``if`` had loaded under
    another predicate than the load's, and the next rows read the values of the
    ones before (``_RowValues.load``)."""
    args = (torch.empty(3, 8, 256, dtype=torch.bfloat16), torch.empty(3, 8))
    for depth in (2, 4):
        with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
            bound = _scaled_rows.bind(args)
            code = bound.to_code(_scaled_rows_config(bound, 4, "register", depth))
        loads = 0
        for node in ast.walk(ast.parse(code)):
            if not isinstance(node, ast.If):
                continue
            taken, other = (
                {
                    ast.unparse(child.targets[0].value)
                    for part in branch
                    for child in ast.walk(part)
                    if isinstance(child, ast.Assign)
                    and isinstance(child.targets[0], ast.Subscript)
                    and ast.unparse(child.targets[0].value).startswith("resident_row_")
                }
                for branch in (node.body, node.orelse)
            )
            assert taken == other
            loads += len(taken)
        assert loads == 1


# Exact values: small integers.  The rows of a group against the groups of the
# loop: one, two (which ptxas got wrong for groups of four) and three, the last
# one whole and not; an outer size of one and of no power of two.  Registers in
# rings of two and of four groups, which shift one and three groups of values, and
# the stage, which shifts none, for comparison.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("splits", "rows", "group", "row_values", "depth"),
    [
        (7, 8, 4, "register", 2),
        (7, 7, 4, "register", 2),
        (3, 6, 4, "register", 2),
        (1, 5, 4, "register", 2),
        (3, 4, 4, "register", 2),
        (3, 12, 4, "register", 2),
        (7, 6, 3, "register", 2),
        (3, 4, 2, "register", 2),
        (7, 2, 1, "register", 2),
        (3, 3, 4, "register", 4),
        (7, 8, 2, "register", 4),
        (3, 16, 4, "register", 4),
        (7, 8, 4, "stage", 2),
        (3, 7, 3, "stage", 2),
    ],
)
def test_rows_own_values_follow_their_rows(
    splits: int, rows: int, group: int, row_values: str, depth: int
) -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-3, 4, (splits, rows, 256), generator=generator)
    x = x.to(DEVICE, torch.bfloat16)
    scale = 1.0 + torch.arange(splits * rows, device=DEVICE).view(splits, rows)
    bound = _scaled_rows.bind((x, scale))
    config = _scaled_rows_config(bound, group, row_values, depth)
    out, partial = bound.compile_config(config)(x, scale)
    row = x.float() * scale[..., None]
    expected = (row - row.sum(-1, keepdim=True)).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(partial, row.sum(1), rtol=0, atol=0)


@pytest.mark.parametrize(
    "call",
    [
        "abs(x)",
        "_cute_copysign(x, y)",
        "_cute_hypot(x, y)",
        "_cute_numeric_extremum(x, y, minimum=False)",
        "_cute_gelu_erf_exact_f32x2(x)",
        "cute.math.log1p(x)",
        "cute.math.expm1(x)",
        "cute.math.erfc(x)",
    ],
)
def test_a_row_may_compute_what_the_backend_emits_for_a_function(call: str) -> None:
    """A row that holds a call the pass does not know, or knows no dtype of, is
    refused by every staged config."""
    types = dict.fromkeys("xy", "cutlass.Float32")
    assert _known_region(ast.parse(f"v = {call}").body)
    assert _dtype(ast.parse(call, mode="eval").body, types, {}) == "cutlass.Float32"


def test_a_row_may_not_hold_a_call_that_nobody_knows() -> None:
    assert not _known_region(ast.parse("v = helper(x)").body)
    assert not _known_region(ast.parse("v = cute.math.log1p(helper(x))").body)
    assert not _known_region(ast.parse("v = _cute_gelu_erf_exact_f32x2(f(x))").body)


@pytest.mark.parametrize("name", ["_activated_rows", "_composed_rows"])
def test_dependent_sums_of_activations_are_staged(name: str) -> None:
    assert "resident_state" in _render(name, 256, 32, 8)


def test_each_thread_loads_a_packet_of_its_own() -> None:
    """1024 features over 256 threads are 4 for each, whatever the config asks
    for: a packet of 8 would leave every second thread without one."""
    texts = [
        re.sub(r"\n\s*#.*", "", _render("_last_rows", 1024, 256, vec)) for vec in (4, 8)
    ]
    assert texts[0] == texts[1]
    assert re.search(r"_load_vector\(resident_shared\w*, .*, 4\)", texts[0])


def test_the_rows_own_values_load_ahead_of_the_row() -> None:
    head, loop = _row_loop(_render("_centered_rows", 1024, 64, 4, rows=2))
    # One thread's copies to the stage, of the first rows and of the next.
    for text in (head, loop):
        assert "_cute_resident_copy_async(scale," in text
    assert "resident_row_ahead" not in head + loop
    head, loop = _row_loop(
        _render(
            "_centered_rows",
            1024,
            64,
            4,
            rows=2,
            cute_reduction_row_values="register",
        )
    )
    # The first two rows' ahead of the loop, then those of the group that
    # the stage fetches; no copy of four bytes.
    assert "resident_row_ahead[resident_row_slot] = (scale.iterator" in head
    assert "resident_row_next[resident_row_slot] = (scale.iterator" in loop
    assert "_cute_resident_copy_async(scale," not in head + loop


def test_a_carry_read_behind_its_sweep_declines() -> None:
    # A group runs a sweep for all of its rows before the next one, which
    # would read the partials of the group's last row.
    with pytest.raises(exc.BackendUnsupported, match="resident reduction"):
        _render("_late_carry", 1024, 64, 4)


def _window(
    offset: str, features: int, itemsize: int, alignment: int = 16
) -> FeatureWindow | None:
    return feature_window(
        ast.parse(offset, mode="eval").body,
        "r",
        features,
        {("x", 0): 1000, ("x", 1): 1},
        lambda term: _integer(term, {"r", "row"}, {"ids": "cutlass.Int32"}),
        itemsize=itemsize,
        alignment=alignment,
    )


@pytest.mark.parametrize("itemsize", [1, 2, 4, 8])
def test_a_span_reads_the_sectors_of_its_loads_wherever_the_row_starts(
    itemsize: int,
) -> None:
    """Runs of ``run`` elements, ``gap`` elements apart, in rows that start at any
    packet: one span is copied only if it reads no sector that no load reads."""
    whole = set()
    for run, gap in itertools.product((1, 2, 3, 4, 8, 31, 62), (0, 1, 2, 7, 8, 32, 64)):
        offset = f"{run + gap} * (r // {run}) + _cute_python_mod(r, {run})"
        found = _window(f"4096 * row + {offset}", 128, itemsize)
        if found is None:
            continue
        whole.add(not found.packed)
        reads = [(run + gap) * (r // run) + r % run for r in range(128)]
        span = range(found.first, found.first + found.count)
        for start in range(0, 32 // itemsize, max(1, 16 // itemsize)):
            read, copied = (
                {(start + at) * itemsize // 32 for at in elements}
                for elements in (reads, span)
            )
            assert found.packed or copied == read, (run, gap, start)
    assert whole == {True, False}


def test_a_window_copies_no_sector_that_the_row_does_not_read() -> None:
    """A load reads whole sectors of 32 bytes. One span is staged where the row
    reads some of each one, whatever the share of its elements."""
    # Every eighth FP32 element is one of each sector, and every ninth not: those
    # move one by one, as the sweep would load them.
    found = _window("4096 * row + 8 * r", 100, 4)
    assert found is not None and (found.count, found.packed) == (796, False)
    found = _window("4096 * row + 9 * r", 100, 4)
    assert found is not None and (found.count, found.packet) == (100, 1)
    assert found.packed
    # Two features to an element.
    found = _window("4096 * row + r // 2", 1024, 4)
    assert found is not None and (found.count, found.packed) == (512, False)


def test_uniform_is_not_an_integer_proof_for_addresses() -> None:
    context = ResidentPassContext(
        tensor_dtypes={"x": "cutlass.Float32"},
        rename_groups={},
        disjoint_pairs=set(),
        uniform_names={"shift"},
        new_var=str,
        tensor_alignments={"x": 16},
    )
    layout = ResidentReductionLayout(0, 128, 32, 4, 4, "r")
    left = ast.parse("r", mode="eval").body
    # The spans overlap at 127 for shift = 0.3. For integers they are
    # exactly 128 apart. The load reads [0, 0, 1, 2] at shift = -0.5.
    right = ast.parse(
        "r + 128 - cutlass.Int32(4 * shift) + 4 * cutlass.Int32(shift)", mode="eval"
    ).body
    load = ast.parse(
        "v = (x.iterator + cutlass.Int32(row) * 128 + cutlass.Int32(r + shift)).load()"
    ).body
    for integral in (False, True):
        facts = dataclasses.replace(
            context, integer_parameters=frozenset({"shift"} if integral else ())
        )
        assert _stores_apart(left, right, "row", 1, layout, facts) is integral
        assert bool(_vector_accesses(load, {}, layout, "row", facts)) is integral


def test_stores_are_apart_where_no_two_rows_and_features_meet() -> None:
    """Two stores of one tensor, and two rows of one store, against every pair of
    their elements: planes of rows, rows of planes, a column for each row, strides
    that leave gaps, and offsets that wrap in Int32."""
    context = ResidentPassContext(
        tensor_dtypes={"x": "cutlass.Float32"},
        rename_groups={},
        disjoint_pairs=set(),
        uniform_names=set(),
        new_var=str,
    )
    found = set()
    # More rows than features and fewer: the proof tries every distance of the
    # smaller one and solves for the other.
    for (rows, features), row_stride, stride, distance in itertools.product(
        ((5, 6), (6, 5)),
        (0, 1, 2, 5, 6, 7, 12, 30, 2**30, -6),
        (0, 1, 2, 5, 6, 10),
        (0, 1, 5, 6, 30, 61),
    ):
        if (row_stride, stride) == (0, 0):
            continue
        layout = ResidentReductionLayout(0, features, 1, features, 1, "r")
        left, right = (
            ast.parse(f"{row_stride} * row + {stride} * r + {offset}", mode="eval").body
            for offset in (0, distance)
        )
        elements = [
            {(row_stride * row + stride * r + offset) % 2**32 for r in range(features)}
            for offset in (0, distance)
            for row in range(rows)
        ]
        one, two = elements[:rows], elements[rows:]
        apart = not set.union(*one) & set.union(*two)
        assert _stores_apart(left, right, "row", rows, layout, context) is apart
        assert _stores_apart(right, left, "row", rows, layout, context) is apart
        own = sum(map(len, one)) == len(set.union(*one))
        assert _stores_apart(left, left, "row", rows, layout, context) is own
        found.add((apart, own))
    assert len(found) == 4


def test_a_window_folds_literal_and_proven_strides() -> None:
    for stride in ("3 - 2", "x.layout.stride[1]"):
        window = _window(f"cutlass.Int32(({stride}) * r)", 64, 4)
        assert window is not None and (window.first, window.count) == (0, 64)


def test_a_cast_of_a_sum_is_split_only_over_integers() -> None:
    """``Int32(a + b)`` is ``Int32(a) + Int32(b)`` for integers alone."""

    def window(part: str, inner: str = "") -> FeatureWindow | None:
        row = f"cutlass.Int32(_cute_python_mod(r, 8){inner})"
        return _window(f"cutlass.Int32(8 * (r // 8) + {row} + {part})", 1000, 4)

    for part in (
        "row * 1000",
        "cutlass.Int32(row) * x.layout.stride[0]",
        "(ids.iterator + cutlass.Int32(row)).load() * 1000",
    ):
        assert window(part) is not None, part
    # (0.5 off, every feature but the first is read from the one before it)
    for part in ("-0.5", "row / 2", "bias", "cutlass.Float32(row)"):
        assert window(part) is None and window("row", f" + {part}") is None, part


def test_a_window_does_not_cancel_floats_across_integer_casts() -> None:
    # At shift = 0.3 this stride is two, not one. Neither a dense window
    # nor a packed stage can read consecutive elements for it.
    stride = "1 + cutlass.Int32(4 * shift) - 4 * cutlass.Int32(shift)"
    for feature in ("r", "32 * (r // 4) + _cute_python_mod(r, 4)"):
        offset = f"cutlass.Int32(row) * 1024 + cutlass.Int32(({stride}) * ({feature}))"
        assert _window(offset, 64, 4) is None


def test_a_window_that_does_not_fit_leaves_the_rows_their_stage() -> None:
    """Four slots of 10000 fp32 features fit the shared memory, and four of the
    window beside them do not: the config compiles as it did without windows."""
    for depth, staged in ((2, True), (4, False)):
        code = _render(
            "_padded_rows", 10000, 512, 4, cute_reduction_pipeline_depth=depth
        )
        assert "_cute_resident_copy_async(x," in code
        assert ("_cute_resident_copy_async(flat," in code) is staged


def test_a_masked_cast_and_its_square_take_a_whole_packet() -> None:
    code = _render("_row_moments", 100, 32, 8)
    assert "resident_state" in code
    assert "_cute_resident_copy_async(x," in code


def test_a_padded_row_is_staged_as_a_window() -> None:
    """1000 features in runs of 62 of 64 elements: a window of 1032, or 1040
    where it starts inside a packet, of which the features read their
    elements in the stage."""
    for name, window in (("_padded_rows", 1032), ("_reversed_rows", 1040)):
        head, loop = _row_loop(_render(name, 1000, 64, 8))
        assert f"cute.make_layout({2 * window})" in head
        extent = _args(name, 1000)[1].numel()
        copies = re.findall(
            r"_cute_resident_copy_async\(flat, (\w+), .*, 8, (\d+)\)", head + loop
        )
        assert copies and {end for _stage, end in copies} == {str(extent)}
        assert "flat.iterator" not in loop
        assert re.search(r"resident_shared\w*\.iterator \+ .* // 62\)", loop), loop


def test_a_stage_leaves_room_for_the_scratch_of_the_sums() -> None:
    """The DSL's allocator starts at a whole KiB behind the stage.  A stage of
    231680 bytes ends within the 227 KiB that a block can have, and what two warps
    combine their sums in does not: the launch would fail."""
    for hidden, threads, fits in (
        (7168, 64, True),
        (7240, 64, False),
        (7240, 32, True),
        (7264, 32, False),
    ):
        bound = _bind("_spread_sums", hidden)
        with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
            config = _config(bound, threads, 8, rows=4)
            if fits:
                assert "resident_state" in bound.to_code(config)
            else:
                with pytest.raises(helion.exc.BackendUnsupported, match="resident"):
                    bound.to_code(config)


def test_what_does_not_fit_beside_the_other_rows_is_loaded_from_memory() -> None:
    """Eight rows of 8192 BF16 values are 128 KiB of the 227 that a block can have.
    Beside them fit eight rows of one byte an element and none of more: their loads
    stay in the sweep, for a row that starts inside a packet as for a wider one."""
    x = torch.empty(_SPLITS, _ROWS, 8192, dtype=torch.bfloat16)
    inside = torch.empty(_SPLITS * _ROWS * 8192 + 4, dtype=torch.bfloat16)[4:]
    for y, staged in (
        (inside.view(x.shape), {"x"}),
        (torch.empty(x.shape, dtype=torch.int32), {"x"}),
        (torch.empty(x.shape, dtype=torch.float64), {"x"}),
        (torch.empty(x.shape, dtype=torch.int8), {"x", "y"}),
    ):
        with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
            bound = _KERNELS["_multiplied_rows"].bind((x, y))
            code = bound.to_code(_config(bound, 256, 4, rows=4))
        assert staged_tensors(code) == staged
        assert ("(y.iterator" in code or "_load_vector(y," in code) is (
            "y" not in staged
        )


@pytest.mark.parametrize(
    ("x", "y", "budget", "staged"),
    [
        # (Eight rows of 1024 values are in the stage: 16 KiB of BF16.)
        ((torch.bfloat16, 0), (torch.bfloat16, 0), 32, {"x", "y"}),
        # Values before integers, though 8 bytes into a packet they take copies of 8
        # bytes, and the integers copies of 16.
        ((torch.int8, 0), (torch.bfloat16, 4), 16, {"y"}),
        ((torch.bool, 0), (torch.float32, 2), 32, {"y"}),
        # The widest copies first, then the fewest bytes.
        ((torch.bfloat16, 4), (torch.bfloat16, 0), 16, {"y"}),
        ((torch.float64, 0), (torch.bfloat16, 0), 64, {"y"}),
        ((torch.bfloat16, 0), (torch.float8_e5m2, 0), 16, {"y"}),
        # Only the second one fits, and none.
        ((torch.bfloat16, 0), (torch.int8, 0), 8, {"y"}),
        ((torch.bfloat16, 0), (torch.bfloat16, 0), 15, set()),
    ],
)
def test_the_rows_that_a_stage_takes_first(
    x: tuple[torch.dtype, int],
    y: tuple[torch.dtype, int],
    budget: int,
    staged: set[str],
) -> None:
    """The stage takes values before masks and other integers, of these the ones in
    the widest copies, and then the ones of the fewest bytes."""
    shape = (_SPLITS, _ROWS, 1024)
    args = tuple(
        torch.empty(_SPLITS * _ROWS * 1024 + first, dtype=dtype)[first:].view(shape)
        for dtype, first in (x, y)
    )
    # (and 32 bytes of scratch: one sum of four rows, for two warps)
    with cpu_render_target(reduction_smem_budget_bytes=budget * 1024 + 32):
        bound = _KERNELS["_multiplied_rows"].bind(args)
        config = _config(bound, 64, 4, rows=4)
        if not staged:
            with pytest.raises(exc.BackendUnsupported, match="resident reduction"):
                bound.to_code(config)
            return
        assert staged_tensors(bound.to_code(config)) == staged


# (a padded row is staged with its gaps)
@pytest.mark.parametrize(
    ("form", "kib"), [("int32", 32), ("padded", 64), ("four bytes in", 32)]
)
def test_a_rows_own_value_leaves_room_for_the_row(form: str, kib: int) -> None:
    """The scale of each row comes ahead of these rows, and the stage has room for
    the rows and nothing else."""
    rows = _SPLITS * _ROWS
    x = {
        "int32": torch.empty(rows * 1024, dtype=torch.int32),
        "padded": torch.empty(rows * 1024, 2)[..., 0],
        "four bytes in": torch.empty(rows * 1024 + 1)[1:],
    }[form].view(_SPLITS, _ROWS, 1024)
    for budget, staged in (
        (kib * 1024 - 1, set()),
        (kib * 1024, {"x"}),
        ((kib + 1) * 1024, {"x", "scale"}),
    ):
        with cpu_render_target(reduction_smem_budget_bytes=budget + 32):
            bound = _scaled_rows.bind((x, torch.empty(_SPLITS, _ROWS)))
            config = _config(bound, 64, 4, rows=4)
            if staged:
                assert staged_tensors(bound.to_code(config)) == staged
                continue
            with pytest.raises(exc.BackendUnsupported, match="resident reduction"):
                bound.to_code(config)


def test_a_stage_stays_within_the_static_memory_of_its_target() -> None:
    """Below sm_90 a kernel compiles with 48 KiB of static shared memory, whatever a
    block can have. The stage is static and the scratch of the sums is not."""
    x = torch.empty(_SPLITS, _ROWS, 1024, dtype=torch.bfloat16)
    for dtype, capability, staged in (
        # 16 KiB of x and 32 of y.
        (torch.float32, (8, 0), {"x", "y"}),
        (torch.float64, (8, 0), {"x"}),
        (torch.float64, (9, 0), {"x", "y"}),
    ):
        y = torch.empty(x.shape, dtype=dtype)
        with cpu_render_target(
            capability=capability,
            smem_capacity_bytes=166912,
            reduction_smem_budget_bytes=166912,
        ):
            bound = _KERNELS["_multiplied_rows"].bind((x, y))
            code = bound.to_code(_config(bound, 64, 4, rows=4))
        assert staged_tensors(code) == staged


@pytest.mark.cuda
@skipIfNotCUDA()
def test_rows_beside_a_full_stage_match_eager() -> None:
    args = _args("_multiplied_rows", 1024, DEVICE)
    # (16 KiB of x fit, the 32 of y do not)
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=20 * 1024,
    ):
        bound = _KERNELS["_multiplied_rows"].bind(args)
        config = _config(bound, 64, 4, rows=4)
        assert staged_tensors(bound.to_code(config)) == {"x"}
        outputs = bound.compile_config(config)(*args)
    expected = _expected("_multiplied_rows", args)
    torch.testing.assert_close(outputs, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize(
    ("schedule", "knobs"),
    [
        ("resident", {}),
        ("pipelined", {"cute_reduction_row_schedule": "serial_deferred"}),
    ],
)
def test_a_later_sweep_loads_a_mask_again(schedule: str, knobs: dict[str, Any]) -> None:
    """Registers hold floating-point values only.  The store's sweep reads the slot of
    the stage for its mask, so a barrier follows it, which "serial_deferred" leaves
    out of a row that is not read behind its sum."""
    code = _render("_masked_rows", 1024, 64, 4, schedule, **knobs)
    _head, loop = _row_loop(code)
    store = loop[loop.index("resident_sums") :]
    assert "resident_value" in store
    where = "mask.iterator" if schedule == "resident" else "resident_shared"
    assert where in store
    if schedule == "pipelined":
        assert "mask.iterator" not in loop
        _head, other = _row_loop(_render("_multiplied_rows", 1024, 64, 4, **knobs))
        barriers = [text.count("cute.arch.sync_threads()") for text in (loop, other)]
        assert barriers == [2, 1]


def test_a_rows_own_value_is_staged_wherever_it_starts() -> None:
    """One thread copies it as one element, a BF16 on two bytes as well."""
    code = _render("_masked_rows", 1024, 64, 4)
    copies = re.findall(r"_cute_resident_copy_async\(scale, .*, (\d+)\)", code)
    assert copies and set(copies) == {"1"}
    assert "scale.iterator" not in code


def test_packed_copies_do_not_displace_a_window_that_fit() -> None:
    # A contiguous x can use _cute_resident_copy_async instead of a window
    # when the sweep guards whole packets. Stride two requires a window of
    # 240 fp32 elements. Two stages fit in 2 KiB, but not the bf16 packets too.
    x, flat = _args("_permuted_rows", 120)
    x = x.new_empty((*x.shape, 2))[..., 0]
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_permuted_rows"].bind((x, flat))
        config = _config(bound, 32, 4)
        both = bound.to_code(config)
    assert "_cute_resident_copy_async(x," in both
    assert "_cute_resident_copy_async(flat," in both
    with cpu_render_target(reduction_smem_budget_bytes=2048):
        code = bound.to_code(config)
    assert "_cute_resident_copy_async(x," in code
    assert "flat.iterator" in code
    assert "_cute_resident_copy_async(flat," not in code


@pytest.mark.parametrize(("hidden", "packet"), [(120, 8), (60, 4)])
def test_a_permuted_row_is_staged_in_feature_order(hidden: int, packet: int) -> None:
    # The stage copies a whole packet even when a thread reads half of it.
    head, loop = _row_loop(_render("_permuted_rows", hidden, 32, packet // 2))
    # The global address jumps a plane between chunks. The stage does not.
    copy = next(
        line for line in head.splitlines() if "_cute_resident_copy_async(flat," in line
    )
    assert f"// {hidden // 5}" in copy
    assert copy.endswith(f", {packet}, {_ROWS * _SPLITS * hidden})")
    assert "flat.iterator" not in loop
    assert not re.search(r"resident_shared\w*\.iterator .* // ", loop)


@pytest.mark.parametrize(
    ("offset", "features", "itemsize", "alignment", "packet"),
    [
        # Runs of 12 elements are whole packets of 16 bytes of FP32, and of 8 of
        # BF16, whose 16 would end inside one.
        ("128 * (r // 12) + _cute_python_mod(r, 12)", 48, 4, 16, 4),
        ("128 * (r // 12) + _cute_python_mod(r, 12)", 48, 2, 16, 4),
        ("128 * (r // 8) + _cute_python_mod(r, 8)", 48, 2, 16, 8),
        # ... or that the tensor's own address allows.
        ("128 * (r // 8) + _cute_python_mod(r, 8)", 48, 2, 4, 2),
        # The same with shifts and masks.
        ("((r >> 3) << 7) + (r & 7)", 48, 2, 16, 8),
        ("((r >> 3) << 7 | r % 8) * 1", 48, 2, 16, 8),
        # The last run is no whole packet, or the runs start at an odd element.
        ("128 * (r // 8) + _cute_python_mod(r, 8)", 47, 2, 16, None),
        ("129 * (r // 8) + _cute_python_mod(r, 8)", 48, 2, 16, None),
        ("1073741824 * (r // 8) + _cute_python_mod(r, 8)", 48, 2, 16, None),
        # Overlapping reads are fine: each packet has its own destination.
        ("128 * (r // 8) + _cute_python_mod(r, 4)", 48, 2, 16, 4),
        ("128 * _cute_python_mod(r // 8, 2) + _cute_python_mod(r, 8)", 48, 2, 16, 8),
    ],
)
def test_only_whole_contiguous_packets_cross_gaps(
    offset: str, features: int, itemsize: int, alignment: int, packet: int | None
) -> None:
    offset = f"row * 8 + ({offset})"
    window = _window(offset, features, itemsize, alignment)
    if packet is None:
        assert window is None
        return
    assert window is not None and window.packed and window.packet == packet
    assert window.count == features and window.position == "r"
    for row in (0, 3):
        addresses = [
            eval(offset, {"row": row, "r": r, "_cute_python_mod": operator.mod})
            for r in range(features)
        ]
        assert addresses == [
            addresses[r - r % packet] + r % packet for r in range(features)
        ]


@pytest.mark.parametrize("offset", [-16, -8, -5, -1, 0, 3, 32, 37, 40, 2**31 - 8])
def test_a_window_copies_the_elements_that_the_tensor_has(offset: int) -> None:
    """A copy of 8 elements of a tensor of 40, at an offset below it, inside
    it, across its end and at the end of Int32: element by element where the
    tensor has not all of them, and none that it has not."""
    extent, width = 40, 8
    read: list[int] = []
    stage: dict[int, int] = {}

    class Int32(int):
        """An offset whose sums wrap, as on the device."""

        def __add__(self, other: int) -> Int32:
            return Int32((int(self) + int(other) + 2**31) % 2**32 - 2**31)

    @dataclasses.dataclass(frozen=True)
    class Pointer:
        cells: dict[int, int] | None
        at: int = 0

        def __add__(self, step: int) -> Pointer:
            return Pointer(self.cells, self.at + int(step))

        def load(self) -> int:
            read.append(self.at)
            return self.at

        def store(self, value: int) -> None:
            assert self.cells is not None
            self.cells[self.at] = value

    def whole(destination: Pointer, source: Pointer, count: int, _mode: str) -> None:
        assert source.at % width == 0
        for lane in range(count // 2):
            (destination + lane).store((source + lane).load())

    namespace: dict[str, Any] = {
        "cutlass": SimpleNamespace(
            range_constexpr=range, Int32=Int32, const_expr=lambda value: value
        ),
        "cute": SimpleNamespace(assume=lambda value, divby: value),
        "prims": SimpleNamespace(cp_async_shared_global=whole),
    }
    for function in (_elements_as, _copy_elements, _cute_resident_copy_async):
        definition = ast.parse(inspect.getsource(function)).body[0]
        assert isinstance(definition, ast.FunctionDef)
        definition.decorator_list = []
        source = "from __future__ import annotations\n" + ast.unparse(definition)
        exec(source, namespace)
    element = SimpleNamespace(width=16)
    namespace["_cute_resident_copy_async"](
        SimpleNamespace(iterator=Pointer(None), element_type=element),
        SimpleNamespace(iterator=Pointer(stage), element_type=element),
        Int32(offset),
        16,
        width,
        extent,
    )
    present = [at for at in range(offset, offset + width) if 0 <= at < extent]
    assert sorted(read) == present
    assert stage == {16 + at - offset: at for at in present}


@pytest.mark.parametrize(
    ("offset", "extent", "staged"),
    [
        ("cutlass.Int32(row) * 64 + cutlass.Int32(63 - r)", 4096, True),
        # The same separated runs of 4 floats: only copy them in packets
        # if each row starts at a multiple of 4 elements.
        ("cutlass.Int32(row * 4 + 32 * (r // 4) + _cute_python_mod(r, 4))", 4096, True),
        (
            "cutlass.Int32(row * 5 + 32 * (r // 4) + _cute_python_mod(r, 4))",
            4096,
            False,
        ),
        # A uniform float inside a cast need not give an aligned base,
        # even when the coefficient in front of it is a whole packet.
        (
            (
                "cutlass.Int32(4 * shift) + cutlass.Int32(row) * 64 + "
                "cutlass.Int32(32 * (r // 4) + _cute_python_mod(r, 4))"
            ),
            4096,
            False,
        ),
        (
            (
                "cutlass.Int32(cutlass.Int64(4 * shift)) + "
                "cutlass.Int32(32 * (r // 4) + _cute_python_mod(r, 4))"
            ),
            4096,
            False,
        ),
        # The copies' offsets are Int32: no row part of 64 bits.
        ("cutlass.Int64(row) * 64 + cutlass.Int32(63 - r)", 4096, False),
        # A tensor with elements that no Int32 names, or of unknown length.
        ("cutlass.Int32(row) * 64 + cutlass.Int32(63 - r)", 2**31, False),
        ("cutlass.Int32(row) * 64 + cutlass.Int32(63 - r)", None, False),
    ],
)
def test_window_offsets_are_int32_and_packed_bases_aligned(
    offset: str, extent: int | None, staged: bool
) -> None:
    load = ast.parse(f"(x.iterator + {offset}).load()", mode="eval").body
    assert isinstance(load, ast.Call)
    context = ResidentPassContext(
        tensor_dtypes={"x": "cutlass.Float32"},
        rename_groups={},
        disjoint_pairs=set(),
        uniform_names={"shift"},
        new_var=str,
        tensor_alignments={"x": 16},
        tensor_extents={} if extent is None else {"x": extent},
    )
    layout = SimpleNamespace(index_name="r", feature_extent=64)
    access = _window_access(
        load,
        {},
        cast("ResidentReductionLayout", layout),
        "row",
        context,
    )
    assert (access is not None) is staged


@pytest.mark.parametrize(
    ("offset", "window"),
    [
        # Runs of 62 of 64 elements, the row's part of the offset apart.
        ("64 * (r // 62) + _cute_python_mod(r, 62) + 1088 * row", (0, 1032)),
        # A reversed row, and one that starts inside a tensor.
        ("cutlass.Int32(row) * 1000 + (999 - r)", (0, 1000)),
        ("2 * row + (r + 13)", (8, 1008)),
        # (its last row starts below the tensor: ``_cute_resident_copy_async``)
        ("16259 - 1084 * row - r", (15256, 1008)),
        ("0 * row + 0 * r + r + pitch", (0, 1000)),
        # One element in four, some of each sector.
        ("4 * r + row", (0, 4000)),
        ("row * 1024 + (r ^ 1)", (0, 1000)),
        # The features' part depends on the row, or on a value of unknown range.
        ("r * row", None),
        ("r // row", None),
        ("order[r] + row", None),
        # Below the row's start, and past Int32.
        ("row - r", None),
        ("row + r * 4294967296", None),
        # A product that wraps on the way to a small value.
        ("row * 1024 + (r * 2147483647) // 2147483647 + 16", None),
        # A divisor that no integer of the DSL holds.
        ("row * 1024 + r // 18446744073709551617", None),
        # A divisor that is negative as an Int32.
        ("row * 1024 + (r + 16) // cutlass.Int32(2147483649) + 16", None),
        # A negative dividend.
        ("row * 1000 + (r - 5) // 3 + 8", None),
    ],
)
def test_the_window_that_the_features_read(
    offset: str, window: tuple[int, int] | None
) -> None:
    found = _window(offset, 1000, 2)
    assert (found and (found.first, found.count)) == window
    if found is not None:
        code = f"({found.base}) + {found.first} + ({found.position})"

        class Cutlass:
            Int32 = int

        for row in (0, 3):
            names = {
                "row": row,
                "pitch": 512,
                "cutlass": Cutlass,
                "_cute_python_mod": operator.mod,
            }
            for r in range(1000):
                assert eval(code, names | {"r": r}) == eval(offset, names | {"r": r})
                assert 0 <= eval(found.position, names | {"r": r}) < found.count


def test_a_row_of_any_length_has_seeds() -> None:
    # A line of 128 bytes a thread, then a sector of 32: of four rows, of two and of one.
    assert _any_length_entries(5000, 2) == [
        (32, 256, 1, 4, "pipelined"),
        (32, 128, 1, 2, "pipelined"),
        (32, 64, 1, 1, "pipelined"),
        (32, 1024, 1, 4, "pipelined"),
        (32, 512, 1, 2, "pipelined"),
        (32, 256, 1, 1, "pipelined"),
        (32, 256, 1, 1, "resident"),
        (32, 64, 1, 1, "resident"),
    ]
    # No more threads than a CTA has, and no fewer than a warp.
    assert max(entry[1] for entry in _any_length_entries(10000, 4)) == 1024
    assert min(entry[1] for entry in _any_length_entries(70, 4)) == 32
    # 32 bytes of four rows would take 1024 threads for these: more than the features.
    assert max(entry[1] for entry in _any_length_entries(1000, 8)) == 512
    # Rows of up to 32 have faster layouts than a stage.
    assert _any_length_entries(32, 4) == []


# Rows that packets tile (1024), rows of which they leave a rest (48, 70, 100, 1000), one
# that no entry of the lattice takes in packets (64), and one that no async copy moves, of
# an odd number of bf16 values (165).
@pytest.mark.parametrize(
    ("name", "hidden"),
    [
        ("_centered_rows", 64),
        ("_centered_rows", 70),
        ("_centered_rows", 1000),
        ("_centered_rows", 1024),
        ("_short_rows", 48),
        ("_short_rows", 100),
        ("_short_rows", 165),
    ],
)
def test_the_seeds_render(name: str, hidden: int) -> None:
    bound = _bind(name, hidden)
    spec = bound.config_spec
    # One seed of each schedule and layout.
    layouts = {
        tuple(
            str(seed.config[key])
            for key in ("cute_reduction_schedule", "num_threads", "cute_vector_widths")
        ): seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_reduction_schedule") in ("pipelined", "resident")
    }
    assert layouts
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in layouts.values():
            assert "resident_state" in bound.to_code(spec.normalized_config(seed))


def _tile_sums(x: torch.Tensor, form: hl.constexpr) -> tuple[torch.Tensor, ...]:
    """Two sums over the rows of each tile, whose length the config decides."""
    n = hl.specialize(x.size(1))
    size = hl.register_block_size(x.size(0))
    blocks = (x.size(0) + size - 1) // size
    out = torch.empty_like(x)
    both = x.new_empty([2, blocks, n], dtype=torch.float32)
    first = x.new_empty([blocks, n], dtype=torch.float32)
    second = x.new_empty([blocks, n], dtype=torch.float32)
    for tile in hl.tile(x.size(0), block_size=size):
        left = hl.zeros([n], dtype=torch.float32)
        right = hl.zeros([n], dtype=torch.float32)
        for row in hl.tile(tile.begin, tile.end):
            values = x[row, :].to(torch.float32)
            centered = values - values.mean(-1, keepdim=True)
            if form == "stored first":
                out[row, :] = (centered * centered).to(x.dtype)
            left = left + (centered * values).sum(0)
            right = right + values.sum(0)
            if form != "stored first":
                out[row, :] = (centered * centered).to(x.dtype)
        if form == "halves":
            both[0, tile.id, :] = left
            both[1, tile.id, :] = right
        else:
            first[tile.id, :] = left
            second[tile.id, :] = right
    return out, both, first, second


def _exchanged_tile_sums(
    x: torch.Tensor, cells: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row reads the element that another row of its tile has exchanged."""
    n = hl.specialize(x.size(1))
    size = hl.register_block_size(x.size(0))
    sums = x.new_empty([(x.size(0) + size - 1) // size, n], dtype=torch.float32)
    for tile in hl.tile(x.size(0), block_size=size):
        total = hl.zeros([n], dtype=torch.float32)
        for row in hl.tile(tile.begin, tile.end):
            values = x[row, :]
            hl.atomic_xchg(cells, [row], values.sum(-1))
            out[row] = cells[row.begin + row.end - 1 - row.index]
            total = total + values.sum(0)
        sums[tile.id, :] = total
    return sums


def _viewed_tile_sums(source: torch.Tensor) -> torch.Tensor:
    """The sums of the tiles of rows that the host code cuts its argument into."""
    x = source.view(-1, 2048)
    size = hl.register_block_size(x.size(0))
    out = x.new_empty([(x.size(0) + size - 1) // size, 2048], dtype=torch.float32)
    for tile in hl.tile(x.size(0), block_size=size):
        total = hl.zeros([2048], dtype=torch.float32)
        for row in hl.tile(tile.begin, tile.end):
            values = x[row, :]
            total = total + (values - values.mean(-1, keepdim=True)).sum(0)
        out[tile.id, :] = total
    return out


def _split_sums(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The sums of each split go into the halves of one tensor."""
    splits, rows, n = x.shape
    n = hl.specialize(n)
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    both = torch.empty([2, splits, n], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        left = hl.zeros([tile_s, n], dtype=torch.float32)
        right = hl.zeros([tile_s, n], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            values = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = (values * values).sum(-1)
            left = left + values.sum(1)
            right = right + (values * values).sum(1)
        both[0, tile_s, :] = left
        both[1, tile_s, :] = right
    return norm, both


def _known_split_sums(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The rows of a split are a number in the code, whatever ``static_shapes`` says."""
    splits, rows, n = x.shape
    rows, n = hl.specialize((rows, n))
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, n], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        total = hl.zeros([tile_s, n], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            values = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = (values * values).sum(-1)
            total = total + values.sum(1)
        partial[tile_s, :] = total
    return norm, partial


# (of rows that no thread holds one value of: those have a plain seed as well)
_BOTH = {"pipelined", "resident"}


def _staged_seeds(
    kernel: Any, args: tuple[object, ...], static: bool
) -> tuple[Any, list[helion.Config]]:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = helion.kernel(
            kernel,
            backend="cute",
            static_shapes=static,
            autotune_effort="none",
            ignore_warnings=[exc.TensorOperationInWrapper],
        ).bind(args)
        return bound, [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_reduction_schedule") in _BOTH
        ]


@pytest.mark.parametrize(
    ("kernel", "args", "static", "schedules"),
    [
        (_tile_sums, (torch.empty(300, 1000), "plain"), True, _BOTH),
        (_tile_sums, (torch.empty(300, 2048), "plain"), False, _BOTH),
        # The config decides how far apart the halves of the sums are.
        (_tile_sums, (torch.empty(300, 1000), "halves"), True, set()),
        (_split_sums, (torch.empty(30, 4, 1000),), True, _BOTH),
        # There is no second row to fetch ahead of the first.
        (_tile_sums, (torch.empty(1, 1000), "plain"), True, {"resident"}),
        # An async copy moves 4 bytes or more: from a row that starts 2 bytes past them it
        # moves none, nor from a view of an argument, of which the lowering knows nothing.
        (
            _tile_sums,
            (torch.empty(300001, dtype=torch.bfloat16)[1:].view(300, 1000), "plain"),
            True,
            {"resident"},
        ),
        (_viewed_tile_sums, (torch.empty(300 * 2048),), True, {"resident"}),
        # A number of rows that the code computes from a tensor of each call has no bound.
        (_viewed_tile_sums, (torch.empty(300 * 2048),), False, set()),
        (_split_sums, (torch.empty(30, 4, 2048),), False, set()),
        (_known_split_sums, (torch.empty(30, 4, 2048),), False, _BOTH),
    ],
)
def test_no_seed_stages_what_the_lowering_does_not_know(
    kernel: Any, args: tuple[object, ...], static: bool, schedules: set[str]
) -> None:
    bound, seeds = _staged_seeds(kernel, args, static)
    layouts = {
        (seed.config["cute_reduction_schedule"], str(seed.config["num_threads"])): seed
        for seed in seeds
    }
    assert {schedule for schedule, _threads in layouts} == schedules
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in layouts.values():
            code = bound.to_code(bound.config_spec.normalized_config(seed))
            assert "resident_state" in code


def test_no_thread_runs_rows_that_exchange_elements() -> None:
    """The seeds with one column a thread walk their rows one after another."""
    args = torch.empty(256, 64), torch.empty(256), torch.empty(256)
    bound, staged = _staged_seeds(_exchanged_tile_sums, args, True)
    assert not staged
    for seed in bound.config_spec.compiler_seed_configs:
        assert seed.config["block_sizes"][1] == 1


def test_no_seed_stages_with_wide_indices() -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = helion.kernel(
            _tile_sums,
            backend="cute",
            index_dtype=torch.int64,
            autotune_effort="none",
            ignore_warnings=[exc.TensorOperationInWrapper],
        ).bind((torch.empty(300, 2048), "plain"))
    assert not any(
        seed.config.get("cute_reduction_schedule") in _BOTH
        for seed in bound.config_spec.compiler_seed_configs
    )


def test_a_deep_group_of_four_rows_fits_the_shared_memory() -> None:
    """Four slots of four rows of 4096 fp32 values are 256 KB: more than there is."""
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM, num_sm=148):
        bound, seeds = _staged_seeds(
            _tile_sums, (torch.empty(256, 4096), "plain"), True
        )
        deep = [s for s in seeds if s.config.get("cute_reduction_pipeline_depth") == 4]
        assert deep
        for seed in deep:
            bound.to_code(bound.config_spec.normalized_config(seed))


@pytest.mark.parametrize(
    ("form", "dtype", "packed"),
    [
        ("plain", torch.float32, True),
        ("plain", torch.bfloat16, True),
        # The lowering packs no product that a wider type holds.
        ("plain", torch.float64, False),
        ("stored first", torch.float32, False),
    ],
)
def test_a_packed_output_is_the_end_of_its_row(
    form: str, dtype: torch.dtype, packed: bool
) -> None:
    """Of a row that updates its sums behind the store of its product there is none."""
    x = torch.empty(300, 1024, dtype=dtype)
    bound, seeds = _staged_seeds(_tile_sums, (x, form), True)
    seeds = [seed for seed in seeds if seed.config.get("cute_reduction_pack_output")]
    assert bool(seeds) is packed
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in seeds:
            code = bound.to_code(bound.config_spec.normalized_config(seed))
            assert "mul_packed_f32x2" in code


def _expected(name: str, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    if name == "_centered_rows":
        grad, x, weight, scale = args
        g, x_hat = grad.float(), x * scale[..., None]
        weighted = g * weight
        centered = weighted - weighted.mean(-1, keepdim=True)
        dot = (centered * x_hat).mean(-1)
        return (
            (centered - x_hat * dot[..., None]).to(grad.dtype),
            centered,
            dot,
            torch.stack([(g * x_hat).sum(1), centered.sum(1)]),
        )
    if name == "_short_rows":
        x = args[0].float()
        return x.sum(-1), x.sum(1)
    if name == "_spread_sums":
        (x,) = args
        return x - x.sum(-1, keepdim=True) * 0.5, x.sum(1)
    if name == "_masked_rows":
        x, mask, scale = args
        row = x * scale[..., None].float()
        return torch.where(mask, row - row.sum(-1, keepdim=True), 0.0), row.sum(1)
    if name == "_multiplied_rows":
        x, y = args
        row = x.float() * y.float()
        return row - row.sum(-1, keepdim=True), row.sum(1)
    if name == "_row_moments":
        x = args[0].float()
        return x.sum(-1), (x * x).sum(-1), x.sum(1)
    if name == "_last_rows":
        (x,) = args
        return x[:, -1] - x[:, -1].sum(-1, keepdim=True), x.sum(1)
    if name == "_bounded_rows":
        (x,) = args
        return x - (x / (1 + x.abs())).sum(-1, keepdim=True), x.sum(1)
    if name == "_activated_rows":
        (x,) = args
        size = torch.copysign(torch.hypot(x, 2.0 * x), x) + torch.abs(x)
        size = size + torch.nn.functional.gelu(x)
        size = size + torch.nn.functional.softplus(torch.fmax(x, 0.5 * x))
        size = size + torch.nn.functional.elu(x) + torch.erfc(x)
        values = size * size.mean(-1, keepdim=True)
        return values, values.sum(1)
    if name == "_composed_rows":
        (value,) = args
        value = torch.logaddexp(torch.maximum(value, -value), 0.5 * value)
        value = torch.logaddexp(torch.maximum(value, 1.0 - value), 0.5 * value)
        value = torch.nn.functional.silu(value) - torch.tanh(value)
        value = value * value.mean(-1, keepdim=True)
        return value, value.sum(1)
    if name == "_dropped_rows":
        (x,) = args
        rows = torch.arange(_SPLITS * _ROWS, device=x.device).view(_SPLITS, _ROWS, 1)
        return torch.where(rows % 3 == 0, x, x - x.sum(-1, keepdim=True)), x.sum(1)
    if name == "_looked_up_rows":
        x, table, ids = args
        row = x + table[ids]
        return row - row.sum(-1, keepdim=True), row.sum(1)
    if name == "_permuted_rows":
        x, flat = args
        values = flat.view(5, _SPLITS, _ROWS, -1).movedim(0, 2).flatten(2).float()
        product = values * x
        return values - product.sum(-1, keepdim=True), product.sum(1)
    x, flat, weight = args
    hidden = x.shape[-1]
    column = torch.arange(hidden, device=x.device)
    column = _RUN * (column // _KEPT) + column % _KEPT
    rows = torch.arange(_SPLITS * _ROWS, device=x.device).view(_SPLITS, _ROWS, 1)
    if name == "_padded_rows":
        values = flat[column + _pitch(name, hidden) * rows].float()
    else:
        values = flat[flat.numel() - 1 - column - _pitch(name, hidden) * rows].float()
    product = values * x
    return values - (product * weight).sum(-1, keepdim=True), product.sum(1)


# The schedules over rows that whole steps of the threads fill (1024), rows
# that end in a step only some threads have (1000, 96), and a row shorter than
# the threads' packets (70): one row at a time, groups that the five rows of a
# split end inside of, a deeper stage, and each place a row-invariant load can
# wait in.  Then rows that a loaded index names, and rows that store over each
# other, on one warp and on two; and padded rows: a window of whole copies
# (1000), one whose last copy ends past the tensor (1001), one whose first one
# starts below it (reversed), a group of rows, and the loads without a stage.
# The moments of 100 bf16 values leave half a packet next to inf padding.
# Chunk-first rows use 8 bf16 values per copy in a partial row group and
# 4 fp32 values per copy in runs that are not multiples of 8 elements.
# Then a row's sum that reads the magnitudes of its features, and a condition on
# the row's index that a group of rows computes again behind the row's sum.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("name", "hidden", "threads", "vec", "knobs"),
    [
        ("_centered_rows", 1024, 64, 4, {}),
        ("_centered_rows", 1024, 64, 4, {"rows": 2, "reload": "auto"}),
        (
            "_centered_rows",
            1024,
            64,
            4,
            {"rows": 2, "cute_reduction_repeated_loads": "block"},
        ),
        (
            "_centered_rows",
            1000,
            64,
            4,
            {"reload": "auto", "cute_reduction_repeated_loads": "block"},
        ),
        (
            "_centered_rows",
            1024,
            64,
            8,
            {"schedule": "resident", "cute_reduction_repeated_loads": "block"},
        ),
        (
            "_centered_rows",
            1024,
            64,
            4,
            {"rows": 2, "cute_reduction_row_values": "register"},
        ),
        ("_centered_rows", 96, 32, 8, {"cute_reduction_row_values": "register"}),
        (
            "_centered_rows",
            1024,
            64,
            8,
            {"rows": 3, "cute_reduction_pipeline_depth": 4},
        ),
        ("_centered_rows", 1024, 64, 8, {"schedule": "resident", "reload": "gmem"}),
        ("_centered_rows", 1000, 64, 4, {"rows": 2, "reload": "gmem"}),
        ("_centered_rows", 1000, 256, 4, {"schedule": "resident", "rows": 2}),
        (
            "_centered_rows",
            1000,
            64,
            4,
            {"rows": 2, "cute_reduction_row_schedule": "serial"},
        ),
        ("_centered_rows", 96, 32, 8, {"rows": 4}),
        ("_centered_rows", 70, 32, 4, {"rows": 2}),
        ("_row_moments", 100, 32, 8, {"rows": 2}),
        ("_permuted_rows", 120, 32, 4, {"rows": 2}),
        ("_permuted_rows", 60, 32, 2, {}),
        ("_padded_rows", 1000, 64, 8, {}),
        ("_padded_rows", 1001, 64, 8, {}),
        ("_reversed_rows", 1000, 64, 8, {}),
        ("_padded_rows", 1024, 256, 4, {"rows": 2}),
        ("_padded_rows", 1000, 64, 4, {"schedule": "resident"}),
        ("_looked_up_rows", 1024, 64, 4, {"rows": 2}),
        ("_bounded_rows", 1024, 64, 4, {"rows": 2}),
        ("_activated_rows", 1024, 64, 4, {"rows": 2}),
        ("_activated_rows", 1000, 64, 4, {"reload": "gmem"}),
        ("_composed_rows", 1024, 64, 4, {"rows": 2}),
        ("_dropped_rows", 1024, 64, 4, {"rows": 2}),
        ("_dropped_rows", 1024, 64, 4, {"schedule": "resident", "rows": 3}),
        ("_masked_rows", 1024, 64, 4, {"schedule": "resident"}),
        ("_masked_rows", 1000, 64, 4, {"cute_reduction_row_schedule": "serial"}),
        (
            "_masked_rows",
            1024,
            64,
            4,
            {"rows": 2, "cute_reduction_row_schedule": "serial_deferred"},
        ),
        ("_spread_sums", 1024, 64, 4, {"rows": 2}),
        ("_spread_sums", 1000, 64, 4, {"schedule": "resident"}),
        # A packet wider than a thread's part of the row.
        ("_last_rows", 1024, 256, 8, {}),
        ("_last_rows", 96, 32, 4, {}),
        ("_last_rows", 1024, 64, 4, {"schedule": "resident"}),
    ],
)
def test_sweeps_match_eager(
    name: str, hidden: int, threads: int, vec: int, knobs: dict[str, Any]
) -> None:
    args = _args(name, hidden, DEVICE)
    bound = _KERNELS[name].bind(args)
    config = _config(bound, threads, vec, **knobs)
    code = bound.to_code(config)
    assert "resident_state" in code
    if name in ("_padded_rows", "_reversed_rows", "_permuted_rows"):
        staged = knobs.get("schedule") != "resident"
        assert ("_cute_resident_copy_async(flat" in code) is staged
    _assert_matches_eager(bound, config, name, args)


def _assert_matches_eager(
    bound: BoundKernel, config: helion.Config, name: str, args: tuple[torch.Tensor, ...]
) -> None:
    outputs = bound.compile_config(config)(*args)
    for out, expected in zip(outputs, _expected(name, args), strict=True):
        assert out.dtype == expected.dtype and out.shape == expected.shape
        if name == "_row_moments" and out.shape == (_SPLITS, _ROWS):
            # The first row is all -0.0. assert_close ignores the sign.
            assert torch.signbit(out[0, 0]) == torch.signbit(expected[0, 0])
        lowp = out.dtype == torch.bfloat16
        torch.testing.assert_close(
            out.float(),
            expected.float(),
            rtol=2e-2 if lowp else 2e-4,
            atol=2e-2 if lowp else 2e-4,
        )


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("name", "hidden"),
    # A row of two types, one of bf16, and one of bf16 that no async copy moves.
    [("_centered_rows", 70), ("_short_rows", 100), ("_short_rows", 165)],
)
def test_the_seeds_of_a_row_of_any_length_match_eager(name: str, hidden: int) -> None:
    args = _args(name, hidden, DEVICE)
    bound = _KERNELS[name].bind(args)
    spec = bound.config_spec
    seeds = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_reduction_schedule") in ("pipelined", "resident")
    ]
    assert seeds
    for seed in seeds:
        _assert_matches_eager(bound, spec.normalized_config(seed), name, args)


def _weighted_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of rows whose weights the wrapper makes without naming their dtype."""
    splits, rows, hidden = x.shape
    weights = torch.full(x.shape, 0.7, device=x.device)
    sums = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            weight = weights[tile_s, tile_r, :].to(torch.float32)
            row = x[tile_s, tile_r, :] * weight
            sums[tile_s, tile_r] = torch.sum(row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return sums, partial


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_stage_holds_the_default_dtype_of_its_call() -> None:
    """A stage has the element type of the trace.  In a call under another default dtype
    the rows that the wrapper makes have another size, so that call binds again."""

    def kernel_with(**options: object) -> helion.Kernel:
        return helion.kernel(
            _weighted_rows,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[
                helion.exc.FastMathUnused,
                helion.exc.TensorOperationInWrapper,
            ],
            **options,
        )

    x = torch.ones(3, 5, 256, device=DEVICE)
    spec = kernel_with(autotune_effort="none").bind((x,)).config_spec
    seed = next(
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_reduction_schedule") == "pipelined"
    )
    kernel = kernel_with(config=spec.normalized_config(seed))
    default = torch.get_default_dtype()
    try:
        for dtype in (torch.float32, torch.float16):
            torch.set_default_dtype(dtype)
            weight = torch.tensor(0.7, dtype=dtype).item()
            sums, partial = kernel(x)
            torch.testing.assert_close(sums, torch.full_like(sums, 256 * weight))
            torch.testing.assert_close(partial, torch.full_like(partial, 5 * weight))
    finally:
        torch.set_default_dtype(default)
