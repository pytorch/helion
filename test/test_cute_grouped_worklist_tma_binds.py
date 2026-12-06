"""The no-autotuning default of a device-offset worklist on binds whose
TensorMaps the planner cannot build.

The device worklist loads A and the grouped weights and stores its output
through TensorMaps only. A bind that gives one of the three a layout no
TensorMap addresses (a base two bytes off a 16-byte boundary, rows one
element apart) makes the planner refuse every worklist config, so the
worklist heuristic must not seed such a bind, and must not promote a
worklist to the default a call without autotuning runs: that call has to
compile. That holds for a bind that is held: one whose host code is written
in the constructs that a bind's key holds. A bind whose host code makes an
operand or the destination (a copy, a view, a slice, a selection, an
operator's result) is not held, and has the default and the seeds it had.

The 256-row pair that the heuristic reopens on a 128-row buffer is a seed and
no default: a call without autotuning keeps the tile that it runs without
the worklist. It is reopened only where the worklist owns every effect of
its root loop (a statement beside the contraction is outside the worklist's
proofs; such a bind gets none of the seed families added here on any
buffer), and only in a kernel with static shapes: the Inductor lowering may
render a kernel without them for a graph that keeps a stride of the
destination symbolic, so such a kernel keeps its tile, its default and its
seeds. The worklists of a reopened bind read its layout as the source's
row loop did, in the type of the row indices, as every device worklist does.

What a bind is offered follows its index type, so every kernel that a test
binds names it, 32-bit row indices where a test is about no other, and none
takes the environment's (``HELION_INDEX_DTYPE``).
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
import ctypes
import dataclasses
import functools
import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test.cute_population_contracts import _target
from test.cute_population_contracts import tcgen05_mma_support

import helion
from helion._compiler._inductor.template_buffer import render_inductor_ast
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute.atomic_ops import _CUTE_WARP_FETCH_ADD_HELPER
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.cute_mma import _host_function_tma_proof_scope
from helion._compiler.cute.tcgen05.store_epilogue import (
    tcgen05_tma_store_destination_problems,
)
from helion._compiler.cute.tcgen05_config import surface
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipUnlessTcgen05RuntimeNPtx
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import marshal_grouped_raw_launch
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_device_layout import device_layout_table
from helion._testing.far_tensors import apart
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

WORKLIST = "tcgen05_grouped_static_persistent"
PREFIX_ADAPTIVE = "tcgen05_grouped_prefix_adaptive_n"

# One kernel per way an operand reaches the loop: the tile loop cannot be
# shared through a helper, and a host branch would merge its tensors.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _returned(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The masked device-offset worklist into its own output."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_times_one(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """A through a host product."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    scaled = a * 1
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(scaled, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _a_cloned(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """A through a host copy."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    copied = a.clone()
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(copied, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _weights_times_one(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The weights through a host product."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    scaled = weights * 1
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, scaled[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _weights_viewed(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The weights through a view."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    viewed = weights.view(groups, columns, reduction)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, viewed[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", index_dtype=torch.int32
)
def _into(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The same worklist into the caller's output."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _into_strided(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, flat: torch.Tensor
) -> torch.Tensor:
    """The same worklist into the caller's flat tensor, laid out by
    ``as_strided`` from the eighth element of its storage."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = flat.as_strided((rows, columns), (columns, 1), 8)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _into_sliced(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, flat: torch.Tensor
) -> torch.Tensor:
    """The same worklist into the caller's flat tensor from its ninth
    element on: 16 bytes past the input. The start goes through a builtin of
    numbers, which changes no tensor, like the language's own functions
    below it."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = flat[min(8, columns) :].view(rows, columns)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


def _eight() -> int:
    """A function of this module: neither a builtin nor the language's."""
    return 8


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _returned_behind_a_call(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``_returned`` with a call of ``_eight`` between the allocation of its
    output and the loop."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    _eight()
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@torch.library.custom_op(
    "helion_test_grouped_tma_binds::rows_of_external_memory", mutates_args=()
)
def _rows_of_external_memory(
    like: torch.Tensor, rows: int, columns: int
) -> torch.Tensor:
    """A host operator that returns memory of its own, which starts two
    bytes off a 16-byte boundary."""
    return _storage_at(rows * columns, 2).view(rows, columns)


@_rows_of_external_memory.register_fake
def _rows_of_external_memory_fake(
    like: torch.Tensor, rows: int, columns: int
) -> torch.Tensor:
    """What a bind sees of it: a compact matrix at offset zero of a storage
    that no input owns."""
    return torch.empty((rows, columns), dtype=like.dtype, device=like.device)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _into_operator_result(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The same worklist into what a host operator returns."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.ops.helion_test_grouped_tma_binds.rows_of_external_memory(
        a, rows, columns
    )
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _returned_off(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """The same worklist into its own output, two bytes off a boundary."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    backing = torch.empty(rows * columns + 1, device=a.device, dtype=a.dtype)
    out = backing[1:].view(rows, columns)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _selected(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, select: int
) -> torch.Tensor:
    """The same worklist into one of two outputs of its own, the second two
    bytes off a boundary."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    if select > 0:
        out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    else:
        backing = torch.empty(rows * columns + 1, device=a.device, dtype=a.dtype)
        out = backing[1:].view(rows, columns)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    kept: torch.Tensor,
    other: torch.Tensor,
    statement: hl.constexpr,
    spelled: hl.constexpr,
) -> torch.Tensor:
    """``_returned`` with a statement beside the worklist. One that reads
    per-element tile coordinates: a copy of a column vector, with its tile
    or with the tile's index as the subscript, the column index itself, a
    print of the vector's elements or a prefetch of them. Or one that reads
    no coordinate at all: a store of a constant at a constant index.
    ``spelled`` writes the worklist's own column subscripts with the tile's
    index."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            if spelled:
                right = weights[group, column_tile.index, inner]
            else:
                right = weights[group, column_tile, inner]
            acc = torch.addmm(acc, left, right.T)
        hl.store(
            out,
            [row_indices, column_tile.index if spelled else column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
        if statement == "copy":
            kept[column_tile] = other[column_tile]
        elif statement == "copy by index":
            kept[column_tile.index] = other[column_tile.index]
        elif statement == "index":
            kept[column_tile] = (column_tile.index // 16).to(kept.dtype)
        elif statement == "print":
            hl.device_print("column ", kept[column_tile])
        elif statement == "prefetch":
            hl.prefetch(kept, [column_tile])
        elif statement == "constant store":
            kept[0] = 1
        elif statement == "atomic":
            hl.atomic_add(kept, [0], 1)
        elif statement == "tile print":
            hl.device_print("tile")
    return out


def _tensor(*shape: int, off: bool = False) -> torch.Tensor:
    """A BF16 tensor on a 16-byte boundary, or (``off``) two bytes past one."""
    count = math.prod(shape)
    raw = torch.empty(count + 16, dtype=torch.bfloat16)
    start = (-raw.data_ptr() % 16) // 2 + off
    tensor = raw[start : start + count].view(*shape)
    assert tensor.data_ptr() % 16 == 2 * off
    return tensor


def _storage_at(count: int, residue: int) -> torch.Tensor:
    """``count`` BF16 elements at offset zero of a storage that starts
    ``residue`` bytes past a 16-byte boundary."""
    room = bytearray(2 * count + 32)
    address = ctypes.addressof(ctypes.c_char.from_buffer(room))
    flat = torch.frombuffer(
        room, dtype=torch.bfloat16, offset=(residue - address) % 16, count=count
    )
    assert flat.storage_offset() == 0 and flat.data_ptr() % 16 == residue
    return flat


# name -> (kernel, tensors two bytes off a boundary)
FORMS: dict[str, tuple[helion.Kernel, frozenset[str]]] = {
    "returned, A off": (_returned, frozenset({"a"})),
    "returned, weights off": (_returned, frozenset({"weights"})),
    "caller's, A off": (_into, frozenset({"a"})),
    "caller's, weights off": (_into, frozenset({"weights"})),
    "caller's, output off": (_into, frozenset({"out"})),
    "caller's, A and output off": (_into, frozenset({"a", "out"})),
}


def _bind(
    rows: int,
    source: helion.Kernel,
    off: frozenset[str] = frozenset(),
    *,
    layout: torch.dtype = torch.int64,
    index: torch.dtype = torch.int32,
):
    """``source`` bound to a ``rows``-row buffer whose offsets have the type
    ``layout``, with row indices of the type ``index``."""
    args: tuple[torch.Tensor, ...] = (
        _tensor(rows, 256, off="a" in off),
        _tensor(4, 512, 256, off="weights" in off),
        torch.arange(5, dtype=layout) * (rows // 8),
    )
    if source is _into:
        args = (*args, _tensor(rows, 512, off="out" in off))
    kernel = helion.kernel(
        source.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=index,
    )
    return cpu_bind(kernel, args)


def _is_worklist(code: str) -> bool:
    """Whether ``code`` is the native device worklist (a scalar kernel
    records no launcher plan at all)."""
    return "_helion_cute_wrapper_plans" in code and any(
        plan.get("kind") == WORKLIST for plan in wrapper_plans(code)
    )


def _assert_default_is_the_row_tile(spec: helion.autotuner.ConfigSpec) -> None:
    """A 128-row bind whose default is not the 256-row pair: a tcgen05
    candidate still, with the dense planner's tile as its default, as before
    the worklist heuristic reopened the row tile."""
    assert spec.tcgen05.search_enabled
    default = spec.default_config()
    assert default.block_sizes == [64, 16, 16]
    assert default.get("tcgen05_grouped_mode") is None


def _leading_pair(bound: BoundKernel) -> helion.Config:
    """The N,M pair that leads the worklist seeds of a provable bind, as it
    is listed. A 256-row buffer reaches the pair's row tile by itself and
    has the pair promoted to its default. A 128-row buffer reaches it
    through the row tile that the heuristic reopened and has the pair for a
    seed alone: its default stays the tile that it runs without the
    worklist."""
    spec = bound.config_spec
    pair = spec.compiler_seed_configs[0]
    assert pair.block_sizes == [256, 128, 64]
    assert pair["tcgen05_grouped_mode"] == "worklist_nm"
    if spec.tcgen05.grouped_offset_m_pair_reopened:
        assert spec.compiler_default_config is None
        _assert_default_is_the_row_tile(spec)
    else:
        assert spec.compiler_default_config == pair
        assert spec.default_config().block_sizes == [256, 128, 64]
    return pair


# 12 cases: the six bind forms of the regression that are held (each operand
# off a boundary, for both output kinds, and the caller's output off one,
# alone and with A), at the two row counts that reach the worklist by
# different routes: 128 rows through the reopened 256-row tile, whose pair
# is a seed, and 256 rows through the tile the buffer already reaches, whose
# pair is the promoted default.
@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("name", FORMS)
def test_unprovable_bind_keeps_a_default_that_compiles(name: str, rows: int) -> None:
    source, off = FORMS[name]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        # What the bind runs without the worklist heuristic: neither the
        # reopened row tile nor any of its seeds.
        with (
            patch.object(surface, "expose_grouped_offset_m_pair"),
            patch.object(
                heuristics.CuteTcgen05GroupedWorklistHeuristic,
                "_seed_configs",
                return_value=[],
            ),
        ):
            before = _bind(rows, source, off).config_spec.default_config()
        bound = _bind(rows, source, off)
        spec = bound.config_spec
        facts = spec.tcgen05
        assert not facts.grouped_device_worklist_tma_provable
        # The operand proof covers A and the weights; the worklist's store
        # is the analysis's own fact.
        assert facts.matmul_inputs_tma_provable is (off == frozenset({"out"}))
        assert facts.matmul_operands_tma_provable is facts.matmul_inputs_tma_provable
        default = spec.default_config()
        assert default == before
        assert default.get("tcgen05_grouped_mode") is None
        assert default.block_sizes[0] == rows // 2
        assert not _is_worklist(bound.to_code(default))
        # No seed of the bind is a worklist, which the planner refuses.
        seeds = spec.compiler_seed_configs
        assert not any(seed.get("tcgen05_grouped_mode") for seed in seeds)
        # An explicit worklist request still reaches the planner's refusal.
        control = _into if source is _into else _returned
        pair = _leading_pair(_bind(rows, control))
        with pytest.raises(BackendUnsupported, match="TMA|TensorMap"):
            bound.to_code(pair)


@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("source", [_returned, _into], ids=["returned", "caller's"])
def test_provable_bind_keeps_its_worklist(source: helion.Kernel, rows: int) -> None:
    """The pair leads the seeds of a provable bind and compiles as the
    worklist. On a 256-row buffer it is the promoted default; on a 128-row
    buffer the default is the row tile, which is no worklist."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = _bind(rows, source)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_device_worklist_tma_provable
        assert spec.tcgen05.grouped_worklist_index_reach_proven
        assert spec.tcgen05.grouped_offset_m_pair_reopened is (rows == 128)
        assert _is_worklist(bound.to_code(_leading_pair(bound)))
        default = spec.default_config()
        assert (default.get("tcgen05_grouped_mode") == "worklist_nm") is (rows == 256)
        assert _is_worklist(bound.to_code(default)) is (rows == 256)


def test_seeds_of_a_fringe_bind_name_no_swizzle_for_two_n_peers() -> None:
    """The rows of a 128-row buffer do not fill the worklist's logical
    256-row tile, so two N peers run the split full/fringe scheduler there,
    which takes no L2 swizzle and no second panel width: codegen refuses
    both, and the repair returns such a sample to the plain pair. The M,N
    seeds of that bind name neither, because the seeds are also read as they
    are; a 256-row buffer keeps both. Asked for the list as it was (for a
    bind that keeps the plan it had), the family names them on the fringe as
    before."""
    swizzle = "tcgen05_l2_swizzle_size"
    alternate = "tcgen05_grouped_l2_swizzle_alternate"

    def pairs(bound: object) -> list[helion.Config]:
        return [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and seed.get("tcgen05_cluster_n") == 2
        ]

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        fringe = _bind(128, _returned)
        plain = pairs(fringe)
        assert plain
        assert all(
            seed.get(swizzle, 1) == 1 and alternate not in seed.config for seed in plain
        )
        assert _is_worklist(fringe.to_code(plain[0]))
        with pytest.raises(BackendUnsupported, match="edge/K-tail shapes requires"):
            fringe.to_code(helion.Config.from_dict({**plain[0].config, swizzle: 8}))
        whole = pairs(_bind(256, _returned))
        assert any(seed.get(swizzle, 1) > 1 for seed in whole)
        assert any(alternate in seed.config for seed in whole)
        established = heuristics._tcgen05_grouped_mn_device_tile_seeds(
            fringe.config_spec,
            groups=4,
            n=512,
            k=256,
            b_major="k",
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
            rows=128,
            established=True,
        )
        assert all(seed in established for seed in plain)
        assert any(
            seed.get("tcgen05_cluster_n") == 2 and seed.get(swizzle, 1) > 1
            for seed in established
        )


def test_one_group_of_padded_weights_gets_no_prefix_adaptive_recipe() -> None:
    """The recipes' own layout test asks ``is_contiguous()`` of the weights,
    which passes any stride of a dimension of one element: one group whose
    group stride is not the group's size. The planner asks compact storage of
    every worklist (``contiguous_b_grouped``), so such a bind got no seed but
    the recipes, and the first of them as a default that the planner
    refuses. (In a search that proposes the bounded D shift, which the
    recipes store through: the test opens that gate.)"""
    a, ends = _tensor(256, 256), torch.tensor([0, 256])
    kernel = helion.kernel(
        _returned.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    with (
        forbid_cuda_work(),
        _target(),
        mock_cuda_unavailable(),
        d_shift_proposals(),
    ):
        compact = cpu_bind(kernel, (a, _tensor(1, 1536, 256), ends))
        assert compact.config_spec.tcgen05.grouped_prefix_adaptive_n_search_enabled
        recipe = next(
            seed
            for seed in compact.config_spec.compiler_seed_configs
            if seed.get(PREFIX_ADAPTIVE) is True
        )
        padded = _spread((1, 1536, 256), (16, 256, 1))
        assert padded.is_contiguous()
        bound = cpu_bind(kernel, (a, padded, ends))
        spec = bound.config_spec
        facts = spec.tcgen05
        assert facts.grouped_prefix_adaptive_n_supported
        assert not facts.grouped_prefix_adaptive_n_search_enabled
        default = spec.default_config()
        assert default.get("tcgen05_grouped_mode") is None
        assert not _is_worklist(bound.to_code(default))
        assert not any(
            seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
        )
        # A recipe asked for directly still reaches the planner's refusal.
        with pytest.raises(BackendUnsupported, match="contiguous_b_grouped"):
            bound.to_code(recipe)


def test_one_group_of_padded_weights_out_of_reach_keeps_its_recipes() -> None:
    """The same weights in a kernel with one more argument, a vector that no
    statement reads. Within reach the bind gets no worklist seed and no
    recipe, as above. With the vector's elements 2**23 apart the bind has a
    tensor out of the reach of its row indices and keeps the plan it had:
    its seeds with the recipes among them, the recipes' key in its search,
    and the worklist default, which the planner refuses where it is
    compiled. (In a search that proposes the bounded D shift, as above.)"""
    a, ends = _tensor(256, 256), torch.tensor([0, 256])
    padded = _spread((1, 1536, 256), (16, 256, 1))
    kernel = helion.kernel(
        _beside.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )

    def bind(vector: torch.Tensor):
        other = torch.empty([512], dtype=torch.int32)
        return cpu_bind(kernel, (a, padded, ends, vector, other, "", False))

    with (
        forbid_cuda_work(),
        _target(),
        mock_cuda_unavailable(),
        d_shift_proposals(),
    ):
        near = bind(torch.empty([512], dtype=torch.int32)).config_spec
        assert near.tcgen05.grouped_prefix_adaptive_n_supported
        assert not near.tcgen05.grouped_prefix_adaptive_n_search_enabled
        assert not any(
            seed.get("tcgen05_grouped_mode") for seed in near.compiler_seed_configs
        )
        # (a vector that reports its elements 2**23 apart: the last of 512
        # lies past what 32-bit row indices reach from the first)
        far = apart(torch.empty([512], dtype=torch.int32), 1 << 23)
        bound = bind(far)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_prefix_adaptive_n_search_enabled
        assert any(
            seed.get(PREFIX_ADAPTIVE) is True for seed in spec.compiler_seed_configs
        )
        default = spec.default_config()
        assert default.get("tcgen05_grouped_mode") == "worklist_nm"
        with pytest.raises(BackendUnsupported, match="contiguous_b_grouped"):
            bound.to_code(default)


def _bind_off_at_launch(rows: int, form: str):
    args: tuple[object, ...] = (
        _tensor(rows, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * (rows // 8),
    )
    if form == "transposed":
        # Stored along M: consecutive rows are one element (two bytes) apart.
        out = _tensor(512, rows).T
    elif form == "spaced columns":
        # Every eighth column of a wider tensor: strides of 8,192 and 16
        # bytes.
        out = _tensor(rows, 8 * 512)[:, ::8]
    else:
        # One row for every row: a row stride of zero.
        out = _tensor(1, 512).expand(rows, 512)
    # (32-bit row indices, whatever ``HELION_INDEX_DTYPE`` says: under 64-bit
    # ones no bind is held, and each of these keeps the plan it had)
    kernel = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    return cpu_bind(kernel, (*args, out))


_UNADDRESSED = {
    "transposed": r"stride\(0\)=1",
    "spaced columns": r"stride\(1\)=8 \(columns that are not contiguous\)",
    "expanded": r"stride\(0\)=0 \(rows overlap\)",
}


@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("form", _UNADDRESSED)
def test_callers_output_that_no_group_map_addresses_keeps_a_default_that_compiles(
    form: str, rows: int
) -> None:
    """A caller's output whose own base and strides pass while a device
    worklist's store cannot address it. An output stored along M has a row
    stride of one element, and the worklist starts each group's TensorMap at
    the group's first row. That TensorMap addresses a row as consecutive
    elements and the rows as apart: columns 16 bytes apart and an expanded
    row have strides on the 16-byte grid, and the worklist's launch refuses
    both. Each bind has the fallback default, the one without the
    worklist's seeds (``before``), which compiles, and has no worklist seed.
    The outputs stored along M and of spaced columns had that default; the
    expanded output of 256 rows had a worklist default, promoted from its
    seeds. The worklist given explicitly is refused where it is compiled,
    by what the rows of a device worklist need."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with (
            patch.object(surface, "expose_grouped_offset_m_pair"),
            patch.object(
                heuristics.CuteTcgen05GroupedWorklistHeuristic,
                "_seed_configs",
                return_value=[],
            ),
        ):
            before = _bind_off_at_launch(rows, form).config_spec.default_config()
        bound = _bind_off_at_launch(rows, form)
        spec = bound.config_spec
        facts = spec.tcgen05
        assert facts.matmul_inputs_tma_provable
        assert not facts.grouped_device_worklist_tma_provable
        default = spec.default_config()
        assert default == before
        assert default.get("tcgen05_grouped_mode") is None
        assert default.block_sizes[0] == rows // 2
        assert not _is_worklist(bound.to_code(default))
        seeds = spec.compiler_seed_configs
        assert not any(seed.get("tcgen05_grouped_mode") for seed in seeds)
        # An explicit worklist request is refused where it is compiled: the
        # pair that leads the seeds of the same kernel on an output that a
        # worklist addresses.
        pair = _leading_pair(_bind(rows, _into, index=torch.int32))
        with pytest.raises(
            BackendUnsupported,
            match=f"TMA store cannot address out: {_UNADDRESSED[form]} ",
        ) as refused:
            bound.to_code(pair)
        # (what a device worklist's rows need)
        assert "apart that do not overlap, and contiguous columns" in str(refused.value)


def _flat_operands(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _tensor(rows, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * (rows // 8),
    )


def _immutable_input_seeds(
    spec: helion.autotuner.ConfigSpec,
) -> list[helion.Config]:
    """The N,M seeds of a bind on an immutable input descriptor: a one-CTA
    worklist, full-allocation A."""
    return [
        seed
        for seed in spec.compiler_seed_configs
        if heuristics._nm_seed_immutable_input_tile(seed) is not None
    ]


# name -> (the kernel, what it is given after A, the weights and the offsets,
# what the planner refuses its 256-row default by, where it does)
NOT_HELD: dict[
    str, tuple[helion.Kernel, Callable[[int], tuple[object, ...]], str | None]
] = {
    "A copied": (_a_cloned, lambda rows: (), "TMA|TensorMap"),
    "weights viewed": (_weights_viewed, lambda rows: (), "TMA|TensorMap"),
    "A times one": (_a_times_one, lambda rows: (), "TMA|TensorMap"),
    "weights times one": (_weights_times_one, lambda rows: (), "TMA|TensorMap"),
    "one of two outputs": (_selected, lambda rows: (1,), None),
    "own output off a boundary": (
        _returned_off,
        lambda rows: (),
        "TMA store cannot address out: storage_offset=1 ",
    ),
    "a slice of an argument": (
        _into_sliced,
        lambda rows: (_tensor(rows * 512 + 8),),
        None,
    ),
    "as_strided of an argument": (
        _into_strided,
        lambda rows: (_tensor(rows * 512 + 8),),
        None,
    ),
    "an operator's result": (_into_operator_result, lambda rows: (), None),
    "allocated ahead of a call": (_returned_behind_a_call, lambda rows: (), None),
}


# 20 cases: each construct off the list through which a regression of this
# module bound a worklist (an operand that the host code copies, views or
# computes; a destination that it selects, starts off a boundary, slices,
# restrides, takes from an operator or allocates ahead of a call), at the two
# row counts that reach the worklist by different routes.
@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("name", NOT_HELD)
def test_bind_that_is_not_held_has_what_it_had(name: str, rows: int) -> None:
    """A bind's key holds its host code where that is written in a closed
    list of constructs: sizes, tunables, an allocation of the kernel's own. A
    copy, a view, a slice, a selection, an operator's result and a call of a
    function of the user's are none of them, so the sizes, the strides and
    the storages of such a trace are no launch's, and the bind has the
    default and the seeds it has without what the worklist heuristic adds or
    takes away. A 128-row buffer has the tile's own default, which compiles,
    and no seed. A 256-row buffer has the promoted worklist for a default and
    worklists for seeds. That default compiles where the planner finds
    nothing against the trace (the launcher holds each launch of it to a
    TensorMap's requirements), and is refused where it does: no TensorMap is
    proved over an operand that the host code computes, and none addresses an
    output of the kernel's own one element into its storage. Nothing is
    added: no reopened pair, no flat warp field, and no N,M ring past seven
    stages, which is refused by name.

    A held bind's destination is an allocation that the bind recorded or an
    argument. These are neither: one of two tensors, a view of an argument,
    an operator's result, which may be memory of its own behind a fake at
    storage offset zero, an allocation ahead of a call of unknown
    effect."""
    source, more, refusal = NOT_HELD[name]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(source, (*_flat_operands(rows), *more(rows)))
        spec = bound.config_spec
        facts = spec.tcgen05
        assert not facts.grouped_worklist_index_reach_proven
        assert not facts.grouped_offset_m_pair_reopened
        assert not facts.grouped_warp_mma_search_supported
        default = spec.default_config()
        seeds = spec.compiler_seed_configs
        if rows == 128:
            _assert_default_is_the_row_tile(spec)
            assert seeds == []
            assert not _is_worklist(bound.to_code(default))
            return
        assert default.block_sizes == [256, 128, 64]
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert seeds
        assert all(seed.get("tcgen05_grouped_mode") for seed in seeds)
        assert all(
            seed["tcgen05_ab_stages"] <= 7
            for seed in seeds
            if seed.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
        )
        if refusal is None:
            assert _is_worklist(bound.to_code(default))
        else:
            with pytest.raises(BackendUnsupported, match=refusal):
                bound.to_code(default)
        # (a destination that no TensorMap addresses is refused by what is
        # known of it, where its store is compiled)
        ring = helion.Config.from_dict({**default.config, "tcgen05_ab_stages": 8})
        with pytest.raises(InvalidConfig, match="keeps the configs it had"):
            spec.normalize(ring)


@pytest.mark.parametrize("rows", [128, 256])
def test_destination_stored_along_m_keeps_a_default_that_compiles(rows: int) -> None:
    """A destination whose own base and strides pass while the store's
    address does not: a caller's output stored along M has a row stride of
    one element, and the worklist starts each group's TensorMap at the
    group's first row."""

    def bind() -> BoundKernel:
        # Stored along M: consecutive rows are one element (two bytes) apart.
        return cpu_bind(_into, (*_flat_operands(rows), _tensor(512, rows).T))

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with (
            patch.object(surface, "expose_grouped_offset_m_pair"),
            patch.object(
                heuristics.CuteTcgen05GroupedWorklistHeuristic,
                "_seed_configs",
                return_value=[],
            ),
        ):
            before = bind().config_spec.default_config()
        bound = bind()
        spec = bound.config_spec
        facts = spec.tcgen05
        assert facts.grouped_worklist_index_reach_proven
        assert facts.matmul_inputs_tma_provable
        assert not facts.grouped_device_worklist_tma_provable
        default = spec.default_config()
        assert default == before
        assert default.get("tcgen05_grouped_mode") is None
        assert default.block_sizes[0] == rows // 2
        assert not _is_worklist(bound.to_code(default))
        seeds = spec.compiler_seed_configs
        assert not any(seed.get("tcgen05_grouped_mode") for seed in seeds)
        # An explicit worklist request is refused where it is compiled.
        pair = _leading_pair(_bind(rows, _into))
        with pytest.raises(
            BackendUnsupported, match=r"TMA store cannot address out: stride\(0\)=1 "
        ):
            bound.to_code(pair)


def test_output_allocated_ahead_of_a_call_has_no_immutable_input_descriptor() -> None:
    """A call of unknown effect ends what the bind knows of every storage,
    the kernel's own allocations included: the callee may move a tensor that
    it reaches in place. An output that the kernel allocates ahead of such a
    call is no recorded allocation, so it is no proved fresh output, and the
    planner gives no N,M worklist an immutable input descriptor, whichever
    bind asks. The bind is not held (``NOT_HELD``) and keeps the list it
    had: the nine seeds of it on such a descriptor, which compiled while an
    output passed for fresh because no input owned its storage, are refused
    where they are compiled."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = _bind(256, _returned_behind_a_call)
        out = bound.host_function.local_types["out"].fake_value
        assert not bound.env.tensor_storage_is_compiler_allocated(out)
        spec = bound.config_spec
        assert len(spec.compiler_seed_configs) == 20
        refused = _immutable_input_seeds(spec)
        # (six one-CTA worklists and full-allocation A on three pairs)
        one_cta = [seed for seed in refused if seed["tcgen05_cluster_m"] == 1]
        pairs = [seed for seed in refused if seed not in one_cta]
        assert (len(one_cta), len(pairs)) == (6, 3)
        # One render for each refusal.
        with pytest.raises(BackendUnsupported, match="immutable full-allocation"):
            bound.to_code(one_cta[0])
        with pytest.raises(BackendUnsupported, match="full-allocation physical A"):
            bound.to_code(pairs[0])
        # The output of ``_returned`` is a recorded allocation: its bind
        # lists the nine, and more.
        allocated = _bind(256, _returned).config_spec
        assert all(seed in allocated.compiler_seed_configs for seed in refused)


def test_packed_input_past_the_index_domain_gets_no_seed_on_an_immutable_input() -> (
    None
):
    """The planner bounds a packed input behind an immutable descriptor to
    signed 32-bit element offsets, whatever the output: 131,072 rows of
    16,384 elements are 2**31 of them, one past the bound. The heuristic
    asks the same of its N,M seeds before it lists them. Given the analysis
    of a guarded bind with the row count and the reduction replaced, it
    keeps every seed one element inside the bound, and at the bound drops
    the seeds on an immutable input descriptor and no other."""
    calls = []
    keep = heuristics._nm_seeds_on_admitted_inputs

    def recorded(seeds, analysis):
        calls.append((list(seeds), analysis))
        return keep(seeds, analysis)

    with (
        forbid_cuda_work(),
        _target(),
        mock_cuda_unavailable(),
        patch.object(heuristics, "_nm_seeds_on_admitted_inputs", recorded),
    ):
        _bind(256, _into)
    seeds, analysis = calls[-1]
    assert analysis.immutable_inputs_proved
    immutable = [
        seed
        for seed in seeds
        if heuristics._nm_seed_immutable_input_tile(seed) is not None
    ]
    assert immutable and keep(seeds, analysis) == seeds

    def sized(rows: int, reduction: int):
        facts = analysis.seed_facts._replace(packed_m_hint=rows, k_hint=reduction)
        return dataclasses.replace(analysis, seed_facts=facts)

    assert keep(seeds, sized(131072, 16383)) == seeds
    assert keep(seeds, sized(131072, 16384)) == [
        seed for seed in seeds if seed not in immutable
    ]


@pytest.mark.parametrize(
    ("strides", "problems"),
    [
        ((512, 1), []),
        ((4096, 8), ["stride(1), symbolic (columns that are not contiguous)"]),
        ((513, 1), ["stride(0), symbolic (2 B modulo 16)"]),
    ],
)
def test_symbolic_destination_stride_is_judged_by_its_bound_facts(
    strides: tuple[int, int], problems: list[str]
) -> None:
    """A destination with a dynamic size has symbolic strides, of which the
    trace says nothing. The bound signature records of each stride whether
    it is one element and its byte residue, and the binding's dispatch
    guards hold every call to them: the grouped worklist's store check reads
    those facts, and judges nothing where the guards are dropped (the
    Inductor lowering) or for a dense store. No bind with a dynamic
    destination size is a worklist bind (the grouped proof matches static
    extents), so the check is asked directly, as the worklist's analysis
    asks it."""
    kernel = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    operands = (
        _tensor(256, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * 32,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = kernel._bind_isolated(
            (
                *(_graph_input(arg, False) for arg in operands),
                _spread((256, 512), strides),
            )
        )
        env = bound.env
        assert not any(
            seed.get("tcgen05_grouped_mode")
            for seed in bound.config_spec.compiler_seed_configs
        )
        (out,) = (
            fake
            for fake, source in env.input_sources.items()
            if getattr(source, "local_name", None) == "out"
        )
        assert not any(type(stride) is int for stride in out.stride()[:1])
        with _host_function_tma_proof_scope(env, bound.host_function):
            assert (
                tcgen05_tma_store_destination_problems(env, out, grouped_worklist=True)
                == problems
            )
            assert tcgen05_tma_store_destination_problems(env, out) == []
            with env.without_dispatch_guards(()):
                assert (
                    tcgen05_tma_store_destination_problems(
                        env, out, grouped_worklist=True
                    )
                    == []
                )


def _spread(shape: tuple[int, ...], strides: tuple[int, ...]) -> torch.Tensor:
    """An aligned BF16 tensor of ``shape`` laid out with ``strides``."""
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(shape, strides, strict=True)
    )
    return _tensor(extent).as_strided(shape, strides)


# name -> (the planner check the layout fails, A's strides, the weights').
# Every stride is a multiple of 16 bytes, so both pass the TensorMap proof.
NOT_COMPACT: dict[str, tuple[str, tuple[int, int], tuple[int, int, int]]] = {
    "A rows padded": ("contiguous_a_packed", (264, 1), (512 * 256, 256, 1)),
    "weight rows padded": ("contiguous_b_grouped", (256, 1), (512 * 264, 264, 1)),
    "weight groups padded": (
        "contiguous_b_grouped",
        (256, 1),
        (512 * 256 + 8, 256, 1),
    ),
    "every other group": ("contiguous_b_grouped", (256, 1), (2 * 512 * 256, 256, 1)),
}


# 8 cases: the four layouts at the two row counts of
# ``test_unprovable_bind_keeps_a_default_that_compiles``.
@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("name", NOT_COMPACT)
def test_aligned_bind_that_is_not_compact_keeps_a_default_that_compiles(
    name: str, rows: int
) -> None:
    """The planner takes the packed input and the grouped weights in compact
    storage only. Padded rows or groups pass the TensorMap proofs where each
    stride is a multiple of 16 bytes, and the worklist given to such a bind,
    for its default or for a seed, was one the planner refuses."""
    check, a_strides, weight_strides = NOT_COMPACT[name]
    args = (
        _spread((rows, 256), a_strides),
        _spread((4, 512, 256), weight_strides),
        torch.arange(5, dtype=torch.int64) * (rows // 8),
    )

    def bind():
        kernel = helion.kernel(
            _returned.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            index_dtype=torch.int32,
        )
        return cpu_bind(kernel, args)

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with (
            patch.object(surface, "expose_grouped_offset_m_pair"),
            patch.object(
                heuristics.CuteTcgen05GroupedWorklistHeuristic,
                "_seed_configs",
                return_value=[],
            ),
        ):
            before = bind().config_spec.default_config()
        bound = bind()
        spec = bound.config_spec
        facts = spec.tcgen05
        # The TensorMap proofs hold: the layout alone turns the worklist away.
        assert facts.matmul_inputs_tma_provable
        assert facts.grouped_device_worklist_tma_provable
        default = spec.default_config()
        assert default == before
        assert default.get("tcgen05_grouped_mode") is None
        assert default.block_sizes[0] == rows // 2
        assert not _is_worklist(bound.to_code(default))
        seeds = spec.compiler_seed_configs
        assert not any(seed.get("tcgen05_grouped_mode") for seed in seeds)
        # An explicit worklist request still reaches the planner's refusal,
        # by the check that the bind-time fact repeats.
        pair = _leading_pair(_bind(rows, _returned))
        with pytest.raises(BackendUnsupported, match=f"failed checks: .*{check}"):
            bound.to_code(pair)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _external(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """The worklist of host rows ``[group, start, valid rows, stored rows]``."""
    rows, reduction = a.shape
    _, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64, 128)
    out = torch.empty([rows, columns], dtype=a.dtype, device=a.device)
    for work_tile, row_tile, column_tile in hl.tile(
        [worklist.size(0), 256, columns], block_size=[1, block_m, block_n]
    ):
        work = work_tile.begin
        group = worklist[work, 0]
        start = worklist[work, 1]
        valid = worklist[work, 2]
        stored = worklist[work, 3]
        local = row_tile.index
        row_indices = start + local
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=(local < valid)[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=(local < stored)[:, None],
        )
    return out


# (a host worklist is seeded and promoted on the validated CuTe DSL release
# alone: on another, neither bind has a worklist to keep or to lose)
@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize("compact", [True, False])
def test_host_worklist_bind_that_is_not_compact_keeps_a_default_that_compiles(
    compact: bool,
) -> None:
    """The planner asks compact storage of the host worklist's operands as
    well."""
    args = (
        _tensor(512, 256) if compact else _spread((512, 256), (264, 1)),
        _tensor(4, 512, 256),
        torch.tensor([[g, g * 128, 128, 128] for g in range(4)], dtype=torch.int32),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        # (row indices as wide as the worklist's int32 rows, whatever
        # ``HELION_INDEX_DTYPE`` says: no worklist is planned over a layout
        # narrower than the row indices)
        kernel = helion.kernel(
            _external.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            index_dtype=torch.int32,
        )
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        default = spec.default_config()
        assert (default.get("tcgen05_grouped_mode") == "worklist_nm") is compact
        assert _is_worklist(bound.to_code(default)) is compact
        seeds = spec.compiler_seed_configs
        assert any(seed.get("tcgen05_grouped_mode") for seed in seeds) is compact


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _external_into(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_external`` into the caller's ``out``."""
    _, reduction = a.shape
    _, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64, 128)
    for work_tile, row_tile, column_tile in hl.tile(
        [worklist.size(0), 256, columns], block_size=[1, block_m, block_n]
    ):
        work = work_tile.begin
        group = worklist[work, 0]
        start = worklist[work, 1]
        valid = worklist[work, 2]
        stored = worklist[work, 3]
        local = row_tile.index
        row_indices = start + local
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=(local < valid)[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=(local < stored)[:, None],
        )
    return out


# (the heuristic seeds a host worklist on the validated CuTe DSL release alone)
@skipUnlessTcgen05RuntimeNPtx
def test_host_worklist_over_rows_that_overlap_keeps_what_it_had() -> None:
    """Rows that overlap are judged of a device worklist, whose launch
    refuses them. A worklist whose rows the host gives keeps what it had
    over them, where it is bound, where a config is compiled and at its
    launch.

    Over 352 columns, no whole number of column tiles, the device builds
    each group's descriptor: no default and no seed names the worklist
    there, over compact rows or over rows 16 bytes apart, and a config that
    names it compiles over both. Its launch asks nothing of the rows, and
    an output of two dimensions, as every launch of a kernel that builds
    its descriptors on the device. Over 512 columns the worklist maps the
    whole destination with one fixed descriptor, which refuses such rows as
    it did, for the rows it maps."""
    a = _tensor(512, 256)
    worklist = torch.tensor(
        [[g, g * 128, 128, 128] for g in range(4)], dtype=torch.int32
    )

    def bind(out: torch.Tensor):
        # (32-bit row indices, in which the schedule reads the int32 worklist)
        kernel = helion.kernel(
            _external_into.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            index_dtype=torch.int32,
        )
        return cpu_bind(kernel, (a, _tensor(4, out.size(1), 256), worklist, out))

    def launch(plans: list[dict[str, object]], output: torch.Tensor) -> None:
        """A raw launch of ``plans`` on ``output``, under a stand-in for the
        schedule that the host builds: its four groups of 128 rows end at
        row 512, and the last starts at row 384."""
        (grouped,) = (plan for plan in plans if plan["kind"] == WORKLIST)
        (store,) = (plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
        arguments = {
            grouped["layout_idx"]: worklist,
            grouped["lhs_idx"]: a,
            grouped["rhs_idx"]: _tensor(4, 352, 256),
            store["d_idx"]: output,
        }
        marshal_grouped_raw_launch(
            plans,
            [arguments[index] for index in range(4)],
            host_schedule=(512, 352, 384),
        )

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        named = bind(_tensor(512, 512)).config_spec.default_config()
        assert named["tcgen05_grouped_mode"] == "worklist_nm"
        for row_stride in (352, 8):
            out = _spread((512, 352), (row_stride, 1))
            bound = bind(out)
            spec = bound.config_spec
            assert spec.tcgen05.grouped_device_worklist_tma_provable
            assert not any(
                config.get("tcgen05_grouped_mode")
                for config in (spec.default_config(), *spec.compiler_seed_configs)
            )
            plans = wrapper_plans(bound.to_code(named))
            (grouped,) = (plan for plan in plans if plan["kind"] == WORKLIST)
            assert grouped["dynamic_d_tensormap"] is True
            assert "device_split_sizes" not in grouped
            # What the launch of that plan asks of the output: nothing of its
            # rows; and two dimensions, by the descriptors' own validation,
            # since the kernel starts each group's descriptor along the
            # first axis of the tensor it is given.
            launch(plans, out)
            for shape in ((512, 352, 1), (1, 352, 1), (512 * 352,)):
                with pytest.raises(BackendUnsupported, match="of two dimensions"):
                    launch(plans, torch.empty(shape, dtype=out.dtype))
        # Every eighth column of a wider tensor is refused of it as before:
        # the refusal names what such a worklist's rows need, and rows that
        # do not overlap are not among it.
        with pytest.raises(
            BackendUnsupported,
            match=r"cannot address out: stride\(1\)=8 \(columns that are not "
            r"contiguous\) .*apart and contiguous columns\)",
        ):
            bind(_tensor(512, 8 * 352)[:, ::8]).to_code(named)
        overlapping = bind(_spread((512, 512), (8, 1)))
        assert (
            overlapping.config_spec.default_config().get("tcgen05_grouped_mode") is None
        )
        with pytest.raises(
            BackendUnsupported, match="the fixed descriptor maps rows 512 apart"
        ) as refused:
            overlapping.to_code(named)
        assert "rows overlap" not in str(refused.value)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _static_layout(
    a: torch.Tensor,
    weights: torch.Tensor,
    layout: torch.Tensor,
    widths: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """A static layout: ``layout`` names the group of every row, and a
    group's columns end at its entry of ``widths``. The store keeps what
    ``out`` held past the rows and the columns of a group."""
    rows, reduction = a.size()
    _, columns, _ = weights.size()
    for row_tile, column_tile in hl.tile([rows, columns]):
        group = layout[row_tile.begin]
        safe = torch.where(group >= 0, group, 0)
        in_group = layout[row_tile] == safe
        in_width = column_tile.index < widths[safe]
        valid = in_group[:, None] & in_width[None, :]
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction):
            acc = torch.addmm(
                acc, a[row_tile, inner], weights[safe, column_tile, inner].T
            )
        out[row_tile, column_tile] = torch.where(
            valid, acc.to(out.dtype), out[row_tile, column_tile]
        )
    return out


def _static_layout_render() -> tuple[list[dict[str, object]], dict[str, torch.Tensor]]:
    """The plans of ``_static_layout`` over two groups of 128 rows, 192 and
    160 columns wide, bound for BF16 and rendered under its static seed, and
    its tensors by role. Under the seed's 64-column tile the second group
    has a tail along N alone."""
    bf16 = torch.bfloat16
    tensors = {
        "a": torch.zeros((256, 192), dtype=bf16),
        "weights": torch.zeros((2, 192, 192), dtype=bf16),
        "layout": torch.arange(256, dtype=torch.int32) // 128,
        "widths": torch.tensor((192, 160), dtype=torch.int32),
        "out": torch.zeros((256, 192), dtype=bf16),
    }
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        # (the tails are read from the bound layout's values)
        bound = cpu_bind(_static_layout, tuple(tensors.values()))
        (static,) = (
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode") == "static"
        )
        assert static["block_sizes"] == [128, 64, 64]
        plans = wrapper_plans(bound.to_code(static))
    return plans, tensors


def test_static_layout_with_one_tail_launches_on_a_matrix() -> None:
    """A static layout whose groups have a tail in one direction alone names
    its output in two descriptors: a fixed one for the full tiles, and one
    that the device builds for the tail tiles, at each group's first row
    along the first axis of the tensor it is given. Its launch asks two
    dimensions of that output, as of every kernel that builds its
    descriptors on the device: the descriptors' own validation asks them of
    the one argument that every descriptor names, however many name it.

    Two groups of 128 rows, 192 and 160 columns wide, under a 64-column
    tile: the second group has a tail along N alone."""
    plans, tensors = _static_layout_render()
    (grouped,) = (plan for plan in plans if plan["kind"] == WORKLIST)
    (operands,) = (plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    stores = [plan for plan in plans if plan["kind"] == "tcgen05_d_tma"]
    assert grouped["dynamic_d_tensormap"] is True
    assert "direct_pointer_metadata" not in grouped
    assert "device_split_sizes" not in grouped
    assert len(stores) == 2
    (stored,) = {store["d_idx"] for store in stores}

    def launch(out: torch.Tensor) -> None:
        """Marshal a raw launch of the layout on its bound tensors and
        ``out``, under a stand-in for the schedule that the host builds: the
        row its groups end at, the columns of the wider and the first row of
        the last."""
        arguments = {
            grouped["layout_idx"]: tensors["layout"],
            operands["lhs_idx"]: tensors["a"],
            operands["rhs_idx"]: tensors["weights"],
            grouped["n_sizes_idx"]: tensors["widths"],
            stored: out,
        }
        marshal_grouped_raw_launch(
            plans,
            [arguments[index] for index in range(len(arguments))],
            host_schedule=(256, 192, 128),
        )

    bf16 = torch.bfloat16
    launch(tensors["out"])
    launch(torch.zeros((264, 200), dtype=bf16))
    with pytest.raises(BackendUnsupported, match="at least the rows and columns"):
        launch(torch.zeros((255, 192), dtype=bf16))
    for shape in ((1, 192, 1), (256, 192, 1), (256 * 192,)):
        with pytest.raises(BackendUnsupported, match="of two dimensions"):
            launch(torch.zeros(shape, dtype=bf16))


def test_compact_n_major_weights_keep_their_worklist() -> None:
    """The planner takes compact weights stored along N as well as along K:
    the pair of the reopened tile leads this 128-row bind's seeds and
    compiles as the worklist."""
    args = (
        _tensor(128, 256),
        _tensor(4, 256, 512).transpose(1, 2),
        torch.arange(5, dtype=torch.int64) * 16,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        kernel = helion.kernel(
            _returned.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            index_dtype=torch.int32,
        )
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_device_worklist_tma_provable
        assert spec.tcgen05.grouped_offset_m_pair_reopened
        assert _is_worklist(bound.to_code(_leading_pair(bound)))


def test_segmented_schedule_keeps_its_worklist_seeds() -> None:
    """The dense kernels' operand proof (``matmul_operands_tma_provable``)
    also asks their TensorMap store of the output. The persistent grouped
    example's segmented schedule fails that store proof while the planner
    builds its worklist; gated on that fact, the example lost every worklist
    seed. The gate reads the inputs' proof and the worklist's own store."""
    example = import_example("grouped_gemm").grouped_gemm_jagged_persistent
    args = (
        torch.empty(640, 256, dtype=torch.bfloat16),
        torch.empty(256, 128, dtype=torch.bfloat16),
        torch.tensor([0, 64, 192, 384, 640], dtype=torch.int32),
    )
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        kernel = helion.kernel(
            example.fn,
            backend="cute",
            static_shapes=False,
            autotune_effort="none",
            cute_segmented_matmul_tiling=True,
            # (as wide as the int32 offsets, whatever ``HELION_INDEX_DTYPE``
            # says)
            index_dtype=torch.int32,
        )
        bound = kernel._bind_isolated(args)
        facts = bound.config_spec.tcgen05
        assert not facts.matmul_operands_tma_provable
        assert facts.matmul_inputs_tma_provable
        assert facts.grouped_device_worklist_tma_provable
        seeds = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        assert seeds
        assert _is_worklist(bound.to_code(seeds[0]))


def _bind_beside(statement: str, spelled: bool = False, rows: int = 128):
    args = (
        _tensor(rows, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * (rows // 8),
        torch.empty([512], dtype=torch.int32),
        torch.empty([512], dtype=torch.int32),
        statement,
        spelled,
    )
    kernel = helion.kernel(
        _beside.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    return cpu_bind(kernel, args)


@functools.cache
def _seeded_pair() -> helion.Config:
    """The pair that leads the seeds of ``_beside`` without a statement on
    its 128-row buffer, rendered once as a worklist. Call it inside the CPU
    target."""
    control = _bind_beside("")
    pair = _leading_pair(control)
    assert control.config_spec.tcgen05.grouped_offset_m_pair_reopened
    assert _is_worklist(control.to_code(pair))
    return pair


@pytest.mark.parametrize(
    "statement", ["copy", "copy by index", "index", "print", "prefetch"]
)
def test_statement_beside_the_worklist_keeps_the_128_row_tile(statement: str) -> None:
    """The collective path runs a statement beside the contraction once a
    thread, not once an element: it refuses a store that reads per-element
    tile coordinates, under every worklist config, and it prints a zero in
    place of an element. The worklist's proofs do not look at such a
    statement, so the pair, a worklist the bind did not have, is offered
    only where every effect of the worklist's root loop is the worklist's
    own store (a prefetch counts, although this backend emits none): this
    bind keeps the tile, the default and the seed list it has without the
    pair, and its default compiles the statement per element."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with patch.object(surface, "expose_grouped_offset_m_pair"):
            before = _bind_beside(statement).config_spec.default_config()
        bound = _bind_beside(statement)
        spec = bound.config_spec
        _assert_default_is_the_row_tile(spec)
        default = spec.default_config()
        assert default == before
        assert not spec.tcgen05.grouped_offset_m_pair_reopened
        assert spec.compiler_seed_configs == []
        code = bound.to_code(default)
        assert not _is_worklist(code)
        if statement == "print":
            assert "cute.printf('column {}', load" in code
        elif statement in ("copy", "copy by index"):
            assert ").load()" in code and "other.iterator" in code
        # The kernel without the statement is seeded the pair; that seed,
        # asked of this bind, reaches the collective path's refusal of a
        # store or the worklist's refusal of a print of an element (it
        # renders beside the prefetch, which has no code).
        pair = _seeded_pair()
        if statement == "prefetch":
            assert _is_worklist(bound.to_code(pair))
        elif statement == "print":
            with pytest.raises(
                BackendUnsupported, match="device prints beside the matmul"
            ):
                bound.to_code(pair)
        else:
            with pytest.raises(BackendUnsupported, match="beside a collective matmul"):
                bound.to_code(pair)


def test_a_kept_print_is_printed_once_a_thread_by_either_lowering() -> None:
    """The print of a text beside a 256-row worklist reads no element, and
    the collective path keeps it: the bind's default is the promoted
    worklist, whose kernel function holds the print at its top level, where
    every thread of every CTA runs it. The generic lowering prints it no
    more rarely: under the default that the bind has without a worklist
    the print stands in the loop over a thread's lanes. Neither prints it
    once a tile, so no worklist is taken from the bind for the print
    (KNOWN_GAPS.md, ``cute-worklist-default-ignores-statements-beside-it``)."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = _bind_beside("tile print", rows=256)
        spec = bound.config_spec
        default = spec.default_config()
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        worklist = bound.to_code(default)
        assert _is_worklist(worklist)
        assert "\n    cute.printf('tile')\n" in worklist
        generic = bound.to_code(
            spec.normalized_config(helion.Config(block_sizes=[128, 16, 16]))
        )
        assert not _is_worklist(generic)
        lines = generic.splitlines()
        (printed,) = (i for i, line in enumerate(lines) if "cute.printf(" in line)
        assert lines[printed] == "        cute.printf('tile')"
        loop = next(
            line
            for line in reversed(lines[:printed])
            if line.startswith("    ") and not line.startswith("     ")
        )
        assert loop == "    for lane_0 in range(8):"


def test_an_atomic_beside_a_256_row_worklist_has_no_duplicate_generic_seed() -> None:
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = _bind_beside("atomic", rows=256)
        spec = bound.config_spec
        default = spec.default_config()
        assert spec.cute_warp_aggregated_atomics_enabled
        with bound.env:
            generation = ConfigGeneration(spec)
            assert not spec.compiler_seed_configs
            assert not generation.seed_flat_config_pairs()
        code = bound.to_code(default, output_origin_lines=False)
        assert "cute.arch.atomic_add(" in code
        assert not _is_worklist(code)
        explicit = helion.Config(
            **{**default.config, "cute_warp_aggregated_atomics": True}
        )
        assert (
            spec.normalized_config(explicit).config["cute_warp_aggregated_atomics"]
            is True
        )
        assert _CUTE_WARP_FETCH_ADD_HELPER in bound.to_code(
            explicit, output_origin_lines=False
        )


@pytest.mark.parametrize("statement", ["copy", "print", "prefetch", "constant store"])
def test_statement_beside_a_256_row_worklist_adds_no_seed(statement: str) -> None:
    """A 256-row buffer reaches the pair by itself, and its bind with a
    statement beside the worklist keeps what compiled: the promoted pair as
    its default and the N,M seeds behind it. The collective path emits
    nothing for the prefetch and keeps the store of a constant. A statement
    that runs for every row or column of the tile (the copy, the print of an
    element) leaves the kernel no worklist plan: nothing is listed for it,
    and its default compiles the statement per element.
    The seed families that this commit adds (the plain M,N seeds,
    the deepest rings, the flat warp seeds, ``retire_idle``) add nothing to
    such a bind: what is new is offered only where the worklist owns every
    effect of its root loop. The seeds on an immutable input descriptor (a
    one-CTA worklist, full-allocation A) are no longer listed: the planner
    gives one only where the root loop holds the contraction and its store
    alone, so beside a statement every compile of them was refused."""
    added = (
        "_tcgen05_grouped_deep_ring_seeds",
        "_tcgen05_grouped_mn_device_tile_seeds",
        "_small_grouped_warp_seeds",
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with (
            patch.object(heuristics, added[0], return_value=[]),
            patch.object(heuristics, added[1], return_value=[]),
            patch.object(heuristics, added[2], return_value=[]),
        ):
            before = _bind_beside(statement, rows=256).config_spec
            before_seeds = before.compiler_seed_configs
            before_default = before.default_config()
        bound = _bind_beside(statement, rows=256)
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_offset_m_pair_reopened
        seeds = spec.compiler_seed_configs
        assert seeds == before_seeds
        if statement in ("copy", "print"):
            assert seeds == []
            assert spec.compiler_default_config is None
            assert spec.default_config() == before_default
            assert not _is_worklist(bound.to_code(before_default))
            return
        assert seeds
        assert not any(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            or seed.get("tcgen05_grouped_balanced_workers") == "retire_idle"
            for seed in seeds
        )
        assert spec.compiler_default_config == seeds[0]
        default = spec.default_config()
        assert default == before_default
        assert default.block_sizes == [256, 128, 64]
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert _is_worklist(bound.to_code(default))
        # The list as the families give it holds nine seeds on an immutable
        # input descriptor, each refused where the planner asks for the
        # descriptor; the bind lists the others, in their order.
        assert _immutable_input_seeds(spec) == []
        with patch.object(
            heuristics, "_nm_seeds_on_admitted_inputs", lambda seeds, analysis: seeds
        ):
            listed = _bind_beside(statement, rows=256).config_spec
        refused = _immutable_input_seeds(listed)
        assert len(refused) == 9
        assert [
            seed for seed in listed.compiler_seed_configs if seed not in refused
        ] == seeds
        for seed in refused:
            with pytest.raises(
                BackendUnsupported,
                match="immutable full-allocation|full-allocation physical A",
            ):
                bound.to_code(seed)
        # The kernel without the statement gets this commit's seeds, and
        # keeps its seeds on an immutable input descriptor.
        control = _bind_beside("", rows=256).config_spec
        assert any(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            for seed in control.compiler_seed_configs
        )
        assert all(seed in control.compiler_seed_configs for seed in refused)


def test_tile_spelled_by_its_index_gets_the_same_pair() -> None:
    """A subscript reaches the heuristic as the tile or as the tile's index,
    as the source spells it: the worklist's proofs take either, and the bind
    is the same one, with the same default and the same seeds, the pair
    first."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        tiles, spelled = _bind_beside(""), _bind_beside("", spelled=True)
        pair = _leading_pair(spelled)
        assert pair == _leading_pair(tiles)
        assert (
            spelled.config_spec.default_config() == tiles.config_spec.default_config()
        )
        assert (
            spelled.config_spec.compiler_seed_configs
            == tiles.config_spec.compiler_seed_configs
        )
        assert _is_worklist(spelled.to_code(pair))


def test_reopened_pair_reads_its_layout_as_the_loop_it_replaces() -> None:
    """Every config of a 128-row bind ran the source's row loop, which adds a
    64-bit start to its 32-bit row indices and compares them with a 64-bit
    size in the indices' type: the low 32 bits. The worklists the reopened
    tile brings read the layout the same way, as every device worklist does
    (the prologue's ``row_dtype``), so a search that takes one changes no
    result. The same kernel on a 256-row buffer had its worklists before,
    and they read the same rows."""
    # Starts of 2**32 + 3 and 2**33 + 100, a size of 2**32 + 90.
    offsets = torch.tensor(
        [2**32 + 3, 2**32 + 10, 2**32 + 10, 2**33 + 100, 2**33 + 104]
    )
    low_bits = [(3, 7), (10, 0), (10, 90), (100, 4)]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        small, large = (
            _bind(rows, _returned, index=torch.int32) for rows in (128, 256)
        )
        assert small.config_spec.tcgen05.grouped_offset_m_pair_reopened
        assert not large.config_spec.tcgen05.grouped_offset_m_pair_reopened
        pair = _leading_pair(small)
        assert pair == _leading_pair(large)
        # The N,M pair and the first M,N seed.
        m_n = next(
            seed
            for seed in small.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        )
        for config, orientation in ((pair, "nm"), (m_n, "mn")):
            code = small.to_code(config)
            assert _is_worklist(code)
            table = device_layout_table(
                code, "offsets", offsets, orientation=orientation
            )
            assert table == low_bits
        code = large.to_code(pair)
        assert _is_worklist(code)
        assert device_layout_table(code, "offsets", offsets) == low_bits


# The three pairs of types beside the one every other test of this module
# binds (64-bit offsets under 32-bit row indices): offsets as wide as the row
# indices in either width, and the one pair with narrower offsets.
@pytest.mark.parametrize(
    ("layout", "index", "reopened"),
    [
        (torch.int32, torch.int32, True),
        (torch.int64, torch.int64, False),
        (torch.int32, torch.int64, False),
    ],
    ids=["int32 under int32", "int64 under int64", "int32 under int64"],
)
def test_reopened_pair_needs_offsets_as_wide_as_the_row_indices(
    layout: torch.dtype, index: torch.dtype, reopened: bool
) -> None:
    """No worklist is planned over a layout narrower than the row indices:
    the schedule does not take the widening cast that the lowering writes
    ahead of the row statements there, and every worklist config of such a
    kernel is refused when it is compiled. The pair of the reopened tile is
    planned by the same proof, so a 128-row bind with 64-bit row indices over
    32-bit offsets keeps the tile, the default and the empty seed list it has
    without the pair, and its default compiles. Offsets as wide as 32-bit
    row indices get the pair. Under 64-bit row indices no bind is held, so
    with offsets as wide as they the bind keeps what it has without the
    pair as well."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = _bind(128, _returned, layout=layout, index=index)
        spec = bound.config_spec
        default = spec.default_config()
        assert bound.env.index_dtype is index
        assert spec.tcgen05.grouped_offset_m_pair_reopened == reopened
        if reopened:
            assert _is_worklist(bound.to_code(_leading_pair(bound)))
            return
        with patch.object(surface, "expose_grouped_offset_m_pair"):
            before = _bind(128, _returned, layout=layout, index=index)
        assert default == before.config_spec.default_config()
        assert default.block_sizes == [64, 16, 16]
        assert default.get("tcgen05_grouped_mode") is None
        assert spec.compiler_seed_configs == []
        assert not _is_worklist(bound.to_code(default))


def _bind_rows_apart(rows: int, index: torch.dtype):
    """``_into`` bound to a ``rows``-row buffer and a destination whose rows
    lie 2**25 elements apart, with row indices and offsets of ``index``."""
    args = (
        _tensor(rows, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=index) * (rows // 8),
        apart(_tensor(rows, 512), 1 << 25, 1),
    )
    kernel = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=index,
    )
    return cpu_bind(kernel, args)


@pytest.mark.parametrize("rows", [128, 256])
@pytest.mark.parametrize("index", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_row_offsets_past_the_index_type_get_nothing_added(
    rows: int, index: torch.dtype
) -> None:
    """A worklist forms each group's row offset, the group's first row times
    the row stride, in the kernel's index type, and the launcher refuses a
    destination whose last row's offset that type does not hold. Such a
    destination is out of the reach of the row indices, and its bind is
    offered nothing that is added. Under 32-bit indices, 128 rows that lie
    2**25 elements apart keep the tile and the default that the bind had,
    where the scalar kernel stores a layout that reaches the first rows
    alone; a 256-row bind keeps its seeds and its default; and an N,M ring
    past seven stages, which no worklist of such a bind had, is refused by
    name. Under 64-bit indices the type holds those offsets, and the bind is
    offered nothing all the same, since no bind is held under them: it keeps
    the same tile on 128 rows, and its seeds and its default on 256, and the
    ring is refused by the same name."""
    added = (
        "_tcgen05_grouped_deep_ring_seeds",
        "_tcgen05_grouped_mn_device_tile_seeds",
        "_small_grouped_warp_seeds",
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = _bind_rows_apart(rows, index)
        spec = bound.config_spec
        assert bound.env.index_dtype is index
        assert not spec.tcgen05.grouped_worklist_index_reach_proven
        assert not spec.tcgen05.grouped_offset_m_pair_reopened
        promoted = _bind(256, _into).config_spec.default_config()
        ring = helion.Config.from_dict({**promoted.config, "tcgen05_ab_stages": 8})
        with pytest.raises(InvalidConfig, match="keeps the configs it had"):
            spec.normalize(ring)
        seeds = spec.compiler_seed_configs
        if rows == 128:
            _assert_default_is_the_row_tile(spec)
            assert seeds == []
            assert not _is_worklist(bound.to_code(spec.default_config()))
            return
        default = spec.default_config()
        assert default.block_sizes == [256, 128, 64]
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert _is_worklist(bound.to_code(default))
        assert not any(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn" for seed in seeds
        )
        with (
            patch.object(heuristics, added[0], return_value=[]),
            patch.object(heuristics, added[1], return_value=[]),
            patch.object(heuristics, added[2], return_value=[]),
        ):
            before = _bind_rows_apart(rows, index).config_spec
        assert seeds == before.compiler_seed_configs
        assert default == before.default_config()


def _graph_input(value: torch.Tensor, symbolic_stride: bool) -> torch.Tensor:
    """``value`` as the Inductor lowering binds an input of a graph of
    literal sizes: every size static, and the inner stride a placeholder of
    1 where the lowering leaves the input's layout symbolic."""
    stride = list(value.stride())
    if symbolic_stride:
        stride[-1] = 1
    view = value.as_strided(list(value.shape), stride, value.storage_offset())
    setattr(view, HELION_STATIC_DIMS_ATTR, frozenset(range(value.dim())))
    return view


def _lowered(
    kernel: helion.Kernel,
    bound: BoundKernel,
    inputs: tuple[torch.Tensor, ...],
    symbolic: int | None,
) -> str:
    """The default of ``bound`` as the Inductor lowering renders it, with the
    stride of input ``symbolic`` left symbolic."""
    return ast.unparse(
        render_inductor_ast(
            bound,
            bound.config_spec.default_config(),
            symbolic_input_layouts=symbolic is not None,
            symbolic_strides=tensor_input_sources(
                dict(zip(kernel.signature.parameters, inputs, strict=True)),
                [] if symbolic is None else [inputs[symbolic]],
            ),
        )
    )


def _without_static_shapes(
    symbolic: int | None = None,
) -> tuple[helion.Kernel, tuple[torch.Tensor, ...]]:
    """``_returned`` without static shapes and its 128-row inputs as the
    Inductor lowering binds them, the stride of input ``symbolic`` left
    symbolic."""
    args = (
        _tensor(128, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * 16,
    )
    kernel = helion.kernel(
        _returned.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    return kernel, tuple(
        _graph_input(value, index == symbolic) for index, value in enumerate(args)
    )


# None: no input at a symbolic layout; 0 and 1: A's, then the weights'.
@pytest.mark.parametrize("symbolic", [None, 0, 1])
def test_bind_without_static_shapes_keeps_its_tile(symbolic: int | None) -> None:
    """The Inductor lowering binds a kernel without static shapes with the
    sizes of its graph and placeholder strides, and may render it for a graph
    that keeps a stride symbolic. Such a kernel is offered nothing the
    worklist heuristic adds: on a 128-row buffer the tile is not reopened,
    the bind has the default and the seeds it has without the pair, and the
    lowering renders that default. The pair given explicitly compiles, as it
    did before it was offered to anyone."""
    kernel, inputs = _without_static_shapes(symbolic)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = kernel._bind_isolated(inputs)
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_worklist_traced_strides_hold
        assert not spec.tcgen05.grouped_offset_m_pair_reopened
        assert not spec.tcgen05.grouped_warp_mma_search_supported
        _assert_default_is_the_row_tile(spec)
        assert spec.compiler_seed_configs == []
        assert WORKLIST not in _lowered(kernel, bound, inputs, symbolic)
        pair = spec.normalized_config(_seeded_pair())
        assert _is_worklist(bound.to_code(pair))


def test_bind_without_static_shapes_keeps_its_seed_count() -> None:
    """Into an output of its own on a 256-row buffer, a kernel without
    static shapes has the worklist seeds it has on origin/main: 172 on this
    bind, the 136 M,N seeds behind the 36 N,M ones in the order they had
    (the M,N seed builder is given no row count for such a kernel,
    ``rows=None``, and no seed of a tile leads), and 187 in a search that
    proposes the bounded D shift, 138 behind 49. A seed builder that raises
    for such a bind is not seen otherwise: the heuristic's exception is
    logged at debug level and the bind is left without its default and its
    seeds."""
    args = (
        _tensor(256, 512),
        _tensor(4, 512, 512),
        torch.arange(5, dtype=torch.int64) * 32,
    )
    kernel = helion.kernel(
        _returned.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    inputs = tuple(_graph_input(value, False) for value in args)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for proposed, (nm, mn) in ((False, (36, 136)), (True, (49, 138))):
            with d_shift_proposals() if proposed else nullcontext():
                spec = kernel._bind_isolated(inputs).config_spec
            assert spec.autotuner_heuristics == ["cute_tcgen05_grouped_worklist"]
            default = spec.default_config()
            assert default.block_sizes == [256, 128, 64]
            assert default["tcgen05_grouped_mode"] == "worklist_nm"
            orientations = [
                seed.get("tcgen05_grouped_worklist_orientation", "nm")
                for seed in spec.compiler_seed_configs
            ]
            assert orientations == ["nm"] * nm + ["mn"] * mn


def test_lowered_default_into_a_callers_output_is_the_worklist_it_was() -> None:
    """On a 256-row buffer a kernel without static shapes has the worklist
    for a default without the pair being reopened, and it keeps it, with the
    twenty N,M seeds of at most seven stages it had. The reach of such a
    kernel is not proven, so nothing is taken out of its list: the nine
    seeds on an immutable input descriptor are among them, and each is
    refused where it is compiled, as it was (the launch guard covers a
    caller's output of a kernel with static shapes alone). The lowering
    binds a stride that the graph keeps symbolic as one element, so the
    destination's row stride can reach the bind as 1: the bind has the same
    default and seeds whichever stride is symbolic (none, the offsets', the
    destination's inner one, the destination's row stride). The lowering
    renders that default into the caller's output as it did: one text, whose
    store builds the destination's descriptor from the layout the launch
    passes. The two lines of that descriptor are pinned, so that a change to
    what a destination at a symbolic stride renders shows here."""
    args = (
        _tensor(256, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * 32,
        _tensor(256, 512),
    )
    # (the pinned lines name the index type)
    kernel = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    # (the input at a symbolic layout, the strides the destination is bound at)
    cases = ((None, (512, 1)), (2, (512, 1)), (3, (512, 1)), (3, (1, 1)))
    texts = []
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for symbolic, bound_strides in cases:
            inputs = (
                *(_graph_input(value, False) for value in args[:3]),
                _graph_input(args[3].as_strided((256, 512), bound_strides), False),
            )
            bound = kernel._bind_isolated(inputs)
            spec = bound.config_spec
            assert not spec.tcgen05.grouped_worklist_traced_strides_hold
            default = spec.default_config()
            assert default.block_sizes == [256, 128, 64]
            assert default["tcgen05_grouped_mode"] == "worklist_nm"
            assert default["tcgen05_ab_stages"] == 7
            assert len(spec.compiler_seed_configs) == 20
            immutable = _immutable_input_seeds(spec)
            assert len(immutable) == 9
            assert all(
                seed.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
                and seed["tcgen05_ab_stages"] <= 7
                and not seed.get("cute_collective_mma")
                for seed in spec.compiler_seed_configs
            )
            # (six one-CTA worklists and full-allocation A on three pairs)
            one_cta = [seed for seed in immutable if seed["tcgen05_cluster_m"] == 1]
            pairs = [seed for seed in immutable if seed not in one_cta]
            assert (len(one_cta), len(pairs)) == (6, 3)
            assert all(seed["tcgen05_grouped_full_allocation_a"] for seed in pairs)
            if symbolic is None:
                # One render for each refusal.
                with pytest.raises(
                    BackendUnsupported, match="one-CTA device worklists require"
                ):
                    bound.to_code(one_cta[0])
                with pytest.raises(
                    BackendUnsupported, match="full-allocation physical A requires"
                ):
                    bound.to_code(pairs[0])
            texts.append(_lowered(kernel, bound, inputs, symbolic))
    assert len(set(texts)) == 1
    assert WORKLIST in texts[0]
    base = (
        "tcgen05_grouped_d_tensormap_base = out.iterator + "
        "cutlass.Int32(tcgen05_grouped_global_m_start) * "
        "cutlass.Int32(out.layout.stride[0])"
    )
    descriptor = (
        "tcgen05_grouped_d_tensormap_d_nm = cute.make_tensor("
        "tcgen05_grouped_d_tensormap_base, cute.make_layout("
        "(tcgen05_grouped_problem_n, tcgen05_grouped_problem_m, cutlass.Int32(1)), "
        "stride=(out.layout.stride[1], out.layout.stride[0], cutlass.Int32(0))))"
    )
    assert texts[0].count(base) == texts[0].count(descriptor) == 1


def test_lowered_bind_under_64_bit_row_indices_keeps_the_plan_it_had() -> None:
    """64-bit row indices reach every element, with or without static
    shapes, and no bind is held under them: a kernel without static shapes
    keeps the plan it had, whatever its bind knows of its layouts. On a
    256-row buffer its default is the worklist with its twenty N,M seeds,
    the nine on an immutable input descriptor among them. It has the same
    default and seeds where the lowering binds the destination's row stride
    as its placeholder of one element, and into an output stored along M,
    whose columns lie a whole row apart and which no descriptor of the
    worklist addresses: the default compiles as it did, and the launcher
    refuses that destination."""
    args = (
        _tensor(256, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * 32,
    )
    kernel = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int64,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        specs = []
        for bound_strides in ((512, 1), (1, 1)):
            destination = _tensor(256, 512).as_strided((256, 512), bound_strides)
            spec = kernel._bind_isolated(
                tuple(_graph_input(value, False) for value in (*args, destination))
            ).config_spec
            assert not spec.tcgen05.grouped_worklist_index_reach_proven
            assert not spec.tcgen05.grouped_worklist_traced_strides_hold
            assert spec.default_config()["tcgen05_grouped_mode"] == "worklist_nm"
            assert len(spec.compiler_seed_configs) == 20
            assert len(_immutable_input_seeds(spec)) == 9
            specs.append(spec)
        assert specs[0].default_config() == specs[1].default_config()
        assert specs[0].compiler_seed_configs == specs[1].compiler_seed_configs
        bound = kernel._bind_isolated(
            tuple(_graph_input(value, False) for value in (*args, _tensor(512, 256).T))
        )
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_worklist_index_reach_proven
        assert not spec.tcgen05.grouped_device_worklist_tma_provable
        default = spec.default_config()
        assert default == specs[0].default_config()
        assert spec.compiler_seed_configs == specs[0].compiler_seed_configs
        assert WORKLIST in bound.to_code(default)


def test_output_stored_along_m_keeps_its_worklist_without_static_shapes() -> None:
    """An output stored along M has columns that lie a whole row apart, a
    stride that is a constant of the graph and no placeholder of the
    lowering, and no TensorMap of the worklist addresses it. With static
    shapes its bind has no worklist: the default it has without the worklist
    heuristic renders, and the worklist config given explicitly is refused
    by name. The reach of a kernel without static shapes is not proven, so
    nothing is withheld from it: the bind keeps the worklist default and the
    seeds it had, the lowering renders that default as it did, and the
    launcher refuses the destination at each launch."""
    args = (
        _tensor(256, 256),
        _tensor(4, 512, 256),
        torch.arange(5, dtype=torch.int64) * 32,
    )
    kernel = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    static = helion.kernel(
        _into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        control = kernel._bind_isolated(
            tuple(_graph_input(value, False) for value in (*args, _tensor(256, 512)))
        )
        promoted = control.config_spec.default_config()
        assert promoted["tcgen05_grouped_mode"] == "worklist_nm"
        inputs = tuple(
            _graph_input(value, False) for value in (*args, _tensor(512, 256).T)
        )
        bound = kernel._bind_isolated(inputs)
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_device_worklist_tma_provable
        assert not spec.tcgen05.grouped_worklist_index_reach_proven
        assert spec.default_config() == promoted
        assert spec.compiler_seed_configs == control.config_spec.compiler_seed_configs
        assert WORKLIST in _lowered(kernel, bound, inputs, None)
        # The same tensors under static shapes.
        proven = static._bind_isolated((*args, _tensor(512, 256).T))
        spec = proven.config_spec
        assert spec.tcgen05.grouped_worklist_index_reach_proven
        default = spec.default_config()
        assert default.get("tcgen05_grouped_mode") is None
        assert not any(
            seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
        )
        assert WORKLIST not in proven.to_code(default)
        with pytest.raises(
            BackendUnsupported,
            match=r"TMA store cannot address out: .*stride\(1\)=256 \(columns that",
        ):
            proven.to_code(promoted)
