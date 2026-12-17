"""What the grouped device worklist admits, against the facts of a bind that
disqualify it.

The worklist heuristic and the worklist's config keys admit more than the
worklists a bind had: the 256-row pair on a 128-row buffer, an N,M ring past
seven stages, ``retire_idle``, an M,N worklist's immutable A on a caller's
output, the flat warp fields, the plain M,N seeds, the guarded N,M
worklists of a caller's output (one CTA, or a pair with immutable A), and a
panel of column tiles that the config of an M,N worklist names, with its
rows in the worklist's order or mixed. Each of them rests on facts of the
bind, and a bind without one of those facts must get neither the offer nor
the kernel:

- a statement of the kernel's own beside the worklist, which the collective
  path runs once a thread;
- a destination whose base is off a 16-byte boundary, or whose rows lie
  one element apart: the caller's output two bytes past a boundary, or
  stored along M;
- a destination that the host code makes: a view of one of two tensors
  that it selects, a slice of an input. No key holds such host code, so
  the bind keeps the worklist configs it had (a held bind's destination is
  an allocation of the kernel's own or an argument, which is judged by its
  bound residue);
- a destination whose columns are not contiguous;
- any tensor of the kernel that is not proven to lie within the reach of
  its row indices: the destination (the caller's output with a last row
  past the index type, which the launcher refuses at every launch that
  finds such rows; an output that the kernel allocates with a row stride
  it computes from an integer argument, which a bind holds as a symbol and
  proves no bound of) or another (a vector that no statement reads). Such
  a bind keeps the worklist configs it had;
- host code that is written in more than the constructs that a bind's key
  holds (a call of a function that the compiler does not know, a method
  called through a value, a layout changed in place): the sizes, strides
  and storages of its trace are no launch's, and such a bind keeps the
  worklist configs it had under 64-bit row indices as under 32-bit ones;
- operands that are not compact;
- weights stored along N, which the launcher takes on the N,M route and on
  the M,N worklist (explicit immutable M,N inputs compile via rank-3 B where
  its domain and output proof hold, while plain M,N seeds stay mutable and no
  M,N worklist is offered beside a statement of the kernel's own, into a
  destination whose base the bind does not prove, or into one whose last
  row is not known to fit the index type — a row stride that the bind holds
  as a symbol, under 64-bit row indices too);
- for a named panel, an output that is neither the kernel's own nor a
  caller's behind the launch guard: the order of a group's tiles is free
  where no tile's store reaches another tile's reads;
- for the mixed rows of a panel, a destination without one of those two
  proofs: the pure worklist's own panel is a config such a bind had (its
  fresh output may start at an offset, or lie at a row stride, that the
  bind holds as a symbol), and the mixed order is added to it;
- a host worklist whose destination its fixed descriptor does not map: rows
  that are padded, a destination stored along M or off a boundary, or one
  of another dtype than the operands;
- a host worklist whose packed input starts off a 16-byte boundary;
- row indices of a type the worklist's schedule does not read the layout in;
- a kernel without static shapes, which the Inductor lowering binds at
  placeholder strides and may render for a graph that keeps a stride of the
  destination symbolic (bound here as the lowering binds one). Under 32-bit
  row indices the reach of such a kernel is not proven, and it keeps the
  worklist configs it had whatever its layouts;
- 64-bit row indices: every tensor lies within their reach, and no bind is
  held under them (a key holds the caller under row indices with a limit
  alone), so a bind keeps the worklist configs it had there, with static
  shapes and without.

``TABLE`` is the whole of it, on both device models (``MODELS``: their SM
counts, capabilities and MMA support differ, and so may what a bind is
offered): a row per bind, a cell per admission. A cell
names the refusal an explicit config meets, at normalization or when it is
compiled, and such a bind's default and seeds do not carry the admission.
The other cells say why the config is admitted: ``main`` (the config is one
that compiled on this bind before the admission existed and it compiles as
before; nothing offers it), ``nm`` (an N,M schedule over weights stored
along N, which the launcher validates; the bind is offered it), ``mn``
(the plain M,N worklist over such weights, likewise, in the worklist's
order and in panels) or ``explicit`` (a config that a caller names
compiles and nothing offers it: mixed rows on static-shape proven binds,
and explicit M,N full-allocation-A or bounded D-shift configs on contiguous
MN-major weights within the rank-3 index domain; a kernel without static
shapes is refused mixed rows by name under either index type, on the panel
that it had).

For K-major weights, an M,N worklist's bounded D shift (``M,N D shift``) is
no new admission: a fresh output compiled it before and compiles it, a
search proposes it only behind its gate (``grouped_d_shift.d_shift_searched``),
and a caller's output is refused it by name, behind the launch guard as
without it. Contiguous MN-major weights within the rank-3 index domain now
also admit explicit bounded D-shift configs (``explicit`` in the table).

A host worklist keeps what it had where its bind is not held: into a view
of a host selection whose tensors are aligned and compact it has the default
and the seeds of the control (the launcher checks the destination of its
fixed descriptor at every launch), and a ring past seven stages, which it
had not, is refused by name.

Outside the table is a bind of 256 rows, whose default is a worklist, with
a reach that is not proven (``NOT_PROVEN``): a tensor whose last element
lies further from its first than the index type counts, a stride that the
bind holds as a symbol, a call of the host code that the compiler does not
know, a kernel without static shapes. The generic lowering
addresses a tensor out of reach outside its storage, so the default of such
a bind must not become the generic lowering's: it keeps the worklist plan it
had, the seeds as they were listed, with none withheld for the facts above
and none added, and the promoted default, which compiles or is refused as it
was. The destination of such a bind is not judged where its worklist is
compiled either (a refusal there would refuse the default that the bind
keeps): the launcher refuses a destination that no descriptor of the
worklist addresses at each launch, as it did.

``PLACED`` is the row of a bind that is not disqualified but takes the
admissions another way: its rows are placed by the lanes into two
destinations, which the M,N worklist with the placed store does, in its own
order or in a named panel, and no other admission.

``PROGRAM`` holds the rows of binds whose lanes store the values of a program
of the accumulator (``helion._testing.cute_worklist_program``). With one store
into a caller's output such a bind stands behind the launch guard of that
output, as a plain worklist does, and takes what the guard allows; with two
destinations no guard covers both, and the admissions that need one are
refused by name. No program has an output descriptor to shift or the idle
workers' proof, and a program names a panel only where every store of it
goes into storage the kernel allocates, which neither of these does.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import json
import math
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor

import helion
from helion import _hardware
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute import cute_mma
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.host_values import render_checked_static_worklist
from helion._compiler.cute.target_facts import B200
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.tcgen05 import search_plan
from helion._testing import cpu_render_target
from helion._testing import cute_worklist_program as wp
from helion._testing import default_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing import skipUnlessTcgen05RuntimeNPtx
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import held_proof_given
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_launcher import MARSHALLED_STEPS
from helion._testing.cute_launcher import marshalled_launch
from helion._testing.cute_population_contracts import _target
from helion._testing.far_tensors import apart
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.launch_descriptor import CuteLaunchDescriptor

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

GROUPS, ROWS, COLUMNS, REDUCTION = 4, 128, 512, 512
WORKLIST = "tcgen05_grouped_static_persistent"
# The device models the table is bound for, and the facts of each.
MODELS = ("B200", "GB300")
_FACTS = {"B200": B200, "GB300": GB300}


@contextmanager
def _model(model: str) -> Iterator[None]:
    """CPU code generation for ``model``. Binds are made inside (``_bound``).

    Beside what the suite's targets model, the SM count the matmul planners
    read and the reductions' shared-memory budget are the device's: the
    targets leave both to the host, which on a CPU reports no SM and asks
    CUDA for the budget (``test_model_is_its_device``)."""
    facts = _FACTS[model]
    planner = patch_target_facts(
        matmul_num_sm=facts.num_sm,
        reduction_smem_budget_bytes=facts.smem_capacity_bytes,
    )
    if model == "B200":
        with forbid_cuda_work(), _target(), mock_cuda_unavailable(), planner:
            yield
    else:
        require_cute_codegen()
        with (
            cpu_render_target(GB300, mma_support=default_cute_mma_support()),
            planner,
        ):
            yield


# One kernel per way the output reaches the store: the tile loop cannot be
# shared through a helper, and a host branch merges its tensors.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _own(a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """The masked device-offset worklist into an output of its own."""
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
def _own_n_first(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``_own`` with the column tile's block size registered ahead of the
    row tile's."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    block_n = hl.register_block_size(128)
    block_m = hl.register_block_size(256)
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


# The method's name, so that the call below stays a ``getattr`` (a literal
# name is the attribute access itself).
_TRANSPOSE = "transpose_"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _own_restrided(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    flag: int,
    through_a_value: hl.constexpr,
) -> torch.Tensor:
    """``_own`` with weights that a call may transpose in place, by the
    method call or by the same method called through a value."""
    if flag > 0:
        if through_a_value:
            getattr(weights, _TRANSPOSE)(1, 2)
        else:
            weights.transpose_(1, 2)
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
def _own_spaced(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, spacing: int
) -> torch.Tensor:
    """``_own`` with rows that lie apart by a count the kernel computes from
    an integer argument, which a bind traces as a symbol, with static shapes
    too."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty_strided(
        (rows, columns),
        (columns * (2 + spacing * spacing), 1),
        device=a.device,
        dtype=a.dtype,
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
def _own_shifted(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, shift: int
) -> torch.Tensor:
    """``_own`` into a contiguous view of an allocation of the kernel's that
    starts a number of elements into it which the kernel computes from an
    integer argument: a bind traces the offset as a symbol, with static
    shapes too."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    flat = torch.empty((rows * columns + 8,), device=a.device, dtype=a.dtype)
    first = shift % 8
    out = flat[first : first + rows * columns].view(rows, columns)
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
def _own_stepped(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, spacing: int
) -> torch.Tensor:
    """``_own`` with a row stride that the kernel computes from an integer
    argument, which a bind traces as a symbol: the output is contiguous at
    the traced value, one."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty_strided(
        (rows, columns), (columns * spacing, 1), device=a.device, dtype=a.dtype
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


def _host_call() -> None:
    """A function of the host code that the compiler does not know."""


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _into_behind_a_call(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_into`` with a call of the host code ahead of the loop, which may
    move, resize or restride each of the four tensors in place."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    _host_call()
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


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_segmented_matmul_tiling=True,
)
def _shared_into_selected(
    a: torch.Tensor,
    shared: torch.Tensor,
    offsets: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    select: int,
) -> torch.Tensor:
    """The masked contraction over one matrix ``shared[K, N]`` that the
    groups share, into one of two outputs of the caller's, picked on the
    host."""
    rows, reduction = a.shape
    _, columns = shared.shape
    groups = offsets.size(0) - 1
    if select > 0:
        out = first
    else:
        out = second
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, None, None]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - start
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, shared[inner, column_tile])
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_segmented_matmul_tiling=True,
)
def _shared_behind_a_call(
    a: torch.Tensor,
    shared: torch.Tensor,
    offsets: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    select: int,
    own: hl.constexpr,
) -> torch.Tensor:
    """``_shared_into_selected`` with a call of ``_host_call`` ahead of the
    loop: into the selection, or (``own``) into an output that the kernel
    allocates ahead of the call."""
    rows, reduction = a.shape
    _, columns = shared.shape
    groups = offsets.size(0) - 1
    if own:
        out = torch.zeros((rows, columns), dtype=a.dtype, device=a.device)
    elif select > 0:
        out = first
    else:
        out = second
    _host_call()
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, None, None]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - start
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, shared[inner, column_tile])
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _into_spare(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    spare: torch.Tensor,
) -> torch.Tensor:
    """``_into`` with one more tensor argument, which no statement reads."""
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
def _beside(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    kept: torch.Tensor,
    other: torch.Tensor,
    statement: hl.constexpr,
) -> torch.Tensor:
    """``_own`` with a statement beside the worklist: a copy of a column
    vector, which reads per-element tile coordinates, or a print of one."""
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
        if statement == "copy":
            kept[column_tile] = other[column_tile]
        elif statement == "print":
            hl.device_print("column ", kept[column_tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside_into(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    kept: torch.Tensor,
) -> torch.Tensor:
    """``_into`` with the store of a constant beside the worklist, which
    reads no coordinate and no tensor."""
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
        kept[0] = 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _selected_view(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor, select: int
) -> torch.Tensor:
    """A view taken after a host selection whose second alternative starts
    two bytes off a boundary."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    if select > 0:
        base = torch.empty(rows * columns, device=a.device, dtype=a.dtype)
    else:
        base = torch.empty(rows * columns + 1, device=a.device, dtype=a.dtype)[1:]
    out = base.view(rows, columns)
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
def _into_selected(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    select: int,
) -> torch.Tensor:
    """One of two outputs of the caller's, picked on the host."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    if select > 0:
        out = first
    else:
        out = second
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
    """The caller's flat output from its ninth element on."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = flat[8:].view(rows, columns)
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
def _external_into(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The worklist of host rows ``[group, start, valid rows, stored rows]``
    into the caller's output."""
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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _external_one_mask(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The worklist of host rows whose store has the mask of its loads, into
    the caller's output."""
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
        local = row_tile.index
        row_indices = start + local
        loaded = local < worklist[work, 2]
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=loaded[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=loaded[:, None],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _external_selected_view(
    a: torch.Tensor,
    weights: torch.Tensor,
    worklist: torch.Tensor,
    flat: torch.Tensor,
    select: int,
) -> torch.Tensor:
    """The host worklist into a view taken after a host selection between
    the caller's flat output and an allocation, both aligned."""
    rows, reduction = a.shape
    _, columns, _ = weights.shape
    if select > 0:
        base = flat
    else:
        base = torch.empty(rows * columns, device=a.device, dtype=a.dtype)
    out = base.view(rows, columns)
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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _placed(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    routes: torch.Tensor,
    owners: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The masked device-offset worklist whose rows the lanes place: row
    ``m`` of group ``g`` goes to the slot ``routes[g, m]`` names in ``first``
    or in ``second``, where ``owners`` names that row for the slot."""
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - start
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(a.size(1), block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        value = acc.to(first.dtype)
        code = hl.load(routes, [group, row_tile.index], extra_mask=valid)
        slots = first.size(0)
        offset = code % slots
        tag = group * routes.size(1) + row_tile.index
        for peer in hl.static_range(2):
            destination = first if peer == 0 else second
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(
                destination,
                [offset, column_tile],
                value,
                extra_mask=(valid & belongs)[:, None],
            )
    return first, second


def _tensor(
    *shape: int, off: bool = False, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """A tensor (BF16 unless ``dtype`` says otherwise) on a 16-byte boundary,
    or (``off``) one element past one."""
    count = math.prod(shape)
    raw = torch.empty(count + 16, dtype=dtype)
    start = (-raw.data_ptr() % 16) // dtype.itemsize + off
    tensor = raw[start : start + count].view(*shape)
    assert tensor.data_ptr() % 16 == dtype.itemsize * off
    return tensor


def _spread(shape: tuple[int, ...], strides: tuple[int, ...]) -> torch.Tensor:
    """An aligned BF16 tensor of ``shape`` laid out with ``strides``."""
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(shape, strides, strict=True)
    )
    return _tensor(extent).as_strided(shape, strides)


def _offsets(dtype: torch.dtype = torch.int64, rows: int = ROWS) -> torch.Tensor:
    return torch.arange(GROUPS + 1, dtype=dtype) * (rows // 8)


def _operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _tensor(ROWS, REDUCTION), _tensor(GROUPS, COLUMNS, REDUCTION), _offsets()


def _side() -> torch.Tensor:
    return torch.empty([COLUMNS], dtype=torch.int32)


def _host_operands(
    columns: int = COLUMNS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The host worklist of four 128-row groups over 512 packed rows."""
    rows = torch.tensor([[g, g * 128, 128, 128] for g in range(GROUPS)])
    return (
        _tensor(4 * 128, REDUCTION),
        _tensor(GROUPS, columns, REDUCTION),
        rows.to(torch.int32),
    )


def _placed_operands() -> tuple[torch.Tensor, ...]:
    """Four groups in 256 packed rows (whole 256-row tiles), a route for each
    row of a group and two destinations of 320 slots with their owners."""
    slots = 320
    return (
        _tensor(256, REDUCTION),
        _tensor(GROUPS, COLUMNS, REDUCTION),
        torch.tensor([0, 0, 1, 77, 193]),
        torch.empty((GROUPS, 256), dtype=torch.int32),
        torch.empty((2, slots), dtype=torch.int32),
        _tensor(slots, COLUMNS),
        _tensor(slots, COLUMNS),
    )


# name -> (kernel, arguments, settings beside the kernel's own). The three
# controls first: each admission is offered on one of them.
BINDS: dict[
    str,
    tuple[helion.Kernel, Callable[[], tuple[object, ...]], dict[str, object]],
] = {
    "own output": (_own, _operands, {}),
    "caller's output": (
        _into,
        lambda: (*_operands(), _tensor(ROWS, COLUMNS)),
        {},
    ),
    "caller's output, rows padded": (
        _into,
        lambda: (*_operands(), _spread((ROWS, COLUMNS), (2 * COLUMNS, 1))),
        {},
    ),
    "caller's output off a boundary": (
        _into,
        lambda: (*_operands(), _tensor(ROWS, COLUMNS, off=True)),
        {},
    ),
    "caller's output stored along M": (
        _into,
        lambda: (*_operands(), _tensor(COLUMNS, ROWS).T),
        {},
    ),
    "own output, no static shapes": (_own, _operands, {"static_shapes": False}),
    # 64-bit row indices reach every element, with static shapes or without
    # them: the two binds below have a proven reach and no static shapes.
    "own output, no static shapes, 64-bit row indices": (
        _own,
        _operands,
        {"static_shapes": False, "index_dtype": torch.int64},
    ),
    "caller's output, no static shapes": (
        _into,
        lambda: (*_operands(), _tensor(ROWS, COLUMNS)),
        {"static_shapes": False},
    ),
    "a copy beside": (_beside, lambda: (*_operands(), _side(), _side(), "copy"), {}),
    "a print beside": (_beside, lambda: (*_operands(), _side(), _side(), "print"), {}),
    "a constant store beside, caller's output": (
        _beside_into,
        lambda: (*_operands(), _tensor(ROWS, COLUMNS), _side()),
        {},
    ),
    "a view of a host selection": (_selected_view, lambda: (*_operands(), 1), {}),
    "a slice of an input off a boundary": (
        _into_sliced,
        lambda: (*_operands(), _tensor(ROWS * COLUMNS + 8, off=True)),
        {},
    ),
    "columns eight elements apart": (
        _into,
        lambda: (*_operands(), _spread((ROWS, COLUMNS), (8 * COLUMNS, 8))),
        {},
    ),
    "columns eight elements apart, no static shapes": (
        _into,
        lambda: (*_operands(), _spread((ROWS, COLUMNS), (8 * COLUMNS, 8))),
        {"static_shapes": False},
    ),
    "columns eight elements apart, no static shapes, 64-bit row indices": (
        _into,
        lambda: (*_operands(), _spread((ROWS, COLUMNS), (8 * COLUMNS, 8))),
        {"static_shapes": False, "index_dtype": torch.int64},
    ),
    # One more argument that no statement reads: 512 elements 2**23 apart,
    # whose last one lies out of the reach of 32-bit row indices.
    "own output, a spare vector out of reach": (
        _beside,
        lambda: (*_operands(), apart(_side(), 1 << 23), _side(), "none"),
        {},
    ),
    "caller's output, a spare vector out of reach": (
        _into_spare,
        lambda: (*_operands(), _tensor(ROWS, COLUMNS), apart(_side(), 1 << 23)),
        {},
    ),
    "weight rows padded": (
        _own,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _spread(
                (GROUPS, COLUMNS, REDUCTION),
                (COLUMNS * (REDUCTION + 8), REDUCTION + 8, 1),
            ),
            _offsets(),
        ),
        {},
    ),
    "weights stored along N": (
        _own,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
            _offsets(),
        ),
        {},
    ),
    "weights stored along N, caller's output": (
        _into,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
            _offsets(),
            _tensor(ROWS, COLUMNS),
        ),
        {},
    ),
    "a print beside, weights stored along N": (
        _beside,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
            _offsets(),
            _side(),
            _side(),
            "print",
        ),
        {},
    ),
    "weights stored along N, no static shapes, 64-bit row indices": (
        _own,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
            _offsets(),
        ),
        {"static_shapes": False, "index_dtype": torch.int64},
    ),
    # (64-bit row indices reach every element; a row stride that the bind
    # holds as a symbol is still not known to fit them)
    "rows apart by an argument, 64-bit row indices, weights stored along N": (
        _own_spaced,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
            _offsets(),
            256,
        ),
        {"index_dtype": torch.int64},
    ),
    "64-bit row indices over 32-bit offsets": (
        _own,
        lambda: (
            _tensor(ROWS, REDUCTION),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(torch.int32),
        ),
        {"index_dtype": torch.int64},
    ),
    # The bind keeps 32-bit indices (its tensors are small), and the offset
    # of row 64 of such a destination leaves them.
    "caller's output, rows past the index type": (
        _into,
        lambda: (*_operands(), apart(_tensor(ROWS, COLUMNS), 1 << 25, 1)),
        {},
    ),
    # Rows 512 * (2 + 256 * 256) elements apart, past 32-bit indices from
    # row 64 on, in a stride that the bind holds as a symbol.
    "own output, rows apart by an argument": (
        _own_spaced,
        lambda: (*_operands(), 256),
        {},
    ),
    "own output at an offset held as a symbol": (
        _own_shifted,
        lambda: (*_operands(), 3),
        {},
    ),
    "own output, a row stride held as a symbol, 64-bit row indices": (
        _own_stepped,
        lambda: (*_operands(), 1),
        {"index_dtype": torch.int64},
    ),
    "caller's output behind a host call, 64-bit row indices": (
        _into_behind_a_call,
        lambda: (*_operands(), _tensor(ROWS, COLUMNS)),
        {"index_dtype": torch.int64},
    ),
    "host worklist": (
        _external_into,
        lambda: (*_host_operands(), _tensor(4 * 128, COLUMNS)),
        {},
    ),
    "host worklist, rows padded": (
        _external_into,
        lambda: (*_host_operands(), _spread((4 * 128, COLUMNS), (COLUMNS + 8, 1))),
        {},
    ),
    "host worklist, caller's output stored along M": (
        _external_into,
        lambda: (*_host_operands(), _tensor(COLUMNS, 4 * 128).T),
        {},
    ),
    "host worklist, caller's output off a boundary": (
        _external_into,
        lambda: (*_host_operands(), _tensor(4 * 128, COLUMNS, off=True)),
        {},
    ),
    "host worklist, FP32 output": (
        _external_into,
        lambda: (*_host_operands(), _tensor(4 * 128, COLUMNS, dtype=torch.float32)),
        {},
    ),
    "host worklist, A off a boundary": (
        _external_into,
        lambda: (
            _tensor(4 * 128, REDUCTION, off=True),
            *_host_operands()[1:],
            _tensor(4 * 128, COLUMNS),
        ),
        {},
    ),
    "host worklist, a view of a host selection": (
        _external_selected_view,
        lambda: (*_host_operands(), _tensor(4 * 128 * COLUMNS), 1),
        {},
    ),
    # (32-bit row indices, whatever ``HELION_INDEX_DTYPE`` says: no kernel is
    # placed under 64-bit ones)
    "rows the lanes place": (
        _placed,
        _placed_operands,
        {"index_dtype": torch.int32},
    ),
}

_PAIR: dict[str, object] = {
    "block_sizes": [256, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_grouped_mode": "worklist_nm",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_grouped_worklist_source_m_tile": 128,
    "tcgen05_ab_stages": 5,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
}
_M_N: dict[str, object] = {
    **_PAIR,
    "tcgen05_grouped_worklist_orientation": "mn",
    "tcgen05_grouped_worklist_mma_n": 256,
    "tcgen05_ab_stages": 4,
}
# The M,N worklist in panels of eight column tiles.
_PANEL: dict[str, object] = {**_M_N, "tcgen05_l2_swizzle_size": 8}
_HOST_WORKLIST: dict[str, object] = {
    "block_sizes": [256, 128, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_grouped_mode": "worklist_nm",
    "tcgen05_cluster_m": 1,
    "tcgen05_cluster_n": 1,
    "tcgen05_grouped_worklist_source_m_tile": 32,
    "tcgen05_grouped_runtime_direct": True,
    "tcgen05_ab_stages": 4,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
}
# admission -> the explicit config that carries it.
ADMISSIONS: dict[str, dict[str, object]] = {
    "pair": _PAIR,
    "ring": {**_PAIR, "tcgen05_ab_stages": 8},
    "retire_idle": {**_PAIR, "tcgen05_grouped_balanced_workers": "retire_idle"},
    "M,N immutable A": {**_M_N, "tcgen05_grouped_full_allocation_a": True},
    # No admission: a config that a fresh output had and has, and that a
    # caller's output is refused.
    "M,N D shift": {
        **_M_N,
        "tcgen05_grouped_full_allocation_a": True,
        "tcgen05_grouped_d_shift": True,
    },
    "plain M,N": _M_N,
    "one CTA": {
        **_PAIR,
        "tcgen05_cluster_m": 1,
        "tcgen05_grouped_worklist_source_m_tile": 32,
    },
    "N,M immutable A": {**_PAIR, "tcgen05_grouped_full_allocation_a": True},
    "M,N panel": _PANEL,
    "mixed rows": {**_PANEL, "tcgen05_grouped_mixed_rows": True},
    "host ring": {**_HOST_WORKLIST, "tcgen05_ab_stages": 8},
    # No admission: the host worklist on its fixed descriptors at four
    # stages, a config the control had and has.
    "host worklist": _HOST_WORKLIST,
}

# refusal -> (the error, a pattern of its text).
REFUSALS: dict[str, tuple[type[Exception] | tuple[type[Exception], ...], str]] = {
    "statement": (BackendUnsupported, "beside a collective matmul"),
    "stages": (InvalidConfig, "N,M worklist takes beside a statement"),
    # (a kernel without a worklist plan has no fact for normalization to
    # read: the planner refuses the ring, from the graphs)
    "stages, planned": (BackendUnsupported, "N,M worklist takes beside a statement"),
    "print": (BackendUnsupported, "device prints beside the matmul"),
    "static": (InvalidConfig, "N,M worklist takes in a kernel without static shapes"),
    "masked": (
        (BackendUnsupported, InvalidConfig),
        "N,M worklist takes over a table of records whose store has the mask",
    ),
    "retire": (InvalidConfig, "retire_idle"),
    "pure": (BackendUnsupported, "full-allocation physical A requires"),
    "shift": (InvalidConfig, "tcgen05_grouped_d_shift=True requires"),
    "one": (BackendUnsupported, "one-CTA device worklists require"),
    # (in a bind that is held the refusal says what the rows of a device
    # worklist need; a bind that is not held keeps the text it had)
    "residue": (BackendUnsupported, r"address out: base address residue 2 B \(each"),
    "residue, not held": (
        BackendUnsupported,
        r"address out: base address residue 2 B \(a T",
    ),
    "columns": (BackendUnsupported, r"stride\(1\)=8 \(columns that are not"),
    "along M": (
        BackendUnsupported,
        r"address out: stride\(0\)=1 \(2 B\), stride\(1\)=128 \(columns that",
    ),
    "row-major": (BackendUnsupported, "N-contiguous storage expected"),
    "compact": (BackendUnsupported, "failed checks: contiguous_b_grouped"),
    "device": (InvalidConfig, "requires an independent device N,M worklist"),
    "fixed": (BackendUnsupported, "fixed full-allocation TensorMap cannot address"),
    "operand": (BackendUnsupported, r"TMA-load \+ TMA-store kernels"),
    # (the lowering refuses each worklist config whose schedule cannot read
    # the layout, ``cute_mma.worklist_schedule_reads_layout``: the text is
    # that refusal's, and only its word is asked here)
    "index": ((BackendUnsupported, InvalidConfig), "worklist"),
    "reach": (
        (BackendUnsupported, InvalidConfig),
        "not proven to lie within the reach of its row indices",
    ),
    "shapes": (
        (BackendUnsupported, InvalidConfig),
        "is refused in a kernel without static shapes",
    ),
    # (the planner's check of an M,N worklist over weights stored along N)
    "major": (BackendUnsupported, "failed checks: .*k_major_b_grouped_for_mn"),
    "placed": (BackendUnsupported, "placed worklist rows need the M,N-oriented"),
    "panel": (InvalidConfig, "so the host runtime tile table owns panel rastering"),
    "beside": (
        BackendUnsupported,
        "weights stored along N only where every effect of the root loop",
    ),
}
_DEVICE = (
    "pair",
    "ring",
    "retire_idle",
    "M,N immutable A",
    "M,N D shift",
    "plain M,N",
    "one CTA",
    "N,M immutable A",
    "M,N panel",
    "mixed rows",
)
_HOST = ("host ring", "host worklist")
# bind -> the cell of each admission of ``_DEVICE``, or of each config of
# ``_HOST``.
TABLE: dict[str, tuple[str, ...]] = {
    "own output, no static shapes": (
        "main",
        "static",
        "retire",
        "main",
        "main",
        "main",
        "main",
        "main",
        "main",
        "shapes",
    ),
    # What is added needs static shapes beside the reach: with the reach
    # proven by the index type the kernel takes what it took above.
    "own output, no static shapes, 64-bit row indices": (
        "main",
        "static",
        "retire",
        "main",
        "main",
        "main",
        "main",
        "main",
        "main",
        "shapes",
    ),
    "caller's output, no static shapes": (
        "main",
        "static",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # A statement that runs for every row or column of the tile leaves the
    # kernel no worklist plan, and nothing of a worklist is registered for
    # it: each worklist config is refused where it is compiled, or as a
    # config of a kernel without a device worklist.
    "a copy beside": (
        "statement",
        "stages, planned",
        "retire",
        "device",
        "shift",
        "statement",
        "one",
        "device",
        "panel",
        "panel",
    ),
    "a print beside": (
        "print",
        "stages, planned",
        "retire",
        "device",
        "shift",
        "print",
        "one",
        "device",
        "panel",
        "panel",
    ),
    "a constant store beside, caller's output": (
        "main",
        "stages",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # A bind whose host code makes its destination (a view of one of two
    # tensors, a slice of an input) is not held: it keeps the worklist
    # configs that it had, which the launcher judges at each launch, and is
    # refused what is added.
    "a view of a host selection": (
        "main",
        "reach",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    "a slice of an input off a boundary": (
        "main",
        "reach",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # The caller's tensor is a destination of a held bind. One element past
    # a 16-byte boundary no descriptor addresses it: every worklist config
    # is refused, the guarded ones where their store is compiled. Stored
    # along M it is refused the same way, and is not given the guard.
    "caller's output off a boundary": (
        "residue",
        "residue",
        "retire",
        "residue",
        "shift",
        "residue",
        "residue",
        "residue",
        "residue",
        "residue",
    ),
    "caller's output stored along M": (
        "along M",
        "along M",
        "retire",
        "pure",
        "shift",
        "row-major",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    "columns eight elements apart": (
        "columns",
        "columns",
        "retire",
        "pure",
        "shift",
        "row-major",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # The reach of a kernel without static shapes is not proven, and such a
    # bind keeps the worklist configs it had: the pair compiles into this
    # destination as it did, and the launcher refuses the destination at
    # each launch.
    "columns eight elements apart, no static shapes": (
        "main",
        "static",
        "retire",
        "pure",
        "shift",
        "row-major",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # 64-bit row indices reach every element, and the bind is not held all
    # the same (a key holds the caller under row indices with a limit
    # alone): the row of 32-bit row indices.
    "columns eight elements apart, no static shapes, 64-bit row indices": (
        "main",
        "static",
        "retire",
        "pure",
        "shift",
        "row-major",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    "weight rows padded": (
        "compact",
        "compact",
        "retire",
        "compact",
        "shift",
        "compact",
        "compact",
        "compact",
        "panel",
        "panel",
    ),
    "weights stored along N": (
        "nm",
        "nm",
        "retire",
        "explicit",
        "explicit",
        "mn",
        "nm",
        "pure",
        "mn",
        "explicit",
    ),
    "weights stored along N, caller's output": (
        "nm",
        "nm",
        "nm",
        "explicit",
        "shift",
        "mn",
        "nm",
        "pure",
        "mn",
        "explicit",
    ),
    # The print of an element leaves the kernel no worklist plan, as on
    # K-major weights (the row ``a print beside``).
    "a print beside, weights stored along N": (
        "print",
        "stages, planned",
        "retire",
        "device",
        "shift",
        "beside",
        "one",
        "device",
        "panel",
        "panel",
    ),
    # Without static shapes such weights keep the N,M worklists they had,
    # which nothing offers, and no M,N worklist takes them: the planner
    # keeps its check of the weights' major, and no panel is named.
    "weights stored along N, no static shapes, 64-bit row indices": (
        "main",
        "static",
        "retire",
        "major",
        "major",
        "major",
        "main",
        "pure",
        "panel",
        "panel",
    ),
    # No bind is held under 64-bit row indices: such weights keep the N,M
    # worklists they had, and the planner keeps its check of the weights'
    # major for the M,N worklist.
    "rows apart by an argument, 64-bit row indices, weights stored along N": (
        "main",
        "reach",
        "retire",
        "major",
        "shift",
        "major",
        "main",
        "pure",
        "panel",
        "panel",
    ),
    # The worklist reads 32-bit offsets under 64-bit row indices where it
    # stores into an allocation of the kernel's own and the config names no
    # D shift (KNOWN_GAPS.md, ``grouped-worklist-refused-by-its-layout-type``).
    # The bind is not held: it keeps the worklist configs that it had, which
    # compile, and is refused what is added.
    "64-bit row indices over 32-bit offsets": (
        "main",
        "reach",
        "retire",
        "main",
        "index",
        "main",
        "main",
        "main",
        "main",
        "reach",
    ),
    # The launcher refuses every launch into such a destination, whatever
    # the config: the destination is out of the reach of the row indices,
    # and the bind keeps the worklist configs it had.
    "caller's output, rows past the index type": (
        "main",
        "reach",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # No bound of a row stride that the bind holds as a symbol is proved, so
    # the output is not proven to lie within reach, whatever the argument is
    # at a launch (from 256 on its last row does not fit). The bind keeps
    # the worklist configs it had.
    "own output, rows apart by an argument": (
        "main",
        "reach",
        "retire",
        "main",
        "shift",
        "main",
        "main",
        "main",
        "panel",
        "panel",
    ),
    # A tensor out of the reach of the row indices that is not the
    # destination: the bind's reach is not proven, and it keeps the worklist
    # configs it had. What is added is refused for it by name, the ring past
    # seven stages by the reach and the guarded worklists of a caller's
    # output as they were refused before the launch guard existed.
    "own output, a spare vector out of reach": (
        "main",
        "reach",
        "retire",
        "main",
        "main",
        "main",
        "main",
        "main",
        "main",
        "reach",
    ),
    "caller's output, a spare vector out of reach": (
        "main",
        "reach",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    # The pure worklist's own panel is a config these two binds had: its
    # proof takes a fresh output that is contiguous, here at an offset and
    # with a row stride that the bind holds as a symbol. The mixed order is
    # added to the panel, and neither bind is held.
    "own output at an offset held as a symbol": (
        "main",
        "reach",
        "retire",
        "main",
        "main",
        "main",
        "main",
        "main",
        "main",
        "reach",
    ),
    "own output, a row stride held as a symbol, 64-bit row indices": (
        "main",
        "reach",
        "retire",
        "main",
        "main",
        "main",
        "main",
        "main",
        "main",
        "reach",
    ),
    # A caller's output whose storage the bind does not know (a host call
    # ahead of the loop, under 64-bit row indices) is not held and has no
    # launch guard either: it names no panel.
    "caller's output behind a host call, 64-bit row indices": (
        "main",
        "reach",
        "retire",
        "pure",
        "shift",
        "main",
        "one",
        "pure",
        "panel",
        "panel",
    ),
    "host worklist, rows padded": ("fixed", "fixed"),
    "host worklist, caller's output stored along M": ("fixed", "fixed"),
    "host worklist, caller's output off a boundary": ("fixed", "fixed"),
    "host worklist, FP32 output": ("fixed", "fixed"),
    "host worklist, A off a boundary": ("operand", "operand"),
}


# The bind whose rows the lanes place: the cell of each admission of
# ``_DEVICE``. ``offered``: its default and every seed carry the admission and
# store the placed rows. ``explicit``: a config a caller names stores them
# too; nothing offers it. The others are refusals.
PLACED = (
    "placed",
    "placed",
    "retire",
    "offered",
    "shift",
    "explicit",
    "one",
    "pure",
    "explicit",
    "explicit",
)
# What the code of a worklist with the placed store holds.
PLACED_STORE = "_helion_tc_place"

# The binds whose lanes store a program: the cell of each admission of
# ``_DEVICE``. ``offered`` and ``explicit`` as for ``PLACED``; ``seeded``: a
# seed carries the admission, and its config stores the program. The others
# are refusals.
PROGRAM: dict[str, tuple[str, ...]] = {
    # One store, into a caller's output: the launch guard of that output
    # stands in front of the immutable descriptors, as for a plain worklist,
    # and of a named panel.
    "one store": (
        "offered",
        "explicit",
        "retire",
        "explicit",
        "shift",
        "seeded",
        "seeded",
        "seeded",
        "explicit",
        "explicit",
    ),
    # Two destinations: the guard of an output descriptor covers one, so the
    # immutable descriptors are refused. The guard of a program's callers'
    # tensors covers both, for a named panel.
    "two stores": (
        "offered",
        "explicit",
        "retire",
        "pure",
        "shift",
        "seeded",
        "one",
        "pure",
        "explicit",
        "explicit",
    ),
}


def _carries(admission: str, values: dict[str, object]) -> bool:
    """Whether a default or a seed carries ``admission``."""
    worklist = values.get("tcgen05_grouped_mode") == "worklist_nm"
    m_n = values.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
    immutable_a = values.get("tcgen05_grouped_full_allocation_a") is True
    d_shift = values.get("tcgen05_grouped_d_shift") is True
    width = values.get("tcgen05_l2_swizzle_size", 1)
    panel = isinstance(width, int) and width > 1
    mixed = values.get("tcgen05_grouped_mixed_rows") is True
    stages = values.get("tcgen05_ab_stages")
    return (
        worklist
        and {
            "pair": True,
            "ring": not m_n and isinstance(stages, int) and stages > 7,
            "host ring": not m_n and isinstance(stages, int) and stages > 7,
            "host worklist": not m_n,
            "retire_idle": values.get("tcgen05_grouped_balanced_workers")
            == "retire_idle",
            "M,N immutable A": m_n and immutable_a,
            "M,N D shift": m_n and d_shift,
            "plain M,N": m_n and not immutable_a and not d_shift,
            "one CTA": not m_n and values.get("tcgen05_cluster_m") == 1,
            "N,M immutable A": not m_n and immutable_a,
            "M,N panel": m_n and panel and not mixed,
            "mixed rows": m_n and mixed,
        }[admission]
    )


def _bind(
    source: helion.Kernel,
    arguments: Callable[[], tuple[object, ...]],
    settings: dict[str, object],
    model: str,
) -> BoundKernel:
    """``source`` under ``settings`` bound to ``arguments()`` for ``model``.
    Call it inside ``_model(model)``.

    Both models bind through ``_bind_isolated`` (``cpu_bind`` is that bind
    with the B200's capability and SM count). A kernel without static shapes
    is bound as the Inductor lowering binds one, every size static. The bind
    has 32-bit row indices unless ``settings`` name others: the table's rows
    are about a bind's index type, so none takes the environment's
    (``HELION_INDEX_DTYPE``)."""
    kernel = helion.kernel(
        source.fn,
        backend="cute",
        autotune_effort="none",
        **{"static_shapes": True, "index_dtype": torch.int32, **settings},
    )
    values = arguments()
    if not kernel.settings.static_shapes:
        for value in values:
            if isinstance(value, torch.Tensor):
                setattr(value, HELION_STATIC_DIMS_ATTR, frozenset(range(value.dim())))
    if model == "B200":
        return cpu_bind(kernel, values)
    return kernel._bind_isolated(values)


def _bound(name: str, model: str) -> BoundKernel:
    """The bind ``name`` of ``BINDS`` for ``model``."""
    return _bind(*BINDS[name], model)


@pytest.mark.parametrize("option", ["ring", "retire_idle", "M,N immutable A"])
def test_static_aot_checks_the_caller_of_a_borrowed_worklist(option: str) -> None:
    with _model("GB300"):
        bound = _bound("caller's output", "GB300")
        config = helion.Config.from_dict(dict(ADMISSIONS[option]))
        cache = object.__new__(AOTAutotuneCache)
        cache.kernel = bound
        cache._hold_to_exported_code(bound)
        measured = bound.to_code(config, output_origin_lines=False)
        with (
            bound.env.without_storage_facts(),
            bound.env.without_per_call_facts(static_aot=True),
        ):
            assert bound.to_code(config, output_origin_lines=False) == measured
        assert "_helion_check_static_worklist_call(" in measured
        assert "helion_mma_dag_alias" in measured
        with bound.env.without_per_call_facts(), pytest.raises(BackendUnsupported):
            bound.to_code(config)


def test_checked_deep_ring_requires_nm_and_one_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep a real, held look-up key. Only the unused formal's fake metadata
    # moves, so caller/stride eligibility alone would incorrectly retry it.
    with _model("GB300"):
        bound = _bind(
            _into_spare,
            lambda: (*_operands(), _tensor(ROWS, COLUMNS), _side()),
            {},
            "GB300",
        )
        config = helion.Config.from_dict(dict(ADMISSIONS["ring"]))
        cache = object.__new__(AOTAutotuneCache)
        cache.kernel = bound
        cache._hold_to_exported_code(bound)
        assert "_helion_check_static_worklist_call" in bound.to_code(config)
        other_orientation = helion.Config.from_dict(
            dict(config) | {"tcgen05_grouped_worklist_orientation": "mn"}
        )
        assert (
            render_checked_static_worklist(
                bound,
                other_orientation,
                lambda _: pytest.fail("retried an M,N ring by its depth"),
            )
            is None
        )
        spare = bound.fake_args[-1]
        assert isinstance(spare, FakeTensor)
        storage = torch.empty_strided(
            spare.shape, spare.stride(), dtype=spare.dtype, device=torch.device("meta")
        )
        other = FakeTensor(spare.fake_mode, storage, torch.device("cuda", 1))
        monkeypatch.setattr(bound, "fake_args", [*bound.fake_args[:-1], other])
        assert (
            render_checked_static_worklist(
                bound, config, lambda _: pytest.fail("retried a mixed-device bind")
            )
            is None
        )


def _program_bound(name: str, model: str) -> BoundKernel:
    """The bind ``name`` of ``PROGRAM`` for ``model``, inside ``_model(model)``."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    if name == "one store":
        kernel, values = wp.gated, (a, weight, offsets, out, "swiglu")
    else:
        saved = torch.empty((a.shape[0], 512), dtype=a.dtype)
        kernel = wp.gated_saved
        values = (a, weight, offsets, out, saved, "swiglu", "idiom")
    if model == "B200":
        return cpu_bind(kernel, values)
    return kernel._bind_isolated(values)


def _offered(bound: BoundKernel, admission: str) -> bool:
    spec = bound.config_spec
    return any(
        _carries(admission, config.config)
        for config in (spec.default_config(), *spec.compiler_seed_configs)
    )


def _guarded(code: str) -> bool:
    """Whether ``code`` launches behind the alias guard of its tensors."""
    return any(
        plan.get("kind") == "helion_mma_dag_alias" for plan in wrapper_plans(code)
    )


def _is_worklist(code: str) -> bool:
    return "_helion_cute_wrapper_plans" in code and any(
        plan.get("kind") == WORKLIST for plan in wrapper_plans(code)
    )


@pytest.mark.parametrize("model", MODELS)
def test_model_is_its_device(model: str) -> None:
    """A bind of the table records its model's capability and SM count, and
    the planner reads the model's facts while the bind is made and compiled:
    the SM count of the matmul planners and the opt-in shared memory. The
    two budgets are the device's as well, for a bind that asks their probes:
    the planners' (the capacity less 28 KiB, as production derives it) and
    the reductions'."""
    facts = _FACTS[model]
    read: dict[str, set[int]] = {}

    def recording(name: str, probe: Callable[..., int]) -> Callable[..., int]:
        def recorded(*args: object) -> int:
            value = probe(*args)
            read.setdefault(name, set()).add(value)
            return value

        return recorded

    with _model(model):
        with (
            patch.object(
                search_plan,
                "_cuda_num_sms_or_zero",
                recording("SMs", search_plan._cuda_num_sms_or_zero),
            ),
            patch.object(
                target_facts,
                "per_cta_smem_capacity_bytes",
                recording("capacity", target_facts.per_cta_smem_capacity_bytes),
            ),
        ):
            bound = _bound("own output", model)
            spec = bound.config_spec
            # (the first seed: the pair, a worklist; the default is the
            # tile that the bind has without its seeds)
            assert _is_worklist(bound.to_code(spec.compiler_seed_configs[0]))
        assert spec.target_device_capability == facts.capability
        assert spec.num_sm == facts.num_sm
        # (read through the module, where the model installs it)
        device = bound.env.device
        assert _hardware.get_hardware_info(device).hardware_name == facts.hardware_name
        assert read == {"SMs": {facts.num_sm}, "capacity": {232448}}
        assert target_facts.per_cta_smem_budget_bytes(device) == 232448 - 28 * 1024
        assert thread_budget.shared_memory_budget_bytes() == 232448
    assert (facts.capability, facts.num_sm) == {
        "B200": ((10, 0), 148),
        "GB300": ((10, 3), 152),
    }[model]


@pytest.mark.parametrize("model", MODELS)
def test_every_admission_is_offered_where_its_facts_hold(model: str) -> None:
    """The controls: a 128-row bind into an output of its own gets the pair
    among its seeds and at their head (its default stays the tile it has
    without them), the deep N,M rings, the flat warp fields and the
    fresh-output M,N seeds; into the caller's output it gets ``retire_idle``
    and the guarded worklists; into a caller's output with padded rows, where
    neither proof of the immutable input descriptor holds, the plain M,N
    seeds. The bounded D shift is a seed of the fresh output alone, in a
    search that proposes it; the caller's output is refused a config that
    names it, behind the guard too.

    A named panel: the bind into an output of its own is seeded panels with
    its fresh-output M,N seeds; into the caller's output a config that
    names one compiles behind the launch guard, its rows mixed or not, and
    nothing offers it; with padded rows, where the guard's proof does not
    hold, it is refused by name."""
    with _model(model):
        own, into, padded = (
            _bound(name, model)
            for name in (
                "own output",
                "caller's output",
                "caller's output, rows padded",
            )
        )
        for bound in (own, into, padded):
            state = bound.config_spec.tcgen05
            assert state.grouped_offset_m_pair_reopened
            assert state.grouped_worklist_owns_every_write
            assert state.grouped_warp_mma_search_supported
            default = bound.config_spec.default_config()
            assert default.get("tcgen05_grouped_mode") is None
            assert bound.config_spec.compiler_default_config is None
            seeds = bound.config_spec.compiler_seed_configs
            assert _carries("pair", seeds[0].config)
            assert any(seed.config.get("cute_collective_mma") for seed in seeds)
        assert all(
            _offered(own, admission)
            for admission in ("ring", "M,N immutable A", "one CTA")
        )
        assert not _offered(own, "M,N D shift")
        with d_shift_proposals():
            assert _offered(_bound("own output", model), "M,N D shift")
        assert _DEVICE[1:4] == ("ring", "retire_idle", "M,N immutable A")
        assert all(_offered(into, admission) for admission in _DEVICE[1:4])
        assert not _offered(into, "M,N D shift")
        shifted = helion.Config.from_dict(dict(ADMISSIONS["M,N D shift"]))
        with pytest.raises(REFUSALS["shift"][0], match=REFUSALS["shift"][1]):
            into.config_spec.normalize(shifted)
        assert all(
            _offered(into, admission) for admission in ("one CTA", "N,M immutable A")
        )
        assert into.config_spec.tcgen05.grouped_retire_idle_supported
        assert into.config_spec.tcgen05.grouped_guarded_d_shift_supported
        assert _offered(padded, "plain M,N")
        assert not padded.config_spec.tcgen05.grouped_guarded_d_shift_supported
        assert _offered(own, "M,N panel")
        for admission in ("M,N panel", "mixed rows"):
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            assert not _offered(into, admission) and not _offered(padded, admission)
            code = into.to_code(into.config_spec.normalized_config(config))
            assert _is_worklist(code) and _guarded(code), admission
            error, pattern = REFUSALS["panel"]
            with pytest.raises(error, match=pattern):
                padded.config_spec.normalized_config(config)


# (a host worklist is seeded and promoted on the validated CuTe DSL release
# alone)
@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize("model", MODELS)
def test_host_worklist_keeps_its_default_into_a_view_of_a_host_selection(
    model: str,
) -> None:
    """The host worklist's controls: into a compact output of the caller's
    it has the worklist on its fixed descriptors for a default, and the ring
    past seven stages compiles behind that descriptor. Into an aligned view
    of a host selection it has the same default and the same seeds: the bind
    is not held (its host code selects and views), nothing is known against
    that view, and the launcher checks it at every launch. The ring past
    seven stages is no config that such a bind had, and is refused for it.
    A worklist whose rows the host reads has no plan that names a type for
    them, at any depth: the host reads each row in the type it has, and the
    launcher takes rows of int32 or of int64
    (``_tcgen05_grouped_static_layout_arg``)."""
    with _model(model):
        host, selected = (
            _bound(name, model)
            for name in ("host worklist", "host worklist, a view of a host selection")
        )
        default = host.config_spec.default_config()
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        for bound in (host, selected):
            spec = bound.config_spec
            assert spec.default_config() == default
            assert spec.compiler_seed_configs == host.config_spec.compiler_seed_configs
            held = bound is host
            assert spec.tcgen05.grouped_worklist_index_reach_proven is held
            for config in (default, *(ADMISSIONS[name] for name in _HOST)):
                values = helion.Config.from_dict(dict(config))
                if config is ADMISSIONS["host ring"] and not held:
                    error, pattern = REFUSALS["reach"]
                    with pytest.raises(error, match=pattern):
                        bound.to_code(spec.normalized_config(values))
                    continue
                plans = wrapper_plans(bound.to_code(spec.normalized_config(values)))
                (plan,) = (plan for plan in plans if plan.get("kind") == WORKLIST)
                assert plan["fixed_tensormaps"]
                # (no type is named for rows that the host reads)
                assert not plan.get("device_split_sizes")
                assert "device_layout_dtype" not in plan
                assert CuteLaunchDescriptor.of(plans).held_layouts == ()


# 64 cases: the 32 rows of ``TABLE``, one bind each, on both device models.
# A row is one disqualifying fact (or one way a bind comes by it) and is
# needed for that fact; a model is needed because the budgets and the
# families a bind is offered are the model's. The admissions are the table's
# columns and are checked inside a case.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", TABLE)
def test_disqualified_bind_gets_neither_the_offer_nor_the_kernel(
    name: str, model: str
) -> None:
    admissions = _HOST if name.startswith("host worklist") else _DEVICE
    with _model(model):
        bound = _bound(name, model)
        spec = bound.config_spec
        state = spec.tcgen05
        cells = dict(zip(admissions, TABLE[name], strict=True))
        if "nm" not in cells.values():
            # No worklist the bind did not have: no pair, and none of the
            # flat warp fields in its search.
            assert not state.grouped_offset_m_pair_reopened
            assert not state.grouped_warp_mma_search_supported
            assert not any(
                seed.config.get("cute_collective_mma")
                for seed in spec.compiler_seed_configs
            )
            default = spec.default_config()
            assert not _carries("pair", default.config)
            # ... and its default, the one it has without the worklist
            # heuristic, compiles.
            assert default.get("tcgen05_grouped_mode") is None
            assert not _is_worklist(bound.to_code(default))
        for admission, cell in cells.items():
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            if cell in ("nm", "mn"):
                assert _offered(bound, admission)
                assert _is_worklist(bound.to_code(spec.normalized_config(config)))
                continue
            assert not _offered(bound, admission), admission
            if cell in ("main", "explicit"):
                assert _is_worklist(bound.to_code(spec.normalized_config(config)))
                continue
            error, pattern = REFUSALS[cell]
            with pytest.raises(error, match=pattern):
                bound.to_code(spec.normalized_config(config))


@pytest.mark.parametrize("model", MODELS)
def test_mn_worklist_over_host_rows_is_refused_by_name(model: str) -> None:
    """The M,N schedule walks the rows that the device splits; a host
    worklist lists its rows itself and has no M,N schedule. The config that
    reached the plan there (the 256-row source tile on a CTA pair) met an
    assertion of the plan's constructor; the planner's static checks refuse
    it by name. No M,N config is offered to such a bind."""
    config = helion.Config.from_dict(
        {**_M_N, "tcgen05_grouped_worklist_source_m_tile": 256}
    )
    with _model(model):
        bound = _bound("host worklist", model)
        spec = bound.config_spec
        assert not _offered(bound, "plain M,N")
        with pytest.raises(
            BackendUnsupported, match="failed checks: mn_device_metadata"
        ):
            bound.to_code(spec.normalized_config(config))


@pytest.mark.parametrize("model", MODELS)
def test_ring_beside_a_statement_is_refused_where_it_is_compiled(model: str) -> None:
    """Normalization refuses the eight-stage N,M ring beside a statement by
    the bind's fact. A config that reaches the planner without that fact (a
    spec normalized before the worklist is analysed) meets the same refusal
    there, from the graphs."""
    ring = helion.Config.from_dict(dict(ADMISSIONS["ring"]))
    with _model(model):
        bound = _bound("a constant store beside, caller's output", model)
        state = bound.config_spec.tcgen05
        assert not state.grouped_worklist_owns_every_write
        with (
            patch.object(state, "grouped_worklist_owns_every_write", True),
            pytest.raises(BackendUnsupported, match=REFUSALS["stages"][1]),
        ):
            bound.to_code(bound.config_spec.normalized_config(ring))
        # Seven stages, the depth such a worklist had, compile as before.
        seven = helion.Config.from_dict({**ADMISSIONS["ring"], "tcgen05_ab_stages": 7})
        assert _is_worklist(bound.to_code(bound.config_spec.normalized_config(seven)))


@pytest.mark.parametrize("model", MODELS)
def test_ring_over_a_store_under_the_loads_mask_is_refused(model: str) -> None:
    """A worklist over a table of records whose store has the mask of its
    loads stores zero into the rows between the rows that a record loads
    and its extent, at every N,M depth it had (KNOWN_GAPS.md,
    ``cute-segment-worklist-zero-fills-unloaded-rows``). It is given no
    depth beyond them: normalization refuses the ring past seven stages by
    the bind's fact, a config that reaches the planner without that fact
    meets the same refusal there, from the graphs, and no seed and no
    default of the bind carries such a ring. Nothing else that is added
    reaches such a kernel: the reopened row tile, the M,N worklists,
    ``retire_idle``, the guarded output and the flat warp fields each ask a
    layout that the device reads. Seven stages compile as before. A store
    with a mask of its own takes its extent from the table and stores its
    rows alone: the bind of
    ``test_host_worklist_keeps_its_default_into_a_view_of_a_host_selection``
    has no such fact, and takes the ring there."""
    ring = helion.Config.from_dict(dict(ADMISSIONS["host ring"]))
    with _model(model):
        bound = _bind(
            _external_one_mask,
            lambda: (*_host_operands(), _tensor(4 * 128, COLUMNS)),
            {},
            model,
        )
        spec = bound.config_spec
        state = spec.tcgen05
        assert state.grouped_worklist_stores_unloaded_rows
        assert state.grouped_worklist_owns_every_write
        assert state.grouped_worklist_index_reach_proven
        assert not state.grouped_device_worklist_supported
        assert not state.grouped_offset_m_pair_reopened
        assert not state.grouped_warp_mma_search_supported
        assert not state.grouped_retire_idle_supported
        assert not state.grouped_guarded_d_shift_supported
        for admission in ("host ring", "retire_idle", "plain M,N", "M,N immutable A"):
            assert not _offered(bound, admission), admission
        seeds = spec.compiler_seed_configs
        assert not any(seed.config.get("cute_collective_mma") for seed in seeds)
        with pytest.raises(InvalidConfig, match=REFUSALS["masked"][1]):
            spec.normalize(ring)
        with (
            patch.object(state, "grouped_worklist_stores_unloaded_rows", False),
            pytest.raises(BackendUnsupported, match=REFUSALS["masked"][1]),
        ):
            bound.to_code(spec.normalized_config(ring))
        # Seven stages, a depth such a worklist had, compile as before.
        seven = helion.Config.from_dict(
            {**ADMISSIONS["host ring"], "tcgen05_ab_stages": 7}
        )
        assert _is_worklist(bound.to_code(spec.normalized_config(seven)))
        own_mask = _bound("host worklist", model)
        assert not own_mask.config_spec.tcgen05.grouped_worklist_stores_unloaded_rows


@pytest.mark.parametrize("model", MODELS)
def test_a_layout_that_no_schedule_reads_gets_no_seed_added(model: str) -> None:
    """Under unsigned row indices no worklist schedule reads a layout
    (``cute_mma.worklist_schedule_reads_layout``), and every worklist
    config of such a bind is refused where it is compiled (KNOWN_GAPS.md,
    ``grouped-worklist-refused-by-its-layout-type``). A held bind of 256
    rows keeps the seeds it had all the same, and is listed none that is
    added: no N,M ring past seven stages, and its M,N seeds in the order
    they had, the variants of a tile side by side. Under signed 32-bit row
    indices, which read the layout, the same bind is listed those seeds,
    the deeper rings beside them, and one M,N seed of every tile ahead of
    the variants."""

    def listed(index: torch.dtype) -> tuple[list[str], list[tuple[object, object]]]:
        """The seeds of the bind under ``index``, each as text, and the
        tiles of its M,N seeds in their order."""
        bound = _bind(
            _own,
            lambda: (
                _tensor(256, 1024),
                _tensor(GROUPS, 128, 1024),
                _offsets(torch.int32, 256),
            ),
            {"index_dtype": index},
            model,
        )
        assert bound.config_spec.tcgen05.grouped_worklist_index_reach_proven
        reads = cute_mma.worklist_schedule_reads_layout(bound.env, torch.int32)
        assert reads is (index is torch.int32)
        seeds = [seed.config for seed in bound.config_spec.compiler_seed_configs]
        assert any(_carries("ring", seed) for seed in seeds) is reads
        tiles = [
            (
                seed["tcgen05_grouped_worklist_source_m_tile"],
                seed["tcgen05_grouped_worklist_mma_n"],
            )
            for seed in seeds
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        ]
        return [json.dumps(seed, sort_keys=True, default=str) for seed in seeds], tiles

    with _model(model):
        unread, as_they_were = listed(torch.uint32)
        read, tile_first = listed(torch.int32)
    assert as_they_were[0] == as_they_were[1]
    assert tile_first[0] != tile_first[1]
    assert sorted(as_they_were) == sorted(tile_first)
    added = set(read) - set(unread)
    assert added and not set(unread) - set(read)
    assert all(_carries("ring", json.loads(seed)) for seed in added)


# 8 cases: four binds on both device models. A bind is needed for the way
# it comes by the fact (the destination's rows as numbers, as a symbol; a
# tensor that is not the destination, into an output of the kernel's own and
# into the caller's); a model because normalization reads the model's
# budgets.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "name",
    [
        "caller's output, rows past the index type",
        "own output, rows apart by an argument",
        "own output, a spare vector out of reach",
        "caller's output, a spare vector out of reach",
    ],
)
def test_ring_past_the_index_type_is_refused_where_it_is_compiled(
    name: str, model: str
) -> None:
    """Normalization refuses the eight-stage N,M ring by the bind's fact:
    in a kernel one of whose tensors is not proven to lie within the reach
    of its row indices, the destination (its last row past the index type,
    or a row stride that the bind holds as a symbol and takes as not known
    to fit) or any other (a vector that no statement reads). A config that
    reaches the planner without that fact meets the same refusal there,
    from the kernel's tensors."""
    ring = helion.Config.from_dict(dict(ADMISSIONS["ring"]))
    with _model(model):
        bound = _bound(name, model)
        assert bound.env.index_dtype is torch.int32
        state = bound.config_spec.tcgen05
        assert not state.grouped_worklist_index_reach_proven
        with pytest.raises(InvalidConfig, match=REFUSALS["reach"][1]):
            bound.config_spec.normalize(ring)
        with (
            patch.object(state, "grouped_worklist_index_reach_proven", True),
            pytest.raises(BackendUnsupported, match=REFUSALS["reach"][1]),
        ):
            bound.to_code(bound.config_spec.normalized_config(ring))
        # Seven stages, the depth such a worklist had, compile as before.
        seven = helion.Config.from_dict({**ADMISSIONS["ring"], "tcgen05_ab_stages": 7})
        assert _is_worklist(bound.to_code(bound.config_spec.normalized_config(seven)))


@pytest.mark.parametrize("model", MODELS)
def test_a_worklist_beyond_those_a_bind_had_names_the_type_of_its_layout(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A device worklist loads an entry of its layout by the width of the
    launch's type and converts it to the type of its bind, which changes an
    entry that the bind's type does not hold (KNOWN_GAPS.md,
    ``cute-grouped-launch-reads-offsets-of-another-integer-type``). A
    worklist of the three kinds that a held bind is offered beyond the
    kinds it had names that type in its plan (``device_layout_dtype``), and
    the launcher refuses a layout of another type by name
    (``CuteLaunchDescriptor.held_layouts``, at the plan's ``layout_idx``),
    a wider one whose entries fit too. A worklist of a kind that the bind
    had names none, and that check holds its launch to no type: it is
    launched on an int32 or an int64 layout, as it was (the launcher's own
    check of a worklist's layout takes the two).

    - 256 rows into an output of the kernel's own, a bind with the
      fresh-output proof: the ring past seven stages names the type; the
      ring at seven stages and the M,N worklist name none.
    - 256 rows into a caller's output, a bind without that proof: the M,N
      worklist on its mutable descriptors names the type; the pair at five
      stages names none, and the M,N worklist behind the launch's guard
      names none either: the guard holds the bound layout of every read
      (``borrowed_read_layouts``).
    - 256 rows over weights stored along N into an output of the kernel's
      own: the M,N worklist names the type, with the fresh-output proof
      too, and so does the one of a kernel that registers the column
      tile's block size first. Such weights had the N,M worklist alone,
      whose pair at five stages names none.
    - the same bind on stored weights with mixed rows in its panels, a
      key that is new: it names the type, where the panel alone names
      none.
    - 128 rows, whose row tile the heuristic reopened: the pair names the
      type, that of this bind's layout; the bind's default, the tile it
      had, has no worklist plan, and no plan holds its launch to a type."""
    launch = marshalled_launch(monkeypatch)

    def plans_of(
        bound: BoundKernel, values: dict[str, object]
    ) -> tuple[list[dict[str, object]], int, object]:
        config = bound.config_spec.normalized_config(helion.Config.from_dict(values))
        plans = wrapper_plans(bound.to_code(config))
        (plan,) = (plan for plan in plans if plan["kind"] == WORKLIST)
        assert plan["device_split_sizes"] is True
        position, dtype = plan["layout_idx"], plan.get("device_layout_dtype")
        held = CuteLaunchDescriptor.of(plans).held_layouts
        assert held == (() if dtype is None else ((position, dtype),))
        return plans, position, dtype

    def launched(
        plans: list[dict[str, object]], position: int, layout: torch.Tensor
    ) -> list[str]:
        """The steps of a launch of ``plans`` with ``layout`` at its place
        among the kernel's arguments."""
        return launch(plans, (*(None,) * position, layout))

    def refused(
        plans: list[dict[str, object]],
        position: int,
        layout: torch.Tensor,
        compiled: object,
    ) -> None:
        with pytest.raises(
            BackendUnsupported,
            match=f"has the element type {layout.dtype}, and its kernel was "
            f"compiled for {compiled}",
        ):
            launched(plans, position, layout)

    def operands(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            _tensor(rows, REDUCTION),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(torch.int32, rows),
        )

    seven = {**ADMISSIONS["ring"], "tcgen05_ab_stages": 7}
    of = {
        dtype: _offsets(dtype, 256) for dtype in (torch.int16, torch.int32, torch.int64)
    }
    with _model(model):
        own = _bind(_own, lambda: operands(256), {}, model)
        into = _bind(_into, lambda: (*operands(256), _tensor(256, COLUMNS)), {}, model)
        small = _bound("own output", model)

        state = own.config_spec.tcgen05
        assert state.grouped_d_shift_supported
        assert not state.grouped_offset_m_pair_reopened
        ring, position, named = plans_of(own, ADMISSIONS["ring"])
        assert named == "torch.int32"
        assert launched(ring, position, of[torch.int32]) == MARSHALLED_STEPS
        for other in (torch.int64, torch.int16):
            refused(ring, position, of[other], named)
        for values in (seven, ADMISSIONS["plain M,N"], ADMISSIONS["M,N panel"]):
            had, position, named = plans_of(own, values)
            assert named is None
            assert launched(had, position, of[torch.int64]) == MARSHALLED_STEPS
        mixed, position, named = plans_of(own, ADMISSIONS["mixed rows"])
        assert named == "torch.int32"
        assert launched(mixed, position, of[torch.int32]) == MARSHALLED_STEPS
        refused(mixed, position, of[torch.int64], named)

        along = _bind(
            _own,
            lambda: (
                _tensor(256, REDUCTION),
                _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
                _offsets(torch.int32, 256),
            ),
            {},
            model,
        )
        state = along.config_spec.tcgen05
        assert state.grouped_device_rhs_n_major
        assert state.grouped_device_mn_major_b_offered
        assert state.grouped_d_shift_supported
        m_n, position, named = plans_of(along, ADMISSIONS["plain M,N"])
        assert named == "torch.int32"
        assert launched(m_n, position, of[torch.int32]) == MARSHALLED_STEPS
        for other in (torch.int64, torch.int16):
            refused(m_n, position, of[other], named)
        had, position, named = plans_of(along, ADMISSIONS["pair"])
        assert named is None
        assert launched(had, position, of[torch.int64]) == MARSHALLED_STEPS
        n_first = _bind(
            _own_n_first,
            lambda: (
                _tensor(256, REDUCTION),
                _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2),
                _offsets(torch.int32, 256),
            ),
            {},
            model,
        )
        m_n, position, named = plans_of(
            n_first, {**ADMISSIONS["plain M,N"], "block_sizes": [128, 256, 64]}
        )
        assert named == "torch.int32"
        refused(m_n, position, of[torch.int64], named)

        state = into.config_spec.tcgen05
        assert not state.grouped_d_shift_supported
        assert not state.grouped_offset_m_pair_reopened
        m_n, position, named = plans_of(into, ADMISSIONS["plain M,N"])
        assert named == "torch.int32"
        assert launched(m_n, position, of[torch.int32]) == MARSHALLED_STEPS
        refused(m_n, position, of[torch.int64], named)
        pair, position, named = plans_of(into, ADMISSIONS["pair"])
        assert named is None
        assert launched(pair, position, of[torch.int64]) == MARSHALLED_STEPS
        guarded, _, named = plans_of(into, ADMISSIONS["M,N immutable A"])
        assert named is None
        (worklist,) = (plan for plan in guarded if plan["kind"] == WORKLIST)
        assert worklist["borrowed_read_layouts"][2] == ("torch.int32", (1,))

        assert small.config_spec.tcgen05.grouped_offset_m_pair_reopened
        reopened, position, named = plans_of(small, ADMISSIONS["pair"])
        assert named == "torch.int64"
        assert launched(reopened, position, _offsets(torch.int64)) == MARSHALLED_STEPS
        refused(reopened, position, _offsets(torch.int32), named)
        code = small.to_code(small.config_spec.default_config())
        assert not _is_worklist(code)
        plans = wrapper_plans(code) if "_helion_cute_wrapper_plans" in code else []
        assert launched(plans, position, _offsets(torch.int32)) == MARSHALLED_STEPS


def test_a_launch_is_held_to_the_layout_type_that_a_plan_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher holds a launch to the element type that a worklist's
    plan names for its layout (``device_layout_dtype``), on the path of a
    launch that no cache serves and ahead of everything it builds. A layout
    of that type is launched and recorded as the last launch; that guard
    and the fast relaunch's pin each tensor's element type, so a launch
    that they serve is of that type too. A layout of any other type is
    refused by name and nothing is built: a wider one, a narrower signed
    one, an unsigned one of the same width. No entry is read (the layouts
    here have no storage), so a launch is judged the same whatever its
    layout holds, under CUDA graph capture as outside it. A kernel of two
    worklists is held by the layout of each. A plan that names no type
    holds a launch to none (a worklist that the bind had; one whose rows
    the host reads), and a launch with fewer arguments than a plan names is
    left to the checks that follow."""
    launch = marshalled_launch(monkeypatch)
    meta = torch.device("meta")

    def layout(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(5, dtype=dtype, device=meta)

    device = {"kind": WORKLIST, "layout_idx": 1, "device_layout_dtype": "torch.int32"}
    a = torch.zeros(4)
    assert launch([device], (a, layout(torch.int32))) == MARSHALLED_STEPS
    for other in (torch.int64, torch.int16, torch.uint32):
        with pytest.raises(
            BackendUnsupported,
            match=f"has the element type {other}, and its kernel was compiled "
            "for torch.int32, the type of its bind",
        ):
            launch([device], (a, layout(other)))
    two = [device, {**device, "layout_idx": 2}]
    with pytest.raises(BackendUnsupported, match="the element type torch.int64"):
        launch(two, (a, layout(torch.int32), layout(torch.int64)))
    own = (a, layout(torch.int32), layout(torch.int32))
    assert launch(two, own) == MARSHALLED_STEPS
    beyond = [{**device, "layout_idx": 5}]
    assert launch(beyond, (a, layout(torch.int64))) == MARSHALLED_STEPS
    unnamed = [{"kind": WORKLIST, "layout_idx": 1}]
    assert launch(unnamed, (a, layout(torch.int64))) == MARSHALLED_STEPS


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(("rows", "spacing"), [(128, 1), (256, 1), (256, 256)])
def test_row_stride_held_as_a_symbol_gets_nothing_added(
    rows: int, spacing: int, model: str
) -> None:
    """An output that the kernel allocates with a row stride it computes
    from an integer argument: a bind traces the argument as a symbol, with
    static shapes too, so the stride is no number, and the allocator's proof
    covers the base alone. No bound of the symbol is proved, so the output
    is not proven to lie within the reach of the row indices, whatever the
    argument was when the bind was made (rows 1,536 elements apart, which
    fit, or 512 * 65,538, which leave 32-bit indices at row 64), and the
    host code that computes the stride is none that a key holds. Such a bind
    is offered nothing that is added: on 128 rows it keeps its tile, with
    the default and no seed (the table has that row for the far spacing); on
    256 rows it keeps the worklist default and seeds without a ring past
    seven stages, an M,N worklist or a flat warp field among them."""
    kernel = helion.kernel(
        _own_spaced.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )
    args = (
        _tensor(rows, REDUCTION),
        _tensor(GROUPS, COLUMNS, REDUCTION),
        _offsets(rows=rows),
        spacing,
    )
    with _model(model):
        bound = (
            cpu_bind(kernel, args) if model == "B200" else kernel._bind_isolated(args)
        )
        spec = bound.config_spec
        state = spec.tcgen05
        assert bound.env.index_dtype is torch.int32
        assert not state.grouped_worklist_index_reach_proven
        assert not state.grouped_offset_m_pair_reopened
        assert not state.grouped_warp_mma_search_supported
        default = spec.default_config()
        seeds = spec.compiler_seed_configs
        if rows == 128:
            assert default.get("tcgen05_grouped_mode") is None
            assert seeds == []
            assert not _is_worklist(bound.to_code(default))
            return
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert _is_worklist(bound.to_code(default))
        assert seeds
        for seed in seeds:
            assert not seed.config.get("cute_collective_mma")
            for admission in ("ring", "M,N immutable A", "M,N D shift", "plain M,N"):
                assert not _carries(admission, seed.config), admission


# name -> (kernel, arguments, settings beside the kernel's own, a pattern of
# the planner's refusal of the default or None where the default compiles).
# 256 rows of four groups, or the host worklist's 512: a buffer whose default
# is a worklist. One bind for each fact of a bind's layouts that withholds
# the worklist seeds from a bind whose reach is proven, and for each way a
# bind comes by a reach that is not: a tensor out of it, a stride that the
# bind holds as a symbol, a call of the host code that the compiler does not
# know, a kernel without static shapes.
NOT_PROVEN: dict[
    str,
    tuple[
        helion.Kernel,
        Callable[[], tuple[object, ...]],
        dict[str, object],
        str | None,
    ],
] = {
    # (no TensorMap addresses A; the output's last row starts 255 * 2**25
    # elements from its first)
    "A off a boundary, rows of the caller's output apart": (
        _into,
        lambda: (
            _tensor(256, REDUCTION, off=True),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
            apart(_tensor(256, COLUMNS), 1 << 25, 1),
        ),
        {},
        "rank3 RHS TMA pipeline was disabled",
    ),
    # (the descriptor that the device builds does not address the
    # destination: the default compiled, and the launcher refuses such a
    # destination at each launch)
    "columns and rows of the caller's output apart": (
        _into,
        lambda: (
            _tensor(256, REDUCTION),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
            apart(_tensor(256, COLUMNS), 1 << 24, 8),
        ),
        {},
        None,
    ),
    "rows of A apart": (
        _own,
        lambda: (
            apart(_tensor(256, REDUCTION), 1 << 24, 1),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
        ),
        {},
        "failed checks: .*contiguous_a_packed",
    ),
    "groups of the weights apart": (
        _own,
        lambda: (
            _tensor(256, REDUCTION),
            apart(_tensor(GROUPS, COLUMNS, REDUCTION), 1 << 30, REDUCTION, 1),
            _offsets(rows=256),
        ),
        {},
        REFUSALS["compact"][1],
    ),
    # (one of the two outputs that the host code picks lies one element off
    # a boundary and the other has its rows 2**25 elements apart: the
    # default compiled, and the launcher refuses the destination off a
    # boundary at a launch that picks it)
    "a selection of two outputs, one off a boundary, one with rows apart": (
        _into_selected,
        lambda: (
            _tensor(256, REDUCTION),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
            _tensor(256, COLUMNS, off=True),
            apart(_tensor(256, COLUMNS), 1 << 25, 1),
            1,
        ),
        {},
        None,
    ),
    # (the fixed descriptor does not map the destination: as above, the
    # default compiled and the launcher refuses the destination)
    "host worklist, rows of the caller's output apart": (
        _external_into,
        lambda: (
            *_host_operands(),
            apart(_tensor(4 * 128, COLUMNS), 1 << 23, 1),
        ),
        {},
        None,
    ),
    "host worklist, rows of A apart": (
        _external_into,
        lambda: (
            apart(_tensor(4 * 128, REDUCTION), 1 << 23, 1),
            *_host_operands()[1:],
            _tensor(4 * 128, COLUMNS),
        ),
        {},
        "failed checks: .*contiguous_a_packed",
    ),
    # Rows that the kernel lays 512 * 65,538 elements apart by an integer
    # argument, a stride the bind holds as a symbol (row 64 starts at
    # element 2,147,549,184), and A one element into its allocation.
    "A off a boundary, rows of the own output apart by an argument": (
        _own_spaced,
        lambda: (
            _tensor(256, REDUCTION, off=True),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
            256,
        ),
        {},
        "rank3 RHS TMA pipeline was disabled",
    ),
    # A call of the host code that the compiler does not know stands ahead
    # of the loop: it may restride the compact output so that its rows lie
    # out of reach at the launch. A is padded, which withholds the worklist
    # from the same kernel without the call.
    "a host call ahead of the loop, rows of A padded": (
        _into_behind_a_call,
        lambda: (
            _spread((256, REDUCTION), (REDUCTION + 8, 1)),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
            _tensor(256, COLUMNS),
        ),
        {},
        "failed checks: .*contiguous_a_packed",
    ),
    # A matrix that the groups share is a worklist where its output is
    # proved to be none of the kernel's reads, which a selection of two
    # outputs of the caller's is not: the kernel is a worklist all the same,
    # and the planner refuses it for A ahead of its output.
    "a matrix that the groups share, rows of A apart, a selected output": (
        _shared_into_selected,
        lambda: (
            apart(_tensor(256, 256), 1 << 24, 1),
            _tensor(256, 256),
            _offsets(dtype=torch.int32, rows=256),
            _tensor(256, 256),
            _tensor(256, 256),
            1,
        ),
        {},
        "failed checks: .*contiguous_a_packed",
    ),
    # The same kernel over compact tensors behind a call of the host code.
    # A selection of two outputs of the caller's can return an input: the
    # worklist that the kernel keeps is refused where it is compiled, for
    # what is known against its output.
    "a matrix that the groups share, a host call, a selected output": (
        _shared_behind_a_call,
        lambda: (
            _tensor(256, 256),
            _tensor(256, 256),
            _offsets(dtype=torch.int32, rows=256),
            _tensor(256, 256),
            _tensor(256, 256),
            1,
            False,
        ),
        {},
        "needs an output that is none of the kernel's reads",
    ),
    # An output that the kernel allocates ahead of the call is no recorded
    # allocation behind it, and nothing is known against it: the worklist
    # compiles.
    "a matrix that the groups share, a host call, an output of its own": (
        _shared_behind_a_call,
        lambda: (
            _tensor(256, 256),
            _tensor(256, 256),
            _offsets(dtype=torch.int32, rows=256),
            _tensor(256, 256),
            _tensor(256, 256),
            1,
            True,
        ),
        {},
        None,
    ),
    # A kernel without static shapes, bound as the lowering binds one.
    "columns of the caller's output apart, no static shapes": (
        _into,
        lambda: (
            _tensor(256, REDUCTION),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
            _spread((256, COLUMNS), (8 * COLUMNS, 8)),
        ),
        {"static_shapes": False},
        None,
    ),
    "host worklist, rows of the caller's output padded, no static shapes": (
        _external_into,
        lambda: (*_host_operands(), _spread((4 * 128, COLUMNS), (COLUMNS + 8, 1))),
        {"static_shapes": False},
        None,
    ),
}


_HOST_NOT_PROVEN = [name for name in NOT_PROVEN if name.startswith("host worklist")]


def test_a_bind_given_the_generic_default_is_launched_within_reach_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bind every grouped schedule of which is refused has the default it
    has without the worklist, the generic lowering, which addresses a tensor
    out of the reach of its row indices outside its storage. Nothing at such
    a bind proves the tensors of a launch within that reach, so its kernels
    state the limit and the places of their tensors
    (``_helion_cute_index_reach``), and the launcher refuses a launch with a
    tensor past it, by sizes and strides alone: the bind with rows of A
    ``1 << 24`` elements apart under 32-bit row indices compiles its
    default, and its own launch is refused; a launch on compact tensors is
    taken. The statement is made where the refusal takes the place of a
    default that would have been promoted
    (``grouped_worklist_default_displaced``): a bind that keeps its worklist
    states nothing. The tables of test_cute_grouped_read_sink.py hold the
    statement for each of their binds, those without static shapes among
    them, whose default was no worklist and whose launches are what they
    were."""
    launch = marshalled_launch(monkeypatch)

    def stated(bound: BoundKernel) -> tuple[list[dict[str, object]], object]:
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_default_refused
        default = spec.default_config()
        assert "tcgen05_grouped_mode" not in default.config
        code = bound.to_code(default)
        assert not _is_worklist(code)
        (reach,) = re.findall(
            r"\._helion_cute_index_reach = (\(.*\))$", code, re.MULTILINE
        )
        plans = wrapper_plans(code) if "_helion_cute_wrapper_plans" in code else []
        return plans, ast.literal_eval(reach)

    with _model("B200"):
        source, arguments, settings, _refusal = NOT_PROVEN[
            "a matrix that the groups share, rows of A apart, a selected output"
        ]
        bound = _bind(source, arguments, settings, "B200")
        assert bound.env.index_dtype is torch.int32
        plans, reach = stated(bound)
        limit, places = reach
        assert limit == 2**31 - 1 and places
        compact = tuple(
            _tensor(4, 4) if place in places else None
            for place in range(max(places) + 1)
        )
        assert launch(plans, compact, _helion_cute_index_reach=reach) == (
            MARSHALLED_STEPS
        )
        far = apart(_tensor(256, 256), 1 << 24, 1)
        span = 255 * (1 << 24) + 255
        for place in places:
            with pytest.raises(
                BackendUnsupported,
                match=re.escape(
                    f"argument {place} of this launch has its last element "
                    f"{span} elements from its first, and the kernel addresses "
                    f"at most {limit}"
                ),
            ):
                launch(
                    plans,
                    (*compact[:place], far, *compact[place + 1 :]),
                    _helion_cute_index_reach=reach,
                )
        # (without the statement the same launch is taken)
        assert launch(plans, (far, *compact[1:])) == MARSHALLED_STEPS
        near = _bind(
            *NOT_PROVEN[
                "a matrix that the groups share, a host call, a selected output"
            ][:3],
            "B200",
        )
        assert stated(near)[1] == reach
        kept = _bound("own output", "B200")
        assert not kept.config_spec.tcgen05.grouped_worklist_default_refused
        assert not kept.config_spec.tcgen05.grouped_worklist_default_displaced
        assert "_helion_cute_index_reach" not in kept.to_code(
            kept.config_spec.default_config()
        )
        assert bound.config_spec.tcgen05.grouped_worklist_default_displaced


def test_apart_of_an_empty_tensor_maps_no_file() -> None:
    """A tensor without elements has no extent to map: the helper gives an
    empty plain tensor with the strides."""
    far = apart(torch.empty((0, COLUMNS), dtype=torch.bfloat16), 1 << 25, 1)
    assert type(far) is torch.Tensor
    assert (tuple(far.shape), far.stride()) == ((0, COLUMNS), (1 << 25, 1))


# 22 cases: the eleven binds of ``NOT_PROVEN`` whose worklist the device
# splits, on both device models (the three host worklists follow). A bind is
# needed for the fact that withholds the seeds of its twin whose reach is
# proven (an operand no TensorMap addresses, a store that is not
# addressable, operands that are not compact, an output of a shared matrix
# that is not proved fresh: one that can be an input, and one that nothing
# is known against) and for the way its reach is not proven (a tensor out of
# it, a stride held as a symbol, a host call of unknown effect, no static
# shapes); a model because the seeds a bind is listed are the model's.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "name", [name for name in NOT_PROVEN if name not in _HOST_NOT_PROVEN]
)
def test_bind_whose_reach_is_not_proven_keeps_the_plan_it_had(
    name: str, model: str
) -> None:
    """A tensor whose last element starts 2**31 elements or more from its
    first is out of the reach of 32-bit row indices, and the generic lowering
    addresses it outside its storage. A stride that the bind holds as a
    symbol may make such a tensor at a launch, and so may any stride of a
    kernel without static shapes. The reach of these binds is not proven,
    and each has a fact that withholds the worklist seeds from a bind whose
    reach is (the table's rows), whose default is then the generic
    lowering's. These keep the default they had, the promoted worklist: the
    planner refuses it for an operand as it did, and it compiles as it did
    into a destination that no descriptor of the worklist addresses, which
    the launcher refuses at each launch. The worklist of a matrix that the
    groups share compiles as it did into an output that nothing is known
    against, and is refused into one that a host selection can make an
    input: that bind keeps its seeds, and its default is the one it has
    without the worklist, which compiles. They keep their seeds as they were listed, with none taken out
    for their layouts, and they are offered nothing that is added."""
    _assert_keeps_the_plan_it_had(NOT_PROVEN[name], model)


# 6 cases: the three host worklists of ``NOT_PROVEN`` (rows of the
# destination or of A out of reach, a destination off its fixed descriptor
# without static shapes) on both device models, apart from the others
# because a host worklist is seeded and promoted on the validated CuTe DSL
# release alone.
@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", _HOST_NOT_PROVEN)
def test_host_worklist_whose_reach_is_not_proven_keeps_the_plan_it_had(
    name: str, model: str
) -> None:
    """The same of a host worklist: its rows out of reach, or without static
    shapes."""
    _assert_keeps_the_plan_it_had(NOT_PROVEN[name], model)


_WIDE: dict[str, object] = {"index_dtype": torch.int64}


def _wide_operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A of 256 packed rows, the weights and their offsets (64-bit)."""
    return (
        _tensor(256, REDUCTION),
        _tensor(GROUPS, COLUMNS, REDUCTION),
        _offsets(rows=256),
    )


# Binds under 64-bit row indices: the caller's output on a boundary, and one
# whose columns lie apart (which no descriptor of the worklist addresses),
# each with host code that a bind's key holds and behind a call of a function
# that the compiler does not know.
WIDE: dict[
    str,
    tuple[
        helion.Kernel,
        Callable[[], tuple[object, ...]],
        dict[str, object],
        str | None,
    ],
] = {
    "the caller's output": (
        _into,
        lambda: (*_wide_operands(), _tensor(256, COLUMNS)),
        _WIDE,
        None,
    ),
    "the caller's output behind a call": (
        _into_behind_a_call,
        lambda: (*_wide_operands(), _tensor(256, COLUMNS)),
        _WIDE,
        None,
    ),
    "columns of the caller's output apart": (
        _into,
        lambda: (*_wide_operands(), _spread((256, COLUMNS), (8 * COLUMNS, 8))),
        _WIDE,
        None,
    ),
    "columns of the caller's output apart behind a call": (
        _into_behind_a_call,
        lambda: (*_wide_operands(), _spread((256, COLUMNS), (8 * COLUMNS, 8))),
        _WIDE,
        None,
    ),
}


# 8 cases: the four binds of ``WIDE`` on both device models. A bind is
# needed for what its twin under 32-bit row indices is offered (the deeper
# ring and ``retire_idle``, or no worklist seed) and for its host code (of
# the constructs that a key holds, or not: neither bind is held); a model
# because the seeds a bind is listed are the model's.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", list(WIDE))
def test_bind_under_64_bit_row_indices_keeps_the_plan_it_had(
    name: str, model: str
) -> None:
    """Under 64-bit row indices every tensor lies within reach, whatever the
    host code holds. What is added to a bind rests on more than the reach:
    on the sizes, strides and storages of its trace, which are a launch's
    only where the bind is held: its host code is written in the constructs
    that the key holds, and the key holds its caller, which it does under
    row indices with a limit alone (``ir_passes.key_host_values_pass``;
    what no key holds of a call, a held bind asks of each before it
    launches, ``host_values.refuse_unheld_launches``). So no bind is held
    under 64-bit row
    indices, behind a call of a function that the compiler does not know or
    without one: it is offered nothing that is added and keeps the plan it
    had, its seeds as they were listed, the promoted worklist for its
    default, no guard of the caller's output, and a default that compiles
    as it did into a destination that no descriptor of the worklist
    addresses (the launcher refuses it at each launch). The same kernel
    without the call under 32-bit row indices is held: offered the deeper
    ring and ``retire_idle`` into the output on a boundary, and without a
    worklist seed into the one whose columns lie apart."""
    source, arguments, settings, _ = WIDE[name]
    _assert_keeps_the_plan_it_had(WIDE[name], model, torch.int64)
    with _model(model):
        bound = _bind(source, arguments, settings, model)
        # No guard of a caller's output is handed out here. Behind a call
        # that the compiler does not know the bind proves no argument
        # apart, and the worklist's own alias guard asks the launch.
        code = bound.to_code(bound.config_spec.default_config())
        assert ("helion_mma_dag_alias" in code) is (source is _into_behind_a_call)
        assert "borrowed_read_layouts" not in code
        twin = _bind(_into, arguments, {}, model)
        state = twin.config_spec.tcgen05
        assert twin.env.index_dtype is torch.int32
        assert state.grouped_worklist_index_reach_proven
        addressed = name.startswith("the caller's output")
        assert state.grouped_guarded_d_shift_supported == addressed
        assert _offered(twin, "ring") == addressed
        assert _offered(twin, "retire_idle") == addressed
        assert bool(twin.config_spec.compiler_seed_configs) == addressed


@pytest.mark.parametrize("model", MODELS)
def test_guard_is_not_handed_out_under_64_bit_row_indices(model: str) -> None:
    """The caller's output on a boundary. Under 32-bit row indices the bind
    is handed the guard of a caller's output, and its worklists on an
    immutable descriptor compile under it. Under 64-bit ones the bind is
    not held and no guard is handed out: each of those configs is refused
    as it is for a caller's output that has no guard."""
    source, arguments, settings, _ = WIDE["the caller's output"]
    with _model(model):
        twin = _bind(source, arguments, {}, model)
        bound = _bind(source, arguments, settings, model)
        assert bound.env.index_dtype is torch.int64
        for admission, refusal in (
            ("one CTA", "one"),
            ("N,M immutable A", "pure"),
            ("M,N immutable A", "pure"),
        ):
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            guarded = twin.to_code(twin.config_spec.normalized_config(config))
            assert "helion_mma_dag_alias" in guarded, admission
            error, pattern = REFUSALS[refusal]
            with pytest.raises(error, match=pattern):
                bound.to_code(bound.config_spec.normalized_config(config))


@pytest.mark.parametrize("model", MODELS)
def test_output_off_a_boundary_under_64_bit_row_indices_keeps_the_plan_it_had(
    model: str,
) -> None:
    """An output of the caller's that starts off a 16-byte boundary, whose
    residue the bind knows. Under 32-bit row indices the bind is held and
    has no worklist seed: the store's descriptor does not address that
    tensor, and its default is the one without the worklist. Under 64-bit
    ones the bind is not held: it keeps the plan it had, the promoted
    worklist for a default, which is refused where it is compiled, as it
    was."""

    def arguments() -> tuple[object, ...]:
        return (*_wide_operands(), _tensor(256, COLUMNS, off=True))

    _assert_keeps_the_plan_it_had(
        (_into, arguments, _WIDE, REFUSALS["residue, not held"][1]),
        model,
        torch.int64,
    )
    with _model(model):
        twin = _bind(_into, arguments, {}, model)
        assert twin.env.index_dtype is torch.int32
        assert twin.config_spec.tcgen05.grouped_worklist_index_reach_proven
        assert not twin.config_spec.compiler_seed_configs
        default = twin.config_spec.default_config()
        assert default.get("tcgen05_grouped_mode") is None
        assert not _is_worklist(twin.to_code(default))


def _wide_host_operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_host_operands`` with rows of 64-bit integers, which a host
    worklist reads under 64-bit row indices."""
    a, weights, rows = _host_operands()
    return a, weights, rows.to(torch.int64)


@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize("model", MODELS)
def test_host_worklist_under_64_bit_row_indices_keeps_the_plan_it_had(
    model: str,
) -> None:
    """The same of a host worklist into rows of the caller's that are
    padded, which its fixed descriptor does not map: under 32-bit row
    indices the bind is held and has no worklist seed; under 64-bit ones it
    keeps the plan it had and compiles as it did, and the launcher refuses
    the destination."""

    def padded() -> torch.Tensor:
        return _spread((4 * 128, COLUMNS), (COLUMNS + 8, 1))

    _assert_keeps_the_plan_it_had(
        (_external_into, lambda: (*_wide_host_operands(), padded()), _WIDE, None),
        model,
        torch.int64,
    )
    with _model(model):
        twin = _bind(_external_into, lambda: (*_host_operands(), padded()), {}, model)
        assert twin.env.index_dtype is torch.int32
        assert twin.config_spec.tcgen05.grouped_worklist_index_reach_proven
        assert not twin.config_spec.compiler_seed_configs


@skipUnlessTcgen05RuntimeNPtx
@pytest.mark.parametrize("model", MODELS)
def test_host_worklist_under_unsigned_row_indices_keeps_every_seed_it_had(
    model: str,
) -> None:
    """Into the same padded rows under unsigned row indices, in whose type
    no worklist schedule reads the rows of the table
    (``cute_mma.worklist_schedule_reads_layout``). Each worklist config of
    such a bind is refused where it is compiled, and a shorter list serves
    it nothing: held as it is, the bind keeps every seed it had, the ones on
    the fixed descriptor among them, in their order. Its list is the one it
    has under 64-bit row indices, where no bind is held."""

    def arguments() -> tuple[object, ...]:
        return (*_host_operands(), _spread((4 * 128, COLUMNS), (COLUMNS + 8, 1)))

    with _model(model):
        unread, wide = (
            _bind(_external_into, arguments, {"index_dtype": index}, model)
            for index in (torch.uint32, torch.int64)
        )
        assert unread.config_spec.tcgen05.grouped_worklist_index_reach_proven
        assert not wide.config_spec.tcgen05.grouped_worklist_index_reach_proven
        kept = wide.config_spec.compiler_seed_configs
        assert kept and unread.config_spec.compiler_seed_configs == kept


@pytest.mark.parametrize("model", MODELS)
def test_ring_under_64_bit_row_indices_is_refused_where_it_is_compiled(
    model: str,
) -> None:
    """The eight-stage N,M ring into an output of the kernel's own: under
    32-bit row indices the bind takes it. Under 64-bit ones the bind is not
    held: normalization refuses the ring by the bind's fact, and a config
    that reaches the planner without that fact meets the same refusal
    there; seven stages, the depth such a worklist had, compile as
    before."""
    ring = helion.Config.from_dict(dict(ADMISSIONS["ring"]))
    seven = helion.Config.from_dict({**ADMISSIONS["ring"], "tcgen05_ab_stages": 7})
    with _model(model):
        twin = _bind(_own, _wide_operands, {}, model)
        assert twin.env.index_dtype is torch.int32
        assert twin.config_spec.tcgen05.grouped_worklist_index_reach_proven
        assert _is_worklist(twin.to_code(twin.config_spec.normalized_config(ring)))
        bound = _bind(_own, _wide_operands, _WIDE, model)
        state = bound.config_spec.tcgen05
        assert bound.env.index_dtype is torch.int64
        assert not state.grouped_worklist_index_reach_proven
        with pytest.raises(InvalidConfig, match=REFUSALS["reach"][1]):
            bound.config_spec.normalize(ring)
        with (
            patch.object(state, "grouped_worklist_index_reach_proven", True),
            pytest.raises(BackendUnsupported, match=REFUSALS["reach"][1]),
        ):
            bound.to_code(bound.config_spec.normalized_config(ring))
        assert _is_worklist(bound.to_code(bound.config_spec.normalized_config(seven)))


# 8 cases: the two spellings of the call under the two index types, on both
# device models. A spelling is needed because a bind's key holds neither and
# the host trace sees only the method call's receiver; an index type because
# the reach is proven under one and not under the other; a model because the
# seeds a bind is listed are the model's.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("index", [torch.int32, torch.int64])
@pytest.mark.parametrize("through_a_value", [False, True])
def test_layout_changed_in_place_takes_nothing_that_is_added(
    through_a_value: bool, index: torch.dtype, model: str
) -> None:
    """Weights that a call of the host code may transpose in place, by the
    method call or by the same method called through a value: neither is a
    construct that a bind's key holds. Under 32-bit row indices the reach of
    such a bind is not proven. Under 64-bit ones it is, and the bind is
    offered nothing that is added all the same: in both spellings it keeps
    what it had on its 128 rows, no worklist seed and the generic lowering's
    default. The same kernel without the call is offered the 256-row pair
    under 32-bit row indices, where it is held, and keeps its 128 rows
    under 64-bit ones, where no bind is."""
    settings: dict[str, object] = {"index_dtype": index}
    with _model(model):
        bound = _bind(
            _own_restrided,
            lambda: (*_operands(), 0, through_a_value),
            settings,
            model,
        )
        spec = bound.config_spec
        assert bound.env.index_dtype is index
        assert not spec.tcgen05.grouped_worklist_index_reach_proven
        assert not spec.tcgen05.grouped_offset_m_pair_reopened
        assert not _offered(bound, "pair")
        twin = _bind(_own, _operands, settings, model)
        held = index is torch.int32
        assert twin.config_spec.tcgen05.grouped_worklist_index_reach_proven == held
        assert twin.config_spec.tcgen05.grouped_offset_m_pair_reopened == held
        assert _offered(twin, "pair") == held


def test_held_proof_given_holds_a_bind_within_reach() -> None:
    """``held_proof_given`` is how a test asks what a held bind is planned
    under 64-bit row indices, where no bind is held: for a bind that is made
    and rendered inside it, the held proof answers as the reach proof does.
    The worklist into its own output under 64-bit row indices is not held
    as it is bound and is refused the eight-stage ring (the test above);
    inside it is held and takes the ring. A bind one of whose tensors lies
    out of reach is held nowhere."""
    ring = helion.Config.from_dict(dict(ADMISSIONS["ring"]))
    with _model("B200"):
        bare = _bind(_own, _wide_operands, _WIDE, "B200")
        assert not bare.config_spec.tcgen05.grouped_worklist_index_reach_proven
        with held_proof_given():
            given = _bind(_own, _wide_operands, _WIDE, "B200")
            assert given.env.index_dtype is torch.int64
            assert given.config_spec.tcgen05.grouped_worklist_index_reach_proven
            assert _is_worklist(
                given.to_code(given.config_spec.normalized_config(ring))
            )
            far = _bind(*NOT_PROVEN["rows of A apart"][:3], "B200")
            assert far.env.index_dtype is torch.int32
            assert not far.config_spec.tcgen05.grouped_worklist_index_reach_proven


def _assert_keeps_the_plan_it_had(
    bind: tuple[
        helion.Kernel,
        Callable[[], tuple[object, ...]],
        dict[str, object],
        str | None,
    ],
    model: str,
    index: torch.dtype = torch.int32,
) -> None:
    source, arguments, settings, refusal = bind
    with _model(model):
        bound = _bind(source, arguments, settings, model)
        spec = bound.config_spec
        state = spec.tcgen05
        assert bound.env.index_dtype is index
        assert not state.grouped_worklist_index_reach_proven
        default = spec.default_config()
        if state.grouped_worklist_default_refused:
            # Something is known against the output of a matrix that the
            # groups share: each grouped schedule is refused, none is
            # promoted, and the default the bind has without the worklist
            # compiles.
            assert refusal is not None
            assert "tcgen05_grouped_mode" not in default.config
            assert not _is_worklist(bound.to_code(default))
            (worklist, *_) = (
                seed
                for seed in spec.compiler_seed_configs
                if seed.get("tcgen05_grouped_mode") == "worklist_nm"
            )
            with pytest.raises(BackendUnsupported, match=refusal):
                bound.to_code(worklist)
        else:
            assert default["tcgen05_grouped_mode"] == "worklist_nm"
            if refusal is None:
                assert _is_worklist(bound.to_code(default))
            else:
                with pytest.raises(BackendUnsupported, match=refusal):
                    bound.to_code(default)
        assert not state.grouped_offset_m_pair_reopened
        assert not state.grouped_warp_mma_search_supported
        assert not state.grouped_guarded_d_shift_supported
        assert not state.grouped_retire_idle_supported
        seeds = spec.compiler_seed_configs
        assert seeds
        for seed in seeds:
            assert not seed.config.get("cute_collective_mma")
            for admission in ("ring", "host ring", "retire_idle", "plain M,N"):
                assert not _carries(admission, seed.config), admission
        # The list with the filters of a bind's layouts taken out.
        with (
            patch.object(
                heuristics,
                "_nm_seeds_on_admitted_inputs",
                lambda seeds, analysis: list(seeds),
            ),
            patch.object(
                heuristics,
                "_grouped_worklist_families_within_footprint",
                lambda spec, families, preferred: (list(families), preferred),
            ),
            patch.object(
                heuristics, "_host_seed_takes_fixed_descriptor", return_value=False
            ),
        ):
            listed = _bind(source, arguments, settings, model).config_spec
        assert seeds == listed.compiler_seed_configs
        assert default == listed.default_config()


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("output", ["own", "caller's"])
def test_worklist_with_a_spare_tensor_out_of_reach_keeps_its_list(
    output: str, model: str
) -> None:
    """A kernel whose worklist passes every proof, with one more argument
    that lies out of reach: a vector that no statement of the kernel reads,
    512 elements 2**23 apart. Nothing is withheld from its twin within
    reach, which is offered what is added: into an output of its own the
    flat warp fields and M,N seeds with the plain seed of each tile ahead of
    the variants; into the caller's output the guarded worklists and
    ``retire_idle``. Out of reach the bind keeps the list it had and its
    default, the worklist: into its own output none of the flat warp seeds
    is among its seeds, and its M,N seeds come as their family listed them
    before, no plain seed leading; into the caller's output it has neither
    guarded fact and none of their seeds."""
    source = _beside if output == "own" else _into_spare
    kernel = helion.kernel(
        source.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )

    def bind(vector: torch.Tensor) -> BoundKernel:
        values: tuple[object, ...] = (
            _tensor(256, REDUCTION),
            _tensor(GROUPS, COLUMNS, REDUCTION),
            _offsets(rows=256),
        )
        if output == "own":
            values = (*values, vector, _side(), "none")
        else:
            values = (*values, _tensor(256, COLUMNS), vector)
        return (
            cpu_bind(kernel, values)
            if model == "B200"
            else kernel._bind_isolated(values)
        )

    def m_n(bound: BoundKernel) -> list[helion.Config]:
        return [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        ]

    with _model(model):
        near, far = bind(_side()), bind(apart(_side(), 1 << 23))
        spec = far.config_spec
        state = spec.tcgen05
        assert _is_worklist(far.to_code(spec.default_config()))
        assert not state.grouped_warp_mma_search_supported
        assert not any(
            seed.config.get("cute_collective_mma")
            for seed in spec.compiler_seed_configs
        )
        # Given explicitly, the ring past seven stages is refused by the
        # reach; the twin within reach compiles it.
        ring = helion.Config.from_dict(dict(ADMISSIONS["ring"]))
        with pytest.raises(InvalidConfig, match=REFUSALS["reach"][1]):
            spec.normalize(ring)
        assert _is_worklist(near.to_code(near.config_spec.normalized_config(ring)))
        if output == "caller's":
            twin = near.config_spec.tcgen05
            assert twin.grouped_retire_idle_supported
            assert twin.grouped_guarded_d_shift_supported
            assert _offered(near, "retire_idle")
            assert _offered(near, "M,N immutable A")
            assert not _offered(near, "M,N D shift")
            assert not state.grouped_retire_idle_supported
            assert not state.grouped_guarded_d_shift_supported
            assert not _offered(far, "retire_idle") and m_n(far) == []
            # ... and so is the one-CTA worklist of the launch guard, which
            # its seeds carry as they did: no guard is planned for it.
            one = helion.Config.from_dict(dict(ADMISSIONS["one CTA"]))
            assert _offered(far, "one CTA")
            with pytest.raises(BackendUnsupported, match=REFUSALS["one"][1]):
                far.to_code(spec.normalized_config(one))
            assert _is_worklist(near.to_code(near.config_spec.normalized_config(one)))
            return
        assert near.config_spec.tcgen05.grouped_warp_mma_search_supported
        family = {
            "groups": GROUPS,
            "n": COLUMNS,
            "k": REDUCTION,
            "b_major": "k",
            "dtype_bytes": 2,
            "output_dtype_bytes": 2,
            "capacity_bytes": _FACTS[model].smem_capacity_bytes,
            "rows": 256,
        }
        listed = heuristics._tcgen05_grouped_mn_device_tile_seeds(
            spec, **family, established=True
        )
        led = heuristics._tcgen05_grouped_mn_device_tile_seeds(spec, **family)
        # (the prefix-adaptive recipes follow the family in either list)
        assert listed and m_n(far)[: len(listed)] == listed
        assert led != listed and len(led) == len(listed)
        assert all(seed in listed for seed in led)
        assert m_n(near)[: len(led)] == led


@pytest.mark.parametrize("model", MODELS)
def test_rows_that_overlap_under_64_bit_row_indices_are_judged_at_the_launch(
    model: str,
) -> None:
    """Rows of the caller's output 16 bytes apart, which overlap. Under
    32-bit row indices the bind is held, and a device worklist's rows are
    judged where it is bound and where a config is compiled: the bind has no
    worklist seed, and the worklist given explicitly is refused by name.
    Under 64-bit ones the bind is not held and that judgment is not made:
    it keeps the plan it had, and its default, the same worklist, compiles
    as it did (the launcher refuses the destination at each launch)."""

    def arguments() -> tuple[object, ...]:
        return (*_wide_operands(), _spread((256, COLUMNS), (8, 1)))

    _assert_keeps_the_plan_it_had((_into, arguments, _WIDE, None), model, torch.int64)
    with _model(model):
        named = _bind(_into, arguments, _WIDE, model).config_spec.default_config()
        twin = _bind(_into, arguments, {"index_dtype": torch.int32}, model)
        spec = twin.config_spec
        assert twin.env.index_dtype is torch.int32
        assert spec.tcgen05.grouped_worklist_index_reach_proven
        assert not spec.compiler_seed_configs
        with pytest.raises(
            BackendUnsupported,
            match=r"cannot address out: stride\(0\)=8 \(rows overlap\) ",
        ):
            twin.to_code(spec.normalized_config(named))


@pytest.mark.parametrize("model", MODELS)
def test_placed_rows_take_the_mn_worklist_with_immutable_a(model: str) -> None:
    """A bind whose rows the lanes place into two destinations is offered one
    admission, the M,N worklist with immutable A: its default and every seed
    carry it, and it stores the placed rows. A plain M,N config a caller
    names stores them too, in the worklist's order or in a named panel
    with its rows mixed or not. Every other admission is refused by name: the
    N,M worklists (the pair, the deep ring, the one-CTA worklist, immutable
    A) where they are compiled, ``retire_idle`` and the D shift when they
    are normalized. Its tiles are whole 256-row tiles, so it has no reopened
    128-row pair."""
    with _model(model):
        bound = _bound("rows the lanes place", model)
        spec = bound.config_spec
        state = spec.tcgen05
        assert state.grouped_row_placement
        assert not state.grouped_offset_m_pair_reopened
        assert not state.grouped_retire_idle_supported
        assert not state.grouped_guarded_d_shift_supported
        offers = (spec.default_config(), *spec.compiler_seed_configs)
        assert len(offers) > 1
        assert all(_carries("M,N immutable A", config.config) for config in offers)
        assert PLACED_STORE in bound.to_code(spec.default_config())
        for admission, cell in zip(_DEVICE, PLACED, strict=True):
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            if cell in ("offered", "explicit"):
                code = bound.to_code(spec.normalized_config(config))
                assert _is_worklist(code) and PLACED_STORE in code, admission
                continue
            error, pattern = REFUSALS[cell]
            with pytest.raises(error, match=pattern):
                bound.to_code(spec.normalized_config(config))


# 4 cases: the two rows of ``PROGRAM`` on both device models (a model's
# budgets decide what a bind is seeded).
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", PROGRAM)
def test_a_program_takes_the_admissions_its_destinations_allow(
    name: str, model: str
) -> None:
    """A bind whose lanes store a program is a worklist in every offer. Into
    one caller's output it is seeded the plain M,N worklist and the guarded
    N,M worklists (one CTA; the pair with immutable A), and a config that
    names the deep N,M ring or the M,N worklist with immutable A stores the
    program too. With a second destination the guarded worklists are refused
    where they are compiled. ``retire_idle`` and the D shift are refused when
    they are normalized, for either. A named panel, with its rows mixed or
    not, is a config a caller names for either: the stores of these programs
    go into callers' tensors, which hold the panel behind the launch guard."""
    with _model(model):
        bound = _program_bound(name, model)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        offers = (spec.default_config(), *spec.compiler_seed_configs)
        assert wp.WORKLIST_PROGRAM in bound.to_code(spec.default_config())
        for admission, cell in zip(_DEVICE, PROGRAM[name], strict=True):
            carried = [_carries(admission, config.config) for config in offers]
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            if cell in ("offered", "seeded", "explicit"):
                assert (cell == "explicit") != any(carried), admission
                assert cell != "offered" or all(carried), admission
                code = bound.to_code(spec.normalized_config(config))
                assert _is_worklist(code) and wp.WORKLIST_PROGRAM in code, admission
                if admission in ("M,N panel", "mixed rows"):
                    assert _guarded(code), admission
                continue
            assert not any(carried), admission
            error, pattern = REFUSALS[cell]
            with pytest.raises(error, match=pattern):
                bound.to_code(spec.normalized_config(config))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _program_spare(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    spare: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_own`` with a program in place of the accumulator's store, into two
    tensors of the kernel's own: the SwiGLU gate of its paired columns
    (panels of two packets of eight) and
    the gate columns themselves.  One more tensor argument, which no
    statement reads."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns // 2), device=a.device, dtype=a.dtype)
    kept = torch.empty((rows, columns // 2), device=a.device, dtype=a.dtype)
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
        value = acc.to(out.dtype)
        panels = value.reshape(row_tile.block_size, column_tile.block_size // 16, 2, 8)
        gate, up = hl.split(panels.permute(0, 1, 3, 2))
        gate = gate.reshape(row_tile.block_size, column_tile.block_size // 2)
        up = up.reshape(row_tile.block_size, column_tile.block_size // 2)
        halves = column_tile.begin // 2 + hl.arange(column_tile.block_size // 2)
        hl.store(kept, [row_indices[:, None], halves], gate, extra_mask=valid[:, None])
        gated = (gate.float() * (1.0 / (1.0 + torch.exp(-gate.float())))) * up.float()
        hl.store(
            out,
            [row_indices[:, None], halves],
            gated.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out, kept


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _program_spare_one(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    spare: torch.Tensor,
) -> torch.Tensor:
    """``_program_spare`` with the gate's one store: a program that passes
    the pure worklist's proof by itself."""
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    out = torch.empty((rows, columns // 2), device=a.device, dtype=a.dtype)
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
        value = acc.to(out.dtype)
        panels = value.reshape(row_tile.block_size, column_tile.block_size // 16, 2, 8)
        gate, up = hl.split(panels.permute(0, 1, 3, 2))
        gate = gate.reshape(row_tile.block_size, column_tile.block_size // 2)
        up = up.reshape(row_tile.block_size, column_tile.block_size // 2)
        halves = column_tile.begin // 2 + hl.arange(column_tile.block_size // 2)
        gated = (gate.float() * (1.0 / (1.0 + torch.exp(-gate.float())))) * up.float()
        hl.store(
            out,
            [row_indices[:, None], halves],
            gated.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


def _spare_vector_bind(
    model: str, weights: str, *, far: bool, kind: str = "own"
) -> BoundKernel:
    """A worklist that passes every proof, over 256 rows of four groups and
    ``stored`` weights or weights stored ``along N``, beside a spare vector
    that no statement reads, which lies within the reach of the row indices
    or (``far``) has its 512 elements 2**23 apart.  ``kind`` is the bind:
    ``own``, ``_beside`` with no statement beside it, into its own output;
    ``caller's``, ``_into_spare``, into a caller's; ``program``,
    ``_program_spare``, a program into its own; ``one store``,
    ``_program_spare_one``, a program with one store.  Inside
    ``_model(model)``."""
    weight = _tensor(GROUPS, COLUMNS, REDUCTION)
    if weights == "along N":
        weight = _tensor(GROUPS, REDUCTION, COLUMNS).transpose(1, 2)
    operands = (
        _tensor(256, REDUCTION),
        weight,
        torch.arange(GROUPS + 1, dtype=torch.int64) * 64,
    )
    spare = apart(_side(), 1 << 23) if far else _side()
    kernel, values = {
        "own": (_beside, (*operands, spare, _side(), "none")),
        "caller's": (_into_spare, (*operands, _tensor(256, COLUMNS), spare)),
        "program": (_program_spare, (*operands, spare)),
        "one store": (_program_spare_one, (*operands, spare)),
    }[kind]
    # (32-bit row indices, as every bind of the table: ``_bind``)
    return _bind(kernel, lambda: values, {}, model)


@pytest.mark.parametrize("model", MODELS)
def test_weights_stored_along_n_beside_a_far_vector_get_no_mn_worklist(
    model: str,
) -> None:
    """Weights stored along N are offered the M,N worklist where every
    tensor of the kernel is proven within the reach of its row indices.
    With a spare vector within reach the bind has the offer: M,N seeds, a
    panel seed among them, and the panel facts.  With the vector out of
    reach nothing is added to the plan the bind had: no offer, no M,N seed,
    no panel fact and no extents for a panel's domain, and the worklist of
    its default is the N,M one."""

    def m_n(bound: BoundKernel) -> list[helion.Config]:
        return [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_grouped_worklist_orientation") == "mn"
        ]

    with _model(model):
        near = _spare_vector_bind(model, "along N", far=False)
        far = _spare_vector_bind(model, "along N", far=True)
        twin = near.config_spec.tcgen05
        assert twin.grouped_worklist_index_reach_proven
        assert twin.grouped_device_mn_major_b_offered
        assert twin.grouped_named_mn_panel_supported
        assert twin.grouped_panel_extents == (GROUPS, 256, COLUMNS)
        assert m_n(near) and _offered(near, "M,N panel")
        state = far.config_spec.tcgen05
        assert not state.grouped_worklist_index_reach_proven
        assert not state.grouped_device_mn_major_b_offered
        assert not state.grouped_named_mn_panel_supported
        assert not state.grouped_program_mn_panel_supported
        assert state.grouped_panel_extents is None
        assert m_n(far) == []
        default = far.config_spec.default_config()
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert default.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"


# 4 cases.  The weights' layout is an axis because it decides which added
# config a bind can name at all (the M,N worklist and its panel over weights
# stored along N; the mixed rows of the pure worklist's own panel over
# stored ones); the model because the planner that refuses is the model's.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("weights", ["stored", "along N"])
def test_far_vector_bind_compiles_no_config_that_is_added(
    weights: str, model: str
) -> None:
    """A config that names what is added compiles with a spare vector
    within reach and is refused with it out of reach, when it is normalized
    or, for the M,N worklist over weights stored along N, by the planner's
    check that refused it before such weights were launched.  Handed to the
    planner as if normalization had passed it (the state's fact set), each
    is refused where it is compiled."""
    reach = (InvalidConfig, "not proven to lie within the reach of its row indices")
    refusals = {
        "along N": {
            "plain M,N": (
                BackendUnsupported,
                "failed checks: .*k_major_b_grouped_for_mn",
            ),
            "M,N panel": REFUSALS["panel"],
            "mixed rows": REFUSALS["panel"],
        },
        "stored": {"mixed rows": reach},
    }[weights]
    compiled = {
        "plain M,N": "failed checks: .*k_major_b_grouped_for_mn",
        "M,N panel": "failed checks: .*k_major_b_grouped_for_mn",
        "mixed rows": (
            "failed checks: .*k_major_b_grouped_for_mn"
            if weights == "along N"
            else reach[1]
        ),
    }
    with _model(model):
        near = _spare_vector_bind(model, weights, far=False)
        far = _spare_vector_bind(model, weights, far=True)
        spec = far.config_spec
        for admission, (error, pattern) in refusals.items():
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            code = near.to_code(near.config_spec.normalized_config(config))
            assert _is_worklist(code), admission
            with pytest.raises(error, match=pattern):
                far.to_code(spec.normalized_config(config))
            with (
                patch.object(spec.tcgen05, "grouped_worklist_index_reach_proven", True),
                patch.object(spec.tcgen05, "grouped_named_mn_panel_supported", True),
                pytest.raises(BackendUnsupported, match=compiled[admission]),
            ):
                far.to_code(spec.normalized_config(config))
        if weights == "stored":
            # The pure worklist's own panel is no addition: it compiles.
            config = helion.Config.from_dict(dict(ADMISSIONS["M,N panel"]))
            assert _is_worklist(far.to_code(spec.normalized_config(config)))
            # Epilogue rounds beside an M,N worklist without the output
            # shift are refused where the config is normalized within reach,
            # and out of reach where the store renders, as they were.
            rounds = helion.Config.from_dict(
                {**ADMISSIONS["plain M,N"], "tcgen05_epi_round_subtiles": 2}
            )
            with pytest.raises(InvalidConfig, match="an M,N grouped worklist stores"):
                near.config_spec.normalized_config(rounds)
            with pytest.raises(InvalidConfig, match="needs whole epilogue subtiles"):
                far.to_code(spec.normalized_config(rounds))


# 6 cases.  The bind is an axis because each names its panel by a proof of
# its own, which the planner asks again (the launch guard of a caller's
# output; every store of a program; a program of one store, which the pure
# worklist's proof passes, by name); the model because the planner that
# refuses is the model's.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", ["caller's", "program", "one store"])
def test_far_vector_bind_names_no_panel_that_is_added(kind: str, model: str) -> None:
    """Beyond the pure worklist's own, a panel is named where a caller's
    output holds the worklist's proof behind the launch guard and where
    every store of a program goes into storage the kernel allocates.  With
    a spare vector within reach each such bind has the fact and compiles
    the panel.  With the vector out of reach it has no fact and the config
    is refused when it is normalized; handed to the planner as if
    normalization had passed it, it is refused where it is compiled: a
    program of one store too, whose store alone passes the pure worklist's
    proof."""
    config = helion.Config.from_dict(dict(ADMISSIONS["M,N panel"]))
    with _model(model):
        near = _spare_vector_bind(model, "stored", far=False, kind=kind)
        far = _spare_vector_bind(model, "stored", far=True, kind=kind)
        twin = near.config_spec.tcgen05
        assert twin.grouped_named_mn_panel_supported
        assert twin.grouped_program_mn_panel_supported is (kind != "caller's")
        code = near.to_code(near.config_spec.normalized_config(config))
        assert _is_worklist(code) and "tcgen05_grouped_panel" in code
        assert _guarded(code) is (kind == "caller's")
        assert (wp.WORKLIST_PROGRAM in code) is (kind != "caller's")
        spec = far.config_spec
        state = spec.tcgen05
        assert not state.grouped_named_mn_panel_supported
        assert not state.grouped_program_mn_panel_supported
        error, pattern = REFUSALS["panel"]
        with pytest.raises(error, match=pattern):
            far.to_code(spec.normalized_config(config))
        with (
            patch.object(state, "grouped_worklist_index_reach_proven", True),
            patch.object(state, "grouped_named_mn_panel_supported", True),
            pytest.raises(BackendUnsupported, match="device MN panel raster requires"),
        ):
            far.to_code(spec.normalized_config(config))


def _index_64_bind(model: str, weights: str, *, static_shapes: bool) -> BoundKernel:
    """``_own`` under 64-bit row indices, which reach every element, over
    ``stored`` weights or weights stored ``along N``, in a kernel with
    static shapes or without them.  Inside ``_model(model)``."""
    name = "own output" if weights == "stored" else "weights stored along N"
    kernel, operands, _ = BINDS[name]
    settings = {"static_shapes": static_shapes, "index_dtype": torch.int64}
    return _bind(kernel, operands, settings, model)


# 4 cases.  The weights' layout is an axis because it decides which added
# config a bind can name at all (the M,N worklist and its panel over weights
# stored along N; the mixed rows of the pure worklist's own panel over
# stored ones); the model because the planner that refuses is the model's.
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("weights", ["stored", "along N"])
def test_kernel_without_static_shapes_compiles_no_config_that_is_added(
    weights: str, model: str
) -> None:
    """Under 64-bit row indices every tensor lies within reach, in a kernel
    with static shapes or without them, and no bind is held; the binds are
    made where the held proof answers as the reach proof does
    (``held_proof_given``), so that the reach is not what the second lacks.
    What is added still needs
    static shapes: a kernel without them is bound once for calls it was not
    traced from (bound here as the Inductor lowering binds one), and keeps
    the worklist configs it had.  A config that names what is added
    compiles with static shapes and is refused without them, when it is
    normalized or, for the M,N worklist over weights stored along N, by the
    planner's check that refused it before such weights were launched.
    Handed to the planner as if normalization had passed it (the state's
    facts set), each is refused where it is compiled.  The bind without
    static shapes has no panel fact, no extents for a panel's domain and no
    offer."""
    shapes = (InvalidConfig, REFUSALS["shapes"][1])
    refusals = {
        "along N": {
            "plain M,N": REFUSALS["major"],
            "M,N panel": REFUSALS["panel"],
            "mixed rows": REFUSALS["panel"],
        },
        "stored": {"mixed rows": shapes},
    }[weights]
    compiled = REFUSALS["major"][1] if weights == "along N" else shapes[1]
    with _model(model), held_proof_given():
        static = _index_64_bind(model, weights, static_shapes=True)
        dynamic = _index_64_bind(model, weights, static_shapes=False)
        twin = static.config_spec.tcgen05
        assert twin.grouped_worklist_index_reach_proven
        assert twin.grouped_worklist_traced_strides_hold
        assert twin.grouped_named_mn_panel_supported
        assert twin.grouped_panel_extents == (GROUPS, ROWS, COLUMNS)
        assert twin.grouped_device_mn_major_b_offered is (weights == "along N")
        spec = dynamic.config_spec
        state = spec.tcgen05
        # (the index type proves the reach; static shapes are what it lacks)
        assert state.grouped_worklist_index_reach_proven
        assert not state.grouped_worklist_traced_strides_hold
        assert not state.grouped_named_mn_panel_supported
        assert not state.grouped_program_mn_panel_supported
        assert state.grouped_panel_extents is None
        assert not state.grouped_device_mn_major_b_offered
        for admission, (error, pattern) in refusals.items():
            config = helion.Config.from_dict(dict(ADMISSIONS[admission]))
            code = static.to_code(static.config_spec.normalized_config(config))
            assert _is_worklist(code), admission
            with pytest.raises(error, match=pattern):
                dynamic.to_code(spec.normalized_config(config))
            with (
                patch.object(state, "grouped_worklist_traced_strides_hold", True),
                patch.object(state, "grouped_named_mn_panel_supported", True),
                pytest.raises(BackendUnsupported, match=compiled),
            ):
                dynamic.to_code(spec.normalized_config(config))
        if weights == "stored":
            # The pure worklist's own panel is no addition: it compiles.
            config = helion.Config.from_dict(dict(ADMISSIONS["M,N panel"]))
            assert _is_worklist(dynamic.to_code(spec.normalized_config(config)))
            # Epilogue rounds beside an M,N worklist without the output
            # shift are refused where the config is normalized with static
            # shapes, and without them where the store renders, as they
            # were.
            rounds = helion.Config.from_dict(
                {**ADMISSIONS["plain M,N"], "tcgen05_epi_round_subtiles": 2}
            )
            with pytest.raises(InvalidConfig, match="an M,N grouped worklist stores"):
                static.config_spec.normalized_config(rounds)
            with pytest.raises(InvalidConfig, match="needs whole epilogue subtiles"):
                dynamic.to_code(spec.normalized_config(rounds))
