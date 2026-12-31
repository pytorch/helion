"""CPU render pins for the tcgen05 role-local persistent-loop families of a
plain GEMM (the grouped families are in ``test_cute_role_local_grouped_renders``),
and what the bind plans for a host worklist that no worklist config compiles.

Each family test binds one kernel on the fake sm100 target the
DeepGEMM-selected tests use, renders one explicit ``helion.Config``, checks
the marker that proves the render reached its builder in
``helion/_compiler/cute/tcgen05/scheduler_pids.py``, and journals the whole
render in ``test_cute_role_local_renders.expected_cute`` (the refusal of a
kernel with products in two K loops, the host worklists whose product a
loop or a branch of the tile loop runs, and the order of the TMEM permit
calls, journal nothing):

* F1 ``_build_role_local_while``: per-role ``StaticPersistentTileScheduler``
  (cluster_m 1 / 2, without the PDL wait) and the one-shot form.
* F2 ``_build_role_local_while_with_scheduler`` + P1
  ``_build_scheduler_warp_role_local_while``: the static scheduler warp and
  its mailbox consumers; the store-warp aux merge; the full/edge split.
* F6 ``_build_c_input_warp_role_local_while``: the C-input warp with the
  SIMT and the TMA aux producer.
* P3 ``_build_scheduler_warp_role_local_while_clc``: CLC at cluster_m 1,
  cluster_m 2 (peer broadcast) and cluster_n 2 (four peers).

``TestWorklistScaffolding`` binds host worklists whose scalar scaffolding
feeds a statement beside the product (a branch, a second store, a loop the
record bounds, a ``while``, a device print, an atomic update): the bind
plans no worklist for them, and its device cases run their default over
a table a worklist takes.
``TestWorklistTableWrites`` pins what a table written past its version
counter binds to.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from test.cute_population_contracts import tcgen05_mma_support

import helion
from helion import exc
from helion._compiler.cute import cute_mma
from helion._compiler.cute import memory_ops as cute_memory_ops
from helion._compiler.cute import target_facts
from helion._compiler.cute.grouped_worklist import (
    tcgen05_grouped_worklist_compatible_source_m_tiles,
)
from helion._compiler.cute.loop_nesting import k_loop_branches
from helion._compiler.cute.loop_nesting import k_loop_in_a_loop
from helion._compiler.cute.tcgen05.scheduler_pids import _k_loop_is_nested
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_block_sizes
from helion._compiler.device_ir import RootGraphInfo
from helion._compiler.generate_ast import GenerateAST
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import skipUnlessTcgen05RuntimeNPtx
from helion._testing.cute_codegen import codegen_skip_reason
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_dense_tcgen05 import make_bias_residual_gelu_kernel
from helion._testing.cute_dense_tcgen05 import make_tcgen05_persistent_config
from helion._testing.cute_mixed_stores import mm_add_in_a_loop
from helion._testing.cute_mixed_stores import mm_and_products_in_a_loop
import helion.language as hl
from helion.language import _tracing_ops
from helion.runtime.cute.launcher import _tcgen05_grouped_tensor_cache_key

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator

    from helion._compiler.device_ir import GraphInfo
    from helion.runtime.kernel import BoundKernel

# Renders on a CPU target: the CPU lane runs them without a GPU.
pytestmark = pytest.mark.cpu_only

if matchesBackends(["cute"]):
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")

# Family markers: the variable or call only that builder emits.
F1_TILE_SCHEDULER = (
    "tcgen05_role_local_0_tile_sched = cutlass.utils.StaticPersistentTileScheduler"
)
MAILBOX_VALID = "tcgen05_role_local_0_valid"
SCHEDULER_WARP_TILE_SCHEDULER = "tcgen05_scheduler_warp_tile_sched"
CLC_BIDX = "tcgen05_clc_bidx"
CLC_PEER_BROADCAST = "_cute_store_shared_remote_x4"
CLC_PEER_N = "tcgen05_clc_sched_peer_n"
C_INPUT_WARP_VALID = "tcgen05_c_input_warp_valid"
FULL_VALID = "_full_valid"
EDGE_VALID = "_edge_valid"
SCHEDULER_WARP_FULL_TILE = "tcgen05_scheduler_warp_full_tile"
ROLE_LOCAL_WHILE = "while tcgen05_role_local"
PDL_WAIT = "cute.arch.griddepcontrol_wait()"
STORE_WARP_AUX_PRODUCER = "tcgen05_aux_pipeline.producer_acquire"
STORE_WARP_C_STORE_EDGE = "tcgen05_c_store_edge.consumer_wait"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_matmul(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + residual[tile_m, tile_n]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_k_loop_matmuls(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two plain products in two K loops over one registered block."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    other = torch.empty((m, n), dtype=a.dtype, device=a.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            second = torch.addmm(second, c[tile_m, tile_k], d[tile_k, tile_n])
        other[tile_m, tile_n] = second.to(other.dtype)
    return out, other


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_matmul_a_branch(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    """A plain product on each side of a branch of the device."""
    m, k = a.shape
    _, n = b.shape
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        if tile_m.begin < 128:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc
        else:
            second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                second = torch.addmm(second, a[tile_m, tile_k], b[tile_k, tile_n])
            other[tile_m, tile_n] = second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_matmuls_and_two_stores(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    """Two plain products in two K loops, and then both stores."""
    m, k = a.shape
    _, n = b.shape
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            second = torch.addmm(second, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
        other[tile_m, tile_n] = second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_k_loop_matmuls_a_branch(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    """Two plain products in two K loops under a branch of the device."""
    m, k = a.shape
    _, n = b.shape
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        if tile_m.begin < 128:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc
            second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                second = torch.addmm(second, a[tile_m, tile_k], b[tile_k, tile_n])
            other[tile_m, tile_n] = second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_k_loop_matmuls(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two plain products in one K loop."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    other = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            second = torch.addmm(second, c[tile_m, tile_k], d[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        other[tile_m, tile_n] = second.to(other.dtype)
    return out, other


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_matmul(
    a: torch.Tensor, b: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    """One plain product, run again while a counter on the device asks."""
    m, k = a.shape
    _, n = b.shape
    out = torch.zeros((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        i = hl.zeros([], dtype=torch.int32)
        while i < count[0]:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = out[tile_m, tile_n] + acc.to(out.dtype)
            i = i + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_under_a_block_size_test(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One plain product under a test of a block size, which codegen folds."""
    m, k = a.shape
    _, n = b.shape
    out = torch.zeros((m, n), dtype=a.dtype, device=a.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        if block_m >= 64:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _worklist(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """A host worklist: records of a group, its first row, its rows to load
    and its rows to store."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
    return out


def _worklist_storing_a_record(
    a: torch.Tensor,
    weights: torch.Tensor,
    records: torch.Tensor,
    target: hl.constexpr,
) -> torch.Tensor:
    """Clear a record's count or a separate element of the same allocation."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    if target == "disjoint":
        counts = records[-1, :]
        worklist = records[:-1, :]
    else:
        worklist = records
        counts = worklist[:, 2]
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        if target == "renamed view":
            dst = counts
            dst[w] = 0
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        if target == "table":
            worklist[w, 2] = 0
        elif target != "renamed view":
            counts[w] = 0
    return out


def _twice_run_worklist(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with its product in a loop of the tile loop."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        for _ in range(2):
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(
                out,
                [row_index, n],
                accum.to(out.dtype),
                extra_mask=(local < store_rows)[:, None],
            )
    return out


def _twice_run_one_mask_worklist(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_twice_run_worklist`` with one mask for its load and its store."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        local = m.index
        row_index = start + local
        live = local < worklist[w, 2]
        for _ in range(2):
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [row_index, k], extra_mask=live[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(out, [row_index, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


def _while_run_worklist(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with its product in a ``while`` on a device counter."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        i = hl.zeros([], dtype=torch.int32)
        while i < count[0]:
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(
                out,
                [row_index, n],
                accum.to(out.dtype),
                extra_mask=(local < store_rows)[:, None],
            )
            i = i + 1
    return out


def _worklist_under_a_record_test(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with its product under a test of its record."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        if load_rows > 0:
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(
                out,
                [row_index, n],
                accum.to(out.dtype),
                extra_mask=(local < store_rows)[:, None],
            )
    return out


def _worklist_body_under_a_record_test(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with its whole tile body under a test of its record."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        if worklist[work.begin, 2] > 0:
            w = work.begin
            g = worklist[w, 0]
            start = worklist[w, 1]
            load_rows = worklist[w, 2]
            store_rows = worklist[w, 3]
            local = m.index
            row_index = start + local
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(
                out,
                [row_index, n],
                accum.to(out.dtype),
                extra_mask=(local < store_rows)[:, None],
            )
    return out


def _worklist_with_a_second_store(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a second store beside its product: the row index
    of every row it stores."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    seen = torch.zeros((a.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        hl.store(
            seen, [row_index], row_index.to(torch.int32), extra_mask=local < store_rows
        )
    return out, seen


def _worklist_with_a_side_branch(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a branch on its record beside its product: a flag
    for every record that loads a row."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        if load_rows > 0:
            flags[w] = 1
    return out, flags


def _worklist_with_side_loops(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_worklist`` with two loops beside its product that its record
    bounds: one ends at the rows to load, one begins at the rows to store."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    short = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        for _ in hl.grid(load_rows):
            flags[w] = 1
        for _ in hl.grid(store_rows, 256):
            short[w] = 1
    return out, flags, short


def _worklist_with_a_side_while(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a ``while`` beside its product that reads its
    record: the condition the rows to load, the body the rows to store."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        i = hl.zeros([], dtype=torch.int32)
        while i < load_rows:
            flags[w] = store_rows
            i = i + 1
    return out, flags


def _worklist_with_a_loop_met_twice(
    a: torch.Tensor,
    weights: torch.Tensor,
    worklist: torch.Tensor,
    form: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a loop beside its product that takes the rows to
    load twice: as an operand, for a read in its body, and through a value
    computed from them, which ``form`` puts at the loop's end, in a
    ``while``'s condition or in a store of the body."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        doubled = load_rows * 2
        if form == "end":
            for _ in hl.grid(doubled):
                _read = load_rows + 2
                flags[w] = 1
        elif form == "while":
            i = hl.zeros([], dtype=torch.int32)
            while i < doubled:
                _read = load_rows + 2
                flags[w] = 1
                i = i + 64
        else:
            for _ in hl.grid(2):
                _read = load_rows + 2
                flags[w] = doubled
    return out, flags


def _worklist_with_a_side_print(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with a device print of its record beside its product."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        hl.device_print("rows", load_rows)
    return out


def _worklist_with_a_side_prefetch(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with a prefetch at its record's first row and one at the
    record itself beside its product."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        hl.prefetch(a, [start, 0])
        hl.prefetch(worklist, [w, 2])
    return out


def _worklist_with_a_read_in_a_side_loop(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a loop beside its product that takes the rows to
    load for a read alone and stores a second read of the table, which is
    no scaffolding of the schedule."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        again = worklist[w, 3]
        for _ in hl.grid(2):
            _read = load_rows + 2
            flags[w] = again
    return out, flags


def _worklist_with_a_tuple_loop(
    a: torch.Tensor,
    weights: torch.Tensor,
    worklist: torch.Tensor,
    form: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a loop over two dimensions beside its product
    whose ends are written as a tuple: ``form`` puts the rows to load among
    them, or has the body read the rows for nothing beside a store of a
    second read of the table, with the loop's second argument left out or
    written as ``None``."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        if form == "bound":
            for _i, _j in hl.grid((load_rows, 1)):
                flags[w] = 1
        elif form == "read":
            again = worklist[w, 3]
            for _i, _j in hl.grid((2, 1)):
                _read = load_rows + 2
                flags[w] = again
        else:
            again = worklist[w, 3]
            for _i, _j in hl.grid((2, 1), None):
                _read = load_rows + 2
                flags[w] = again
    return out, flags


# A loop over two dimensions inside a device loop, its end written as an
# explicit None, and the same loop with its second argument left out.  No
# docstrings: the generated host function copies them.
def _nested_grid_with_a_none_end(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for t in hl.grid(x.size(0)):
        for i, j in hl.grid([x.size(1), x.size(2)], None):
            out[t, i, j] = x[t, i, j] + 1
    return out


def _nested_grid_without_an_end(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for t in hl.grid(x.size(0)):
        for i, j in hl.grid([x.size(1), x.size(2)]):
            out[t, i, j] = x[t, i, j] + 1
    return out


def _worklist_with_a_side_atomic(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with an atomic update beside its product that adds the
    rows to load."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    flags = torch.zeros((worklist.size(0),), dtype=torch.int32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        hl.atomic_add(flags, [w], load_rows)
    return out, flags


def _worklist_added_by_an_atomic(
    a: torch.Tensor, weights: torch.Tensor, worklist: torch.Tensor
) -> torch.Tensor:
    """``_worklist`` with its product added to the output's rows by an
    atomic update in place of the store."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.zeros(
        (a.size(0), weights.size(1)), dtype=torch.float32, device=a.device
    )
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.atomic_add(out, [row_index, n], accum)
    return out


def _worklist_with_a_store_at_a_tile(
    a: torch.Tensor,
    weights: torch.Tensor,
    worklist: torch.Tensor,
    form: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with one statement beside its product, a write into
    ``seen`` but for the print. ``form`` says what it writes and where:

    - ``"rows"``, ``"columns"``: the tile's own per-element index, at the row
      tile or at the column tile;
    - ``"a second read"``, ``"a second read at the columns"``: a field of the
      record read a second time, a load of its own that is no value the
      schedule replaces and no index of a tile;
    - ``"a load"``: the rows of ``bias``, loaded at the row tile;
    - ``"a made value"``: zeros made at the row tile's shape;
    - ``"in a loop"``, ``"under a device value"``: the store of the load in a
      loop of the tile body, and under a branch on the field read a second
      time;
    - ``"one row"``: the field read a second time, at the row tile's begin,
      which is one element;
    - ``"under a block size"``, ``"the index under a block size"``, ``"the
      rows' index under a block size"``: under ``if bm < 128:``, a branch
      that the row tile's block size decides and a tile of 256 rows does not
      take, the store of the load, that of an index of the row tile taken
      there, and that of the index that the product reads;
    - the same three with ``"... the tile takes"``: under ``if bm >= 128:``,
      which a tile of 256 rows takes;
    - ``"on the other side of a block size"``, ``"on the other side of a
      block size the tile takes"``: the store of the load on the ``else:`` of
      those two branches, a store at one row on their own side;
    - ``"under a K block size of every worklist"``, ``"under a K block size
      of 64"``, ``"under a K block size of 128"``: the store of the load
      under a branch on the K loop's block size, which reaches 64 here:
      ``if bk >= 64:``, ``if bk < 128:`` and ``if bk >= 128:``;
    - ``"through a made index"``, ``"through a loaded index"``: a store
      through a tensor of indices with one for every row of the tile, made at
      the tile's shape (``hl.arange(m.block_size)``) or loaded at the tile;
    - ``"a load at the work tile"``: a load at the work tile, stored there;
    - ``"a load in a loop that stores nothing"``: the load, read in a loop of
      the tile body by a statement that stores nothing;
    - ``"a print of a load"``, ``"a print of a load through the index"``, ``"a
      print of a load at the work tile"``: no write, a device print of the
      load, of a load through a computed index of the row tile
      (``bias[m.index // 2]``), and of a load at the work tile;
    - ``"a print of a load under a block size"``, ``"a print of a second
      read"``: the print of the load under ``if bm < 128:``, and a print of
      the field read a second time, a scalar;
    - ``"a print under a block size the tile takes"``: the load, and its
      print under ``if bm >= 128:``;
    - ``"a made value reduced"``, ``"a print of a made index"``, ``"a print of
      made zeros"``: zeros made at the row tile's shape, summed into one
      element, and device prints of ``hl.arange(m.block_size)`` and of the
      zeros;
    - ``"impure asm on a load"``: an effectful call that takes a tile of ones;
    - ``"an atomic"``: an atomic update of one element by a constant.
    """
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    seen = torch.zeros((256,), dtype=torch.float32, device=a.device)
    if form == "impure asm on a load":
        bias = torch.ones((256,), dtype=torch.float32, device=a.device)
    else:
        bias = torch.zeros((256,), dtype=torch.float32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        if form == "rows":
            seen[m] = local.to(torch.float32)
        elif form == "columns":
            seen[n] = n.index.to(torch.float32)
        elif form == "a second read":
            again = worklist[w, 3]
            seen[m] = again.to(torch.float32)
        elif form == "a second read at the columns":
            again = worklist[w, 3]
            seen[n] = again.to(torch.float32)
        elif form == "a load":
            seen[m] = bias[m]
        elif form == "a made value":
            seen[m] = hl.zeros([m])
        elif form == "in a loop":
            for _ in hl.grid(2):
                seen[m] = bias[m]
        elif form == "under a device value":
            again = worklist[w, 3]
            if again > 0:
                seen[m] = bias[m]
        elif form == "one row":
            again = worklist[w, 3]
            seen[m.begin] = again.to(torch.float32)
        elif form == "under a block size":
            if bm < 128:
                seen[m] = bias[m]
        elif form == "the index under a block size":
            if bm < 128:
                seen[m] = m.index.to(torch.float32)
        elif form == "the rows' index under a block size":
            if bm < 128:
                seen[m] = local.to(torch.float32)
        elif form == "under a block size the tile takes":
            if bm >= 128:
                seen[m] = bias[m]
        elif form == "the index under a block size the tile takes":
            if bm >= 128:
                seen[m] = m.index.to(torch.float32)
        elif form == "the rows' index under a block size the tile takes":
            if bm >= 128:
                seen[m] = local.to(torch.float32)
        elif form == "on the other side of a block size":
            again = worklist[w, 3]
            if bm < 128:
                seen[m.begin] = again.to(torch.float32)
            else:
                seen[m] = bias[m]
        elif form == "on the other side of a block size the tile takes":
            again = worklist[w, 3]
            if bm >= 128:
                seen[m.begin] = again.to(torch.float32)
            else:
                seen[m] = bias[m]
        elif form == "under a K block size of every worklist":
            if bk >= 64:
                seen[m] = bias[m]
        elif form == "under a K block size of 64":
            if bk < 128:
                seen[m] = bias[m]
        elif form == "under a K block size of 128":
            if bk >= 128:
                seen[m] = bias[m]
        elif form == "through a made index":
            again = worklist[w, 3]
            seen[hl.arange(m.block_size)] = again.to(torch.float32)
        elif form == "through a loaded index":
            seen[bias[m].to(torch.int32)] = bias[m]
        elif form == "a load at the work tile":
            seen[work] = bias[work]
        elif form == "a print of a load":
            hl.device_print("bias", bias[m])
        elif form in ("impure asm on a load", "impure asm on a made value"):
            operand = (
                bias[m]
                if form == "impure asm on a load"
                else hl.arange(m.block_size).to(torch.float32)
            )
            hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=f,f",
                [operand],
                torch.float32,
                is_pure=False,
                pack=1,
            )
        elif form == "a print of a load through the index":
            hl.device_print("bias", bias[m.index // 2])
        elif form == "a print of a load at the work tile":
            hl.device_print("bias", bias[work])
        elif form == "a print of a load under a block size":
            if bm < 128:
                hl.device_print("bias", bias[m])
        elif form == "a print under a block size the tile takes":
            kept = bias[m]
            if bm >= 128:
                hl.device_print("bias", kept)
        elif form == "a print of a second read":
            again = worklist[w, 3]
            hl.device_print("again", again)
        elif form == "impure asm on metadata":
            width = hl.full([], bias[m].size(0), torch.float32)
            hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=f,f", [width], torch.float32, is_pure=False, pack=1
            )
        elif form == "a made value reduced":
            seen[w] = hl.zeros([m]).sum()
        elif form == "a print of a made index":
            hl.device_print("index", hl.arange(m.block_size))
        elif form == "a print of made zeros":
            hl.device_print("zeros", hl.zeros([m]))
        elif form == "a load in a loop that stores nothing":
            kept = bias[m]
            for _ in hl.grid(2):
                _unused = kept + 1
        else:
            hl.atomic_add(seen, [w], 1.0)
    return out, seen


def _worklist_with_a_store_under_a_k_block(
    a: torch.Tensor,
    weights: torch.Tensor,
    worklist: torch.Tensor,
    form: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_worklist`` with a K block size registered up to 128, so that a
    worklist config with a K block of 64 and one with 128 are both in the
    bind's reach, and beside its product a store of a load at the row tile
    under a branch on that block size: ``"at 128"`` (``if bk >= 128:``),
    ``"at 64"`` (``if bk < 128:``) or ``"at both"`` (``if bk >= 64:``);
    ``"by a remainder"`` puts it under ``if 97 % (128 - bk) == 1:``, a test
    that no K block of 128 can be asked. Any
    other ``form`` has no such statement."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(128)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    seen = torch.zeros((256,), dtype=torch.float32, device=a.device)
    bias = torch.zeros((256,), dtype=torch.float32, device=a.device)
    for work, m, n in hl.tile(
        [worklist.size(0), 256, weights.size(1)], block_size=[1, bm, bn]
    ):
        w = work.begin
        g = worklist[w, 0]
        start = worklist[w, 1]
        load_rows = worklist[w, 2]
        store_rows = worklist[w, 3]
        local = m.index
        row_index = start + local
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [row_index, k], extra_mask=(local < load_rows)[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(
            out,
            [row_index, n],
            accum.to(out.dtype),
            extra_mask=(local < store_rows)[:, None],
        )
        if form == "at 128":
            if bk >= 128:
                seen[m] = bias[m]
        elif form == "at 64":
            if bk < 128:
                seen[m] = bias[m]
        elif form == "at both":
            if bk >= 64:
                seen[m] = bias[m]
        elif form == "by a remainder":
            if 97 % (128 - bk) == 1:
                seen[m] = bias[m]
    return out, seen


def _offsets_with_a_store_under_a_k_block(
    a: torch.Tensor,
    weights: torch.Tensor,
    ends: torch.Tensor,
    reach: hl.constexpr,
    form: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The grouped product over device offsets, whose worklist reads the
    groups' rows on the device (a device-split kernel), with a K block size
    registered up to ``reach`` and beside its product the store of
    ``_worklist_with_a_store_under_a_k_block``: a load at the row tile under
    a branch on that block size, ``"at 128"`` (``if bk >= 128:``),
    ``"at 64"`` (``if bk < 128:``) or ``"at both"`` (``if bk >= 64:``). Any
    ``"by a remainder"`` puts it under ``if 97 % (128 - bk) == 1:``, a test
    that no K block of 128 can be asked, and ``"by a tile remainder"`` under
    ``if 97 % (256 - bm) == 1:`` with a row block size registered up to 128,
    a test that no row tile of 256 can be asked.  Any other ``form`` has no
    such statement."""
    if form == "by a tile remainder":
        bm = hl.register_block_size(128)
    else:
        bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(reach)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    seen = torch.zeros((256,), dtype=torch.float32, device=a.device)
    bias = torch.zeros((256,), dtype=torch.float32, device=a.device)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        g = group.index.sum()
        start = ends[g]
        size = ends[g + 1] - ends[g]
        rows = start + m.index
        live = m.index < size
        accum = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1), block_size=bk):
            x = hl.load(a, [rows, k], extra_mask=live[:, None])
            accum = torch.addmm(accum, x, weights[g, n, k].T)
        hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
        if form == "at 128":
            if bk >= 128:
                seen[m] = bias[m]
        elif form == "at 64":
            if bk < 128:
                seen[m] = bias[m]
        elif form == "at both":
            if bk >= 64:
                seen[m] = bias[m]
        elif form == "by a remainder":
            if 97 % (128 - bk) == 1:
                seen[m] = bias[m]
        elif form == "by a tile remainder":
            if 97 % (256 - bm) == 1:
                seen[m] = bias[m]
    return out, seen


def _twice_run_offsets(
    a: torch.Tensor, weights: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    """The grouped product over device offsets with its tile body, the K
    loop in it, run twice by a loop of the tile loop."""
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((a.size(0), weights.size(1)), dtype=a.dtype, device=a.device)
    for group, m, n in hl.tile(
        [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
    ):
        for _rep in hl.grid(2):
            g = group.index.sum()
            start = ends[g]
            size = ends[g + 1] - ends[g]
            rows = start + m.index
            live = m.index < size
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [rows, k], extra_mask=live[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(out, [rows, n], accum.to(out.dtype), extra_mask=live[:, None])
    return out


@contextlib.contextmanager
def _bound_over(
    function: object,
    layout: torch.Tensor,
    *more: object,
    k_extent: int = 128,
    static_shapes: bool = True,
    rows: int = 256,
) -> Iterator[BoundKernel[object]]:
    """``function`` bound for a GB300 over activations of ``rows`` rows and a K
    extent of ``k_extent``, the weights of four groups and ``layout`` (and
    ``more`` arguments), inside the CPU target its renders need: with static
    shapes, or without them, where the extents are the bind's hints."""
    model = target_facts.GB300
    args = (
        torch.empty((rows, k_extent), dtype=torch.bfloat16),
        torch.empty((4, 128, k_extent), dtype=torch.bfloat16),
        layout,
        *more,
    )
    with cpu_render_target(
        model,
        mma_support=default_cute_mma_support(),
        matmul_num_sm=model.num_sm,
        reduction_smem_budget_bytes=model.smem_capacity_bytes,
    ):
        # The layout is int32 and a worklist reads a layout of the row
        # indices' type, so the kernel names its index type.
        kernel = helion.kernel(
            function,
            backend="cute",
            static_shapes=static_shapes,
            index_dtype=torch.int32,
        )
        yield cpu_bind(kernel, args, capability=model.capability, num_sm=model.num_sm)


def _bound_host_worklist(
    function: object,
    *more: object,
    k_extent: int = 128,
    static_shapes: bool = True,
) -> contextlib.AbstractContextManager[BoundKernel[object]]:
    """``function`` bound for a GB300 over a table of four records and a K
    extent of ``k_extent`` (and ``more`` arguments), inside the CPU target
    its renders need, with static shapes or without."""
    table = torch.tensor([[group, 64 * group, 64, 64] for group in range(4)]).int()
    return _bound_over(
        function, table, *more, k_extent=k_extent, static_shapes=static_shapes
    )


def _bound_device_worklist(
    function: object, *more: object, rows: int = 256
) -> contextlib.AbstractContextManager[BoundKernel[object]]:
    """``function`` bound for a GB300 over the offsets of four groups that
    share ``rows`` rows evenly (and ``more`` arguments), inside the CPU target
    its renders need."""
    offsets = torch.arange(5, dtype=torch.int32) * (rows // 4)
    return _bound_over(function, offsets, *more, rows=rows)


def _k_loop_of(bound: BoundKernel[object]) -> tuple[list[GraphInfo], torch.fx.Graph]:
    """The graphs of a bind and the body of the K loop that holds its product."""
    graphs = bound.host_function.device_ir.graphs
    (k_loop,) = [
        info.graph
        for info in graphs
        if any("addmm" in str(node.target) for node in info.graph.nodes)
    ]
    return graphs, k_loop


def _tmem_calls(tree: ast.AST) -> list[str]:
    """The ``allocate``, ``relinquish_alloc_permit`` and ``free`` calls of the
    TMEM allocators under ``tree``, in the order of the source."""
    calls = [
        (node.lineno, node.col_offset, node.func.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("allocate", "relinquish_alloc_permit", "free")
        and "tmem_allocator" in ast.unparse(node.func.value)
    ]
    return [name for _line, _column, name in sorted(calls)]


def _gemm_args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
    )


def _residual_gemm_args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    return (*_gemm_args(m, n, k), torch.empty((m, n), dtype=torch.bfloat16))


def _config(**overrides: object) -> helion.Config:
    values: dict[str, object] = {
        "block_sizes": [128, 128, 64],
        "l2_groupings": [1],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
    }
    return helion.Config(**(values | overrides))


_SCHEDULER_WARP: dict[str, object] = {
    "tcgen05_strategy": "role_local_with_scheduler",
    "tcgen05_warp_spec_scheduler_warps": 1,
}
_TWO_CTA: dict[str, object] = {"block_sizes": [256, 256, 128], "tcgen05_cluster_m": 2}


@functools.cache
def _flat_two_k_loop_render() -> str:
    """The flat render of ``_two_k_loop_matmuls``, which two tests read."""
    args = (*_gemm_args(128, 128, 64), *_gemm_args(128, 128, 64))
    return _render(_two_k_loop_matmuls, args, _config(pid_type="flat"))


def _render(
    kernel: object, args: tuple[torch.Tensor, ...], config: helion.Config
) -> str:
    # ``args`` stays referenced here through ``to_code``: the worklist
    # alignment proofs replay the real bound tensors.
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = cpu_bind(kernel, args)
        return bound.to_code(config, output_origin_lines=False)


class RenderPins(TestCase):
    """Marker checks ahead of the journal; the grouped module shares it."""

    def _pin(self, code: str, *present: str, absent: tuple[str, ...] = ()) -> None:
        for marker in present:
            self.assertIn(marker, code)
        for marker in absent:
            self.assertNotIn(marker, code)
        self.assertExpectedJournal(code)


@onlyBackends(["cute"])
class TestRoleLocalRenders(RenderPins):
    # F1: monolithic static persistent, one StaticPersistentTileScheduler per role.
    def test_f1_static_persistent_cluster_m1(self) -> None:
        code = _render(_matmul, _gemm_args(4096, 4096, 1024), _config())
        self._pin(
            code,
            F1_TILE_SCHEDULER,
            ROLE_LOCAL_WHILE,
            PDL_WAIT,
            absent=(MAILBOX_VALID, SCHEDULER_WARP_TILE_SCHEDULER),
        )

    def test_f1_static_persistent_cluster_m2(self) -> None:
        code = _render(_matmul, _gemm_args(4096, 4096, 1024), _config(**_TWO_CTA))
        self._pin(code, F1_TILE_SCHEDULER, ROLE_LOCAL_WHILE, "(2, 1, 1)")

    def test_f1_cluster_m1_without_pdl(self) -> None:
        # ``cute_pdl`` defaults on for tcgen05 kernels; the knob off removes the
        # dependency wait from the role-local prelude.
        code = _render(_matmul, _gemm_args(4096, 4096, 1024), _config(cute_pdl=False))
        self._pin(code, F1_TILE_SCHEDULER, ROLE_LOCAL_WHILE, absent=(PDL_WAIT,))

    def test_f1_one_shot_role_scheduler(self) -> None:
        # 64 full tiles on 148 SMs: one tile per CTA, the body runs once and
        # the role-local loop is omitted.
        code = _render(_matmul, _gemm_args(1024, 1024, 512), _config())
        self._pin(
            code,
            F1_TILE_SCHEDULER,
            absent=(ROLE_LOCAL_WHILE, "advance_to_next_work"),
        )

    # F2 consumers + P1 static scheduler warp.
    def test_f2_p1_scheduler_warp_one_cta(self) -> None:
        code = _render(
            _matmul, _gemm_args(4096, 4096, 1024), _config(**_SCHEDULER_WARP)
        )
        self._pin(
            code,
            MAILBOX_VALID,
            SCHEDULER_WARP_TILE_SCHEDULER,
            absent=(F1_TILE_SCHEDULER, C_INPUT_WARP_VALID, CLC_BIDX),
        )

    def test_f2_store_warp_aux_merge(self) -> None:
        # store_warps=1 without a C-input warp and a TMA aux ring: the store
        # warp's aux producer body is injected into the epilogue role-local
        # while and the C-store drain rides the same warp.
        code = _render(
            _residual_matmul,
            _residual_gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_c_stages=4,
                tcgen05_warp_spec_c_input_warps=0,
                tcgen05_warp_spec_store_warps=1,
                tcgen05_aux_load_mode="tma",
            ),
        )
        self._pin(
            code,
            MAILBOX_VALID,
            STORE_WARP_AUX_PRODUCER,
            STORE_WARP_C_STORE_EDGE,
            absent=(C_INPUT_WARP_VALID,),
        )

    # F6: standalone C-input warp.
    def test_f6_c_input_warp_simt_aux(self) -> None:
        code = _render(
            _residual_matmul,
            _residual_gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_warp_spec_c_input_warps=1,
                tcgen05_aux_load_mode="simt",
            ),
        )
        self._pin(
            code,
            C_INPUT_WARP_VALID,
            MAILBOX_VALID,
            "tcgen05_aux_pipeline = cutlass.pipeline.PipelineAsync.create(",
        )

    def test_f6_c_input_warp_tma_aux(self) -> None:
        code = _render(
            _residual_matmul,
            _residual_gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_warp_spec_c_input_warps=1,
                tcgen05_aux_load_mode="tma",
            ),
        )
        self._pin(
            code,
            C_INPUT_WARP_VALID,
            MAILBOX_VALID,
            "tcgen05_aux_pipeline = cutlass.pipeline.PipelineTmaAsync.create(",
        )

    def test_scheduler_group_product_can_exceed_int32_on_a_small_grid(self) -> None:
        # On this 20-by-20 grid, multiplying the requested group by 20 (10
        # packed) N tiles overflows even Int64. The reached group has 20 rows.
        kernel = make_bias_residual_gelu_kernel()
        with torch.device("meta"):
            args = tuple(
                torch.empty(shape, dtype=torch.bfloat16)
                for shape in ((5000, 5000), (5000, 5000), (5000,), (5000, 5000))
            )
        with (
            cpu_render_target(
                fake_device_sm_count=148,
                smem_budget_bytes=232448,
                reduction_smem_budget_bytes=232448,
            ),
            patch_cute_mma_support(),
        ):
            bound = cpu_bind(kernel, args)
            for cluster_n in (1, 2):
                cfg = make_tcgen05_persistent_config(
                    block_sizes=[256, 256, 128],
                    l2_groupings=[2**62],
                    pid_type="persistent_interleaved",
                    num_warps=4,
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=cluster_n,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=1,
                    tcgen05_c_stages=TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES,
                    tcgen05_l2_swizzle_size=1,
                    tcgen05_acc_wait_placement=TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
                    tcgen05_c_acquire_placement=TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
                    tcgen05_strategy="role_local_with_scheduler",
                    tcgen05_warp_spec_scheduler_warps=1,
                    tcgen05_warp_spec_c_input_warps=1,
                    indexing=["tensor_descriptor"] * bound.config_spec.indexing.length,
                )
                program = ast.parse(bound.to_code(cfg))
                decision = next(
                    line.value
                    for line in ast.walk(program)
                    if isinstance(line, ast.Assign)
                    and isinstance(line.targets[0], ast.Name)
                    and line.targets[0].id == "tcgen05_scheduler_warp_full_tile"
                )
                check = compile(ast.Expression(decision), "<scheduler-vote>", "eval")
                work = SimpleNamespace(tile_idx=[])
                scope = {
                    "_BLOCK_SIZE_0": 256,
                    "_BLOCK_SIZE_1": 256,
                    "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
                    "tcgen05_scheduler_warp_work_tile": work,
                    "min": min,
                }
                # Column 18 must stay in the fringe phase with column 19
                # if the two multicast A. Both rows of the pair vote alike.
                full_n = 19 if cluster_n == 1 else 18
                with np.errstate(over="raise", divide="raise"):
                    for m in range(20):
                        for n in range(20):
                            work.tile_idx = [np.int32(2 * m), np.int32(n), np.int32(0)]
                            self.assertEqual(
                                eval(check, {"__builtins__": {}}, scope),
                                (m + 1) * 256 <= 5000 and n < full_n,
                            )

    def test_scheduler_and_mailbox_use_the_same_wide_pid(self) -> None:
        # The hardware cluster ID fits Int32; flattening its M/N tile can
        # still overflow. All tensors are metadata-only even at these sizes.
        cases = (
            (32768 * 256 - 1, 65538 * 256, 2, 2),
            (32768 * 256 - 1, 65538 * 256, 1, 2),
            (2**31 - 1, 512, 1, 1),
        )
        types = SimpleNamespace(Int32=np.int32, Int64=np.int64)
        for m, n, group, cluster_n in cases:
            with torch.device("meta"):
                args = _residual_gemm_args(m, n, 128)
            code = _render(
                _residual_matmul,
                args,
                _config(
                    **_SCHEDULER_WARP,
                    **_TWO_CTA,
                    tcgen05_cluster_n=cluster_n,
                    tcgen05_acc_stages=1,
                    tcgen05_warp_spec_c_input_warps=1,
                    l2_groupings=[group],
                ),
            )
            values = {
                line.targets[0].id: line.value
                for line in ast.walk(ast.parse(code))
                if isinstance(line, ast.Assign)
                and isinstance(line.targets[0], ast.Name)
                and line.targets[0].id in ("virtual_pid", SCHEDULER_WARP_FULL_TILE)
            }
            mailbox = compile(
                ast.Expression(values["virtual_pid"]), "<mailbox>", "eval"
            )
            full = compile(
                ast.Expression(values[SCHEDULER_WARP_FULL_TILE]), "<full-tile>", "eval"
            )
            if cluster_n == 2:
                probes = ((0, 65536, 2**31, True),)
            else:
                last = m // 256
                probes = ((last - 1, 0, last - 1, True), (last, 0, last, False))
            for row, col, pid, is_full in probes:
                slots = tuple(map(np.int32, (2 * row, col, 0)))
                scope = {
                    "cutlass": types,
                    "_BLOCK_SIZE_0": 256,
                    "_BLOCK_SIZE_1": 256,
                    "tcgen05_work_tile_smem": slots,
                    "tcgen05_scheduler_warp_work_tile": SimpleNamespace(tile_idx=slots),
                    "min": min,
                }
                with (
                    self.subTest(m=m, n=n, group=group, coord=slots),
                    np.errstate(over="raise", divide="raise"),
                ):
                    self.assertEqual(eval(mailbox, {"__builtins__": {}}, scope), pid)
                    self.assertEqual(eval(full, {"__builtins__": {}}, scope), is_full)

    def test_full_edge_scheduler_split(self) -> None:
        # Output edges with a TMA store for full tiles only: the scheduler warp
        # publishes the full-tile stream, a sentinel, then the edge stream; the
        # epilogue role gets one loop per phase.
        code = _render(
            _residual_matmul,
            _residual_gemm_args(5000, 5000, 512),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_acc_stages=1,
                tcgen05_warp_spec_c_input_warps=1,
            ),
        )
        self._pin(
            code,
            SCHEDULER_WARP_FULL_TILE,
            FULL_VALID,
            EDGE_VALID,
            C_INPUT_WARP_VALID,
        )

    # P3: CLC scheduler warp.
    def test_p3_clc_cluster_m1(self) -> None:
        code = _render(
            _matmul,
            _gemm_args(4096, 4096, 1024),
            _config(**_SCHEDULER_WARP, tcgen05_persistence_model="clc_persistent"),
        )
        self._pin(code, CLC_BIDX, MAILBOX_VALID, absent=(CLC_PEER_BROADCAST,))

    def test_p3_clc_cluster_m2(self) -> None:
        code = _render(
            _matmul,
            _gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_persistence_model="clc_persistent",
            ),
        )
        self._pin(
            code,
            CLC_BIDX,
            F1_TILE_SCHEDULER,
            "PipelineClcFetchAsync.create(",
            "multicast=True)",
            absent=(CLC_PEER_BROADCAST, CLC_PEER_N, MAILBOX_VALID),
        )

    def test_p3_clc_cluster_n2(self) -> None:
        code = _render(
            _matmul,
            _gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_cluster_n=2,
                tcgen05_persistence_model="clc_persistent",
            ),
        )
        self._pin(
            code,
            CLC_BIDX,
            F1_TILE_SCHEDULER,
            "PipelineClcFetchAsync.create(",
            "multicast=True)",
            absent=(CLC_PEER_BROADCAST, CLC_PEER_N, MAILBOX_VALID),
        )

    def test_products_of_two_k_loops_take_no_role_local_body(self) -> None:
        # The warp roles walk the tiles of one K loop. A second loop's
        # products asserted in codegen under a TMA store and hung on the
        # device under a direct one; both are refused by name. A flat
        # config runs both products on tcgen05.
        args = (*_gemm_args(128, 128, 64), *_gemm_args(128, 128, 64))
        for store in ({}, {"tcgen05_c_store_mode": "direct"}):
            with self.assertRaisesRegex(
                exc.BackendUnsupported, "runs the products of one K loop"
            ):
                _render(_two_k_loop_matmuls, args, _config(**store))
        code = _flat_two_k_loop_render()
        self.assertIn("nvgpu.tcgen05", code)
        self.assertEqual(code.count("cute.gemm("), 2)
        self.assertNotIn(F1_TILE_SCHEDULER, code)
        # Two products of one K loop take no tcgen05 (the loop is no MMA
        # candidate) and still compile under the persistent config; a
        # second registration from one loop is test_cute_device_state.py's.
        code = _render(_one_k_loop_matmuls, args, _config())
        self.assertNotIn("nvgpu.tcgen05", code)

    def test_a_worklist_product_in_a_loop_of_the_tile_loop_plans_no_worklist(
        self,
    ) -> None:
        # A worklist's warp roles are gated where their statements stand in
        # the per-tile body. With the product in a `for` or a `while` of the
        # tile loop they stand in that loop, where the partition of the
        # per-tile body does not reach them: the default and every seed of
        # such a host worklist failed the role partitioner's assertion. And
        # the plain tile of the one-mask kernel, planned through the same
        # proof, allocated TMEM on every pass of the loop (KNOWN_GAPS.md,
        # cute-tcgen05-allocation-after-relinquish). The grouped proof
        # declines the kernel: no worklist is seeded, the default (and the
        # plain block sizes of the one-mask kernel) render without tcgen05,
        # and a config that names a worklist is refused as for any kernel
        # without one.
        count = torch.full([1], 2, dtype=torch.int32)
        named = _config(**_NAMED_WORKLIST)
        for function, more in (
            (_twice_run_worklist, ()),
            (_twice_run_one_mask_worklist, ()),
            (_while_run_worklist, (count,)),
        ):
            with (
                self.subTest(kernel=function.__name__),
                _bound_host_worklist(function, *more) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                code = bound.to_code(default, output_origin_lines=False)
                self.assertNotIn("tcgen05", code)
                if function is _twice_run_one_mask_worklist:
                    plain = helion.Config(block_sizes=[128, 64, 64])
                    code = bound.to_code(plain, output_origin_lines=False)
                    self.assertNotIn("tcgen05", code)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported,
                    "requires the generated N,M-oriented worklist tcgen05 schedule",
                ):
                    bound.to_code(named, output_origin_lines=False)
        # Without the loop the same config renders the worklist.
        with _bound_host_worklist(_worklist) as bound:
            code = bound.to_code(named, output_origin_lines=False)
        self.assertIn("tcgen05_grouped_static_persistent", code)

    def test_an_offsets_product_in_a_loop_of_the_tile_loop_plans_no_worklist(
        self,
    ) -> None:
        # The decline holds for the product over device offsets as for a
        # host worklist: its default and its one seed named a worklist, and
        # the default ended in the refusal of a product whose K loop a loop
        # of the tile loop runs. No worklist is seeded, the default renders
        # without tcgen05, and a config that names a worklist is refused as
        # for any kernel without one.
        with _bound_device_worklist(_twice_run_offsets) as bound:
            spec = bound.config_spec
            default = spec.default_config()
            for config in (default, *spec.compiler_seed_configs):
                self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
            code = bound.to_code(default, output_origin_lines=False)
            self.assertNotIn("tcgen05", code)
            with self.assertRaisesRegex(
                exc.BackendUnsupported,
                "requires the generated N,M-oriented worklist tcgen05 schedule",
            ):
                bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    def test_a_kernel_storing_into_its_records_plans_no_worklist(self) -> None:
        # The schedule of a host worklist reads the records that the launcher
        # copied from the host table, and the program reads what the kernel
        # stored: with ``worklist[w, 2] = 0`` among the statements of its tile
        # the default and its seeds named a worklist. The grouped proof
        # declines a kernel that writes the tensor of its records: no worklist
        # is seeded, the default renders without tcgen05, and a config that
        # names a worklist is refused as for any kernel without one.
        for target in ("table", "view", "renamed view"):
            with (
                self.subTest(target=target),
                _bound_host_worklist(_worklist_storing_a_record, target) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                code = bound.to_code(default, output_origin_lines=False)
                self.assertNotIn("tcgen05", code)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported,
                    "requires the generated N,M-oriented worklist tcgen05 schedule",
                ):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    def test_an_effect_can_read_a_tiles_metadata_beside_a_named_worklist(self) -> None:
        with _bound_host_worklist(
            _worklist_with_a_store_at_a_tile, "impure asm on metadata"
        ) as bound:
            code = bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)
            self.assertIn("_cute_inline_asm_elementwise((", code)
        # The concrete bind may fold the dimension to the block-size symbol
        # directly. Pin the edge from a live tile to its metadata as well.
        graph = torch.fx.Graph()
        tile = graph.placeholder("tile")
        matmul = graph.placeholder("matmul")
        shape = graph.call_function(torch.ops.aten.sym_size.int, (tile, 0))
        stride = graph.call_function(torch.ops.aten.sym_stride.int, (tile, 0))
        uniform = graph.call_function(operator.add, (shape, stride))
        value = graph.call_function(hl.full, ([], uniform, torch.float32))
        effect = graph.call_function(hl.device_print, ("metadata", value))
        graph.output(None)
        cg = cast(
            "GenerateAST",
            SimpleNamespace(codegen_graphs=[RootGraphInfo(graph_id=0, graph=graph)]),
        )
        self.assertIn(effect, cute_mma._grouped_scaffold_escapes(cg, tile, matmul))
        self.assertEqual(
            list(
                cute_mma._grouped_scaffold_escapes(
                    cg, tile, matmul, element_values_only=True
                )
            ),
            [],
        )

    def test_an_ssa_copy_of_a_record_view_still_writes_the_records(self) -> None:
        records = torch.empty((4, 4), dtype=torch.int32)
        counts = records[:, 2]
        graph = torch.fx.Graph()
        host = graph.call_function(_tracing_ops._host_tensor, ("counts",))
        host.meta["val"] = counts
        alias = graph.call_function(_tracing_ops._new_var, (host,))
        alias.meta["val"] = torch.empty_like(counts)
        graph.call_function(hl.store, (alias, [0], 0, None))
        cg = SimpleNamespace(codegen_graphs=[SimpleNamespace(graph=graph)])
        self.assertTrue(cute_mma._kernel_writes_tensor(cg, records))

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_side_write_disjoint_from_the_records_still_uses_the_generic_lowering(
        self,
    ) -> None:
        records = torch.tensor(
            [[g, 64 * g, 64, 64] for g in range(4)] + [[7, 7, 7, 7]],
            dtype=torch.int32,
        )
        with _bound_over(_worklist_storing_a_record, records, "disjoint") as bound:
            default = bound.config_spec.default_config()
            self.assertNotIn(
                "tcgen05", bound.to_code(default, output_origin_lines=False)
            )
            named = _config(
                **_NAMED_WORKLIST, tcgen05_grouped_worklist_source_m_tile=32
            )
            with self.assertRaisesRegex(
                exc.BackendUnsupported,
                "requires the generated N,M-oriented worklist tcgen05 schedule",
            ):
                bound.to_code(named, output_origin_lines=False)

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_renamed_record_write_changes_the_contraction_on_device(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
            (10, 0),
            (10, 3),
        ):
            self.skipTest("requires Blackwell datacenter tensor cores")
        a = torch.ones((256, 64), device=DEVICE, dtype=torch.bfloat16)
        weights = torch.ones((1, 128, 64), device=DEVICE, dtype=a.dtype)
        records = torch.tensor([[0, 0, 256, 256]], device=DEVICE, dtype=torch.int32)
        kernel = helion.kernel(
            _worklist_storing_a_record,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int32,
            autotune_effort="none",
        )
        # Every tile clears the same count before reading it. Stale records
        # would store 64 in every element instead of zero.
        result = kernel(a, weights, records, "renamed view")
        self.assertEqual(records.tolist(), [[0, 0, 0, 256]])
        self.assertEqual(torch.count_nonzero(result).item(), 0)

    def test_the_decline_and_the_refusal_read_one_nesting(self) -> None:
        # The grouped proof declines a host worklist whose K loop a loop of
        # the tile loop runs (`k_loop_in_a_loop`: the graphs alone, at bind
        # time), and the refusal at the role partitioner asks the same
        # function before it asks its config about a branch on the way
        # (`_k_loop_is_nested`). For a `for` and a `while` form the decline
        # takes: the refusal's predicate says nested without asking about a
        # branch, and with the decline switched off the worklist config
        # ends in the refusal, not in the partitioner's assertion.
        count = torch.full([1], 2, dtype=torch.int32)
        named = _config(**_NAMED_WORKLIST)
        for function, more in (
            (_twice_run_worklist, ()),
            (_while_run_worklist, (count,)),
        ):
            with self.subTest(kernel=function.__name__):
                with _bound_host_worklist(function, *more) as bound:
                    graphs, k_loop = _k_loop_of(bound)
                self.assertTrue(k_loop_in_a_loop(graphs, k_loop))
                self.assertTrue(
                    _k_loop_is_nested(
                        SimpleNamespace(graph_infos=lambda graphs=graphs: graphs),
                        k_loop,
                    )
                )
                with (
                    patch.object(cute_mma, "k_loop_in_a_loop", return_value=False),
                    _bound_host_worklist(function, *more) as bound,
                    self.assertRaisesRegex(
                        exc.BackendUnsupported,
                        "has the K loop inside another loop or a branch",
                    ),
                ):
                    bound.to_code(named, output_origin_lines=False)

    def test_the_refusal_asks_its_config_about_a_branch(self) -> None:
        # The decline reads loops alone; a branch on the way is the
        # refusal's to ask of its config. Over the graphs of three binds: a
        # K loop that is a statement of the tile loop, one inside a `while`
        # of it, one under a test of a block size. With a config that calls
        # every branch the device's (stood in), the branch is nesting, and
        # where a loop has answered the config is not asked.
        count = torch.full([1], 2, dtype=torch.int32)
        for kernel, args, in_a_loop, branches in (
            (_matmul, _gemm_args(128, 128, 64), False, 0),
            (_repeated_matmul, (*_gemm_args(128, 128, 64), count), True, 0),
            (_matmul_under_a_block_size_test, _gemm_args(128, 128, 64), False, 1),
        ):
            with self.subTest(kernel=kernel.name):
                with cpu_render_target(mma_support=tcgen05_mma_support()):
                    graphs, k_loop = _k_loop_of(cpu_bind(kernel, args))
                self.assertIs(k_loop_in_a_loop(graphs, k_loop), in_a_loop)
                self.assertEqual(len(k_loop_branches(graphs, k_loop)), branches)
                asked: list[torch.fx.Node] = []
                fn = SimpleNamespace(
                    graph_infos=lambda graphs=graphs: graphs,
                    constexpr_taken_graph_id=asked.append,
                )
                self.assertIs(_k_loop_is_nested(fn, k_loop), in_a_loop or branches > 0)
                self.assertEqual(len(asked), 0 if in_a_loop else branches)
                # The tile loop's own body is called by nothing.
                (root,) = [info for info in graphs if isinstance(info, RootGraphInfo)]
                self.assertFalse(k_loop_in_a_loop(graphs, root.graph))
                self.assertFalse(_k_loop_is_nested(fn, root.graph))
        # The config's own answer about the test of a block size, from the
        # device function of a config: the refusal's predicate hands it this
        # config's copy of the `_if` over the K loop, the config names the
        # side with the K loop as the one it emits, and the K loop is not
        # nested.
        answers: list[tuple[torch.fx.Node, int | None]] = []
        with cpu_render_target(mma_support=tcgen05_mma_support()):
            bound = cpu_bind(_matmul_under_a_block_size_test, _gemm_args(128, 128, 64))
            graphs, k_loop = _k_loop_of(bound)
            (branch,) = k_loop_branches(graphs, k_loop)
            with bound.env, bound.host_function:
                fn = GenerateAST(bound.host_function, _config()).device_function
                real = fn.constexpr_taken_graph_id

                def recorded(node: torch.fx.Node) -> int | None:
                    answers.append((node, real(node)))
                    return answers[-1][1]

                with patch.object(fn, "constexpr_taken_graph_id", recorded):
                    self.assertFalse(_k_loop_is_nested(fn, k_loop))
        ((node, taken),) = answers
        self.assertIs(node.target, branch.target)
        self.assertEqual(node.args[1:3], branch.args[1:3])
        self.assertEqual(taken, branch.args[1])

    def test_a_k_loop_in_a_while_of_the_tile_loop_renders_as_before(self) -> None:
        # The refusal stands where the roles' statements were missed. A K
        # loop inside a `while` of the tile loop takes no warp roles under
        # the persistent config, nothing is missed, and it renders, though
        # the refusal's predicate holds for its graphs.
        args = (*_gemm_args(128, 128, 64), torch.full([1], 2, dtype=torch.int32))
        code = _render(_repeated_matmul, args, _config())
        self.assertIn("nvgpu.tcgen05", code)
        # One tile: the one-shot form of the roles has no loop either.
        self.assertNotIn(ROLE_LOCAL_WHILE, code)
        self.assertNotIn(F1_TILE_SCHEDULER, code)

    def test_a_k_loop_under_a_folded_branch_keeps_its_warp_roles(self) -> None:
        # A branch on block sizes is a constant for a config: codegen emits
        # its live side where the `_if` stands, the K loop is a statement of
        # the per-tile body again, and the persistent config renders its
        # warp roles as it does without the branch.
        code = _render(
            _matmul_under_a_block_size_test, _gemm_args(128, 128, 64), _config()
        )
        self.assertIn("nvgpu.tcgen05", code)
        self.assertIn(F1_TILE_SCHEDULER, code)

    def test_tmem_allocations_after_the_permit_is_given_up(self) -> None:
        # KNOWN_GAPS.md, cute-tcgen05-allocation-after-relinquish: the plain
        # path gives up the TMEM allocation permit right after each
        # allocation. The flat products of two K loops allocate again after
        # it, and so does one product in a loop the CTA runs again.
        self.assertEqual(
            _tmem_calls(ast.parse(_flat_two_k_loop_render())),
            ["allocate", "relinquish_alloc_permit", "free"] * 2,
        )
        tree = ast.parse(
            _render(
                _repeated_matmul,
                (*_gemm_args(128, 128, 64), torch.full([1], 2, dtype=torch.int32)),
                _config(pid_type="flat"),
            )
        )
        # The device counter's loop is the render's one `while`; both calls
        # are in its body.
        (loop,) = [node for node in ast.walk(tree) if isinstance(node, ast.While)]
        calls = ["allocate", "relinquish_alloc_permit", "free"]
        body = ast.Module(body=loop.body, type_ignores=[])
        self.assertEqual(_tmem_calls(body), calls)
        self.assertEqual(_tmem_calls(tree), calls)

    def test_the_next_kernel_starts_behind_the_last_tmem_allocation(self) -> None:
        # Released ahead of it, a CTA of the next kernel takes the TMEM in between
        # and waits for this kernel, which never gets it back.
        release = "cute.arch.griddepcontrol_launch_dependents()"
        gemm = _gemm_args(256, 128, 64)
        out = torch.empty(256, 128)
        count = torch.full([1], 2, dtype=torch.int32)

        def body(
            kernel: helion.Kernel, *args: torch.Tensor, placement: str = "auto"
        ) -> str:
            config = _config(pid_type="flat", cute_pdl=True, cute_pdl_release=placement)
            (function,) = [
                node
                for node in ast.parse(_render(kernel, args, config)).body
                if isinstance(node, ast.FunctionDef)
                and node.name == f"_helion_{kernel.name}"
            ]
            return ast.unparse(function)

        for placement in ("auto", "none"):
            code = body(_two_k_loop_matmuls, *gemm, *gemm, placement=placement)
            *_ahead, behind = code.split(".allocate(")
            self.assertEqual((code.count(release), behind.count(release)), (1, 1))
        # Every pass of a loop allocates, and so do two products of a branch.
        for kernel, args in (
            (_repeated_matmul, (*gemm, count)),
            (mm_add_in_a_loop, (*gemm, out)),
            (_two_k_loop_matmuls_a_branch, (*gemm, out, out.clone())),
        ):
            code = body(kernel, *args)
            self.assertEqual(code.count(release), 1)
            self.assertTrue(code.endswith(f"\n    {release}"))
        # A CTA takes one side of a branch, and allocates once there.
        code = body(_one_matmul_a_branch, *gemm, out, out.clone())
        self.assertEqual((code.count(".allocate("), code.count(release)), (2, 4))

    def test_a_cta_that_holds_tmem_keeps_the_permit_for_more(self) -> None:
        # Two CTAs on an SM that give it up between their two allocations can each
        # take TMEM that the other one still needs.
        out = torch.empty(256, 128)
        both = _two_matmuls_and_two_stores
        in_a_loop = mm_and_products_in_a_loop

        def code(kernel: helion.Kernel, *tile: int, **more: object) -> str:
            args = (*_gemm_args(256, 128, 64), out, out.clone())
            if kernel is in_a_loop:
                args = (*args, False)
            config = _config(pid_type="flat", block_sizes=[*tile], **more)
            return _render(kernel, args, config)

        def calls(source: str) -> list[str]:
            return _tmem_calls(ast.parse(source))

        kept = ["allocate", "allocate", "relinquish_alloc_permit", "free", "free"]
        self.assertEqual(calls(code(both, 128, 32, 16)), kept)
        self.assertEqual(calls(code(both, 128, 128, 16)), kept)
        # The loop allocates again as long as it runs.
        self.assertEqual(
            calls(code(in_a_loop, 128, 128, 16)),
            ["allocate", "allocate", "free", "free"],
        )
        # An SM has 512 columns. With these small tiles the operands of 25 CTAs fit into
        # its shared memory, but only the threads of eight. If all eight hold 32, enough
        # is left for the next 32. With the large ones the operands of one CTA fit, which
        # holds 256.
        given_up = [*["allocate", "relinquish_alloc_permit"] * 2, "free", "free"]
        small = code(both, 64, 16, 16, tcgen05_ab_stages=1)
        self.assertEqual(calls(small), given_up)
        self.assertEqual(calls(code(both, 128, 128, 64)), given_up)
        # A CTA that takes 512 for each matmul has no room for the second.
        with self.assertRaisesRegex(helion.exc.InvalidConfig, "2 matmuls .* 1024"):
            code(both, 128, 256, 16)
        one_stage = code(both, 128, 256, 16, tcgen05_acc_stages=1)
        self.assertEqual(calls(one_stage), kept)
        # The kernel before this one can need the permit, too.
        for columns, waits in ((128, True), (16, False)):
            source = code(both, 128, columns, 16, cute_pdl=True)
            ahead, *_behind = source.split(".allocate(")
            self.assertEqual("cute.arch.griddepcontrol_wait()" in ahead, waits)


# A persistent N,M worklist by name: no promotion decides what it renders.
_NAMED_WORKLIST: dict[str, object] = {
    "block_sizes": [256, 128, 64],
    "tcgen05_grouped_mode": "worklist_nm",
    "tcgen05_cluster_m": 2,
    "tcgen05_ab_stages": 7,
}
# Records for the device cases: a group, its first row, its rows to load and
# its rows to store. A table a worklist takes (the stored rows tile the 384
# rows of `a`, 32 rows a source tile), so these are binds whose default the
# plan decides. One record loads all the rows it stores, one fewer, one a
# single row of 256, and one is empty.
_DEVICE_TABLE = [[0, 0, 64, 64], [1, 64, 48, 64], [2, 128, 1, 256], [3, 128, 0, 0]]
_DEVICE_ROWS = 384


@onlyBackends(["cute"])
class TestWorklistScaffolding(TestCase):
    """A persistent worklist replaces the kernel's scalar scaffolding (the
    record's fields and what is computed from them) by constants, and code
    generation refuses a worklist whose scaffolding feeds a statement beside
    the product or decides how often one runs. The bind's worklist analysis asks
    the same question over the same values and plans no worklist for such a
    kernel: its default is the generic lowering, and a config that names a
    worklist is refused as before."""

    def _plans_no_worklist(
        self, function: object, scaffolding: str | None, *more: object
    ) -> None:
        # ``None``: the named worklist is refused for its K loop's place.
        refusal = (
            "has the K loop inside another loop or a branch"
            if scaffolding is None
            else rf"the worklist scaffolding \({scaffolding}\) the schedule replaces "
            "feeds statements beside the matmul"
        )
        with _bound_host_worklist(function, *more) as bound:
            spec = bound.config_spec
            default = spec.default_config()
            for config in (default, *spec.compiler_seed_configs):
                self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
            self.assertNotIn(
                "tcgen05", bound.to_code(default, output_origin_lines=False)
            )
            with self.assertRaisesRegex(exc.BackendUnsupported, refusal):
                bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_product_under_a_branch_plans_no_worklist(self) -> None:
        # The record is read above the branch: its fields are arguments of
        # the branch, which code generation does not rewrite.
        self._plans_no_worklist(
            _worklist_under_a_record_test, "g, load_rows, row_index, start, store_rows"
        )

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_tile_body_under_a_branch_plans_no_worklist(self) -> None:
        # The record is read inside the branch, which the device decides and
        # the K loop stands under.
        self._plans_no_worklist(_worklist_body_under_a_record_test, None)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_second_store_of_the_row_index_plans_no_worklist(self) -> None:
        self._plans_no_worklist(
            _worklist_with_a_second_store, "row_index, start, store_rows"
        )

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_branch_on_the_record_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        self._plans_no_worklist(_worklist_with_a_side_branch, "load_rows")

    @skipUnlessTcgen05RuntimeNPtx
    def test_loops_the_record_bounds_beside_the_product_plan_no_worklist(
        self,
    ) -> None:
        # One loop ends at a field and one begins at a field. With the
        # schedule's constants there the first would run no pass and the
        # second every pass, whatever the record holds: each bound is named.
        self._plans_no_worklist(_worklist_with_side_loops, "load_rows, store_rows")

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_while_on_the_record_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # The condition and the body are graphs of their own, followed as a
        # loop's body is: one field is read by the condition, the other is
        # stored by the body, and each is named.
        self._plans_no_worklist(_worklist_with_a_side_while, "load_rows, store_rows")

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_loop_is_read_for_every_value_that_reaches_it(self) -> None:
        # Each loop takes the rows to load as an operand, for a read in its
        # body, and again through a value computed from them: at its end, in
        # a `while`'s condition, in a store of its body. The loop is read
        # for both values, not for the one that reaches it first.
        for form in ("end", "while", "store"):
            with self.subTest(form=form):
                self._plans_no_worklist(
                    _worklist_with_a_loop_met_twice, "load_rows", form
                )

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_device_print_of_the_record_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # A print is a statement kept for its effect: by the schedule's
        # constant it would print another value.
        self._plans_no_worklist(_worklist_with_a_side_print, "load_rows")

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_prefetch_at_the_record_beside_the_product_keeps_the_worklist(
        self,
    ) -> None:
        # A prefetch is kept for its effect too, but it is a hint: no result
        # changes by the constant, and one at the table writes nothing of it:
        # the worklist is planned and rendered.
        with _bound_host_worklist(_worklist_with_a_side_prefetch) as bound:
            default = bound.config_spec.default_config()
            self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")
            code = bound.to_code(default, output_origin_lines=False)
        self.assertIn("tcgen05_grouped_static_persistent", code)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_loop_body_is_followed_for_the_value_alone(self) -> None:
        # The loop takes the rows to load for a read that feeds nothing, and
        # its store is fed by its other operand, a second read of the table,
        # which the schedule does not replace. The body is followed for the
        # field alone, not for the loop's other operands: nothing the field
        # feeds escapes, and the worklist is planned and rendered.
        with _bound_host_worklist(_worklist_with_a_read_in_a_side_loop) as bound:
            default = bound.config_spec.default_config()
            self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")
            code = bound.to_code(default, output_origin_lines=False)
        self.assertIn("tcgen05_grouped_static_persistent", code)

    # The three tests of a loop whose ends are a tuple hold what the bind
    # plans and no text of a default.

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_field_among_a_loops_tuple_of_ends_plans_no_worklist(self) -> None:
        # `hl.grid((load_rows, 1))` hands the loop its ends as the tuple
        # they were written as, and the walk reads a tuple as it reads a
        # list: the field bounds the loop, no worklist is planned, and code
        # generation, which asks the same walk, refuses a config that names
        # one.
        with _bound_host_worklist(_worklist_with_a_tuple_loop, "bound") as bound:
            spec = bound.config_spec
            for config in (spec.default_config(), *spec.compiler_seed_configs):
                self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
            with self.assertRaisesRegex(
                exc.BackendUnsupported,
                r"the worklist scaffolding \(load_rows\) the schedule replaces "
                "feeds statements beside the matmul",
            ):
                bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_loop_with_a_tuple_of_ends_that_reads_a_field_keeps_the_plan(
        self,
    ) -> None:
        # The ends are numbers and the body reads the field for nothing:
        # nothing escapes, and the bind plans the worklist as it does for
        # the same loop with a list of ends.
        with _bound_host_worklist(_worklist_with_a_tuple_loop, "read") as bound:
            default = bound.config_spec.default_config()
            self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_loop_whose_end_is_written_as_none_keeps_the_plan(self) -> None:
        # `hl.grid((2, 1), None)` hands the loop an end of None, which holds
        # no value: the walk passes over it, and the bind plans the worklist
        # as it does for the same loop without its second argument.
        with _bound_host_worklist(_worklist_with_a_tuple_loop, "none") as bound:
            default = bound.config_spec.default_config()
            self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")

    def test_a_loops_begin_end_and_step_are_read_for_the_value(self) -> None:
        # A field as a loop's step reaches the walk in no kernel: its trace
        # ends in an internal error. The walk is asked over calls made by
        # hand: a stepped loop with the value at its begin, among its tuple
        # of ends, or as its step runs by the value; one that takes the
        # value for its body alone does not, and its body is followed. An
        # end of None is passed over: the value is read at the begin beside
        # it and followed into the body as it is beside a tuple.
        for position, end_written, escapes in (
            ("begin", True, True),
            ("end", True, True),
            ("step", True, True),
            ("operand", True, False),
            ("begin", False, True),
            ("operand", False, False),
        ):
            with self.subTest(position=position, end_written=end_written):
                graph = torch.fx.Graph()
                value = graph.placeholder("value")
                product = graph.placeholder("product")
                graph.call_function(
                    _tracing_ops._for_loop_step,
                    (
                        1,
                        [value if position == "begin" else 0, 0],
                        (value if position == "end" else 64, 1)
                        if end_written
                        else None,
                        [value] if position == "operand" else [],
                        [value if position == "step" else 2, None],
                    ),
                )
                graph.output(product)
                body = torch.fx.Graph()
                if position == "operand":
                    body.placeholder("value")
                body.output(())
                graphs = [
                    SimpleNamespace(graph_id=0, graph=graph),
                    SimpleNamespace(graph_id=1, graph=body),
                ]
                self.assertIs(
                    cute_mma._grouped_scaffold_value_escapes(
                        SimpleNamespace(codegen_graphs=graphs), value, product
                    ),
                    escapes,
                )

    @skipUnlessTcgen05RuntimeNPtx
    def test_an_atomic_of_the_record_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # By the schedule's constant the atomic would add another value.
        self._plans_no_worklist(_worklist_with_a_side_atomic, "load_rows")

    @skipUnlessTcgen05RuntimeNPtx
    def test_an_atomic_is_beside_the_product_whatever_operand_holds_it(self) -> None:
        # An atomic is never the product's store: the grouped proof takes
        # one plain store of the product, so a kernel that adds its product
        # to the output's rows by an atomic has no worklist, and its bind
        # does not ask the walk. Asked here about the row index, which
        # reaches the atomic as its index while the product is its value,
        # the walk answers for the atomic, not for the operand that holds
        # the product.
        with _bound_host_worklist(_worklist_added_by_an_atomic) as bound:
            spec = bound.config_spec
            for config in (spec.default_config(), *spec.compiler_seed_configs):
                self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
            graphs, k_loop = _k_loop_of(bound)
        (product,) = [node for node in k_loop.nodes if "addmm" in str(node.target)]
        (row_index,) = [
            node
            for info in graphs
            for node in info.graph.nodes
            if node.name == "row_index"
        ]
        (atomic,) = [user for user in row_index.users if user.target is hl.atomic_add]
        self.assertIs(atomic.args[1][0], row_index)
        self.assertTrue(
            cute_mma._grouped_scaffold_value_escapes(
                SimpleNamespace(codegen_graphs=graphs), row_index, product
            )
        )

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_store_of_a_tiles_index_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # A store of the per-element index of the root's row tile, or of
        # its column tile, is a statement of every row or column, and a
        # collective matmul's body has no lane loop for it: code generation
        # refuses a worklist beside it. The plan asks the walk from those
        # indices too: the stored value does not reach the product, no
        # worklist is planned, and the default is the generic lowering.
        refusal = (
            "statements beside a collective matmul read per-element tile coordinates"
        )
        for form in ("rows", "columns"):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                self.assertNotIn(
                    "tcgen05", bound.to_code(default, output_origin_lines=False)
                )
                with self.assertRaisesRegex(exc.BackendUnsupported, refusal):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_store_at_a_tile_beside_the_product_plans_no_worklist(self) -> None:
        # A store beside the product at the root's row or column tile writes
        # every row or column of the tile whatever it stores: a field of the
        # record read a second time, a load at the tile, a value made at the
        # tile's shape. No index of a tile feeds it. The plan reads the
        # subscripts of the stores that stand in the root loop under every
        # config, in a loop of the tile body and under a branch that the
        # device decides too: the one store the worklist's proof matched is
        # the product's, and any other at such a tile takes the plan. So
        # does a store through a tensor of indices with one for every row of
        # the tile, made at the tile's shape or loaded there. The default is
        # the generic lowering.
        for form in (
            "a second read",
            "a second read at the columns",
            "a load",
            "a made value",
            "in a loop",
            "under a device value",
            "through a made index",
            "through a loaded index",
        ):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                self.assertNotIn(
                    "tcgen05", bound.to_code(default, output_origin_lines=False)
                )
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "reads? per-element tile coordinates"
                ):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_load_that_reaches_a_store_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # A load that is no scalar is a placeholder beside a collective
        # matmul, and code generation refuses the worklist where it reaches
        # beyond the product's epilogue. A load at the work tile that a store
        # there takes stands at no row or column tile and reads no index of
        # one: the load reaches a store that is not the product's. A load at
        # the row tile that a loop of the tile body reads, storing nothing,
        # reaches a loop: of that one code generation's own question of a
        # load answers alone. No worklist is planned for either.
        for form in (
            "a load at the work tile",
            "a load in a loop that stores nothing",
        ):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                self.assertNotIn(
                    "tcgen05", bound.to_code(default, output_origin_lines=False)
                )
                with self.assertRaisesRegex(
                    exc.BackendUnsupported,
                    "reads per-element tile coordinates beside a collective matmul",
                ):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_print_of_a_value_of_every_row_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # A device print beside the product of a value with an element for
        # every row of the tile (a load at the tile, a load through a
        # computed index of it, zeros made at its shape), and of a load at
        # the work tile, which is no scalar either. A worklist's body runs
        # once a thread: it would print the value once, a load as a
        # placeholder. The plan takes no worklist, and the default is the
        # generic lowering, which prints in the row lane loop where the
        # value has rows, a load by the value it loaded. A config that names
        # the worklist is refused by its schedule, in words that name the
        # print.
        loaded = r"(\w+) = \(bias\.iterator \+ [^\n]*\)\.load\(\)[^\n]*\n\s+"
        in_the_row_loop = r"for lane_0 in range\(\d+\):\n(?:[^\n]*\n)*?\s+"
        for form, prefix, printed in (
            (
                "a print of a load",
                "bias",
                in_the_row_loop + loaded + r"cute\.printf\('bias\{\}', \1\)",
            ),
            (
                "a print of a load through the index",
                "bias",
                in_the_row_loop + loaded + r"cute\.printf\('bias\{\}', \1\)",
            ),
            (
                "a print of a load at the work tile",
                "bias",
                loaded + r"(?:[^\n]*\n)*?\s+cute\.printf\('bias\{\}', \1\)",
            ),
            (
                "a print of made zeros",
                "zeros",
                in_the_row_loop + r"cute\.printf\('zeros\{\}', \w+\)",
            ),
            # The load stands above the branch and the print on the side that
            # a tile of 256 rows takes: the schedule finds it by its
            # config's side. The default's text is not read for it: its row
            # tile is another.
            ("a print under a block size the tile takes", "bias", None),
        ):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                code = bound.to_code(default, output_origin_lines=False)
                self.assertNotIn("tcgen05", code)
                if printed is not None:
                    self.assertRegex(code, printed)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported,
                    rf"device prints beside the matmul \('{prefix}'\) print a load "
                    "that is no scalar or a value with an element for every row "
                    "or column of the tile",
                ):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_made_value_that_feeds_a_statement_beside_the_product_plans_no_worklist(
        self,
    ) -> None:
        # A value made at the row tile's shape that a statement beside the
        # product takes: zeros summed into one element, and a device print
        # of an index made there. Code generation refuses the worklist
        # beside each, the sum where it checks its reductions and the print
        # in the worklist's schedule; none is planned, and the default is
        # the generic lowering.
        for form, refusal in (
            (
                "a made value reduced",
                "reduction marker is nested in a different lane owner",
            ),
            (
                "a print of a made index",
                r"device prints beside the matmul \('index'\) print",
            ),
        ):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                self.assertNotIn(
                    "tcgen05", bound.to_code(default, output_origin_lines=False)
                )
                with self.assertRaisesRegex(exc.BackendUnsupported, refusal):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_impure_asm_beside_the_product_reads_the_actual_tile(self) -> None:
        for form in ("impure asm on a load", "impure asm on a made value"):
            with _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound:
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                source = bound.to_code(default, output_origin_lines=False)
                self.assertIn("mov.b32", source)
                self.assertNotIn("tcgen05", source)
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "inline_asm_elementwise"
                ):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_an_atomic_beside_the_product_plans_no_worklist(self) -> None:
        # An atomic update of one element by a constant reads no field and
        # stands at no tile. Beside the warp roles of a persistent tcgen05
        # matmul it would run once per CTA, not once per tile, and code
        # generation refuses every worklist of a kernel that has one: none
        # is planned, and the default is the generic lowering.
        with _bound_host_worklist(
            _worklist_with_a_store_at_a_tile, "an atomic"
        ) as bound:
            spec = bound.config_spec
            default = spec.default_config()
            for config in (default, *spec.compiler_seed_configs):
                self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
            self.assertNotIn(
                "tcgen05", bound.to_code(default, output_origin_lines=False)
            )
            with self.assertRaisesRegex(
                exc.BackendUnsupported,
                r"hl\.atomic_add in a tcgen05 matmul whose .*: it would run once "
                "per CTA, not once per tile",
            ):
                bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_statement_at_no_tile_or_on_a_side_that_is_gone_keeps_the_worklist(
        self,
    ) -> None:
        # What the questions leave alone, and what compiles beside the
        # product. A store at the tile's begin is one element. A branch that
        # block sizes decide is compiled on one side, and the plan reads it
        # at the block sizes of a worklist's configs: under the tile of 256
        # rows `if bm < 128:` is gone with the store in it, of a load at the
        # tile, of an index of the tile taken there or of the index that the
        # product reads, and so is the `else:` of `if bm >= 128:`; under a
        # K block of 64, the one this bind's K block size reaches,
        # `if bk >= 128:` is gone. A device print of the load under
        # `if bm < 128:` is gone with it, and a print of a field read a
        # second time prints a scalar, the same for every row. The default
        # is the worklist, and a config that names one compiles too. A bind
        # with a plan has the worklist's runtime specialization (the
        # table's class), which a bind without one is shown not to have.
        for form in (
            "one row",
            "under a block size",
            "the index under a block size",
            "the rows' index under a block size",
            "on the other side of a block size the tile takes",
            "under a K block size of 128",
            "a print of a load under a block size",
            "a print of a second read",
        ):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                default = bound.config_spec.default_config()
                self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")
                self.assertTrue(
                    any(
                        "grouped_worklist" in name
                        for name in map(str, bound.env.runtime_input_specializations)
                    )
                )
                for config in (default, _config(**_NAMED_WORKLIST)):
                    self.assertIn(
                        "tcgen05_grouped_static_persistent",
                        bound.to_code(config, output_origin_lines=False),
                    )

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_statement_on_a_side_that_the_worklist_takes_plans_no_worklist(
        self,
    ) -> None:
        # The same statements on the side of the branch that stands under a
        # worklist's block sizes, its tile of 256 rows and each K block it
        # can have: under `if bm >= 128:`, on the `else:` of `if bm < 128:`,
        # and under `if bk >= 64:`. Code generation refuses the worklist
        # beside them, no worklist is planned, and the default is the
        # generic lowering. So it is under `if bk < 128:`, which a K block
        # of 64 takes and one of 128 does not: this bind's K block size
        # reaches no other, so no worklist is planned for it either. A
        # kernel without a plan registers nothing of a worklist: the
        # bind has none of the worklist's runtime specializations (the
        # table's class, by which a worklist's bind is chosen).
        for form in (
            "under a block size the tile takes",
            "the index under a block size the tile takes",
            "the rows' index under a block size the tile takes",
            "on the other side of a block size",
            "under a K block size of every worklist",
            "under a K block size of 64",
        ):
            with (
                self.subTest(form=form),
                _bound_host_worklist(_worklist_with_a_store_at_a_tile, form) as bound,
            ):
                spec = bound.config_spec
                default = spec.default_config()
                for config in (default, *spec.compiler_seed_configs):
                    self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                self.assertEqual(
                    [
                        name
                        for name in map(str, bound.env.runtime_input_specializations)
                        if "grouped_worklist" in name
                    ],
                    [],
                )
                self.assertNotIn(
                    "tcgen05", bound.to_code(default, output_origin_lines=False)
                )
                with self.assertRaisesRegex(
                    exc.BackendUnsupported, "reads? per-element tile coordinates"
                ):
                    bound.to_code(_config(**_NAMED_WORKLIST), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_k_block_under_which_a_statement_stands_has_no_seed(self) -> None:
        # A branch on the K block size is read under each K block a worklist
        # config can have. Over a K block size that reaches 128, the bind
        # without a statement has a default with a K block of 128 and seeds
        # with 128 and with 64. A statement that stands under 128 alone takes
        # the seeds of 128, and the default is a worklist with a K block of
        # 64 that compiles; one that stands under 64 alone takes the seeds of
        # 64. One that stands under both has no worklist.
        def k_blocks(bound: BoundKernel[object]) -> tuple[int, set[int]]:
            spec = bound.config_spec
            default = spec.default_config()
            self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")
            self.assertIn(
                "tcgen05_grouped_static_persistent",
                bound.to_code(default, output_origin_lines=False),
            )
            for seed in spec.compiler_seed_configs:
                self.assertEqual(seed.config["tcgen05_grouped_mode"], "worklist_nm")
            return default.block_sizes[2], {
                seed.block_sizes[2] for seed in spec.compiler_seed_configs
            }

        with _bound_host_worklist(_worklist_with_a_store_under_a_k_block, "") as bound:
            self.assertEqual(k_blocks(bound), (128, {64, 128}))
        for form, kept in (("at 128", 64), ("at 64", 128)):
            with (
                self.subTest(form=form),
                _bound_host_worklist(
                    _worklist_with_a_store_under_a_k_block, form
                ) as bound,
            ):
                self.assertEqual(k_blocks(bound), (kept, {kept}))
        with _bound_host_worklist(
            _worklist_with_a_store_under_a_k_block, "at both"
        ) as bound:
            spec = bound.config_spec
            default = spec.default_config()
            for config in (default, *spec.compiler_seed_configs):
                self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
            self.assertNotIn(
                "tcgen05", bound.to_code(default, output_origin_lines=False)
            )

    @skipUnlessTcgen05RuntimeNPtx
    def test_the_plan_goes_where_a_statement_stands_under_every_k_block(
        self,
    ) -> None:
        # What the analysis returns. A statement that stands under every K
        # block that a worklist of the kernel can have takes the plan: no
        # analysis. A worklist can have a K block that the kernel's K block
        # size reaches and that divides the K extent. So there is none
        # where the K block size reaches both of a worklist's K blocks and
        # the statement stands under both (the first form); where it
        # reaches 64 alone and the statement stands under 64 (the second);
        # and where it reaches both, the statement stands under 64, and 128
        # does not divide the K extent (the third: a bind without static
        # shapes over a K extent of 192, whose K block size reaches 128;
        # with static shapes that K block size reaches 64 alone, which is
        # the second form again). A bind without an analysis has no
        # worklist for its default, no seed, and none of the worklist's
        # runtime specializations. A statement under 128 over that K
        # extent leaves the plan, with the K block of 64; and one under 64
        # where 128 is in reach and divides the K extent leaves it too,
        # and names its block to the seeds.
        returned: list[object] = []
        analyze = cute_mma.analyze_tcgen05_grouped_worklist

        def recording(*args: object) -> object:
            returned.append(analyze(*args))
            return returned[-1]

        with patch.object(cute_mma, "analyze_tcgen05_grouped_worklist", recording):
            for function, form, k_extent, static_shapes in (
                (_worklist_with_a_store_under_a_k_block, "at both", 128, True),
                (
                    _worklist_with_a_store_at_a_tile,
                    "under a K block size of 64",
                    128,
                    True,
                ),
                (_worklist_with_a_store_under_a_k_block, "at 64", 192, False),
            ):
                returned.clear()
                with (
                    self.subTest(form=form, k_extent=k_extent),
                    _bound_host_worklist(
                        function, form, k_extent=k_extent, static_shapes=static_shapes
                    ) as bound,
                ):
                    self.assertGreater(len(returned), 0)
                    self.assertEqual(set(returned), {None})
                    spec = bound.config_spec
                    for config in (spec.default_config(), *spec.compiler_seed_configs):
                        self.assertIsNone(config.config.get("tcgen05_grouped_mode"))
                    self.assertEqual(
                        [
                            name
                            for name in map(
                                str, bound.env.runtime_input_specializations
                            )
                            if "grouped_worklist" in name
                        ],
                        [],
                    )
            returned.clear()
            with _bound_host_worklist(
                _worklist_with_a_store_under_a_k_block,
                "at 128",
                k_extent=192,
                static_shapes=False,
            ):
                self.assertEqual(
                    {analysis.seed_facts.per_element_block_k for analysis in returned},
                    {()},
                )
            # A K block that does not divide the K extent is no worklist's:
            # a branch is not read at it, and this test cannot be at 128.
            returned.clear()
            with _bound_host_worklist(
                _worklist_with_a_store_under_a_k_block,
                "by a remainder",
                k_extent=192,
                static_shapes=False,
            ):
                self.assertEqual(
                    {analysis.seed_facts.per_element_block_k for analysis in returned},
                    {()},
                )
            returned.clear()
            with _bound_device_worklist(
                _offsets_with_a_store_under_a_k_block, 128, "at 64"
            ):
                self.assertEqual(
                    {analysis.seed_facts.per_element_block_k for analysis in returned},
                    {(64,)},
                )

    def test_a_branch_is_read_at_the_tile_of_every_worklist_config(self) -> None:
        # The tile of 256 by 128 is every worklist config's, also over 128
        # rows, which the kernel's row block size then does not reach: such
        # a bind has its analysis, and a statement under every K block
        # takes it. A branch whose test cannot be evaluated at that tile
        # (it divides by zero at a row tile of 256) takes it too: the bind
        # does not fail, and the kernel has no worklist.
        returned: list[object] = []
        analyze = cute_mma.analyze_tcgen05_grouped_worklist

        def recording(*args: object) -> object:
            returned.append(analyze(*args))
            return returned[-1]

        with patch.object(cute_mma, "analyze_tcgen05_grouped_worklist", recording):
            for form, rows, planned in (
                ("", 128, True),
                ("at both", 128, False),
                ("by a tile remainder", 256, False),
            ):
                returned.clear()
                with (
                    self.subTest(form=form, rows=rows),
                    _bound_device_worklist(
                        _offsets_with_a_store_under_a_k_block, 64, form, rows=rows
                    ) as bound,
                ):
                    self.assertGreater(len(returned), 0)
                    self.assertEqual(
                        {analysis is not None for analysis in returned}, {planned}
                    )
                    if not planned:
                        spec = bound.config_spec
                        for config in (
                            spec.default_config(),
                            *spec.compiler_seed_configs,
                        ):
                            self.assertIsNone(config.config.get("tcgen05_grouped_mode"))

    def test_a_device_split_kernel_has_no_seed_of_a_k_block_a_statement_stands_under(
        self,
    ) -> None:
        # The seeds of a kernel over device offsets come from more lists than
        # the families of a host worklist (the device tiles of each source
        # tile, the physical K block, the M,N tiles), and each is held to
        # the K blocks that the analysis leaves. Over a K block size that
        # reaches 128 the bind without a statement has seeds of 64 and of
        # 128. A statement that stands under 128 alone leaves the seeds of
        # 64, and one under 64 alone the seeds of 128: the default is a
        # worklist of the K block that stays, and compiles. One that stands
        # under both has no worklist. Over a K block size that reaches 64
        # alone, a statement under 64 leaves no seed either: no worklist is
        # planned, and the default is the generic lowering.
        def k_blocks(reach: int, form: str) -> tuple[int | None, set[int]]:
            with _bound_device_worklist(
                _offsets_with_a_store_under_a_k_block, reach, form
            ) as bound:
                spec = bound.config_spec
                default = spec.default_config()
                modes = {
                    config.config.get("tcgen05_grouped_mode")
                    for config in (default, *spec.compiler_seed_configs)
                }
                code = bound.to_code(default, output_origin_lines=False)
                if modes == {None}:
                    self.assertNotIn("tcgen05", code)
                    return None, set()
                self.assertEqual(modes, {"worklist_nm"})
                self.assertIn("tcgen05_grouped_static_persistent", code)
                return default.block_sizes[2], {
                    seed.block_sizes[2] for seed in spec.compiler_seed_configs
                }

        self.assertEqual(k_blocks(128, ""), (64, {64, 128}))
        self.assertEqual(k_blocks(128, "at 128"), (64, {64}))
        self.assertEqual(k_blocks(128, "at 64"), (128, {128}))
        self.assertEqual(k_blocks(128, "at both"), (None, set()))
        self.assertEqual(k_blocks(64, "at 128"), (64, {64}))
        # A branch is read at the K blocks that the kernel's K block size
        # reaches: this test divides by zero at 128, which 64 does not reach
        # (97 % 64 is 33, so no statement stands).
        self.assertEqual(k_blocks(64, "by a remainder"), (64, {64}))
        self.assertEqual(k_blocks(64, "at 64"), (None, set()))
        # A test that cannot be evaluated at a worklist's row tile of 256 (it
        # divides by zero there): the kernel binds, with no worklist.
        self.assertEqual(k_blocks(128, "by a tile remainder"), (None, set()))

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_block_size_branch_is_read_at_the_block_sizes_of_the_default(
        self,
    ) -> None:
        # The plan reads a branch that block sizes decide under the block
        # sizes the seed heuristics build a worklist's configs with: one
        # function gives both, and the default's block sizes are among the
        # ones the plan read the branch at: those of the K blocks that the
        # kernel's K block size reaches, here 64.
        read_at: list[list[int]] = []
        side = cute_mma._branch_side

        def recording(test: object, config: helion.Config) -> bool | None:
            read_at.append(list(config.block_sizes))
            return side(test, config)

        with (
            patch.object(cute_mma, "_branch_side", recording),
            _bound_host_worklist(
                _worklist_with_a_store_at_a_tile, "under a block size"
            ) as bound,
        ):
            default = bound.config_spec.default_config()
        self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")
        self.assertIn(default.config["block_sizes"], read_at)
        self.assertEqual(
            {tuple(sizes) for sizes in read_at},
            {tuple(tcgen05_grouped_worklist_block_sizes(64))},
        )

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_worklist_config_of_another_tile_is_refused(self) -> None:
        # No config names a worklist under other block sizes of the tile
        # than the ones the plan reads a branch at: one is refused where it
        # is normalized, whatever stands beside the product.
        with _bound_host_worklist(
            _worklist_with_a_store_at_a_tile, "under a block size"
        ) as bound:
            for block_sizes in ([128, 128, 64], [256, 64, 64]):
                named = {**_NAMED_WORKLIST, "block_sizes": block_sizes}
                with (
                    self.subTest(block_sizes=block_sizes),
                    self.assertRaisesRegex(exc.InvalidConfig, "a 256x128 tile"),
                ):
                    bound.to_code(_config(**named), output_origin_lines=False)

    @skipUnlessTcgen05RuntimeNPtx
    def test_the_products_own_store_stands_at_a_root_tile(self) -> None:
        # The product's store has the column tile in its subscript, and its
        # two operands are loads with an element for each lane: the read of
        # the root's statements lists them, and the plan passes them as the
        # store that the worklist's proof owns and the loads that the product
        # reads itself. Asked with no store owned, or with no load the
        # product's, the question answers for them.
        with _bound_host_worklist(_worklist) as bound:
            device_ir = bound.host_function.device_ir
            graphs, k_loop = _k_loop_of(bound)
            (product,) = [node for node in k_loop.nodes if "addmm" in str(node.target)]
            _work, rows, columns = device_ir.grid_block_ids[0]
            view = SimpleNamespace(codegen_graphs=graphs)
            config = helion.Config(block_sizes=tcgen05_grouped_worklist_block_sizes(64))
            with bound.env, bound.host_function:
                values, (store,), loads = cute_mma._root_tile_statements(
                    view, device_ir, (rows, columns), config
                )
                # The row tile's index is one of the values, and the loads
                # are the product's two operands.
                self.assertIn("local", [value.name for value in values])
                self.assertEqual(len(loads), 2)
                for operand_loads, owned, answers in (
                    (loads, {store}, False),
                    (loads, set(), True),
                    ((), {store}, True),
                ):
                    self.assertIs(
                        cute_mma._per_element_statement_beside_the_product(
                            view,
                            device_ir,
                            product,
                            (rows, columns),
                            operand_loads,
                            owned,
                            config,
                        ),
                        answers,
                    )
                # Code generation's question of a load is asked with the
                # plan's two answers: what is computed from the product, and
                # the store that the proof owns.
                asked = []
                question = cute_memory_ops._cute_value_reaches_beyond_matmul_epilogue

                def recording(load, *, graphs, depends_on_matmul, is_output_store):
                    asked.append((load, depends_on_matmul, is_output_store))
                    return question(
                        load,
                        graphs=graphs,
                        depends_on_matmul=depends_on_matmul,
                        is_output_store=is_output_store,
                    )

                with patch.object(
                    cute_memory_ops,
                    "_cute_value_reaches_beyond_matmul_epilogue",
                    recording,
                ):
                    cute_mma._per_element_statement_beside_the_product(
                        view, device_ir, product, (rows, columns), (), {store}, config
                    )
                load, depends_on_matmul, is_output_store = asked[0]
                self.assertIn(load, loads)
                self.assertTrue(depends_on_matmul(store.args[2]))
                self.assertFalse(depends_on_matmul(load))
                self.assertTrue(is_output_store(store))
                self.assertFalse(is_output_store(product))

    @skipUnlessTcgen05RuntimeNPtx
    def test_a_store_through_an_index_for_every_row_is_read_as_one_at_the_tile(
        self,
    ) -> None:
        # `seen[hl.arange(m.block_size)] = ...` has no tile in its subscript
        # and a tensor of indices with one for every row of the tile: the
        # read of the root's statements lists it beside the product's store.
        with _bound_host_worklist(
            _worklist_with_a_store_at_a_tile, "through a made index"
        ) as bound:
            device_ir = bound.host_function.device_ir
            graphs, _k_loop = _k_loop_of(bound)
            _work, rows, columns = device_ir.grid_block_ids[0]
            config = helion.Config(block_sizes=tcgen05_grouped_worklist_block_sizes(64))
            with bound.env, bound.host_function:
                _values, stores, _loads = cute_mma._root_tile_statements(
                    SimpleNamespace(codegen_graphs=graphs),
                    device_ir,
                    (rows, columns),
                    config,
                )
        self.assertEqual(
            sorted(str(store.args[0]) for store in stores), ["out", "seen"]
        )

    @skipUnlessTcgen05RuntimeNPtx
    def test_the_analysis_asks_what_code_generation_asks(self) -> None:
        # Over the kernel whose scaffolding feeds the product alone: at bind
        # time the analysis asks about the values code generation asks about
        # when it compiles the worklist, and under a worklist's block sizes
        # about the product's own values of every row or column beside them;
        # the default stays the worklist.
        asked: list[tuple[str, bool]] = []
        escapes = cute_mma._grouped_scaffold_escapes

        def recording(
            cg: object,
            node: torch.fx.Node,
            matmul: torch.fx.Node,
            config: helion.Config | None = None,
            program_stores: Collection[torch.fx.Node] = (),
            *,
            element_values_only: bool = False,
        ) -> Iterator[torch.fx.Node]:
            asked.append((node.name, config is not None))
            return escapes(
                cg,
                node,
                matmul,
                config,
                program_stores,
                element_values_only=element_values_only,
            )

        with (
            patch.object(cute_mma, "_grouped_scaffold_escapes", recording),
            _bound_host_worklist(_worklist) as bound,
        ):
            at_bind = list(asked)
            asked.clear()
            default = bound.config_spec.default_config()
            self.assertEqual(default.config["tcgen05_grouped_mode"], "worklist_nm")
            code = bound.to_code(default, output_origin_lines=False)
        self.assertIn("tcgen05_grouped_static_persistent", code)
        # The record's fields, the row index, and the masks of the load and
        # of the store (each `lt` of its own graph), asked with no config.
        # Under its config the worklist's schedule asks about the values of
        # every row or column too, once each, for a side effect among the
        # statements they reach.
        scaffolding = ["g", "load_rows", "lt", "lt", "row_index", "start", "store_rows"]
        self.assertEqual(
            sorted(name for name, under in asked if not under), scaffolding
        )
        for_an_effect = [name for name, under in asked if under]
        # Every pass of the analysis asks about all of the scaffolding, and
        # then, once under each K block in the reach of the kernel's K block
        # size (here 64 alone), about
        # each value of the kernel with an element for every row or column
        # that is not computed from the product: the row tile's index
        # (`local`), the rows and the masks computed from it, the
        # accumulator's zeros and the two operands.
        passes = len([name for name, under in at_bind if not under])
        self.assertGreater(passes, 0)
        self.assertEqual(passes % len(scaffolding), 0)
        passes //= len(scaffolding)
        self.assertEqual(
            sorted(name for name, under in at_bind if not under),
            sorted(scaffolding * passes),
        )
        under_a_k_block: dict[str, int] = {}
        for name, under in at_bind:
            if under:
                under_a_k_block[name] = under_a_k_block.get(name, 0) + 1
        self.assertLessEqual({"local", "row_index", "x", "accum"}, set(under_a_k_block))
        # The schedule asked about the same values, each once.
        self.assertEqual(set(for_an_effect), set(under_a_k_block))
        for name, count in under_a_k_block.items():
            self.assertEqual(count, passes * for_an_effect.count(name), name)

    def _on_device(
        self, function: object
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
        """``function`` under its default config on the device, over
        ``_DEVICE_TABLE``: its results, its first result as float32, and
        what every kernel of this class stores there: for each record its
        group's product in the rows it loads, zero in its other rows."""
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
            (10, 0),
            (10, 3),
        ):
            self.skipTest("requires Blackwell datacenter tensor cores")
        # The M tile forms 256 row indices from each record's start, and no
        # start is above 128: every index a tile can form is below the 384
        # rows of `a` and of the outputs, in the test's own memory. Checked
        # here for the table, before anything is launched, with what makes
        # it a table a worklist takes.
        rows = _DEVICE_ROWS
        for group, start, load_rows, store_rows in _DEVICE_TABLE:
            self.assertTrue(0 <= group < 4 and 0 <= start <= rows - 256)
            self.assertTrue(0 <= load_rows <= store_rows <= 256)
        self.assertIn(
            32,
            tcgen05_grouped_worklist_compatible_source_m_tiles(
                _DEVICE_TABLE, group_count=4, packed_m=rows
            ),
        )
        # Drawn on the CPU: the same values on every device.
        generator = torch.Generator().manual_seed(11)
        a = torch.randn((rows, 128), generator=generator).bfloat16().to(DEVICE)
        weights = torch.randn((4, 128, 128), generator=generator) * 0.25
        weights = weights.bfloat16().to(DEVICE)
        worklist = torch.tensor(_DEVICE_TABLE, dtype=torch.int32, device=DEVICE)
        # The table is int32 and the row indices take its type.
        kernel = helion.kernel(
            function,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int32,
            autotune_effort="none",
        )
        bound = kernel.bind((a, weights, worklist))
        code = bound.to_code(bound.config_spec.default_config())
        self.assertNotIn("tcgen05", code)
        result = kernel(a, weights, worklist)
        torch.cuda.synchronize()
        results = result if isinstance(result, tuple) else (result,)
        self.assertEqual(tuple(results[0].shape), (rows, 128))
        # The records store every row between them.
        expected = torch.zeros((rows, 128), device=DEVICE)
        for group, start, load_rows, _store_rows in _DEVICE_TABLE:
            loaded = slice(start, start + load_rows)
            expected[loaded] = a[loaded].float() @ weights[group].float().T
        return results, results[0].float(), expected.to(a.dtype).float()

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_product_in_a_loop_is_right_on_device(self) -> None:
        # The grouped proof declines a product that a loop of the tile loop
        # runs: the loop stores each row twice, with the same value.
        _results, out, expected = self._on_device(_twice_run_worklist)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_product_under_a_branch_is_right_on_device(self) -> None:
        # The empty record skips its product, and stores no row either way.
        _results, out, expected = self._on_device(_worklist_under_a_record_test)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_tile_body_under_a_branch_is_right_on_device(self) -> None:
        _results, out, expected = self._on_device(_worklist_body_under_a_record_test)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_second_store_of_the_row_index_is_right_on_device(self) -> None:
        results, out, expected = self._on_device(_worklist_with_a_second_store)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)
        # The records store every row between them: each holds its index.
        self.assertEqual(results[1].tolist(), list(range(_DEVICE_ROWS)))

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_branch_on_the_record_beside_the_product_is_right_on_device(
        self,
    ) -> None:
        results, out, expected = self._on_device(_worklist_with_a_side_branch)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)
        self.assertEqual(results[1].tolist(), [1, 1, 1, 0])

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_loops_the_record_bounds_beside_the_product_are_right_on_device(
        self,
    ) -> None:
        results, out, expected = self._on_device(_worklist_with_side_loops)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)
        # The first loop runs for a record that loads a row, the second for
        # one that stores fewer than the tile's 256 rows.
        loads = [int(load_rows > 0) for _g, _start, load_rows, _rows in _DEVICE_TABLE]
        short = [int(rows < 256) for _g, _start, _load_rows, rows in _DEVICE_TABLE]
        self.assertEqual(results[1].tolist(), loads)
        self.assertEqual(results[2].tolist(), short)
        self.assertEqual((loads, short), ([1, 1, 1, 0], [1, 1, 0, 1]))

    @pytest.mark.cuda
    @pytest.mark.timeout(120, method="thread")
    def test_a_while_on_the_record_beside_the_product_is_right_on_device(
        self,
    ) -> None:
        results, out, expected = self._on_device(_worklist_with_a_side_while)
        torch.testing.assert_close(out, expected, rtol=2.0**-6, atol=2.0**-6)
        # A record that loads a row stores its rows to store; the empty
        # record never enters the loop.
        self.assertEqual(results[1].tolist(), [64, 64, 256, 0])


@onlyBackends(["cute"])
class TestWorklistTableWrites(TestCase):
    @skipUnlessTcgen05RuntimeNPtx
    def test_a_write_past_the_version_counter_keeps_the_binding_pin(self) -> None:
        # KNOWN_GAPS.md, cute-worklist-table-written-past-its-version-counter:
        # a worklist is bound by its table's values (their class selects the
        # binding) and launched from a copy of its records, and both hold
        # the table by its version counter. Records written without
        # advancing it (through `.data`, through numpy memory the table
        # shares, through another holder of its DLPack capsule, as a kernel
        # writes a tensor) reach neither: the next call is given the binding
        # of the records before, and the launcher's key of the table is the
        # one its metadata was stored under. The same records written by a
        # torch operation in place give another binding and another key, and
        # so do the same records in a new tensor.
        # The pin binds through `kernel.bind` (a cached binding has to come
        # back), so it asks for the backend's requirements as `cpu_bind` does.
        if reason := codegen_skip_reason("cute"):
            self.skipTest(reason)
        model = target_facts.GB300
        before = [[group, 64 * group, 64, 64] for group in range(4)]
        # Other records the kernel can run, of another class: no worklist
        # takes a record that loads no row and stores 64.
        after = [[0, 0, 64, 64], [1, 64, 48, 64], [2, 128, 1, 64], [3, 192, 0, 64]]
        shared = np.array(before, dtype=np.int32)

        def through_data(table: torch.Tensor) -> None:
            table.data[:] = torch.tensor(after, dtype=torch.int32)

        def through_numpy(table: torch.Tensor) -> None:
            shared[:] = after

        def through_dlpack(table: torch.Tensor) -> None:
            torch.from_dlpack(table)[:] = torch.tensor(after, dtype=torch.int32)

        def in_place(table: torch.Tensor) -> None:
            table[:] = torch.tensor(after, dtype=torch.int32)

        operands = (
            torch.empty((256, 128), dtype=torch.bfloat16),
            torch.empty((4, 128, 128), dtype=torch.bfloat16),
        )
        with (
            cpu_render_target(
                model,
                mma_support=default_cute_mma_support(),
                matmul_num_sm=model.num_sm,
                reduction_smem_budget_bytes=model.smem_capacity_bytes,
            ),
            patch_target_facts(
                capability=model.capability, num_sm=model.num_sm, is_hip=False
            ),
        ):
            for write, table, missed in (
                (through_data, torch.tensor(before, dtype=torch.int32), True),
                (through_numpy, torch.from_numpy(shared), True),
                (through_dlpack, torch.tensor(before, dtype=torch.int32), True),
                (in_place, torch.tensor(before, dtype=torch.int32), False),
            ):
                with self.subTest(write=write.__name__):
                    kernel = helion.kernel(
                        _worklist,
                        backend="cute",
                        static_shapes=True,
                        index_dtype=torch.int32,
                    )
                    first = kernel.bind((*operands, table))
                    default = first.config_spec.default_config()
                    self.assertEqual(
                        default.config["tcgen05_grouped_mode"], "worklist_nm"
                    )
                    key = _tcgen05_grouped_tensor_cache_key(
                        "layout", table, include_version=True
                    )
                    version = table._version
                    write(table)
                    self.assertEqual(table.tolist(), after)
                    second = kernel.bind((*operands, table))
                    later_key = _tcgen05_grouped_tensor_cache_key(
                        "layout", table, include_version=True
                    )
                    if missed:
                        self.assertEqual(table._version, version)
                        self.assertIs(second, first)
                        self.assertEqual(later_key, key)
                        # The records in a new tensor are bound by their
                        # values, under a key of the new tensor.
                        fresh = table.clone()
                        third = kernel.bind((*operands, fresh))
                        self.assertIsNot(third, first)
                        default = third.config_spec.default_config()
                        self.assertIsNone(default.config.get("tcgen05_grouped_mode"))
                        self.assertNotEqual(
                            _tcgen05_grouped_tensor_cache_key(
                                "layout", fresh, include_version=True
                            ),
                            key,
                        )
                    else:
                        self.assertGreater(table._version, version)
                        self.assertIsNot(second, first)
                        default = second.config_spec.default_config()
                        self.assertIsNone(default.config.get("tcgen05_grouped_mode"))
                        self.assertNotEqual(later_key, key)


class TestNestedLoopWithANoneEnd(TestCase):
    def test_a_nested_loop_with_a_none_end_compiles_as_its_twin(self) -> None:
        # An end written as None is an end left out, as reference mode reads
        # it: a loop over several dimensions inside a device loop compiles to
        # the code of the same loop without its second argument.
        codes = []
        for fn in (_nested_grid_with_a_none_end, _nested_grid_without_an_end):
            kernel = helion.kernel(
                fn, backend="cute", static_shapes=True, index_dtype=torch.int32
            )
            with cpu_render_target():
                bound = cpu_bind(kernel, (torch.empty((4, 6, 5), dtype=torch.float32),))
                code = bound.to_code(
                    bound.config_spec.default_config(), output_origin_lines=False
                )
            codes.append(code.replace(fn.__name__, "kernel"))
        self.assertEqual(codes[0], codes[1])
