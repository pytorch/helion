"""Generated code of cross-rank in-band transports: gated stores, stores through
another view, Lamport words and tagged credit.

The kernels bind on CPU as rank 0 of a fake process group (``fake_group``,
``fake_world``), tracing on ``cuda:0`` (``cuda_metadata_trace``): kernels with
cross-loop dependencies bind only for a CUDA device.  The transports run on
several GPUs in ``test/test_distributed.py``.
"""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import re
import tempfile
import types
import unittest
from unittest.mock import patch

import pytest
import torch
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize

import helion
from helion._compat import gluon_api_available
from helion._compiler import tile_dependency
from helion._compiler.cross_loop_timeline import PART_NAMES
from helion._compiler.device_function import RingFallback
from helion._testing import TestCase
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCudaBuilt
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.distributed_kernels import fake_group as fake_group
from helion._testing.distributed_kernels import fake_world
from helion._testing.distributed_kernels import inband_gated_kernel
from helion._testing.distributed_kernels import pipelined_allreduce_kernel
from helion._testing.distributed_kernels import remote_views
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import gluon_cpu_codegen
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    # The static/dynamic cross_loop_pipelines' peer transports are Triton-only.
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("tile dependencies are built only in compiled mode"),
]


@helion.kernel(autotune_effort="none", static_shapes=True)
def inband_two_gates_kernel(
    symm: torch.Tensor,
    credit: torch.Tensor,
    x: torch.Tensor,
    gates: list[torch.Tensor],
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    """``inband_gated_kernel`` whose peer loads take another gate of the same
    list than the store."""
    peers = remote_views(symm, group_name)
    credit_peers = remote_views(credit, group_name)
    out = torch.zeros_like(symm)
    for tile in hl.tile(symm.size(0)):
        hl.store(symm, [tile], x[tile], extra_mask=gates[0][hl.arange(1)] != 0)
        credit[tile] = x[tile]
    for tile in hl.tile(symm.size(0)):
        keep = (tile.index < symm.size(0)) & (gates[1][hl.arange(1)] != 0)
        acc = hl.zeros([tile], dtype=x.dtype)
        for r in hl.static_range(len(peers)):
            acc = acc + hl.load(peers[r], [tile], extra_mask=keep)
            acc = acc + credit_peers[r][tile]
        hl.store(out, [tile], acc, extra_mask=keep)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def inband_view_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    view: hl.constexpr,
) -> torch.Tensor:
    """The store fills the buffer through another view than the peer loads."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(symm)
    # The store fills the buffer through a [16, 16] view, in either order.
    symm2 = symm.view(16, -1).t() if view == "cols" else symm.view(-1, 16)
    x2 = x.view(16, -1).t() if view == "cols" else x.view(-1, 16)
    for rows, cols in hl.tile(symm2.size()):
        symm2[rows, cols] = x2[rows, cols]
    for tile in hl.tile(symm.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype)
        for r in hl.static_range(len(peers)):
            acc = acc + peers[r][tile]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def inband_broadcast_run_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    form: hl.constexpr,
) -> torch.Tensor:
    """An inband exchange whose store's index is a run of 64 broadcast to the
    tile's block (``broadcast``) or the tile's own indices: codegen masks the
    last tile's lanes past the 100 elements either way."""
    peers = remote_views(symm, group_name)
    out = torch.zeros_like(symm)
    for tile in hl.tile(symm.size(0), block_size=64):
        if form == "broadcast":
            run = hl.zeros([tile.block_size], dtype=torch.int32) + tile.begin
            symm[run + hl.arange(64)] = x[tile]
        else:
            symm[tile] = x[tile]
    for tile in hl.tile(symm.size(0), block_size=64):
        acc = hl.zeros([tile], dtype=x.dtype)
        for r in hl.static_range(len(peers)):
            acc = acc + peers[r][tile]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def inband_lanes_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    form: hl.constexpr,
) -> torch.Tensor:
    """An inband exchange of 16 x 16 tiles whose store or peer loads take their
    tile's elements lane by lane in another order: columns rotated by one, or
    a tile transposed (its value's last axis runs down the rows)."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(symm)
    for tm, tn in hl.tile([symm.size(0), symm.size(1)], block_size=[16, 16]):
        if form == "rotated":
            cols = tn.begin + (hl.arange(16) + 1) % 16
            symm[tm, cols] = x[tm, cols]
        elif form == "transposed":
            rows, columns = tn.index[None, :], tm.index[:, None]
            symm[rows, columns] = x[rows, columns]
        else:
            symm[tm, tn] = x[tm, tn]
    for tm, tn in hl.tile([symm.size(0), symm.size(1)], block_size=[16, 16]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for r in hl.static_range(len(peers)):
            if form == "rotated_load":
                cols = tn.begin + (hl.arange(16) + 1) % 16
                acc = acc + peers[r][tm, cols].to(torch.float32)
            else:
                acc = acc + peers[r][tm, tn].to(torch.float32)
        out[tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def scatter_beside_point_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    count: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    """A row scatter whose other index is one element at a block size's
    expression, the same in every task."""
    peers = remote_views(symm, group_name)
    out = torch.empty(symm.size(), dtype=torch.float32, device=symm.device)
    bs = hl.register_block_size(1, 2)
    for tile_t in hl.tile(x.size(0), block_size=1):
        if tile_t.begin < count[0]:
            row = rows[tile_t.begin, :]
            live = (row >= 0)[:, None]
            hl.store(
                symm, [row, bs - 1, slice(None)], x[tile_t.begin, :, :], extra_mask=live
            )
    for tile_m, tile_k in hl.tile([symm.size(0), symm.size(1)], block_size=[8, 1]):
        acc = hl.zeros([tile_m, tile_k, symm.size(2)], dtype=torch.float32)
        for peer in peers:
            acc = acc + peer[tile_m, tile_k, :].to(torch.float32)
        out[tile_m, tile_k, :] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def inband_partial_polls_kernel(
    symm: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    rows: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    peers = remote_views(symm, group_name)
    b_peers = remote_views(b, group_name)
    c_peers = remote_views(c, group_name)
    out = torch.empty_like(symm)
    for tile in hl.tile(symm.size(0)):
        symm[tile] = x[tile]
        b[tile] = x[tile]
        c[tile] = x[tile]
    # Every rank polls symm in full, b only from rank 0, c at data-dependent rows.
    for tile in hl.tile(symm.size(0)):
        acc = b_peers[0][tile]
        for r, peer in enumerate(peers):
            acc = acc + peer[tile] + c_peers[r][rows[tile]]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def inband_unit_tiles_kernel(
    symm: torch.Tensor, x: torch.Tensor, group_name: hl.ProcessGroupName
) -> torch.Tensor:
    """The ranks' x summed, pushed one element a tile."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(symm)
    for tile in hl.tile(symm.size(0), block_size=1):
        symm[tile] = x[tile]
    for tile in hl.tile(symm.size(0)):
        acc = hl.zeros([tile], dtype=symm.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def keyed_then_inband_kernel(
    symm: torch.Tensor,
    m: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    group_name: hl.ProcessGroupName,
    polls: hl.constexpr,
) -> torch.Tensor:
    """Root 1 reads root 0's keyed symm; root 2, after a barrier on root 1,
    stores the inband m, which root 3 polls as ``polls`` says."""
    peers = remote_views(symm, group_name)
    m_peers = remote_views(m, group_name)
    flat = m.view(-1)
    total = torch.empty_like(x)
    out = torch.zeros_like(m)
    for tile in hl.tile(x.size(0)):
        symm[tile] = x[tile]
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        total[tile] = acc
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype) + total[:].sum()
        if polls == "keyed":  # root 2 reads keyed peer data too
            acc = acc + peers[0][tile]
        flat[tile] = acc.to(m.dtype)
    for tile in hl.tile(m.size(0)):
        for peer in m_peers:
            if polls == "diagonal":
                out[tile, tile] += peer[tile, tile]
            elif polls == "partial":
                out[tile, :] += peer[rows[tile], :]
            else:
                out[tile, :] += peer[tile, :]
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def guarded_slot_sum_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    live: torch.Tensor,
    group_name: hl.ProcessGroupName,
    by_column: hl.constexpr,
) -> torch.Tensor:
    """Each rank stores the live slots (``live`` of the rows) of ``x``, a
    task a column tile of a slot, then sums every rank's copy of each tile
    (or, ``by_column``, of its column tile's slots)."""
    peers = remote_views(symm, group_name)
    out = torch.zeros_like(x)
    for tile_c, tile_s in hl.tile([x.size(1), x.size(0)], block_size=[64, 1]):
        bound = torch.sum(live[:])
        if tile_s.begin < bound:
            symm[tile_s, tile_c] = x[tile_s, tile_c]
    for tile_c, tile_s in hl.tile([x.size(1), x.size(0)], block_size=[64, 1]):
        acc = hl.zeros([tile_s, tile_c], dtype=x.dtype)
        for peer in peers:
            if by_column:
                acc = acc + torch.sum(peer[:, tile_c], dim=0)[None, :]
            else:
                acc = acc + peer[tile_s, tile_c]
        out[tile_s, tile_c] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def rank_slot_gather_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    rank: hl.constexpr,
) -> torch.Tensor:
    """Each rank stores ``x`` into its own slot of ``symm`` (a view at the
    rank's offset), then sums every rank's whole ``symm``."""
    peers = remote_views(symm, group_name)
    slot = symm[rank * x.size(0) : (rank + 1) * x.size(0)]
    out = torch.empty_like(symm)
    for tile in hl.tile(x.size(0)):
        slot[tile] = x[tile]
    for tile in hl.tile(symm.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def peer_sum_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    publish: hl.constexpr,
) -> torch.Tensor:
    """Every rank's ``symm`` summed: stored by the first root with
    ``publish``, else by whatever ran before the launch."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if publish:
            symm[tile] = x[tile]
        else:
            out[tile] = x[tile]
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def unit_row_polls_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    begin: hl.constexpr,
) -> torch.Tensor:
    """The ranks' rows summed per 128 columns, the row indexed by its block-1
    tile or, with ``begin``, by the tile's start."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.size(), block_size=[1, 512]):
        symm[rows, cols] = x[rows, cols]
    for rows, cols in hl.tile(x.size(), block_size=[1, 128]):
        if begin:
            acc = hl.zeros([cols], dtype=torch.float32)
            for peer in peers:
                acc = acc + peer[rows.begin, cols].to(torch.float32)
            out[rows.begin, cols] = acc.to(x.dtype)
        else:
            acc2 = hl.zeros([rows, cols], dtype=torch.float32)
            for peer in peers:
                acc2 = acc2 + peer[rows, cols].to(torch.float32)
            out[rows, cols] = acc2.to(x.dtype)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def wide_row_polls_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
    block: hl.constexpr,
) -> torch.Tensor:
    """The ranks' rows summed in tiles of one row and ``block`` columns, past
    the row's end: the tile's last run of words is masked short."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.size(), block_size=[1, 32]):
        symm[rows, cols] = x[rows, cols]
    for rows, cols in hl.tile(x.size(), block_size=[1, block]):
        acc = hl.zeros([rows, cols], dtype=torch.float32)
        for peer in peers:
            acc = acc + peer[rows, cols].to(torch.float32)
        out[rows, cols] = acc.to(x.dtype)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def gluon_allreduce_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    """``pipelined_allreduce_kernel``'s exchange as a native Gluon kernel."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        symm[tile] = x[tile]
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        out[tile] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def dot_allreduce_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    """The ranks' partial dot tiles summed: each rank pushes its tile from
    the dot's accumulator."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(symm)
    for tile_m, tile_n in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        symm[tile_m, tile_n] = acc.to(symm.dtype)
    for tile_m, tile_n in hl.tile(symm.size()):
        total = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for peer in peers:
            total = total + peer[tile_m, tile_n].to(torch.float32)
        out[tile_m, tile_n] = total.to(out.dtype)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def dot_chain_allreduce_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    w2: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``dot_allreduce_kernel`` with a second dot reading the first's tiles
    from this rank's copy: a gated producer's operand."""
    peers = remote_views(symm, group_name)
    mid = torch.empty([x.size(0), w2.size(1)], dtype=torch.float32, device=x.device)
    out = torch.empty_like(symm)
    for tile_m, tile_n in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        symm[tile_m, tile_n] = acc.to(symm.dtype)
    for tile_m, tile_n in hl.tile([symm.size(0), w2.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(symm.size(1)):
            acc = hl.dot(symm[tile_m, tile_k], w2[tile_k, tile_n], acc=acc)
        mid[tile_m, tile_n] = acc
    for tile_m, tile_n in hl.tile(symm.size()):
        total = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for peer in peers:
            total = total + peer[tile_m, tile_n].to(torch.float32)
        out[tile_m, tile_n] = total.to(out.dtype)
    return mid, out


@helion.kernel(
    autotune_effort="none",
    static_shapes=True,
    backend="gluon",
    index_dtype=torch.int64,
)
def scatter_row_sums_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    count: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    """Each task's rows' sums of squares scattered into the ranks' ``symm``
    (int64 indices): a push of fewer values than the CTA has threads, from a
    reduction of a loaded tile (the Muse layer's W2 sums of squares)."""
    peers = remote_views(symm, group_name)
    out = torch.empty(symm.size(), dtype=torch.float32, device=symm.device)
    for tile_h, tile_t in hl.tile([symm.size(1), x.size(0)], block_size=[1, 1]):
        if tile_t.begin < count[0]:
            row = rows[tile_t.begin, :]
            vals = x[tile_t.begin, :, :].to(torch.float32)
            hl.store(
                symm,
                [row, tile_h.begin],
                torch.sum(vals * vals, dim=-1),
                extra_mask=row >= 0,
            )
    for tile_m, tile_c in hl.tile(symm.size(), block_size=[8, 1]):
        acc = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        for peer in peers:
            acc = acc + peer[tile_m, tile_c]
        out[tile_m, tile_c] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def tagged_credit_in_push_kernel(
    z: torch.Tensor,
    symm: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    group_name: hl.ProcessGroupName,
    rank: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``tagged_ring_exchange_kernel`` with the credit stored in the push's root,
    which the push's keyed counters end."""
    z_peers = remote_views(z, group_name)
    peers = remote_views(symm, group_name)
    out = torch.empty([z.size(0), w.size(1)], dtype=torch.float32, device=z.device)
    total = torch.empty_like(s)
    k = x.size(1)
    for tile_m in hl.tile(x.size(0)):
        rows = x[tile_m, :]
        for z_peer in z_peers:
            z_peer[tile_m, rank * k + hl.arange(k)] = rows
        symm[tile_m] = s[tile_m]
    for tile in hl.tile(s.size(0)):
        acc = hl.zeros([tile], dtype=s.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        total[tile] = acc
    for tile_m, tile_n in hl.tile([z.size(0), w.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(z.size(1)):
            acc = hl.dot(z[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out, total


@helion.kernel(autotune_effort="none", static_shapes=True)
def scatter_mask_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    count: torch.Tensor,
    group_name: hl.ProcessGroupName,
    variant: hl.constexpr,
) -> torch.Tensor:
    """A row scatter (``test_distributed.scatter_exchange_kernel``'s) whose mask
    takes its rows ("") or also its columns ("col-mask")."""
    peers = remote_views(symm, group_name)
    out = torch.empty(symm.size(), dtype=torch.float32, device=symm.device)
    half = symm.size(1) // 2
    for tile_h, tile_t in hl.tile([2, x.size(0)], block_size=[1, 1]):
        if tile_t.begin < count[0]:
            row = rows[tile_t.begin, :]
            cols = tile_h.begin * half + hl.arange(half)
            live = (row >= 0)[:, None]
            if variant == "col-mask":
                live_cols = live & (cols < count[0] + 40)[None, :]
                hl.store(
                    symm, [row, cols], x[tile_t.begin, :, cols], extra_mask=live_cols
                )
            else:
                hl.store(symm, [row, cols], x[tile_t.begin, :, cols], extra_mask=live)
    for tile_m, tile_c in hl.tile(symm.size(), block_size=[8, 32]):
        acc = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        for peer in peers:
            acc = acc + peer[tile_m, tile_c].to(torch.float32)
        out[tile_m, tile_c] = acc
    return out


@helion.kernel(autotune_effort="none", static_shapes=True, wait_deadline_s=2)
def bounded_scalar_poll_kernel(
    symm: torch.Tensor,
    x: torch.Tensor,
    group_name: hl.ProcessGroupName,
) -> torch.Tensor:
    """Peer loads at one element a tile: per-thread spins, no CTA vote."""
    peers = remote_views(symm, group_name)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        symm[tile] = x[tile]
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=x.dtype)
        for peer in peers:
            acc = acc + peer[tile.begin]
        out[tile] = acc
    return out


@skipIfTileIR("TileIR does not support barrier operations")
@pytest.mark.usefixtures("fake_group")
@instantiate_parametrized_tests
class TestInbandCodegen(TestCase):
    @parametrize("world", (2, 4, 8))
    def test_inband_gated_store(self, world: int) -> None:
        """A store masked by a launch-uniform gate travels inband when every peer
        load carries the gate (its push is predicated on it); else peer counters."""
        group = fake_world(world)
        inband = "use inband (epoch words: a gated store)"
        for variant, dtype, expected in (
            ("", torch.float32, inband),
            # Two bf16 lanes a word: the masked polls take the load's mask.
            ("", torch.bfloat16, inband),
            # A gate built with arithmetic (any pointwise op).
            ("sum", torch.float32, inband),
            ("R9", torch.float32, "use peer_counter (R9:"),
            ("tile-mask", torch.float32, "use peer_counter (R1:"),
            ("written", torch.float32, "use peer_counter (R1:"),
        ):
            symm, x = torch.zeros(2, 256, dtype=dtype)
            credit = torch.zeros(256, dtype=dtype)
            gate = torch.ones(1, dtype=torch.int32)
            with (
                self.subTest(variant=variant, dtype=dtype),
                cuda_metadata_trace(),
            ):
                with self.assertLogs(tile_dependency.log, "INFO") as logs:
                    bound = cpu_bind(
                        inband_gated_kernel, (symm, credit, x, gate, group, variant)
                    )
                (line,) = (line for line in logs.output if "peers/symm " in line)
                self.assertIn(f"on peers/symm {expected}", line)
                if variant in ("", "sum"):
                    code = bound.to_triton_code()
                    # The gated pushes (one asm per rank) are predicated on the
                    # gate, the credit's are not.
                    pushes = code.count("st.relaxed.sys.global.")
                    self.assertEqual(code.count("@p st.relaxed.sys.global."), world)
                    self.assertEqual(pushes, 2 * world)

    def test_inband_scatter_keys_rows_alone(self) -> None:
        """A row scatter travels inband when its mask takes only its rows; one
        whose mask also takes its columns keeps peer counters (R10) instead of
        failing in codegen."""
        group = fake_world(4)
        for variant, expected in (("", "use inband"), ("col-mask", "R10:")):
            args = (
                torch.zeros(32, 64, dtype=torch.bfloat16),
                torch.zeros(4, 8, 64, dtype=torch.bfloat16),
                torch.zeros(4, 8, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                group,
                variant,
            )
            with (
                self.subTest(variant=variant),
                cuda_metadata_trace(),
                self.assertLogs(tile_dependency.log, "INFO") as logs,
            ):
                code = cpu_bind(scatter_mask_kernel, args).to_triton_code()
            (line,) = (line for line in logs.output if "peers/symm " in line)
            self.assertIn(expected, line)
            self.assertEqual("_scatter_cover(" in code, variant == "")

    def test_guard_skipped_scatter_records_across_lanes(self) -> None:
        """The guard's skipped tasks of a row scatter record their done words a
        task a lane: one store over the CTA's threads (a worker's skipped tasks
        are its 148 workers apart), predicated on the root's end, no loop over
        the tasks; past a task a thread, a loop over chunks of 148 * 128."""
        group = fake_world(4)
        for tokens, chunked in ((4, False), (10000, True)):
            args = (
                torch.zeros(32, 64, dtype=torch.bfloat16),
                torch.zeros(tokens, 8, 64, dtype=torch.bfloat16),
                torch.zeros(tokens, 8, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                group,
                "",
            )
            with self.subTest(tokens=tokens), cuda_metadata_trace():
                code = cpu_bind(scatter_mask_kernel, args).to_triton_code()
                self.assertNotIn("for tile_dependency_skipped_task ", code)
                first = (
                    "0 + tl.program_id(0) + tl.maximum(tile_dependency_live_tasks - "
                    "tl.program_id(0) + 147, 0) // 148 * 148"
                )
                lanes = "148 * tl.arange(0, 128)"
                if chunked:
                    self.assertIn(
                        f"for tile_dependency_skipped_chunk in range({first}, 20000, "
                        "18944):",
                        code,
                    )
                    self.assertIn(
                        f"tile_dependency_skipped_lanes = "
                        f"tile_dependency_skipped_chunk + {lanes}",
                        code,
                    )
                else:
                    self.assertNotIn("tile_dependency_skipped_chunk", code)
                    self.assertIn(
                        f"tile_dependency_skipped_lanes = {first} + {lanes}", code
                    )
                self.assertEqual(
                    code.count(
                        "4294967295, tl.uint64), (tile_dependency_skipped_lanes < "
                        f"{2 * tokens}).to(tl.int32)]"
                    ),
                    1,
                )

    def test_bounded_wait(self) -> None:
        """``wait_deadline_s`` bounds each poll's CTA vote loop: a clock read on
        its stale trips, a second CTA vote on the deadline and the record
        writer (which traps); the per-thread spins stay as they were, and the
        state grows by the record's address and claim, which the launcher
        binds.  0 emits nothing; a poll outside a CTA vote is refused."""
        world, n = 4, 4096
        group = fake_world(world)
        symm, x = torch.zeros(2, n)
        codes = {}
        for deadline in (0, 2):
            kernel = helion.kernel(
                pipelined_allreduce_kernel.fn,
                autotune_effort="none",
                static_shapes=True,
                wait_deadline_s=deadline,
            )
            with cuda_metadata_trace():
                bound = cpu_bind(kernel, (symm, x, group, "inband", world))
                codes[deadline] = bound.to_triton_code()
        plain, bounded = codes[0], codes[2]
        self.assertNotIn("%globaltimer", plain)
        self.assertNotIn("_wait_record=", plain)
        # The clock, and the writer's 100 ms wait for the record (two reads).
        self.assertEqual(bounded.count("%globaltimer"), 3)
        self.assertEqual(bounded.count("trap;"), 1)
        self.assertEqual(
            bounded.count("bar.red.or.pred"), plain.count("bar.red.or.pred") + 1
        )
        self.assertEqual(bounded.count("SPIN${:uid}:"), plain.count("SPIN${:uid}:"))
        self.assertIn("> 1908).to(tl.int32)", bounded)  # 2 s in 2**20 ns ticks
        words = re.search(r"\(x, (\d+), torch\.uint64, True\)", plain)
        assert words is not None
        self.assertIn(f"(x, {int(words[1]) + 2}, torch.uint64, True)", bounded)
        self.assertIn(f"_wait_record=(0, {words[1]})", bounded)
        site = re.search(
            r"@w mov\.u32 x, (\d+); @w st\.relaxed\.sys\.global\.b32 \[rec\+8\]",
            bounded,
        )
        assert site is not None
        # The writer's result goes out last: it may share t0's register, which
        # the elapsed time reads.
        writer = re.search(r"asm='(\{ \.reg \.pred p, w;[^']*)'", bounded)
        assert writer is not None
        self.assertEqual(writer[1].count("$0"), 1)
        self.assertTrue(writer[1].endswith("DONE${:uid}: mov.u32 $0, $2; }"))
        # The magic goes out by a release store, with no fence: one anywhere in
        # a kernel makes ptxas keep its unused-result atomics (the tile
        # dependency releases) as returning ATOMGs instead of REDGs.
        self.assertNotIn("fence", writer[1])
        self.assertIn("@w st.release.sys.global.b32 [rec], x;", writer[1])
        self.assertRegex(
            helion.runtime.wait_sites[int(site[1])], r"^distributed_kernels\.py:\d+$"
        )
        symm, x = torch.zeros(2, 256)
        with cuda_metadata_trace(), self.assertRaises(helion.exc.BackendUnsupported):
            cpu_bind(bounded_scalar_poll_kernel, (symm, x, group)).to_triton_code()

    def test_inband_gates_differ_by_their_whole_path(self) -> None:
        """Gates are keyed by their host path: a store gated on ``gates[0]``
        whose peer loads take ``gates[1]`` keeps peer counters (R9)."""
        group = fake_world(2)
        symm, x = torch.zeros(2, 256)
        credit = torch.zeros(256)
        gates = [torch.ones(1, dtype=torch.int32) for _ in range(2)]
        with (
            cuda_metadata_trace(),
            self.assertLogs(tile_dependency.log, "INFO") as logs,
        ):
            cpu_bind(inband_two_gates_kernel, (symm, credit, x, gates, group))
        (line,) = (line for line in logs.output if "peers/symm " in line)
        self.assertIn("on peers/symm use peer_counter (R9:", line)

    def test_rank_digest_ignores_other_masks(self) -> None:
        """Ranks agree on the gates of inband pushes, not on the other terms of
        peer loads' or local stores' masks (here built from a rank constant)."""
        group = fake_world(2)
        digests = []
        for variant in ("rank0", "rank1"):
            symm, x = torch.zeros(2, 256)
            credit = torch.zeros(256)
            gate = torch.ones(1, dtype=torch.int32)
            with cuda_metadata_trace():
                code = cpu_bind(
                    inband_gated_kernel, (symm, credit, x, gate, group, variant)
                ).to_triton_code()
            self.assertIn("@p st.relaxed.sys.global.", code)
            digest = re.search(r"_persistent_state_rank_digest='([0-9a-f]{16})'", code)
            assert digest is not None
            digests.append(digest[1])
        self.assertEqual(*digests)

    @skipUnlessCudaBuilt()
    def test_rank_digest_covers_peer_counter_relations(self) -> None:
        """A rank derives its keyed peer counters from its own build: here its
        slot's offset decides which keys a consumer task waits on, while every
        rank's producers arrive on the same keys.  Ranks whose relations differ
        must not agree on the launch state."""
        group = fake_world(2)
        waits, digests = [], []
        for rank in (0, 1):
            symm, x = torch.zeros(512), torch.zeros(256)
            with cuda_metadata_trace():
                code = cpu_bind(
                    rank_slot_gather_kernel, (symm, x, group, rank)
                ).to_triton_code()
            wait = re.search(
                r"tile_dependency_peer_keys \+ 0 \+ tl\.where\(([^,]*)", code
            )
            digest = re.search(r"_persistent_state_rank_digest='([0-9a-f]{16})'", code)
            assert wait is not None and digest is not None
            waits.append(wait[1])
            digests.append(digest[1])
        self.assertNotEqual(*waits)
        self.assertNotEqual(*digests)

    @parametrize("form", ("broadcast", "tile"))
    def test_a_masked_run_fills_no_tile(self, form: str) -> None:
        """A store whose run of lanes codegen masks past the loop's end
        (a run broadcast to the tile's block) writes no whole tile (R1);
        the tile's own indices clip there."""
        group = fake_world(2, inband_broadcast_run_kernel)
        args = (torch.zeros(100), torch.zeros(100), group, form)
        with (
            cuda_metadata_trace(),
            self.assertLogs(tile_dependency.log, "INFO") as logs,
        ):
            cpu_bind(inband_broadcast_run_kernel, args)
        (line,) = [line for line in logs.output if "peers/symm" in line]
        if form == "broadcast":
            self.assertIn("use peer_counter (R1:", line)
        else:
            self.assertIn("use inband", line)

    @parametrize("form", ("plain", "rotated", "transposed", "rotated_load"))
    def test_words_pack_only_lanes_in_order(self, form: str) -> None:
        """A word packs lanes that take consecutive elements of the last
        dimension; a store whose lanes take its tile in another order pushes a
        word an element, and such a peer load polls each lane's word."""
        group = fake_world(2, inband_lanes_kernel)
        symm, x = torch.zeros(2, 64, 64, dtype=torch.bfloat16)
        with cuda_metadata_trace():
            with self.assertLogs(tile_dependency.log, "INFO") as logs:
                bound = cpu_bind(inband_lanes_kernel, (symm, x, group, form))
            code = bound.to_triton_code()
        self.assertIn("on peers/symm use inband", logs.output[0])
        pairs = code.count("st.relaxed.sys.global.v2.u64")
        words = code.count("st.relaxed.sys.global.u64")
        if form in ("rotated", "transposed"):
            self.assertEqual((pairs, words), (0, 2))
        else:
            self.assertEqual((pairs, words), (2, 0))
        if form == "rotated_load":
            # Each lane's element of its word: no poll of whole words.
            self.assertIn("% 2, tl.uint64) * 16", code)

    def test_a_scatter_beside_a_point_of_a_block_size(self) -> None:
        """A row scatter whose other index is one element at ``bs - 1`` keys
        one element of that dimension a task."""
        group = fake_world(4, scatter_beside_point_kernel)
        args = (
            torch.zeros(32, 2, 64, dtype=torch.bfloat16),
            torch.zeros(4, 8, 64, dtype=torch.bfloat16),
            torch.zeros(4, 8, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            group,
        )
        with cuda_metadata_trace():
            with self.assertLogs(tile_dependency.log, "INFO") as logs:
                bound = cpu_bind(scatter_beside_point_kernel, args)
            code = bound.to_triton_code()
        self.assertIn("use inband", logs.output[0])
        self.assertIn("_scatter_cover(", code)

    def test_inband_store_through_another_view(self) -> None:
        """Pushes and polls address words by storage offset, so the store's
        view may differ from the peer loads' in shape and order (R2)."""
        group = fake_world(2)
        # bf16 rows pack two adjacent elements a word: word pairs pushed at
        # (row * 16 + col) // 2, polled at e // 2 and unpacked lane by lane.
        # Column neighbors lie 16 elements apart: one element a word.
        expected = {
            "rows": (
                2,
                "v2.u64 [$1], {$2, $3};",
                (
                    r"tl.broadcast_to\(indices_0\[:, None\] \* 16 "
                    r"\+ inband_lane_\d+\[None, :\] \* 1, \[.*\]\) // 2"
                ),
                r"inband_lane_\d+ \* 1 // 2",
            ),
            "cols": (
                1,
                "u64 [$1], $2;",
                r"indices_0\[:, None\] \* 1 \+ indices_1\[None, :\] \* 16",
                r"indices_2 \* 1",
            ),
        }
        for view, (lanes, push, push_word, poll_word) in expected.items():
            symm, x = torch.zeros(2, 256, dtype=torch.bfloat16)
            with self.subTest(view=view), cuda_metadata_trace():
                with self.assertLogs(tile_dependency.log, "INFO") as logs:
                    bound = cpu_bind(inband_view_kernel, (symm, x, group, view))
                code = bound.to_triton_code()
            (line,) = logs.output
            self.assertIn("on peers/symm2 use inband", line)
            # Each rank's slot holds the 256 elements in words of `lanes`; one
            # push a rank, at the word offset of the store's view.
            self.assertIn(f"tile_dependency_peer_rank * {256 // lanes})", code)
            self.assertEqual(code.count(f"st.relaxed.sys.global.{push}"), 2)
            word = re.search(r"tile_dependency_peer_base_0 \+ \(.*?\) \+ (\w+),", code)
            assert word is not None
            self.assertRegex(code, rf"\n    {word[1]} = {push_word}\n")
            self.assertRegex(
                code,
                r"inband_address_0 = tile_dependency_peer_state \+ \(.*\) "
                rf"\+ {poll_word}\n",
            )
            # The poll unpacks every lane of the words it reads.
            self.assertEqual("tl.cast(inband_word >> 16, tl.uint16)" in code, lanes > 1)

    @parametrize(
        "dtype", (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn)
    )
    def test_inband_lamport_words(self, dtype: torch.dtype) -> None:
        world, n = 4, 4096
        symm, x = torch.zeros(2, n, dtype=dtype)
        group = fake_world(world)
        with cuda_metadata_trace():
            bound = cpu_bind(
                pipelined_allreduce_kernel, (symm, x, group, "inband", world)
            )
            config = bound.config_spec.default_config().config
            # One entry, on epoch words by default: the default config takes
            # the rule picks, which it holds as the key's absence.
            self.assertNotIn("cross_loop_transport", config)
            tagged = bound.to_triton_code(helion.Config(**config))
            # Rows of 32 elements fill 16-byte word pairs at every element size
            # (a device's default may tile narrower: 8 float8 elements fill one
            # word).
            lamport = {**config, "block_sizes": [32, 32]}
            code = bound.to_triton_code(
                helion.Config(**{**lamport, "cross_loop_transport": ["lamport"]})
            )
        self.assertIn("tile_dependency_peer_epoch << 32", tagged)
        self.assertNotIn("fence.acq_rel.gpu", tagged)
        lanes, bits = 8 // dtype.itemsize, 8 * dtype.itemsize
        ones = sum(1 << (bits * i) for i in range(lanes))
        # A word packs 8 bytes of elements and no epoch: three launch slots of
        # half the tagged words each.
        self.assertIn(f"(x, {3 * world * n // lanes + 1}, torch.uint64, True)", code)
        self.assertNotIn("tile_dependency_peer_epoch << 32", code)
        # Pushes are the tagged words' 16-byte stores, one asm per rank, into
        # this launch's slot; no zeroing, fence or atomics on the push side.
        self.assertEqual(code.count("st.relaxed.sys.global.v2.u64"), world)
        self.assertIn("tile_dependency_peer_epoch % 3", code)
        self.assertNotIn("tl.atomic_", code)
        self.assertNotIn("fence.acq_rel", code)
        # The poll re-arms what it read in the previous launch's slot.
        self.assertIn("tl.where(tile_dependency_peer_epoch % 3 == 0, 2, -1)", code)
        self.assertEqual(code.count("& 0)"), world)  # one poll a rank
        # Lanes encode x ^ key (the key's own NaN as key ^ sign) and decode by
        # xor with the key; polls wait while a lane is zero.
        key = tile_dependency.LAMPORT_KEYS[dtype]
        k = f"tl.full([], {key}, tl.uint{bits})"
        spare = f"tl.full([], {key ^ 1 << bits - 1}, tl.uint{bits})"
        self.assertIn(f" == {k}, {spare}, ", code)
        self.assertIn(f"tl.uint{bits}) ^ {k}, ", code)
        self.assertIn(f"sub.u64 t, $0, 0x{ones:016x};", code)
        # (The unparsed code drops the redundant parentheses around the mask.)
        self.assertIn(f">> {bits - 1} & {ones} != 0", code)
        self.assertNotIn("setp.ne.b32 p, hi", code)

    @parametrize("dtype", (torch.bfloat16, torch.float32))
    def test_inband_lamport_masked_polls(self, dtype: torch.dtype) -> None:
        """A tile past the end masks its polls: a masked lane reads every lane
        as the key (a Lamport word just written with zeros), so it neither
        waits nor decodes to garbage."""
        world, n = 4, 4000
        symm, x = torch.zeros(2, n, dtype=dtype)
        group = fake_world(world)
        with cuda_metadata_trace():
            bound = cpu_bind(
                pipelined_allreduce_kernel, (symm, x, group, "inband", world)
            )
            config = bound.config_spec.default_config().config
            # Stores in 16-element tiles, which fill whole words; polls in
            # 1024-element tiles, the fourth of which holds the last 928 elements.
            code = bound.to_triton_code(
                helion.Config(
                    **{
                        **config,
                        "block_sizes": [16, 1024],
                        "cross_loop_transport": ["lamport"],
                    }
                )
            )
        self.assertNotIn("tile_dependency_peer_epoch << 32", code)
        bits = 8 * dtype.itemsize
        words = sum(
            tile_dependency.LAMPORT_KEYS[dtype] << (bits * i) for i in range(64 // bits)
        )
        zeros = words - (1 << 64) if words >> 63 else words
        self.assertIn(f", {zeros}, volatile=True)", code)
        # The tiles' runs, 1024 and the last 928 elements, are whole words: a
        # thread polls and unpacks whole words (no lane polls the word of its
        # element and shifts it out).
        self.assertNotIn(">> tl.cast(inband_offset", code)
        self.assertIn("tl.join(", code)

    @parametrize("transport", ("tagged", "lamport"))
    def test_polls_of_a_tile_past_the_row_take_whole_words(
        self, transport: str
    ) -> None:
        """A tile of one row and 128 columns over rows of 96 bf16 elements:
        each run of the row (96 elements) is whole words, the mask holding
        whole words too, so a thread polls whole words, masked past the row."""
        group = fake_world(4)
        symm, x = torch.zeros(2, 4, 96, dtype=torch.bfloat16)
        with cuda_metadata_trace():
            bound = cpu_bind(wide_row_polls_kernel, (symm, x, group, 128))
            config = bound.config_spec.default_config().config
            code = bound.to_triton_code(
                helion.Config(**{**config, "cross_loop_transport": [transport]})
            )
        self.assertNotIn(">> tl.cast(inband_offset", code)
        self.assertIn("tl.join(", code)
        self.assertIn("inband_mask", code)

    def test_inband_lamport_needs_full_polls(self) -> None:
        world, n = 4, 4096
        # Separate allocations: a peer view starts at its symmetric allocation.
        symm, b, c, x = (torch.zeros(n) for _ in range(4))
        rows = torch.arange(n).flip(0)
        group = fake_world(world)
        with cuda_metadata_trace():
            with self.assertLogs(tile_dependency.log, "INFO") as logs:
                bound = cpu_bind(
                    inband_partial_polls_kernel, (symm, b, c, rows, x, group)
                )
            config = bound.config_spec.default_config().config
            code = bound.to_triton_code(
                helion.Config(
                    **{
                        **config,
                        "cross_loop_transport": ["lamport", "tagged", "tagged"],
                    }
                )
            )
        # Only rank 0's b is read, and c at rows only known at run time, so a
        # word a rank never reads would never be re-armed: only symm is a
        # candidate, and b and c keep their epochs.
        lines = sorted(logs.output)
        self.assertEqual(len(lines), 3)
        never = "use inband (epoch words: a rank may not poll every word)"
        self.assertIn(f"on b/b_peers {never}", lines[0])
        self.assertIn(f"on c/c_peers {never}", lines[1])
        self.assertIn("on peers/symm use inband (Lamport candidate)", lines[2])
        # symm travels as Lamport words (2 fp32 a word, three slots).
        words = 3 * world * n // 2 + 2 * (2 * world * n) + 1
        self.assertIn(f"(x, {words}, torch.uint64, True)", code)
        self.assertIn("tile_dependency_peer_epoch << 32", code)
        self.assertIn("tile_dependency_peer_epoch % 3", code)

    def test_transport_per_allocation(self) -> None:
        """``cross_loop_transport`` holds a value per allocation, from that
        allocation's choices: "counter" moves one mailbox to keyed peer
        counters, and a set the rules refuse together refuses the config (a
        search's config takes the refused entries' rule picks)."""
        world, n = 4, 4096
        symm, b, c, x = (torch.zeros(n) for _ in range(4))
        rows = torch.arange(n).flip(0)
        group = fake_world(world)
        with cuda_metadata_trace():
            bound = cpu_bind(inband_partial_polls_kernel, (symm, b, c, rows, x, group))
            spec = bound.config_spec
            config = spec.default_config().config
            # Entries in allocation order; only symm is a Lamport candidate.
            self.assertEqual(
                [(e.name, e.choices) for e in spec.cross_loop_transport_entries],
                [
                    ("peers/symm", ("tagged", "lamport", "counter")),
                    ("b/b_peers", ("tagged", "counter")),
                    ("c/c_peers", ("tagged", "counter")),
                ],
            )
            self.assertEqual(spec.cross_loop_transport.cardinality(), 12)
            # The default config takes the rule picks as the key's absence;
            # spelled out, they stay (and make the same kernel).
            self.assertNotIn("cross_loop_transport", config)
            tagged = bound.to_triton_code(helion.Config(**config))
            explicit = {**config, "cross_loop_transport": ["tagged"] * 3}
            spec.normalize(explicit)
            self.assertEqual(explicit["cross_loop_transport"], ["tagged"] * 3)
            self.assertEqual(bound.to_triton_code(helion.Config(**explicit)), tagged)
            counter = bound.to_triton_code(
                helion.Config(
                    **{
                        **config,
                        "cross_loop_transport": ["tagged", "tagged", "counter"],
                    }
                )
            )
            for values, message in (
                (["tagged"], "one value per entry"),
                (
                    ["tagged", "lamport", "tagged"],
                    r"\[1\]='lamport' \(b/b_peers\): not among its choices",
                ),
                # b alone polls rank 0 only (R4).
                (
                    ["counter", "tagged", "counter"],
                    (
                        r"\[0\]='counter' \(peers/symm\), cross_loop_transport\[2\]="
                        r"'counter' \(c/c_peers\): .* \(R4\)"
                    ),
                ),
            ):
                with self.assertRaisesRegex(helion.exc.InvalidConfig, message):
                    spec.normalize({**config, "cross_loop_transport": values})
            fixed = {**config, "cross_loop_transport": ["counter", "tagged", "counter"]}
            spec.normalize(fixed, _fix_invalid=True)
            self.assertEqual(fixed["cross_loop_transport"], ["tagged"] * 3)
        # c on counters: plain peer loads after a whole-root edge, and the
        # other mailboxes' pushes alone.
        self.assertNotIn("_wait_at_least(", tagged)
        self.assertIn("_wait_at_least(", counter)
        self.assertIn("tl.load(c_peers_item_0 + ", counter)
        self.assertEqual(tagged.count("st.relaxed.sys.global.v2.u64"), 3 * world)
        self.assertEqual(counter.count("st.relaxed.sys.global.v2.u64"), 2 * world)

    def test_inband_lamport_rows_fill_words(self) -> None:
        """A Lamport word holds 8 bytes of a tile row: rows of one fp32
        element under every config make no candidate (the search proposes
        none, and a request refuses the config), and a config whose tuned rows
        fill no word refuses."""
        world = 4
        group = fake_world(world)
        symm, x = torch.zeros(2, 64)
        with cuda_metadata_trace():
            with self.assertLogs(tile_dependency.log, "INFO") as logs:
                bound = cpu_bind(inband_unit_tiles_kernel, (symm, x, group))
            config = bound.config_spec.default_config().config
            self.assertNotIn("cross_loop_transport", config)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                r"cross_loop_transport\[0\]='lamport' \(peers/symm\): not among "
                "its choices",
            ):
                bound.to_triton_code(
                    helion.Config(**{**config, "cross_loop_transport": ["lamport"]})
                )
            symm, x = torch.zeros(2, 4096)
            bound = cpu_bind(
                pipelined_allreduce_kernel, (symm, x, group, "inband", world)
            )
            config = bound.config_spec.default_config().config
            lamport = {**config, "cross_loop_transport": ["lamport"]}
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                r"cross_loop_transport\[0\]='lamport': symm's tiles' rows "
                "of 1 elements do not fill 8-byte words",
            ):
                bound.to_triton_code(
                    helion.Config(**{**lamport, "block_sizes": [1, 1024]})
                )
            code = bound.to_triton_code(
                helion.Config(**{**lamport, "block_sizes": [2, 1024]})
            )
        (line,) = [line for line in logs.output if "on peers/symm" in line]
        self.assertIn(
            "use inband (epoch words: its tiles' rows fill no 8-byte word under "
            "any config)",
            line,
        )
        self.assertIn("tile_dependency_peer_epoch % 3", code)

    def test_unit_tile_on_a_size_one_dim_polls_like_a_scalar_index(self) -> None:
        """A block-1 tile on a size-1 dim broadcasts nothing: its polls take
        whole words, one asm for every rank and one CTA vote, as the tile's
        start does (not a spin per element)."""
        group = fake_world(4)
        symm, x = torch.zeros(2, 1, 4096, dtype=torch.bfloat16)
        for begin in (False, True):
            with self.subTest(begin=begin), cuda_metadata_trace():
                bound = cpu_bind(unit_row_polls_kernel, (symm, x, group, begin))
                config = bound.config_spec.default_config().config
                code = bound.to_triton_code(
                    helion.Config(**{**config, "cross_loop_transport": ["lamport"]})
                )
            self.assertEqual(code.count("bar.red.or.pred"), 1)
            self.assertEqual(code.count("SPIN${:uid}:"), 1)
            self.assertNotIn(">> tl.cast(inband_offset", code)

    @unittest.skipUnless(gluon_api_available(), "the gluon ring needs Triton >= 3.8")
    def test_tagged_credit_in_a_keyed_root(self) -> None:
        """The credit's polls give the mirrors their parity credit (T5) even
        when the credit is stored in a root keyed counters end."""
        world, m, k, n = 4, 128, 64, 128
        group = fake_world(world)
        z = torch.zeros(m, world * k, dtype=torch.bfloat16)
        symm, s = torch.zeros(2, m)
        x = torch.ones(m, k, dtype=torch.bfloat16)
        w = torch.ones(world * k, n, dtype=torch.bfloat16)
        with (
            gluon_cpu_codegen(),
            self.assertLogs(tile_dependency.log, "INFO") as logs,
        ):
            cpu_bind(tagged_credit_in_push_kernel, (z, symm, x, w, s, group, 0))
        (line,) = [line for line in logs.output if "on z/z_peers" in line]
        self.assertTrue(line.endswith("; tagged candidate"), line)

    @unittest.skipUnless(gluon_api_available(), "native gluon kernels: Triton >= 3.8")
    def test_a_relayout_keeps_its_root_outlined(self) -> None:
        """A push's register relayout (``line_operands``) is no ring or TMEM
        site: its root stays in its noinline helper on sm_100."""
        group = fake_world(4)
        symm, x = torch.zeros(2, 4096, dtype=torch.bfloat16)
        with gluon_cpu_codegen(), cuda_metadata_trace():
            code = cpu_bind(gluon_allreduce_kernel, (symm, x, group)).to_triton_code()
        root = code[code.index("def tile_dependency_root_0(") :]
        root = root[: root.index("\ndef ")]
        self.assertIn("= _helion_gluon.line_operands(", root)
        self.assertIn("st.relaxed.sys.global", root)

    @unittest.skipUnless(gluon_api_available(), "native gluon kernels: Triton >= 3.8")
    def test_a_push_from_registers_writes_whole_lines(self) -> None:
        """A push's value arrives in its producer's layout (the dot
        accumulator's here, which spreads a warp over rows): a warp store
        would write a 16-byte piece of each of many rows.  The push packs its
        words from the registers its local store writes (one conversion
        serves both), and within each warp its lanes take whole lines along
        the rows (8 lanes of 16-byte pairs, 128 bytes), as the polls' loads
        take theirs (32 lanes of 8-byte words along a row); checked on the
        TTGIR compiled on the CPU for sm_100."""
        world, m, k, n = 4, 128, 64, 64
        group = fake_world(world)
        symm = torch.zeros(m, n, dtype=torch.bfloat16)
        x = torch.zeros(m, k, dtype=torch.bfloat16)
        w = torch.zeros(k, n, dtype=torch.bfloat16)
        with gluon_cpu_codegen(), cuda_metadata_trace():
            bound = cpu_bind(dot_allreduce_kernel, (symm, x, w, group))
            config = {
                **bound.config_spec.default_config().config,
                "block_sizes": [64, 64, 64, 16, 64],
                "num_warps": 4,
            }
            code = bound.to_triton_code(helion.Config(**config))
        self.assertEqual(code.count("= _helion_gluon.line_operands("), 1)
        self.assertIn(", LINE=8)", code)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(f"{__name__}.remote_views", lambda t, _: (t,) * world),
        ):
            ttgir, _ = compile_ttgir(
                code, (symm, x, w, group), pathlib.Path(directory) / "kernel.py"
            )
        layouts = dict(re.findall(r"^(#\w+) = (.*)$", ttgir, re.MULTILINE))

        def lanes(line: str) -> str:
            (layout,) = set(re.findall(r"tensor<[0-9x]+x[^,]*, (#\w+)>", line))
            return layouts[layout]

        lines = ttgir.splitlines()
        pushes = [line for line in lines if "st.relaxed.sys.global.v2.u64" in line]
        self.assertEqual(len(pushes), world)
        for push in pushes:
            self.assertIn("lane = [[0, 1], [0, 2], [0, 4]", lanes(push))
        converts = [line for line in lines if "ttg.convert_layout" in line]
        self.assertEqual(sum("tensor<64x64xbf16" in line for line in converts), 1)
        polls = [line for line in lines if "tt.load" in line and "isVolatile" in line]
        self.assertTrue(polls)
        for poll in polls:
            self.assertIn("threadsPerWarp = [1, 32], warpsPerCTA = [4, 1]", lanes(poll))

    @unittest.skipUnless(gluon_api_available(), "native gluon kernels: Triton >= 3.8")
    def test_a_small_push_takes_its_value_layout(self) -> None:
        """A push of fewer values than the CTA has threads (32 row sums, their
        rows cast to int64 indices) from a reduction, whose layout the value
        keeps: the local store's pointer takes that layout, and so does the
        push's copy of it (``store_layout``'s), which nothing else consumes;
        without one, the Gluon frontend fails to resolve its layout.  Checked
        on the TTGIR compiled on the CPU for sm_100."""
        world = 4
        group = fake_world(world)
        args = (
            torch.zeros(64, 2),
            torch.zeros(4, 32, 128, dtype=torch.bfloat16),
            torch.zeros(4, 32, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            group,
        )
        with gluon_cpu_codegen(), cuda_metadata_trace():
            code = cpu_bind(scatter_row_sums_kernel, args).to_triton_code()
        self.assertEqual(code.count("= _helion_gluon.store_layout(symm + "), 1)
        self.assertEqual(code.count("@p st.relaxed.sys.global.u64 [$1], $2; }"), world)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(f"{__name__}.remote_views", lambda t, _: (t,) * world),
        ):
            compile_ttgir(code, args, pathlib.Path(directory) / "kernel.py")

    @unittest.skipUnless(gluon_api_available(), "native gluon kernels: Triton >= 3.8")
    def test_keyed_releases_post_to_a_publisher(self) -> None:
        """A ring kernel's body posts each task's keyed peer release (the
        counter word) after its drain and CTA barrier, and its end word right
        after the last (ahead of the next root); a one-warp publisher partition
        issues them, one system fence a batch (none for the end word's alone).
        The CTA never grows: the publisher takes its padding warp (beside the
        1-warp producer), else the gated producer's second warp (producers
        holding tensors, as Muse's: forced here), else none and the kernel
        regenerates with its releases inline (``RingFallback`` "releases"), as
        without a ring.  Checked on the TTGIR compiled on the CPU."""
        from helion._compiler.triton import gluon_ring

        world, m, k, n = 4, 1024, 64, 128
        group = fake_world(world)
        symm = torch.zeros(m, n, dtype=torch.bfloat16)
        x = torch.zeros(m, k, dtype=torch.bfloat16)
        w = torch.zeros(k, n, dtype=torch.bfloat16)
        w2 = torch.zeros(n, n, dtype=torch.bfloat16)
        ring = {
            "indexing": "tensor_descriptor",
            "num_warps": 4,
            "num_stages": 2,
            "cross_loop_transport": ["counter"],
        }

        def workers(code: str) -> list[int]:
            found = re.search(
                r"gl\.warp_specialize\(.*\], \[([\d, ]+)\], \[[\d, ]+\]\)", code
            )
            assert found is not None
            return [int(w) for w in found[1].split(", ")]

        def cta_warps(code: str) -> int:
            return 4 + 4 * -(-sum(workers(code)) // 4)

        def ttgir_warps(code: str, args: tuple[object, ...]) -> list[str]:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch(f"{__name__}.remote_views", lambda t, _: (t,) * world),
            ):
                ttgir, _ = compile_ttgir(code, args, pathlib.Path(directory) / "k.py")
            heads = [p[: p.index("{")] for p in ttgir.split("partition")[1:]]
            fenced = [
                p for p in ttgir.split("partition")[1:] if "fence.acq_rel.sys" in p
            ]
            self.assertEqual(len(fenced), 1)
            self.assertIn("num_warps(1)", fenced[0][: fenced[0].index("{")])
            self.assertRegex(
                fenced[0],
                r"scf\.if %\w+ \{\n *%\w+ = tt\.elementwise_inline_asm \"fence",
            )
            return sorted(re.findall(r"num_warps\((\d)\)", "".join(heads)))

        args = (symm, x, w, group)
        with gluon_cpu_codegen(), cuda_metadata_trace():
            bound = cpu_bind(dot_allreduce_kernel, args)
            spec = bound.config_spec
            config = {
                **spec.default_config().config,
                "block_sizes": [64, 64, 64, 64, 64],
                **ring,
            }
            # (Without a ring the body releases inline.)
            inline = bound.to_triton_code(helion.Config(**{**config, "num_stages": 1}))
            code = bound.to_triton_code(helion.Config(**config))
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "2 workers"):
                bound.to_triton_code(helion.Config(**config, worker_registers=[48]))
            # No free warp: the ring stays, its releases inline.
            with patch.object(
                gluon_ring,
                "_publisher_warp",
                side_effect=RingFallback("no free warp (forced)", "releases"),
            ):
                full = bound.to_triton_code(helion.Config(**config))
        keyed = "_add_on_every_rank(tile_dependency_peer_keys_ptrs, "
        self.assertEqual(inline.count(keyed), 1)
        self.assertNotIn("_publisher(", inline)
        self.assertNotIn(keyed, code)
        self.assertEqual(full.count(keyed), 1)
        self.assertNotIn("_publisher(", full)
        self.assertNotIn("release_post(", full)
        self.assertIn("_helion_ring.ring_put(", full)
        body = code[code.index("_body(") : code.index("_publisher(")]
        posts = re.findall(
            r"_helion_ring\.release_post\(.*, tl\.cast\((.*), tl\.uint64\)\)", body
        )
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[-1], str(1 << 62))
        self.assertLess(
            body.index(str(1 << 62)),
            body.index("tile_dependency_root_1_scheduled_task("),
        )
        drain = body.index(
            "tl.debug_barrier()", body.index("cp.async.bulk.wait_group 0")
        )
        self.assertLess(drain, body.index("release_post("))
        self.assertIn(
            "_helion_ring.publish_releases(tile_dependency_peer_keys_ptrs, ", code
        )
        self.assertEqual((workers(full), workers(code)), ([1], [1, 1]))
        self.assertEqual(cta_warps(code), cta_warps(full))
        self.assertEqual(ttgir_warps(code, args), ["1", "1"])
        # Producers of 2 warps fill a warpgroup: the gated one gives a warp.
        args = (symm, x, w, w2, group)
        with (
            gluon_cpu_codegen(),
            cuda_metadata_trace(),
            patch.object(gluon_ring, "_computes_tensors", lambda body: True),
        ):
            bound = cpu_bind(dot_chain_allreduce_kernel, args)
            config = {
                **bound.config_spec.default_config().config,
                "block_sizes": [64] * 8,
                **ring,
            }
            code = bound.to_triton_code(helion.Config(**config))
            self.assertEqual(workers(code), [2, 1, 1])
            self.assertEqual(cta_warps(code), 8)
            self.assertEqual(ttgir_warps(code, args), ["1", "1", "2"])
            # Profiled (megakernel_timeline_steps): each post stamps the task's
            # released word; the partitions compile.
            profiled = helion.kernel(
                dot_chain_allreduce_kernel.fn,
                autotune_effort="none",
                static_shapes=True,
                backend="gluon",
                megakernel_timeline=os.path.join(os.getcwd(), "unused"),
                megakernel_timeline_steps=2,
            )
            stamped = cpu_bind(profiled, args).to_triton_code(helion.Config(**config))
            self.assertIn("stamp_dot(", stamped)
            released = (
                f"tile_dependency_timeline_task + {PART_NAMES.index('released')})"
            )
            body = stamped[stamped.index("_body(") : stamped.index("_publisher(")]
            posts = re.findall(
                r"= _helion_ring\.release_post\(.*\n(?: *#.*\n)*(.*)", body
            )
            self.assertEqual(len(posts), 2)
            self.assertIn(released, posts[0])
            self.assertNotIn(released, posts[1])  # (the end word's)
            self.assertEqual(ttgir_warps(stamped, args), ["1", "1", "2"])
        # Else none (the releases go inline): a gated producer polling tagged
        # words, or none.
        whole = [(2, False), (2, False), (4, True)]
        roles = ["producer0", "producer1", "mma"]
        with self.assertRaisesRegex(RingFallback, "polling tagged"):
            gluon_ring._publisher_warp(whole, roles, [False, True, False])
        with self.assertRaisesRegex(RingFallback, "no gated producer"):
            gluon_ring._publisher_warp(
                whole, ["producer0", "mma", "claimer"], [False] * 3
            )

    def test_done_barrier_needs_full_polls(self) -> None:
        """Every rank's launch ends root 1, through the barrier into root 2, so
        no root needs the done barrier, but only if root 3 surely polls every
        word of m and root 2 reads no keyed peer data (which may arrive after
        root 2's pushes)."""
        group = fake_world(2)
        symm, x = torch.zeros(2, 256, dtype=torch.float64)  # R2 keys symm
        m = torch.zeros(16, 16)
        rows = torch.arange(16).flip(0)
        for polls in ("full", "partial", "diagonal", "keyed"):
            with self.subTest(polls=polls), cuda_metadata_trace():
                with self.assertLogs(tile_dependency.log, "INFO") as logs:
                    bound = cpu_bind(
                        keyed_then_inband_kernel, (symm, m, x, rows, group, polls)
                    )
                code = bound.to_triton_code()
                self.assertIn("on flat/m_peers use inband", logs.output[-1])
                self.assertEqual("_wait_at_least" in code, polls != "full")

    def test_guard_skipped_peer_arrivals_of_tiles_owning_their_keys(self) -> None:
        """A guard-skipped tile whose tasks own their keyed peer counters
        arrives in one vector add a worker on its share of the skipped keys,
        with each key's whole count; keys every tile arrives on alike keep the
        add on every rank a skipped task."""
        group = fake_world(4)
        symm, x = torch.zeros(2, 8, 256)
        live = torch.tensor([3], dtype=torch.int32)
        codes = {}
        for by_column in (False, True):
            with cuda_metadata_trace():
                bound = cpu_bind(
                    guarded_slot_sum_kernel, (symm, x, live, group, by_column)
                )
                codes[by_column] = bound.to_triton_code()
        # 8 slots of 4 column tiles: slot s owns keys [4 s, 4 s + 4), one
        # arrival each; 148 workers take one key each.
        code = codes[False]
        self.assertNotIn("tile_dependency_skipped_task ", code)
        self.assertIn(
            "tile_dependency_skipped_keys = 4 * (tl.minimum(tile_dependency_live_tasks"
            ", 32) // 4) + tl.program_id(0) + 148 * tl.arange(0, 1)",
            code,
        )
        self.assertIn(
            "_add_keys_on_every_rank(tile_dependency_peer_keys_ptrs, 0 + "
            "tile_dependency_skipped_keys * 16, 1, tile_dependency_skipped_keys < 32, "
            "4, 4)",
            code,
        )
        # A column tile's key takes a task of every slot.
        code = codes[True]
        self.assertNotIn("_add_keys_on_every_rank", code)
        self.assertIn("for tile_dependency_skipped_task in range(", code)

    def test_remote_read_without_producer_warns(self) -> None:
        """A peer load of an allocation no root of the kernel stores has no
        cross-rank order: it warns once per root, naming the root and the load,
        unless an earlier root of the kernel publishes the data."""
        group = fake_world(4, peer_sum_kernel)
        symm, x = torch.zeros(2, 256)
        for publish in (True, False):
            with (
                self.subTest(publish=publish),
                cuda_metadata_trace(),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
            ):
                cpu_bind(peer_sum_kernel, (symm, x, group, publish))
            warnings = stderr.getvalue().count("WARNING[RemoteReadWithoutProducer]")
            self.assertEqual(warnings, 0 if publish else 1)
        self.assertRegex(
            stderr.getvalue(),
            r"root 1 \[lines:\d+-\d+\] reads another rank's copy of an allocation "
            r"that no root of this kernel stores \(peers loaded at line \d+: "
            r"acc = acc \+ peer\[tile\]\)",
        )

    def test_process_group_name_class_annotation(self) -> None:
        """An ``hl.ProcessGroupName`` annotation that is the class (a kernel
        without ``from __future__ import annotations``) declares the group as
        the string form does: the kernel is distributed and keeps its
        cross-rank edge."""
        group = fake_world(4)
        fn = peer_sum_kernel.fn
        plain = types.FunctionType(
            fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
        )
        plain.__annotations__ = {
            **fn.__annotations__,
            "group_name": hl.ProcessGroupName,
        }
        kernel = helion.kernel(plain, autotune_effort="none", static_shapes=True)
        symm, x = torch.zeros(2, 256)
        with cuda_metadata_trace():
            bound = cpu_bind(kernel, (symm, x, group, True))
        self.assertEqual(bound.env.process_group_name, group)
        graph = bound.host_function.device_ir.tile_dependency_graph
        self.assertTrue(graph is not None and graph.crosses_ranks())
