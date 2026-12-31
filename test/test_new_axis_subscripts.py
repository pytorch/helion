"""What the analyses and lowerings do with a load or a store whose subscript
holds ``None``.

A ``None`` takes a position of the subscript and no dim of the tensor, so
behind it positions and dims differ: ``out[None, tile_m, tile_n]`` indexes
dim 0 of ``out`` with ``tile_m``.  One mapping (``utils.dim_subscripts``)
gives each subscript the dim it indexes.  The cross-root accesses
(``TileAccess``) and the memory-op facts the seeds and heuristics read
(``MemoryOpFact``) are built from it, and so are the CuTe lowerings and
search-space facts that walked a subscript beside the tensor's dims: a
kernel with new axes in its subscripts has the dependencies, the facts,
the default config and the seeds of the same kernel without them.  A
cross-root transport that packs the axes of a value (the in-band and the
tagged pushes, a cluster's slab) declines an allocation accessed through a
new axis, and counters order it.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compat import GLUON_REQUIREMENT
from helion._compat import gluon_api_available
from helion._compiler.cute.transposed_stores import batched_layout_stores
from helion._compiler.cute.transposed_stores import transposed_stores
from helion._compiler.indexing_strategy import subscript_value_dims
from helion._compiler.indexing_strategy import value_dim_positions
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.distributed_kernels import fake_group as fake_group
from helion._testing.distributed_kernels import remote_views
from helion._testing.distributed_kernels import scatter_after_local_kernel
from helion._testing.distributed_kernels import tagged_ring_exchange_kernel
from helion._testing.new_axis_kernels import indices
from helion._testing.new_axis_kernels import indices_new_axes
from helion._testing.new_axis_kernels import mask_row_counts
from helion._testing.new_axis_kernels import mask_row_counts_new_axis
from helion._testing.new_axis_kernels import tiles
from helion._testing.new_axis_kernels import tiles_new_axes
from helion._testing.predicated_load_kernels import gathered_or_fill
from helion._testing.predicated_load_kernels import gathered_or_fill_ahead_of_a_new_axis
from helion._testing.triton_codegen import GLUON_RING_CONFIG
from helion._testing.triton_codegen import gluon_cpu_codegen
import helion.language as hl
from helion.language import memory_ops

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.tile_dependency import TileAccess
    from helion.autotuner.config_spec import ConfigSpec
    from helion.autotuner.config_spec import MemoryOpFact

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("inspects compiler analyses; ref mode has none"),
]


def _right_half(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty(m, n // 2, dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tmp[tile_m, tile_n] = x[tile_m, tile_n] * 2
    for tile_m, tile_h in hl.tile([m, n // 2]):
        out[tile_m, tile_h] = tmp[tile_m, tile_h.index + n // 2] + 1
    return out


def _right_half_store_new_axis(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty(m, n // 2, dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tmp[None, tile_m, tile_n] = x[tile_m, tile_n][None, :, :] * 2
    for tile_m, tile_h in hl.tile([m, n // 2]):
        out[tile_m, tile_h] = tmp[tile_m, tile_h.index + n // 2] + 1
    return out


def _left_half_load_new_axis(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty(m, n // 2, dtype=x.dtype, device=x.device)
    for tile_m, tile_h in hl.tile([m, n // 2]):
        tmp[tile_m, tile_h.index + n // 2] = x[tile_m, tile_h] * 2
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = tmp[None, tile_m, tile_n].sum(0) + 1
    return out


@pytest.mark.parametrize(
    "fn", [_right_half, _right_half_store_new_axis, _left_half_load_new_axis]
)
def test_a_new_axis_keeps_the_dependency_between_root_loops(
    fn: Callable[..., torch.Tensor],
) -> None:
    """The second root loop reads columns the first one wrote: without an
    ``hl.barrier()`` that is a loop dependency.  With the row tile taken for
    the tile of ``tmp``'s columns, 64 rows of a 64 x 256 ``tmp`` stood for
    its columns [0, 64): the accesses behind a ``None`` met no access of the
    other loop's columns [128, 256), and both loops ran in one launch."""
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    with pytest.raises(exc.LoopDependencyError, match="'tmp' was written"):
        cpu_bind(kernel, (torch.empty(64, 256),))


def _doubled_then_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_b, tile_m, tile_n in hl.tile(x.shape):
        tmp[tile_b, tile_m, tile_n] = x[tile_b, tile_m, tile_n] * 2
    hl.barrier()
    for tile_b, tile_m, tile_n in hl.tile(x.shape):
        out[tile_b, tile_m, tile_n] = tmp[tile_b, tile_m, tile_n] + bias[tile_n]
    return out


def _doubled_then_bias_new_axes(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_b, tile_m, tile_n in hl.tile(x.shape):
        # A new axis first.
        tmp[None, tile_b, tile_m, tile_n] = x[None, tile_b, tile_m, tile_n] * 2
    hl.barrier()
    for tile_b, tile_m, tile_n in hl.tile(x.shape):
        # Two new axes, one in the middle and one last; four around one tile.
        out[tile_b, None, tile_m, tile_n, None] = (
            tmp[tile_b, None, tile_m, tile_n, None]
            + bias[None, None, None, tile_n, None]
        )
    return out


def _dims(access: TileAccess) -> tuple[object, ...]:
    """What ``access`` indexes along each dim of its tensor: its span, and the
    dims that a datum or a scalar indexes (``memory_op_spans`` /
    ``memory_op_lanes``); not the axes of its value, which new axes move."""
    return (
        access.kind,
        access.tensor_name,
        access.spans,
        access.data_dims,
        access.point_dims,
    )


@skipUnlessBackends(["triton"])
def test_accesses_under_new_axes_name_the_dims_they_index() -> None:
    """Every access of the kernel with new axes in its subscripts is the
    access of the kernel without them: each tile on the dim it indexes."""
    args = (torch.empty(4, 16, 64), torch.empty(64))
    accesses, lanes = [], []
    for fn in (_doubled_then_bias, _doubled_then_bias_new_axes):
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=True, autotune_effort="none"), args
        )
        graph = bound.host_function.device_ir.tile_dependency_graph
        assert graph is not None
        accesses.append([_dims(access) for access in graph.accesses])
        lanes.append([access.lane_axes for access in graph.accesses])
    plain, new_axes = accesses
    assert new_axes == plain
    batch, rows, columns = range(3)
    kind, name, spans, data_dims, point_dims = plain[1]
    assert (kind, name, data_dims, point_dims) == (
        "store",
        "tmp",
        frozenset(),
        frozenset(),
    )
    assert [
        span is not None and span.is_tile(axis)
        for span, axis in zip(spans, (batch, rows, columns), strict=True)
    ] == [True] * 3
    # Each dim's lanes run along its own axis of the value, which the new axes
    # move: ``tmp[tile_b, None, tile_m, tile_n, None]`` (the load of tmp).
    assert lanes[0][2] == (-3, -2, -1)
    assert lanes[1][2] == (-5, -3, -2)


@helion.kernel(autotune_effort="none", static_shapes=True)
def _scatter_under_a_new_axis(
    symm: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    count: torch.Tensor,
    group_name: hl.ProcessGroupName,
    trailing: hl.constexpr,
) -> torch.Tensor:
    """``scatter_after_local_kernel`` with a new axis ahead of its scatter's
    subscripts, and (``trailing``) one behind them as well."""
    peers = remote_views(symm, group_name)
    scaled = torch.empty_like(x)
    out = torch.empty(symm.size(), dtype=torch.float32, device=symm.device)
    half = symm.size(1) // 2
    for tile_t in hl.tile(x.size(0), block_size=1):
        scaled[tile_t, :, :] = x[tile_t, :, :] * 2
    for tile_h, tile_t in hl.tile([2, x.size(0)], block_size=[1, 1]):
        if tile_t.begin < count[0]:
            row = rows[tile_t.begin, :]
            cols = tile_h.begin * half + hl.arange(half)
            if trailing:
                hl.store(
                    symm,
                    [None, row, cols, None],
                    scaled[tile_t.begin, :, cols][None, :, :, None],
                    extra_mask=(row >= 0)[None, :, None, None],
                )
            else:
                hl.store(
                    symm,
                    [None, row, cols],
                    scaled[tile_t.begin, :, cols][None, :, :],
                    extra_mask=(row >= 0)[None, :, None],
                )
    for tile_m, tile_c in hl.tile(symm.size(), block_size=[8, 32]):
        acc = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        for peer in peers:
            acc = acc + peer[tile_m, tile_c].to(torch.float32)
        out[tile_m, tile_c] = acc
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("implicit tile-dependency lowering is unavailable on TileIR")
def test_a_scatter_under_a_new_axis_keeps_its_peer_counters(fake_group: str) -> None:
    """A scatter whose store has a new axis in its subscript has the access
    of the scatter without it (the row index is its one data-dependent
    subscript, on dim 0), and is no in-band scatter (rule R12): the push and
    the poll take the axes of the stored value for the tensor's dims.
    Behind a trailing new axis they packed lanes along the unit axis (shapes
    of no elements, ``1 // 2`` lanes).  Peer counters order the store, with
    the new axis ahead of the row index and behind the columns."""
    base = (
        torch.zeros(32, 64, dtype=torch.bfloat16),
        torch.zeros(4, 8, 64, dtype=torch.bfloat16),
        torch.zeros(4, 8, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        fake_group,
    )
    found = []
    for kernel, args in (
        (scatter_after_local_kernel, base),
        (_scatter_under_a_new_axis, (*base, False)),
        (_scatter_under_a_new_axis, (*base, True)),
    ):
        kernel.reset()
        with cuda_metadata_trace():
            bound = kernel.bind(args)
            graph = bound.host_function.device_ir.tile_dependency_graph
            assert graph is not None
            (store,) = [
                access
                for access in graph.accesses
                if access.kind == "store" and access.tensor_name == "symm"
            ]
            code = bound.to_triton_code()
        found.append(
            (
                _dims(store),
                graph.is_inband(store),
                graph.scatter_position(store.allocation_id),
                [
                    graph.transport(dependency)
                    for edge in graph.edges
                    for dependency in edge.access_dependencies
                ],
                *(
                    code.count(call)
                    for call in ("inband_push", "inband_record", "inband_done")
                ),
            )
        )
    plain, leading, trailing = found
    assert plain[1:3] == (True, 0)
    for new_axis in (leading, trailing):
        # The same access, on another transport.
        assert new_axis[0] == plain[0]
        assert new_axis[1:3] == (False, None)
        assert set(new_axis[3]) == {"counter", "peer_counter"}
        assert new_axis[4:] == (0, 0, 0)


@helion.kernel(autotune_effort="none", static_shapes=True)
def _pushed_rows(
    symm: torch.Tensor,
    credit: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    group_name: hl.ProcessGroupName,
    gated: hl.constexpr,
    new_axis: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``inband_gated_kernel``: ``symm`` travels in-band, behind a
    launch-uniform gate (``gated``) or as it is, and its store has a new
    axis ahead of the tile or behind it (``new_axis``), or none."""
    peers = remote_views(symm, group_name)
    credit_peers = remote_views(credit, group_name)
    out = torch.zeros_like(symm)
    total = torch.zeros_like(credit)
    for tile in hl.tile(symm.size(0)):
        on = gate[hl.arange(1)] != 0
        if gated and new_axis == "ahead":
            hl.store(symm, [None, tile], x[tile][None, :], extra_mask=on[None, :])
        elif gated and new_axis == "behind":
            hl.store(symm, [tile, None], x[tile][:, None], extra_mask=on[:, None])
        elif gated:
            hl.store(symm, [tile], x[tile], extra_mask=on)
        elif new_axis == "ahead":
            hl.store(symm, [None, tile], x[tile][None, :])
        elif new_axis == "behind":
            hl.store(symm, [tile, None], x[tile][:, None])
        else:
            hl.store(symm, [tile], x[tile])
        credit[tile] = x[tile]
    for tile in hl.tile(symm.size(0)):
        keep = (tile.index < symm.size(0)) & (gate[hl.arange(1)] != 0)
        acc = hl.zeros([tile], dtype=x.dtype)
        tot = hl.zeros([tile], dtype=x.dtype)
        for r in hl.static_range(len(peers)):
            if gated:
                acc = acc + hl.load(peers[r], [tile], extra_mask=keep)
            else:
                acc = acc + peers[r][tile]
            tot = tot + credit_peers[r][tile]
        out[tile] = acc
        total[tile] = tot
    return out, total


def _pushed_rows_args(
    fake_group: str, gated: bool, new_axis: str | None
) -> tuple[object, ...]:
    return (
        torch.zeros(256),
        torch.zeros(256),
        torch.zeros(256),
        torch.ones(1, dtype=torch.int32),
        fake_group,
        gated,
        new_axis,
    )


@skipUnlessBackends(["triton"])
@skipIfTileIR("implicit tile-dependency lowering is unavailable on TileIR")
@pytest.mark.parametrize(
    ("gated", "where"),
    [(False, "behind"), (True, "behind"), (True, "ahead"), (False, "ahead")],
)
def test_a_push_under_a_new_axis_takes_no_form_of_the_inband_transport(
    fake_group: str, gated: bool, where: str
) -> None:
    """The in-band rule on new axes (R12) stands ahead of every other: a
    store whose words would travel as Lamport words, and one behind a
    launch-uniform gate, keep peer counters when their subscript has a new
    axis.  That holds for an unmasked push with the new axis ahead of its
    index (``symm[None, tile]``) too, which used to be taken for a scatter
    with the new axis as its row index and stopped in the scatter's
    layout."""
    found = []
    for new_axis in (None, where):
        _pushed_rows.reset()
        with cuda_metadata_trace():
            bound = cpu_bind(
                _pushed_rows, _pushed_rows_args(fake_group, gated, new_axis)
            )
        graph = bound.host_function.device_ir.tile_dependency_graph
        assert graph is not None
        (store,) = [
            access
            for access in graph.accesses
            if access.kind == "store" and access.tensor_name == "symm"
        ]
        found.append(
            (
                _dims(store),
                graph.is_inband(store),
                store.allocation_id in graph.lamport_candidate_ids,
                {
                    graph.transport(dependency)
                    for edge in graph.edges
                    for dependency in edge.access_dependencies
                    if dependency.producer_access_id == store.access_id
                },
            )
        )
    plain, under = found
    # The same access; in-band without the new axis (Lamport words unless
    # gated), peer counters with it.
    assert under[0] == plain[0]
    assert plain[1:] == (True, not gated, {"inband"})
    assert under[1:] == (False, False, {"peer_counter"})


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def _ring_exchange_under_a_new_axis(
    z: torch.Tensor,
    symm: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    group_name: hl.ProcessGroupName,
    rank: hl.constexpr,
    where: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``tagged_ring_exchange_kernel`` with a new axis in the subscript of
    its pushes: ahead of the rows, between the rows and the columns, or
    behind the columns."""
    z_peers = remote_views(z, group_name)
    peers = remote_views(symm, group_name)
    out = torch.empty([z.size(0), w.size(1)], dtype=torch.float32, device=z.device)
    total = torch.empty_like(s)
    k = x.size(1)
    for tile_m in hl.tile(x.size(0)):
        rows = x[tile_m, :]
        cols = rank * k + hl.arange(k)
        for z_peer in z_peers:
            if where == "first":
                hl.store(z_peer, [None, tile_m, cols], rows[None, :, :])
            elif where == "middle":
                hl.store(z_peer, [tile_m, None, cols], rows[:, None, :])
            else:
                hl.store(z_peer, [tile_m, cols, None], rows[:, :, None])
    for tile in hl.tile(s.size(0)):
        symm[tile] = s[tile]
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


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not gluon_api_available(), reason=f"a gluon kernel needs {GLUON_REQUIREMENT}"
)
@pytest.mark.parametrize("where", ["first", "middle", "last"])
def test_a_push_under_a_new_axis_is_no_tagged_candidate(
    fake_group: str, where: str
) -> None:
    """The tagged transport takes the axes of a pushed value, and of its
    mask, for the tensor's dims (the rows of a masked push are the mask's
    dim before the last, which a new axis between the rows and the columns
    makes the unit axis): an allocation pushed through a new axis, wherever
    it stands, is no tagged candidate (rule T8) and keeps its peer counters.
    Its accesses are those of the kernel without the new axis, whose pushes
    travel tagged."""
    world, m, k, n = 4, 128, 64, 128
    bf16 = torch.bfloat16
    args = (
        torch.zeros(m, world * k, dtype=bf16),
        torch.zeros(256),
        torch.ones(m, k, dtype=bf16),
        torch.ones(world * k, n, dtype=bf16),
        torch.zeros(256),
        fake_group,
        0,
    )
    graphs = []
    for kernel, kernel_args in (
        (tagged_ring_exchange_kernel, args),
        (_ring_exchange_under_a_new_axis, (*args, where)),
    ):
        kernel.reset()
        with gluon_cpu_codegen():
            bound = kernel.bind(kernel_args)
        graph = bound.host_function.device_ir.tile_dependency_graph
        assert graph is not None
        graphs.append(graph)
    plain, new_axis = graphs
    assert [_dims(access) for access in new_axis.accesses] == [
        _dims(access) for access in plain.accesses
    ]
    assert plain.tagged_candidate_ids
    assert new_axis.tagged_candidate_ids == frozenset()
    pushed = plain.tagged_candidate_ids
    by_id = {access.access_id: access for access in new_axis.accesses}
    transports = {
        new_axis.transport(dependency)
        for edge in new_axis.edges
        for dependency in edge.access_dependencies
        if by_id[dependency.producer_access_id].allocation_id in pushed
    }
    assert transports and transports <= {"counter", "peer_counter"}


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def _split_k_parts_under_a_new_axis(
    x: torch.Tensor, w4: torch.Tensor, part: torch.Tensor, where: hl.constexpr
) -> torch.Tensor:
    """``gluon_kernels.split_k_parts`` with a new axis ahead of the subscript
    of its parts' store, of their load, or of neither (``where``)."""
    t, k = x.size()
    blocks, steps, rows, block_k = w4.size()
    splits = part.size(0)
    out = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    out3 = out.view(t, blocks, rows)
    part4 = part.view(splits, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    k_len = k // splits
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len, block_size=block_k):
            kb = (tile_s.begin * k_len + tile_k.begin) // block_k
            w_k = hl.load(
                w4,
                [
                    tile_b.id + hl.zeros([], dtype=torch.int32),
                    kb + hl.zeros([], dtype=torch.int32),
                    slice(None),
                    slice(None),
                ],
            )
            acc = hl.dot(w_k, x3[:, kb, :].permute(1, 0), acc=acc)
        if where == "store":
            part4[None, tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)[None]
        else:
            part4[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
    for tile_c in hl.tile(blocks, block_size=1):
        if where == "load":
            parts = part4[None, :, :, tile_c.begin, :].squeeze(0)
        else:
            parts = part4[:, :, tile_c.begin, :]
        out3[:, tile_c.begin, :] = torch.sum(parts, dim=0)
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not gluon_api_available(), reason=f"a gluon kernel needs {GLUON_REQUIREMENT}"
)
def test_parts_under_a_new_axis_are_carried_by_no_cluster() -> None:
    """A cluster's slab has a stride per dim of the tensor, which the send
    and the receive pair with the entries of the subscript: parts stored or
    loaded through a new axis break rule C1 under every config, so a config
    that enables the entry is refused, and the kernel with the entry off has
    no send.  Without the new axis the parts travel in the cluster."""
    k = 2048
    args = (
        torch.empty([16, k], dtype=torch.bfloat16),
        torch.empty([16, k // 128, 64, 128], dtype=torch.bfloat16),
        torch.empty([2, 16, 1024]),
    )
    ring = {**GLUON_RING_CONFIG, "num_warps": 4, "cross_loop_pipeline": "static"}
    sends = {}
    for where in ("none", "store", "load"):
        _split_k_parts_under_a_new_axis.reset()
        with gluon_cpu_codegen():
            bound = _split_k_parts_under_a_new_axis.bind((*args, where))
            graph = bound.host_function.device_ir.tile_dependency_graph
            assert graph is not None
            assert len(graph.dsmem_candidates) == 1
            carried = helion.Config(**ring, cross_loop_dsmem=[True])
            off = bound.to_triton_code(helion.Config(**ring, cross_loop_dsmem=[False]))
            if where == "none":
                bound.config_spec.normalize(carried)
                code = bound.to_triton_code(carried)
                assert code != off
            else:
                with pytest.raises(
                    exc.InvalidConfig, match="C1: a subscript with a new axis"
                ):
                    bound.config_spec.normalize(carried)
                code = off
        sends[where] = code.count("cluster_send(")
    assert sends == {"none": 1, "store": 0, "load": 0}


def _stack_rows_new_axis(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        out[tile_m, None, tile_n] = tensors[None, tile_n]
    return out


def _stack_rows_stored_under_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        hl.store(out, [None, tile_m, tile_n], tensors[tile_n])
    return out


def _stack_table_stored_under_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([4, 4, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n, block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [None, slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_whole_through_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    count = hl.specialize(dev_ptrs.size(0))
    n = example.size(0)
    out = torch.empty([1, count, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[None, :])
        hl.store(out, [slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_rows_through_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([1, m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[None, tile_m])
        hl.store(out, [slice(None), tile_m, tile_n], tensors[tile_n])
    return out


def _stack_table_through_a_leading_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([1, 2, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[None, :, :])
        hl.store(out, [slice(None), slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_table_through_a_new_axis_between(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, 1, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, None, :])
        hl.store(out, [slice(None), slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_square_table_ahead_of_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([3, 3, 1, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :, None])
        hl.store(out, [slice(None), slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_square_table(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([1, 3, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [0, slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_pointers_of_a_shifted_slice(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[1:3])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_pointers_of_a_stepped_slice(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[0:4:2])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_pointers_through_a_shifted_range(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[hl.arange(1, 3)])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_pointers_through_a_rebound_range(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([4, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        entry = hl.arange(4)
        for _step in hl.grid(2):
            tensors = hl.stacktensor_like(example, dev_ptrs[entry])
            hl.store(out, [slice(None), tile_n], tensors[tile_n])
            entry = entry + 4
    return out


def _stack_whole_beside_planes_of_its_size(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        hl.store(out, [slice(None), slice(None), tile_n], tensors[tile_n])
    return out


_INSERTED_AXIS = r"an inserted axis \(None\) in the destination's subscript"


# One case per form of the three kinds of refusal.
@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("fn", "pointers", "n", "refusal"),
    [
        (_stack_rows_new_axis, (4,), 64, _INSERTED_AXIS),
        (_stack_rows_stored_under_a_new_axis, (4,), 64, _INSERTED_AXIS),
        (_stack_table_stored_under_a_new_axis, (4, 4), 4, _INSERTED_AXIS),
        (_stack_square_table, (3, 3), 64, "two dims of one size"),
        (_stack_square_table_ahead_of_a_new_axis, (3, 3), 64, "two dims of one"),
        (_stack_whole_beside_planes_of_its_size, (4,), 64, "two dims of one size"),
        (_stack_pointers_of_a_shifted_slice, (4,), 64, "shifted or stepped slice"),
        (_stack_pointers_of_a_stepped_slice, (4,), 64, "shifted or stepped slice"),
        (_stack_pointers_through_a_shifted_range, (4,), 64, "no range from 0"),
        (_stack_pointers_through_a_rebound_range, (8,), 64, "no range from 0"),
    ],
)
def test_a_stack_load_store_that_does_not_pair_is_refused(
    fn: Callable[..., torch.Tensor],
    pointers: tuple[int, ...],
    n: int,
    refusal: str,
) -> None:
    """The CuTe store of a stack-tensor load addresses the target by the
    pointer table's coordinates where a ``:`` of the store stands against a
    dim of the table.  The value's leading dims are the pointers', made by
    the entries of their subscript, and the store's entries stand against
    the value's dims from the right.  Three kinds of store have no such
    pairing and are refused.  A new axis in the store's subscript is an
    entry and no dim of the target (refused by name since "[language] Trace
    hl.store on a stack tensor for CuTe and list the forms it takes"
    (#5028); before, the walk ran out of coordinates: ``zip() argument 2 is
    shorter than argument 1``).  Two ``:`` over dims of
    one size resolve to one block and so to one coordinate, a diagonal: the
    two of a table of two dims of one size, where the branch for such a
    table does not take the store (an integer ahead of them, or a new axis
    behind them in the pointers' subscript), and one along which the value
    broadcasts beside the table's of that size.  And pointers that are not the
    table's own from its first: the table's coordinate is then the
    pointer's number in the table and no position of the value
    (``dev_ptrs[1:3]`` stored its two rows into rows 1 and 2 of a target of
    two, ``dev_ptrs[0:4:2]`` into rows 0 and 2, ``dev_ptrs[hl.arange(1,
    3)]`` into rows 1 and 2).  A range from 0 that the loop around the store
    binds again is no range from 0 either (``entry = entry + 4`` behind the
    store: rows 4 to 7 of a target of four in the loop's second step); the
    proof read the value the loop is entered with."""
    args = (
        torch.zeros(pointers, dtype=torch.uint64),
        torch.empty(n, dtype=torch.bfloat16),
    )
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        with pytest.raises(exc.BackendUnsupported, match=refusal):
            bound.to_code(bound.config_spec.default_config())


def _stack_rows_into_planes(
    dev_ptrs: torch.Tensor, example: torch.Tensor, planes: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([planes.size(0), m, n], dtype=example.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        hl.store(out, [slice(None), tile_m, tile_n], tensors[tile_n])
    return out


def _stack_rows_under_a_new_axis_into_planes(
    dev_ptrs: torch.Tensor, example: torch.Tensor, planes: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([planes.size(0), m, n], dtype=example.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[None, tile_m])
        hl.store(out, [slice(None), tile_m, tile_n], tensors[tile_n])
    return out


def _plain_rows_into_planes(x: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([planes.size(0), m, n], dtype=x.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        hl.store(out, [slice(None), tile_m, tile_n], x[tile_m, tile_n])
    return out


# The addressing of the plain store, by its number of planes.
_PLAIN_PLANES: dict[int, list[str]] = {}


def _store_addressing(code: str) -> list[str]:
    """How a kernel addresses its store into ``out``: its index and mask
    lines, the store's address and the threads of its launch."""
    lines: list[str] = []
    for line in code.splitlines():
        text = line.strip()
        if text.startswith(("indices_", "mask_", "if mask_", "for synthetic_")):
            lines.append(text)
        elif text.startswith("(out.iterator"):
            lines.append(text.split(").store(")[0])
        elif "_launcher(" in text:
            lines.append(text[text.index("block=") :])
    return lines


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("fn", "planes"),
    [
        (_stack_rows_into_planes, 4),
        (_stack_rows_into_planes, 3),
        (_stack_rows_into_planes, 64),
        (_stack_rows_under_a_new_axis_into_planes, 4),
        (_stack_rows_under_a_new_axis_into_planes, 3),
    ],
)
def test_a_stack_load_store_broadcasts_along_a_whole_dim(
    fn: Callable[..., torch.Tensor], planes: int
) -> None:
    """A ``:`` of the store that stands against no dim of the pointer table,
    over more than one element: ahead of the dims of the loaded value, or
    against the unit dim a new axis in the pointers' subscript makes.  The
    value broadcasts along it, and the ``:`` keeps the coordinate of its own
    block, as in the same store of a plain tensor's rows: the index and mask
    lines, the address of the store and the threads of the launch are that
    store's, for as many planes as the table has rows (4), for fewer (a
    masked thread axis) and, ahead of the value's dims, for more (a lane
    loop).  (Counted by its number, the ``:`` took the pointers' row
    coordinate: ``out[:, tile_m, tile_n]`` through ``dev_ptrs[tile_m]``
    stored each row into the plane of its own number, outside ``out`` for
    fewer planes than rows.)"""
    pointers = torch.zeros(4, dtype=torch.uint64)
    example = torch.empty(64, dtype=torch.bfloat16)
    code = _cute_code(fn, (pointers, example, torch.empty(planes)))
    if planes not in _PLAIN_PLANES:
        rows = torch.empty(4, 64, dtype=torch.bfloat16)
        _PLAIN_PLANES[planes] = _store_addressing(
            _cute_code(_plain_rows_into_planes, (rows, torch.empty(planes)))
        )
    addressing = _store_addressing(code)
    assert any(line.startswith("(out.iterator") for line in addressing)
    assert addressing == _PLAIN_PLANES[planes]


@skipUnlessBackends(["cute"])
def test_a_stack_load_store_rolls_along_the_planes_of_a_new_axis() -> None:
    """More planes than a thread axis holds against the unit dim of a new
    axis in the pointers' subscript: a rolled loop walks the ``:`` in steps
    of its block, and the store is addressed by that loop's index, the row
    tile's and the column tile's."""
    args = (
        torch.zeros(4, dtype=torch.uint64),
        torch.empty(64, dtype=torch.bfloat16),
        torch.empty(64),
    )
    code = _cute_code(_stack_rows_under_a_new_axis_into_planes, args)
    assert re.search(
        r"for roffset_2 in range\(cutlass\.Int32\(0\), cutlass\.Int32\(64\), "
        r"cutlass\.Int32\(_REDUCTION_BLOCK_2\)\):\n"
        r" +rindex_2 = roffset_2 \+ cutlass\.Int32\(cute\.arch\.thread_idx\(\)\[0\]\)\n"
        r" +\(out\.iterator \+ cutlass\.Int32\(rindex_2\) \* "
        r"cutlass\.Int32\(out\.layout\.stride\[0\]\) \+ cutlass\.Int32\(indices_0\) \* "
        r"cutlass\.Int32\(out\.layout\.stride\[1\]\) \+ cutlass\.Int32\(indices_1\) \* "
        r"cutlass\.Int32\(out\.layout\.stride\[2\]\)\)\.store\(",
        code,
    )
    assert "_REDUCTION_BLOCK_2 = 8" in code and "block=(8, 4, 32)" in code


def _stack_pointers_of_a_leading_slice(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[0:2])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_pointers_through_a_range(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([4, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[hl.arange(4)])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_through_offsets_of_two_dims(
    dev_ptrs: torch.Tensor, example: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([1, 1, 8], dtype=example.dtype, device=dev_ptrs.device)
    for tm, tn in hl.tile([2, 4], block_size=[2, 4]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tm])
        hl.store(out, [0, slice(None), offsets[tm, tn]], tensors[tn])
    return out


def _stored_row(code: str, coordinate: str) -> bool:
    """Whether the store into ``out`` takes ``coordinate`` on its first dim."""
    address = (
        r"\(out\.iterator \+ cutlass\.Int32\("
        + coordinate
        + r"\) \* cutlass\.Int32\(out\.layout\.stride\[0\]\)"
    )
    return re.search(address, code) is not None


@skipUnlessBackends(["cute"])
def test_a_stack_load_store_keeps_the_coordinate_of_pointers_in_order() -> None:
    """Pointers taken in the table's own order from its first are at their
    position in the value, so a ``:`` of the store against them takes the
    table's coordinate, as it did: a slice from 0 (the thread's lane) and a
    range from 0 (the range's value, that lane).  An index tensor of two
    dims in the store's subscript makes two dims of the stored region: the
    ``:`` beside it stands ahead of the value's two dims and keeps its own
    coordinate, 0 on a dim of one element.  (Counted as one dim, the region
    had the value's rank and the ``:`` took the pointers' row: row 1 of a
    target of one.)"""
    pointers = torch.zeros(4, dtype=torch.uint64)
    example = torch.empty(64, dtype=torch.bfloat16)
    code = _cute_code(_stack_pointers_of_a_leading_slice, (pointers, example))
    assert _stored_row(code, "indices_1"), code
    code = _cute_code(_stack_pointers_through_a_range, (pointers, example))
    assert "iota = indices_1 - 0" in code, code
    assert _stored_row(code, r"cutlass\.Int32\(iota\)"), code
    code = _cute_code(
        _stack_through_offsets_of_two_dims,
        (
            torch.zeros(2, dtype=torch.uint64),
            torch.empty(4, dtype=torch.bfloat16),
            torch.arange(8).reshape(2, 4),
        ),
    )
    assert _stored_row(code, "0"), code
    assert re.search(
        r"cutlass\.Int32\(0\) \* cutlass\.Int32\(out\.layout\.stride\[1\]\)", code
    ), code


def _stack_one_pointer_into_rows(
    dev_ptrs: torch.Tensor, example: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([rows.size(0), n], dtype=example.dtype)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_one_pointer_of_a_slice_into_rows(
    dev_ptrs: torch.Tensor, example: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([rows.size(0), n], dtype=example.dtype)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[2:3])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _plain_row_into_rows(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    out = torch.empty([rows.size(0), n], dtype=x.dtype)
    for tile_n in hl.tile(n):
        hl.store(out, [slice(None), tile_n], x[:, tile_n])
    return out


def _stack_pointers_through_a_range_of_an_outer_loop(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([4, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        entry = hl.arange(4)
        for _tile_k in hl.tile(1):
            tensors = hl.stacktensor_like(example, dev_ptrs[entry])
            hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("rows", [4, 1])
def test_a_stack_load_store_broadcasts_along_a_dim_of_one_pointer(rows: int) -> None:
    """One pointer along a dim of the loaded value, the whole dim of a table
    of one or a slice of one element: the value broadcasts along the ``:``
    of the store that stands against it, or the ``:`` has that one element.
    The table's coordinate there is the pointer's number in the table, and
    the store wrote that one row: row 0 of four for the table of one, and
    row 2 for ``dev_ptrs[2:3]``, a row outside a target of one.  The ``:``
    keeps the coordinate of its own block: over four rows the loop that
    walks them in the store of a plain row (which stores its columns as a
    vector, so only the rows' walk is compared), and 0 over one."""

    def rows_walk(code: str) -> list[str]:
        lines = [line.strip() for line in code.splitlines()]
        return [
            line for line in lines if line.startswith(("for synthetic_", "indices_1 ="))
        ]

    example = torch.empty(64, dtype=torch.bfloat16)
    target = torch.empty(rows)
    plain = rows_walk(
        _cute_code(_plain_row_into_rows, (example.reshape(1, 64), target))
    )
    assert len(plain) == (2 if rows > 1 else 0), plain
    for fn, pointers in [
        (_stack_one_pointer_into_rows, 1),
        (_stack_one_pointer_of_a_slice_into_rows, 4),
    ]:
        code = _cute_code(
            fn, (torch.zeros(pointers, dtype=torch.uint64), example, target)
        )
        assert rows_walk(code) == plain, code
        assert _stored_row(code, "indices_1" if rows > 1 else "0"), code


@skipUnlessBackends(["cute"])
def test_a_stack_load_store_follows_a_range_made_in_an_outer_loop() -> None:
    """A range from 0 made in the enclosing loop reaches the store's graph as
    a value of that loop: the pointers are still the table's own from its
    first, and the ``:`` against them takes the range's value, as it did."""
    args = (torch.zeros(4, dtype=torch.uint64), torch.empty(64, dtype=torch.bfloat16))
    code = _cute_code(_stack_pointers_through_a_range_of_an_outer_loop, args)
    assert _stored_row(code, r"cutlass\.Int32\(entry\)"), code


def _stack_rows_through_a_tile_index_plus_zero(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m.index + 0])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_rows_through_a_tile_index_of_an_outer_loop(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m in hl.tile(m):
        rows = tile_m.index
        for tile_n in hl.tile(n):
            tensors = hl.stacktensor_like(example, dev_ptrs[rows])
            hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


def _stack_rows_through_a_converted_tile_index(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m.index.to(torch.int64)])
        hl.store(out, [slice(None), tile_n], tensors[tile_n])
    return out


@skipUnlessBackends(["cute"])
def test_a_stack_load_store_takes_a_tiles_own_index_at_a_block_of_one() -> None:
    """At a block of 1 the pointers of a tile are no vector that is restaged
    onto the lanes of the ``:``, and the store asks whether they are the
    table's own in order.  A tile's index is the range of its dim:
    ``tile.index + 0`` and a copy of the index made one loop out name the
    tile's own pointers, and the ``:`` against them takes the table's
    coordinate, as it does for the tile itself.  The index converted to
    another integer type is refused there: the conversion is an op that the
    proof of a range (``_cute_affine_arange``) does not read."""
    args = (torch.zeros(4, dtype=torch.uint64), torch.empty(64, dtype=torch.bfloat16))
    code = _cute_code(
        _stack_rows_through_a_tile_index_plus_zero, args, block_sizes=[1, 1]
    )
    assert "v_1 = indices_0 + v_0" in code, code
    assert _stored_row(code, r"cutlass\.Int32\(v_1\)"), code
    code = _cute_code(
        _stack_rows_through_a_tile_index_of_an_outer_loop, args, block_sizes=[1, 1]
    )
    assert _stored_row(code, r"cutlass\.Int32\(indices_0\)"), code
    kernel = helion.kernel(
        _stack_rows_through_a_converted_tile_index,
        static_shapes=True,
        autotune_effort="none",
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.normalized_config(helion.Config(block_sizes=[1, 1]))
        with pytest.raises(exc.BackendUnsupported, match="no range from 0"):
            bound.to_code(config)


def _scaled_row_dot(
    x: torch.Tensor, x_scale: torch.Tensor, y: torch.Tensor, y_scale: torch.Tensor
) -> torch.Tensor:
    # ``x`` is one row of K elements, loaded under a new axis.
    n = y.size(1)
    out = torch.empty([1, n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        out[:, tile_n] = hl.dot_scaled(
            x[None, :],
            x_scale[None, :],
            "e4m3",
            y[:, tile_n],
            y_scale[tile_n, :],
            "e4m3",
        )
    return out


@skipUnlessBackends(["cute"])
def test_a_scaled_dot_of_a_vector_under_a_new_axis_is_declined() -> None:
    """``x[None, :]`` of a vector has two entries and indexes one dim: it is
    no load of a matrix row tile, whose scale the lowering reads at a row
    and a K group.  The kernel gets the backend's own refusal.  (Taken for
    a tile load by its two entries, the scale was rewired to the vector and
    the lowering read its second dim.)"""
    args = (
        torch.zeros(128).to(torch.float8_e4m3fn),
        torch.zeros(4, dtype=torch.uint8),
        torch.zeros(128, 64).to(torch.float8_e4m3fn),
        torch.zeros(64, 4, dtype=torch.uint8),
    )
    kernel = helion.kernel(_scaled_row_dot, static_shapes=True, autotune_effort="none")
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match="full K slices of the same row"),
    ):
        bound = cpu_bind(kernel, args)
        bound.to_code(bound.config_spec.default_config())


# ---- the dims of a value by the entries of its subscript ----


def _every_kind(
    x3: torch.Tensor,
    wide: torch.Tensor,
    flat: torch.Tensor,
    rows: torch.Tensor,
    pick: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    b, m, n = x3.shape
    for i in hl.grid(b):
        for tile_m, tile_n in hl.tile([m, n], block_size=[8, 16]):
            acc = x3[i, tile_m, tile_n]
            acc = acc + x3[None, 1, tile_m, tile_n].sum(0)
            acc = acc + x3[i, :, tile_n].sum(0)
            acc = acc + x3[i, rows[tile_m], tile_n]
            acc = acc + wide[i, tile_m.index + 8, tile_n]
            acc = acc + flat[pick[tile_m, tile_n]]
            acc = acc + x3[i, rows[tile_m][:, None], pick[tile_m, tile_n]]
            acc = acc + x3[rows[i], tile_m, tile_n]
            acc = acc + x3[tile_m.begin, tile_m, tile_n]
            out[i, tile_m, tile_n] = acc
    return out


def test_each_element_makes_the_dims_the_loaded_value_has() -> None:
    """The rule per kind of element, on the loads of one kernel in its
    order: a grid index, a bare integer, a 0-d index tensor and
    ``tile.begin`` make no dim of the value, a ``None``, a tile, a slice and
    ``tile.index + 8`` one, a 2-D index tensor two, and of two index tensors
    that broadcast together the first makes the dims of both, each of which
    runs along the tensor that sizes it.  The dims add up to the rank of the
    value the load was traced with."""
    args = (
        torch.empty(16, 16, 32),
        torch.empty(16, 24, 32),
        torch.empty(64),
        torch.zeros(16, dtype=torch.int64),
        torch.zeros(16, 32, dtype=torch.int64),
        torch.empty(16, 16, 32),
    )
    with cpu_target():
        bound = cpu_bind(helion.kernel(_every_kind, static_shapes=True), args)
    found = []
    with bound.env, bound.host_function:
        for graph in bound.host_function.device_ir.graphs:
            for node in graph.graph.nodes:
                if node.target is not memory_ops.load:
                    continue
                name = node.args[0].name
                if name in ("rows", "pick") and node.meta["val"].ndim:
                    continue  # the tile loads of the index tensors
                dims = subscript_value_dims(node.args[1])
                assert sum(map(len, dims)) == node.meta["val"].ndim
                found.append((name, dims, value_dim_positions(node.args[1])))
    # (tensor, the dims of the value each element makes, the element each
    # dim of the value runs along)
    assert found == [
        ("x3", [(), (0,), (1,)], [1, 2]),  # x3[i, tile_m, tile_n]
        ("x3", [(0,), (), (1,), (2,)], [0, 2, 3]),  # x3[None, 1, tile_m, tile_n]
        ("x3", [(), (0,), (1,)], [1, 2]),  # x3[i, :, tile_n]
        ("x3", [(), (0,), (1,)], [1, 2]),  # x3[i, rows[tile_m], tile_n]
        ("wide", [(), (0,), (1,)], [1, 2]),  # wide[i, tile_m.index + 8, tile_n]
        ("flat", [(0, 1)], [0, 0]),  # flat[pick[tile_m, tile_n]]
        # x3[i, rows[tile_m][:, None], pick[tile_m, tile_n]]: the [bm, 1]
        # index sizes the first dim of the broadcast, ``pick`` the second.
        ("x3", [(), (0, 1), ()], [1, 2]),
        ("rows", [()], []),  # rows[i]
        ("x3", [(), (0,), (1,)], [1, 2]),  # x3[rows[i], tile_m, tile_n]
        ("x3", [(), (0,), (1,)], [1, 2]),  # x3[tile_m.begin, tile_m, tile_n]
    ]


def _shifted_tile_ahead_of_a_range(
    x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_m in hl.tile(8):
        out[tile_m, :] = x[tile_m.index + 4, hl.arange(16)]
    return out


def _shifted_tile_behind_a_range(
    x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_n in hl.tile(16):
        out[:, tile_n] = x[hl.arange(8) + 3, tile_n.index + 1]
    return out


def _shifted_tile_behind_a_column_of_rows(
    x: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_m, tile_n in hl.tile([8, 16]):
        out[tile_m, tile_n] = x[rows[tile_m][:, None], tile_n.index + 1]
    return out


@pytest.mark.parametrize(
    "fn",
    [
        _shifted_tile_ahead_of_a_range,
        _shifted_tile_behind_a_range,
        _shifted_tile_behind_a_column_of_rows,
    ],
)
def test_a_shifted_tile_among_index_tensors_makes_the_typed_dims(fn: object) -> None:
    """``tile.index + offset`` stands with index tensors that broadcast
    together with it.  The mapping counts it as one of them, for the nodes of
    the subscript as for their values: the dims add up to the rank of the
    typed value, and each runs along the tensor that sizes it.  With the
    entry's mark read off its node, which makes it a tile of its own, the
    first kernel had one dim (the range's was lost) and the other two three
    (the entry's twice)."""
    args = (
        torch.empty(16, 20),
        torch.zeros(8, dtype=torch.int64),
        torch.empty(8, 16),
    )
    with cpu_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
    checked = 0
    with bound.env, bound.host_function:
        for graph in bound.host_function.device_ir.graphs:
            for node in graph.graph.nodes:
                if node.target is not memory_ops.load or node.args[0].name != "x":
                    continue
                values = [entry.meta["val"] for entry in node.args[1]]
                assert "tile_with_offset" in "".join(
                    " ".join(entry.meta) for entry in node.args[1]
                )
                assert node.meta["val"].ndim == 2
                for index in (node.args[1], values):
                    assert sum(map(len, subscript_value_dims(index))) == 2
                    assert value_dim_positions(index) == [0, 1]
                checked += 1
    assert checked == 1


# ---- CuTe lowerings that read a subscript's entries as dims by their number ----


def _cute_code(
    fn: Callable[..., object], args: tuple[object, ...], **config: object
) -> str:
    """The code of ``fn`` at its default config, or at ``config``, with the
    kernel's name left out of it."""
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        chosen = bound.config_spec.default_config()
        if config:
            chosen = bound.config_spec.normalized_config(helion.Config(**config))
        code = bound.to_code(chosen, output_origin_lines=False)
    return code.replace(fn.__name__, "kernel")


def _stack_rows(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        out[tile_m, tile_n] = tensors[tile_n]
    return out


def _stack_rows_of_pointers_under_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[None, tile_m])
        out[tile_m, tile_n] = tensors[tile_n]
    return out


def _stack_rows_at_a_unit_dim(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, 1, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        hl.store(out, [tile_m, 0, tile_n], tensors[tile_n])
    return out


def _stack_rows_of_pointers_ahead_of_a_new_axis(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([m, 1, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m, None])
        hl.store(out, [tile_m, slice(None), tile_n], tensors[tile_n])
    return out


def _stack_table(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_table_new_axis_behind_its_slices(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [slice(None), slice(None), None, tile_n], tensors[None, tile_n])
    return out


def _stack_whole_behind_a_unit_dim(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    count = hl.specialize(dev_ptrs.size(0))
    n = example.size(0)
    out = torch.empty([1, count, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        hl.store(out, [0, slice(None), tile_n], tensors[tile_n])
    return out


def _stack_rows_behind_a_unit_dim(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([1, m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        hl.store(out, [0, tile_m, tile_n], tensors[tile_n])
    return out


def _stack_rows_through_a_unit_slice(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    m = dev_ptrs.size(0)
    n = example.size(0)
    out = torch.empty([1, m, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_m, tile_n in hl.tile([m, n]):
        tensors = hl.stacktensor_like(example, dev_ptrs[tile_m])
        hl.store(out, [slice(None), tile_m, tile_n], tensors[tile_n])
    return out


def _stack_table_behind_a_unit_dim(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([1, 2, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [0, slice(None), slice(None), tile_n], tensors[tile_n])
    return out


def _stack_table_around_a_unit_dim(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    n = example.size(0)
    out = torch.empty([2, 1, 3, n], dtype=example.dtype, device=dev_ptrs.device)
    for tile_n in hl.tile(n):
        tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
        hl.store(out, [slice(None), 0, slice(None), tile_n], tensors[tile_n])
    return out


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("fn", "twin", "pointers"),
    [
        (_stack_rows_of_pointers_under_a_new_axis, _stack_rows, (4,)),
        (_stack_rows_of_pointers_ahead_of_a_new_axis, _stack_rows_at_a_unit_dim, (4,)),
        (_stack_table_new_axis_behind_its_slices, _stack_table, (2, 3)),
        (_stack_whole_through_a_new_axis, _stack_whole_behind_a_unit_dim, (4,)),
        (_stack_rows_through_a_new_axis, _stack_rows_behind_a_unit_dim, (4,)),
        (_stack_rows_through_a_unit_slice, _stack_rows_behind_a_unit_dim, (4,)),
        (
            _stack_table_through_a_leading_new_axis,
            _stack_table_behind_a_unit_dim,
            (2, 3),
        ),
        (
            _stack_table_through_a_new_axis_between,
            _stack_table_around_a_unit_dim,
            (2, 3),
        ),
    ],
)
def test_a_stack_load_store_pairs_with_the_dims_of_its_value(
    fn: Callable[..., torch.Tensor],
    twin: Callable[..., torch.Tensor],
    pointers: tuple[int, ...],
) -> None:
    """A store of a stack-tensor load whose ``:`` entries each stand against
    a dim of the loaded value has the code of the same store with an integer
    for the entry of a unit dim.  ``dev_ptrs[None, tile_m]`` stored without
    the unit dim: no ``:`` of the store takes a coordinate of the pointers.
    ``dev_ptrs[tile_m, None]``, ``dev_ptrs[None, :]``, ``dev_ptrs[None,
    tile_m]`` and a table of two dims with the new axis ahead of or between
    its slices: the ``:`` that stores the new axis's unit dim stands against
    no dim of the table and keeps its own coordinate, 0.  (Counted by their
    number, the entries behind the new axis took the next dim's coordinate:
    ``dev_ptrs[None, :]`` stored through ``[:, :, tile_n]`` addressed the
    unit dim of ``out`` with the table's, a store outside the tensor from
    the second pointer on.)  The same holds without a new axis for a ``:``
    over a unit dim ahead of the value's dims.  A new axis behind the two
    slices of the store through a table of two dims: the branch for such a
    table reads the two entries ahead of it."""
    args = (
        torch.zeros(pointers, dtype=torch.uint64),
        torch.empty(64, dtype=torch.bfloat16),
    )
    assert _cute_code(fn, args) == _cute_code(twin, args)


def _rows_twice(b: torch.Tensor) -> torch.Tensor:
    k, n = b.shape
    out = torch.zeros(k * 2, n, dtype=b.dtype, device=b.device)
    for tile_n in hl.tile(n):
        for tile_k in hl.tile(k):
            row = b[tile_k, tile_n]
            pair = torch.stack([row, row], dim=1)
            twice = pair.reshape(tile_k.block_size * 2, tile_n.block_size)
            out[tile_k.begin * 2 : tile_k.begin * 2 + tile_k.block_size * 2, tile_n] = (
                twice
            )
    return out


def _rows_twice_new_axis_first(b: torch.Tensor) -> torch.Tensor:
    k, n = b.shape
    out = torch.zeros(k * 2, n, dtype=b.dtype, device=b.device)
    for tile_n in hl.tile(n):
        for tile_k in hl.tile(k):
            row = b[None, tile_k, tile_n]
            pair = torch.stack([row, row], dim=2)
            twice = pair.reshape(tile_k.block_size * 2, tile_n.block_size)
            out[tile_k.begin * 2 : tile_k.begin * 2 + tile_k.block_size * 2, tile_n] = (
                twice
            )
    return out


def _rows_twice_new_axis_between(b: torch.Tensor) -> torch.Tensor:
    k, n = b.shape
    out = torch.zeros(k * 2, n, dtype=b.dtype, device=b.device)
    for tile_n in hl.tile(n):
        for tile_k in hl.tile(k):
            row = b[tile_k, None, tile_n]
            pair = torch.stack([row, row], dim=2)
            twice = pair.reshape(tile_k.block_size * 2, tile_n.block_size)
            out[tile_k.begin * 2 : tile_k.begin * 2 + tile_k.block_size * 2, tile_n] = (
                twice
            )
    return out


def _vector_twice_new_axis(b: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    m = like.size(0)
    (k,) = b.shape
    out = torch.zeros(m, 2, k, dtype=b.dtype, device=b.device)
    for tile_m in hl.tile(m):
        for tile_k in hl.tile(k):
            row = b[None, tile_k]
            twice = torch.stack([row, row], dim=1).reshape(2, tile_k.block_size)
            hl.store(out, [tile_m, slice(None), tile_k], twice)
    return out


@skipUnlessBackends(["cute"])
def test_a_duplicated_load_under_a_new_axis_is_the_plain_load() -> None:
    """A load whose value is stacked on itself and reshaped is read through
    the tensor, at the entries of its subscript taken by their number: the
    last one the column, the one ahead of it the duplicated row.  A new axis
    is an entry and no dim: ``b[tile_k, None, tile_n]`` was read with three
    coordinates on two dims and ``b[None, tile_k]`` of a vector with two on
    one.  Such a load is the plain one, which ``b[None, tile_k, tile_n]``
    already was: the same code, and the values of eager PyTorch."""
    b = torch.arange(32.0 * 16).reshape(32, 16)
    assert "b.iterator" not in _cute_code(_rows_twice, (b,))
    between = _cute_code(_rows_twice_new_axis_between, (b,))
    assert "b.iterator" in between
    assert between == _cute_code(_rows_twice_new_axis_first, (b,))
    run = execute_thread_program(between, (b,))
    torch.testing.assert_close(
        run.result, b.repeat_interleave(2, dim=0), rtol=0, atol=0
    )

    vector = torch.arange(64.0)
    like = torch.empty(8, 2, 64)
    run = execute_thread_program(
        _cute_code(_vector_twice_new_axis, (vector, like)), (vector, like)
    )
    torch.testing.assert_close(run.result, vector.expand(8, 2, 64), rtol=0, atol=0)


# ---- the memory-op facts, and the seeds and policies that read them ----


def _slices(x: torch.Tensor, wide: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] + wide[tile_m, ::2] + x[tile_m.begin, :]
    return out


def _slices_new_axes(x: torch.Tensor, wide: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        # A new axis ahead of a full slice, of a slice with a step and of a
        # scalar index.
        out[tile_m, None, :] = (
            x[tile_m, None, :] + wide[tile_m, None, ::2] + x[None, tile_m.begin, :]
        )
    return out


def _row_sums(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


def _row_sums_new_axes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[None, tile_m] = x[None, tile_m, :].sum(-1)
    return out


def _fact_dims(fact: MemoryOpFact) -> tuple[object, ...]:
    return (
        fact.kind,
        fact.tensor_name,
        fact.ndim,
        fact.indexed_block_ids,
        fact.subscript_block_ids,
        fact.subscript_strides,
        fact.subscript_index_scales,
        fact.subscript_affine_block_ids,
        fact.subscript_extents,
        fact.stores_fed,
    )


def _derived_facts(spec: ConfigSpec) -> tuple[object, ...]:
    """The facts built from the memory-op facts that the seeds read."""
    reduction = spec.reduction_kernel_fact
    assert reduction is not None
    return (
        spec.pointwise_facts,
        reduction.coalescing_sensitive_block_ids,
        [
            (item.block_id, item.input_load_itemsize, item.row_reread)
            for item in reduction.reductions
        ],
    )


_SPECS: dict[tuple[object, ...], ConfigSpec] = {}


def _spec(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...]
) -> ConfigSpec:
    """The spec of ``fn`` bound to ``args``: bound once for the module per
    kernel and shapes of its arguments."""
    key = (
        fn,
        *(
            (tuple(arg.shape), arg.dtype) if isinstance(arg, torch.Tensor) else arg
            for arg in args
        ),
    )
    if key not in _SPECS:
        _SPECS[key] = cpu_bind(helion.kernel(fn, static_shapes=True), args).config_spec
    return _SPECS[key]


_X = torch.empty(16, 256)
_WIDE = torch.empty(16, 512)


@pytest.mark.parametrize(
    ("plain", "new_axes", "args", "counts"),
    [
        (
            tiles,
            tiles_new_axes,
            (_X, torch.empty(256), torch.empty(16), torch.empty(4, 256)),
            [0, 1, 1, 1, 1, 1, 0],
        ),
        (
            indices,
            indices_new_axes,
            (_X, _WIDE, torch.zeros(16, dtype=torch.int64)),
            [2, 2, 2, 0, 2, 2],
        ),
        (_slices, _slices_new_axes, (_X, _WIDE), [1, 1, 1, 1]),
        (_row_sums, _row_sums_new_axes, (_X,), [1, 1]),
    ],
    ids=["tiles", "indices", "slices", "row-sums"],
)
def test_facts_under_new_axes_are_the_facts_without_them(
    plain: Callable[..., torch.Tensor],
    new_axes: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...],
    counts: list[int],
) -> None:
    """Every load and store of the kernel with new axes in its subscripts
    has the per-dim tuples of the kernel without them (each subscript on
    the dim it indexes, a new axis on none), and so have the facts the
    seeds build from them.  ``new_axes`` counts the ``None``s of each
    subscript, in the kernel's order (a reduction's loads once per graph)."""
    spec, twin = _spec(new_axes, args), _spec(plain, args)
    assert list(map(_fact_dims, spec.memory_op_facts)) == list(
        map(_fact_dims, twin.memory_op_facts)
    )
    assert _derived_facts(spec) == _derived_facts(twin)
    found = [fact.new_axes for fact in spec.memory_op_facts]
    assert found[: len(counts)] == counts and set(found) == set(counts)
    assert {fact.new_axes for fact in twin.memory_op_facts} == {0}


def test_newaxis_leaves_room_for_implicit_and_ellipsis_slices() -> None:
    def copy(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        axis = torch.newaxis
        for m in hl.tile(x.size(0)):
            out[m, axis, ...] = x[m, torch.newaxis]
        return out

    spec = _spec(copy, (_X,))
    (row,) = spec.block_sizes.valid_block_ids()
    assert {fact.kind for fact in spec.memory_op_facts} == {"load", "store"}
    for fact in spec.memory_op_facts:
        assert fact.new_axes == 1
        assert fact.subscript_block_ids == (row, None)
        assert fact.subscript_extents == (16, 256)


def test_a_tile_behind_a_new_axis_is_on_the_dim_it_indexes() -> None:
    """The tuples themselves: ``bias[None, tile_n]`` and ``table[None, 1,
    tile_n]`` have one entry, the column tile on their stride-1 dim, and a
    store ``out[None, tile_m, None, tile_n]`` has the row tile on dim 0 and
    the column tile on the stride-1 dim."""
    spec = _spec(
        tiles_new_axes, (_X, torch.empty(256), torch.empty(16), torch.empty(4, 256))
    )
    row, column = spec.block_sizes.valid_block_ids()
    facts = {
        name: [fact for fact in spec.memory_op_facts if fact.tensor_name == name]
        for name in ("bias", "col", "table")
    }
    for fact in (*facts["bias"], *facts["table"]):
        assert fact.subscript_block_ids == (column,)
        assert fact.subscript_affine_block_ids == (column,)
        assert fact.subscript_strides == (1,)
        assert fact.subscript_extents == (256,)
    (col,) = facts["col"]
    assert col.subscript_block_ids == (row,)
    assert col.subscript_extents == (16,)

    spec = _spec(indices_new_axes, (_X, _WIDE, torch.zeros(16, dtype=torch.int64)))
    row, column = spec.block_sizes.valid_block_ids()
    (store,) = [fact for fact in spec.memory_op_facts if fact.kind == "store"]
    assert store.subscript_block_ids == (row, column)
    assert store.subscript_strides == (256, 1)
    assert store.subscript_extents == (16, 256)
    scaled, shifted = (
        fact for fact in spec.memory_op_facts if fact.tensor_name == "wide"
    )
    assert scaled.subscript_block_ids == (row, None)
    assert scaled.subscript_affine_block_ids == (row, column)
    assert scaled.subscript_index_scales == (1, 2)
    assert shifted.subscript_block_ids == (row, column)
    assert shifted.subscript_strides == (512, 1)


def _doubled(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def _doubled_new_axes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[None, tile_m, tile_n] = x[None, tile_m, tile_n] * 2
    return out


def test_a_new_axis_keeps_the_default_config_and_the_seeds() -> None:
    """A copy through subscripts with a new axis is tuned as the copy
    without: the default config, the compiler's seeds and the search space
    are the same.  (With the row tile read on the stride-1 dim of the load
    and of the store, Triton's default was a 512 x 4 tile where the copy's
    is 1 x 2048, and CuTe planted 13 of the copy's 37 seeds.)"""
    args = (torch.empty(512, 4096, dtype=torch.bfloat16),)
    spec, twin = _spec(_doubled_new_axes, args), _spec(_doubled, args)
    assert spec.default_config() == twin.default_config()
    assert spec.compiler_seed_configs == twin.compiler_seed_configs
    assert spec.structural_fingerprint() == twin.structural_fingerprint()


def _mask_plane_sums(mask: torch.Tensor) -> torch.Tensor:
    m = mask.size(0)
    out = torch.empty([m], dtype=torch.float32, device=mask.device)
    for tile in hl.tile(m):
        out[tile] = mask[tile, :, 1].to(torch.float32).sum(-1)
    return out


def _mask_plane_sums_of_an_argument(mask: torch.Tensor, plane: int) -> torch.Tensor:
    m = mask.size(0)
    out = torch.empty([m], dtype=torch.float32, device=mask.device)
    for tile in hl.tile(m):
        out[tile] = mask[tile, :, plane].to(torch.float32).sum(-1)
    return out


def _mask_plane_sums_of_a_loaded_index(
    mask: torch.Tensor, planes: torch.Tensor
) -> torch.Tensor:
    m = mask.size(0)
    out = torch.empty([m], dtype=torch.float32, device=mask.device)
    for tile in hl.tile(m):
        out[tile] = mask[tile, :, planes[tile.begin]].to(torch.float32).sum(-1)
    return out


def _mask_elements(mask: torch.Tensor) -> torch.Tensor:
    m = mask.size(0)
    out = torch.empty([m], dtype=torch.bool, device=mask.device)
    for tile in hl.tile(m, block_size=1):
        out[tile.begin, None] = mask[tile.begin, None]
    return out


@skipUnlessBackends(["cute"])
def test_bool_rows_are_read_off_the_tensors_last_dim() -> None:
    """``cute_bool_byte_packets`` is offered along the block of a bool
    tensor's last dim.  Behind a new axis (``mask[tile, :, None]``) that is
    not the value's last dim, and a scalar index on the last dim leaves the
    value no dim along it: an integer (``mask[tile, :, 1]``), a kernel
    argument, a loaded index (a 0-d tensor), a tile's begin (whose load has
    the new axis as its only dim)."""
    rows = torch.empty(16, 100, dtype=torch.bool)
    planes = torch.empty(16, 100, 3, dtype=torch.bool)
    blocks = []
    for fn, args in (
        (mask_row_counts, (rows,)),
        (mask_row_counts_new_axis, (rows,)),
        (_mask_plane_sums, (planes,)),
        (_mask_plane_sums_of_an_argument, (planes, 1)),
        (
            _mask_plane_sums_of_a_loaded_index,
            (planes, torch.zeros(16, dtype=torch.int64)),
        ),
    ):
        with cpu_render_target():
            spec = _spec(fn, args)
        (row,) = [item.block_id for item in spec.reduction_loops]
        blocks.append((spec.cute_bool_byte_packet_blocks, row))
    (plain, row), (new_axis, _), (plane, _), (argument, _), (loaded, _) = blocks
    assert plain == frozenset({row})
    assert new_axis == plain
    assert plane == frozenset()
    assert argument == frozenset()
    assert loaded == frozenset()
    with cpu_render_target():
        spec = _spec(_mask_elements, (torch.empty(16, dtype=torch.bool),))
    assert spec.cute_bool_byte_packet_blocks == frozenset()


def _mask_shifted_columns_of_loaded_rows(
    mask: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([8, 16], dtype=torch.bool, device=mask.device)
    for tile_m, tile_n in hl.tile([8, 16], block_size=[8, 16]):
        out[tile_m, tile_n] = mask[rows[tile_m][:, None], tile_n.index + 1]
    return out


@skipUnlessBackends(["cute"])
def test_a_bool_load_through_a_shifted_tile_index_beside_an_index_tensor() -> None:
    """``tile.index + 1`` that broadcasts with an index tensor is one of the
    two index tensors, and the load has their two dims.  The fact asks the
    mapping with the subscript's values, which count the value as it is
    typed: asked with the nodes while their mark made the shifted index a
    tile of its own, it read a third dim of the value and the kernel did
    not bind (``IndexError: tuple index out of range``)."""
    mask = torch.zeros(8, 17, dtype=torch.bool)
    with cpu_render_target():
        spec = _spec(_mask_shifted_columns_of_loaded_rows, (mask, torch.arange(8)))
    assert spec.cute_bool_byte_packet_blocks == frozenset()


@skipUnlessBackends(["cute"])
def test_a_masked_gather_ahead_of_a_new_axis_is_offered_its_knob() -> None:
    """``cute_predicated_element_loads`` is offered to a masked load that
    gathers along its tensor's last dim.  A new axis behind the gathered
    index (``hl.load(x, [tile_r, col, None], ...)``) is the last entry of
    the subscript and indexes no dim: the gather is still found, and the
    knob renders its predicated load."""
    args = (torch.zeros(6, 37), torch.zeros(21, dtype=torch.int32), 2.5)
    for kernel in (gathered_or_fill, gathered_or_fill_ahead_of_a_new_axis):
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
            spec = bound.config_spec
            assert spec.cute_masked_gather_sites, kernel.name
            requested = helion.Config(
                **{
                    **spec.default_config().config,
                    "cute_predicated_element_loads": True,
                }
            )
            code = bound.to_code(spec.normalized_config(requested))
        assert "element_fill_load_if" in code, kernel.name


def _scalars(x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = (
            x[tile_m, tile_n]
            + y[tile_n, tile_m.begin][None, :]
            + y[None, tile_n, tile_m.id]
            + y[rows[tile_m], tile_n]
            + y[rows[tile_m.begin], tile_n][None, :]
        )
    return out


def test_a_scalar_of_a_tile_is_marked_in_the_facts() -> None:
    """``subscript_block_ids`` names the block of ``tile_m.begin`` as it
    names the block of ``tile_m``; ``subscript_is_scalar`` tells the two
    apart, behind a new axis as well.  A tile, an index tensor and a slice
    are no scalars; a 0-d index tensor is."""
    spec = _spec(
        _scalars, (_X, torch.empty(256, 16), torch.zeros(16, dtype=torch.int64))
    )
    row, column = spec.block_sizes.valid_block_ids()
    loads = [
        (fact.subscript_block_ids, fact.subscript_is_scalar, fact.new_axes)
        for fact in spec.memory_op_facts
        if fact.tensor_name == "y"
    ]
    assert loads == [
        ((column, row), (False, True), 0),
        ((column, row), (False, True), 1),
        ((None, column), (False, False), 0),
        ((None, column), (True, False), 0),
    ]
    (x,) = [fact for fact in spec.memory_op_facts if fact.tensor_name == "x"]
    assert x.subscript_is_scalar == (False, False)


def _column_per_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_n, tile_m.begin][None, :]
    return out


def _column_per_tile_new_axis(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[None, tile_n, tile_m.begin]
    return out


def _transposed_operand(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_n, tile_m].permute(1, 0)
    return out


@skipUnlessBackends(["cute"])
def test_a_column_per_tile_is_no_transposed_access() -> None:
    """``y[tile_n, tile_m.begin]`` reads one column of ``y`` per tile: it is
    no rank-2 access of two tiles that a store transposes, with or without a
    new axis in the subscript, and gets no transposed-store seeds.  (The
    scalar's block made it one, and two seeds were planted.)  The operand
    read by both tiles is one."""
    args = (torch.empty(256, 256), torch.empty(256, 256))
    found = []
    for fn in (_column_per_tile, _column_per_tile_new_axis, _transposed_operand):
        kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
            with bound.env:
                stores = transposed_stores(bound.env, bound.host_function.device_ir)
        found.append(
            (
                len(stores),
                "cute_transposed_store_seeds" in bound.config_spec.autotuner_heuristics,
            )
        )
    assert found == [(0, False), (0, False), (1, True)]


def _plane_per_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, s, c = x.shape
    out = torch.empty_like(x)
    for tile_b, tile_s, tile_c in hl.tile([b, s, c]):
        out[tile_b, tile_s, tile_c] = (
            x[tile_b, tile_s, tile_c] + y[tile_b, tile_c, tile_s.begin][:, None, :]
        )
    return out


def _batched_operand(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, s, c = x.shape
    out = torch.empty_like(x)
    for tile_b, tile_s, tile_c in hl.tile([b, s, c]):
        out[tile_b, tile_s, tile_c] = x[tile_b, tile_s, tile_c] + y[
            tile_b, tile_c, tile_s
        ].permute(0, 2, 1)
    return out


@skipUnlessBackends(["cute"])
def test_a_plane_per_tile_is_no_batched_layout_change() -> None:
    """``y[tile_b, tile_c, tile_s.begin]`` reads one plane of ``y`` per
    tile: it is no access of three tiles whose layout the store changes.
    (The scalar's block made it one.)  The operand read by the three tiles
    is one."""
    args = (torch.empty(8, 64, 256), torch.empty(8, 256, 64))
    found = []
    for fn in (_plane_per_tile, _batched_operand):
        kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
            with bound.env:
                stores = batched_layout_stores(bound.env, bound.host_function.device_ir)
        found.append(len(stores))
    assert found == [0, 1]


def _doubled_planes(y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile_b, tile_c, tile_s in hl.tile(y.size()):
        out[tile_b, tile_c, tile_s] = y[tile_b, tile_c, tile_s] * 2
    return out


def _doubled_plane_per_tile(y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for tile_b, tile_c, tile_s in hl.tile(y.size()):
        out[tile_b, tile_c, tile_s] = y[tile_b, tile_c, tile_s.begin][:, :, None] * 2
    return out


@skipUnlessBackends(["cute"])
def test_a_plane_per_tile_is_no_load_over_the_stored_tiles() -> None:
    """``cute_staged_store`` is offered where a load runs over the tiles of
    the store.  A kernel whose only load reads one plane per tile
    (``y[tile_b, tile_c, tile_s.begin]``) has none: it is no site, the knob
    is not in its default config, and a config that sets it is refused as
    on any kernel that is no site.  (The scalar's block made the load one
    over three tiles, and the knob was accepted.)"""
    y = torch.empty(8, 16, 64)
    found = []
    for fn in (_doubled_planes, _doubled_plane_per_tile):
        kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
        with cpu_render_target():
            bound = cpu_bind(kernel, (y,))
            spec = bound.config_spec
            default = dict(spec.default_config().config)
            found.append(
                (spec.cute_staged_batched_store_sites, "cute_staged_store" in default)
            )
            staged = helion.Config(**{**default, "cute_staged_store": True})
            if spec.cute_staged_batched_store_sites:
                assert spec.normalized_config(staged).config["cute_staged_store"]
            else:
                with pytest.raises(exc.InvalidConfig, match="cute_staged_store"):
                    spec.normalized_config(staged)
    assert found == [(True, True), (False, False)]
