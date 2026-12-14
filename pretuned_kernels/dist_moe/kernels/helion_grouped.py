# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Rank-local BF16 grouped GEMMs over contiguous runs of routed rows.

Each contracts the live rows of every local expert: the runs that monotone
integer offsets on the same device delimit (offsets[0] == 0 and offsets[-1]
<= packed row capacity); no count is copied to the host. ``_project_mma``
writes the output it is given, ``_project_mma_decode`` and
``_project_gated_mma`` allocate theirs, ``_project_gated_mma`` gates its
accumulator in the epilogue, ``_project_placed`` stores every row at its
owner's slot, and ``_weight_gradient_rows_arena`` reads its input rows from
the planner's arena.
"""

from __future__ import annotations


import helion
import helion.language as hl
import torch

from .helion_swiglu import _gate_forward


# The rank-three RHS and masked local rows expose the device-offset pattern
# to Helion's SM100/SM103 persistent, two-CTA TCGEN05 grouped scheduler.
# Every key is one a search of the kernel sets, and the tuple is the first
# seed of the compiler's grouped worklist heuristic: the 224-row source tile
# is the worklist's own, named as that seed names it.
_GROUPED_MMA = helion.Config(
    block_sizes=[256, 128, 64],
    l2_groupings=[1],
    loop_orders=[[0, 1, 2]],
    pid_type="persistent_interleaved",
    tcgen05_grouped_mode="worklist_nm",
    tcgen05_grouped_worklist_source_m_tile=224,
    tcgen05_cluster_m=2,
    tcgen05_cluster_n=1,
    tcgen05_ab_stages=7,
    tcgen05_acc_stages=2,
    tcgen05_c_stages=2,
    tcgen05_num_epi_warps=4,
)


_DECODE_MMA = helion.Config(
    **{
        **_GROUPED_MMA.config,
        "tcgen05_cluster_m": 1,
        "tcgen05_grouped_worklist_source_m_tile": 32,
    }
)


@helion.kernel(backend="cute", static_shapes=True, config=_GROUPED_MMA)
def _project_mma(a, weight, offsets, out):
    """Use the supplied output for the original grouped two-CTA contraction."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, config=_DECODE_MMA)
def _project_mma_decode(a, weight, offsets):
    """Allocate a private output so the immutable packed-input TensorMap is safe."""
    out = torch.empty((a.size(0), weight.size(1)), dtype=a.dtype, device=a.device)
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=_DECODE_MMA,
    fast_math=False,
    cute_exact_division=True,
)
def _project_gated_mma(
    a,
    weight,
    offsets,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
    stored: hl.constexpr = False,
):
    """Contract the routed rows with paired W13 and gate them before the store.

    ``weight`` is [E, 2F, D] with the gate and up rows of ``paired_gate_weight``,
    or with ``stored`` W13 itself, read through ``paired_gate_rows``,
    and the result is [rows, F]: the grouped contraction of ``_project_mma_decode``
    with the activation of ``helion_swiglu`` applied to each tile of the
    accumulator in the epilogue, so that neither H1 nor a gate launch exists.
    H1 is rounded to BF16 before the gate, as the separate gate reads it, and
    the gate is that kernel's own function (``helion_swiglu._gate_forward``).
    """
    out = torch.empty(
        (a.size(0), weight.size(1) // 2), dtype=a.dtype, device=a.device
    )
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        units = paired_gate_rows(tn.index, width // 2) if stored else tn
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, units, tk].T)
        h1 = acc.to(torch.bfloat16)
        panels = h1.reshape(tm.block_size, tn.block_size // 16, 2, 8).permute(
            0, 1, 3, 2
        )
        gate, up = hl.split(panels)
        gate = gate.reshape(tm.block_size, tn.block_size // 2).float()
        up = up.reshape(tm.block_size, tn.block_size // 2).float()
        z = _gate_forward(gate, up, clamped, alpha, limit, situ, gate_beta, up_beta)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            z.to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


def paired_gate_rows(index, half):
    """Return the stored W13 row behind every row of a gated contraction's operand.

    A gated W13 contracts with an operand that keeps the gate rows of eight
    features beside the rows they multiply: its row 16 j + 8 h + i is row
    h * half + 8 j + i of W13 [2F, D] as the layer stores it, the gate rows in
    its first half. A compiler with operand row views reads the stored tensor
    through this index, a permuted view (``operand_row_views``); an older one
    contracts the copy of ``paired_gate_weight``.

    Args:
        index: The rows of the operand, a tile's index.
        half: F, the rows of each half of W13.
    """
    return (index // 8 % 2) * half + index // 16 * 8 + index % 8


def _weight_gradient_rows_arena(dy, arena, field, offsets, out):
    """Contract each expert's live gradient rows with its saved input rows,
    read where the planner left them: row-major from byte ``field[0]`` of the
    BF16 arena (the planner places fields on 128-byte boundaries)."""
    experts, outputs, inputs = out.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(256)
    bk = hl.register_block_size(64)
    for g, m, n in hl.tile([experts, outputs, inputs], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        base = (field[0] // 16) * 8
        acc = hl.zeros([m, n], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            x = arena[base + row[:, None] * inputs + n.index[None, :]]
            acc = torch.addmm(acc, dy[row, m].T, x)
        out[g.begin, m, n] = acc.to(out.dtype)
    return out


def _project_placed(a, weight, offsets, routes, owners, dest0, dest1):
    """Contract each expert's live rows and store every row at its owner's slot.

    ``routes[e, m]`` names the destination of live row ``m`` of expert ``e`` as
    ``rank * slots + slot`` and ``owners[rank, slot]`` names the one row that may
    write that slot, ``e * routes.size(1) + m``. A row whose route is out of range
    or whose slot names another row is not stored, so no two rows write one slot.
    """
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(dest0.dtype)
        code = routes[expert, tm.index]
        slots = dest0.size(0)
        offset = code % slots
        tag = expert * routes.size(1) + tm.index
        for peer in hl.static_range(2):
            dest = dest0 if peer == 0 else dest1
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(dest, [offset, tn], value, extra_mask=(active & belongs)[:, None])
    return dest0, dest1
