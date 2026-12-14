# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Gather a rank's routed BF16 rows and project them in one launch.

The kernel is two loops over the same private rows: the gather of
``helion_transport.peer_gather_save`` and the grouped projection of
``helion_grouped._project_mma_decode``. As two kernels the projection starts
when the last row has arrived. Helion's companion pipeline
(``cross_loop_pipeline="companion"``) compiles the pair to one launch: extra
warps of the projection's CTAs move the rows, and a tile of the projection
starts as soon as the rows it reads are written. Results are those of the two
kernels, bit for bit.

The gather writes the planner's copy of the rows only on request (``save``).
The projection shares its SMs with the gather here, and feels every byte the
gather moves: the copy is a third of them (measured at 24,576 rows of 3,072
features: the complete call 24 us shorter without it).

``_gather_project_gated`` joins the same gather with the projection that gates
its accumulator in the epilogue (``helion_grouped._project_gated_mma``): the
rows arrive, are projected and are gated in one launch.
"""

from __future__ import annotations


import helion.language as hl
import torch

from .helion_grouped import paired_gate_rows
from .helion_swiglu import _gate_forward


def _gather_project(
    dense,
    template,
    ptrs,
    offsets,
    arena,
    byte_offset,
    weight,
    capacity: hl.constexpr,
    save: hl.constexpr,
):
    """Read each live peer row once into the private rows, then project the rows.

    ``capacity`` bounds the rows the gather may write (the transport span);
    the projection's storage is ``dense``, whole tiles of rows. With ``save``
    the gather also writes each row to the planner's field at ``byte_offset``.
    """
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([capacity, dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        if save:
            # Read the planner's offset before any store of the tile; the row's
            # first element is a 64-bit product (an arena can exceed 2**31
            # elements).
            base = byte_offset[0]
            slot = base // 2 + (base * 0 + row) * dense.size(1)
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
        if save:
            hl.store(arena, [slot + d.index.to(torch.int64)], value, extra_mask=live)
    # The rows come from raw addresses, which name no tensor: the order of the
    # two loops is the program's to state.
    hl.barrier()
    for group, tm, tn in hl.tile(
        [experts, dense.size(0), width], block_size=[1, bm, bn]
    ):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _gather_project_gated(
    dense,
    template,
    ptrs,
    offsets,
    arena,
    byte_offset,
    weight,
    capacity: hl.constexpr,
    save: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
    stored: hl.constexpr = False,
):
    """Read each live peer row once, then project the rows with paired W13 and gate them.

    The gather of ``_gather_project`` followed by the loop of
    ``helion_grouped._project_gated_mma``: ``weight`` is the paired copy of
    ``paired_gate_weight``, or with ``stored`` W13 itself, and the result is
    W2's input, [rows, F].
    """
    out = torch.empty(
        (dense.size(0), weight.size(1) // 2), dtype=dense.dtype, device=dense.device
    )
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([capacity, dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        if save:
            base = byte_offset[0]
            slot = base // 2 + (base * 0 + row) * dense.size(1)
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
        if save:
            hl.store(arena, [slot + d.index.to(torch.int64)], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [experts, dense.size(0), width], block_size=[1, bm, bn]
    ):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        rows = start + tm.index
        active = tm.index < size
        units = paired_gate_rows(tn.index, width // 2) if stored else tn
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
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
            [rows[:, None], cols],
            z.to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


def _gather_project_gated_arena(
    dense,
    template,
    ptrs,
    offsets,
    arena,
    byte_offset,
    field,
    weight,
    capacity: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
    stored: hl.constexpr = False,
):
    """Read each live peer row once, project the rows with paired W13, gate and save them.

    A training step's saving forward in one launch: the gather of
    ``_gather_project`` with its planner copy of the rows, followed by the
    loop of ``helion_grouped._project_gated_arena_mma``. The result is W2's
    input, [rows, F]; the rounded product goes to the planner's field at byte
    ``field[0]`` of the arena, where the backward reads it.
    """
    out = torch.empty(
        (dense.size(0), weight.size(1) // 2), dtype=dense.dtype, device=dense.device
    )
    experts, width, reduction = weight.shape
    half = width // 2
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r, d in hl.tile([capacity, dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        base = byte_offset[0]
        slot = base // 2 + (base * 0 + row) * dense.size(1)
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
        hl.store(arena, [slot + d.index.to(torch.int64)], value, extra_mask=live)
    hl.barrier()
    for group, tm, tn in hl.tile(
        [experts, dense.size(0), width], block_size=[1, bm, bn]
    ):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        rows = start + tm.index
        active = tm.index < size
        saved = (field[0] // 16) * 8
        units = paired_gate_rows(tn.index, width // 2) if stored else tn
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, units, tk].T)
        product = acc.to(torch.bfloat16)
        panels = product.reshape(tm.block_size, tn.block_size // 16, 2, 8).permute(
            0, 1, 3, 2
        )
        gate, up = hl.split(panels)
        gate = gate.reshape(tm.block_size, tn.block_size // 2)
        up = up.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        z = _gate_forward(
            gate.float(), up.float(), clamped, alpha, limit, situ, gate_beta, up_beta
        )
        hl.store(
            out,
            [rows[:, None], cols],
            z.to(torch.bfloat16),
            extra_mask=active[:, None],
        )
        hl.store(
            arena,
            [saved + rows[:, None] * width + cols],
            gate,
            extra_mask=active[:, None],
        )
        hl.store(
            arena,
            [saved + rows[:, None] * width + (cols + half)],
            up,
            extra_mask=active[:, None],
        )
    return out
