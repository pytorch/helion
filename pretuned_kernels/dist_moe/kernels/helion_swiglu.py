# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""BF16 SwiGLU-family operations over the distributed layer's activation arena."""

from __future__ import annotations


import helion
import helion.language as hl
import torch


def _ptx(instruction, *operands):
    """Return one PTX instruction over FP32 lanes, kept exactly as written.

    The native SiTU gate is Triton code, and matching its BF16 bit for bit
    takes its FP32 operations one for one. ``/`` there is ``div.full.f32``
    (the dividend times the reciprocal of the divisor) where this module's
    exact division rounds the quotient once, and the assembler contracts a
    ``*`` followed by a ``+`` or ``-`` into a fused multiply-add wherever it
    sees one: a product with two readers twice over, and the multiply inside
    that quotient with the sum after it. An instruction with a rounding
    modifier is neither changed nor fused.
    """
    slots = ", ".join(f"${index}" for index in range(len(operands) + 1))
    return hl.inline_asm_elementwise(
        f"{instruction} {slots};",
        ",".join(["=f", *["f"] * len(operands)]),
        list(operands),
        torch.float32,
        True,
        1,
    )


def _native_situ_sigmoid(tg, denominator):
    """Return sigmoid(x) from the gate tanh at the default bound, as native rounds it."""
    quotient = _ptx("div.full.f32", tg, denominator)
    return _ptx("add.rn.f32", quotient, torch.full_like(tg, 0.5))


def _gate_forward(x, y, clamped, alpha, limit, situ, gate_beta, up_beta, pinned=False):
    """Return the FP32 activation of one widened gate/up pair.

    ``pinned`` is for a kernel that computes this value beside the gradients
    of the same pair (``_publish_gate_gradients``). Plain SwiGLU's gradient
    fuses ``x * sigmoid(x)`` into a sum, as native's does; with the product
    shared between the two passes the compiler rounds it once for both
    readers and the sum is no longer fused (one BF16 ulp of the gate gradient
    in 70 of 1e9 sampled operands, run t1-u-renewexact-01). The forward's
    product is then spelled out: an instruction with a rounding modifier is
    neither shared nor fused, and is the plain product this gate computes
    alone. The clamped and SiTU gradients fuse no product of the forward
    (both passes are native's bit for bit beside each other, same run).
    """
    if clamped:
        g = torch.clamp_max(x, limit)
        u = torch.clamp(y, -limit, limit)
        s = 1.0 / (1.0 + torch.exp(-alpha * g))
        return g * s * (u + 1.0)
    if situ:
        tg = torch.tanh(x / gate_beta)
        tu = torch.tanh(y / up_beta)
        if gate_beta == 4.0:
            # The native forward fuses the square into the denominator.
            ones = torch.full_like(tg, 1.0)
            s = _native_situ_sigmoid(tg, _ptx("fma.rn.f32", tg, tg, ones))
        else:
            s = 1.0 / (1.0 + torch.exp(-x))
        return gate_beta * tg * s * (up_beta * tu)
    s = 1.0 / (1.0 + torch.exp(-x))
    return (_ptx("mul.rn.f32", x, s) if pinned else x * s) * y


def _gate_backward(x, y, dz, clamped, alpha, limit, situ, gate_beta, up_beta):
    """Return the FP32 gate and up gradients of one widened gate/up pair."""
    if clamped:
        g = torch.clamp_max(x, limit)
        u = torch.clamp(y, -limit, limit)
        s = 1.0 / (1.0 + torch.exp(-alpha * g))
        gate = g * s
        dx = torch.where(
            x > limit, 0.0, dz * (u + 1.0) * (s + alpha * g * s * (1.0 - s))
        )
        dy = torch.where((y >= -limit) & (y <= limit), dz * gate, 0.0)
        return dx, dy
    if situ:
        tg = torch.tanh(x / gate_beta)
        tu = torch.tanh(y / up_beta)
        if gate_beta == 4.0:
            # The native backward squares the gate tanh once, for the sigmoid
            # and for the slope of the bound, and fuses neither use.
            square = _ptx("mul.rn.f32", tg, tg)
            s = _native_situ_sigmoid(tg, 1.0 + square)
        else:
            s = 1.0 / (1.0 + torch.exp(-x))
        bounded = gate_beta * tg
        gate = bounded * s
        up = up_beta * tu
        if gate_beta == 4.0:
            # Its fused sums are the gate's derivative and the up slope.
            dx = dz * up * _ptx("fma.rn.f32", 1.0 - square, s, gate * (1.0 - s))
            dy = dz * gate * _ptx("fma.rn.f32", -tu, tu, torch.full_like(tu, 1.0))
        else:
            dx = dz * up * ((1.0 - tg * tg) * s + bounded * s * (1.0 - s))
            dy = dz * gate * (1.0 - tu * tu)
        return dx, dy
    s = 1.0 / (1.0 + torch.exp(-x))
    return dz * y * s * (1.0 + x - x * s), dz * x * s


# 1,024 columns of one row of gate/up pairs per block, one 16-byte packet per
# thread: the private tensors as tensors, the planner's rows through their
# device addresses (``cute_pointer_packets``). The source fixes only the row;
# every other choice here is one the search makes. The gate computes as well
# as moves, and a thread without a packet loop is the faster gate while the
# operands fit the L2. The instructions SiTU spells out (``_ptx``) are
# arithmetic of a lane like any other (``cute_asm_packets``).
_GATE_ROWS = helion.Config(
    block_sizes=[1024],
    num_threads=[128],
    cute_vector_widths=[1, 8],
    cute_lane_layouts=["blocked", "strided"],
    cute_pointer_packets=True,
    cute_asm_packets=True,
)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=_GATE_ROWS,
    fast_math=False,
    cute_exact_division=True,
)
def _private_gate_and_publish(
    arena_address,
    xy_offset,
    out_offset,
    count,
    condition,
    private_out,
    private_in,
    pair_row,
    out_row,
    capacity: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
):
    """Publish original private H1 and rounded H2 to their disjoint planner slots.

    The planner's H1 and H2 fields start at device-selected byte offsets of
    one arena, so each of their rows is addressed as a row at its device
    address. The published H1 is the private image, bit for bit.

    Without ``out_row`` (and ``out_offset``) the planner's H2 is not written:
    the private H2 is then the only copy, for a caller whose every reader of
    H2 takes the private rows.
    """
    width = private_out.size(1)
    for r, d in hl.tile([capacity, width], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        if condition is not None:
            live = live & (condition[0] != 0)
        base = arena_address[0]
        row64 = base * 0 + row  # byte offsets of a row are 64-bit products
        pairs = hl.stacktensor_like(
            pair_row, (base + xy_offset[0] + row64 * (4 * width)).to(torch.uint64)
        )
        if out_row is not None:
            out = hl.stacktensor_like(
                out_row, (base + out_offset[0] + row64 * (2 * width)).to(torch.uint64)
            )
        x_bf16 = hl.load(private_in, [row, d], extra_mask=live)
        y_bf16 = hl.load(private_in, [row, d.index + width], extra_mask=live)
        hl.store(pairs, [d], x_bf16, extra_mask=live)
        hl.store(pairs, [d.index + width], y_bf16, extra_mask=live)
        z = _gate_forward(
            x_bf16.float(),
            y_bf16.float(),
            clamped,
            alpha,
            limit,
            situ,
            gate_beta,
            up_beta,
        )
        rounded = z.to(torch.bfloat16)
        if out_row is not None:
            hl.store(out, [d], rounded, extra_mask=live)
        hl.store(private_out, [row, d], rounded, extra_mask=live)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=_GATE_ROWS,
    fast_math=False,
    cute_exact_division=True,
)
def _replay_gate_and_publish(
    arena: int,
    private_in: int,
    private_out: int,
    xy_offset,
    out_offset,
    count,
    private_when,
    pair_row,
    out_row,
    capacity: hl.constexpr,
    width: hl.constexpr,
    masked: hl.constexpr,
    retained: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
):
    """Rebuild H2 from the actual saved or recomputed H1 on every replay.

    A recomputing replay reads the private H1 of the new W13 projection,
    publishes it to the planner and mirrors H2 for W2. A retained epoch
    reads the planner's saved H1 and renews the planner's H2 alone: it
    samples neither private tensor and leaves every byte of the saved H1 and
    of the private H2 as it is.

    The planner predicate is read on the device, and the epoch chooses the
    address of the H1 it reads, so either source moves in the same packets.
    ``arena``, ``private_in`` and ``private_out`` are the device addresses of
    the arena, the private H1 and the private H2: scalars of the launch,
    since a device tensor of them would have to be written while a graph is
    captured.

    The published H1 and the mirror are stores only a recomputing replay
    has a use for. ``masked`` masks them on the epoch: a retained epoch then
    writes one row of H2 for the three rows of H1 and H2 it would repeat
    otherwise. That takes a compiler that conditions each packet store by
    itself (``cute_masked_packets``, ``replay_gate``): the packets of a row
    are otherwise one arm of the generated code under every mask of the
    row, and a retained epoch would move its rows element by element (192
    us against 114 for 24,576 rows). Without ``masked`` the epoch chooses
    addresses for the two stores as well and they repeat what a retained
    epoch does anyway, each row its own: the H1 packets it loaded go back
    where they came from, and the mirror writes the planner's H2 a second
    time. (One scratch row for every row's unused stores made the retained
    epoch four times the recomputing one: every block of the launch then
    wrote the same few cache lines.)

    Without ``retained`` (a ``masked`` gate only) the launch serves the
    recomputing replay alone: a retained epoch moves nothing here, and the
    launch that takes over its renewal of the planner's H2
    (``_gather_and_renew``) runs before the first reader of that H2.
    """
    for r, d in hl.tile([capacity, width], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        replay = private_when[0] != 0
        pairs_at = xy_offset[0]
        row64 = pairs_at * 0 + row  # byte offsets of a row are 64-bit products
        planner = arena + pairs_at + row64 * (4 * width)
        planner_out = arena + out_offset[0] + row64 * (2 * width)
        source = hl.stacktensor_like(
            pair_row,
            torch.where(replay, private_in + row64 * (4 * width), planner).to(
                torch.uint64
            ),
        )
        published = hl.stacktensor_like(pair_row, planner.to(torch.uint64))
        out = hl.stacktensor_like(out_row, planner_out.to(torch.uint64))
        mirror_at = private_out + row64 * (2 * width)
        if not masked:
            mirror_at = torch.where(replay, mirror_at, planner_out)
        mirror = hl.stacktensor_like(out_row, mirror_at.to(torch.uint64))
        recomputed = live & replay if masked else live
        if not retained:
            live = recomputed
        x_bf16 = hl.load(source, [d], extra_mask=live)
        y_bf16 = hl.load(source, [d.index + width], extra_mask=live)
        hl.store(published, [d], x_bf16, extra_mask=recomputed)
        hl.store(published, [d.index + width], y_bf16, extra_mask=recomputed)
        z = _gate_forward(
            x_bf16.float(),
            y_bf16.float(),
            clamped,
            alpha,
            limit,
            situ,
            gate_beta,
            up_beta,
        )
        rounded = z.to(torch.bfloat16)
        hl.store(out, [d], rounded, extra_mask=live)
        hl.store(mirror, [d], rounded, extra_mask=recomputed)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=_GATE_ROWS,
    fast_math=False,
    cute_exact_division=True,
)
def _publish_gate_gradients(
    arena: int,
    xy_offset,
    out_offset,
    dz_offset,
    h2_offset,
    count,
    private_dz,
    private_dxy,
    pair_row,
    dz_row,
    h2_row,
    capacity: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
):
    """Publish both planner gradients and supply W13 DGRAD with the same BF16 dxy.

    The planner's saved H1, dH2 and dxy fields are rows at device addresses
    of one arena, as in ``_private_gate_and_publish``; ``arena`` is its
    device address, a scalar of the launch. The published dH2 is the private
    image, bit for bit, negative zero and NaN payloads included.

    Without ``dz_row`` (and ``out_offset`` and ``dz_offset``) neither planner
    gradient is written: the private dxy is then the only copy, for a caller
    whose every reader of dH2 and dxy takes the private rows.

    With ``h2_row`` (and ``h2_offset``) the gate also renews the planner's H2
    from the saved H1 it reads, with the forward gate's arithmetic: the
    retained epoch's half of ``_replay_gate_and_publish``, for a caller whose
    first reader of that H2 follows this launch (``H2Renewal``). It renews on
    every epoch: a recomputing replay has published this H1 and its H2, and
    the same bits are stored again.

    ``private_dxy`` is the [rows, 2, width] view of the private gate/up
    gradient rows: the two halves of a row are then two rows of one pair, so
    their stores are apart at every width (as columns ``d`` and ``width + d``
    of one row they are apart only by the tile's mask, which a width below
    the block or off the packet does not show packet by packet).
    """
    width = private_dz.size(1)
    for r, d in hl.tile([capacity, width], block_size=[1, None]):
        row = r.begin
        live = row < count[0]
        pairs_at = xy_offset[0]
        row64 = pairs_at * 0 + row  # byte offsets of a row are 64-bit products
        pairs = hl.stacktensor_like(
            pair_row, (arena + pairs_at + row64 * (4 * width)).to(torch.uint64)
        )
        if dz_row is not None:
            grads = hl.stacktensor_like(
                pair_row, (arena + out_offset[0] + row64 * (4 * width)).to(torch.uint64)
            )
            incoming = hl.stacktensor_like(
                dz_row, (arena + dz_offset[0] + row64 * (2 * width)).to(torch.uint64)
            )
        if h2_row is not None:
            renewed = hl.stacktensor_like(
                h2_row, (arena + h2_offset[0] + row64 * (2 * width)).to(torch.uint64)
            )
        x = hl.load(pairs, [d], extra_mask=live).float()
        y = hl.load(pairs, [d.index + width], extra_mask=live).float()
        words = hl.load(private_dz, [row, d], extra_mask=live)
        if dz_row is not None:
            hl.store(incoming, [d], words, extra_mask=live)
        if h2_row is not None:
            # Beside the gradients: no product of the two passes is shared.
            z = _gate_forward(
                x, y, clamped, alpha, limit, situ, gate_beta, up_beta, pinned=True
            )
            hl.store(renewed, [d], z.to(torch.bfloat16), extra_mask=live)
        dx, dy = _gate_backward(
            x, y, words.float(), clamped, alpha, limit, situ, gate_beta, up_beta
        )
        dx_bf16 = dx.to(torch.bfloat16)
        dy_bf16 = dy.to(torch.bfloat16)
        if dz_row is not None:
            hl.store(grads, [d], dx_bf16, extra_mask=live)
            hl.store(grads, [d.index + width], dy_bf16, extra_mask=live)
        hl.store(private_dxy, [row, 0, d], dx_bf16, extra_mask=live)
        hl.store(private_dxy, [row, 1, d], dy_bf16, extra_mask=live)
