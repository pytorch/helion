"""Ordinary batched MXFP8 language program, its operands and a torch reference
for codegen and device tests of the batched block-scaled lowering."""

from __future__ import annotations

from typing import Annotated

import torch

from .cute_batched_block_scaled import _offset
import helion
import helion.language as hl

# Forms that quantize the gate again, and the gated values of one window.
# "glu8_mx_fixed" is "glu8_mx" on a column tile the kernel fixes at 128. The
# last six break a proof: a sum of a product, which the generic lowering
# contracts and a replay does not, windows counted in half steps, codes
# stored by row instead of in the atoms a contraction reads, codes at turned
# addresses, a payload and windows viewed by the row tile where the gate's
# columns are the column tile's, and a gate of more operations than a
# program holds.
MX_WINDOWS = {
    "glu8_mx": 32,
    "clamped_mx": 32,
    "bounded_mx": 32,
    "glu8_mx16": 16,
    "glu8_mx_indexed": 32,
    "glu8_mx_fixed": 32,
    "mx_product_sum": 32,
    "mx_other_window": 32,
    "mx_natural_codes": 32,
    "mx_turned_codes": 32,
    "mx_row_windows": 32,
    "mx_deep": 32,
}
# Forms without the two multipliers that scale the product by one scalar.
FACTORS = {"factor": 0.75, "negated": -1.0}


def mx_scale_inverse(mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The E8M0 code of an FP32 peak, rounded up, and its exact reciprocal."""
    code = hl.inline_asm_elementwise(
        "{ .reg .b16 p; cvt.rp.ue8m0x2.f32 p, 0.0, $1; cvt.u32.u16 $0, p; }",
        "=r,f",
        [mag * (1.0 / 448.0)],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )
    inv = hl.inline_asm_elementwise(
        "mov.b32 $0, $1;",
        "=f,r",
        [(254 - code) << 23],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )
    return code.to(torch.uint8), torch.where(code == 255, float("nan"), inv)


def ieee_quotient(x: torch.Tensor, divisor: float) -> torch.Tensor:
    """``x / divisor`` rounded once: torch multiplies by the reciprocal."""
    return hl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [x, torch.full_like(x, divisor)],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )


def paired_gate(form: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The gate a form computes from the FP32 values of the two panels."""
    if form in ("clamped", "clamped_mx"):
        x = torch.where(x < 4.75, x, 4.75)
        lo = torch.where(y > -4.75, y, -4.75)
        y = torch.where(lo < 4.75, lo, 4.75) + 1.0
        sig = 1.0 / (1.0 + torch.exp(-(1.625 * x)))
    elif form in ("bounded_mx", "mx_product_sum"):
        # Outside the SiLU family: both sides bounded by the tanh of an IEEE
        # quotient, and a rational sigmoid of the bounded one whose
        # ``1 + t * t`` rounds once.
        t = torch.tanh(ieee_quotient(x, 4.0))
        if form == "bounded_mx":
            sig = 0.5 + t / torch.addcmul(torch.full_like(t, 1.0), t, t)
        else:
            sig = 0.5 + t / (1.0 + t * t)
        x = 4.0 * t
        y = 2.5 * torch.tanh(ieee_quotient(y, 2.5))
    else:
        sig = 1.0 / (1.0 + torch.exp(-x))
    return (x * sig) * y


def quant_mx_group(val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 block quantization: the E4M3 payload of each row of ``val``
    (one window, 32 values in the format) and its E8M0 scale code."""
    mag = torch.where(torch.isnan(val), float("inf"), val.abs()).amax(dim=1)
    scale, inv = mx_scale_inverse(mag)
    return (val * inv[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)
def batched_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    edges: torch.Tensor,
    form: Annotated[str, hl.constexpr],
    row: torch.Tensor | None = None,
    post: torch.Tensor | None = None,
    routes: torch.Tensor | None = None,
    owners: torch.Tensor | None = None,
    other: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    k_bounds: torch.Tensor | None = None,
    base: torch.Tensor | None = None,
    batch_count: torch.Tensor | None = None,
    gate_table: torch.Tensor | None = None,
    up_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[e] = a[e] @ b[e].T`` on E4M3 data with E8M0 scales per 32 K
    elements, each batch on its own device-bounded rows.

    ``form`` selects the epilogue ("plain", "glu8", "glu8_bf16", "clamped",
    "scaled", "placed", the ``FACTORS`` forms: the product times one scalar,
    and the ``MX_WINDOWS`` forms: the gate quantized
    again to E4M3 in ``out`` with the E8M0 code of every window in the
    atoms of ``scales``) or one deliberate defect of the batch proof. The
    "leading" forms ("leading", "leading_placed", "k_prefix_leading") take
    ``b`` as ``[E, K, columns]`` and contract its rows: ``out[e] = a[e] @
    b[e]``. With ``k_bounds`` (the "k_prefix" forms) each batch contracts
    the whole 128-element K blocks that begin before ``k_bounds[e + 1] -
    k_bounds[e]``: both operands and their scales are loaded under that
    mask. With ``base`` (the "flat" forms) ``out`` is one-dimensional and
    takes the live rows of every batch, one batch behind the other, from
    element ``base[1] // 2``. ``batch_count`` gives the grid its batch count
    as a device value. The "beside" forms add a statement of the kernel's
    own after the product's store, on ``other`` (one element per column):
    a store, an atomic, a store under a condition, or a device print of its
    elements. The "indexed" forms name a tile by its ``.index`` where the
    others pass the tile: "placed_indexed" the rows in the route load of a
    row placement and "placed_indexed_column" the columns in its two stores
    (both on the operands of "placed"), "glu8_mx_indexed" the rows in the
    payload store of the window program of "glu8_mx", "indexed_lhs_row" and
    "indexed_rhs_row" the rows in an operand's load.
    """
    groups = a.size(2) // 32
    leading = form in ("leading", "leading_placed", "k_prefix_leading", "flat_leading")
    for batch, m, n in hl.tile(
        (
            a.size(0) if batch_count is None else batch_count,
            a.size(1),
            b.size(2 if leading else 1),
        ),
        block_size=(1, None, 128 if form == "glu8_mx_fixed" else None),
    ):
        e = batch.begin
        other_e = (e + 1) % a.size(0)
        g = hl.arange(groups)
        left_at = [
            other_e if form == "other_scale" else e,
            # "transposed_scale": the groups along the first axis, which has
            # dot_scaled's shape only where a row tile has as many rows as K
            # has groups.
            _offset(m.index[None, :], g[:, None], groups)
            if form == "transposed_scale"
            else _offset(m.index[:, None], g[None, :], groups),
        ]
        if form == "natural_scale":
            right_at = [e, n.index[:, None] * groups + g[None, :]]
        else:
            right_at = [e, _offset(n.index[:, None], g[None, :], groups)]
        if k_bounds is not None:
            # "k_wide_positions": the data's mask compared in 64 bits, its
            # scales' in 32.
            depth = (
                hl.arange(a.size(2), dtype=torch.int64)
                if form == "k_wide_positions"
                else hl.arange(a.size(2))
            )
            span_k = k_bounds[e + 1] - k_bounds[0 if form == "k_other_edge" else e]
            # "k_block_whole": one block longer than any K, so all of K or
            # nothing. "k_block_wrapped": a block 32-bit positions do not
            # hold, which they multiply by as 128.
            block = (
                256
                if form == "k_block_256"
                else 96
                if form == "k_block_96"
                else 2**31 - 128
                if form == "k_block_whole"
                else 2**32 + 128
                if form == "k_block_wrapped"
                else 128
            )
            if form == "k_ragged":
                keep = depth < span_k
            else:
                keep = depth // block * block < span_k
            # The block of every 32-element scale group.
            if form == "k_scale_block":
                kept = g // 8 * 256 < span_k
            else:
                kept = g // (block // 32) * block < span_k
            if form == "k_plain_scales":
                left = sa[left_at[0], left_at[1]]
            else:
                left = hl.load(sa, [left_at[0], left_at[1]], extra_mask=kept[None, :])
            right = hl.load(sb, [right_at[0], right_at[1]], extra_mask=kept[None, :])
            if form == "k_one_side":
                lhs = a[e, m, :]
            else:
                lhs = hl.load(a, [e, m, slice(None)], extra_mask=keep[None, :])
            if leading:
                rhs = hl.load(b, [e, slice(None), n], extra_mask=keep[:, None])
            else:
                rhs = hl.load(b, [e, n, slice(None)], extra_mask=keep[None, :]).T
        else:
            left = sa[left_at[0], left_at[1]]
            right = sb[right_at[0], right_at[1]]
            lhs = a[e, m.index if form == "indexed_lhs_row" else m, :]
            if leading:
                rhs = b[e, :, n]
            else:
                rhs = b[
                    other_e if form == "other_weight" else e,
                    n.index if form == "indexed_rhs_row" else n,
                    :,
                ].T
        acc = hl.dot_scaled(lhs, left, "e4m3", rhs, right, "e4m3")
        span = edges[e + 1] - edges[0 if form == "other_edge" else e]
        live = (m.index < span)[:, None]
        if row is not None and post is not None:
            value = ((acc * row[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        elif form == "factor":
            value = (acc * 0.75).to(torch.bfloat16)
        elif form == "negated":
            value = (acc * -1.0).to(torch.bfloat16)
        else:
            value = acc.to(torch.bfloat16)
        quantized = form in MX_WINDOWS
        if quantized or form in ("glu8", "glu8_bf16", "clamped"):
            pairs = value.reshape(m.block_size, n.block_size // 16, 2, 8)
            x, y = hl.split(pairs.permute(0, 1, 3, 2))
            x = x.reshape(m.block_size, n.block_size // 2)
            y = y.reshape(m.block_size, n.block_size // 2)
            if gate_table is None and up_table is None:
                gate = paired_gate(form, x.float(), y.float())
            else:
                gate_factor = x.float()
                if gate_table is not None:
                    gate_factor = hl.load(
                        gate_table, [x.view(torch.int16).to(torch.int32) & 65535]
                    )
                up_factor = y.float()
                if up_table is not None:
                    up_factor = hl.load(
                        up_table, [y.view(torch.int16).to(torch.int32) & 65535]
                    )
                gate = gate_factor * up_factor
            if form == "mx_deep":
                # More than twice the entries of a window program.
                for _ in hl.static_range(600):
                    gate = torch.tanh(gate)
            col = n.begin // 2 + hl.arange(n.block_size // 2)
            if form == "glu8_bf16":
                hl.store(out, [e, m, col], gate.to(torch.bfloat16), extra_mask=live)
            elif quantized and scales is not None:
                # One code per window of gated values of a row.
                width = 16 if form == "glu8_mx16" else 32
                # "mx_row_windows": the quantizer's views and its windows'
                # origin by the row tile, which has the column tile's size
                # under block sizes that are equal.
                by = m if form == "mx_row_windows" else n
                windows = by.block_size // (2 * width)
                payload, code = quant_mx_group(
                    gate.reshape(m.block_size * windows, width)
                )
                hl.store(
                    out,
                    [e, m.index if form == "glu8_mx_indexed" else m, col],
                    payload.reshape(m.block_size, by.block_size // 2),
                    extra_mask=live,
                )
                step = width if form == "mx_other_window" else 2 * width
                window = by.begin // step + hl.arange(windows)
                per_row = out.size(2) // width
                if form == "mx_natural_codes":
                    address = m.index[:, None] * per_row + window[None, :]
                elif form == "mx_turned_codes":
                    # The row along the second dim and the window along the
                    # first: with as many rows as windows a tile of the same
                    # shape, whose codes land at the turned addresses.
                    address = _offset(m.index[None, :], window[:, None], per_row)
                else:
                    address = _offset(m.index[:, None], window[None, :], per_row)
                hl.store(
                    scales,
                    [e, address],
                    code.reshape(m.block_size, windows),
                    extra_mask=live,
                )
            else:
                hl.store(out, [e, m, col], gate, extra_mask=live)
        elif routes is not None and owners is not None and other is not None:
            code = routes[e, m.index] if form == "placed_indexed" else routes[e, m]
            slots = out.size(0)
            offset = code % slots
            tag = e * a.size(1) + m.index
            for peer in hl.static_range(2):
                target = out if peer == 0 else other
                match = (code // slots == peer) & (owners[peer, offset] == tag)
                hl.store(
                    target,
                    [offset, n.index if form == "placed_indexed_column" else n],
                    value,
                    extra_mask=live & match[:, None],
                )
        elif form == "unbounded":
            out[e, m, n] = value
        elif base is not None:
            width = b.size(2 if leading else 1)
            if form == "flat_narrow":
                # A zero-dimensional int64 and an int32 tile index: an int32 sum.
                first = base[1] // 2 + edges[e] * width
                at = first + m.index[:, None] * width + n.index[None, :]
            elif form == "flat_narrow_unit":
                # An int32 offset divided by a unit int32 does not hold: the
                # division is by -2**31, and its quotient is widened.
                first = (base[1] // 2**31).to(torch.int64) + edges[e].to(
                    torch.int64
                ) * width
                at = first + m.index[:, None].to(torch.int64) * width + n.index[None, :]
            else:
                unit = (
                    3 if form == "flat_unit3" else 2**32 if form == "flat_unit33" else 2
                )
                front = edges[e + 1] if form == "flat_next_edge" else edges[e]
                first = base[1].to(torch.int64) // unit + front.to(torch.int64) * width
                at = first + m.index[:, None].to(torch.int64) * width + n.index[None, :]
                if form == "flat_doubled":
                    # One sum that shares its operands: 2**24 paths through it.
                    for _ in hl.static_range(24):
                        at = at + at
            hl.store(out, [at], value, extra_mask=live)
        else:
            hl.store(out, [e, m, n], value, extra_mask=live)
            if other is not None:
                marks = (n.index // 16).to(other.dtype)
                if form == "beside_store":
                    other[n] = marks
                elif form == "beside_atomic":
                    hl.atomic_add(other, [n], marks)
                elif form == "beside_nested":
                    if edges[e] >= 0:
                        other[n] = marks
                elif form == "beside_print":
                    hl.device_print("column ", other[n])
    return out


# Forms that mask the operands along K: three that plan, then the defects.
K_PREFIX_FORMS = (
    "k_prefix",
    "k_prefix_leading",
    "k_block_256",
    "k_block_whole",
    "k_one_side",
    "k_plain_scales",
    "k_scale_block",
    "k_ragged",
    "k_block_96",
    "k_other_edge",
    "k_wide_positions",
    "k_block_wrapped",
)


# Forms that store into a flat destination: two that plan, then the defects.
FLAT_FORMS = (
    "flat",
    "flat_leading",
    "flat_narrow",
    "flat_unit3",
    "flat_next_edge",
    "flat_unit33",
    "flat_strided_base",
    "flat_doubled",
    "flat_narrow_unit",
)

# Forms on the operands of a row placement: its two tables and its second
# destination follow the product's.
PLACED_FORMS = ("placed", "leading_placed", "placed_indexed", "placed_indexed_column")


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)
def gate_rows(
    h: torch.Tensor, out: torch.Tensor, form: Annotated[str, hl.constexpr]
) -> torch.Tensor:
    """``paired_gate`` through the generic lowering: rounded rows
    ``[rows, groups, 2, 8]`` (eight gate columns, then their eight up
    columns) to ``[rows, groups, 8]`` in FP32. The reference of a gate the
    batched consumer replays in its epilogue."""
    for m, g in hl.tile(h.shape[:2]):
        x = h[m, g, 0, :].float()
        y = h[m, g, 1, :].float()
        out[m, g, :] = paired_gate(form, x, y)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)
def quant_rows(
    x: torch.Tensor,
    out: torch.Tensor,
    codes: torch.Tensor,
    width: Annotated[int, hl.constexpr],
) -> torch.Tensor:
    """``quant_mx_group`` through the generic lowering on FP32 rows: the
    payload of every row and the natural ``[rows, windows]`` codes of its
    windows of ``width`` values (column tiles of whole windows)."""
    for m, n in hl.tile(x.shape):
        windows = n.block_size // width
        payload, code = quant_mx_group(x[m, n].reshape(m.block_size * windows, width))
        out[m, n] = payload.reshape(m.block_size, n.block_size)
        w = n.begin // width + hl.arange(windows)
        hl.store(
            codes, [m.index[:, None], w[None, :]], code.reshape(m.block_size, windows)
        )
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)
def gathered_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``batched_mxfp8`` ("plain") behind the mover of its row operand: the
    first loop copies every row of ``a`` inside its batch's count from the
    address ``ptrs`` holds for it, four bytes a word (a zero address clears
    the row), and the second contracts the rows.  Two roots one launch can
    run (``cross_loop_pipeline="companion"``)."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        source_batch = row // rows
        moved = row % rows < edges[source_batch + 1] - edges[source_batch]
        address = hl.load(ptrs, [row], extra_mask=moved)
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=moved & (address != 0))
        hl.store(flat, [row, lane], word, extra_mask=moved)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)
def gathered_mxfp8_gate(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``gathered_mxfp8`` with the "glu8_mx" epilogue of ``batched_mxfp8``:
    the gate quantized again, its bytes and the atoms of its codes in the
    two results."""
    batches, rows, k = a.shape
    groups = k // 32
    columns = b.size(1)
    out = torch.empty(
        (batches, rows, columns // 2), dtype=torch.float8_e4m3fn, device=a.device
    )
    # ``atom_bytes(rows, columns // 64)``, as arithmetic a prelude may hold.
    atoms = ((rows + 127) // 128) * 128 * ((columns // 64 + 3) // 4) * 4
    scales = torch.empty((batches, atoms), dtype=torch.uint8, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        source_batch = row // rows
        moved = row % rows < edges[source_batch + 1] - edges[source_batch]
        address = hl.load(ptrs, [row], extra_mask=moved)
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=moved & (address != 0))
        hl.store(flat, [row, lane], word, extra_mask=moved)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, columns), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        value = acc.to(torch.bfloat16)
        pairs = value.reshape(m.block_size, n.block_size // 16, 2, 8)
        x, y = hl.split(pairs.permute(0, 1, 3, 2))
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        gate = paired_gate("glu8_mx", x, y)
        col = n.begin // 2 + hl.arange(n.block_size // 2)
        windows = n.block_size // 64
        payload, code = quant_mx_group(gate.reshape(m.block_size * windows, 32))
        hl.store(
            out,
            [e, m, col],
            payload.reshape(m.block_size, n.block_size // 2),
            extra_mask=live,
        )
        window = n.begin // 64 + hl.arange(windows)
        address = _offset(m.index[:, None], window[None, :], columns // 64)
        hl.store(
            scales,
            [e, address],
            code.reshape(m.block_size, windows),
            extra_mask=live,
        )
    return out, scales


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)
def moved_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    source: torch.Tensor,
    extra: torch.Tensor,
    saved: torch.Tensor,
) -> torch.Tensor:
    """``batched_mxfp8`` ("plain") behind two movers over the rows of its
    batch: the rows of its row operand, word by word from ``source``, and the
    rows of ``extra``, saved, which the contraction does not read.  Three
    roots one launch can run (``cross_loop_pipeline="companion"``): a
    companion warp runs both movers' tasks of a row."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        hl.store(flat, [row, lane], hl.load(source, [row, lane]))
    for r, lane in hl.tile([batches * rows, extra.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(saved, [row, lane], hl.load(extra, [row, lane]))
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


def moved_mxfp8_config(
    words: int, extra: int, *, warps: int = 2, chunk: int = 4, **overrides: object
) -> helion.Config:
    """``moved_mxfp8`` as one launch: both movers a warp per row (rows of
    ``words`` and of ``extra`` words) on ``warps`` companion warps of the
    contraction's CTAs, and ``batched_mxfp8_config`` for the rest."""
    return helion.Config(
        cross_loop_pipeline="companion",
        cute_companion_warps=warps,
        cute_companion_chunk=chunk,
        cute_companion_configs=[
            {"block_sizes": [words], "num_threads": [32]},
            {"block_sizes": [extra], "num_threads": [32]},
            dict(batched_mxfp8_config(**overrides).config),
        ],
    )


def moved_mxfp8_operands(
    device: torch.device | str,
    *,
    e: int = 3,
    m: int = 128,
    k: int = 512,
    columns: int = 128,
    extra: int = 32,
) -> tuple:
    """Uninitialized operands of ``moved_mxfp8`` in its argument order."""
    a, b, sa, sb, _, edges, _ = batched_mxfp8_operands(
        device, e=e, m=m, k=k, columns=columns
    )
    source = torch.empty(e * m, k // 4, dtype=torch.int32, device=device)
    rows = torch.empty(e * m, extra, dtype=torch.int32, device=device)
    return a, b, sa, sb, edges, source, rows, torch.empty_like(rows)


def gathered_mxfp8_config(
    words: int, *, warps: int = 2, chunk: int = 4, rows: int = 1, **overrides: object
) -> helion.Config:
    """``gathered_mxfp8`` as one launch: the mover of rows of ``words`` words
    on ``warps`` companion warps of the contraction's CTAs, a warp per row
    with sixteen-byte packets, and ``batched_mxfp8_config`` for the rest.
    With ``rows`` above one a warp keeps that many rows of its ticket in
    flight; the mover then proves its bounds from the launch, which a task
    of several rows needs."""
    mover: dict[str, object] = {
        "block_sizes": [1 << (words - 1).bit_length()],
        "num_threads": [32],
        "cute_vector_widths": [1, 4],
        "cute_lane_layouts": ["blocked", "strided"],
        "cute_pointer_packets": True,
    }
    if rows != 1:
        mover["cute_proven_bounds"] = True
    return helion.Config(
        cross_loop_pipeline="companion",
        cute_companion_warps=warps,
        cute_companion_chunk=chunk,
        cute_companion_rows=rows,
        cute_companion_configs=[
            mover,
            dict(batched_mxfp8_config(**overrides).config),
        ],
    )


def gathered_mxfp8_operands(
    device: torch.device | str,
    *,
    e: int = 3,
    m: int = 137,
    k: int = 512,
    columns: int = 128,
    sources: int = 64,
) -> tuple:
    """Uninitialized operands of ``gathered_mxfp8`` in its argument order,
    then the ``sources`` rows the pointers may name."""
    a, b, sa, sb, _, edges, _ = batched_mxfp8_operands(
        device, e=e, m=m, k=k, columns=columns
    )
    ptrs = torch.empty(e * m, dtype=torch.int64, device=device)
    row_like = torch.empty(k // 4, dtype=torch.int32, device=device)
    source = torch.empty(sources, k, dtype=torch.float8_e4m3fn, device=device)
    return a, b, sa, sb, edges, ptrs, row_like, source


def batched_mxfp8_config(**overrides: object) -> helion.Config:
    return helion.Config.from_dict(
        {
            "block_sizes": [64, 32],
            "pid_type": "flat",
            "cute_scaled_mma": True,
            "cute_scaled_prepare": "fused",
            "cute_scaled_cluster_m": 1,
            "cute_scaled_tile_n": 128,
            "cute_scaled_tile_k": 128,
            "cute_scaled_stages": 2,
            "cute_collective_mma": False,
        }
        | overrides
    )


def atom_bytes(rows: int, groups: int) -> int:
    """Bytes of one batch's scale atoms: 128-row tiles by four-group quads."""
    return ((rows + 127) // 128) * 128 * ((groups + 3) // 4) * 4


def batched_mxfp8_operands(
    device: torch.device | str,
    form: str = "plain",
    *,
    e: int = 3,
    m: int = 137,
    k: int = 256,
    columns: int = 128,
    slots: int = 139,
) -> tuple:
    """Uninitialized operands of ``batched_mxfp8`` in its argument order."""
    groups = k // 32
    a = torch.empty(e, m, k, dtype=torch.float8_e4m3fn, device=device)
    leading = form.startswith("leading") or form in ("k_prefix_leading", "flat_leading")
    weight = (k, columns) if leading else (columns, k)
    b = torch.empty(e, *weight, dtype=torch.float8_e4m3fn, device=device)
    sa = torch.empty(e, atom_bytes(m, groups), dtype=torch.uint8, device=device)
    sb = torch.empty(e, atom_bytes(columns, groups), dtype=torch.uint8, device=device)
    edges = torch.empty(e + 1, dtype=torch.int64, device=device)
    if form in ("glu8", "clamped"):
        out = torch.empty(e, m, columns // 2, dtype=torch.float32, device=device)
    elif form == "glu8_bf16":
        out = torch.empty(e, m, columns // 2, dtype=torch.bfloat16, device=device)
    elif form in MX_WINDOWS:
        out = torch.empty(e, m, columns // 2, dtype=torch.float8_e4m3fn, device=device)
    elif form in PLACED_FORMS:
        out = torch.empty(slots, columns, dtype=torch.bfloat16, device=device)
    elif form in FLAT_FORMS:
        # Every row of every batch and the elements in front of the first.
        out = torch.empty(e * m * columns + 64, dtype=torch.bfloat16, device=device)
    else:
        out = torch.empty(e, m, columns, dtype=torch.bfloat16, device=device)
    args: tuple = (a, b, sa, sb, out, edges, form)
    if form in ("scaled", "placed_scaled"):
        args += (torch.ones(e, m, device=device), torch.ones(e, device=device))
    elif form in PLACED_FORMS:
        args += (None, None)
    if form in PLACED_FORMS:
        args += (
            torch.empty(e, m, dtype=torch.int32, device=device),
            torch.empty(2, slots, dtype=torch.int32, device=device),
            torch.empty_like(out),
        )
    if form in MX_WINDOWS:
        atoms = atom_bytes(m, columns // (2 * MX_WINDOWS[form]))
        args += (None,) * 5 + (torch.empty(e, atoms, dtype=torch.uint8, device=device),)
    if form in K_PREFIX_FORMS:
        # No multiplier, placement or codes: the K bounds are the last argument.
        args += (None,) * 6 + (torch.empty(e + 1, dtype=torch.int64, device=device),)
    if form in FLAT_FORMS:
        # No multiplier, placement, codes or K bound: the offsets are the last
        # argument.
        base = torch.empty(
            4,
            dtype=torch.int32 if form == "flat_narrow_unit" else torch.int64,
            device=device,
        )
        # "flat_strided_base": every other element of a longer tensor.
        args += (None,) * 7 + (base[::2] if form == "flat_strided_base" else base[:2],)
    return args


def place_scales(natural: torch.Tensor) -> torch.Tensor:
    """``[E, rows, groups]`` scale bytes in the atom layout ``[E, atom_bytes]``,
    zero in every padded row and group."""
    e, rows, groups = natural.shape
    atoms = torch.zeros(
        e, atom_bytes(rows, groups), dtype=natural.dtype, device=natural.device
    )
    row = torch.arange(rows, device=natural.device)[:, None]
    group = torch.arange(groups, device=natural.device)[None, :]
    atoms[:, _offset(row, group, groups).flatten()] = natural.reshape(e, -1)
    return atoms


def reference_product(
    a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
) -> torch.Tensor:
    """FP64 ``a @ b.T`` per batch of E4M3 data and natural E8M0 exponent bytes."""

    def decode(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        # E8M0: 2 ** (code - 127), and code 255 is NaN.
        code = scale.to(torch.float64)
        factor = torch.where(code == 255, torch.nan, torch.exp2(code - 127.0))
        return data.to(torch.float32).to(torch.float64) * factor.repeat_interleave(
            32, dim=-1
        )

    return decode(a, sa) @ decode(b, sb).transpose(1, 2)
