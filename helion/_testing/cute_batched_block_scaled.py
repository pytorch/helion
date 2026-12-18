"""Ordinary batched NVFP4 language program and small data geometry for codegen and device tests."""

from __future__ import annotations

from typing import Annotated

import torch

import helion
import helion.language as hl


def _offset(row: torch.Tensor, group: torch.Tensor, groups: int) -> torch.Tensor:
    return (
        ((row // 128) * ((groups + 3) // 4) + group // 4) * 512
        + row % 32 * 16
        + row % 128 // 32 * 4
        + group % 4
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def batched_contraction(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    row: torch.Tensor,
    post: torch.Tensor,
    edges: torch.Tensor,
    form: hl.constexpr,
    routes: torch.Tensor | None = None,
    owners: torch.Tensor | None = None,
    other: torch.Tensor | None = None,
    row_count: Annotated[int | None, hl.constexpr] = None,
    slot_count: Annotated[int | None, hl.constexpr] = None,
    batch_count: torch.Tensor | None = None,
    gate_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """``row_count`` and ``slot_count`` give a row placement the row count of
    its owner tag and its slot count as literals (the form whose rows a
    binding with dynamic shapes proves) instead of the sizes of ``a`` and
    ``out``; ``batch_count`` gives the grid its batch count as a device
    value. The "beside" forms add a statement of the kernel's own after the
    product's store, on ``other`` (one element per column): a store, an
    atomic, a store under a condition, or a device print of its elements.
    The "indexed" forms name a tile by its ``.index`` where the others pass
    the tile: "indexed_route" the rows in the route load of a row placement,
    "indexed_column" the columns in its two stores, "indexed_glu" the rows
    in the store of the gated product, and "indexed_lhs_row",
    "indexed_lhs_group", "indexed_rhs_group", "indexed_rhs_column" one
    subscript of a packed operand's load. "noisy" adds a random value to the
    stored product. ``gate_table`` supplies the FP32 factor for the rounded
    BF16 gate panel."""
    groups = a.size(2)
    for expert, m, n in hl.tile(
        (a.size(0) if batch_count is None else batch_count, a.size(1), b.size(3)),
        block_size=(1, None, None),
    ):
        e = expert.begin
        we = (e + 1) % a.size(0) if form == "other_weight" else e
        if form == "end_weight":
            we = expert.end
        sfe = (e + 1) % a.size(0) if form == "other_scale" else e
        post_e = (e + 1) % a.size(0) if form == "other_post" else e
        acc = hl.zeros((m, n), dtype=torch.float32)
        for g in hl.tile(groups):
            lhs = sa[e, _offset(m.index[:, None], g.index[None, :], groups)].to(
                torch.float32
            )
            rhs = sb[sfe, _offset(n.index[None, :], g.index[:, None], groups)].to(
                torch.float32
            )
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(
                    a[
                        e,
                        m.index if form == "indexed_lhs_row" else m,
                        g.index if form == "indexed_lhs_group" else g,
                        byte,
                    ]
                )
                if form == "tile_id_rhs":
                    packed_b = b[we, n.id, g, byte, n]
                else:
                    packed_b = b[
                        we,
                        g.index if form == "indexed_rhs_group" else g,
                        byte,
                        n.index if form == "indexed_rhs_column" else n,
                    ]
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(packed_b)
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * lhs.unsqueeze(2)
                    * rhs.unsqueeze(0)
                ).sum(1)
        span = edges[e + 1] - edges[0 if form == "other_edge" else e]
        result = ((acc * row[e, m].unsqueeze(1)) * post[post_e]).to(torch.bfloat16)
        if form == "noisy":
            result = result + torch.rand_like(result)
        if form == "scalar_store":
            hl.store(out, [e, m, n], e, extra_mask=acc > 0)
        elif form in (
            "glu4",
            "glu8",
            "glu16",
            "indexed_glu",
            "swapped_glu",
            "shifted_glu",
            "other_half",
            "product_glu",
            "clamped_glu",
            "clamp_up",
            "unequal_clamp",
        ):
            group = 4 if form == "glu4" else 16 if form == "glu16" else 8
            pairs = result.reshape(m.block_size, n.block_size // (2 * group), 2, group)
            x, y = hl.split(pairs.permute(0, 1, 3, 2))
            raw_x = x.reshape(m.block_size, n.block_size // 2)
            x = raw_x.float()
            y = y.reshape(m.block_size, n.block_size // 2).float()
            if form == "clamp_up":
                # A table supplies the full gate. A direct gate has an
                # ordered upper bound, which disagrees on NaN inputs.
                y = torch.clamp(y, -4.75, 4.75) + 1.0
            elif form in ("clamped_glu", "unequal_clamp"):
                lo = torch.where(y > -4.75, y, -4.75)
                y = (
                    torch.where(lo < 4.75, lo, 5.0 if form == "unequal_clamp" else 4.75)
                    + 1.0
                )
            if gate_table is not None:
                index = raw_x.view(torch.int16).to(torch.int32) & 65535
                factor = hl.load(gate_table, [index])
            else:
                if form in ("clamped_glu", "clamp_up", "unequal_clamp"):
                    x = torch.where(x < 4.75, x, 4.75)
                    sig = 1.0 / (1.0 + torch.exp(-(1.625 * x)))
                else:
                    sig = 1.0 / (1.0 + torch.exp(-(y if form == "swapped_glu" else x)))
                factor = x * sig
            gate = factor * (x if form == "other_half" else y)
            col = n.begin // 2 + hl.arange(n.block_size // 2)
            if form == "shifted_glu":
                col = col + 1
            hl.store(
                out,
                [e, m.index if form == "indexed_glu" else m, col],
                gate if form == "product_glu" else gate.to(torch.bfloat16),
                extra_mask=(m.index < span)[:, None],
            )
        elif routes is not None and owners is not None and other is not None:
            live = (m.index < span)[:, None]
            code = routes[e, m.index] if form == "indexed_route" else routes[e, m]
            slots = out.size(0) if slot_count is None else slot_count
            offset = code % slots
            tag = e * (a.size(1) if row_count is None else row_count) + m.index
            for peer in hl.static_range(2):
                target = out if peer == 0 else other
                source = (1 - peer) if form == "opposite_owner" else peer
                if form == "float_divisor":
                    which = code // float(slots) == peer
                else:
                    which = code // slots == peer
                if form == "missing_inverse":
                    match = which
                else:
                    match = which & (
                        owners[source, offset]
                        == (tag + 1 if form == "shift_tag" else tag)
                    )
                hl.store(
                    target,
                    [offset, n.index if form == "indexed_column" else n],
                    result,
                    extra_mask=live & match[:, None],
                )
        else:
            hl.store(out, [e, m, n], result, extra_mask=(m.index < span)[:, None])
            if other is not None:
                marks = (n.index // 16).to(other.dtype)
                if form == "beside_store":
                    other[n] = marks
                elif form == "beside_atomic":
                    hl.atomic_add(other, [n], marks)
                elif form == "beside_nested":
                    if post[e] > 0:
                        other[n] = marks
                elif form == "beside_print":
                    hl.device_print("column ", other[n])
    return out


def batched_config() -> helion.Config:
    return helion.Config(
        block_sizes=[64, 32, 2],
        num_threads=[4, 32, 1],
        pid_type="flat",
        cute_scaled_mma=True,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=1,
        cute_scaled_tile_n=128,
        cute_scaled_tile_k=128,
        cute_scaled_stages=2,
        cute_collective_mma=False,
    )


def batched_operands(
    device: torch.device | str,
    *,
    e: int = 3,
    m: int = 137,
    groups: int = 8,
    columns: int = 128,
) -> tuple[torch.Tensor, ...]:
    n, g = columns, groups
    padded_groups = ((g + 3) // 4) * 4
    a = torch.empty(e, m, g, 8, dtype=torch.uint8, device=device).view(
        torch.float4_e2m1fn_x2
    )
    b = (
        torch.empty(e, n, g, 8, dtype=torch.uint8, device=device)
        .view(torch.float4_e2m1fn_x2)
        .permute(0, 2, 3, 1)
    )
    sa = torch.empty(
        e,
        ((m + 127) // 128) * 128 * padded_groups,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    sb = torch.empty(
        e,
        ((n + 127) // 128) * 128 * padded_groups,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    return (
        a,
        b,
        sa,
        sb,
        torch.empty(e, m, n, dtype=torch.bfloat16, device=device),
        torch.ones(e, m, device=device),
        torch.ones(e, device=device),
        torch.empty(e + 1, dtype=torch.int64, device=device),
    )


def placed_operands(
    device: str,
    form: str = "plain",
    *,
    m: int = 137,
    groups: int = 8,
    columns: int = 128,
    slots: int = 139,
) -> tuple:
    a, b, sa, sb, _, row, post, edges = batched_operands(
        device, m=m, groups=groups, columns=columns
    )
    e, m, _, _ = a.shape
    out = torch.empty((slots, columns), dtype=torch.bfloat16, device=device)
    return (
        a,
        b,
        sa,
        sb,
        out,
        row,
        post,
        edges,
        form,
        torch.empty((e, m), dtype=torch.int32, device=device),
        torch.empty((2, slots), dtype=torch.int32, device=device),
        torch.empty_like(out),
    )


gated_batched_contraction = helion.kernel(
    batched_contraction.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
)


def earlier_starts(seeds: list[helion.Config]) -> list[helion.Config]:
    """The seed menu without the single-wave tiles appended to it (they alone
    exit idle workers), for tests that pin the starts in front of them."""
    return [seed for seed in seeds if not seed.config.get("cute_scaled_idle_exit")]
