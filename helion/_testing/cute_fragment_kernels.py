"""Kernels and inputs shared by CuTe fragment transport and dot tests."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


def fragment_config(bound: BoundKernel, **overrides: object) -> helion.Config:
    spec = bound.config_spec
    return helion.Config.from_dict(dict(spec.default_config()) | overrides)


def aligned_packet_source(source: str) -> str:
    """The generated code on an aligned, matching launch for counting its transfers."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.orelse) == 1:
            fallback = node.orelse[0]
            if (
                isinstance(fallback, ast.For)
                and isinstance(fallback.target, ast.Name)
                and fallback.target.id.startswith("fragment_scalar_lane")
            ):
                assert any(
                    isinstance(call, ast.Call) and ast.unparse(call.func) == "cute.copy"
                    for stmt in node.body
                    for call in ast.walk(stmt)
                )
                node.orelse.clear()
    return ast.unparse(tree)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def shifted_matrix_io(
    x: torch.Tensor, move: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    # The fresh, aligned allocations have views at a runtime input's offset.
    if move:
        a = x.as_strided_((5, 128), (128, 1), x.storage_offset() // 4)
    else:
        a = x.clone().as_strided((5, 128), (128, 1), x.storage_offset())
    out = torch.empty(648, dtype=x.dtype, device=x.device).as_strided(
        (5, 128), (128, 1), x.storage_offset()
    )
    totals = torch.empty((5, 16), device=x.device, dtype=x.dtype)
    for row in hl.tile(5):
        lane = hl.arange(32)
        subtotal = hl.zeros([row, 32], dtype=torch.float32)
        for j in hl.static_range(4):
            subtotal = subtotal + a[row.index[:, None], (4 * lane + j)[None, :]]
        totals[row, :] = subtotal.reshape(subtotal.size(0), 2, 16).sum(1)
        out[row, :] = a[row, :]
    return out, totals


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def table_row_and_matrix(
    x: torch.Tensor, columns: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row loaded through a table, one element a thread with
    ``cute_fragment_register_loads``, beside a matrix in shared memory."""
    out = torch.empty_like(x)
    scaled = torch.empty((x.size(0), *scale.shape), dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row, :] = x[row, columns[:]] * 2
        scaled[row, :, :] = scale[:, :][None, :, :] * 2
    return out, scaled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def tickets_of_warps(
    x: torch.Tensor, counter: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A sum of 32 and its ticket, which a warp keeps with ``cute_fragment_warp_results``,
    32 elements that are computed from each ticket, and a histogram of these."""
    groups = x.size(1) // 32
    tickets = torch.empty((x.size(0), groups), dtype=torch.int32, device=x.device)
    starts = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    bins = torch.empty((x.size(0), 17), dtype=torch.int32, device=x.device)
    for row in hl.grid(x.size(0)):
        local = hl.zeros([17], dtype=torch.int32)
        counts = x[row, :].reshape(groups, 32).sum(-1, dtype=torch.int32)
        ticket = hl.atomic_add(counter, [row + hl.arange(groups) * 0], counts)
        tickets[row, :] = ticket
        slots = (ticket[:, None] + hl.arange(32)[None, :]).reshape(groups * 32)
        starts[row, :] = slots.to(torch.float32)
        hl.atomic_add(local, [slots % 17], torch.ones_like(slots))
        bins[row, :] = local
    return tickets, starts, bins


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def varlen_anchored_gram(
    q: torch.Tensor,
    k: torch.Tensor,
    gc: torch.Tensor,
    token_base: torch.Tensor,
    valid_len: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """The two tiers of ``anchored_gram`` over token-major q / k
    ``[T, H, D]``: chunk ``j`` of head ``h`` reads its rows at
    ``token_base[j]`` (the same static windows shifted by one runtime
    offset), each row live below ``valid_len[j]`` and zero past it; gc is
    chunk-major ``[H * NT, C, D]``."""
    NT = token_base.size(0)
    HNT = gc.size(0)
    C = hl.specialize(gc.size(1))
    D = hl.specialize(gc.size(2))
    A = torch.zeros([HNT, C, C], dtype=q.dtype, device=q.device)
    for tile_r in hl.tile(HNT, block_size=1):
        r = tile_r.begin
        j = r % NT
        h = r // NT
        base = token_base[j]
        vlen = valid_len[j]
        dcols = hl.arange(D)
        rows0 = hl.arange(16)
        cols0 = hl.arange(16)
        m0 = rows0 < vlen
        q0 = torch.where(
            m0[:, None],
            hl.load(q, [base + rows0, h, dcols], extra_mask=m0[:, None]),
            0,
        ).float()
        k0 = torch.where(
            m0[:, None],
            hl.load(k, [base + rows0, h, dcols], extra_mask=m0[:, None]),
            0,
        ).float()
        n0 = gc[r, 0, :]
        e0 = torch.exp2(gc[r, rows0, :] - n0[None, :])
        kg0 = (k0 * torch.exp2(n0[None, :] - gc[r, rows0, :])).transpose(-2, -1)
        a0 = hl.dot(q0 * e0, kg0) * scale
        A[r, rows0, cols0] = a0 * (rows0[:, None] >= cols0[None, :]).to(a0.dtype)

        rows1 = 16 + hl.arange(16)
        cols1 = hl.arange(32)
        m1 = rows1 < vlen
        mc1 = cols1 < vlen
        q1 = torch.where(
            m1[:, None],
            hl.load(q, [base + rows1, h, dcols], extra_mask=m1[:, None]),
            0,
        ).float()
        kc1 = torch.where(
            mc1[:, None],
            hl.load(k, [base + cols1, h, dcols], extra_mask=mc1[:, None]),
            0,
        ).float()
        n1 = gc[r, 16, :]
        e1 = torch.exp2(gc[r, rows1, :] - n1[None, :])
        ec1 = torch.exp2(n1[None, :] - gc[r, cols1, :])
        a1 = hl.dot(q1 * e1, (kc1 * ec1).transpose(-2, -1)) * scale
        A[r, rows1, cols1] = a1 * (rows1[:, None] >= cols1[None, :]).to(a1.dtype)
    return A


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def varlen_contiguous_dim_windows(
    x: torch.Tensor, token_base: torch.Tensor, valid_len: torch.Tensor
) -> torch.Tensor:
    """``_contiguous_dim_windows`` at a runtime offset: ``x [H, D, T]``
    (tokens contiguous) read at ``token_base[j] + rows`` under
    ``(rows < valid_len[j])[None, :]``, the limit broadcast over the
    leading dim."""
    NT = token_base.size(0)
    H = x.size(0)
    D = hl.specialize(x.size(1))
    HNT = H * NT
    out = torch.zeros([HNT, 16, 16], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(HNT, block_size=1):
        r = tile_r.begin
        j = r % NT
        h = r // NT
        base = token_base[j]
        vlen = valid_len[j]
        rows0 = hl.arange(16)
        rows1 = 16 + hl.arange(16)
        cols0 = hl.arange(16)
        dcols = hl.arange(D)
        m0 = rows0 < vlen
        m1 = rows1 < vlen
        a = torch.where(
            m0[None, :],
            hl.load(x, [h, dcols, base + rows0], extra_mask=m0[None, :]),
            0,
        )
        b = torch.where(
            m1[None, :],
            hl.load(x, [h, dcols, base + rows1], extra_mask=m1[None, :]),
            0,
        )
        out[r, rows0, cols0] = hl.dot((a.float() * 2.0).transpose(-2, -1), b.float())
    return out


def varlen_tables(
    lens: tuple[int, ...], c: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(token_base [NT], valid_len [NT], NT)`` of sequences of ``lens``
    tokens cut into chunks of ``c`` rows (the last chunk of a sequence
    ragged)."""
    token_base: list[int] = []
    valid_len: list[int] = []
    start = 0
    for length in lens:
        for i in range(0, length, c):
            token_base.append(start + i)
            valid_len.append(min(length - i, c))
        start += length
    i64 = torch.int64
    return (
        torch.tensor(token_base, dtype=i64, device=device),
        torch.tensor(valid_len, dtype=i64, device=device),
        len(token_base),
    )


def varlen_gram_inputs(
    lens: tuple[int, ...] = (37, 64, 27),
    h: int = 2,
    d: int = 128,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    token_base, valid_len, nt = varlen_tables(lens, 32, device)
    total = sum(lens)
    if seed is None:
        q = torch.ones(total, h, d, dtype=torch.bfloat16, device=device)
        k = torch.ones(total, h, d, dtype=torch.bfloat16, device=device)
        gc = torch.zeros(h * nt, 32, d, dtype=torch.float32, device=device)
    else:
        g = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn(total, h, d, device=device, generator=g).to(torch.bfloat16)
        k = torch.randn(total, h, d, device=device, generator=g).to(torch.bfloat16)
        gc = (-torch.rand(h * nt, 32, d, device=device, generator=g) * 0.1).cumsum(1)
    return q, k, gc, token_base, valid_len, 0.125


def varlen_contiguous_inputs(
    lens: tuple[int, ...] = (37, 64, 27),
    h: int = 2,
    d: int = 32,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_base, valid_len, _nt = varlen_tables(lens, 32, device)
    total = sum(lens)
    if seed is None:
        x = torch.ones(h, d, total, dtype=torch.float32, device=device)
    else:
        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(h, d, total, device=device, generator=g)
    return x, token_base, valid_len


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def chunk_cumsum(g: torch.Tensor) -> torch.Tensor:
    """Prefix sums over the chunk axis as ``L @ g`` (the linear-attention
    cumsum): a 0/1 operand and a bf16-valued one, exact in tf32."""
    batches = g.size(0)
    chunk = hl.specialize(g.size(1))
    width = g.size(2)
    out = torch.empty([batches, chunk, width], dtype=torch.float32, device=g.device)
    for tile_b, tile_d in hl.tile([batches, width], block_size=[1, None]):
        idx = hl.arange(chunk)
        ltri = (idx[:, None] >= idx[None, :]).to(torch.float32)
        lower = ltri[None, :, :].broadcast_to([tile_b, chunk, chunk])  # pyrefly: ignore[no-matching-overload]
        values = g[tile_b, :, tile_d].to(torch.float32)
        out[tile_b, :, tile_d] = hl.dot(lower, values)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def batched_dot(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``x @ y + z`` per batch with fp32 operands and a seeded accumulator."""
    batches = x.size(0)
    rows = hl.specialize(x.size(1))
    cols = hl.specialize(y.size(2))
    out = torch.empty([batches, rows, cols], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(batches, block_size=1):
        out[tile_b, :, :] = hl.dot(
            x[tile_b, :, :], y[tile_b, :, :], acc=z[tile_b, :, :]
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def anchored_gram(
    q: torch.Tensor, k: torch.Tensor, gc: torch.Tensor, scale: float
) -> torch.Tensor:
    """Two 16-row tiers of the anchored intra-chunk gram (chunk 32): fp32
    operands that are pointwise products of staged loads, a transposed
    column operand, iota-window stores into a zero-filled output."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    A = torch.zeros([BHN, C, C], dtype=q.dtype, device=q.device)
    for tile_b in hl.tile(BHN, block_size=1):
        rows0 = hl.arange(16)
        cols0 = hl.arange(16)
        n0 = gc[tile_b, 0, :]
        e0 = torch.exp2(gc[tile_b, rows0, :] - n0[:, None, :])
        kg0 = k[tile_b, cols0, :].float() * torch.exp2(
            n0[:, None, :] - gc[tile_b, cols0, :]
        )
        a0 = hl.dot(q[tile_b, rows0, :].float() * e0, kg0.transpose(-2, -1)) * scale
        causal0 = (rows0[:, None] >= cols0[None, :])[None, :, :]
        A[tile_b, rows0, cols0] = a0 * causal0.to(a0.dtype)

        rows1 = 16 + hl.arange(16)
        cols1 = hl.arange(32)
        n1 = gc[tile_b, 16, :]
        e1 = torch.exp2(gc[tile_b, rows1, :] - n1[:, None, :])
        kg1 = k[tile_b, cols1, :].float() * torch.exp2(
            n1[:, None, :] - gc[tile_b, cols1, :]
        )
        a1 = hl.dot(q[tile_b, rows1, :].float() * e1, kg1.transpose(-2, -1)) * scale
        causal1 = (rows1[:, None] >= cols1[None, :])[None, :, :]
        A[tile_b, rows1, cols1] = a1 * causal1.to(a1.dtype)
    return A


def anchored_gram_reference(
    q: torch.Tensor, k: torch.Tensor, gc: torch.Tensor, scale: float
) -> torch.Tensor:
    A = torch.zeros(q.shape[0], 32, 32, dtype=torch.float32, device=q.device)
    for tier in range(2):
        rows = slice(16 * tier, 16 * tier + 16)
        cols = slice(0, 16 * tier + 16)
        n = gc[:, 16 * tier, :]
        e = torch.exp2(gc[:, rows, :] - n[:, None, :])
        kg = k[:, cols, :].float() * torch.exp2(n[:, None, :] - gc[:, cols, :])
        r = torch.arange(16 * tier, 16 * tier + 16, device=q.device)
        c = torch.arange(0, 16 * tier + 16, device=q.device)
        a = (q[:, rows, :].float() * e) @ kg.transpose(-2, -1) * scale
        A[:, rows, cols] = a * (r[:, None] >= c[None, :]).float()
    return A


def gram_inputs(
    device: torch.device | str = "cpu", batches: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    q = torch.ones(batches, 32, 128, dtype=torch.bfloat16, device=device)
    k = torch.ones(batches, 32, 128, dtype=torch.bfloat16, device=device)
    gc = torch.zeros(batches, 32, 128, dtype=torch.float32, device=device)
    return q, k, gc, 0.125


@helion.kernel(backend="cute", static_shapes=True)
def singleton_tail_scan(
    x: torch.Tensor,
    totals: torch.Tensor,
    scans: torch.Tensor,
    begin: int,
    end: int,
) -> None:
    begin = hl.specialize(begin)
    end = hl.specialize(end)
    for t in hl.tile(begin, end, block_size=4):
        values = x[t]
        group = (t.begin - begin) // 4
        totals[group] = values.sum()
        scans[group, :] = torch.cumsum(values + 1, dim=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def sibling_gathers(
    x: torch.Tensor,
    width: hl.constexpr,
    members: hl.constexpr,
    mode: hl.constexpr,
) -> torch.Tensor:
    if mode == "move_input":
        x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
    rows = x.size(0)
    out = (
        x[:, :16]
        if mode == "alias"
        else torch.empty((rows, 16), device=x.device, dtype=torch.float32)
    )
    # A disjoint read keeps the packet-load knob available even when the
    # gather matrix itself aliases the destination.
    bias = (
        torch.ones((rows, 16), device=x.device, dtype=x.dtype)
        if mode == "alias"
        else None
    )
    for row in hl.tile(rows):
        lane = hl.arange(32)
        total = hl.zeros([row, 32], dtype=torch.float32)
        for j in hl.static_range(cast("int", members)):
            col = (lane * cast("int", width) + j)[None, :]
            if mode == "mask":
                values = hl.load(x, [row.index[:, None], col], extra_mask=col != 3)
            else:
                values = x[row.index[:, None], col]
            total = total + values.float() * (j + 1)
        result = total.reshape(total.size(0), 2, 16).sum(1)
        if bias is not None:
            result = result + bias[row, :].float()
        out[row, :] = result
    return out
