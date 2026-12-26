"""Int8 W4A8-style kernels shared by the CuTe register-MMA DAG tests (GPU and CPU render pins)."""

from __future__ import annotations

import torch

from . import DEVICE
import helion
import helion.language as hl


def nibble_linear(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``codes`` [M, K] int8 against 4-bit weights: block ``b`` of ``qdata``
    [N, K / 2] holds its first 128 codes in the low nibbles and the next 128
    in the high nibbles, each scaled per block by ``scale`` [N, K / 256]."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = qdata.size(0)
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.float32, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in hl.grid(blocks):
            dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
            for tile_j in hl.tile(128, block_size=128):
                packed = qdata_v[tile_n, b, tile_j]
                lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                dot = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                dot = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
            group = scale[tile_n, b].to(torch.float32)
            acc = acc + dot.to(torch.float32) * group[None, :]
        out[tile_m, tile_n] = acc
    return out


def nibble_linear_folded(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``nibble_linear`` with each block's scaled fold inside the one-trip
    nested loop, right after its dots: nothing follows the nested loop in the
    group loop's body.  The same products are summed in the same order, so
    the result is bit-identical to ``nibble_linear``'s."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = qdata.size(0)
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.float32, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in hl.grid(blocks):
            group = scale[tile_n, b].to(torch.float32)
            for tile_j in hl.tile(128, block_size=128):
                dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                packed = qdata_v[tile_n, b, tile_j]
                lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                dot = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                dot = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
                acc = acc + dot.to(torch.float32) * group[None, :]
        out[tile_m, tile_n] = acc
    return out


def nibble_linear_fixed_layout(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``nibble_linear`` with every dim but M and every stride specialized:
    under ``static_shapes=False`` M alone stays a runtime size."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = hl.specialize(qdata.size(0))
    hl.specialize(qdata.size(1))
    hl.specialize(scale.size(0))
    hl.specialize(scale.size(1))
    hl.specialize(codes.stride(0))
    hl.specialize(codes.stride(1))
    hl.specialize(qdata.stride(0))
    hl.specialize(qdata.stride(1))
    hl.specialize(scale.stride(0))
    hl.specialize(scale.stride(1))
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.float32, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in hl.grid(blocks):
            dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
            for tile_j in hl.tile(128, block_size=128):
                packed = qdata_v[tile_n, b, tile_j]
                lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                dot = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                dot = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
            group = scale[tile_n, b].to(torch.float32)
            acc = acc + dot.to(torch.float32) * group[None, :]
        out[tile_m, tile_n] = acc
    return out


def nibble_linear_zero_point(
    codes: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """``nibble_linear`` with a zero point per 256-element block: the weight
    of a block is ``scale * (code - (offset * 16 + 128))``, the offset term
    one fp32 dot of the activation's block sums ``group_sum`` [M, K / 256]
    with ``scale * (offset * 16 + 128)``: fp32 math on the weight side's
    loaded values, element pairs of which the register-MMA program renders
    as packed f32x2 ops from sm_100."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = qdata.size(0)
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.float32, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_g in hl.tile(blocks, block_size=16):
            sums = group_sum[tile_m, tile_g].to(torch.float32)
            centered = scale[tile_n, tile_g].to(torch.float32) * (
                offset[tile_n, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc = hl.dot(sums, centered.T, acc=acc)
        for tile_b in hl.tile(blocks, block_size=1):
            b = tile_b.begin
            packed = qdata_v[tile_n, b, :]
            lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
            hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
            dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
            dot = hl.dot(codes_v[tile_m, b, 0, :], lo.T, acc=dot)
            dot = hl.dot(codes_v[tile_m, b, 1, :], hi.T, acc=dot)
            group = scale[tile_n, b].to(torch.float32)
            acc = acc + dot.to(torch.float32) * group[None, :]
        out[tile_m, tile_n] = acc
    return out


def nibble_zero_point_operands(
    m: int, n: int, k: int, device: torch.device | str = DEVICE
) -> tuple[torch.Tensor, ...]:
    """Operands of ``nibble_linear_zero_point``: ``nibble_operands`` with the
    codes' block sums and small integer offsets, which keep the products of
    the offset term exact."""
    codes, qdata, scale = nibble_operands(m, n, k, device)
    generator = torch.Generator().manual_seed(1)
    offset = torch.randint(-4, 5, (n, k // 256), generator=generator).half()
    group_sum = codes.view(m, k // 256, 256).sum(-1, dtype=torch.int32)
    return codes, group_sum, qdata, scale, offset.to(device)


def nibble_zero_point_reference(
    codes: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """``nibble_linear_zero_point`` on the CPU in float64."""
    centered = scale.cpu().double() * (offset.cpu().double() * 16.0 + 128.0)
    return (
        group_sum.cpu().double() @ centered.T
        + nibble_reference(codes, qdata, scale).double()
    ).float()


def nibble_reference(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``nibble_linear`` on the CPU, summing the per-block products in the
    kernel's order (exact where its partial sums are)."""
    codes, qdata, scale = codes.cpu(), qdata.cpu(), scale.cpu()
    m, k = codes.shape
    n = qdata.shape[0]
    blocks = k // 256
    q = qdata.view(n, blocks, 128).long()
    lo, hi = (q & 15) * 16 - 128, (q >> 4) * 16 - 128
    weight = torch.cat([lo, hi], dim=2).reshape(n, k)
    dots = torch.einsum(
        "mbk,nbk->bmn",
        codes.long().view(m, blocks, 256),
        weight.view(n, blocks, 256),
    )
    out = torch.zeros(m, n, dtype=torch.float32, device=codes.device)
    for b in range(blocks):
        out = out + dots[b].float() * scale[:, b].float()[None, :]
    return out


def nibble_operands(
    m: int, n: int, k: int, device: torch.device | str = DEVICE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Operands of ``nibble_linear``: small codes and power-of-two scales keep
    every fp32 partial sum exact (``nibble_reference`` matches bit for bit)."""
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(-8, 9, (m, k), dtype=torch.int8, generator=generator)
    qdata = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=generator)
    scale = (2.0 ** -torch.randint(4, 9, (n, k // 256), generator=generator)).half()
    return codes.to(device), qdata.to(device), scale.to(device)


@helion.kernel(static_shapes=True)
def int8_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a`` [M, K] by ``b`` [K, N], both int8, in int32."""
    m, k = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile([m, n]):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(k):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        out[rows, columns] = total
    return out


@helion.kernel(static_shapes=True)
def int8_gemm_scaled(
    a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``int8_gemm`` with a scale for each column, rounded back to int8."""
    m, k = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.int8, device=a.device)
    for rows, columns in hl.tile([m, n]):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(k):
            total = hl.dot(a[rows, depth], b[depth, columns], acc=total)
        scaled = total.to(torch.float32) * scale[None, columns]
        out[rows, columns] = scaled.round().clamp(-128, 127).to(torch.int8)
    return out


@helion.kernel(static_shapes=True)
def crumb_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a`` [M, 4 Q] int8 by 2-bit weights in -1..2, in int32: ``b`` [Q, N] uint8
    holds row ``p Q + q`` of the weights, plus one, in the bits ``2 p`` and
    ``2 p + 1`` of its row ``q``."""
    m = a.size(0)
    q, n = b.shape
    parts = a.view(m, 4, q)
    out = torch.empty([m, n], dtype=torch.int32, device=a.device)
    for rows, columns in hl.tile([m, n]):
        total = hl.zeros([rows, columns], dtype=torch.int32)
        for depth in hl.tile(q):
            packed = b[depth, columns]
            for part in hl.static_range(4):
                weights = ((packed >> (2 * part)) & 3).to(torch.int8) - 1
                total = hl.dot(parts[rows, part, depth], weights, acc=total)
        out[rows, columns] = total
    return out


def crumb_reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    weights = torch.cat([(b >> (2 * part)) & 3 for part in range(4)])
    return (a.double() @ (weights.double() - 1)).to(torch.int32)


@helion.kernel(static_shapes=True)
def int8_row_statistics(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The sum, the maximum and a scaled fp32 sum of each row of ``a @ b``.  Every
    thread walks all columns, so the sums are reduced over its lanes."""
    m, k = a.shape
    total = torch.empty([m], dtype=torch.int64, device=a.device)
    largest = torch.empty([m], dtype=torch.int32, device=a.device)
    scaled = torch.empty([m], dtype=torch.float32, device=a.device)
    for rows in hl.tile(m):
        product = hl.zeros([rows, b.size(1)], dtype=torch.int32)
        for depth in hl.tile(k):
            product = hl.dot(a[rows, depth], b[depth, :], acc=product)
        total[rows] = product.sum(-1)
        largest[rows] = product.amax(-1)
        scaled[rows] = (product.to(torch.float32) * 0.25).sum(-1)
    return total, largest, scaled
