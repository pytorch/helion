"""Int8 W4A8-style kernels shared by the CuTe register-MMA DAG tests (GPU and CPU render pins)."""

from __future__ import annotations

import torch

from . import DEVICE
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
