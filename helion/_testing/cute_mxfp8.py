"""The packed MXFP8 GEMM that the CuTe backend's block-scaled tests compile
natively (E4M3 operands, E8M0 scales packed four per int32 word in MN-major
order, the caller's BF16 output), a config that lowers it to the SM100
block-scaled MMA, and a seeded case of it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import DEVICE
from .packed_mxfp8 import pack_e8m0_scales
import helion
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_full_slice_matmul_tiling=True,
    cute_segmented_matmul_tiling=True,
    cute_materialize_transformed_operands=True,
)
def packed_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = a.shape
    n = b.size(0)
    for row, col in hl.tile([m, n]):
        group = hl.arange(k // 32)
        left_words = hl.load(sa, [row, group // 4])
        left_scale = ((left_words >> ((group % 4) * 8).unsqueeze(0)) & 255).to(
            torch.uint8
        )
        right_words = hl.load(sb, [col, group // 4])
        right_scale = ((right_words >> ((group % 4) * 8).unsqueeze(0)) & 255).to(
            torch.uint8
        )
        out[row, col] = hl.dot_scaled(
            a[row, :], left_scale, "e4m3", b[col, :].T, right_scale, "e4m3"
        ).to(out.dtype)
    return out


def native_config(bound: BoundKernel, **changes: object) -> helion.Config:
    """``bound``'s default config with the native block-scaled MMA selected
    (a 128 x 128 tile on one CTA, three stages, persistent) and ``changes``
    applied."""
    values = bound.config_spec.default_config().config
    values.update(
        cute_scaled_mma=True,
        cute_collective_mma=False,
        cute_scaled_tile_n=128,
        cute_scaled_tile_k=128,
        cute_scaled_stages=3,
        cute_scaled_cluster_m=1,
        cute_scaled_persistent=True,
    )
    values.update(changes)
    return helion.Config.from_dict(values)


def packed_mxfp8_case(
    m: int, n: int, k: int, seed: int
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Arguments of ``packed_mxfp8`` in tensors of their own (the output
    filled with NaN), and the BF16 product they hold."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def side(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data = (torch.randn(rows, k, device=DEVICE, generator=generator) / 3).to(
            torch.float8_e4m3fn
        )
        scales = torch.randint(
            125,
            129,
            (rows, k // 32),
            device=DEVICE,
            dtype=torch.uint8,
            generator=generator,
        )
        exact = data.double() * torch.exp2(scales.double() - 127).repeat_interleave(
            32, dim=1
        )
        return data, pack_e8m0_scales(scales), exact

    a, sa, exact_a = side(m)
    b, sb, exact_b = side(n)
    out = torch.full((m, n), float("nan"), device=DEVICE, dtype=torch.bfloat16)
    return (a, b, sa, sb, out), (exact_a @ exact_b.T).bfloat16()
