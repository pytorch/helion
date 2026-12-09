"""Scan kernels shared by CuTe correctness and configuration tests."""

from __future__ import annotations

from typing import cast

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def computed_scan(
    x: torch.Tensor, axis: hl.constexpr, reverse: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    reused = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        values = x[row, :, :] + 1
        out[row, :, :] = hl.cumsum(
            values,
            dim=cast("int", axis),
            reverse=cast("bool", reverse),
            dtype=None if x.dtype.is_floating_point else x.dtype,
        )
        reused[row, :, :] = values * 2
    return out, reused


@helion.kernel(backend="cute", static_shapes=True)
def pitched_scan(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row in hl.grid(x.size(0)):
        out[row, :] = hl.cumsum(x[row, :], 0, dtype=torch.int32)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def scan_moved_inputs(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
    out.as_strided_(out.shape, out.stride(), out.storage_offset() // 2)
    for _ in hl.grid(1):
        out[:] = hl.cumsum(x[:], 0, dtype=torch.int32)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def scan_shifted_clones(x: torch.Tensor) -> torch.Tensor:
    src = x.clone().as_strided((512,), (1,), x.storage_offset())
    out = x.clone().as_strided((512,), (1,), x.storage_offset() * 2)
    for _ in hl.grid(1):
        out[:] = hl.cumsum(src[:], 0, dtype=torch.int32)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def scan_derived_strides(x: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    src = x.as_strided((2, 512), (2048 + x.storage_offset(), 1 + x.storage_offset()), 0)
    out = dst.as_strided(
        (2, 512), (2048 + dst.storage_offset(), 1 + dst.storage_offset()), 0
    )
    for row in hl.grid(2):
        out[row, :] = hl.cumsum(src[row, :], 0, dtype=torch.int32)
    return out


def changed_layout_scan_case(
    case: str, device: torch.device
) -> tuple[helion.Kernel[torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor]:
    # Call-time alignment, inner stride and row pitch differ from the layouts
    # the host wrapper presents to CuTe. Static tracing normalizes offsets.
    if case == "moved":
        src = torch.arange(1028, device=device, dtype=torch.int32)
        dst = torch.zeros_like(src)
        return (
            scan_moved_inputs,
            (src[4:516], dst[4:516]),
            src[1:513].cumsum(0, dtype=torch.int32),
        )
    if case == "cloned":
        src = torch.arange(1025, device=device, dtype=torch.int32)[1:]
        return scan_shifted_clones, (src,), src[1:513].cumsum(0, dtype=torch.int32)
    assert case == "strided"
    src = torch.arange(4200, device=device, dtype=torch.int32)
    dst = torch.full_like(src, -1)
    return (
        scan_derived_strides,
        (src[1:], dst[2:]),
        src.as_strided((2, 512), (2049, 2), 0).cumsum(1, dtype=torch.int32),
    )
