"""Weight-side data of the CuTe SM120 block-scaled GEMM plans, prepared once (at export or load) instead of per call.

The SM120 native plans of NVFP4 W4A4 and W4A8 GEMMs (``helion._compiler.cute.nvfp4_sm120`` / ``w4a8_sm120``) run a
preparation kernel on every call that lays the activation's and the weight's block scales out in the GEMM's
blocked layout and, for W4A8, decodes the NVFP4 weight to MXFP8.  The weight half is constant, so a caller can
prepare it once and pass the result to a kernel that reads it in place; the per-call preparation then touches the
activation scales only.

* ``blocked_scales(scale)`` / ``gate_up_blocked_scales(scale_gate, scale_up)``: a weight's [rows, groups] block
  scales in the blocked layout (1-D, zero padded to the extents of the plan workspace's weight scales, E4M3 scales
  with the sign bit cleared: ``hl.dot_scaled`` reads E4M3 scales as unsigned).  A kernel reads them with
  ``weight_scales(blocked, tile, groups)`` (``gate_up_weight_scales(..., half)`` for the halves of a fused gate|up
  weight) where it would read ``scale[tile, :]``: the same values.
* ``predecode_w4a8_weight(qdata, scale)`` (W4A8 "convert once"): the MXFP8 weight the W4A8 plan decodes on every
  call, E4M3 [N, K] with its blocked UE8M0 group scales, byte for byte.  A kernel multiplies the activation by it as
  an MXFP8 x MXFP8 ``hl.dot_scaled`` (``weight[tile, :]``, ``weight_scales(blocked, tile, K // 32)``).  It stores
  the weight in E4M3 rather than E2M1: twice its packed bytes.  ``nvfp4_weight_to_mxfp8`` is the same decode with
  row-major scale bytes; ``helion._testing.w4a8_mx`` builds its reference on it, and its in-kernel decode
  (``decode_nvfp4_weight``, in ``helion.experimental._w4a8_decode``) shares the exponent helpers.

The results are ordinary tensors computed from the weight's values: prepare them again after an in-place update of
the weight.  The helpers are plain tensor ops on any device.  Like the CuTe backend's configs, this layout contract
may change as the backend evolves (it follows the SM120 GEMM's scale-factor atoms).

On the CuTe backend, a kernel that reads prepared data compiles only where the native SM120 plan takes it (the
CuTe generic lowering refuses a gathered scale operand), so there such a kernel is for an SM120 GPU (capability
12.0), bound with ``static_shapes=True`` (the plan proves the gather against the blocked tensor's concrete size), under a
flat ``pid_type`` (with ``cute_scaled_mma`` not disabled), with M and N of at least 2, and in the shapes the
per-call plans take (a bf16 / fp16 row-major output; a gate|up weight with N a multiple of 64).  The blocked layout
must have no padding group, which the proof cannot see: K % 64 == 0 for NVFP4 (as the plan requires anyway) and
K % 128 == 0 for the W4A8 group scales (``predecode_w4a8_weight`` refuses other K).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .._compiler.cute.sm120_prepared_scales import blocked_extents
from .._compiler.cute.sm120_prepared_scales import blocked_position
from .._compiler.cute.sm120_prepared_scales import gate_up_row
from ._w4a8_decode import W4A8_WEIGHT_RATIO
from ._w4a8_decode import ceil_log2
from ._w4a8_decode import pow2
import helion.language as hl

if TYPE_CHECKING:
    from helion.language import Tile

__all__ = [
    "W4A8_WEIGHT_RATIO",
    "blocked_scales",
    "gate_up_blocked_scales",
    "gate_up_weight_scales",
    "nvfp4_weight_to_mxfp8",
    "predecode_w4a8_weight",
    "weight_scales",
]

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E4M3_MAX = 448.0


def _scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """A scale tensor's bytes as the GEMM reads them: E4M3 scales without their sign bit (UE4M3), others as is."""
    raw = scale.view(torch.uint8)
    return raw & 0x7F if scale.dtype == torch.float8_e4m3fn else raw


def _blocked(halves: list[tuple[torch.Tensor, int | None]]) -> torch.Tensor:
    """The blocked layout of ``halves`` ([rows, groups] scale tensors of one dtype and shape, each with the gate|up
    half it fills, or None for a plain weight)."""
    first = halves[0][0]
    rows, groups = first.shape
    row = torch.arange(rows, device=first.device)
    group = torch.arange(groups, device=first.device)
    mapped = [row if half is None else gate_up_row(row, half) for _, half in halves]
    padded_rows, padded_groups = blocked_extents(
        max(int(m[-1]) for m in mapped) + 1, groups
    )
    out = torch.zeros(
        padded_rows * padded_groups, dtype=torch.uint8, device=first.device
    )
    for (scale, _), rows_of in zip(halves, mapped, strict=True):
        if scale.shape != first.shape or scale.dtype != first.dtype:
            raise ValueError("gate|up scale halves must share their shape and dtype")
        position = blocked_position(rows_of[:, None], group[None, :], padded_groups)
        out[position] = _scale_bytes(scale)
    return out.view(first.dtype)


@torch.no_grad()
def blocked_scales(scale: torch.Tensor) -> torch.Tensor:
    """A weight's block scales ``scale`` [rows, groups] (E4M3 ``float8_e4m3fn``, or UE8M0 ``uint8`` /
    ``float8_e8m0fnu``) in the SM120 GEMM's blocked layout, for ``weight_scales``: a 1-D tensor of the same dtype."""
    if scale.ndim != 2:
        raise ValueError(f"expected [rows, groups] scales, got {tuple(scale.shape)}")
    return _blocked([(scale, None)])


@torch.no_grad()
def gate_up_blocked_scales(
    scale_gate: torch.Tensor, scale_up: torch.Tensor
) -> torch.Tensor:
    """The block scales of a fused gate|up weight's two halves ([N, groups] each) in the layout the gate_up GEMM
    reads, the halves interleaved, for ``gate_up_weight_scales``."""
    if scale_gate.ndim != 2:
        raise ValueError(
            f"expected [rows, groups] scales, got {tuple(scale_gate.shape)}"
        )
    return _blocked([(scale_gate, 0), (scale_up, 1)])


@torch.no_grad()
def nvfp4_weight_to_mxfp8(
    qdata: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The NVFP4 weight (``qdata`` [N, K / 2] packed E2M1 ``uint8``, low nibble first; ``scale`` [N, K / 16] E4M3
    bytes, ``uint8`` or ``float8_e4m3fn``) as the MXFP8 weight the W4A8 plan decodes it to
    (``helion.experimental._w4a8_decode.decode_nvfp4_weight``): (E4M3 [N, K], UE8M0 group-scale bytes
    [N, K / 32]).  Per group of 32 the exponent is ``e = ceil_log2(max(s16 pair) * 6 / 448)`` in [-127, 127] and
    each element ``e4m3(fp16(e2m1 * fp16(s16 * 2^-e)))``, saturating: bit-identical to the plan's in-kernel
    decode."""
    if qdata.dtype != torch.uint8:
        raise TypeError(f"qdata must hold packed E2M1 bytes (uint8), got {qdata.dtype}")
    if scale.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError(
            f"scale must hold E4M3 bytes (uint8 or float8_e4m3fn), got {scale.dtype}"
        )
    rows, packed = qdata.shape
    if packed % 16 or scale.shape != (rows, packed // 8):
        raise ValueError(
            f"expected qdata [N, K / 2] with K % 32 == 0 and scales [N, K / 16], got {tuple(qdata.shape)} "
            f"and {tuple(scale.shape)}"
        )
    s16 = scale.view(torch.float8_e4m3fn).float().reshape(rows, -1, 2)
    e = ceil_log2(s16.amax(-1) * W4A8_WEIGHT_RATIO)
    mult = (s16 * pow2(-e)[..., None]).half().float()
    nibbles = torch.stack((qdata & 15, qdata >> 4), -1).reshape(rows, -1).long()
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=qdata.device)
    values = table[nibbles & 7] * (1 - 2 * (nibbles >> 3)).float()
    weight = (values.reshape(rows, -1, 2, 16) * mult[..., None]).half().float()
    weight = weight.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return weight.reshape(rows, -1), (e + 127).to(torch.uint8)


@torch.no_grad()
def predecode_w4a8_weight(
    qdata: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``nvfp4_weight_to_mxfp8`` with the group scales laid out for ``weight_scales``: (E4M3 [N, K], blocked UE8M0
    group scales).  K must be a multiple of 128: the W4A8 plan takes pre-decoded data only where the blocked group
    scales have no padding group (the module docstring lists the plan's conditions)."""
    if qdata.ndim != 2 or (2 * qdata.shape[1]) % 128:
        raise ValueError(
            f"the SM120 W4A8 plan takes a pre-decoded weight only for K % 128 == 0 (no padding group in its "
            f"blocked group scales); got qdata {tuple(qdata.shape)}, K = {2 * qdata.shape[-1]}"
        )
    weight, group_scales = nvfp4_weight_to_mxfp8(qdata, scale)
    return weight, blocked_scales(group_scales)


def weight_scales(blocked: torch.Tensor, rows: Tile, groups: int) -> torch.Tensor:
    """In a kernel: the [rows, groups] block scales of the weight rows of tile ``rows`` from ``blocked``
    (``blocked_scales`` of a [N, groups] scale tensor): the values of ``scale[rows, :]``."""
    r = rows.index[:, None]
    g = hl.arange(groups)[None, :]
    return hl.load(blocked, [blocked_position(r, g, blocked_extents(1, groups)[1])])


def gate_up_weight_scales(
    blocked: torch.Tensor, rows: Tile, groups: int, half: int
) -> torch.Tensor:
    """In a kernel: ``weight_scales`` of a gate|up half (0: gate, 1: up) from ``gate_up_blocked_scales``."""
    r = gate_up_row(rows.index[:, None], half)
    g = hl.arange(groups)[None, :]
    return hl.load(blocked, [blocked_position(r, g, blocked_extents(1, groups)[1])])
