"""bfloat values that keep their bits through a kernel: the masked loads of
lane copies (``msl_ast_walker.BF16_MASKED_LOAD_PREAMBLE``), and the
conversions to bfloat of floats that are bfloat values
(``metal/exact_bf16.py``)."""

from __future__ import annotations

import contextlib
import math
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import kernel_body
from helion._testing.metal import run_with_msl
import helion.language as hl
from helion.runtime import capture_metal_launches

DEVICE = "mps"

pytestmark = skipUnlessBackends(["metal"])

_requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires MPS"
)

#: bfloat subnormals, signed zeros, infinities and a NaN.
_SPECIALS = [1e-39, -1e-39, 9.2e-41, -9.2e-41, 0.0, -0.0, math.inf, -math.inf, math.nan]
#: A NaN with a payload, and a signaling one, as bits.
_NAN_BITS = [0x7FC1, 0xFF81]


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _copy_rows(
    x: torch.Tensor, sums: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    # A row copied beside its sum, whose lanes the kernel unrolls; rows of
    # 300 are no multiple of the lanes, so each lane's load is masked.
    m, n = x.shape
    out = torch.empty_like(x)
    total = (
        torch.empty([m], dtype=torch.float32, device=x.device) if sums is None else sums
    )
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        out[tile_m, :] = row
        total[tile_m] = row.to(torch.float32).sum(-1)
    return out, total


def _rows(special: list[float]) -> torch.Tensor:
    """Rows of 300 of normal values, the first of them led by ``special``
    and the NaNs of :data:`_NAN_BITS`, each repeated 20 times."""
    x = torch.randn(37, 300, generator=torch.Generator().manual_seed(0))
    x = x.to(torch.bfloat16)
    values = torch.cat(
        [
            torch.tensor(special, dtype=torch.float32).to(torch.bfloat16),
            torch.tensor(_NAN_BITS, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16),
        ]
    )
    x.view(-1)[: values.numel() * 20] = values.repeat(20)
    return x


@_requires_mps
def test_masked_loads_keep_bfloat_subnormals() -> None:
    x = _rows(_SPECIALS)
    (out, _), _, msl = run_with_msl(_copy_rows, (x.to(DEVICE),))
    assert "_helion_masked(x[" in kernel_body(msl)
    assert torch.equal(out.cpu().view(torch.int16), x.view(torch.int16))
    # The wrapper proves fresh outputs apart from x even without the MPS
    # allocator's ownership check. A caller's row sums need that check,
    # so without it each lane must load x under its mask.
    total = torch.empty(x.size(0), dtype=torch.float32, device=DEVICE)
    with patch.object(torch._C, "_mps_host_alias_storage", None, create=True):
        (out, _), _, msl = run_with_msl(
            _copy_rows, (x.to(DEVICE), total), module_key="conditional"
        )
    assert "_helion_masked(x[" not in kernel_body(msl)
    assert "? x[" in kernel_body(msl)
    assert torch.equal(out.cpu().view(torch.int16), x.view(torch.int16))
    # The selects with x bound in constant memory, as MLX binds a small input.
    (launch,) = capture_metal_launches(_copy_rows, (x.to(DEVICE),))
    assert "_helion_masked(x[" in kernel_body(launch.source)
    device = "device bfloat* x [[buffer(0)]]"
    assert device in launch.source
    source = launch.source.replace(device, device.replace("device", "constant"))
    tensors = [a.value for a in launch.arguments if a.binding == "buffer"]
    written = [a.value for a in launch.arguments if a.written]
    for tensor in written:
        tensor.zero_()
    kernel = getattr(torch.mps.compile_shader(source), launch.name)
    kernel(
        *tensors,
        threads=[g * t for g, t in zip(launch.grid, launch.threadgroup, strict=True)],
        group_size=list(launch.threadgroup),
    )
    (copied,) = [t for t in written if t.dtype == torch.bfloat16]
    assert torch.equal(copied.cpu().view(torch.int16), x.view(torch.int16))


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _emulated_rows(
    x: torch.Tensor, keep: torch.Tensor, peaks: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The round trips Inductor's emulate_precision_casts writes beside a row
    # reduction, whose lanes the kernel unrolls: bfloat loads widened and
    # narrowed again (trip), a select of a value and its negation (pick), a
    # rounded difference, a select of it, a bool's 0 and 1.
    m, n = x.shape
    out = torch.empty_like(x)
    trip = torch.empty_like(x)
    pick = torch.empty_like(x)
    for tile_m in hl.tile(m):
        held = x[tile_m, :].to(torch.float32).to(torch.bfloat16).to(torch.float32)
        trip[tile_m, :] = held.to(torch.bfloat16)
        kept = keep[tile_m, :]
        pick[tile_m, :] = torch.where(kept, held, -held).to(torch.bfloat16)
        peak = held.amax(-1, keepdim=True)
        if peaks is not None:
            peaks[tile_m] = peak.squeeze(-1)
        scaled = ((held - peak) * 1.5).to(torch.bfloat16).to(torch.float32)
        picked = torch.where(held > 0, held, scaled)
        weight = kept.to(torch.bfloat16).to(torch.float32)
        picked = picked.to(torch.bfloat16).to(torch.float32)
        out[tile_m, :] = (picked * weight).to(torch.bfloat16)
    return out, trip, pick


def _emulated_rows_ref(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    held = x.float().to(torch.bfloat16).float()
    peak = held.amax(-1, keepdim=True)
    scaled = ((held - peak) * 1.5).to(torch.bfloat16).float()
    picked = torch.where(held > 0, held, scaled).to(torch.bfloat16).float()
    return (picked * keep.to(torch.bfloat16).float()).to(torch.bfloat16)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bits, every NaN's as one."""
    return t.view(torch.int16).where(~t.isnan(), 0x7FC0)


@_requires_mps
def test_converted_values_match_eager() -> None:
    # Signed zeros, infinities, NaN and the largest finite values; then bfloat
    # subnormals, which the copies keep as the rounding did (arithmetic on
    # them flushes, as on origin/main). A caller's peaks exercise the
    # conditional loads just as a caller's sums do for _copy_rows.
    x = _rows([0.0, -0.0, math.inf, -math.inf, math.nan, 3.38e38, -3.38e38, -2.5])
    tiny = _rows(_SPECIALS)
    keep = torch.rand(37, 300, generator=torch.Generator().manual_seed(1)) > 0.3
    for conditional in (False, True):
        peaks = (
            torch.empty(x.size(0), dtype=torch.float32, device=DEVICE)
            if conditional
            else None
        )
        alias = (
            patch.object(torch._C, "_mps_host_alias_storage", None, create=True)
            if conditional
            else contextlib.nullcontext()
        )
        for values in (x, tiny):
            with alias:
                (out, trip, pick), _, msl = run_with_msl(
                    _emulated_rows,
                    (values.to(DEVICE), keep.to(DEVICE), peaks),
                    module_key="conditional" if conditional else "",
                )
            body = kernel_body(msl)
            # Each lane rounds its scaled difference and its product, and
            # converts nothing else: its round trips, selects and bool are
            # bfloat values.
            lanes = body.count("trip[")
            assert lanes > 1
            assert body.count("_helion_masked(x[") == (0 if conditional else lanes)
            assert body.count("? x[") == (lanes if conditional else 0)
            assert body.count("helion_bf16_cast(") == 2 * lanes
            assert torch.equal(trip.cpu().view(torch.int16), values.view(torch.int16))
            expected = torch.where(keep, values, -values)
            assert torch.equal(_bits(pick.cpu()), _bits(expected))
            if values is x:
                expected = _emulated_rows_ref(x, keep)
                assert torch.equal(_bits(out.cpu()), _bits(expected))
