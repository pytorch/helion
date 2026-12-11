"""bfloat values that keep their bits through a kernel: the masked loads of
lane copies (``msl_ast_walker.BF16_MASKED_LOAD_PREAMBLE``)."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import MPS_PROVES_BUFFERS_APART
from helion._testing.metal import kernel_body
from helion._testing.metal import run_with_msl
import helion.language as hl
from helion.runtime import capture_metal_launches

pytestmark = skipUnlessBackends(["metal"])

_requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires MPS"
)

#: bfloat subnormals, signed zeros, infinities and a NaN.
_SPECIALS = [1e-39, -1e-39, 9.2e-41, -9.2e-41, 0.0, -0.0, math.inf, -math.inf, math.nan]
#: A NaN with a payload, and a signaling one, as bits.
_NAN_BITS = [0x7FC1, 0xFF81]


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _copy_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # A row copied beside its sum, whose lanes the kernel unrolls; rows of
    # 300 are no multiple of the lanes, so each lane's load is masked.
    m, n = x.shape
    out = torch.empty_like(x)
    total = torch.empty([m], dtype=torch.float32, device=x.device)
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
    (out, _), _, msl = run_with_msl(_copy_rows, (x.to("mps"),))
    if MPS_PROVES_BUFFERS_APART:
        assert "_helion_masked(x[" in kernel_body(msl)
    assert torch.equal(out.cpu().view(torch.int16), x.view(torch.int16))
    # Without the MPS allocator's ownership check (Torch 2.9 to 2.11) x may
    # share memory with an output, so each load stays under its mask.
    with patch.object(torch._C, "_mps_host_alias_storage", None, create=True):
        (out, _), _, msl = run_with_msl(
            _copy_rows, (x.to("mps"),), module_key="conditional"
        )
    assert "_helion_masked(x[" not in kernel_body(msl)
    assert torch.equal(out.cpu().view(torch.int16), x.view(torch.int16))
    # The selects with x bound in constant memory, as MLX binds a small input.
    (launch,) = capture_metal_launches(_copy_rows, (x.to("mps"),))
    if MPS_PROVES_BUFFERS_APART:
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
