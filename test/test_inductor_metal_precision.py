"""MPS coverage for the Helion Inductor precision-cast contract."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codegen import common
from torch._inductor.utils import run_and_get_code

from helion._compat import requires_torch_version
from helion._testing import skipUnlessBackends

if TYPE_CHECKING:
    from collections.abc import Callable

DEVICE = "mps"

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
    pytest.mark.skipif(
        not requires_torch_version("2.16"), reason="requires torch 2.16"
    ),
]


def run_emulated(
    fn: Callable[..., torch.Tensor], *args: torch.Tensor
) -> tuple[torch.Tensor, list[str]]:
    """fn(*args) compiled with emulate_precision_casts by helion.inductor,
    whose HelionScheduling is registered for the mps device here, and the
    output code."""
    from helion.inductor import HelionScheduling

    common.init_backend_registration()
    with patch.dict(common.device_codegens), patch.dict(common.custom_backend_passes):
        stock = common.device_codegens["mps"]
        common.register_backend_for_device(
            "mps", HelionScheduling, stock.wrapper_codegen
        )
        opts = {
            "cuda_backend": "helion",
            "helion.backend": "metal",
            "helion.autotune_effort": "none",
            "helion.tune_in_subprocess": False,
            "helion.tune_in_sequence": False,
            "helion.native_matmul": False,
            "emulate_precision_casts": True,
            "fx_graph_cache": False,
        }
        compiled = torch.compile(fn, fullgraph=True, options=opts)
        actual, sources = run_and_get_code(compiled, *args)
    assert any('@helion.kernel(backend="metal"' in src for src in sources)
    return actual, sources


@pytest.mark.parametrize(
    ("dtype", "midpoint"), [(torch.bfloat16, 256), (torch.float16, 2048)]
)
def test_lowp_pointwise_preserves_every_round(
    dtype: torch.dtype, midpoint: int
) -> None:
    def fn(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return ((x.float() + delta).to(x.dtype) + 1) + 1

    # Every +1 ties at the midpoint, and rounding before the second add
    # matters. Mix in non-tie values and force a masked tail.
    x = torch.full((23, 29), midpoint, dtype=dtype, device=DEVICE).T
    delta = torch.zeros_like(x, dtype=torch.float32)
    delta[::2, ::3] = 4.0
    actual, _ = run_emulated(fn, x, delta)
    torch.testing.assert_close(actual, fn(x, delta), rtol=0, atol=0)


def test_bitcast_reads_the_rounded_bits() -> None:
    # The rounded bf16 value computes in float32, which the bitcast casts back
    # to bf16 before it reinterprets the 16 bits.
    def fn(x: torch.Tensor) -> torch.Tensor:
        return (x + 1).bfloat16().view(torch.int16).int()

    x = torch.randn(64, 33, device=DEVICE)
    actual, _ = run_emulated(fn, x)
    torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)


def test_bitcast_of_a_bitcast_reads_16_bits() -> None:
    # The first view's bf16 value computes in float32, which the second view
    # casts back to bf16 before it reinterprets the 16 bits as fp16.
    def fn(x: torch.Tensor) -> torch.Tensor:
        return (x + 1).view(torch.bfloat16).view(torch.float16).float()

    # Bits that are finite numbers as both bf16 and fp16.
    x = torch.arange(0x3C00, 0x3C00 + 64 * 33, device=DEVICE)
    x = x.to(torch.int16).view(64, 33)
    actual, _ = run_emulated(fn, x)
    torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)
