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
    # The second view reinterprets the first's 16 bits as fp16, bf16
    # subnormals (1 and 127) among them, which a cast back from the first
    # view's float32 value could flush.
    def fn(x: torch.Tensor) -> torch.Tensor:
        return (x + 1).view(torch.bfloat16).view(torch.float16).float()

    x = torch.arange(0x3C00, 0x3C00 + 64 * 33, device=DEVICE)
    x = x.to(torch.int16).view(64, 33)
    x[0, :2] = torch.tensor([0, 126], dtype=torch.int16, device=DEVICE)
    actual, _ = run_emulated(fn, x)
    torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)


@pytest.mark.parametrize(("rdim", "one_block"), [(1024, True), (2048, False)])
def test_reread_rdim_of_one_pass_is_one_block(rdim: int, one_block: bool) -> None:
    # A softmax backward whose bias is read transposed, with a stride along
    # the rdim, so the reduction's hint is not INNER: Triton's rule would loop
    # it and store the product g, which the pass after the sum reads again.
    # An rdim one threadgroup reads in one pass is one block instead; a
    # longer one keeps its loop.
    def fn(grad: torch.Tensor, prob: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        p = prob + bias.t()
        g = grad.float() * p
        return (g - p * g.sum(-1, keepdim=True)).to(torch.bfloat16)

    grad = torch.randn(64, rdim, device=DEVICE).bfloat16()
    prob = torch.rand(64, rdim, device=DEVICE)
    bias = torch.rand(rdim, 64, device=DEVICE)
    actual, sources = run_emulated(fn, grad, prob, bias)
    kernel = next(src for src in sources if '@helion.kernel(backend="metal"' in src)
    assert (f"hl.tile({rdim})" not in kernel) == one_block, kernel
    torch.testing.assert_close(
        actual.float(), fn(grad, prob, bias).float(), rtol=0.016, atol=0.002
    )
