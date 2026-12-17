"""GPU tests of ``cute_early_sweep_loads``: a row reduction whose residual is
loaded in its first sweep stores, bit for bit, what the kernel without the
knob stores, and what eager PyTorch does: 2-D rows of bf16, fp16 and fp32 at
a size no block divides, a transposed residual, a residual the kernel adds
into in place, and a BatchNorm's channel rows gathered through ``//`` and
``%`` with predicated loads."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.late_read_kernels import channel_residual
from helion._testing.late_read_kernels import channel_residual_reference
from helion._testing.late_read_kernels import residual_rows
from helion._testing.late_read_kernels import residual_rows_in_place
from helion._testing.late_read_kernels import residual_rows_reference

pytestmark = skipUnlessBackends(["cute"])

_ROW = {
    "block_sizes": [1],
    "num_threads": [0, 64],
    "reduction_loops": [None],
    "cute_reduction_reloads": ["register"],
    "cute_lane_unroll": 16,
}
_TOLERANCE = {torch.bfloat16: 2e-2, torch.float16: 2e-3, torch.float32: 1e-5}


def _run(kernel: object, args: tuple[object, ...], **config: object) -> torch.Tensor:
    out = args[2]
    assert isinstance(out, torch.Tensor)
    # NaN where the kernel stores nothing, so a store the knob skipped fails.
    out.fill_(float("nan"))
    bound = kernel.bind(args)  # pyrefly: ignore[missing-attribute]
    bound.set_config(helion.Config(**(_ROW | config)))
    bound(*args)
    return out.clone()


@pytest.mark.parametrize(
    ("dtype", "transposed"),
    [
        (torch.bfloat16, False),
        (torch.float16, True),
        (torch.float32, False),
    ],
)
def test_residual_rows_match_the_plain_kernel_and_eager(
    dtype: torch.dtype, transposed: bool
) -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 200, device=DEVICE, dtype=dtype)
    res = (
        torch.randn(200, 6, device=DEVICE, dtype=dtype).t()
        if transposed
        else torch.randn(6, 200, device=DEVICE, dtype=dtype)
    )
    out = torch.empty_like(x)
    plain = _run(residual_rows, (x, res, out))
    early = _run(residual_rows, (x, res, out), cute_early_sweep_loads=True)
    assert torch.equal(early, plain)
    torch.testing.assert_close(
        early,
        residual_rows_reference(x, res),
        atol=_TOLERANCE[dtype],
        rtol=_TOLERANCE[dtype],
    )


def test_gathered_channel_rows_match_the_plain_kernel_and_eager() -> None:
    torch.manual_seed(0)
    x = torch.randn(2 * 5 * 49, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    args = (x, res, torch.empty_like(x))
    config = {"num_threads": [0, 32]}
    plain = _run(channel_residual, args, **config)
    early = _run(
        channel_residual,
        args,
        **config,
        cute_early_sweep_loads=True,
        cute_predicated_element_loads=True,
    )
    assert torch.equal(early, plain)
    torch.testing.assert_close(
        early, channel_residual_reference(x, res), atol=2e-2, rtol=2e-2
    )


def test_in_place_residual_matches_the_plain_kernel_and_eager() -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 200, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    expected = residual_rows_reference(x, res)
    results = []
    for knob in (False, True):
        target = res.clone()
        bound = residual_rows_in_place.bind((x, target))
        bound.set_config(helion.Config(**(_ROW | {"cute_early_sweep_loads": knob})))
        bound(x, target)
        results.append(target)
    assert torch.equal(results[1], results[0])
    torch.testing.assert_close(results[1], expected, atol=2e-2, rtol=2e-2)
