"""Scalar operands of float16 and bfloat16 ops in Metal kernels, rendered on
CPU: the inputs are fake MPS tensors, so the kernel's device, not a Metal
GPU, decides how Inductor lowers a literal.  The bfloat conversions of a
kernel argument (``lane_fold.round_bf16_scalar_casts``) render from CPU
tensors.  ``test_metal_scalar_operands_mps.py`` runs them on MPS."""

from __future__ import annotations

import pytest
import torch
from torch._dynamo import utils as dynamo_utils
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

_CONFIG = helion.Config(block_sizes=[16, 64])


@helion.kernel(backend="metal", static_shapes=True)
def _add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.size()):
        out[rows, cols] = x[rows, cols] + 1
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _keep_above(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.size()):
        out[rows, cols] = torch.where(x[rows, cols] > 0.1, x[rows, cols], 0.0)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _converted_argument(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.size()):
        u = x[rows, cols]
        out[rows, cols] = torch.where(u > s, u, s) + u * s
    return out


def _fake_mps(dtype: torch.dtype) -> torch.Tensor:
    with FakeTensorMode():
        return torch.empty(16, 64, dtype=dtype, device=torch.device("mps"))


def test_metal_experimental_warning_recommends_pytorch_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dynamo_utils, "warn_once_cache", set())
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    kernel = helion.kernel(
        _add_one.fn, backend="metal", static_shapes=True, ref_mode=helion.RefMode.OFF
    )
    with pytest.warns(
        UserWarning, match=r"experimental.*PyTorch 2\.16 or newer.*older versions"
    ) as caught:
        first = kernel.bind((torch.zeros(4, 4),))
        second = kernel.bind((torch.zeros(8, 4),))
    assert first is not second
    assert len(caught) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_literals_on_mps(dtype: torch.dtype) -> None:
    # Inductor rounds the literal of a 16-bit add (on MPS) and compare (on
    # every device) to the tensor's dtype on the host; an unbacked symbol
    # (zuf0) in its place left the shader with an undeclared identifier.
    add = _add_one.bind((_fake_mps(dtype),)).to_code(_CONFIG)
    assert "zuf" not in add, add
    assert "v_0 = 1.0" in add, add

    compare = _keep_above.bind((_fake_mps(dtype),)).to_code(_CONFIG)
    assert "zuf" not in compare, compare
    rounded = torch.tensor(0.1, dtype=dtype).item()
    assert f"v_0 = {rounded!r}" in compare, compare


def test_converted_argument_rounds_in_integers() -> None:
    # A bfloat conversion of a float argument, by a compare and by a select's
    # fill, rounds through helion_bf16_cast: beside the product's float read
    # of s, Metal turns static_cast<bfloat>(s) into 0.
    x = torch.randn(16, 64, dtype=torch.bfloat16)
    msl = render_msl(_converted_argument, (x, 0.1), _CONFIG)
    assert msl.count("helion_bf16_cast(s)") == 2, msl
    assert "static_cast<bfloat>(static_cast<float>(s))" not in msl, msl
