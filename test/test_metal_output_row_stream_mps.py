"""The output-row-stream layout on the GPU (``output_row_stream_heuristic``):
a cross-entropy backward whose first pass reduces over each row's label
alone, at the default config the heuristic gives it."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _label_grad(
    logits: torch.Tensor, labels: torch.Tensor, lse: torch.Tensor
) -> torch.Tensor:
    m, n = logits.shape
    out = torch.empty_like(logits)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(n):
            hit = tile_r.index[None, :] == labels[tile_x][:, None]
            acc = acc + torch.where(hit, -1.0, 0.0).sum(-1)
        for tile_r in hl.tile(n):
            hit = tile_r.index[None, :] == labels[tile_x][:, None]
            p = torch.exp(logits[tile_x, tile_r].float() - lse[tile_x][:, None])
            grad = torch.where(hit, -1.0, 0.0) - p * acc[:, None]
            out[tile_x, tile_r] = grad.to(logits.dtype)
    return out


def test_label_grad_at_the_default_layout() -> None:
    # 65,600 columns: past 128 tiles of half a threadgroup, and ragged.
    m, n = 256, 65_600
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(m, n, generator=g).to(torch.bfloat16)
    labels = torch.randint(0, n, (m,), generator=g)
    labels[::7] = -100  # ignored rows: no label to hit
    lse = torch.logsumexp(logits.float(), -1)
    args = (logits.to("mps"), labels.to("mps"), lse.to("mps"))
    bound = _label_grad.bind(args)
    default = bound.config_spec.default_config()
    assert default.block_sizes == [1, 512, 512]
    assert default.num_threads == [1, 512, 512]
    got = bound(*args).cpu().float()
    # The default ran, not a config the call fell back to.
    assert bound._config == default
    hit = torch.arange(n)[None, :] == labels[:, None]
    acc = -hit.float().sum(-1, keepdim=True)
    p = torch.exp(logits.float() - lse[:, None])
    expected = (torch.where(hit, -1.0, 0.0) - p * acc).to(torch.bfloat16).float()
    # exp may differ from torch's by an ulp, a bfloat ulp once rounded.
    torch.testing.assert_close(got, expected, rtol=8e-3, atol=1e-7)
