"""Native Metal numerics for block-sparse FlexAttention and its backward."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

import helion
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipUnlessBackends

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]


def _window(b, h, m, n):
    return (m >= n) & (m - n < 64)


def _mask_first_rows(b, h, m, n):
    return (m >= 3) & _window(b, h, m, n)


def _bias(score, b, h, m, n):
    return score + (h + 1) * (n - m) * 0.0009765625


def _softcap(score, b, h, m, n):
    return 2.0 * torch.tanh(score * 0.5)


def _softcap_bwd(grad, score, b, h, m, n):
    w = torch.tanh(score * 0.5)
    return grad * (1.0 - w * w)


@pytest.mark.parametrize("irregular", [False, True])
def test_flex_attention_forward_backward(
    irregular: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    flex = import_example("flex_attention")
    if irregular:
        m, n, hq, hk, d, dv = 131, 115, 4, 2, 64, 64
        score_mod, score_mod_bwd, mask_mod = _softcap, _softcap_bwd, _mask_first_rows
        dtype = torch.bfloat16
    else:
        m, n, hq, hk, d, dv = 128, 128, 2, 2, 64, 64
        score_mod, score_mod_bwd, mask_mod = _bias, None, _window
        dtype = torch.float16
    config = helion.Config(block_sizes=[16, 16], num_warps=1)
    for name, cfg in (
        ("helion_flex_attention_kernel", config),
        ("helion_flex_attention_backward_kernel", config),
        (
            "_flex_attention_bwd_preprocess",
            helion.Config(block_sizes=[1, 1, 16], num_warps=1),
        ),
    ):
        original = getattr(flex, name)
        kernel = helion.kernel(
            original.fn,
            config=cfg,
            static_shapes=original.settings.static_shapes,
            fast_math=original.settings.fast_math,
        )
        monkeypatch.setattr(flex, name, kernel)
    g = torch.Generator().manual_seed(381)
    q0, k0, v0, do = [
        torch.randn(shape, generator=g).to(dtype)
        for shape in ((1, hq, m, d), (1, hk, n, d), (1, hk, n, dv), (1, hq, m, dv))
    ]
    q, k, v, do_mps = (a.to(DEVICE) for a in (q0, k0, v0, do))
    # Build on the CPU so this test covers attention, not BlockMask creation.
    mask = create_block_mask(
        mask_mod, None, None, m, n, device=q0.device, BLOCK_SIZE=32
    ).to(q.device)
    out, lse = flex.helion_flex_attention(
        q, k, v, score_mod, mask, enable_gqa=hq != hk, return_lse=True
    )
    grads = flex.helion_flex_attention_backward(
        q, k, v, out, lse, do_mps, score_mod, score_mod_bwd, mask, enable_gqa=hq != hk
    )
    qr, kr, vr = (t.double().requires_grad_() for t in (q0, k0, v0))
    kr_rep = kr.repeat_interleave(hq // hk, dim=1)
    vr_rep = vr.repeat_interleave(hq // hk, dim=1)
    rows, cols = torch.arange(m)[:, None], torch.arange(n)[None, :]
    heads = torch.arange(hq)[None, :, None, None]
    keep = mask_mod(0, heads, rows, cols)
    s = score_mod(qr @ kr_rep.transpose(-1, -2) / math.sqrt(d), 0, heads, rows, cols)
    s = s.masked_fill(~keep, -torch.inf)
    valid = keep.any(-1, keepdim=True)
    safe = torch.where(valid, s, 0)
    reference = torch.where(valid, safe.softmax(-1), 0) @ vr_rep
    grad_ref = torch.autograd.grad(reference, (qr, kr, vr), do.double())
    tol = 0.02 if dtype == torch.bfloat16 else 0.004
    torch.testing.assert_close(out.cpu().double(), reference, atol=tol, rtol=tol)
    torch.testing.assert_close(
        lse.cpu().double(), s.logsumexp(-1), atol=2e-4, rtol=2e-4
    )
    for actual, expected in zip(grads, grad_ref, strict=True):
        torch.testing.assert_close(actual.cpu().double(), expected, atol=tol, rtol=tol)
    if irregular:
        torch.testing.assert_close(out[:, :, :3], torch.zeros_like(out[:, :, :3]))
        torch.testing.assert_close(
            grads[0][:, :, :3], torch.zeros_like(grads[0][:, :, :3])
        )
