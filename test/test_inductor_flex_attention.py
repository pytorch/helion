"""Numerics and generated code for Inductor's opt-in Helion FlexAttention path."""

from __future__ import annotations

from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

from helion._compat import requires_torch_version
from helion._testing import DEVICE
from helion._testing import _has_cute_dsl
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends

if not requires_torch_version("2.17"):
    pytest.skip("requires the torch 2.17 FlexAttention HOP", allow_module_level=True)

from torch._inductor.exc import InductorError
from torch._inductor.lowering import user_lowerings
from torch._inductor.utils import run_and_get_code
from torch.nn.attention.flex_attention import AuxRequest
from torch.nn.attention.flex_attention import BlockMask
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.attention.flex_attention import flex_attention

from helion.inductor.lowering.flex_attention import _HAS_NAMED_LOWERINGS
from helion.inductor.lowering.flex_attention import use_flex_attention
from helion.inductor.lowering.flex_attention._kernels import get_kernel

pytestmark = [
    skipUnlessBackends(["cute", "metal"]),
    skipIfRefEagerMark("checks compiled kernels"),
]


@pytest.fixture(autouse=True)
def _device():
    if DEVICE.type == "cuda":
        if not (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] == 10
            and _has_cute_dsl()
        ):
            pytest.skip("requires Blackwell SM10x with CuTe DSL")
    elif DEVICE.type != "mps":
        pytest.skip("requires CUDA or MPS")
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _bias(score, b, h, i, j):
    return score + (h + 1) * (j - i) * 0.0009765625


def _window(b, h, i, j):
    return (i >= j) & (i - j < 256)


def _inputs(width=64):
    generator = torch.Generator().manual_seed(42)
    xs = [
        torch.randn(1, h, 384, width, generator=generator, dtype=torch.float16)
        for h in (4, 2, 2)
    ]
    mask = create_block_mask(
        _window, None, None, 384, 384, device=xs[0].device, BLOCK_SIZE=128
    ).to(DEVICE)
    return xs, mask


def _reference(q, k, v):
    k, v = (x.repeat_interleave(2, dim=1) for x in (k, v))
    scores = q @ k.transpose(-1, -2) / q.size(-1) ** 0.5
    h = torch.arange(4)[None, :, None, None]
    i, j = torch.arange(384)[:, None], torch.arange(384)[None, :]
    scores = _bias(scores, 0, h, i, j).masked_fill(~_window(0, h, i, j), -torch.inf)
    return scores.softmax(-1) @ v, scores.logsumexp(-1), scores.amax(-1)


def _check(actual, reference, tol=0.003):
    torch.testing.assert_close(
        actual.detach().cpu().double(), reference.detach(), atol=tol, rtol=tol
    )


requires_named = pytest.mark.skipif(
    not _HAS_NAMED_LOWERINGS,
    reason="requires named Inductor lowerings",
)


@pytest.mark.parametrize(
    "backend", ["AUTO", pytest.param("HELION", marks=requires_named)]
)
@pytest.mark.slow
@pytest.mark.timeout(180)
def test_compiled_flex_attention(backend):
    xs, mask = _inputs()
    grad = DEVICE.type == "cuda"
    args = [x.to(DEVICE).requires_grad_(grad) for x in xs]
    refs = [x.double().requires_grad_(grad) for x in xs]
    gold, lse, maximum = _reference(*refs)

    def fn(q, k, v, bm):
        return flex_attention(
            q,
            k,
            v,
            score_mod=_bias,
            block_mask=bm,
            enable_gqa=True,
            kernel_options={"BACKEND": backend},
            return_aux=AuxRequest(lse=True, max_scores=not grad),
        )

    with use_flex_attention():
        (out, aux), code = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=False), *args, mask
        )
        src = "\n".join(code)
        assert "_helion_flex_attention_forward" in src
        assert ("tcgen05" if grad else "@metal_jit") in src
        _check(out, gold)
        _check(aux.lse, lse, 0.0003)
        if not grad:
            _check(aux.max_scores, maximum, 0.0003)
            return
        generator = torch.Generator().manual_seed(7)
        do = torch.randn(xs[0].shape, dtype=xs[0].dtype, generator=generator)
        dlse = torch.randn(lse.shape, generator=generator) * 0.1
        expected = torch.autograd.grad((gold, lse), refs, (do.double(), dlse.double()))
        actual, code = run_and_get_code(
            torch.autograd.grad, (out, aux.lse), args, (do.to(DEVICE), dlse.to(DEVICE))
        )
        assert "_helion_flex_attention_backward" in "\n".join(code)
        assert "tcgen05" in "\n".join(code)
        for got, ref in zip(actual, expected, strict=True):
            _check(got, ref, 0.007)


def test_unsupported_width_uses_previous_then_native():
    xs, mask = _inputs(width=32)
    args = [x.to(DEVICE) for x in xs]
    gold = _reference(*(x.double() for x in xs))[0]
    previous = Mock(return_value=None)
    op = torch.ops.higher_order.flex_attention

    def fn(q, k, v, bm):
        return flex_attention(q, k, v, score_mod=_bias, block_mask=bm, enable_gqa=True)

    with patch.dict(user_lowerings, {op: previous}), use_flex_attention():
        out, code = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=False), *args, mask
        )
        assert previous.called
        assert "_helion_flex_attention_forward" not in "\n".join(code)
        _check(out, gold, 0.004)


@requires_named
def test_forced_helion_does_not_fall_back():
    xs, mask = _inputs(width=32)
    previous = Mock(return_value=None)
    op = torch.ops.higher_order.flex_attention

    def fn(q, k, v, bm):
        return flex_attention(
            q,
            k,
            v,
            score_mod=_bias,
            block_mask=bm,
            enable_gqa=True,
            kernel_options={"BACKEND": "HELION"},
        )

    with patch.dict(user_lowerings, {op: previous}), use_flex_attention():
        with pytest.raises(InductorError, match="HELION declined"):
            torch.compile(fn, fullgraph=True, dynamic=False)(
                *(x.to(DEVICE) for x in xs), mask
            )
        previous.assert_not_called()


@skipUnlessBackends(["metal"])
@pytest.mark.parametrize("sliced", [False, True])
def test_native_mps_fallback(sliced):
    xs, mask = _inputs()
    args = [x.to(DEVICE) for x in xs]
    if sliced:
        mask = BlockMask.from_kv_blocks(
            mask.kv_num_blocks[0, 0],
            mask.kv_indices[0, 0],
            mask.full_kv_num_blocks[0, 0],
            mask.full_kv_indices[0, 0],
            BLOCK_SIZE=128,
            mask_mod=_window,
            seq_lengths=(384, 384),
            compute_q_blocks=False,
        )

    def ignores_score(score, b, h, i, j):
        return i.to(score.dtype)

    def fn(q, k, v, bm):
        return flex_attention(
            q,
            k,
            v,
            block_mask=bm,
            enable_gqa=True,
            score_mod=_bias if sliced else ignores_score,
        )

    with use_flex_attention():
        out, code = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=False), *args, mask
        )
    assert "_helion_flex_attention_forward" not in "\n".join(code)
    # The unsliced mask has the same meaning as the sliced one.
    if sliced:
        ref = _reference(*(x.double() for x in xs))[0]
    else:
        rows = torch.arange(384)
        keep = _window(0, 0, rows[:, None], rows[None, :]).double()
        ref = (keep / keep.sum(-1, keepdim=True)) @ xs[2].double().repeat_interleave(
            2, 1
        )
    _check(out, ref, 0.004)


def _masked_bias(score, b, h, i, j):
    return _bias(score, b, h, i, j) / (i >= j).to(score.dtype)


def _masked_grad(grad, score, b, h, i, j):
    return grad / (i >= j).to(grad.dtype)


@skipUnlessBackends(["metal"])
def test_metal_backward_masks_singular_derivative():
    # FlexAttention doesn't enable autograd on MPS yet. Exercise its kernel
    # directly, including a masked zero that becomes 0/0 in the score derivative.
    xs, mask = _inputs()
    refs = [x.double().requires_grad_() for x in xs]
    gold, lse, _ = _reference(*refs)
    do = torch.randn(
        xs[0].shape, dtype=xs[0].dtype, generator=torch.Generator().manual_seed(11)
    )
    expected = torch.autograd.grad(gold, refs, do.double())
    q, k, v = (x.to(DEVICE) for x in xs)
    score = torch.fx.symbolic_trace(_masked_bias)
    mask_fn = torch.fx.symbolic_trace(_window)
    fwd = get_kernel("metal", backward=False)
    bwd = get_kernel("metal", backward=True)
    out, lse2, _ = fwd(
        q,
        k,
        v,
        score,
        mask.kv_num_blocks,
        mask.kv_indices,
        mask.full_kv_num_blocks,
        mask.full_kv_indices,
        mask_fn,
        128,
        128,
        0.125,
        (),
        (),
        False,
    )
    _check(out, gold)
    _check(lse2 * 0.6931471805599453, lse, 0.0003)
    do = do.to(DEVICE)
    actual = bwd(
        q,
        k,
        v,
        do,
        lse2,
        (out.float() * do.float()).sum(-1),
        score,
        torch.fx.symbolic_trace(_masked_grad),
        mask.q_num_blocks,
        mask.q_indices,
        mask.full_q_num_blocks,
        mask.full_q_indices,
        mask_fn,
        128,
        128,
        0.125,
        (),
        (),
    )
    for got, ref in zip(actual, expected, strict=True):
        _check(got, ref, 0.007)
