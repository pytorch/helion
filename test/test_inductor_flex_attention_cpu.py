"""Registration and eligibility tests. No device or kernel compilation needed."""

from __future__ import annotations

from contextvars import Context
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

from helion._compat import requires_torch_version

if not requires_torch_version("2.17"):
    pytest.skip("requires the torch 2.17 FlexAttention HOP", allow_module_level=True)

from torch._inductor import config
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import user_lowerings

from helion.inductor.lowering.flex_attention import register_flex_attention
from helion.inductor.lowering.flex_attention import unregister_flex_attention
from helion.inductor.lowering.flex_attention import use_flex_attention
from helion.inductor.lowering.flex_attention._arguments import unpack
from helion.inductor.lowering.flex_attention._lowering import _is_pointwise
from helion.inductor.lowering.flex_attention._lowering import _score_backward
from helion.inductor.lowering.flex_attention._lowering import _supported_shapes
from helion.inductor.lowering.flex_attention._lowering import _uses_score

pytestmark = pytest.mark.cpu_only

FWD = torch.ops.higher_order.flex_attention
BWD = torch.ops.higher_order.flex_attention_backward


def test_explicit_registration_and_cleanup():
    previous = Mock(return_value=None)
    with (
        patch.dict(user_lowerings, {FWD: previous}),
        config.patch(force_disable_caches=False),
    ):
        user_lowerings.pop(BWD, None)
        register_flex_attention()
        try:
            installed = user_lowerings[FWD], user_lowerings[BWD]
            assert installed[0] is not previous
            assert config.force_disable_caches
            register_flex_attention()
            with use_flex_attention():
                assert (user_lowerings[FWD], user_lowerings[BWD]) == installed
            assert (user_lowerings[FWD], user_lowerings[BWD]) == installed
        finally:
            unregister_flex_attention()
        unregister_flex_attention()
        assert user_lowerings[FWD] is previous
        assert BWD not in user_lowerings
        assert not config.force_disable_caches


def test_wrong_context_cannot_tear_down_registration():
    with patch.dict(user_lowerings), config.patch(force_disable_caches=False):
        previous = user_lowerings.get(FWD), user_lowerings.get(BWD)
        register_flex_attention()
        try:
            installed = user_lowerings[FWD], user_lowerings[BWD]
            with pytest.raises(RuntimeError, match="another context"):
                Context().run(register_flex_attention)
            for other in (Context(), copy_context()):
                with pytest.raises(RuntimeError, match="context that registered"):
                    other.run(unregister_flex_attention)
                assert (user_lowerings[FWD], user_lowerings[BWD]) == installed
                assert config.force_disable_caches
        finally:
            unregister_flex_attention()
        assert (user_lowerings.get(FWD), user_lowerings.get(BWD)) == previous
        assert not config.force_disable_caches


def test_explicit_registration_outlives_replaced_scope():
    with patch.dict(user_lowerings), config.patch(force_disable_caches=True):
        original = user_lowerings.get(FWD)
        try:
            with use_flex_attention():
                unregister_flex_attention()
                register_flex_attention()
                installed = user_lowerings[FWD]
            assert user_lowerings[FWD] is installed
        finally:
            unregister_flex_attention()
        assert user_lowerings.get(FWD) is original
        assert config.force_disable_caches


def test_restore_lowerings_after_exception():
    original = lowerings[FWD]
    previous = Mock(return_value=None)
    with (
        patch.dict(user_lowerings, {FWD: previous}),
        config.patch(force_disable_caches=False),
    ):
        user_lowerings.pop(BWD, None)
        with pytest.raises(RuntimeError, match="interrupted"), use_flex_attention():
            assert config.force_disable_caches
            assert lowerings[FWD] is original
            assert BWD in user_lowerings
            # An unrecognized HOP signature must go to the previous lowering.
            assert user_lowerings[FWD]() is None
            previous.assert_called_once_with()
            raise RuntimeError("interrupted")
        assert not config.force_disable_caches
        assert user_lowerings[FWD] is previous
        assert BWD not in user_lowerings


def test_does_not_overwrite_later_registration():
    replacement = Mock(return_value=None)
    with patch.dict(user_lowerings):
        with use_flex_attention():
            user_lowerings[BWD] = replacement
        assert user_lowerings[BWD] is replacement


def test_forward_and_backward_block_tables():
    graph = SimpleNamespace(graph_module=object())
    blocks = (*range(14), 128, 128, graph)
    qkv = (None, None, None)
    tail = (blocks, 0.125, {}, (), ())
    fw = unpack(FWD, (*qkv, graph, *tail), {"out_dtype": torch.float16})
    bw = unpack(
        BWD,
        (*qkv, None, None, None, None, graph, graph, *tail),
        {"grad_dtype": torch.float16},
    )
    assert fw is not None and fw.tables == blocks[2:6] and not fw.backward
    assert bw is not None and bw.tables == blocks[6:10] and bw.backward
    assert bw.joint is graph.graph_module
    assert unpack(FWD, (*qkv, graph, *tail), {"unknown_kwarg": True}) is None
    assert unpack(FWD, (*qkv, graph, blocks, 0.125, {}, (1,), ()), {}) is None
    assert (
        unpack(FWD, (*qkv, graph, blocks, 0.125, {"BACKEND": "TRITON"}, (), ()), {})
        is None
    )


def test_scalar_only_modifiers_are_not_tilewise():
    def scale(x):
        return torch.ops.aten.mul.Scalar(x, 5)

    def reduce_score(x):
        return torch.ops.aten.sum.default(x)

    def reduce_mask(i, j):
        return torch.ops.aten.all.default(torch.ops.aten.ge.Tensor(i, j))

    assert _is_pointwise(torch.fx.symbolic_trace(scale))
    assert not _is_pointwise(torch.fx.symbolic_trace(reduce_score))
    assert not _is_pointwise(torch.fx.symbolic_trace(reduce_mask))


def test_score_dependency_and_joint_graph():
    def ignores_score(score, b, h, i, j):
        # make_fx specializes score.dtype to a constant before lowering.
        return i.to(torch.float32)

    def scaled(score, b, h, i, j):
        return score * 5

    def joint(score, b, h, i, j, grad):
        return (grad * 5, None, None, None, None)

    assert not _uses_score(torch.fx.symbolic_trace(ignores_score))
    assert _uses_score(torch.fx.symbolic_trace(scaled))
    backward = _score_backward(torch.fx.symbolic_trace(joint), torch.float16)
    assert backward is not None
    grad = torch.tensor(3.0)
    torch.testing.assert_close(backward(grad, torch.tensor(2.0), 0, 0, 0, 0), grad * 5)


def test_value_uses_the_same_indices_as_key():
    q, k = [2, 4, 384, 64], [2, 2, 256, 64]
    assert _supported_shapes(q, k, k)
    assert not _supported_shapes(q, k, [1, 2, 256, 64])
    assert not _supported_shapes(q, k, [2, 1, 256, 64])
    assert not _supported_shapes(q, k, [2, 2, 128, 64])
    assert not _supported_shapes([2, 3, 384, 64], k, k)
    assert not _supported_shapes([2, 4, 383, 64], k, k)
