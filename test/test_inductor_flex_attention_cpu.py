"""Registration and eligibility tests. No device or kernel compilation needed."""

from __future__ import annotations

from contextvars import Context
from contextvars import copy_context
import functools
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

from helion._compat import requires_torch_version

if not requires_torch_version("2.17"):
    pytest.skip("requires the torch 2.17 FlexAttention HOP", allow_module_level=True)

from torch._inductor import config
from torch._inductor.codecache import compiled_fx_graph_hash
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import register_lowering
from torch._inductor.lowering import user_lowerings
from torch.nn.attention import flex_attention as flex

from helion.inductor.lowering.flex_attention import _HAS_CACHE_KEY
from helion.inductor.lowering.flex_attention import _HAS_NAMED_LOWERINGS
from helion.inductor.lowering.flex_attention import _cache_key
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


@pytest.mark.skipif(not _HAS_CACHE_KEY, reason="requires keyed Inductor lowerings")
def test_cache_key_tracks_registration_and_settings(monkeypatch):
    graph = torch.fx.Graph()
    graph.output(graph.call_function(FWD, (graph.placeholder("q"),)))
    gm = torch.fx.GraphModule({}, graph)

    def key():
        return compiled_fx_graph_hash(gm, [], {}, [])[0]

    with patch.dict(user_lowerings), config.patch(force_disable_caches=False):
        user_lowerings.pop(FWD, None)
        user_lowerings.pop(BWD, None)
        native = key()
        with use_flex_attention():
            assert not config.force_disable_caches
            registered = key()
            assert registered != native
            with monkeypatch.context() as env:
                env.setenv("HELION_CACHE_DIR", "a-different-directory")
                assert key() != registered
        assert key() == native
        with use_flex_attention():
            assert key() == registered


def test_cache_key_tracks_noncurrent_gpu():
    capabilities = [(10, 0), (10, 3)]
    with (
        patch.object(torch.backends.mps, "is_available", return_value=False),
        patch.object(torch.version, "cuda", "13.2"),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(
            torch.cuda, "get_device_capability", side_effect=capabilities.__getitem__
        ) as probe,
        patch(
            "helion.inductor.lowering.flex_attention._cute_backend_requirement_error",
            return_value=None,
        ),
    ):
        original = _cache_key()
        assert original is not None
        capabilities[1] = (9, 0)
        assert _cache_key() != original
        probe.side_effect = [(10, 0), RuntimeError("cannot initialize CUDA after fork")]
        assert _cache_key() is None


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
            assert config.force_disable_caches == (not _HAS_CACHE_KEY)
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
                assert config.force_disable_caches == (not _HAS_CACHE_KEY)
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
            assert config.force_disable_caches == (not _HAS_CACHE_KEY)
            assert lowerings[FWD] is original
            assert BWD in user_lowerings
            # An unrecognized HOP signature must go to the previous lowering.
            assert user_lowerings[FWD]({}, (), ()) is None
            previous.assert_called_once_with({}, (), ())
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


requires_named = pytest.mark.skipif(
    not _HAS_NAMED_LOWERINGS, reason="requires named Inductor lowerings"
)


@requires_named
def test_backward_registration_failure_restores_forward():
    names = flex._VALID_BACKENDS
    with patch.dict(user_lowerings), config.patch(force_disable_caches=False):
        previous = Mock(return_value=None)
        user_lowerings[FWD] = previous
        user_lowerings.pop(BWD, None)

        @register_lowering(
            BWD, lowering_dict=user_lowerings, type_promotion_kind=None, name="HELION"
        )
        def other(*args):
            return NotImplemented

        with pytest.raises(ValueError, match="duplicate name"):
            register_flex_attention()
        assert user_lowerings[FWD] is previous
        assert user_lowerings[BWD].providers["HELION"] is other
        assert names == flex._VALID_BACKENDS
        assert not config.force_disable_caches


@requires_named
def test_nested_scopes_reuse_named_lowerings():
    names = flex._VALID_BACKENDS
    with use_flex_attention():
        forward, backward = user_lowerings[FWD], user_lowerings[BWD]
        with use_flex_attention():
            assert user_lowerings[FWD] is forward
            assert user_lowerings[BWD] is backward
        assert "HELION" in forward.providers and "HELION" in backward.providers
        assert "HELION" in flex._VALID_BACKENDS
    assert names == flex._VALID_BACKENDS


@requires_named
def test_later_named_registration_keeps_its_frontend_name():
    with (
        patch.dict(user_lowerings),
        patch.object(flex, "_VALID_BACKENDS", flex._VALID_BACKENDS),
    ):
        with use_flex_attention():
            original = user_lowerings[FWD].providers["HELION"]
            user_lowerings[FWD] = Mock(return_value=None)

            @register_lowering(
                FWD,
                lowering_dict=user_lowerings,
                type_promotion_kind=None,
                name="HELION",
            )
            @functools.wraps(original)
            def replacement(*args):
                return NotImplemented

        assert user_lowerings[FWD].providers["HELION"] is replacement
        assert "HELION" in flex._VALID_BACKENDS
        with pytest.raises(ValueError, match="duplicate name"), use_flex_attention():
            pytest.fail("A copied wrapper is not an active Helion scope")


@requires_named
def test_named_dispatch_preserves_existing_provider():
    calls = []
    with (
        patch.dict(user_lowerings),
        patch.object(flex, "_VALID_BACKENDS", flex._VALID_BACKENDS),
    ):
        user_lowerings.pop(FWD, None)

        @register_lowering(
            FWD, lowering_dict=user_lowerings, type_promotion_kind=None, name="Z_PROBE"
        )
        def decline(*args):
            calls.append("Z_PROBE")
            return NotImplemented

        previous = user_lowerings[FWD]
        names = flex._VALID_BACKENDS
        with use_flex_attention():
            assert "HELION" in flex._VALID_BACKENDS
            with pytest.raises(RuntimeError, match="HELION declined"):
                user_lowerings[FWD]({"BACKEND": "HELION"}, (), ())
            assert not calls
            assert user_lowerings[FWD]({}, (), ()) is None
            assert calls == ["Z_PROBE"]
        assert names == flex._VALID_BACKENDS
        assert user_lowerings[FWD] is previous
        assert "HELION" not in previous.providers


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
