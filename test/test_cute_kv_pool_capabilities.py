"""CuTe pool attention must agree on the target at binding, tuning and launch."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._compiler.cute import bf16_kv_attention
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute import nvfp4_pool_attention
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_BF16
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_NVFP4
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from helion._compiler.cute.target_facts import B200
from helion._compiler.cute.target_facts import GB300
from helion._hardware import HardwareInfo
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import is_cuda
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention
from helion._testing.bf16_kv_attention import bf16_kv_varlen_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_varlen_attention_reference
from helion._testing.bf16_kv_attention import bf16_kv_varlen_prefill_attention
from helion._testing.bf16_kv_attention import varlen_arguments
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.nvfp4_kv_attention import nvfp4_kv_attention_args
from helion._testing.nvfp4_kv_attention import nvfp4_kv_prefill_attention
from helion._testing.nvfp4_pool_attention import decode_nvfp4_pool_rows
from helion._testing.nvfp4_pool_attention import nvfp4_pool_attention_args
from helion._testing.nvfp4_pool_attention import nvfp4_pool_attention_reference
from helion._testing.nvfp4_pool_attention import nvfp4_pool_prefill_attention
from helion._testing.nvfp4_pool_attention import nvfp4_pool_varlen_prefill_attention
from helion._testing.q4_kv_attention import q4_kv_attention_args
from helion._testing.q4_kv_attention import q4_kv_prefill_attention
from helion.runtime.cute.launcher import _append_cute_wrapper_plan

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.cute.target_facts import TargetFacts

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("target", [B200, GB300], ids=["sm100", "sm103"])
@pytest.mark.parametrize("packed", [False, True], ids=["bf16_ring", "nvfp4"])
def test_pool_attention_three_ctas(target: TargetFacts, packed: bool) -> None:
    capability = target.capability
    assert capability is not None
    # Three CTAs need 144 KiB for BF16 or 123 KiB for NVFP4.
    if packed:
        assert capability in nvfp4_pool_attention.PLAN_CAPABILITIES
        source = nvfp4_pool_prefill_attention
        args = nvfp4_pool_attention_args(128, 256, 256)
        bn, fmt = 32, KV_FORMAT_NVFP4
    else:
        assert capability in bf16_kv_attention.PLAN_CAPABILITIES
        source = bf16_kv_varlen_prefill_attention
        args = bf16_kv_varlen_attention_args(128, 300, 128, 256)
        bn, fmt = 48, KV_FORMAT_BF16
    with cpu_render_target(target):
        kernel = helion.kernel(source, backend="cute", static_shapes=False)
        bound = kernel._bind_isolated(args)
        assert bound.config_spec.cute_bf16_kv_attention_available
        config = bound.config_spec.default_config().config
        if packed:
            # At 41 KiB per CTA the 96 KiB budget would normalize three to two.
            assert config["cute_bf16_kv_attn_ctas"] == 3
        else:
            config.update(cute_bf16_kv_attn_bn=bn, cute_bf16_kv_attn_ctas=3)
        (plan,) = wrapper_plans(bound.to_code(helion.Config.from_dict(config)))
    assert (plan["kv_format"], plan["bn"], plan["ctas"]) == (fmt, bn, 3)
    assert plan["lq"] is None
    device = torch.device("cuda:1")
    with patch.object(
        torch.cuda, "get_device_capability", return_value=capability
    ) as query:
        _append_cute_wrapper_plan([], [], plan, device=device)
        query.assert_called_once_with(device)
        with pytest.raises(helion.exc.BackendUnsupported, match="wrapper geometry"):
            _append_cute_wrapper_plan(
                [], [], plan | {"warps": 8, "tail": 0}, device=device
            )
    with (
        patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
        pytest.raises(helion.exc.BackendUnsupported, match="wrapper geometry"),
    ):
        _append_cute_wrapper_plan([], [], plan, device=device)
    # Offline assembly has no device. Only a known target can lift the budget.
    _append_cute_wrapper_plan([], [], plan)
    offline = plan.copy()
    assert offline.pop("target_sm") == 10 * capability[0] + capability[1]
    _append_cute_wrapper_plan([], [], offline | {"ctas": 2})
    for invalid in (
        offline,
        plan | {"target_sm": 101},
        plan | {"warps": 8, "tail": 0},
        plan | {"ctas": 1, "warps": 8, "tail": 32},
        plan | {"kv_format": KV_FORMAT_Q4_GS32_ZPF16},
    ):
        with pytest.raises(helion.exc.BackendUnsupported, match="wrapper geometry"):
            _append_cute_wrapper_plan([], [], invalid)
    with pytest.raises(AssertionError):
        _append_cute_wrapper_plan([], [], plan | {"target_sm": "100"})


@pytest.mark.parametrize("target", [B200, GB300], ids=["sm100", "sm103"])
@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_nvfp4_varlen_pool(target: TargetFacts, static: bool) -> None:
    q, k, v, info, scale = nvfp4_pool_attention_args(256, 1000, 1024, segments=4)
    assert isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)
    assert isinstance(info, torch.Tensor)
    args = (
        q,
        k.view(2048, 2, -1),
        v.view(2048, 2, -1),
        *varlen_arguments(info, 2),
        scale,
    )
    with cpu_render_target(target):
        kernel = helion.kernel(
            nvfp4_pool_varlen_prefill_attention, backend="cute", static_shapes=static
        )
        bound = kernel._bind_isolated(args)
        (plan,) = wrapper_plans(bound.to_code(bound.config_spec.default_config()))
    assert plan["varlen"] and plan["kv_format"] == KV_FORMAT_NVFP4
    assert plan["lq"] == (256 if static else None)
    assert plan["ctas"] == 3
    _append_cute_wrapper_plan([], [], plan)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_other_packed_plans_keep_their_capability_guards(
    capability: tuple[int, int],
) -> None:
    with cpu_render_target(capability=capability):
        kernel = helion.kernel(q4_kv_prefill_attention, backend="cute")
        bound = kernel._bind_isolated(q4_kv_attention_args(128, 256, 256))
        assert not bound.config_spec.cute_bf16_kv_attention_available

        kernel = helion.kernel(
            nvfp4_kv_prefill_attention, backend="cute", static_shapes=True
        )
        bound = kernel._bind_isolated(nvfp4_kv_attention_args(256, 1000, 0, 1024))
        assert not bound.config_spec.cute_nvfp4_attention_available


def test_hip_build_rejected_before_pool_matching() -> None:
    require_cute_codegen()
    # gfx1030 can report the same capability as GB300. Exercise the real
    # backend check with uncached version probes, even after a CUDA bind.
    args = nvfp4_pool_attention_args(128, 256, 256)
    with (
        cpu_render_target(
            capability=(10, 3),
            hardware=HardwareInfo("rocm", "gfx1030", "6.4", "gfx1030"),
            is_hip=True,
            mock_cuda=False,
        ),
        patch.object(
            _compat, "requires_cuda_version", _compat.requires_cuda_version.__wrapped__
        ),
        patch.object(
            cutedsl_compat,
            "_cute_backend_requirement_error",
            cutedsl_compat._cute_backend_requirement_error.__wrapped__,
        ),
        pytest.raises(
            helion.exc.CuteBackendUnavailable, match="torch.version.cuda is None"
        ),
    ):
        helion.kernel(nvfp4_pool_prefill_attention, backend="cute")._bind_isolated(args)


@pytest.fixture
def native_capability() -> tuple[int, int]:
    if not is_cuda() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    capability = torch.cuda.get_device_capability()
    if capability not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100 or SM103")
    return capability


def _run_native(
    fn: Callable[..., torch.Tensor],
    args: tuple[object, ...],
    bn: int,
    fmt: int,
    capability: tuple[int, int],
) -> torch.Tensor:
    cfg = helion.Config(
        block_sizes=[64, 8],
        cute_bf16_kv_attn_bn=bn,
        cute_bf16_kv_attn_rev=True,
        cute_bf16_kv_attn_warps=4,
        cute_bf16_kv_attn_ctas=3,
        cute_bf16_kv_attn_tail=32,
    )
    bound = helion.kernel(fn, backend="cute", config=cfg, static_shapes=False).bind(
        args
    )
    assert bound.config_spec.target_device_capability == capability
    (plan,) = wrapper_plans(bound.to_code(cfg))
    assert plan["lq"] is None
    assert (
        plan["bn"],
        plan["ctas"],
        plan["warps"],
        plan["tail"],
        plan["kv_format"],
    ) == (bn, 3, 4, 32, fmt)
    assert plan["target_sm"] == 10 * capability[0] + capability[1]
    return bound(*args)


@pytest.mark.cuda
def test_native_bf16_ring(native_capability: tuple[int, int]) -> None:
    args = bf16_kv_varlen_attention_args(
        257,
        7500,
        2048,
        6143,
        columns=17,
        segments=32,
        device=DEVICE,
        packing=[(0, 240, 0, 7500), (240, 17, 15, 407)],
    )
    out = _run_native(
        bf16_kv_varlen_prefill_attention,
        args,
        48,
        KV_FORMAT_BF16,
        native_capability,
    )
    ref = bf16_kv_varlen_attention_reference(*args)
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.01, atol=0.002)
    assert (out.float() - ref).norm() / ref.norm() < 5e-3


@pytest.mark.cuda
def test_native_nvfp4(native_capability: tuple[int, int]) -> None:
    args = nvfp4_pool_attention_args(
        512,
        0,
        4096,
        columns=3,
        segments=8,
        packing=[(0, 215, 2, 3000), (215, 297, 0, 351)],
        device=DEVICE,
    )
    q, k, v, info, scale = args
    assert isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)
    out = _run_native(
        nvfp4_pool_prefill_attention, args, 32, KV_FORMAT_NVFP4, native_capability
    )
    ref_args = (q, decode_nvfp4_pool_rows(k), decode_nvfp4_pool_rows(v), info, 0, scale)
    bf = _run_native(
        bf16_kv_prefill_attention, ref_args, 32, KV_FORMAT_BF16, native_capability
    )
    assert torch.equal(out.view(torch.int16), bf.view(torch.int16))
    torch.testing.assert_close(
        out.float(), nvfp4_pool_attention_reference(*args), rtol=2e-2, atol=2e-2
    )
