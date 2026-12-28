from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import json
import math
import operator
import os
import re
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import cute_flash
from helion._compiler.cute.attention_plan import DOCUMENT_MASK_KIND
from helion._compiler.cute.attention_plan import PREFIX_LM_MASK_KIND
from helion._compiler.cute.attention_plan import ROW_KV_BEGIN_MASK_KIND
from helion._compiler.cute.attention_plan import SLIDING_WINDOW_MASK_KIND
from helion._compiler.cute.attention_plan import SOFTCAP_KIND
from helion._compiler.cute.attention_plan import AttentionScoreModifier
from helion._compiler.cute.attention_plan import AttentionScorePlan
from helion._compiler.cute.attention_plan import causal_score_plan
from helion._compiler.cute.attention_plan import dense_score_plan
from helion._compiler.cute.autotune.flash_surface import _resolve_cute_flash_config
from helion._compiler.cute.autotune.flash_surface import enable_cute_flash_search
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.causal_range import CausalRangeProof
from helion._compiler.cute.flash_policy import get_flash_target_policy
from helion._compiler.cute.flash_policy import registered_flash_target_policies
from helion._compiler.cute.flash_tuning import FlashCausalTuningPolicy
from helion._compiler.cute.flash_tuning import FlashDenseTuningPolicy
from helion._compiler.cute.flash_tuning import FlashPackedExp2Mode
from helion._compiler.cute.flash_tuning import FlashSoftmaxLowering
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import skipUnlessCuteAvailable
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
import helion.language as hl

if TYPE_CHECKING:
    from helion._compiler.device_function import DeviceFunction

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")

# ``_flash_runtime`` imports cutlass at module scope, so it must be loaded after
# the skip gate above rather than with the normal top-of-file imports.
_flash_runtime = importlib.import_module("helion._compiler.cute._flash_runtime")

_DEG2_PACKET = "deg2_16x6"
_HYBRID_PACKET = "hybrid_deg1_16x8"
_DEG1_PACKET = "deg1_16x8"
_DEG1_SHORT_PACKET = "deg1_8x2_corr10"
_CAUSAL_HD128_RESIDENT_PACKET = (
    "causal_hd128_resident3_013_prefetch2_deg2_early_acquire"
)
_CAUSAL_HD128_RESIDENT_16X4_PACKET = (
    "causal_hd128_resident3_013_prefetch2_deg2_16x4_early_acquire"
)
_CAUSAL_HD128_RESIDENT_16X2_PACKET = (
    "causal_hd128_resident3_013_prefetch2_deg2_16x2_early_acquire"
)
_CAUSAL_HD128_RESIDENT_XU_PACKET = (
    "causal_hd128_resident3_013_prefetch2_xu_early_acquire"
)


@helion.kernel(backend="cute", static_shapes=True)
def _causal_attention_output(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * math.log2(math.e)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.where(
                tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                qk,
                float("-inf"),
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def _dense_attention_output(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * math.log2(math.e)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def _pointwise_attention_output(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    is_causal: hl.constexpr,
    output_epilogue: hl.constexpr,
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * math.log2(math.e)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            if is_causal:
                qk = torch.where(
                    tile_m.index[None, :, None] >= tile_n.index[None, None, :],
                    qk,
                    float("-inf"),
                )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        result = acc / l_i[:, :, None]
        if output_epilogue == "relu":
            result = torch.relu(result)
        elif output_epilogue == "relu_after_bf16":
            result = torch.relu(result.to(out.dtype)).to(torch.float32)
        elif output_epilogue == "abs":
            result = torch.abs(result)
        if output_epilogue == "relu_to_fp16":
            out[tile_b, tile_m, :] = torch.relu(result).to(torch.float16)
        else:
            out[tile_b, tile_m, :] = result.to(out.dtype)
    return out.view(q_in.size())


# The polynomial exp2 packets are approximations and reachable only under the
# ``fast_math`` setting; these variants of the kernels above opt in.
_causal_attention_output_fast_math = helion.kernel(
    _causal_attention_output.fn, backend="cute", static_shapes=True, fast_math=True
)
_dense_attention_output_fast_math = helion.kernel(
    _dense_attention_output.fn, backend="cute", static_shapes=True, fast_math=True
)


def _manual_config(
    packet: str = _DEG2_PACKET, **overrides: object
) -> dict[str, object]:
    config: dict[str, object] = {
        cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
        cute_flash.FLASH_EXP2_PACKET_KEY: packet,
        cute_flash.FLASH_DISC_PIPE_KEY: 3,
        cute_flash.FLASH_P_STORE_REP_KEY: 16,
        cute_flash.FLASH_S_LOAD_REP_KEY: 32,
    }
    config.update(overrides)
    return config


def _causal_hd128_resident_seed(num_kv: int) -> helion.Config:
    return next(
        seed
        for seed in cute_flash.flash_attention_seed_configs(
            128,
            num_kv,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY)
        == _CAUSAL_HD128_RESIDENT_PACKET
    )


def _emit_causal_hd128_resident(
    *, num_kv: int = 1024, sequence_extent: int = 131_072
) -> ast.Module:
    seed = _causal_hd128_resident_seed(num_kv)
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            128,
            num_kv,
            seed.config,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=128,
        num_kv=num_kv,
        sequence_extent=sequence_extent,
        num_bh=1,
        total_tiles=sequence_extent // 256,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.BFloat16",
        score_plan=causal_score_plan(128),
    )
    return ast.Module(body=body, type_ignores=[])


def _emit_output_epilogue_route_source(route: str, output_epilogue: str | None) -> str:
    config_values: dict[str, object]
    env: dict[str, str] = {}
    num_kv = 8
    sequence_extent = 1024
    total_tiles = 4
    if route == "ws_legacy":
        config_values = {
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: "ws_overlap",
            cute_flash.FLASH_S_STAGE_KEY: 1,
        }
    elif route.startswith("ws_two_warpgroup"):
        config_values = {
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: "ws_overlap",
            cute_flash.FLASH_S_STAGE_KEY: 2,
            cute_flash.FLASH_EPI_STG_KEY: not route.endswith("_direct"),
        }
    else:
        use_2cta = "2cta" in route
        if use_2cta:
            num_kv = 256
            sequence_extent = 32_768
            total_tiles = 4_096
        if "unscoped_handoff" in route:
            env["HELION_CUTE_FLASH_SCOPED_CORR_EPI"] = "0"
        elif "scoped_handoff" in route:
            env["HELION_CUTE_FLASH_SPLIT_CORR_EPILOGUE_HANDOFF"] = "0"
        config_values = {
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: ("fa4_2cta" if use_2cta else "fa4"),
            cute_flash.FLASH_EPI_TMA_KEY: "tma" in route,
            cute_flash.FLASH_EPI_STG_KEY: "stg" in route,
        }
    with patch.dict(os.environ, env, clear=True):
        config = cute_flash.resolve_flash_config(
            64,
            num_kv,
            config_values,
            dtype=torch.bfloat16,
            standard_dense_output=True,
        )
        common: dict[str, object] = {
            "head_dim": 64,
            "num_kv": num_kv,
            "cfg": config,
            "has_lse": False,
            "io_dtype": "cutlass.BFloat16",
            "score_plan": dense_score_plan(64),
        }
        if output_epilogue is not None:
            common["output_epilogue"] = output_epilogue
        if route == "ws_legacy":
            body = cute_flash.emit_flash_device_body(
                cast("DeviceFunction", None),
                **common,
            )
        elif route.startswith("ws_two_warpgroup"):
            body = cute_flash.emit_flash_ws_device_body(
                cast("DeviceFunction", None),
                **common,
            )
        else:
            body = cute_flash.emit_flash_fa4_device_body(
                cast("DeviceFunction", None),
                sequence_extent=sequence_extent,
                num_bh=64 if use_2cta else 1,
                total_tiles=total_tiles,
                **common,
            )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize("is_causal", (False, True))
@pytest.mark.parametrize(
    ("output_epilogue", "expected_flash"),
    (
        ("identity", True),
        ("relu", True),
        # Row-local programs (casts, abs) lower through the fused row epilogue.
        ("relu_to_fp16", True),
        ("relu_after_bf16", True),
        ("abs", True),
    ),
)
def test_bfloat16_output_epilogue_flash_matcher(
    is_causal: bool,
    output_epilogue: str,
    expected_flash: bool,
) -> None:
    args = tuple(
        torch.empty(
            8,
            32,
            262_144,
            64,
            dtype=torch.bfloat16,
            device="meta",  # @ignore-device-lint
        )
        for _ in range(3)
    )
    bound = _pointwise_attention_output.bind(
        (*args, hl.constexpr(is_causal), hl.constexpr(output_epilogue))
    )
    spec = bound.config_spec

    assert spec.cute_flash_search_enabled is expected_flash
    if not expected_flash:
        return
    assert spec._cute_flash_standard_causal_output is is_causal
    assert spec._cute_flash_standard_dense_output is not is_causal
    assert spec._cute_flash_output_requires_tma
    seeds = [*spec.compiler_seed_configs, *spec.autotune_seed_configs()]
    assert seeds
    for seed in seeds:
        resolved = _resolve_cute_flash_config(spec, seed.config)
        assert resolved.epi_tma
        assert not resolved.epi_stg


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_relu_output_epilogue_is_bfloat16_only() -> None:
    args = tuple(
        torch.empty(
            1,
            1,
            1024,
            64,
            dtype=torch.float16,
            device="meta",  # @ignore-device-lint
        )
        for _ in range(3)
    )
    bound = _pointwise_attention_output.bind(
        (*args, hl.constexpr(False), hl.constexpr("relu"))
    )
    assert not bound.config_spec.cute_flash_search_enabled


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize("auxiliary", ("lse", "tensor_bias"))
def test_relu_output_epilogue_rejects_auxiliary_attention(auxiliary: str) -> None:
    from test.test_cute_backend import cute_biased_attention
    from test.test_cute_backend import cute_dense_attention_with_lse

    sequence_length = 1024
    target = torch.empty(
        1,
        1,
        sequence_length,
        64,
        dtype=torch.bfloat16,
        device="meta",  # @ignore-device-lint
    )
    if auxiliary == "lse":
        fixture = cute_dense_attention_with_lse
        args = (target, target, target)
    else:
        fixture = cute_biased_attention
        bias = torch.empty(
            1,
            1,
            sequence_length,
            sequence_length,
            dtype=torch.bfloat16,
            device="meta",  # @ignore-device-lint
        )
        args = (target, target, target, bias)

    # Each clone has an independent bind cache. Patching the recognized output
    # epilogue therefore tests the policy on the exact same valid auxiliary graph.
    identity_fixture = helion.kernel(backend="cute", static_shapes=True)(fixture.fn)
    relu_fixture = helion.kernel(backend="cute", static_shapes=True)(fixture.fn)
    assert identity_fixture.bind(args).config_spec.cute_flash_search_enabled
    with patch.object(
        cute_flash,
        "_flash_store_value_output_epilogue",
        return_value="relu",
    ):
        assert not relu_fixture.bind(args).config_spec.cute_flash_search_enabled


@pytest.mark.parametrize(
    ("route", "staged_helper"),
    (
        ("ws_legacy", None),
        # The two-warpgroup ws_overlap body stages O through smem by default
        # (coalesced drain); ``cute_flash_epi_stg=False`` keeps the direct
        # per-thread store.
        ("ws_two_warpgroup", "fa4_correction_epilogue_to_smem_scoped"),
        ("ws_two_warpgroup_direct", None),
        ("fa4_direct", None),
        ("fa4_tma", "fa4_correction_epilogue_to_smem_scoped"),
        ("fa4_stg", "fa4_correction_epilogue_to_smem_scoped"),
        (
            "fa4_tma_scoped_handoff",
            "fa4_correction_epilogue_handoff_to_smem_scoped",
        ),
        ("fa4_tma_unscoped_handoff", "fa4_correction_epilogue_handoff_to_smem"),
        ("fa4_tma_2cta", "fa4_correction_epilogue_to_smem_scoped"),
        (
            "fa4_tma_2cta_scoped_handoff",
            "fa4_correction_epilogue_handoff_to_smem_scoped",
        ),
    ),
)
def test_relu_output_epilogue_is_emitted_for_every_store_route(
    route: str, staged_helper: str | None
) -> None:
    default = _emit_output_epilogue_route_source(route, None)
    identity = _emit_output_epilogue_route_source(route, "identity")
    relu = _emit_output_epilogue_route_source(route, "relu")

    assert identity == default
    assert "relu_fragment_inplace" not in identity
    assert "relu_output=True" not in identity
    if staged_helper is not None:
        assert f"_helion_flash_rt.{staged_helper}(" in identity
        assert f"_helion_flash_rt.{staged_helper}(" in relu
        assert "relu_output=True" in relu
        # The pair's 256-row accumulator is the same helper's keyword.
        two_cta = re.compile(
            rf"{staged_helper}\((?:[^()]|\([^()]*\))*use_2cta_instrs=True\)"
        )
        assert (two_cta.search(relu) is not None) == ("2cta" in route)
    else:
        assert "_helion_flash_rt.relu_fragment_inplace(flash_reg" in relu


def test_flash_relu_fragment_matches_nan_and_signed_zero_semantics() -> None:
    source = inspect.getsource(_flash_runtime.relu_fragment_inplace)
    assert "value != value" in source
    assert "cute.where(value > 0.0, value, 0.0)" in source
    assert "fmax" not in source


@pytest.mark.parametrize(
    ("is_causal", "sequence_length", "pipeline_family", "epi_tma"),
    (
        (True, 8192, "fa4", False),
        (True, 8192, "fa4", True),
        (False, 32_768, "fa4_2cta", True),
    ),
)
def test_bfloat16_relu_output_epilogue_runtime_routes(
    is_causal: bool,
    sequence_length: int,
    pipeline_family: str,
    epi_tma: bool,
) -> None:
    torch.manual_seed(109)
    q = torch.randn(1, 1, sequence_length, 64, dtype=torch.bfloat16, device=DEVICE)
    k = torch.randn_like(q)
    v = torch.full_like(q, -1.0)
    v[..., 0] = float("nan")
    config = {
        "block_sizes": [1, 128, 128],
        cute_flash.FLASH_PIPELINE_FAMILY_KEY: pipeline_family,
        cute_flash.FLASH_PERSISTENT_KEY: False,
        cute_flash.FLASH_EPI_TMA_KEY: epi_tma,
        cute_flash.FLASH_EPI_STG_KEY: False,
    }

    code, out = code_and_output(
        _pointwise_attention_output,
        (q, k, v, hl.constexpr(is_causal), hl.constexpr("relu")),
        **config,
    )
    expected = torch.relu(
        torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=is_causal,
        )
    )

    assert "relu_fragment_inplace" in code or "relu_output=True" in code
    assert torch.isnan(out[..., 0]).all()
    assert not torch.signbit(out[..., 1:]).any()
    torch.testing.assert_close(
        out,
        expected,
        atol=0.05,
        rtol=0.02,
        equal_nan=True,
    )


def _hybrid_runtime_config() -> dict[str, object]:
    return {
        "block_sizes": [1, 128, 128],
        "cute_flash_pipeline_family": "fa4",
        "cute_flash_s_stage": 2,
        "cute_flash_kv_stage": 2,
        "cute_flash_persistent": False,
        "cute_flash_e2e_schedule": "16/8",
        "cute_flash_masked_e2e_schedule": "16/8",
        "cute_flash_e2e_offset": 0,
        "cute_flash_e2e_offset0": 10,
        "cute_flash_disc_pipe": 3,
        "cute_flash_exp2_packet": _HYBRID_PACKET,
        "cute_flash_wait_hint": 10_000_000,
        "cute_flash_p_store_rep": 16,
        "cute_flash_s_load_rep": 32,
        "cute_flash_epi_tma": False,
        "cute_flash_epi_stg": False,
        "cute_flash_role_map": "helion",
        "cute_flash_rescale_chunk_cols": 16,
        "cute_flash_causal_loop_split": True,
        "cute_flash_causal_lpt_swizzle": 0,
        "cute_flash_causal_kv_order": "descending",
        "cute_flash_softmax_regs": 184,
    }


def _policy_template_seed(
    num_kv: int,
    *,
    is_causal: bool,
    capability: tuple[int, int],
    fast_math: bool = False,
) -> helion.Config:
    """Select the policy being tested from the complete compiler template union.

    Source and native correctness tests cover each existing lowering/resource
    template explicitly. Public seed order no longer selects a historical
    sequence-length winner.
    """
    seeds = cute_flash.flash_attention_seed_configs(
        64,
        num_kv,
        dtype=torch.float16,
        is_causal=is_causal,
        standard_dense_output=not is_causal,
        standard_causal_output=is_causal,
        target_device_capability=capability,
        fast_math=fast_math,
    )
    tuning = cute_flash.get_flash_target_policy(capability).tuning
    if is_causal:
        causal_policy = tuning.causal_policy(num_kv)
        expected = causal_policy.knob_values() if causal_policy is not None else None
    else:
        dense_policy = tuning.dense_policy(num_kv)
        expected = dense_policy.knob_values() if dense_policy is not None else None
    if expected is None:
        # Keep generic-lowering fixtures independent of target seed ordering.
        return helion.Config.from_dict(
            {
                "block_sizes": [1, 128, 128],
                **cute_flash._flash_seed_values(
                    64,
                    num_kv,
                    num_bh=None,
                    tensor_4d_heads=None,
                    dtype=torch.float16,
                    is_causal=is_causal,
                    has_kv_tile_pruning=False,
                    requires_ws_overlap=False,
                    small_biased_candidate=False,
                    standard_dense_output=not is_causal,
                    standard_causal_output=is_causal,
                    supports_tensor_4d_tma=True,
                ),
            }
        )
    if not fast_math:
        # Without fast_math a table written against a polynomial packet is
        # seeded on the exact default packet, and the knobs that packet
        # implied (its cadence offsets, the masked cadence) take the
        # resolver's values: match the table's structure modulo those keys.
        expected = {
            key: value
            for key, value in expected.items()
            if key
            not in (
                cute_flash.FLASH_EXP2_PACKET_KEY,
                cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY,
                cute_flash.FLASH_E2E_OFFSET_KEY,
                cute_flash.FLASH_E2E_OFFSET0_KEY,
            )
        }
    return next(
        seed
        for seed in seeds
        if all(seed.config.get(key) == value for key, value in expected.items())
    )


def _emit_causal_resident_native_source(
    *,
    capability: tuple[int, int] = (10, 3),
    seed_capability: tuple[int, int] | None = None,
    has_lse: bool = False,
    score_plan: AttentionScorePlan | None = None,
    num_kv: int = 512,
    config_overrides: dict[str, object] | None = None,
) -> str:
    if score_plan is None:
        score_plan = causal_score_plan(64)
    if seed_capability is None:
        seed_capability = capability
    with patch.dict(os.environ, {}, clear=True):
        # The causal target seeds are written against the degree-2 packet,
        # which only the fast_math surface offers.
        seed = _policy_template_seed(
            num_kv, is_causal=True, capability=seed_capability, fast_math=True
        )
        assert seed is not None
        manual_overrides = dict(seed.config)
        if config_overrides is not None:
            manual_overrides.update(config_overrides)
        # The resolver sees the render's target (as the bind path's does):
        # the dead-tile skip is pinned off on the resident-native route.
        config = cute_flash.resolve_flash_config(
            64,
            num_kv,
            manual_overrides,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=capability,
            tmem_rowmax_compatible=cute_flash.flash_tmem_rowmax_score_plan_supported(
                score_plan
            ),
            fast_math=True,
        )
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=num_kv,
        sequence_extent=num_kv * 128,
        num_bh=1,
        total_tiles=num_kv // 2,
        cfg=config,
        has_lse=has_lse,
        io_dtype="cutlass.Float16",
        score_plan=score_plan,
        target_device_capability=capability,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _packed_exp2_policy(num_kv: int) -> object:
    """A dense tuning policy that selects the packed f16x2 exp2 lowering.

    No shipped sm_103 seed uses this lowering any more -- the resident value
    graph measured faster at every promoted KV size -- so the tests that cover
    the packed rewrite build the policy themselves rather than depending on a
    seed that could change again.
    """
    base = get_flash_target_policy((10, 3))
    packed = FlashDenseTuningPolicy(
        num_kv=num_kv,
        exp2_packet="deg1_16x8",
        e2e_schedule="16/8",
        e2e_offset=0,
        e2e_offset0=10,
        stat_transport="single_final",
        packed_exp2_mode=FlashPackedExp2Mode.ALL_XU,
        probability_log2_shift=7,
        corr_regs=80,
        other_regs=32,
        epi_tma=True,
        kv_order="descending",
        precompute_qk_desc=True,
        rescale_chunk_cols=8,
        first_load_order=4,
        corr_tile_size=8,
        role_map="helion",
        softmax_regs=192,
        split_p_arrive=True,
        softmax_disc=False,
        disc_pipe_depth=1,
        sp_row_sum="whole",
    )
    tuning = dataclasses.replace(base.tuning, dense_policies=(packed,))
    return dataclasses.replace(base, tuning=tuning)


def _emit_dense_resident_value_graph_source(
    *,
    capability: tuple[int, int] = (10, 3),
    seed_capability: tuple[int, int] | None = None,
    has_lse: bool = False,
    score_plan: AttentionScorePlan | None = None,
    num_kv: int = 256,
    config_overrides: dict[str, object] | None = None,
    policy_override: object | None = None,
) -> str:
    if score_plan is None:
        score_plan = dense_score_plan(64)
    if seed_capability is None:
        seed_capability = capability
    if policy_override is not None:
        with patch.object(
            cute_flash, "get_flash_target_policy", return_value=policy_override
        ):
            return _emit_dense_resident_value_graph_source(
                capability=capability,
                seed_capability=seed_capability,
                has_lse=has_lse,
                score_plan=score_plan,
                num_kv=num_kv,
                config_overrides=config_overrides,
            )
    with patch.dict(os.environ, {}, clear=True):
        # The dense sm_103 table is written against the degree-1 packets,
        # which only the fast_math surface offers.
        seed = _policy_template_seed(
            num_kv, is_causal=False, capability=seed_capability, fast_math=True
        )
        assert seed is not None
        manual_overrides = dict(seed.config)
        if config_overrides is not None:
            manual_overrides.update(config_overrides)
        config = cute_flash.resolve_flash_config(
            64,
            num_kv,
            manual_overrides,
            dtype=torch.float16,
            is_causal=False,
            standard_dense_output=True,
            target_device_capability=capability,
            tmem_rowmax_compatible=cute_flash.flash_tmem_rowmax_score_plan_supported(
                score_plan
            ),
            fast_math=True,
        )
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=num_kv,
        sequence_extent=num_kv * 128,
        num_bh=64,
        total_tiles=num_kv * 16,
        cfg=config,
        has_lse=has_lse,
        io_dtype="cutlass.Float16",
        score_plan=score_plan,
        target_device_capability=capability,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _assert_source_markers_in_order(source: str, markers: tuple[str, ...]) -> None:
    offsets = [source.index(marker) for marker in markers]
    assert offsets == sorted(offsets)


def test_causal_split_softmax_segments_require_proof() -> None:
    with pytest.raises(AssertionError, match="requires a proven"):
        cute_flash._flash_causal_split_softmax_segments(
            "flash_bound",
            "1",
            split_range_proof=CausalRangeProof(False, "not proven"),
        )
    masked, unmasked = cute_flash._flash_causal_split_softmax_segments(
        "flash_bound",
        "1",
        split_range_proof=CausalRangeProof(True, "proven"),
    )
    assert masked.loop_bound == "flash_bound - flash_m_tile1"
    assert masked.kv_expr == ("flash_bound - cutlass.Int32(1) - flash_kv_mask_iter")
    assert masked.not_first_condition == "flash_kv_mask_iter != 0"
    assert not masked.continues_previous_segment
    assert unmasked.loop_bound == "flash_m_tile1"
    assert unmasked.kv_expr == (
        "flash_m_tile1 - cutlass.Int32(1) - flash_kv_unmask_iter"
    )
    assert unmasked.not_first_condition == ("flash_kv_unmask_iter >= cutlass.Int32(0)")
    assert unmasked.continues_previous_segment


def test_online_softmax_codegen_preserves_target_alpha_schedules() -> None:
    b200_source = _emit_causal_resident_native_source(
        capability=(10, 0),
        seed_capability=(10, 3),
        num_kv=512,
    )
    b200_masked_start = b200_source.index("for flash_kv_mask_iter")
    b200_unmasked_start = b200_source.index(
        "for flash_kv_unmask_iter", b200_masked_start
    )
    b200_masked = b200_source[b200_masked_start:b200_unmasked_start]
    b200_markers = (
        "mbar_spin_wait(flash_s_full_ptr + 0",
        "flash_s_full_phase ^= 1",
        "flash_scale_t[flash_s_corr_prod_index, 0, flash_local_tidx] = flash_alpha",
        "flash_minus_max_scale =",
        # The masked segment stores the masked scores back in PASS1 and runs
        # the plain PASS2 helper (``cute_flash_causal_mask_storeback``).
        "fa4_disc_exp_convert_store_pipe(",
        "flash_row_sum = flash_row_sum * flash_alpha + flash_p_sum",
    )
    _assert_source_markers_in_order(b200_masked, b200_markers)

    gb300_source = _emit_causal_resident_native_source(
        capability=(10, 3),
        num_kv=1024,
    )
    gb300_masked_start = gb300_source.index("for flash_kv_mask_iter")
    gb300_unmasked_start = gb300_source.index(
        "for flash_kv_unmask_iter", gb300_masked_start
    )
    gb300_masked = gb300_source[gb300_masked_start:gb300_unmasked_start]
    gb300_markers = (
        "mbar_spin_wait(flash_s_full_ptr + 0",
        "flash_s_full_phase ^= 1",
        "flash_minus_max_scale =",
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_alpha",
        "resident_softmax_value_graph",
        "flash_s_corr_prod_phase ^= 1",
    )
    _assert_source_markers_in_order(gb300_masked, gb300_markers)


def test_causal_split_equal_iteration_proof_is_explicit() -> None:
    failed = cute_flash._flash_fa4_causal_split_equal_iteration_proof(
        split_range_proof=CausalRangeProof(False, "range failed"),
        query_slots_per_cta=2,
    )
    wrong_slots = cute_flash._flash_fa4_causal_split_equal_iteration_proof(
        split_range_proof=CausalRangeProof(True, "range proven"),
        query_slots_per_cta=1,
    )
    proven = cute_flash._flash_fa4_causal_split_equal_iteration_proof(
        split_range_proof=CausalRangeProof(True, "range proven"),
        query_slots_per_cta=2,
    )

    assert failed == CausalRangeProof(False, "range failed")
    assert wrong_slots == CausalRangeProof(
        False, "FA4 resident path requires two query slots"
    )
    assert proven.proven


def test_registered_causal_shape_selects_requested_resident_lowering() -> None:
    target_policy = get_flash_target_policy((10, 3))
    extra_policy = FlashCausalTuningPolicy(
        num_kv=768,
        kv_stage=4,
        e2e_offset=2,
        e2e_offset0=3,
        softmax_lowering=FlashSoftmaxLowering.RESIDENT_VALUE_GRAPH,
        softmax_regs=184,
    )
    extended_tuning = dataclasses.replace(
        target_policy.tuning,
        causal_policies=(*target_policy.tuning.causal_policies, extra_policy),
    )
    base_fragments = cute_flash.flash_autotune_fragments(
        64,
        768,
        dtype=torch.float16,
        is_causal=True,
        standard_causal_output=True,
        fast_math=True,
    )
    with patch(
        "helion._compiler.cute.cute_flash.get_flash_target_policy",
        return_value=dataclasses.replace(target_policy, tuning=extended_tuning),
    ):
        target_fragments = cute_flash.flash_autotune_fragments(
            64,
            768,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=(10, 3),
            fast_math=True,
        )
        source = _emit_causal_resident_native_source(num_kv=768)

    base_kv_stage = cast("EnumFragment", base_fragments[cute_flash.FLASH_KV_STAGE_KEY])
    target_kv_stage = cast(
        "EnumFragment", target_fragments[cute_flash.FLASH_KV_STAGE_KEY]
    )
    assert extra_policy.kv_stage in base_kv_stage.choices
    assert target_kv_stage.fingerprint() == base_kv_stage.fingerprint()
    assert target_kv_stage.search_choices == base_kv_stage.search_choices
    assert "resident_softmax_value_graph" in source


def test_degree2_polynomial_relative_error_bound() -> None:
    x = torch.linspace(0.0, 1.0, 100_001, dtype=torch.float32)
    c0, c1, c2 = _flash_runtime._POLY_EX2_DEG2
    approximate = (torch.tensor(c2) * x + torch.tensor(c1)) * x + torch.tensor(c0)
    relative_error = (approximate / torch.exp2(x) - 1.0).abs()

    assert relative_error.max().item() < 0.00173


def test_legacy_degree1_packet_uses_degree2_evaluator() -> None:
    pair_result = object()
    with patch.object(
        _flash_runtime, "ex2_emulation_deg2_2", return_value=pair_result
    ) as pair_evaluator:
        assert _flash_runtime.ex2_emulation_deg1_2("x", "y") is pair_result
    pair_evaluator.assert_called_once_with("x", "y")

    batch_result = object()
    pairs = [("x0", "y0"), ("x1", "y1")]
    with patch.object(
        _flash_runtime, "ex2_emulation_deg2_batch", return_value=batch_result
    ) as batch_evaluator:
        assert _flash_runtime.ex2_emulation_deg1_batch(pairs) is batch_result
    batch_evaluator.assert_called_once_with(pairs)


def test_degree2_packet_codegen_route_is_exact_and_manual_only() -> None:
    assert cute_flash._flash_disc_exp2_codegen_params(_DEG2_PACKET, 8, 2) == (
        16,
        6,
        8,
        3,
        True,
        False,
    )
    assert cute_flash._flash_disc_exp2_codegen_params(_HYBRID_PACKET, 8, 2) == (
        16,
        8,
        8,
        4,
        True,
        True,
    )
    assert cute_flash._flash_disc_exp2_codegen_params(_DEG1_PACKET, 8, 2) == (
        16,
        8,
        8,
        4,
        False,
        True,
    )
    # The resident cadence siblings: the degree-2 route follows the residue
    # pairs, so the hardware-only cadence (residue zero) reports no route.
    for packet, e2e_res, emu_batch, degree2 in (
        (_CAUSAL_HD128_RESIDENT_PACKET, 6, 3, True),
        (_CAUSAL_HD128_RESIDENT_16X4_PACKET, 4, 2, True),
        (_CAUSAL_HD128_RESIDENT_16X2_PACKET, 2, 1, True),
        (_CAUSAL_HD128_RESIDENT_XU_PACKET, 0, 1, False),
    ):
        assert cute_flash._flash_disc_exp2_codegen_params(packet, 8, 2) == (
            16,
            e2e_res,
            8,
            emu_batch,
            degree2,
            False,
        )
    current_packets = {
        "1x1": (1, 1),
        "4x1": (4, 1),
        "4x2": (4, 2),
        "8x1": (8, 1),
        "8x2": (8, 2),
    }
    for packet, (pair_batch, emu_batch) in current_packets.items():
        assert cute_flash._flash_disc_exp2_codegen_params(packet, 13, 5) == (
            13,
            5,
            pair_batch,
            emu_batch,
            False,
            False,
        )


def test_hardware_resident_cadence_routes_every_pair_to_the_xu_pipe() -> None:
    """At residue zero ``_disc_chunk_exp`` never reaches a polynomial route, so
    the dropped ``degree2`` flag of the hardware-only sibling changes nothing."""
    packet_route = cute_flash._flash_disc_exp2_codegen_params(
        _CAUSAL_HD128_RESIDENT_XU_PACKET, 8, 2
    )
    assert (packet_route.e2e_freq, packet_route.e2e_res) == (16, 0)
    assert not packet_route.degree2

    def fma(values, scales, offsets):
        return (
            values[0] * scales[0] + offsets[0],
            values[1] * scales[1] + offsets[1],
        )

    def polynomial(*_args):
        raise AssertionError("a polynomial exp2 route executed at residue zero")

    exp2_inputs: list[float] = []

    def hardware_exp2(value):
        exp2_inputs.append(value)
        return value

    for degree2 in (False, True):
        for e2e_offset in range(16):
            fragment = [float(index) for index in range(32)]
            exp2_inputs.clear()
            with (
                patch.object(_flash_runtime.cute, "size", side_effect=len),
                patch.object(
                    _flash_runtime.cute.arch, "fma_packed_f32x2", side_effect=fma
                ),
                patch.object(
                    _flash_runtime.cute.arch, "exp2", side_effect=hardware_exp2
                ),
                patch.object(_flash_runtime, "ex2_emulation_2", polynomial),
                patch.object(_flash_runtime, "ex2_emulation_deg1_2", polynomial),
                patch.object(_flash_runtime, "ex2_emulation_deg2_2", polynomial),
                patch.object(_flash_runtime, "ex2_emulation_batch", polynomial),
                patch.object(_flash_runtime, "ex2_emulation_deg1_batch", polynomial),
                patch.object(_flash_runtime, "ex2_emulation_deg2_batch", polynomial),
                patch.object(_flash_runtime, "exp2_approx_f16x2_to_f32", polynomial),
            ):
                _flash_runtime._disc_chunk_exp(
                    fragment,
                    1.0,
                    0.0,
                    packet_route.e2e_freq,
                    packet_route.e2e_res,
                    e2e_offset,
                    False,
                    pair_batch=packet_route.pair_batch,
                    emu_batch=packet_route.emu_batch,
                    degree2=degree2,
                )
            assert exp2_inputs == [float(index) for index in range(32)]
            assert fragment == exp2_inputs


def test_degree2_packet_emits_exact_causal_pass2_arguments() -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(),
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=512,
        sequence_extent=65_536,
        num_bh=1,
        total_tiles=256,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.Float16",
        score_plan=causal_score_plan(64),
    )
    module = ast.Module(body=body, type_ignores=[])
    pass2_calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fa4_disc_exp_convert_store_pipe"
    ]
    assert len(pass2_calls) == 4
    # The masked segment re-applies the mask in PASS2 unless PASS1 stored the
    # masked scores back (``cute_flash_causal_mask_storeback``).
    assert sum(_causal_pass2(call) for call in pass2_calls) == (
        0 if config.causal_mask_storeback else 2
    )
    for call in pass2_calls:
        assert ast.literal_eval(call.args[8]) == 16
        assert ast.literal_eval(call.args[9]) == 6
        assert _pass2_keywords(call) == {
            "pair_batch": 8,
            "emu_batch": 3,
            "degree2": True,
        }

    unmasked_loops = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "flash_kv_unmask_iter"
    ]
    assert len(unmasked_loops) == 2
    for loop in unmasked_loops:
        assert isinstance(loop.iter, ast.Call)
        assert ast.unparse(loop.iter.func) == "cutlass.range"
        assert len(loop.iter.keywords) == 1
        assert loop.iter.keywords[0].arg == "unroll"
        assert ast.literal_eval(loop.iter.keywords[0].value) == 1
        assert not any(
            "flash_kv_unmask_iter" in ast.unparse(node.test)
            for node in ast.walk(loop)
            if isinstance(node, ast.If)
        )
        assert any(
            isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Name)
            and statement.value.id == "flash_alpha"
            for statement in loop.body
        )
        assert any(
            isinstance(node, ast.If)
            and ast.unparse(node.test) == "flash_acc_log >= -8.0"
            for node in ast.walk(loop)
        )


@pytest.mark.parametrize(
    ("packet", "head_dim", "dtype", "is_causal", "depth", "required_helper", "masked"),
    (
        (
            _DEG2_PACKET,
            128,
            torch.bfloat16,
            False,
            1,
            "fa4_disc_exp_convert_store",
            False,
        ),
        (
            _DEG2_PACKET,
            128,
            torch.bfloat16,
            False,
            2,
            "fa4_disc_exp_convert_store_pipe",
            False,
        ),
        (
            _DEG2_PACKET,
            64,
            torch.float16,
            True,
            1,
            "fa4_disc_exp_convert_store_pipe",
            True,
        ),
        (
            _DEG2_PACKET,
            64,
            torch.float16,
            True,
            4,
            "fa4_disc_exp_convert_store_pipe",
            True,
        ),
        (
            _HYBRID_PACKET,
            64,
            torch.float16,
            True,
            1,
            "fa4_disc_exp_convert_store_pipe",
            True,
        ),
        (
            _HYBRID_PACKET,
            64,
            torch.bfloat16,
            True,
            2,
            "fa4_disc_exp_convert_store_pipe",
            True,
        ),
        (
            _CAUSAL_HD128_RESIDENT_PACKET,
            128,
            torch.bfloat16,
            True,
            1,
            "fa4_disc_exp_convert_store_resident3_013_prefetch2",
            True,
        ),
    ),
)
@pytest.mark.parametrize("storeback", (False, True))
def test_disc_degree_calls_match_runtime_signatures(
    packet: str,
    head_dim: int,
    dtype: torch.dtype,
    is_causal: bool,
    depth: int,
    required_helper: str,
    masked: bool,
    storeback: bool,
) -> None:
    # ``masked``: the body's masked segment runs the chunked helper under
    # ``causal=True``. With ``cute_flash_causal_mask_storeback`` PASS1 stores
    # the masked scores back and the masked PASS2 runs the plain pass; the
    # knob is inert off the plain causal fa4 disc body.
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            head_dim,
            512,
            _manual_config(
                packet,
                **{
                    cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4"
                    if is_causal
                    else "fa4_2cta",
                    cute_flash.FLASH_DISC_PIPE_KEY: depth,
                    cute_flash.FLASH_SOFTMAX_LOWERING_KEY: "standard",
                    cute_flash.FLASH_CAUSAL_MASK_STOREBACK_KEY: storeback,
                },
            ),
            dtype=dtype,
            is_causal=is_causal,
            standard_dense_output=not is_causal,
            standard_causal_output=is_causal,
            # The polynomial packets are offered under fast_math only.
            fast_math=True,
        )
    assert config.exp2_packet == packet
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=head_dim,
        num_kv=512,
        sequence_extent=65_536,
        num_bh=1,
        total_tiles=256,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.BFloat16" if dtype is torch.bfloat16 else "cutlass.Float16",
        score_plan=causal_score_plan(head_dim)
        if is_causal
        else dense_score_plan(head_dim),
    )
    calls = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr.startswith("fa4_disc_exp_convert_store")
    ]
    assert required_helper in {call.func.attr for call in calls}
    assert any(_causal_pass2(call) for call in calls) == (masked and not storeback)
    degree_keywords = set()
    for call in calls:
        keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        degree_keywords.update(key for key in keywords if key.startswith("degree"))
        inspect.signature(getattr(_flash_runtime, call.func.attr)).bind(
            *([None] * len(call.args)), **keywords
        )
    assert "degree2" in degree_keywords
    assert ("degree1" in degree_keywords) == (packet == _HYBRID_PACKET)


@pytest.mark.cpu_only
@pytest.mark.parametrize("centre_first", (None, True))
@pytest.mark.parametrize("degree2", (None, False, True))
def test_serial_disc_forwards_degree2_to_chunk_math(
    degree2: bool | None, centre_first: bool | None
) -> None:
    """The packet hands its chunk math the polynomial degree and how the
    exponent is centred (``centre_first``), each off unless asked for."""
    controls = {
        name: value
        for name, value in (("degree2", degree2), ("centre_first", centre_first))
        if value is not None
    }
    first_arrival, final_arrival = object(), object()
    with (
        patch.object(_flash_runtime.cutlass, "Float32", side_effect=float),
        patch.object(_flash_runtime.cutlass, "const_expr", side_effect=lambda x: x),
        patch.object(_flash_runtime.cute, "make_rmem_tensor"),
        patch.object(_flash_runtime.cute, "copy"),
        patch.object(_flash_runtime.cute.arch, "fence_view_async_tmem_store"),
        patch.object(_flash_runtime, "tcgen05_fence_before_thread_sync"),
        patch.object(_flash_runtime, "_disc_chunk_exp") as chunk_exp,
        patch.object(_flash_runtime, "_disc_chunk_convert_store"),
        patch.object(_flash_runtime, "_disc_chunk_rowsum", return_value=1.0),
        patch.object(_flash_runtime, "mbarrier_arrive") as arrive,
    ):
        total = _flash_runtime.fa4_disc_exp_convert_store(
            None,
            MagicMock(),
            MagicMock(),
            None,
            MagicMock(),
            MagicMock(),
            1.0,
            0.0,
            16,
            6,
            0,
            first_arrival,
            final_arrival,
            3,
            4,
            pair_batch=8,
            emu_batch=3,
            **controls,
        )
    assert total == 4.0
    assert [call.args[6] for call in chunk_exp.call_args_list] == [
        False,
        False,
        False,
        True,
    ]
    for call in chunk_exp.call_args_list:
        assert call.args[7:9] == (8, 3)
        assert call.kwargs == {
            "degree2": bool(degree2),
            "centre_first": bool(centre_first),
        }
    assert [call.args[0] for call in arrive.call_args_list] == [
        first_arrival,
        final_arrival,
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("pair_batch", (1, 4))
def test_chunk_math_centres_before_it_scales_when_asked(pair_batch: int) -> None:
    """``centre_first``: the exp2 argument is ``(score + minus_max) * scale``
    (the unscaled negative row max, a packed add and a packed multiply),
    which is exactly 0 for the row's largest score at any magnitude; the
    default folds a scaled max into one FMA, whose rounding leaves that
    score off 0 (here at -128, where exp2 flushes to 0)."""
    scale = math.log2(math.e) / 8
    largest = -3.0 * 2.0**33
    fragment_scores = [largest] * 16 + [largest - 2.0**10 * i for i in range(16)]

    def f32(value: float) -> float:
        return float(torch.tensor(value, dtype=torch.float32))

    def packed(op):
        def apply(a, b, rnd="rn"):
            return f32(op(a[0], b[0])), f32(op(a[1], b[1]))

        return apply

    def fma(values, scales, offsets):
        return tuple(
            float(
                torch.tensor(value, dtype=torch.float64)
                .mul(scale_)
                .add(offset)
                .to(torch.float32)
            )
            for value, scale_, offset in zip(values, scales, offsets, strict=True)
        )

    def run(centre_first: bool, minus_max: float) -> list[float]:
        fragment = list(fragment_scores)
        with (
            patch.object(_flash_runtime.cute, "size", side_effect=len),
            patch.object(_flash_runtime.cute.arch, "fma_packed_f32x2", side_effect=fma),
            patch.object(
                _flash_runtime.cute.arch,
                "add_packed_f32x2",
                side_effect=packed(operator.add),
            ),
            patch.object(
                _flash_runtime.cute.arch,
                "mul_packed_f32x2",
                side_effect=packed(operator.mul),
            ),
            patch.object(_flash_runtime.cute.arch, "exp2", side_effect=lambda x: x),
        ):
            _flash_runtime._disc_chunk_exp(
                fragment,
                f32(scale),
                minus_max,
                16,
                0,
                0,
                False,
                pair_batch=pair_batch,
                centre_first=centre_first,
            )
            if pair_batch == 1:
                split = list(fragment_scores)
                _flash_runtime.exp2_split_inplace(
                    split, f32(scale), minus_max, 16, 0, centre_first=centre_first
                )
                assert split == fragment
        return fragment

    centred = run(True, -largest)
    assert centred[:16] == [0.0] * 16
    assert centred[16:] == [
        f32(f32(score - largest) * f32(scale)) for score in fragment_scores[16:]
    ]
    folded = run(False, f32(-largest * f32(scale)))
    assert folded[0] == -128.0


def test_sm103_packed_f16x2_rewrite_follows_the_schedule_not_the_seed() -> None:
    """The packed rewrite tracks the schedule's preconditions, not a seed match.

    It survives a config that walks off the promoted seed in a field the
    lowering does not depend on, and it turns off when the config breaks a
    field it does depend on. A KV size the policy does not name still gets the
    standard body, because the lowering choice itself is still policy-owned.
    """
    packed_policy = _packed_exp2_policy(2048)
    promoted_source = _emit_dense_resident_value_graph_source(
        num_kv=2048, policy_override=packed_policy
    )
    off_seed_source = _emit_dense_resident_value_graph_source(
        num_kv=2048,
        config_overrides={cute_flash.FLASH_E2E_OFFSET0_KEY: 9},
        policy_override=packed_policy,
    )
    broken_precondition_source = _emit_dense_resident_value_graph_source(
        num_kv=2048,
        config_overrides={cute_flash.FLASH_SP_ROW_SUM_KEY: "fragment"},
        policy_override=packed_policy,
    )
    unseeded_source = _emit_dense_resident_value_graph_source(
        num_kv=384,
        config_overrides={
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta",
            cute_flash.FLASH_PERSISTENT_KEY: False,
            cute_flash.FLASH_EXP2_PACKET_KEY: _DEG1_SHORT_PACKET,
            cute_flash.FLASH_Q_TILE_COUNT_KEY: 2,
        },
    )

    assert "f16x2_xu=True" in promoted_source
    assert "f16x2_xu=True" in off_seed_source
    assert "f16x2_xu=True" not in broken_precondition_source
    assert "f16x2_xu=True" not in unseeded_source


def test_sm103_scaled_all_xu_probability_shift_fits_the_rescale_threshold() -> None:
    """The stored probability shift shrinks to fit fp16 instead of bailing out.

    A pinned probability reaches ``2**(shift + rescale_threshold)``, so the
    policy's shift of 7 only fits up to a threshold of 8. Raising the threshold
    lowers the shift and keeps the packed body; it must not silently drop back
    to the standard body, which costs ~14% on GB300.
    """
    packed_policy = _packed_exp2_policy(2048)
    all_xu_source = _emit_dense_resident_value_graph_source(
        num_kv=2048, policy_override=packed_policy
    )
    raised_source = _emit_dense_resident_value_graph_source(
        num_kv=2048,
        config_overrides={cute_flash.FLASH_RESCALE_THRESHOLD_KEY: 12.0},
        policy_override=packed_policy,
    )
    all_xu_module = ast.parse(all_xu_source)
    raised_module = ast.parse(raised_source)

    def _pass2_calls(module: ast.Module) -> list[ast.Call]:
        return [
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fa4_sp_exp_convert_store"
            and _keyword(node, "whole_row_sum")
        ]

    all_xu_calls = _pass2_calls(all_xu_module)
    raised_calls = _pass2_calls(raised_module)
    assert len(all_xu_calls) == len(raised_calls) == 2
    for call in all_xu_calls + raised_calls:
        assert [ast.literal_eval(call.args[index]) for index in (6, 7, 8)] == [
            16,
            0,
            0,
        ]
        assert any(
            keyword.arg == "f16x2_xu" and ast.literal_eval(keyword.value)
            for keyword in call.keywords
        )
    assert (
        "cutlass.Float32(7.0) - flash_row_max_safe * _flash_scale_log2" in all_xu_source
    )
    # 3 + 12 == 15 < log2(65504); 7 + 12 would not fit.
    assert (
        "cutlass.Float32(3.0) - flash_row_max_safe * _flash_scale_log2" in raised_source
    )
    assert cute_flash._flash_fitted_probability_log2_shift(7, 12.0) == 3
    assert cute_flash._flash_fitted_probability_log2_shift(7, 8.0) == 7
    assert cute_flash._flash_fitted_probability_log2_shift(7, 0.0) == 7
    assert cute_flash._flash_fitted_probability_log2_shift(7, 16.0) == 0


def test_dense_target_seed_match_ignores_conflicting_environment() -> None:
    with patch.dict(os.environ, {}, clear=True):
        dense_seed = cute_flash.flash_attention_seed_config(
            64,
            256,
            standard_dense_output=True,
            target_device_capability=(10, 3),
        )
    assert dense_seed is not None
    with patch.dict(os.environ, {"HELION_CUTE_FLASH_WAIT_HINT": "0"}, clear=True):
        dense_cfg = cute_flash.resolve_flash_config(
            64,
            256,
            dense_seed.config,
            standard_dense_output=True,
        )
        policy = get_flash_target_policy((10, 3)).tuning.dense_policy(256)
        assert dense_cfg.wait_hint == 10000000
        assert cute_flash._flash_dense_lowering_schedule_supported(dense_cfg, policy)


def test_dense_resident_value_graph_codegen_and_barrier_protocol() -> None:
    source = _emit_dense_resident_value_graph_source()
    module = ast.parse(source)
    value_graph_calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "resident_softmax_value_graph"
    ]

    # One call per softmax stage, doubled because the promoted KV tile width
    # does not divide this sequence and the trailing partial tile is peeled
    # into its own masked segment. Every copy must use the same handshake.
    assert "flash_kv_tail_iter" in source
    assert len(value_graph_calls) == 4
    parameter_names = tuple(
        inspect.signature(_flash_runtime.resident_softmax_value_graph).parameters
    )
    for call in value_graph_calls:
        arguments = dict(zip(parameter_names, call.args, strict=False))
        assert ast.unparse(arguments["stats_empty_ptr_stage"]).endswith(
            "_corr_empty_ptr + 0"
        )
        assert ast.unparse(arguments["stats_empty_phase"]) == "flash_s_corr_prod_phase"
        assert ast.unparse(arguments["row_sum_init"]) == "flash_row_sum * flash_alpha"
        assert {
            keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords
        } == {
            "pfor_peer_cta_rank": "cutlass.Int32(0)",
            "pfor_self_cta_rank": "None",
        }

    assert "whole_row_sum=True" not in source
    assert "f16x2_xu=True" not in source
    assert "cutlass.Float32(7.0) - flash_row_max_safe * _flash_scale_log2" in source
    assert source.count("flash_s_corr_prod_phase = cutlass.Int32(1)") == 2

    stage0_start = source.index("flash_s_corr_prod_phase = cutlass.Int32(1)")
    stage1_start = source.index(
        "flash_s_corr_prod_phase = cutlass.Int32(1)", stage0_start + 1
    )
    softmax0 = source[stage0_start:stage1_start]
    empty_wait = (
        "_helion_flash_rt.mbar_spin_wait(flash_s0_corr_empty_ptr + 0, "
        "flash_s_corr_prod_phase, 10000000)"
    )
    # One acquire at role entry plus one per KV-loop body. The trailing partial
    # tile is peeled into its own loop here, so there are two bodies.
    assert softmax0.count(empty_wait) == 2
    assert softmax0.count("flash_s_corr_prod_phase ^= 1") == 3
    entry_wait = softmax0.index(empty_wait)
    alpha_store = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_alpha"
    )
    value_graph = softmax0.index("resident_softmax_value_graph", alpha_store)
    phase_advance = softmax0.index("flash_s_corr_prod_phase ^= 1", value_graph)
    rowsum_store = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_row_sum",
        phase_advance,
    )
    tail_wait = softmax0.index(empty_wait, rowsum_store)
    assert (
        entry_wait
        < alpha_store
        < value_graph
        < phase_advance
        < rowsum_store
        < tail_wait
    )
    assert "flash_row_sum = flash_row_sum * flash_alpha + flash_p_sum" not in softmax0

    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    steady_loop = correction.index("for flash_kv")
    alpha0 = correction.index("flash_a0 =", steady_loop)
    pfor0 = correction.index("flash_pfor_ptr + 0", alpha0)
    release1 = correction.index(
        "cute.arch.mbarrier_arrive(flash_s1_corr_empty_ptr + 0)", pfor0
    )
    alpha1 = correction.index("flash_a1 =", release1)
    pfor1 = correction.index("flash_pfor_ptr + 1", alpha1)
    release0 = correction.index(
        "cute.arch.mbarrier_arrive(flash_s0_corr_empty_ptr + 0)", pfor1
    )
    assert alpha0 < pfor0 < release1 < alpha1 < pfor1 < release0


@pytest.mark.parametrize(
    ("capability", "num_kv"),
    tuple(
        (capability, shape_policy.num_kv)
        for capability, target_policy in registered_flash_target_policies()
        for tuning in target_policy.tunings
        if tuning.workload.head_dim == 64 and tuning.workload.dtype.value == "float16"
        for shape_policy in tuning.dense_policies
        if shape_policy.softmax_lowering is FlashSoftmaxLowering.RESIDENT_VALUE_GRAPH
    ),
)
def test_dense_resident_value_graph_selects_registered_shapes(
    capability: tuple[int, int], num_kv: int
) -> None:
    source = _emit_dense_resident_value_graph_source(
        capability=capability,
        num_kv=num_kv,
    )

    assert "resident_softmax_value_graph" in source


def test_dense_resident_value_graph_stores_the_lse_row() -> None:
    """The explicit resident lowering on the dense LSE surface: the value
    graph helper runs the softmax and the LSE row (``m * scale + log2(l)``)
    is stored from the final statistics right after each stage's row-sum
    publish, exactly where the standard lowering stores it.  The body is the
    surface's own two-tile fa4 seed, so the render is the one the autotuner
    would reach."""
    facts: dict[str, object] = {
        "dtype": torch.bfloat16,
        "num_bh": 32,
        "is_causal": False,
        "standard_dense_output": False,
        "dense_lse_output": True,
        "target_device_capability": (10, 0),
    }
    with patch.dict(os.environ, {}, clear=True):
        seeds = cute_flash.flash_attention_seed_configs(
            128,
            16,
            num_sm=148,
            block_size_targets=(1, 128, 128),
            **facts,  # pyrefly: ignore[bad-argument-type]
        )
        seed = next(
            seed
            for seed in seeds
            if seed.config.get(cute_flash.FLASH_SOFTMAX_LOWERING_KEY)
            == "resident_value_graph"
        )
        config = cute_flash.resolve_flash_config(
            128,
            16,
            {key: value for key, value in seed.config.items() if key != "block_sizes"},
            **facts,  # pyrefly: ignore[bad-argument-type]
        )
    assert config.softmax_lowering == "resident_value_graph"
    assert config.q_tile_count == 2
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=128,
        num_kv=16,
        sequence_extent=2048,
        num_bh=32,
        total_tiles=16 * 32,
        cfg=config,
        has_lse=True,
        io_dtype="cutlass.BFloat16",
        score_plan=dense_score_plan(128),
        target_device_capability=(10, 0),
    )
    source = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert source.count("_helion_flash_rt.resident_softmax_value_graph(") == 2
    assert "fa4_sp_exp_convert_store" not in source
    lse_stores = [
        line.strip() for line in source.splitlines() if "_flash_mLSE[" in line
    ]
    lse_value = "flash_row_max * _flash_scale_log2 + cute.math.log2(flash_row_sum)"
    assert lse_stores == [
        f"_flash_mLSE[flash_m_tile{stage} * 128 + flash_local_tidx, flash_bh] = {lse_value}"
        for stage in ("0", "1")
    ]
    lines = source.splitlines()
    for index, line in enumerate(lines):
        if "_flash_mLSE[" not in line:
            continue
        # The store follows the stage's final row-sum publish (the slot
        # write and its named-barrier arrive) and precedes the next item.
        preceding = "\n".join(lines[index - 6 : index])
        assert "= flash_row_sum" in preceding
        assert "named_barrier_arrive_unaligned" in preceding


def test_dense_resident_value_graph_gate_preserves_fallbacks() -> None:
    base_plan = dense_score_plan(64)
    modified_plan = dataclasses.replace(
        base_plan,
        modifiers=(AttentionScoreModifier(SOFTCAP_KIND, value_log2=2.0),),
    )
    fallback_sources = (
        _emit_dense_resident_value_graph_source(
            capability=(10, 0), seed_capability=(10, 3)
        ),
        _emit_dense_resident_value_graph_source(
            capability=(999, 999), seed_capability=(10, 3)
        ),
        _emit_dense_resident_value_graph_source(
            num_kv=2048, policy_override=_packed_exp2_policy(2048)
        ),
        _emit_dense_resident_value_graph_source(has_lse=True),
        _emit_dense_resident_value_graph_source(score_plan=modified_plan),
        # Schedule fields the resident body depends on.
        _emit_dense_resident_value_graph_source(
            config_overrides={cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: False}
        ),
        _emit_dense_resident_value_graph_source(
            config_overrides={cute_flash.FLASH_RESCALE_THRESHOLD_KEY: 0.0}
        ),
    )
    for fallback_source in fallback_sources:
        assert "resident_softmax_value_graph" not in fallback_source
        assert "whole_row_sum=True" in fallback_source

    # The whole-row statistics protocol is also a dependency, but selecting the
    # fragment row sum picks a different pass-2 body, not the whole-row one.
    fragment_source = _emit_dense_resident_value_graph_source(
        config_overrides={cute_flash.FLASH_SP_ROW_SUM_KEY: "fragment"}
    )
    assert "resident_softmax_value_graph" not in fragment_source
    assert "whole_row_sum=True" not in fragment_source

    # A field the resident body does NOT depend on must keep the lowering: the
    # exact-seed gate this replaced made every such neighbour ~14% slower and
    # pinned the autotuner to the seed.
    for neighbour in (
        {cute_flash.FLASH_E2E_OFFSET_KEY: 4},
        {cute_flash.FLASH_KV_STAGE_KEY: 5},
        {cute_flash.FLASH_CORR_TILE_SIZE_KEY: 16},
        {cute_flash.FLASH_SOFTMAX_REGS_KEY: 184},
        {cute_flash.FLASH_ROLE_MAP_KEY: "fa4"},
    ):
        neighbour_source = _emit_dense_resident_value_graph_source(
            config_overrides=neighbour
        )
        assert "resident_softmax_value_graph" in neighbour_source, neighbour


def test_dense_resident_value_graph_runs_on_the_one_cta_pipeline() -> None:
    """The resident body is CTA-count agnostic, like the causal one already is.

    Restricting it to fa4_2cta left the whole one-CTA family on the standard
    body, which measured 16.4 ms against 13.4 ms on GB300 dense
    2x32x32768x64 fp16. The peer-rank handshake is the only two-CTA detail and
    must drop out for one CTA.
    """
    two_cta = _emit_dense_resident_value_graph_source()
    one_cta = _emit_dense_resident_value_graph_source(
        config_overrides={cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4"}
    )

    assert "resident_softmax_value_graph" in two_cta
    assert "resident_softmax_value_graph" in one_cta
    assert "pfor_peer_cta_rank" in two_cta
    assert "pfor_peer_cta_rank" not in one_cta

    # The 4D tensor-map variants only change how TMA descriptors are built.
    for family in ("fa4_tma_4d", "fa4_2cta_tma_4d"):
        source = _emit_dense_resident_value_graph_source(
            config_overrides={cute_flash.FLASH_PIPELINE_FAMILY_KEY: family}
        )
        assert "resident_softmax_value_graph" in source, family

    # Families whose barrier graph the body was not written against keep the
    # standard lowering. (fa4_clc is not in this list: with a nonpersistent
    # config the resolver canonicalizes it back to plain fa4.)
    for family in ("fa4_deep_1cta", "fa4_cga2_local"):
        source = _emit_dense_resident_value_graph_source(
            config_overrides={cute_flash.FLASH_PIPELINE_FAMILY_KEY: family}
        )
        assert "resident_softmax_value_graph" not in source, family


def test_kv_tile_width_is_legalized_against_tmem_and_the_sequence() -> None:
    """A wider KV tile is accepted only where it can actually be emitted.

    FA4's tuned sm_103 plans all use a 160-wide KV tile and gain ~9.6% from it,
    so the width has to be a real dimension rather than a constant. It is legal
    only when it is a tcgen05 N, leaves the score and output accumulators inside
    512 TMEM columns, and divides the sequence -- the masked tail tile is not
    implemented, so an indivisible width would silently drop KV blocks.
    """
    fits = cute_flash._flash_kv_tile_n_fits_tmem
    assert fits(160, 64, 2)  # 2*160 + 2*64 = 448
    # 192 fits exactly (512) and produces NaN, so the check demands headroom.
    assert not fits(192, 64, 2)
    assert not fits(224, 64, 2)  # 2*224 + 2*64 = 576

    supported = cute_flash._flash_kv_tile_n_supported
    common = {"head_dim": 64, "topology": "fa4", "is_causal": False, "s_stage": 2}
    # num_kv counts default-width tiles, so the sequence is num_kv * 128.
    assert supported(160, num_kv=1280, **common)  # 163840 % 160 == 0
    # An indivisible width is fine: the trailing partial tile is masked, which
    # needs the descending order that visits it first.
    assert supported(160, num_kv=256, **common)  # 32768 % 160 != 0
    assert not supported(160, num_kv=256, **{**common, "desc_kv": False})
    assert not supported(192, num_kv=1280, **common)  # no TMEM headroom
    assert not supported(224, num_kv=1280, **common)  # will not fit TMEM
    assert not supported(160, num_kv=1280, **{**common, "is_causal": True})
    assert not supported(160, num_kv=1280, **{**common, "topology": "ws_overlap"})
    # The default width is always available.
    assert supported(128, num_kv=256, **common)
    assert supported(128, num_kv=1280, **{**common, "is_causal": True})


def test_kv_tile_width_reaches_the_emitted_tile_shapes() -> None:
    """The emitted MMA/TMEM shapes follow the configured KV tile width."""
    default_source = _emit_dense_resident_value_graph_source(num_kv=1280)
    wide_source = _emit_dense_resident_value_graph_source(
        num_kv=1280,
        config_overrides={cute_flash.FLASH_KV_TILE_N_KEY: 160},
    )

    assert "partition_shape_C((128, 128))" in default_source
    assert "partition_shape_C((128, 160))" in wide_source
    assert "cute.make_identity_tensor((128, 128))" in default_source
    assert "cute.make_identity_tensor((128, 160))" in wide_source
    # S1 sits one score tile past S0, and the two O accumulators follow both:
    # 128 -> 256, 320 becomes 160 -> 320, 384.
    for offset in ("+ 128", "+ 256", "+ 320"):
        assert f"flash_tmem_ptr {offset}" in default_source, offset
    for offset in ("+ 160", "+ 320", "+ 384"):
        assert f"flash_tmem_ptr {offset}" in wide_source, offset
    assert "flash_tmem_ptr + 128" not in wide_source


def test_indivisible_kv_tile_masks_the_trailing_partial_tile() -> None:
    """A width that does not divide the sequence peels a masked tail tile.

    TMA zero-fills past the tensor extent, and a zero score is not a no-op:
    exp2(0 - max) would contribute to the row sum. The partial tile's
    out-of-range columns must be forced to -inf, and because the hardware TMEM
    row reduction folds the max into the load, that tile's row max has to be
    recomputed in software from the masked fragment.
    """
    divisible = _emit_dense_resident_value_graph_source(
        num_kv=1280,
        config_overrides={cute_flash.FLASH_KV_TILE_N_KEY: 160},
    )
    # 32768 = 204 * 160 + 128, so the last tile carries 128 valid columns.
    ragged = _emit_dense_resident_value_graph_source(
        num_kv=256,
        config_overrides={cute_flash.FLASH_KV_TILE_N_KEY: 160},
    )

    assert "mask_r2p_sm100_rank1" not in divisible
    assert "flash_kv_tail_iter" not in divisible
    assert "mask_r2p_sm100_rank1(tLDrS, cutlass.Int32(128))" in ragged
    assert "flash_kv_tail_iter" in ragged
    # The masked tile reduces in software; the rest keep the hardware reduction.
    assert ragged.count("fmax_reduce_packed") >= 1
    assert "flash_hw_row_max" in ragged


def test_dense_resident_softmax_lowering_dispatch_is_exhaustive() -> None:
    policy = get_flash_target_policy((10, 3)).tuning
    shape_policy = policy.dense_policy(256)
    assert shape_policy is not None

    standard_policy = dataclasses.replace(
        policy,
        dense_policies=(
            dataclasses.replace(
                shape_policy,
                softmax_lowering=FlashSoftmaxLowering.STANDARD,
                probability_log2_shift=0,
            ),
            *policy.dense_policies[1:],
        ),
    )
    with patch.object(
        cute_flash,
        "get_flash_target_policy",
        return_value=dataclasses.replace(
            get_flash_target_policy((10, 3)), tuning=standard_policy
        ),
    ):
        standard_source = _emit_dense_resident_value_graph_source()
    assert "resident_softmax_value_graph" not in standard_source
    assert "whole_row_sum=True" in standard_source


def test_dense_probability_shift_is_rejected_before_fp16_overflow() -> None:
    target_policy = get_flash_target_policy((10, 3))
    dense_policy = target_policy.tuning.dense_policy(256)
    assert dense_policy is not None
    with pytest.raises(ValueError, match="exceed fp16 range"):
        dataclasses.replace(dense_policy, probability_log2_shift=16)


def test_causal_resident_native_codegen_and_single_stat_protocol() -> None:
    source = _emit_causal_resident_native_source()
    module = ast.parse(source)

    value_graph_calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "resident_softmax_value_graph"
    ]
    assert not value_graph_calls

    assert "fa4_disc_exp_convert_store" not in source
    assert "whole_row_sum=True" not in source
    assert "f16x2_xu=True" not in source
    assert "flash_s_corr_prod_index" not in source
    assert "flash_s_corr_cons_index" not in source
    assert source.count("flash_s_corr_prod_phase = cutlass.Int32(1)") == 2
    assert source.count("ResidentSoftmaxState.create") == 2
    assert "flash_softmax.reset()" not in source
    assert source.count("update_row_max_masked(tLDrS.load(), True)") == 2
    assert source.count("update_row_max_masked(tLDrS.load(), False)") == 2
    assert source.count("update_row_max_precomputed(flash_hw_row_max, False)") == 2
    assert source.count("flash_softmax.scale_subtract_rowmax") == 6
    assert source.count("flash_softmax.apply_exp2_convert") == 6
    assert source.count("flash_tSrP_f32 = cute.make_rmem_tensor") == 6
    assert source.count("dtype=cutlass.Float16), tLDrS.layout") == 6
    assert source.count("flash_softmax.update_row_sum") == 6
    assert source.count("tLDrS.load(), flash_alpha, True") == 2
    assert source.count("tLDrS.load(), flash_alpha)") == 4
    assert source.count("for flash_kv_mask_iter") == 2
    assert source.count("for flash_kv_unmask_iter") == 2
    assert source.count("- flash_m_tile0 - cutlass.Int32(1)") == 1
    assert source.count("- flash_m_tile1 - cutlass.Int32(1)") == 1

    stage0_start = source.index("flash_s_corr_prod_phase = cutlass.Int32(1)")
    stage1_start = source.index(
        "flash_s_corr_prod_phase = cutlass.Int32(1)", stage0_start + 1
    )
    softmax0 = source[stage0_start:stage1_start]
    stage0_block = source[
        source.index("if warp_idx < 4:") : source.index(
            "if (warp_idx >= 4) & (warp_idx < 8):"
        )
    ]
    assert "flash_tiled_ld0" in stage0_block
    assert "flash_tiled_ld1" not in stage0_block
    masked_start = softmax0.index("for flash_kv_mask_iter")
    unmasked_start = softmax0.index("for flash_kv_unmask_iter")
    masked = softmax0[masked_start:unmasked_start]
    unmasked = softmax0[unmasked_start:]
    assert "causal_mask_t2r" in masked
    assert "flash_tiled_ldred0" not in masked
    assert "flash_tiled_ldred0" in unmasked
    assert "causal_mask_t2r" not in unmasked

    alpha_store = masked.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_alpha"
    )
    alpha_ready = masked.index("named_barrier_arrive_unaligned", alpha_store)
    scale_subtract = masked.index("flash_softmax.scale_subtract_rowmax", alpha_ready)
    fresh_p = masked.index("flash_tSrP_f32 = cute.make_rmem_tensor", scale_subtract)
    early_pack = masked.index("flash_softmax.apply_exp2_convert", fresh_p)
    stats_wait = (
        "_helion_flash_rt.mbar_spin_wait(flash_s0_corr_empty_ptr + 0, "
        "flash_s_corr_prod_phase, 0)"
    )
    stats_acquire = masked.index(stats_wait, early_pack)
    row_sum = masked.index("flash_softmax.update_row_sum", stats_acquire)
    phase_advance = masked.index("flash_s_corr_prod_phase ^= 1", row_sum)
    assert (
        alpha_store
        < alpha_ready
        < scale_subtract
        < fresh_p
        < early_pack
        < stats_acquire
        < row_sum
        < phase_advance
    )
    assert "flash_row_sum * flash_alpha + flash_p_sum" not in masked
    assert (
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_softmax.row_sum[0]"
        in softmax0
    )

    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    assert "flash_a0 = flash_scale_t[0 * 128 + flash_local_tidx]" in correction
    assert "flash_a1 = flash_scale_t[1 * 128 + flash_local_tidx]" in correction
    assert "cute.arch.mbarrier_arrive(flash_s1_corr_empty_ptr + 0)" in correction
    assert "cute.arch.mbarrier_arrive(flash_s0_corr_empty_ptr + 0)" in correction


def test_causal_resident_stage_local_stat_protocol() -> None:
    source = _emit_causal_resident_native_source()
    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    ready0 = "_helion_flash_rt.named_barrier_wait_unaligned(3 + warp_idx % 4, 64)"
    ready1 = "_helion_flash_rt.named_barrier_wait_unaligned(7 + warp_idx % 4, 64)"
    empty0 = "cute.arch.mbarrier_arrive(flash_s0_corr_empty_ptr + 0)"
    empty1 = "cute.arch.mbarrier_arrive(flash_s1_corr_empty_ptr + 0)"

    dummy_ready0 = correction.index(ready0)
    dummy_empty0 = correction.index(empty0, dummy_ready0)
    dummy_ready1 = correction.index(ready1, dummy_empty0)
    dummy_empty1 = correction.index(empty1, dummy_ready1)
    steady_loop = correction.index("for flash_kv", dummy_empty1)
    alpha0 = correction.index("flash_a0 =", steady_loop)
    pfor0 = correction.index("flash_pfor_ptr + 0", alpha0)
    steady_empty0 = correction.index(empty0, pfor0)
    alpha1 = correction.index("flash_a1 =", steady_empty0)
    pfor1 = correction.index("flash_pfor_ptr + 1", alpha1)
    steady_empty1 = correction.index(empty1, pfor1)
    final_ready0 = correction.index(ready0, steady_empty1)

    assert (
        dummy_ready0
        < dummy_empty0
        < dummy_ready1
        < dummy_empty1
        < steady_loop
        < alpha0
        < pfor0
        < steady_empty0
        < alpha1
        < pfor1
        < steady_empty1
        < final_ready0
    )

    cross_source = _emit_causal_resident_native_source(num_kv=1024)
    cross = cross_source[cross_source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    cross_loop = cross.index("for flash_kv")
    cross_alpha0 = cross.index("flash_a0 =", cross_loop)
    cross_pfor0 = cross.index("flash_pfor_ptr + 0", cross_alpha0)
    cross_empty1 = cross.index(empty1, cross_pfor0)
    cross_alpha1 = cross.index("flash_a1 =", cross_empty1)
    cross_pfor1 = cross.index("flash_pfor_ptr + 1", cross_alpha1)
    cross_empty0 = cross.index(empty0, cross_pfor1)
    held_empty1 = cross.index(empty1, cross_empty0)
    cross_final_ready0 = cross.index(ready0, held_empty1)
    assert (
        cross_alpha0
        < cross_pfor0
        < cross_empty1
        < cross_alpha1
        < cross_pfor1
        < cross_empty0
        < held_empty1
        < cross_final_ready0
    )


def test_causal_resident_softmax_lowering_dispatch_is_exhaustive() -> None:
    policy = get_flash_target_policy((10, 3)).tuning
    shape_policy = policy.causal_policy(512)
    assert shape_policy is not None

    standard_policy = dataclasses.replace(
        policy,
        causal_policies=(
            dataclasses.replace(
                shape_policy,
                softmax_lowering=FlashSoftmaxLowering.STANDARD,
            ),
            *policy.causal_policies[1:],
        ),
    )
    with patch.object(
        cute_flash,
        "get_flash_target_policy",
        return_value=dataclasses.replace(
            get_flash_target_policy((10, 3)), tuning=standard_policy
        ),
    ):
        standard_source = _emit_causal_resident_native_source()
    assert "resident_softmax_value_graph" not in standard_source
    assert "whole_row_sum=True" in standard_source

    value_graph_policy = dataclasses.replace(
        policy,
        causal_policies=(
            dataclasses.replace(
                shape_policy,
                softmax_lowering=FlashSoftmaxLowering.RESIDENT_VALUE_GRAPH,
            ),
            *policy.causal_policies[1:],
        ),
    )
    with patch.object(
        cute_flash,
        "get_flash_target_policy",
        return_value=dataclasses.replace(
            get_flash_target_policy((10, 3)), tuning=value_graph_policy
        ),
    ):
        value_graph_source = _emit_causal_resident_native_source()
    assert "ResidentSoftmaxState.create" not in value_graph_source
    assert "resident_softmax_value_graph" in value_graph_source


@pytest.mark.parametrize(("num_kv", "kv_stage"), ((1024, 6), (2048, 8), (4096, 6)))
def test_causal_resident_native_additional_stage_codegen(
    num_kv: int, kv_stage: int
) -> None:
    source = _emit_causal_resident_native_source(num_kv=num_kv)

    assert f"num_stages={kv_stage}" in source
    assert "resident_softmax_value_graph" in source
    assert "whole_row_sum=True" not in source
    assert "fa4_disc_exp_convert_store" not in source
    assert source.count("for flash_kv_mask_iter") == 2
    assert source.count("for flash_kv_unmask_iter") == 2
    assert source.count("flash_s_corr_prod_phase = cutlass.Int32(1)") == 2


def test_causal_resident_native_gate_preserves_fallbacks() -> None:
    base_plan = causal_score_plan(64)
    modified_plan = dataclasses.replace(
        base_plan,
        modifiers=(
            AttentionScoreModifier(SOFTCAP_KIND, value_log2=2.0),
            *base_plan.modifiers,
        ),
    )
    fallback_sources = (
        _emit_causal_resident_native_source(
            capability=(10, 0), seed_capability=(10, 3)
        ),
        _emit_causal_resident_native_source(
            capability=(999, 999), seed_capability=(10, 3)
        ),
        _emit_causal_resident_native_source(has_lse=True),
        _emit_causal_resident_native_source(score_plan=modified_plan),
        _emit_causal_resident_native_source(num_kv=256),
        _emit_causal_resident_native_source(
            config_overrides={cute_flash.FLASH_EXP2_PACKET_KEY: "4x1"}
        ),
    )
    for fallback_source in fallback_sources:
        assert "fa4_disc_exp_convert_store" in fallback_source
        assert "resident_softmax_value_graph" not in fallback_source

    # The resident body's live set does not fit in 176 registers, so that also
    # drops the lowering -- to the whole-row body rather than the chunked one.
    starved = _emit_causal_resident_native_source(
        config_overrides={cute_flash.FLASH_SOFTMAX_REGS_KEY: 176}
    )
    assert "resident_softmax_value_graph" not in starved

    # Fields the lowering does not depend on must keep it. The exact-seed gate
    # this replaced dropped every neighbour to the chunked body, which measured
    # ~20% slower on GB300 causal 2x32x262144x64 (1367 -> ~1090 TFLOP/s, the
    # same value for every single-field perturbation).
    # num_kv=512 is seeded with the stateful lowering; 1024 is the resident one.
    assert "resident_softmax_value_graph" in _emit_causal_resident_native_source(
        num_kv=1024
    )
    for neighbour in (
        {cute_flash.FLASH_ROLE_MAP_KEY: "helion"},
        {cute_flash.FLASH_E2E_OFFSET_KEY: 8},
        {cute_flash.FLASH_E2E_OFFSET0_KEY: 5},
    ):
        neighbour_source = _emit_causal_resident_native_source(
            num_kv=1024, config_overrides=neighbour
        )
        assert "resident_softmax_value_graph" in neighbour_source, neighbour


def test_causal_resident_native_renders_with_the_q_staged_output() -> None:
    # The GB300 causal resident body verifies its schedule (single-slot stat
    # pipeline, release mapping, equal-iteration proof) before the generic
    # one-CTA branch, so FA4's Q-staged output composes with it instead of
    # failing the verifier ("causal cross-slot stat releases require proof of
    # equal query-slot K/V iteration counts" from the proof-less generic spec).
    staged = {
        cute_flash.FLASH_EPI_TMA_KEY: True,
        cute_flash.FLASH_O_OVER_Q_KEY: True,
    }
    q_alias = (
        "sO = cute.make_tensor(cute.recast_ptr(sQ.iterator, _flash_osl.inner), "
        "_flash_osl.outer)"
    )
    # num_kv 512 seeds the stateful lowering, 1024 the resident value graph.
    for num_kv, marker in (
        (512, "ResidentSoftmaxState.create"),
        (1024, "resident_softmax_value_graph"),
    ):
        source = _emit_causal_resident_native_source(
            num_kv=num_kv, config_overrides=staged
        )
        assert marker in source
        assert q_alias in source
        assert "storage.sO" not in source
        separate = _emit_causal_resident_native_source(
            num_kv=num_kv, config_overrides={cute_flash.FLASH_EPI_TMA_KEY: True}
        )
        assert marker in separate
        assert q_alias not in separate
        assert "storage.sO" in separate


def test_causal_resident_native_matches_sdpa_without_deadlock() -> None:
    capability = torch.cuda.get_device_capability()
    target_policy = get_flash_target_policy(capability)
    hardware = target_policy.hardware
    tuning = target_policy.tuning
    causal_policy = tuning.causal_policy(512)
    if (
        not hardware.supports_tmem_row_reduce
        or causal_policy is None
        or causal_policy.softmax_lowering is not FlashSoftmaxLowering.STATEFUL
    ):
        pytest.skip("causal resident native softmax is unsupported on this target")

    torch.manual_seed(109)
    shape = (1, 1, 65_536, 64)
    q = torch.randn(shape, dtype=torch.float16, device=DEVICE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    seed = _policy_template_seed(
        512, is_causal=True, capability=capability, fast_math=True
    )
    assert seed is not None
    config = helion.Config(**seed.config)
    bound = _causal_attention_output_fast_math.bind((q, k, v))
    code = bound.to_code(config)
    compiled = bound.compile_config(config)

    assert "ResidentSoftmaxState.create" in code
    assert "resident_softmax_value_graph" not in code
    assert "flash_softmax.update_row_sum(tLDrS.load(), flash_alpha)" in code
    assert "whole_row_sum=True" not in code
    assert "fa4_disc_exp_convert_store" not in code
    assert "flash_s_corr_prod_index" not in code
    assert "f16x2_xu=True" not in code

    out = compiled(q, k, v)
    # Deadlock soak: repeated launches race the correction-warp handshake.
    for _ in range(7):
        repeated = compiled(q, k, v)
    torch.cuda.synchronize()
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.01, rtol=0.02)


@pytest.mark.parametrize(
    ("num_kv", "repeat_count"),
    (
        (1024, 7),
        (4096, 3),
    ),
)
def test_causal_resident_cross_stage_matches_sdpa_without_deadlock(
    num_kv: int, repeat_count: int
) -> None:
    capability = torch.cuda.get_device_capability()
    policy = get_flash_target_policy(capability).tuning
    shape_policy = policy.causal_policy(num_kv)
    if (
        shape_policy is None
        or shape_policy.softmax_lowering
        is not FlashSoftmaxLowering.RESIDENT_VALUE_GRAPH
    ):
        pytest.skip("causal resident native softmax is unsupported on this target")

    torch.manual_seed(109 + num_kv)
    sequence_length = num_kv * 128
    shape = (1, 1, sequence_length, 64)
    q = torch.randn(shape, dtype=torch.float16, device=DEVICE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    seed = _policy_template_seed(
        num_kv, is_causal=True, capability=capability, fast_math=True
    )
    assert seed is not None
    config = helion.Config(**seed.config)
    bound = _causal_attention_output_fast_math.bind((q, k, v))
    code = bound.to_code(config)
    compiled = bound.compile_config(config)

    assert "resident_softmax_value_graph" in code
    assert "whole_row_sum=True" not in code
    assert "fa4_disc_exp_convert_store" not in code

    out = compiled(q, k, v)
    repeated = out
    for _ in range(repeat_count):
        repeated = compiled(q, k, v)
    torch.cuda.synchronize()
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.01, rtol=0.02)


def test_causal_target_seed_match_ignores_conflicting_environment() -> None:
    with patch.dict(os.environ, {}, clear=True):
        causal_seed = cute_flash.flash_attention_seed_config(
            64,
            512,
            is_causal=True,
            standard_causal_output=True,
            target_device_capability=(10, 3),
            fast_math=True,
        )
    assert causal_seed is not None
    with patch.dict(
        os.environ, {"HELION_CUTE_FLASH_WAIT_HINT": "10000000"}, clear=True
    ):
        causal_cfg = cute_flash.resolve_flash_config(
            64,
            512,
            causal_seed.config,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        policy = get_flash_target_policy((10, 3)).tuning.causal_policy(512)
        assert causal_cfg.wait_hint == 0
        assert cute_flash._flash_causal_resident_schedule_supported(causal_cfg, policy)

    effective = cute_flash._flash_resident_softmax_config(causal_cfg)
    assert causal_cfg.exp2_packet == _DEG2_PACKET
    assert causal_cfg.stat_transport == "ring2"
    assert effective.exp2_packet == "1x1"
    assert effective.stat_transport == "single"
    assert effective.exp2_impl == "xu"


def test_bfloat16_hd128_degree2_packet_emits_dense_pass2_arguments() -> None:
    seed = next(
        seed
        for seed in cute_flash.flash_attention_seed_configs(
            128,
            2048,
            dtype=torch.bfloat16,
            standard_dense_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == _DEG2_PACKET
    )
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            128,
            2048,
            seed.config,
            dtype=torch.bfloat16,
            standard_dense_output=True,
            fast_math=True,
        )
    assert config.pipeline_family == "fa4_2cta"
    assert config.use_2cta_instrs
    assert config.softmax_disc
    assert config.stat_transport == "ring2"
    assert config.exp2_packet == _DEG2_PACKET
    assert config.e2e_schedule == "16/6"

    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=128,
        num_kv=2048,
        sequence_extent=262_144,
        num_bh=64,
        total_tiles=32_768,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.BFloat16",
        score_plan=dense_score_plan(128),
    )
    module = ast.Module(body=body, type_ignores=[])
    pass2_calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fa4_disc_exp_convert_store_pipe"
    ]
    assert len(pass2_calls) == 2
    assert [ast.literal_eval(call.args[10]) for call in pass2_calls] == [
        config.e2e_offset0,
        config.e2e_offset,
    ]
    for call in pass2_calls:
        assert ast.literal_eval(call.args[8]) == 16
        assert ast.literal_eval(call.args[9]) == 6
        keywords = {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords
        }
        assert keywords == {"pair_batch": 8, "emu_batch": 3, "degree2": True}


def test_causal_hd128_resident_packet_has_structural_search_envelope() -> None:
    for num_kv in (2, 512, 1024, 1536, 2048, 4096, 6144):
        fragments = cute_flash.flash_autotune_fragments(
            128,
            num_kv,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            pipeline_family_override="fa4",
            fast_math=True,
        )
        packet = fragments[cute_flash.FLASH_EXP2_PACKET_KEY]
        assert isinstance(packet, EnumFragment)
        resident_packets = (
            "1x1",
            *cute_flash._FLASH_CAUSAL_HD128_RESIDENT_EXP2_PACKET_CHOICES,
        )
        assert packet.choices == resident_packets
        assert packet.search_choices == resident_packets
        assert resident_packets[1] == _CAUSAL_HD128_RESIDENT_PACKET

    for num_kv in (1, 513, 2049):
        fragments = cute_flash.flash_autotune_fragments(
            128,
            num_kv,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
        )
        family = fragments[cute_flash.FLASH_PIPELINE_FAMILY_KEY]
        assert isinstance(family, EnumFragment)
        assert family.search_choices == ("ws_overlap",)
        packet = fragments[cute_flash.FLASH_EXP2_PACKET_KEY]
        assert isinstance(packet, EnumFragment)
        assert _CAUSAL_HD128_RESIDENT_PACKET not in packet.choices

    transferred = dict(_causal_hd128_resident_seed(1024).config)
    ordinary = {**transferred, cute_flash.FLASH_EXP2_PACKET_KEY: "1x1"}
    with patch.dict(os.environ, {}, clear=True):
        transferred_config = cute_flash.resolve_flash_config(
            128,
            2048,
            transferred,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        ordinary_config = cute_flash.resolve_flash_config(
            128,
            2048,
            ordinary,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    assert transferred_config.exp2_packet == _CAUSAL_HD128_RESIDENT_PACKET
    assert ordinary_config.exp2_packet == "1x1"


def test_causal_hd128_resident_seed_roundtrips_and_is_in_population() -> None:
    required = {
        cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
        cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/6",
        cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: "16/6",
        cute_flash.FLASH_EXP2_PACKET_KEY: _CAUSAL_HD128_RESIDENT_PACKET,
        cute_flash.FLASH_SOFTMAX_DISC_KEY: True,
        cute_flash.FLASH_DISC_PIPE_KEY: 2,
        cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
        cute_flash.FLASH_P_STORE_REP_KEY: 16,
        cute_flash.FLASH_S_LOAD_REP_KEY: 32,
        cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "descending",
        cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
    }
    configs: list[dict[str, object]] = []
    for num_kv in (512, 1024, 1536, 2048, 4096, 6144):
        seed = _causal_hd128_resident_seed(num_kv)
        assert all(seed.config[key] == value for key, value in required.items())
        configs.append(seed.config)

        spec = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 0),
            device=torch.device("cpu"),
            num_sm=148,
        )
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=128,
            num_kv=num_kv,
            dtype=torch.bfloat16,
            block_size_targets={0: 1, 1: 128, 2: 128},
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        spec.compiler_seed_configs = list(
            cute_flash.flash_attention_seed_configs(
                128,
                num_kv,
                dtype=torch.bfloat16,
                is_causal=True,
                standard_causal_output=True,
                fast_math=True,
            )
        )
        config_gen = ConfigGeneration(spec)
        roundtrip = config_gen.unflatten(config_gen.flatten(seed))
        assert config_gen.unflatten(config_gen.flatten(roundtrip)) == roundtrip
        assert any(
            config == roundtrip for _flat, config in config_gen.seed_flat_config_pairs()
        )
        assert all(roundtrip.config[key] == value for key, value in required.items())
    assert all(config == configs[0] for config in configs[1:])


def test_causal_hd128_resident_packet_emits_prefetched_chunk2_route() -> None:
    module = _emit_causal_hd128_resident()
    masked_loops = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "flash_kv_mask_iter"
    ]
    unmasked_loops = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "flash_kv_unmask_iter"
    ]
    assert len(masked_loops) == len(unmasked_loops) == 2
    helper = "fa4_disc_exp_convert_store_resident3_013_prefetch2"
    assert all(helper not in ast.unparse(loop) for loop in masked_loops)
    for loop in unmasked_loops:
        source = ast.unparse(loop)
        calls = [
            node
            for node in ast.walk(loop)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == helper
        ]
        assert len(calls) == 1
        call = calls[0]
        assert tuple(ast.unparse(arg) for arg in call.args[:3]) == (
            "flash_res_frg0",
            "flash_res_frg1",
            "flash_res_frg3",
        )
        assert (ast.literal_eval(call.args[11]), ast.literal_eval(call.args[12])) == (
            16,
            6,
        )
        assert {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords
        } == {"pair_batch": 8, "emu_batch": 3, "degree2": True}
        for chunk, fragment in (
            (0, "flash_res_frg0"),
            (1, "flash_res_frg1"),
            (2, "flash_res_rowmax_tmp"),
            (3, "flash_res_frg3"),
        ):
            assert f"[None, {chunk}, None, None], {fragment})" in source
        acquire = source.index("_corr_empty_ptr + flash_s_corr_prod_index")
        rowmax = source.index("flash_res_ld_shape =")
        alpha_store = source.index("] = flash_alpha")
        pass2 = source.index(helper)
        assert acquire < rowmax < alpha_store < pass2

    unproven = _emit_causal_hd128_resident(sequence_extent=524_287)
    assert helper not in ast.unparse(unproven)


def test_causal_hd128_resident_runtime_prefetches_chunk2_after_chunk0() -> None:
    function = _flash_runtime.fa4_disc_exp_convert_store_resident3_013_prefetch2
    source = inspect.getsource(function)
    module = ast.parse(source)
    copies = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cute"
        and node.func.attr == "copy"
    ]
    assert len(copies) == 1
    assert ast.unparse(copies[0].args[1]) == "tLDtS[None, 2, None, None]"

    consume = "_disc_resident_exp_store_rowsum("
    consumes = []
    offset = 0
    while (position := source.find(consume, offset)) >= 0:
        consumes.append(position)
        offset = position + len(consume)
    assert len(consumes) == 4
    prefetch = source.index("cute.copy(")
    pin = source.index("_disc_pin_frag(frg2)")
    load_fence = source.index("cute.arch.fence_view_async_tmem_load()")
    first_release = source.index("mbarrier_arrive(pfor_ptr_stage)")
    final_release = source.index("mbarrier_arrive(pfor2_ptr_stage)")
    assert (
        consumes[0]
        < prefetch
        < pin
        < consumes[1]
        < load_fence
        < consumes[2]
        < first_release
        < consumes[3]
        < final_release
    )


def test_causal_hd128_resident_seed_matches_sdpa() -> None:
    torch.manual_seed(107)
    q, k, v = (
        torch.randn(1, 1, 65_536, 128, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(3)
    )
    config = _causal_hd128_resident_seed(512).config
    bound = _causal_attention_output_fast_math.bind((q, k, v))
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    code = bound.to_code(active_config)
    out = bound(q, k, v)
    repeated = bound(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    diff = out.float() - expected.float()
    normalized_rmse = torch.sqrt(
        (diff * diff).mean(dtype=torch.float64)
        / (expected.float() * expected.float()).mean(dtype=torch.float64)
    )

    assert "fa4_disc_exp_convert_store_resident3_013_prefetch2" in code
    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    assert diff.abs().max().item() <= 0.015625
    assert normalized_rmse.item() < 0.003


_HYBRID_PASS2_HELPERS = frozenset({"fa4_disc_exp_convert_store_pipe"})
_PASS2_MASK_KEYWORDS = ("causal", "m_block", "n_block")


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _causal_pass2(call: ast.Call) -> bool:
    """Whether a chunked PASS2 call re-applies the causal mask (``causal=True``
    with the query / key tile coordinates)."""
    causal = _keyword(call, "causal")
    if causal is None:
        return False
    assert ast.literal_eval(causal) is True
    assert _keyword(call, "m_block") is not None
    assert ast.unparse(_keyword(call, "n_block")) == "flash_kv"
    return True


def _pass2_keywords(call: ast.Call) -> dict[str, object]:
    """The literal keywords of a PASS2 call without the mask operands."""
    return {
        kw.arg: ast.literal_eval(kw.value)
        for kw in call.keywords
        if kw.arg not in _PASS2_MASK_KEYWORDS
    }


_CAUSAL_SPLIT_SEGMENT_LOOP_VARS = {
    "flash_kv_mask_iter": "masked",
    "flash_kv_unmask_iter": "unmasked",
}


def _disc_pass2_calls_by_segment(
    module: ast.Module, helpers: frozenset[str]
) -> dict[str, list[ast.Call]]:
    """PASS2 helper calls of the split causal body keyed by their segment.

    The masked diagonal prefix (``for flash_kv_mask_iter``) and the unmasked
    suffix (``for flash_kv_unmask_iter``) are told apart by the enclosing
    loop, not by the call's ``causal`` keyword: with
    ``cute_flash_causal_mask_storeback`` PASS1 stores the masked scores back
    and the masked segment runs the plain pass too, at its own (masked)
    cadence.
    """
    calls: dict[str, list[ast.Call]] = {"masked": [], "unmasked": []}
    for loop in ast.walk(module):
        if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name):
            continue
        segment = _CAUSAL_SPLIT_SEGMENT_LOOP_VARS.get(loop.target.id)
        if segment is None:
            continue
        calls[segment].extend(
            node
            for node in ast.walk(loop)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in helpers
        )
    return calls


def _assert_hybrid_pass2_routes(module: ast.Module, *, storeback: bool) -> None:
    """Masked segment: degree-2 emulation; unmasked segment: degree 1.

    Holds for both values of ``cute_flash_causal_mask_storeback`` (the knob
    decides whether the masked segment's call re-applies the mask, not its
    polynomial).
    """
    segments = _disc_pass2_calls_by_segment(module, _HYBRID_PASS2_HELPERS)
    assert {segment: len(calls) for segment, calls in segments.items()} == {
        "masked": 2,
        "unmasked": 2,
    }
    for segment, calls in segments.items():
        polynomial = {"degree2": True} if segment == "masked" else {"degree1": True}
        for call in calls:
            assert ast.literal_eval(call.args[8]) == 16
            assert ast.literal_eval(call.args[9]) == 8
            assert _pass2_keywords(call) == {
                "pair_batch": 8,
                "emu_batch": 4,
                **polynomial,
            }, segment
            assert _causal_pass2(call) == (segment == "masked" and not storeback)


@pytest.mark.parametrize("storeback", (False, True))
def test_hybrid_packet_uses_degree1_only_for_unmasked_pass2(storeback: bool) -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(
                _HYBRID_PACKET,
                **{cute_flash.FLASH_CAUSAL_MASK_STOREBACK_KEY: storeback},
            ),
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    assert config.causal_mask_storeback is storeback
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=512,
        sequence_extent=65_536,
        num_bh=1,
        total_tiles=256,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.Float16",
        score_plan=causal_score_plan(64),
    )
    _assert_hybrid_pass2_routes(
        ast.Module(body=body, type_ignores=[]), storeback=storeback
    )


@pytest.mark.parametrize("storeback", (False, True))
@pytest.mark.parametrize("num_kv", (1024, 4096, 5120, 6144, 7168, 8192))
def test_bfloat16_hybrid_packet_uses_audited_causal_routes(
    num_kv: int, storeback: bool
) -> None:
    config = next(
        seed.config
        for seed in cute_flash.flash_attention_seed_configs(
            64,
            num_kv,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == _HYBRID_PACKET
    )
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            64,
            num_kv,
            {**config, cute_flash.FLASH_CAUSAL_MASK_STOREBACK_KEY: storeback},
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    assert resolved.causal_mask_storeback is storeback
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=num_kv,
        sequence_extent=num_kv * 128,
        num_bh=1,
        total_tiles=num_kv // 2,
        cfg=resolved,
        has_lse=False,
        io_dtype="cutlass.BFloat16",
        score_plan=causal_score_plan(64),
    )
    _assert_hybrid_pass2_routes(
        ast.Module(body=body, type_ignores=[]), storeback=storeback
    )


@pytest.mark.parametrize(
    (
        "packet",
        "num_kv",
        "sequence_extent",
        "total_tiles",
        "freq",
        "res",
        "emu",
        "polynomial_keyword",
    ),
    (
        (_DEG1_SHORT_PACKET, 256, 32_768, 4_096, 8, 2, 2, "degree1"),
        (_DEG1_SHORT_PACKET, 512, 65_536, 8_192, 8, 2, 2, "degree1"),
        (_DEG1_SHORT_PACKET, 1024, 131_072, 16_384, 8, 2, 2, "degree1"),
        (_DEG1_PACKET, 2048, 262_144, 32_768, 16, 8, 4, "degree1"),
        (_DEG2_PACKET, 2048, 262_144, 32_768, 16, 6, 3, "degree2"),
    ),
)
def test_polynomial_packet_uses_whole_row_dense_pass2(
    packet: str,
    num_kv: int,
    sequence_extent: int,
    total_tiles: int,
    freq: int,
    res: int,
    emu: int,
    polynomial_keyword: str,
) -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            64,
            num_kv,
            _manual_config(
                packet,
                **{cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta"},
            ),
            dtype=torch.float16,
            is_causal=False,
            standard_dense_output=True,
            fast_math=True,
        )
    assert config.exp2_packet == packet
    assert config.e2e_schedule == f"{freq}/{res}"
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=num_kv,
        sequence_extent=sequence_extent,
        num_bh=64,
        total_tiles=total_tiles,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.Float16",
        score_plan=dense_score_plan(64),
    )
    module = ast.Module(body=body, type_ignores=[])
    pass2_calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fa4_sp_exp_convert_store"
    ]
    assert len(pass2_calls) == 2
    for call in pass2_calls:
        assert ast.literal_eval(call.args[6]) == freq
        assert ast.literal_eval(call.args[7]) == res
        keywords = {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords
        }
        assert keywords == {
            "early_split_publish": True,
            "pair_batch": 8,
            "emu_batch": emu,
            polynomial_keyword: True,
        }


@pytest.mark.parametrize(
    ("packet", "expected_alpha_stages"),
    ((_DEG1_SHORT_PACKET, ("flash_a1", "flash_a0")), ("8x2", ("flash_a0", "flash_a1"))),
)
def test_short_degree1_packet_reverses_steady_correction_order(
    packet: str, expected_alpha_stages: tuple[str, str]
) -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            64,
            256,
            _manual_config(
                packet,
                **{cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta"},
            ),
            dtype=torch.float16,
            is_causal=False,
            standard_dense_output=True,
            fast_math=True,
        )
    body = cute_flash.emit_flash_fa4_device_body(
        cast("DeviceFunction", None),
        head_dim=64,
        num_kv=256,
        sequence_extent=32_768,
        num_bh=64,
        total_tiles=4_096,
        cfg=config,
        has_lse=False,
        io_dtype="cutlass.Float16",
        score_plan=dense_score_plan(64),
    )
    correction_loop = next(
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "flash_kv"
        and any(
            isinstance(child, ast.Name) and child.id == "flash_a0"
            for child in ast.walk(node)
        )
    )
    alpha_stages = [
        target.id
        for statement in correction_loop.body
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name) and target.id in ("flash_a0", "flash_a1")
    ]
    assert alpha_stages == list(expected_alpha_stages)


def _emit_dense_single_stat_source(
    *,
    pipeline_family: str = "fa4_2cta",
    packet: str = "8x2",
    softmax_disc: bool = False,
    rescale_threshold: float = 8.0,
    persistent: bool = True,
    final_only_stat_pipeline: bool = False,
) -> str:
    with patch.dict(os.environ, {}, clear=True):
        config = cute_flash.resolve_flash_config(
            64,
            256,
            _manual_config(
                packet,
                **{
                    cute_flash.FLASH_PIPELINE_FAMILY_KEY: pipeline_family,
                    cute_flash.FLASH_STAT_TRANSPORT_KEY: (
                        "single_final" if final_only_stat_pipeline else "single"
                    ),
                    cute_flash.FLASH_PERSISTENT_KEY: persistent,
                    cute_flash.FLASH_PERSISTENT_LOOP_KEY: "counted",
                    cute_flash.FLASH_EPI_TMA_KEY: True,
                    cute_flash.FLASH_SOFTMAX_DISC_KEY: softmax_disc,
                    cute_flash.FLASH_RESCALE_THRESHOLD_KEY: rescale_threshold,
                },
            ),
            dtype=torch.float16,
            is_causal=False,
            standard_dense_output=True,
            fast_math=True,
        )
        body = cute_flash.emit_flash_fa4_device_body(
            cast("DeviceFunction", None),
            head_dim=64,
            num_kv=256,
            sequence_extent=32_768,
            num_bh=64,
            total_tiles=4_096 if config.use_2cta_instrs else 8_192,
            cfg=config,
            has_lse=False,
            io_dtype="cutlass.Float16",
            score_plan=dense_score_plan(64),
        )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def test_dense_single_stat_emits_fa4_late_acquire_protocol() -> None:
    source = _emit_dense_single_stat_source()

    assert source.count("flash_s_corr_prod_phase = cutlass.Int32(1)") == 2
    assert "flash_s_corr_prod_phase = cutlass.Int32(0)" not in source

    stage0_start = source.index("flash_s_corr_prod_phase = cutlass.Int32(1)")
    stage1_start = source.index(
        "flash_s_corr_prod_phase = cutlass.Int32(1)", stage0_start + 1
    )
    softmax0 = source[stage0_start:stage1_start]
    empty_wait = (
        "_helion_flash_rt.mbar_spin_wait(flash_s0_corr_empty_ptr + 0, "
        "flash_s_corr_prod_phase, 10000000)"
    )
    empty_wait_lines = [line for line in softmax0.splitlines() if empty_wait in line]
    # Entry and post-P acquires live inside each persistent work item. The final
    # acquire drains the final row-sum handoff after the persistent loop.
    assert [len(line) - len(line.lstrip()) for line in empty_wait_lines] == [8, 12, 4]
    assert softmax0.count("flash_s_corr_prod_phase ^= 1") == 2
    assert (
        "else:\n"
        "                _helion_flash_rt.named_barrier_arrive_unaligned("
        "3 + warp_idx % 4, 64)"
    ) in softmax0
    entry_wait = softmax0.index(empty_wait)
    alpha_store = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_alpha"
    )
    p_publication = softmax0.index("flash_pfor_ptr + 0", alpha_store)
    post_p_wait = softmax0.index(empty_wait, p_publication)
    row_sum_update = softmax0.index(
        "flash_row_sum = flash_row_sum * flash_alpha + flash_p_sum", post_p_wait
    )
    rowsum_store = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_row_sum", row_sum_update
    )
    tail_wait = softmax0.index(empty_wait, rowsum_store)
    assert (
        entry_wait
        < alpha_store
        < p_publication
        < post_p_wait
        < row_sum_update
        < rowsum_store
        < tail_wait
    )

    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    work_loop = correction.index("for flash_tile_iter")
    ready0 = "_helion_flash_rt.named_barrier_wait_unaligned(3 + warp_idx % 4, 64)"
    ready1 = "_helion_flash_rt.named_barrier_wait_unaligned(7 + warp_idx % 4, 64)"
    empty0 = "cute.arch.mbarrier_arrive(flash_s0_corr_empty_ptr + 0)"
    empty1 = "cute.arch.mbarrier_arrive(flash_s1_corr_empty_ptr + 0)"

    dummy_ready0 = correction.index(ready0, work_loop)
    dummy_release0 = correction.index(empty0, dummy_ready0)
    dummy_ready1 = correction.index(ready1, dummy_release0)
    steady_loop = correction.index("for flash_kv", dummy_ready1)
    alpha0 = correction.index("flash_a0 =", steady_loop)
    pfor0 = correction.index(
        "_helion_flash_rt.mbarrier_arrive(flash_pfor_ptr + 0", alpha0
    )
    cross_release1 = correction.index(empty1, pfor0)
    alpha1 = correction.index("flash_a1 =", cross_release1)
    pfor1 = correction.index(
        "_helion_flash_rt.mbarrier_arrive(flash_pfor_ptr + 1", alpha1
    )
    cross_release0 = correction.index(empty0, pfor1)
    held_release1 = correction.index(empty1, cross_release0)
    final_ready0 = correction.index(ready0, held_release1)
    final_rowsum0 = correction.index("flash_inv_sum0 =", final_ready0)
    final_release0 = correction.index(empty0, final_rowsum0)
    final_ready1 = correction.index(ready1, final_release0)
    final_rowsum1 = correction.index("flash_inv_sum1 =", final_ready1)
    final_release1 = correction.index(empty1, final_rowsum1)
    assert (
        dummy_ready0
        < dummy_release0
        < dummy_ready1
        < steady_loop
        < alpha0
        < pfor0
        < cross_release1
        < alpha1
        < pfor1
        < cross_release0
        < held_release1
        < final_ready0
        < final_rowsum0
        < final_release0
        < final_ready1
        < final_rowsum1
        < final_release1
    )


def test_dense_nonpersistent_final_only_stat_pipeline_protocol() -> None:
    source = _emit_dense_single_stat_source(
        persistent=False,
        final_only_stat_pipeline=True,
    )

    assert source.count("flash_s_corr_prod_phase = cutlass.Int32(0)") == 2
    assert "flash_s_corr_prod_phase = cutlass.Int32(1)" not in source
    assert "flash_s_corr_prod_phase ^= 1" not in source

    stage0_start = source.index("flash_s_corr_prod_phase = cutlass.Int32(0)")
    stage1_start = source.index(
        "flash_s_corr_prod_phase = cutlass.Int32(0)", stage0_start + 1
    )
    softmax0 = source[stage0_start:stage1_start]
    empty_wait = (
        "_helion_flash_rt.mbar_spin_wait(flash_s0_corr_empty_ptr + 0, "
        "flash_s_corr_prod_phase, 10000000)"
    )
    ready_arrive = (
        "_helion_flash_rt.named_barrier_arrive_unaligned(3 + warp_idx % 4, 64)"
    )
    assert softmax0.count(empty_wait) == 1
    assert softmax0.count(ready_arrive) == 2
    assert "else:\n            " + ready_arrive not in softmax0

    alpha_store = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_alpha"
    )
    p_publication = softmax0.index("flash_pfor_ptr + 0", alpha_store)
    row_sum_update = softmax0.index(
        "flash_row_sum = flash_row_sum * flash_alpha + flash_p_sum",
        p_publication,
    )
    terminal_wait = softmax0.index(empty_wait, row_sum_update)
    rowsum_store = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_row_sum",
        terminal_wait,
    )
    rowsum_ready = softmax0.index(ready_arrive, rowsum_store)
    dealloc = softmax0.index(
        "_helion_flash_rt.named_barrier_arrive_unaligned(2, 13 * 32)",
        rowsum_ready,
    )
    assert (
        alpha_store
        < p_publication
        < row_sum_update
        < terminal_wait
        < rowsum_store
        < rowsum_ready
        < dealloc
    )

    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    steady_loop = correction.index("for flash_kv")
    empty0 = "cute.arch.mbarrier_arrive(flash_s0_corr_empty_ptr + 0)"
    empty1 = "cute.arch.mbarrier_arrive(flash_s1_corr_empty_ptr + 0)"
    assert correction.count(empty0) == 1
    assert correction.count(empty1) == 1

    alpha0 = correction.index("flash_a0 =", steady_loop)
    pfor0 = correction.index(
        "_helion_flash_rt.mbarrier_arrive(flash_pfor_ptr + 0", alpha0
    )
    alpha1 = correction.index("flash_a1 =", pfor0)
    pfor1 = correction.index(
        "_helion_flash_rt.mbarrier_arrive(flash_pfor_ptr + 1", alpha1
    )
    terminal_release0 = correction.index(empty0, pfor1)
    terminal_release1 = correction.index(empty1, terminal_release0)
    final_ready0 = correction.index(
        "_helion_flash_rt.named_barrier_wait_unaligned(3 + warp_idx % 4, 64)",
        terminal_release1,
    )
    final_rowsum0 = correction.index("flash_inv_sum0 =", final_ready0)
    assert (
        steady_loop
        < alpha0
        < pfor0
        < alpha1
        < pfor1
        < terminal_release0
        < terminal_release1
        < final_ready0
        < final_rowsum0
    )
    assert empty0 not in correction[steady_loop:terminal_release0]
    assert empty1 not in correction[steady_loop:terminal_release0]
    assert "cute.arch.barrier(" not in correction
    assert (
        correction.count("_helion_flash_rt.named_barrier_arrive_unaligned(2, 13 * 32)")
        == 1
    )


def test_dense_degree2_final_only_is_deterministic_on_peaky_inputs() -> None:
    torch.manual_seed(104)
    q, k, v = (
        torch.randn(1, 1, 33_280, 64, dtype=torch.float16, device=DEVICE)
        for _ in range(3)
    )
    q.mul_(2.0)
    k.mul_(2.0)
    structural_seed = next(
        seed
        for seed in cute_flash.flash_attention_seed_configs(
            64,
            260,
            dtype=torch.float16,
            standard_dense_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == _DEG2_PACKET
    )
    config = {
        **structural_seed.config,
        cute_flash.FLASH_STAT_TRANSPORT_KEY: "single_final",
    }

    bound = _dense_attention_output_fast_math.bind((q, k, v))
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    code = bound.to_code(active_config)
    out = bound(q, k, v)
    repeated = bound(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    diff = (out.float() - expected.float()).abs()
    strict_failures = diff > (0.002 + 0.01 * expected.float().abs())
    normalized_rmse = torch.sqrt((diff * diff).mean(dtype=torch.float64)) / torch.sqrt(
        (expected.float() * expected.float()).mean(dtype=torch.float64)
    )

    assert "degree2=True" in code
    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    assert diff.max().item() < 0.01
    assert normalized_rmse.item() < 0.002
    assert strict_failures.count_nonzero().item() / out.numel() < 1e-5


def test_bfloat16_hd128_degree2_seed_is_deterministic_and_matches_sdpa() -> None:
    config = next(
        seed.config
        for seed in cute_flash.flash_attention_seed_configs(
            128,
            256,
            dtype=torch.bfloat16,
            standard_dense_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == _DEG2_PACKET
    )
    torch.manual_seed(105)
    first_args = tuple(
        torch.randn(1, 1, 32_768, 128, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(3)
    )
    bound = _dense_attention_output_fast_math.bind(first_args)
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    code = bound.to_code(active_config)
    assert "degree2=True" in code

    for seed, scale in ((105, 1.0), (106, 2.0)):
        torch.manual_seed(seed)
        q, k, v = (
            torch.randn(1, 1, 32_768, 128, dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        q.mul_(scale)
        k.mul_(scale)
        out = bound(q, k, v)
        repeated = bound(q, k, v)
        # A bf16 SDPA reference's own rounding error is comparable to the tolerance.
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float()
        )
        diff = (out.float() - expected).abs()
        normalized_rmse = torch.sqrt(
            (diff * diff).mean(dtype=torch.float64)
            / (expected.float() * expected.float()).mean(dtype=torch.float64)
        )
        assert torch.equal(out, repeated)
        assert torch.isfinite(out).all()
        assert diff.max().item() < 0.05
        assert normalized_rmse.item() < 0.003


@pytest.mark.parametrize(
    ("dtype", "head_dim", "is_causal", "packet", "family", "num_kv"),
    (
        pytest.param(
            torch.bfloat16,
            64,
            False,
            "8x2",
            "fa4_2cta",
            4,
            id="bf16-d64-dense-min",
        ),
        pytest.param(
            torch.bfloat16,
            64,
            True,
            _HYBRID_PACKET,
            "fa4",
            2,
            id="bf16-d64-causal-min",
        ),
        pytest.param(
            torch.bfloat16,
            128,
            False,
            _DEG2_PACKET,
            "fa4_2cta",
            4,
            id="bf16-d128-dense-min",
        ),
        pytest.param(
            torch.bfloat16,
            128,
            True,
            _CAUSAL_HD128_RESIDENT_PACKET,
            "fa4",
            2,
            id="bf16-d128-causal-min",
        ),
        pytest.param(
            torch.float16,
            64,
            True,
            _DEG2_PACKET,
            "fa4",
            2,
            id="fp16-d64-causal-min",
        ),
        # One transferred-seed case at a length with no registered policy keeps
        # runtime coverage for the seed-transfer path without recompiling every
        # policy at a second length.
        pytest.param(
            torch.float16,
            64,
            True,
            _DEG2_PACKET,
            "fa4",
            768,
            id="fp16-d64-causal-unseen",
        ),
    ),
)
def test_specialized_flash_family_matches_sdpa_at_boundary_lengths(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
    packet: str,
    family: str,
    num_kv: int,
) -> None:
    _run_specialized_flash_family_correctness(
        dtype=dtype,
        head_dim=head_dim,
        is_causal=is_causal,
        packet=packet,
        family=family,
        num_kv=num_kv,
    )


def _run_specialized_flash_family_correctness(
    *,
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
    packet: str,
    family: str,
    num_kv: int,
) -> None:
    sequence_extent = num_kv * 128
    # The polynomial packets exist on the fast_math surface only.
    fast_math = packet in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
    configs = cute_flash.flash_attention_seed_configs(
        head_dim,
        num_kv,
        dtype=dtype,
        is_causal=is_causal,
        standard_dense_output=not is_causal,
        standard_causal_output=is_causal,
        fast_math=fast_math,
    )
    config = next(
        (
            seed.config
            for seed in configs
            if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == packet
            and seed.config.get(cute_flash.FLASH_PIPELINE_FAMILY_KEY) == family
        ),
        None,
    )
    if config is None:
        fragments = cute_flash.flash_autotune_fragments(
            head_dim,
            num_kv,
            dtype=dtype,
            is_causal=is_causal,
            standard_dense_output=not is_causal,
            standard_causal_output=is_causal,
            fast_math=fast_math,
            pipeline_family_override=family,
        )
        config = {
            "block_sizes": [1, 128, 128],
            **{key: fragment.default() for key, fragment in fragments.items()},
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: family,
            cute_flash.FLASH_EXP2_PACKET_KEY: packet,
        }

    torch.manual_seed(109)
    q, k, v = (
        torch.randn(
            1,
            1,
            sequence_extent,
            head_dim,
            dtype=dtype,
            device=DEVICE,
        )
        for _ in range(3)
    )
    if fast_math:
        kernel = (
            _causal_attention_output_fast_math
            if is_causal
            else _dense_attention_output_fast_math
        )
    else:
        kernel = _causal_attention_output if is_causal else _dense_attention_output
    bound = kernel.bind((q, k, v))
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    resolved = cute_flash.resolve_flash_config(
        head_dim,
        num_kv,
        active_config.config,
        dtype=dtype,
        is_causal=is_causal,
        standard_dense_output=not is_causal,
        standard_causal_output=is_causal,
        fast_math=fast_math,
    )
    code = bound.to_code(active_config)
    outputs = [bound(q, k, v) for _ in range(3)]
    out = outputs[0]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal
    )
    diff = out.float() - expected.float()
    normalized_rmse = torch.sqrt(
        (diff * diff).mean(dtype=torch.float64)
        / (expected.float() * expected.float()).mean(dtype=torch.float64)
    )

    assert resolved.pipeline_family == family
    assert resolved.exp2_packet == packet
    assert resolved.use_2cta_instrs == (family == "fa4_2cta")
    if resolved.use_2cta_instrs:
        assert "cute_tcgen05_flash.CtaGroup.TWO" in code
    if packet == _CAUSAL_HD128_RESIDENT_PACKET:
        assert "fa4_disc_exp_convert_store_resident3_013_prefetch2" in code
    elif packet == _HYBRID_PACKET:
        assert "degree1=True" in code
        assert "degree2=True" in code
    elif packet == _DEG2_PACKET:
        assert "degree2=True" in code
    else:
        assert "pair_batch=8, emu_batch=2" in code
    assert all(torch.equal(out, repeated) for repeated in outputs[1:])
    assert torch.isfinite(out).all()
    assert diff.abs().max().item() < 0.05
    assert normalized_rmse.item() < 0.004


@pytest.mark.parametrize(
    ("dtype", "head_dim", "is_causal", "packet", "family", "num_kv"),
    (
        (torch.bfloat16, 64, False, "8x2", "fa4_2cta", 3),
        (torch.bfloat16, 64, True, _HYBRID_PACKET, "fa4", 3),
        (torch.bfloat16, 128, False, _DEG2_PACKET, "fa4_2cta", 3),
        (
            torch.bfloat16,
            128,
            True,
            _CAUSAL_HD128_RESIDENT_PACKET,
            "fa4",
            3,
        ),
    ),
)
def test_specialized_flash_family_rejects_adjacent_unaligned_length(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
    packet: str,
    family: str,
    num_kv: int,
) -> None:
    fragments = cute_flash.flash_autotune_fragments(
        head_dim,
        num_kv,
        dtype=dtype,
        is_causal=is_causal,
        standard_dense_output=not is_causal,
        standard_causal_output=is_causal,
        fast_math=True,
    )
    packet_fragment = fragments[cute_flash.FLASH_EXP2_PACKET_KEY]
    family_fragment = fragments[cute_flash.FLASH_PIPELINE_FAMILY_KEY]
    assert isinstance(packet_fragment, EnumFragment)
    assert isinstance(family_fragment, EnumFragment)
    packet_choices = packet_fragment.search_choices or packet_fragment.choices
    family_choices = family_fragment.search_choices or family_fragment.choices
    assert packet not in packet_choices or family not in family_choices
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            head_dim,
            num_kv,
            {
                cute_flash.FLASH_PIPELINE_FAMILY_KEY: family,
                cute_flash.FLASH_EXP2_PACKET_KEY: packet,
            },
            dtype=dtype,
            is_causal=is_causal,
            standard_dense_output=not is_causal,
            standard_causal_output=is_causal,
            fast_math=True,
        )
    assert (resolved.pipeline_family, resolved.exp2_packet) != (family, packet)


def test_dense_bfloat16_final_only_stat_handoff_is_accurate() -> None:
    torch.manual_seed(106)
    q, k, v = (
        torch.randn(1, 1, 1024, 64, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(3)
    )
    config = {
        "block_sizes": [1, 128, 128],
        "cute_flash_pipeline_family": "fa4",
        "cute_flash_persistent": False,
        "cute_flash_softmax_disc": False,
        "cute_flash_stat_transport": "single_final",
        "cute_flash_rescale_threshold": 8.0,
    }
    resolved = cute_flash.resolve_flash_config(
        64,
        8,
        config,
        dtype=torch.bfloat16,
        standard_dense_output=True,
    )

    bound = _dense_attention_output.bind((q, k, v))
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    code = bound.to_code(active_config)
    out = bound(q, k, v)
    repeated = bound(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)

    assert resolved.stat_transport == "single_final"
    assert "flash_s_corr_prod_phase" in code
    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.01, rtol=0.02)


def test_causal_whole_row_request_uses_safe_disc_pipeline() -> None:
    """Causal ring2 requests must not enter the unacknowledged whole-row path."""
    torch.manual_seed(110)
    sequence = 8192
    q, k, v = (
        torch.randn(1, 1, sequence, 64, dtype=torch.float16, device=DEVICE)
        for _ in range(3)
    )
    config = {
        "block_sizes": [1, 128, 128],
        cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
        cute_flash.FLASH_KV_STAGE_KEY: 6,
        cute_flash.FLASH_SOFTMAX_DISC_KEY: False,
        cute_flash.FLASH_STAT_TRANSPORT_KEY: "ring2",
    }
    resolved = cute_flash.resolve_flash_config(
        64,
        sequence // 128,
        config,
        dtype=torch.float16,
        is_causal=True,
        standard_causal_output=True,
    )
    code, out = code_and_output(_causal_attention_output, (q, k, v), **config)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    assert resolved.softmax_disc
    assert "fa4_disc_exp_convert_store_pipe" in code
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.01, rtol=0.02)


def test_dense_ring2_whole_row_request_uses_single_transport() -> None:
    """The autotuner must not emit the whole-row ring2 wait cycle."""
    torch.manual_seed(107)
    sequence = 49_152
    q, k, v = (
        torch.randn(1, 1, sequence, 64, dtype=torch.float16, device=DEVICE)
        for _ in range(3)
    )
    config = {
        "block_sizes": [1, 128, 128],
        "cute_flash_pipeline_family": "fa4",
        "cute_flash_kv_stage": 6,
        "cute_flash_persistent": False,
        "cute_flash_softmax_disc": False,
        "cute_flash_split_p_arrive": True,
        "cute_flash_stat_transport": "ring2",
        "cute_flash_p_store_rep": 32,
        "cute_flash_s_load_rep": 32,
        "cute_flash_role_map": "fa4",
        "cute_flash_rescale_threshold": 8.0,
    }
    resolved = cute_flash.resolve_flash_config(
        64,
        sequence // 128,
        config,
        dtype=torch.float16,
        standard_dense_output=True,
    )

    bound = _dense_attention_output.bind((q, k, v))
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    code = bound.to_code(active_config)
    out = bound(q, k, v)
    repeated = bound(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)

    assert resolved.stat_transport == "single"
    assert resolved.kv_stage == 6
    assert resolved.split_p_arrive
    assert "mbar_ptr=flash_pfor2_ptr" in code
    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.01, rtol=0.02)


def test_persistent_legacy_degree1_final_only_is_accurate_across_work() -> None:
    torch.manual_seed(105)
    # 131_072 rows keep multiple work items per CTA of the num_SM-capped
    # persistent grid, so the stat handoff must carry phases across items.
    q = torch.randn(1, 1, 131_072, 64, dtype=torch.float16, device=DEVICE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    q.mul_(2.0)
    k.mul_(2.0)
    config = {
        "block_sizes": [1, 128, 128],
        "cute_flash_pipeline_family": "fa4_2cta",
        "cute_flash_exp2_packet": _DEG1_PACKET,
        "cute_flash_e2e_schedule": "16/8",
        "cute_flash_e2e_offset": 0,
        "cute_flash_e2e_offset0": 2,
        "cute_flash_kv_stage": 2,
        "cute_flash_persistent": True,
        "cute_flash_stat_transport": "single_final",
        "cute_flash_wait_hint": 0,
        "cute_flash_rescale_threshold": 8.0,
        "cute_flash_rescale_chunk_cols": 8,
    }

    bound = _dense_attention_output_fast_math.bind((q, k, v))
    active_config = helion.Config(**config)
    bound.set_config(active_config)
    code = bound.to_code(active_config)
    out = bound(q, k, v)
    repeated = bound(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    diff = (out.float() - expected.float()).abs()
    strict_failures = diff > (0.002 + 0.01 * expected.float().abs())
    normalized_rmse = torch.sqrt((diff * diff).mean(dtype=torch.float64)) / torch.sqrt(
        (expected.float() * expected.float()).mean(dtype=torch.float64)
    )

    assert f"_helion_flash_runtime_abi = {cute_flash._FLASH_RUNTIME_ABI}" in code
    assert "degree1=True" in code
    assert "while flash_tile_id <" in code
    assert torch.equal(out, repeated)
    assert torch.isfinite(out).all()
    assert diff.max().item() < 0.01
    assert normalized_rmse.item() < 0.002
    assert strict_failures.count_nonzero().item() / out.numel() < 1e-5


def test_persistent_final_only_stat_transport_carries_terminal_phase() -> None:
    source = _emit_dense_single_stat_source(final_only_stat_pipeline=True)
    assert source != _emit_dense_single_stat_source()

    stage0_start = source.index("flash_s_corr_prod_phase = cutlass.Int32(0)")
    stage1_start = source.index(
        "flash_s_corr_prod_phase = cutlass.Int32(0)", stage0_start + 1
    )
    softmax0 = source[stage0_start:stage1_start]
    terminal_wait = (
        "_helion_flash_rt.mbar_spin_wait(flash_s0_corr_empty_ptr + 0, "
        "flash_s_corr_prod_phase, 10000000)"
    )
    assert softmax0.count(terminal_wait) == 1
    assert softmax0.count("flash_s_corr_prod_phase ^= 1") == 1
    wait_index = softmax0.index(terminal_wait)
    phase_index = softmax0.index("flash_s_corr_prod_phase ^= 1", wait_index)
    rowsum_index = softmax0.index(
        "flash_scale_t[0 * 128 + flash_local_tidx] = flash_row_sum",
        phase_index,
    )
    assert wait_index < phase_index < rowsum_index

    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    for stage in (0, 1):
        empty = f"cute.arch.mbarrier_arrive(flash_s{stage}_corr_empty_ptr + 0)"
        assert correction.count(empty) == 1


@pytest.mark.parametrize(
    ("packet", "softmax_disc", "rescale_threshold"),
    ((_DEG1_SHORT_PACKET, False, 8.0), ("8x2", True, 8.0), ("8x2", False, 0.0)),
)
def test_dense_single_stat_unsupported_schedules_use_conservative_protocol(
    packet: str, softmax_disc: bool, rescale_threshold: float
) -> None:
    source = _emit_dense_single_stat_source(
        pipeline_family="fa4" if softmax_disc else "fa4_2cta",
        packet=packet,
        softmax_disc=softmax_disc,
        rescale_threshold=rescale_threshold,
    )

    assert source.count("flash_s_corr_prod_phase = cutlass.Int32(0)") == 2
    assert "flash_s_corr_prod_phase = cutlass.Int32(1)" not in source
    correction = source[source.index("(warp_idx >= 8) & (warp_idx < 12):") :]
    first_empty = correction.index(
        "cute.arch.mbarrier_arrive(flash_s0_corr_empty_ptr + 0)"
    )
    first_ready = correction.index(
        "_helion_flash_rt.named_barrier_wait_unaligned(3 + warp_idx % 4, 64)"
    )
    assert first_empty < first_ready


def test_dense_ring2_emits_two_slot_stat_protocol() -> None:
    def emit(stat_transport: str) -> str:
        # Whole-row PTX ring2 requests normalize to the single-slot protocol.
        # Exercise the CuTe-GEMM fallback, where ring2 remains legal.
        with patch.dict(os.environ, {"HELION_CUTE_FLASH_MMA_PTX": "0"}, clear=True):
            config = cute_flash.resolve_flash_config(
                64,
                4,
                _manual_config(
                    "8x2",
                    **{
                        cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta",
                        cute_flash.FLASH_STAT_TRANSPORT_KEY: stat_transport,
                        cute_flash.FLASH_PERSISTENT_KEY: True,
                    },
                ),
                dtype=torch.float16,
                is_causal=False,
                standard_dense_output=True,
            )
        body = cute_flash.emit_flash_fa4_device_body(
            cast("DeviceFunction", None),
            head_dim=64,
            num_kv=4,
            sequence_extent=512,
            num_bh=64,
            total_tiles=128,
            cfg=config,
            has_lse=False,
            io_dtype="cutlass.Float16",
            score_plan=dense_score_plan(64),
        )
        return ast.unparse(ast.Module(body=body, type_ignores=[]))

    ring2 = emit("ring2")
    single = emit("single")

    assert "flash_s_corr_prod_index = cutlass.Int32(0)" in ring2
    assert "flash_s_corr_cons_index = cutlass.Int32(0)" in ring2
    assert "flash_s_corr_prod_index ^= 1" in ring2
    assert "flash_s_corr_cons_index ^= 1" in ring2
    assert "if flash_s_corr_prod_index == 0:" in ring2
    assert "flash_scale_t[flash_s_corr_prod_index, 0, flash_local_tidx]" in ring2
    assert "flash_scale_t[flash_s_corr_cons_index, 0, flash_local_tidx]" in ring2
    assert "flash_s_corr_prod_index" not in single
    assert "flash_s_corr_cons_index" not in single
    assert ring2 != single


def test_hybrid_packet_runtime_matches_sdpa_at_causal_boundaries() -> None:
    torch.manual_seed(101)
    q, k, v = (
        torch.randn(1, 2, 1024, 64, dtype=torch.float16, device=DEVICE)
        for _ in range(3)
    )
    q[:, :, 0, :] = 4.0
    k[:, :, 0, :] = 4.0
    q[:, :, 128, :] = -4.0
    k[:, :, 128, :] = -4.0

    code, out = code_and_output(
        _causal_attention_output_fast_math,
        (q, k, v),
        **_hybrid_runtime_config(),
    )
    assert "degree1=True" in code
    assert "degree2=True" in code
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(out, expected, atol=0.05, rtol=0.02)
    boundary_rows = torch.tensor([0, 127, 128, 255, 1023], device=DEVICE)
    torch.testing.assert_close(
        out[:, :, boundary_rows],
        expected[:, :, boundary_rows],
        atol=0.05,
        rtol=0.02,
    )


def test_bfloat16_hybrid_packet_matches_sdpa_beyond_registered_length() -> None:
    torch.manual_seed(108)
    # 4098 is the smallest even num_kv above the largest registered causal
    # policy (4096), so the seed exercises the transferred long-length path.
    q, k, v = (
        torch.randn(1, 1, 524_544, 64, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(3)
    )
    config = next(
        seed.config
        for seed in cute_flash.flash_attention_seed_configs(
            64,
            4098,
            dtype=torch.bfloat16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == _HYBRID_PACKET
    )
    kernel = _causal_attention_output_fast_math
    code, out = code_and_output(kernel, (q, k, v), **config)
    repeated = code_and_output(kernel, (q, k, v), **config)[1]
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    assert "degree1=True" in code
    assert "degree2=True" in code
    assert torch.equal(out, repeated)
    torch.testing.assert_close(out, expected, atol=0.05, rtol=0.02)


def test_degree2_packet_normalizes_by_effective_schedule() -> None:
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(),
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    assert resolved.exp2_packet == _DEG2_PACKET
    assert resolved.e2e_schedule == "16/6"
    assert resolved.masked_e2e_schedule == "16/6"


def test_bfloat16_hd128_causal_keeps_16x6_without_degree2() -> None:
    overrides = _manual_config(
        **{
            cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/6",
            cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: "inherit",
            cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "descending",
        }
    )
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            128,
            4096,
            overrides,
            dtype=torch.bfloat16,
            is_causal=True,
        )
    assert resolved.exp2_packet == "1x1"
    assert resolved.e2e_schedule == "16/6"
    assert (resolved.e2e_freq, resolved.e2e_res) == (16, 6)
    assert resolved.masked_e2e_schedule == "inherit"
    assert (resolved.masked_e2e_freq, resolved.masked_e2e_res) == (16, 6)

    fragments = cute_flash.flash_autotune_fragments(
        128,
        4096,
        dtype=torch.bfloat16,
        is_causal=True,
        pipeline_family_override="fa4",
        fast_math=True,
    )
    schedule_fragment = fragments[cute_flash.FLASH_E2E_SCHEDULE_KEY]
    packet_fragment = fragments[cute_flash.FLASH_EXP2_PACKET_KEY]
    assert isinstance(schedule_fragment, EnumFragment)
    assert isinstance(packet_fragment, EnumFragment)
    assert "16/6" in schedule_fragment.choices
    assert _DEG2_PACKET not in packet_fragment.choices
    assert _DEG2_PACKET not in (packet_fragment.search_choices or ())


@pytest.mark.parametrize(
    ("packet", "num_kv", "freq", "res"),
    (
        (_DEG1_SHORT_PACKET, 256, 8, 2),
        (_DEG1_SHORT_PACKET, 512, 8, 2),
        (_DEG1_SHORT_PACKET, 1024, 8, 2),
        (_DEG1_PACKET, 2048, 16, 8),
    ),
)
def test_degree1_packet_requires_standard_dense_output(
    packet: str, num_kv: int, freq: int, res: int
) -> None:
    overrides = _manual_config(
        packet,
        **{cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta"},
    )
    with patch.dict(os.environ, {}, clear=True):
        nonstandard = cute_flash.resolve_flash_config(
            64,
            num_kv,
            overrides,
            dtype=torch.float16,
            is_causal=False,
            fast_math=True,
        )
        standard = cute_flash.resolve_flash_config(
            64,
            num_kv,
            overrides,
            dtype=torch.float16,
            is_causal=False,
            standard_dense_output=True,
            fast_math=True,
        )
        causal = cute_flash.resolve_flash_config(
            64,
            num_kv,
            overrides,
            dtype=torch.float16,
            is_causal=True,
            fast_math=True,
        )

    assert nonstandard.exp2_packet == "8x2"
    assert causal.exp2_packet != packet
    assert standard.exp2_packet == packet
    assert standard.masked_e2e_schedule == "inherit"
    assert standard.masked_e2e_freq == standard.e2e_freq == freq
    assert standard.masked_e2e_res == standard.e2e_res == res


def test_hybrid_packet_normalizes_by_effective_schedule() -> None:
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(_HYBRID_PACKET),
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )
    assert resolved.exp2_packet == _HYBRID_PACKET
    assert resolved.e2e_schedule == "16/8"
    assert resolved.masked_e2e_schedule == "16/8"
    assert resolved.split_p_arrive
    assert resolved.causal_kv_order == "descending"
    assert resolved.causal_loop_split


def test_degree2_packet_canonicalizes_cadence_but_preserves_phase_offsets() -> None:
    resolved = []
    with patch.dict(os.environ, {}, clear=True):
        for schedule, masked_schedule in (("8/2", "inherit"), ("16/4", "xu")):
            resolved.append(
                cute_flash.resolve_flash_config(
                    64,
                    512,
                    _manual_config(
                        **{
                            cute_flash.FLASH_E2E_SCHEDULE_KEY: schedule,
                            cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: masked_schedule,
                            cute_flash.FLASH_E2E_OFFSET_KEY: 14,
                            cute_flash.FLASH_E2E_OFFSET0_KEY: 14,
                        }
                    ),
                    dtype=torch.float16,
                    is_causal=True,
                    standard_causal_output=True,
                    fast_math=True,
                )
            )

    assert resolved[0] == resolved[1]
    assert resolved[0].e2e_offset == 14
    assert resolved[0].e2e_offset0 == 14


@pytest.mark.parametrize(
    "eligibility_fact",
    ("requires_ws_overlap", "small_biased_candidate"),
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_hybrid_packet_does_not_survive_ineligible_attention_fact(
    dtype: torch.dtype, eligibility_fact: str
) -> None:
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(_HYBRID_PACKET),
            dtype=dtype,
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
            **{eligibility_fact: True},
        )
    assert resolved.exp2_packet == "1x1"


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_hybrid_packet_survives_kv_tile_pruning_with_standard_output(
    dtype: torch.dtype,
) -> None:
    # The KV-tile-pruned masks with a proven three-segment loop run the
    # packet on their unmasked interior (``standard_causal_output`` names
    # them); without that output fact (the document-id mask, an LSE store)
    # the packet canonicalizes away.
    with patch.dict(os.environ, {}, clear=True):
        pruned = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(_HYBRID_PACKET),
            dtype=dtype,
            has_kv_tile_pruning=True,
            standard_causal_output=True,
            fast_math=True,
        )
        plain = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(_HYBRID_PACKET),
            dtype=dtype,
            has_kv_tile_pruning=True,
            fast_math=True,
        )
    assert pruned.exp2_packet == _HYBRID_PACKET
    assert pruned.causal_loop_split
    assert pruned.causal_kv_order == "descending"
    assert plain.exp2_packet == "1x1"


@pytest.mark.parametrize(
    ("head_dim", "dtype", "is_causal", "overrides"),
    (
        pytest.param(64, torch.float16, False, {}, id="dense"),
        pytest.param(128, torch.float16, True, {}, id="hd128"),
        pytest.param(64, torch.bfloat16, True, {}, id="bf16"),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_PIPELINE_FAMILY_KEY: "ws_overlap"},
            id="ws-overlap",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_deep_1cta"},
            id="deep-ring",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta_causal"},
            id="two-cta",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_SOFTMAX_DISC_KEY: False},
            id="whole-row",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_DISC_PIPE_KEY: 1},
            id="serial-disc",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_P_STORE_REP_KEY: 32},
            id="p-store-rep32",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_S_LOAD_REP_KEY: 16},
            id="s-load-rep16",
        ),
        pytest.param(
            64,
            torch.float16,
            True,
            {cute_flash.FLASH_E2E_SCHEDULE_KEY: "xu"},
            id="xu-only",
        ),
    ),
)
def test_degree2_packet_incompatible_schedule_normalizes(
    head_dim: int,
    dtype: torch.dtype,
    is_causal: bool,
    overrides: dict[str, object],
) -> None:
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            head_dim,
            512,
            _manual_config(**overrides),
            dtype=dtype,
            is_causal=is_causal,
            fast_math=True,
        )
    assert resolved.exp2_packet == "1x1"


@pytest.mark.parametrize("packet", tuple(cute_flash._FLASH_EXP2_PACKET_PARAMS))
def test_current_packets_keep_existing_normalization(packet: str) -> None:
    with patch.dict(os.environ, {}, clear=True):
        resolved = cute_flash.resolve_flash_config(
            64,
            512,
            _manual_config(**{cute_flash.FLASH_EXP2_PACKET_KEY: packet}),
            dtype=torch.float16,
            is_causal=True,
        )
    assert resolved.exp2_packet == packet


@pytest.mark.parametrize(
    ("packet", "schedule"),
    (
        (_DEG2_PACKET, "16/6"),
        (_HYBRID_PACKET, "16/8"),
    ),
)
def test_manual_packet_config_spec_is_fixed_not_searched(
    packet: str, schedule: str
) -> None:
    with patch.dict(
        os.environ,
        {"HELION_CUTE_FLASH_EXP2_PACKET": packet},
        clear=True,
    ):
        spec = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 0),
            device=torch.device("cpu"),
            num_sm=148,
        )
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=512,
            dtype=torch.float16,
            block_size_targets={0: 1, 1: 128, 2: 128},
            is_causal=True,
            standard_causal_output=True,
            fast_math=True,
        )

        fragment = spec._flat_fields()[cute_flash.FLASH_EXP2_PACKET_KEY]
        assert isinstance(fragment, EnumFragment)
        assert fragment.choices == (packet,)
        assert fragment.search_choices == (packet,)

        e2e_fragment = spec._flat_fields()[cute_flash.FLASH_E2E_SCHEDULE_KEY]
        assert isinstance(e2e_fragment, EnumFragment)
        assert e2e_fragment.choices == (schedule,)
        assert e2e_fragment.search_choices == (schedule,)
        masked_fragment = spec._flat_fields()[cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY]
        assert isinstance(masked_fragment, EnumFragment)
        assert masked_fragment.choices == (schedule,)
        assert masked_fragment.search_choices == (schedule,)

        config = spec.default_config()
        spec.normalize(config)
        assert config.config[cute_flash.FLASH_EXP2_PACKET_KEY] == packet


def test_dense_degree1_environment_builds_canonical_fragments() -> None:
    env = {
        "HELION_CUTE_FLASH_PIPELINE_FAMILY": "fa4_2cta",
        "HELION_CUTE_FLASH_EXP2_PACKET": _DEG1_PACKET,
    }
    with patch.dict(os.environ, env, clear=True):
        fragments = cute_flash.flash_autotune_fragments(
            64,
            2048,
            standard_dense_output=True,
            fast_math=True,
        )
        nonstandard = cute_flash.flash_autotune_fragments(64, 2048, fast_math=True)
        # Without the fast_math setting the environment's polynomial packet
        # is not a legal value: the surface keeps its exact default and its
        # searched packets (the gate covers the env override too).
        gated = cute_flash.flash_autotune_fragments(
            64,
            2048,
            standard_dense_output=True,
        )

    assert fragments[cute_flash.FLASH_EXP2_PACKET_KEY].search_choices == (_DEG1_PACKET,)
    assert fragments[cute_flash.FLASH_E2E_SCHEDULE_KEY].choices == ("16/8",)
    assert fragments[cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY].choices == ("inherit",)
    assert nonstandard[cute_flash.FLASH_EXP2_PACKET_KEY].choices[0] == "8x2"
    gated_packet = gated[cute_flash.FLASH_EXP2_PACKET_KEY]
    assert isinstance(gated_packet, EnumFragment)
    assert gated_packet.default() == "8x2"
    assert _DEG1_PACKET not in gated_packet.choices
    assert len(gated_packet.search_choices or gated_packet.choices) > 1
    assert gated[cute_flash.FLASH_E2E_SCHEDULE_KEY].choices != ("16/8",)


# ---------------------------------------------------------------------------
# The fast_math gate: the polynomial exp2 packets (an approximation of the
# hardware ex2.approx) reach every flash surface only when the kernel opted
# into the ``fast_math`` setting.
# ---------------------------------------------------------------------------

_RESIDENT_POLYNOMIAL_PACKETS = (
    _CAUSAL_HD128_RESIDENT_PACKET,
    _CAUSAL_HD128_RESIDENT_16X4_PACKET,
    _CAUSAL_HD128_RESIDENT_16X2_PACKET,
)
_SLIDING_WINDOW_PLAN = {
    "has_kv_tile_pruning": True,
    "standard_causal_output": True,
    "has_score_modifiers": True,
    "score_modifier_kinds": (SLIDING_WINDOW_MASK_KIND,),
    "plain_row_body": False,
}
# Every body that offers a polynomial packet: (surface options, the family
# the packets own, the gated packets, the exact packets the surface keeps).
_GATED_SURFACES = (
    pytest.param(
        {"head_dim": 64, "num_kv": 256, "dtype": torch.float16},
        {"standard_dense_output": True},
        "fa4_2cta",
        (_DEG2_PACKET, _DEG1_PACKET, _DEG1_SHORT_PACKET),
        (),
        id="fp16-d64-dense",
    ),
    pytest.param(
        {"head_dim": 64, "num_kv": 512, "dtype": torch.float16},
        {"is_causal": True, "standard_causal_output": True},
        "fa4",
        (_DEG2_PACKET, _HYBRID_PACKET),
        (),
        id="fp16-d64-causal",
    ),
    pytest.param(
        {"head_dim": 64, "num_kv": 512, "dtype": torch.bfloat16},
        {"is_causal": True, "standard_causal_output": True},
        "fa4",
        (_HYBRID_PACKET,),
        (),
        id="bf16-d64-causal",
    ),
    pytest.param(
        {"head_dim": 64, "num_kv": 64, "dtype": torch.bfloat16},
        _SLIDING_WINDOW_PLAN,
        "fa4",
        (_HYBRID_PACKET,),
        (),
        id="bf16-d64-pruned-split",
    ),
    pytest.param(
        {"head_dim": 64, "num_kv": 64, "dtype": torch.float16},
        {**_SLIDING_WINDOW_PLAN, "score_modifier_kinds": (PREFIX_LM_MASK_KIND,)},
        "fa4",
        (_HYBRID_PACKET,),
        (),
        id="fp16-d64-pruned-split",
    ),
    pytest.param(
        {"head_dim": 128, "num_kv": 16, "num_bh": 32, "dtype": torch.bfloat16},
        {"standard_dense_output": True},
        "fa4_2cta",
        (_DEG2_PACKET,),
        (),
        id="bf16-d128-dense",
    ),
    pytest.param(
        {"head_dim": 128, "num_kv": 32, "dtype": torch.bfloat16},
        {"is_causal": True, "standard_causal_output": True},
        "fa4",
        _RESIDENT_POLYNOMIAL_PACKETS,
        (_CAUSAL_HD128_RESIDENT_XU_PACKET,),
        id="bf16-d128-causal",
    ),
    pytest.param(
        {"head_dim": 192, "head_dim_v": 128, "num_kv": 32, "dtype": torch.bfloat16},
        {"is_causal": True, "standard_causal_output": True},
        "fa4",
        _RESIDENT_POLYNOMIAL_PACKETS,
        (_CAUSAL_HD128_RESIDENT_XU_PACKET,),
        id="pair-192-128-causal",
    ),
)


def _active(fragment: object) -> tuple[object, ...]:
    assert isinstance(fragment, EnumFragment)
    choices = fragment.choices
    search = fragment.search_choices
    return tuple(choices) if search is None else tuple(search)


def test_gated_packet_set_is_every_polynomial_packet() -> None:
    """The gate covers exactly the compound packets whose cadence runs the
    polynomial on some pairs: every compound packet but the hardware-only
    resident sibling, whose PASS2 routes no pair to the polynomial."""
    gated = cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
    assert gated == frozenset(cute_flash._FLASH_MANUAL_EXP2_PACKET_PARAMS) - {
        _CAUSAL_HD128_RESIDENT_XU_PACKET
    }
    assert gated == {
        _DEG2_PACKET,
        _HYBRID_PACKET,
        _DEG1_PACKET,
        _DEG1_SHORT_PACKET,
        *_RESIDENT_POLYNOMIAL_PACKETS,
    }
    for packet in cute_flash._FLASH_MANUAL_EXP2_PACKET_PARAMS:
        params = cute_flash._flash_disc_exp2_codegen_params(packet, 8, 2)
        runs_polynomial = params.degree2 or params.degree1_unmasked
        assert runs_polynomial is (
            packet in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
        ), packet
    for plain in cute_flash._FLASH_EXP2_PACKET_PARAMS:
        assert plain not in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
        assert cute_flash._flash_exp2_packet_admitted(plain, False)
    assert not cute_flash._flash_exp2_packet_admitted(_DEG2_PACKET, False)
    assert cute_flash._flash_exp2_packet_admitted(_DEG2_PACKET, True)


@pytest.mark.parametrize(("shape", "plan", "family", "gated", "kept"), _GATED_SURFACES)
def test_polynomial_packets_reach_every_surface_under_fast_math_only(
    shape: dict[str, object],
    plan: dict[str, object],
    family: str,
    gated: tuple[str, ...],
    kept: tuple[str, ...],
) -> None:
    """Fragments (choices and search choices), seeds, the compound overrides,
    the resolver and ``flash_config_from_config`` agree on every body: the
    polynomial packets are offered, seeded and effective under ``fast_math``
    and absent otherwise, when a request for one resolves to the surface's
    exact default packet. The hardware-only resident sibling stays."""
    shape = dict(shape)
    head_dim = cast("int", shape.pop("head_dim"))
    num_kv = cast("int", shape.pop("num_kv"))
    options = {**shape, **plan}
    override_options = {
        key: value
        for key, value in options.items()
        if key
        in (
            "dtype",
            "is_causal",
            "has_kv_tile_pruning",
            "standard_dense_output",
            "standard_causal_output",
            "head_dim_v",
        )
    }
    override_options.setdefault("is_causal", False)
    for fast_math in (False, True):
        fragments = cute_flash.flash_autotune_fragments(
            head_dim, num_kv, fast_math=fast_math, **options
        )
        packet_fragment = fragments[cute_flash.FLASH_EXP2_PACKET_KEY]
        assert isinstance(packet_fragment, EnumFragment)
        default_packet = packet_fragment.default()
        assert default_packet not in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
        for packet in gated:
            assert (packet in packet_fragment.choices) is fast_math, packet
            assert (packet in _active(packet_fragment)) is fast_math, packet
        for packet in kept:
            assert packet in packet_fragment.choices
            assert packet in _active(packet_fragment)
        seeds = cute_flash.flash_attention_seed_configs(
            head_dim, num_kv, fast_math=fast_math, **options
        )
        seeded = {seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) for seed in seeds}
        for packet in gated:
            assert (packet in seeded) is fast_math, packet
        for packet in kept:
            assert packet in seeded
        for packet in gated:
            overrides = cute_flash._flash_compound_exp2_packet_overrides(
                head_dim,
                num_kv,
                {cute_flash.FLASH_EXP2_PACKET_KEY: packet},
                fast_math=fast_math,
                **override_options,
            )
            assert bool(overrides) is fast_math, packet
            if fast_math:
                assert overrides[cute_flash.FLASH_PIPELINE_FAMILY_KEY] == family
            request = {
                cute_flash.FLASH_PIPELINE_FAMILY_KEY: family,
                cute_flash.FLASH_EXP2_PACKET_KEY: packet,
            }
            with patch.dict(os.environ, {}, clear=True):
                resolved = cute_flash.resolve_flash_config(
                    head_dim, num_kv, request, fast_math=fast_math, **options
                )
                reconstructed = cute_flash.flash_config_from_config(
                    request,
                    head_dim,
                    num_kv,
                    fast_math=fast_math,
                    **{
                        key: value
                        for key, value in options.items()
                        if key != "head_dim_v"
                    },
                )
            assert resolved.pipeline_family == family
            if fast_math:
                assert resolved.exp2_packet == packet
            else:
                # The same request without the packet: the exact default of
                # the requested family (``8x2`` on the dense hd64 2CTA body).
                with patch.dict(os.environ, {}, clear=True):
                    plain = cute_flash.resolve_flash_config(
                        head_dim,
                        num_kv,
                        {cute_flash.FLASH_PIPELINE_FAMILY_KEY: family},
                        **options,
                    )
                assert resolved.exp2_packet == plain.exp2_packet
                assert (
                    resolved.exp2_packet not in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
                )
                assert resolved.e2e_schedule == plain.e2e_schedule
            if "head_dim_v" not in options:
                assert reconstructed.exp2_packet == resolved.exp2_packet


@pytest.mark.parametrize("fast_math", (False, True), ids=("default", "fast_math"))
def test_environment_packet_override_follows_the_gate(fast_math: bool) -> None:
    """``HELION_CUTE_FLASH_EXP2_PACKET`` cannot bypass the gate: without the
    setting a polynomial packet from the environment resolves to the exact
    default and the fragment surface is not pinned to it."""
    with patch.dict(
        os.environ, {"HELION_CUTE_FLASH_EXP2_PACKET": _DEG2_PACKET}, clear=True
    ):
        resolved = cute_flash.resolve_flash_config(
            64,
            512,
            None,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=fast_math,
        )
        fragment = cute_flash.flash_autotune_fragments(
            64,
            512,
            dtype=torch.float16,
            is_causal=True,
            standard_causal_output=True,
            fast_math=fast_math,
        )[cute_flash.FLASH_EXP2_PACKET_KEY]
    assert isinstance(fragment, EnumFragment)
    if fast_math:
        assert resolved.exp2_packet == _DEG2_PACKET
        assert fragment.choices == (_DEG2_PACKET,)
    else:
        assert resolved.exp2_packet == "1x1"
        assert fragment.default() == "1x1"
        assert _DEG2_PACKET not in fragment.choices
        assert len(fragment.choices) > 1


def _seed_values(seeds: tuple[helion.Config, ...], **match: object) -> list[dict]:
    return [
        seed.config
        for seed in seeds
        if all(seed.config.get(key) == value for key, value in match.items())
    ]


def test_withheld_packet_seeds_keep_their_structure_on_exact_packets() -> None:
    """Without ``fast_math`` no seed is dropped for its packet alone: each
    polynomial packet's seed keeps the structure the compound overrides pin
    (parent family, the degree-3 cadence of the same period, discounted
    PASS2, descending loop split) on the surface's default packet, the
    resident cadences take the hardware-only sibling, and the measured
    causal hd64 hybrid body and the pruned hybrid source variant keep their
    knobs. The duplicates the resident fold creates are the only count drop."""
    dense = {"dtype": torch.float16, "standard_dense_output": True}
    dense_seeds = {
        fast_math: cute_flash.flash_attention_seed_configs(
            64, 256, fast_math=fast_math, **dense
        )
        for fast_math in (False, True)
    }
    # 34 on this surface: the hillclimb's 29 plus main's explicit
    # standard/resident lowering seeds, plus the single-tile issue-stream
    # seed (the ws body's load warp and extra K ring slot).
    assert len(dense_seeds[False]) == len(dense_seeds[True]) == 34
    for cadence in ("16/6", "16/8", "8/2"):
        matches = _seed_values(
            dense_seeds[False],
            **{
                cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4_2cta",
                cute_flash.FLASH_E2E_SCHEDULE_KEY: cadence,
                cute_flash.FLASH_EXP2_PACKET_KEY: "1x1",
                cute_flash.FLASH_SOFTMAX_DISC_KEY: False,
            },
        )
        assert len(matches) >= 1, cadence
    assert not any(
        seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY)
        in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
        for seed in dense_seeds[False]
    )

    causal = {"dtype": torch.float16, "is_causal": True, "standard_causal_output": True}
    causal_seeds = {
        fast_math: cute_flash.flash_attention_seed_configs(
            64, 512, fast_math=fast_math, **causal
        )
        for fast_math in (False, True)
    }
    # (plus the single-tile issue-stream seed on the causal ws body: load warp,
    # mask phases and the extra K ring slot: 14 -> 15; plus the persistent
    # causal pair's CLC loop form on the fragment defaults and on each of the
    # five measured bodies, with no batch-head count to seed the static
    # loop's whole-grid launch group: 15 -> 21.)
    assert len(causal_seeds[False]) == len(causal_seeds[True]) == 21
    # One item per CTA: the persistent pair's seeds repeat each body below
    # under the CLC loop form.
    split = {
        cute_flash.FLASH_PERSISTENT_KEY: False,
        cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
        cute_flash.FLASH_EXP2_PACKET_KEY: "1x1",
        cute_flash.FLASH_SOFTMAX_DISC_KEY: True,
        cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
        cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "descending",
        cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
    }
    # The degree-2 packet-loop seed's structure (16/6 on both segments) ...
    assert _seed_values(
        causal_seeds[False],
        **{
            **split,
            cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/6",
            cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: "16/6",
        },
    )
    # ... the hybrid packet-loop seed's (16/8) and the measured s4096 hybrid
    # body with its register split, rescale and load-order knobs.
    hybrid_bodies = _seed_values(
        causal_seeds[False],
        **{
            **split,
            cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/8",
            cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: "16/8",
            cute_flash.FLASH_DISC_PIPE_KEY: 2,
        },
    )
    assert len(hybrid_bodies) == 2
    measured = [
        body
        for body in hybrid_bodies
        if body.get(cute_flash.FLASH_SOFTMAX_REGS_KEY) == 200
        and body.get(cute_flash.FLASH_CORR_REGS_KEY) == 64
        and body.get(cute_flash.FLASH_RESCALE_CHUNK_COLS_KEY) == 8
        and body.get(cute_flash.FLASH_RESCALE_THRESHOLD_KEY) == 8.0
        and body.get(cute_flash.FLASH_FIRST_LOAD_ORDER_KEY) == 2
        and body.get(cute_flash.FLASH_EPI_TMA_KEY) is True
        and body.get(cute_flash.FLASH_CAUSAL_SKIP_DEAD_TILE_KEY) is False
    ]
    assert len(measured) == 1
    # Both substitutes carry the whole structure the packet pins, the derived
    # query-slot count included.
    assert all(
        body.get(cute_flash.FLASH_Q_TILE_COUNT_KEY) == 2
        and body.get(cute_flash.FLASH_P_STORE_REP_KEY) == 16
        and body.get(cute_flash.FLASH_S_LOAD_REP_KEY) == 32
        for body in hybrid_bodies
    )
    # The three campaign bodies (4x1, 8x2 and the hybrid structure) are still
    # seeded, as are the fa4 pair bodies and the descending loop split.
    assert _seed_values(
        causal_seeds[False],
        **{
            cute_flash.FLASH_EXP2_PACKET_KEY: "4x1",
            cute_flash.FLASH_S_LOAD_REP_KEY: 16,
        },
    )
    assert _seed_values(
        causal_seeds[False],
        **{cute_flash.FLASH_EXP2_PACKET_KEY: "8x2", cute_flash.FLASH_KV_STAGE_KEY: 7},
    )
    for seed in causal_seeds[False]:
        with patch.dict(os.environ, {}, clear=True):
            resolved = cute_flash.resolve_flash_config(
                64,
                512,
                {k: v for k, v in seed.config.items() if k != "block_sizes"},
                **causal,
            )
        assert resolved.exp2_packet not in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS

    pruned_seeds = {
        fast_math: cute_flash.flash_attention_seed_configs(
            64, 64, dtype=torch.bfloat16, fast_math=fast_math, **_SLIDING_WINDOW_PLAN
        )
        for fast_math in (False, True)
    }
    # 11: the 10 plus the same issue-stream ws_overlap seed (load warp + slot).
    assert len(pruned_seeds[False]) == len(pruned_seeds[True]) == 11
    variant = _seed_values(
        pruned_seeds[False],
        **{
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
            cute_flash.FLASH_EXP2_PACKET_KEY: "1x1",
            cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/8",
            cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY: "16/8",
            cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
            cute_flash.FLASH_FIRST_LOAD_ORDER_KEY: 3,
            cute_flash.FLASH_MMA_INTERLEAVE_KEY: True,
            cute_flash.FLASH_SOFTMAX_DISC_KEY: True,
            cute_flash.FLASH_DISC_PIPE_KEY: 2,
            cute_flash.FLASH_Q_TILE_COUNT_KEY: 2,
        },
    )
    assert len(variant) == 1

    resident = {
        "dtype": torch.bfloat16,
        "is_causal": True,
        "standard_causal_output": True,
    }
    hd128_seeds = {
        fast_math: cute_flash.flash_attention_seed_configs(
            128, 32, fast_math=fast_math, **resident
        )
        for fast_math in (False, True)
    }
    # The three polynomial cadences fold onto the hardware-only sibling, each
    # with the persistent pair's seed on its body (the CLC loop form: no
    # batch-head count here).
    assert len(hd128_seeds[True]) - len(hd128_seeds[False]) == 6
    for persistent in (False, True):
        assert (
            len(
                _seed_values(
                    hd128_seeds[False],
                    **{
                        cute_flash.FLASH_EXP2_PACKET_KEY: _CAUSAL_HD128_RESIDENT_XU_PACKET,
                        cute_flash.FLASH_PERSISTENT_KEY: persistent,
                    },
                )
            )
            == 1
        )
    pair_seeds = {
        fast_math: cute_flash.flash_attention_seed_configs(
            192, 32, head_dim_v=128, fast_math=fast_math, **resident
        )
        for fast_math in (False, True)
    }
    assert len(pair_seeds[True]) - len(pair_seeds[False]) == 5
    staged = _seed_values(
        pair_seeds[False],
        **{
            cute_flash.FLASH_EXP2_PACKET_KEY: _CAUSAL_HD128_RESIDENT_XU_PACKET,
            cute_flash.FLASH_UNEVEN_KV_RING_KEY: True,
            cute_flash.FLASH_O_OVER_Q_KEY: True,
        },
    )
    # The 16/6 structures on the hd128 winner registers and the defaults, the
    # sparse structure on FA4's 192/72 split and at the hint, each now on the
    # hardware-only sibling with its dead phase offsets dropped.
    assert sorted(
        (
            body.get(cute_flash.FLASH_SOFTMAX_REGS_KEY),
            body.get(cute_flash.FLASH_RESCALE_THRESHOLD_KEY),
            body.get(cute_flash.FLASH_WAIT_HINT_KEY),
            body.get(cute_flash.FLASH_CAUSAL_LPT_L2_SHIFT_KEY),
        )
        for body in staged
    ) == sorted(
        [
            (160, 32.0, 0, 0),
            (160, 8.0, 0, 0),
            (192, 8.0, 0, 1),
            (200, 8.0, 10_000_000, 0),
        ]
    )
    for body in staged:
        assert body.get(cute_flash.FLASH_E2E_OFFSET_KEY, 0) == 0
        assert body.get(cute_flash.FLASH_E2E_OFFSET0_KEY, 0) == 0


def _seeds_modulo(seeds: tuple[helion.Config, ...], *dropped: str) -> list[str]:
    return sorted(
        json.dumps(
            {key: value for key, value in seed.config.items() if key not in dropped},
            sort_keys=True,
            default=str,
        )
        for seed in seeds
    )


# Bodies whose fast_math surface offers a polynomial packet (every seed the
# gate withholds has a substitute) ...
_PACKET_SUBSTITUTED_BODIES = (
    pytest.param(
        64,
        256,
        {"dtype": torch.float16, "standard_dense_output": True},
        id="fp16-d64-dense",
    ),
    pytest.param(
        64,
        512,
        {"dtype": torch.float16, "is_causal": True, "standard_causal_output": True},
        id="fp16-d64-causal",
    ),
    pytest.param(
        64,
        512,
        {"dtype": torch.bfloat16, "is_causal": True, "standard_causal_output": True},
        id="bf16-d64-causal",
    ),
    pytest.param(
        64, 64, {"dtype": torch.bfloat16, **_SLIDING_WINDOW_PLAN}, id="bf16-d64-pruned"
    ),
    pytest.param(
        64,
        64,
        {
            "dtype": torch.float16,
            **_SLIDING_WINDOW_PLAN,
            "score_modifier_kinds": (PREFIX_LM_MASK_KIND,),
        },
        id="fp16-d64-prefix",
    ),
    pytest.param(
        128,
        16,
        {"dtype": torch.bfloat16, "num_bh": 32, "standard_dense_output": True},
        id="bf16-d128-dense",
    ),
)
# ... and bodies it offers none to: the pruned hd128 kinds, the document-id
# mask (no static interior), the row lower bound without the standard causal
# output and the small-biased sliding window.
_NEVER_POLYNOMIAL_BODIES = (
    pytest.param(
        128,
        64,
        {"dtype": torch.bfloat16, **_SLIDING_WINDOW_PLAN},
        id="bf16-d128-pruned",
    ),
    pytest.param(
        128,
        64,
        {
            "dtype": torch.float16,
            **_SLIDING_WINDOW_PLAN,
            "score_modifier_kinds": (PREFIX_LM_MASK_KIND,),
        },
        id="fp16-d128-prefix",
    ),
    pytest.param(
        64,
        64,
        {
            "dtype": torch.bfloat16,
            **_SLIDING_WINDOW_PLAN,
            "standard_causal_output": False,
            "score_modifier_kinds": (DOCUMENT_MASK_KIND,),
        },
        id="bf16-d64-document",
    ),
    pytest.param(
        64,
        128,
        {
            "dtype": torch.bfloat16,
            **_SLIDING_WINDOW_PLAN,
            "standard_causal_output": False,
            "score_modifier_kinds": (ROW_KV_BEGIN_MASK_KIND,),
        },
        id="bf16-d64-row-kv-begin",
    ),
    pytest.param(
        128,
        128,
        {
            "dtype": torch.bfloat16,
            **_SLIDING_WINDOW_PLAN,
            "score_modifier_kinds": (ROW_KV_BEGIN_MASK_KIND,),
        },
        id="bf16-d128-row-kv-begin",
    ),
    pytest.param(
        64,
        64,
        {
            "dtype": torch.bfloat16,
            **_SLIDING_WINDOW_PLAN,
            "small_biased_candidate": True,
        },
        id="bf16-d64-small-biased",
    ),
)


@pytest.mark.parametrize(("head_dim", "num_kv", "options"), _PACKET_SUBSTITUTED_BODIES)
def test_default_seeds_are_the_fast_math_seeds_modulo_the_packet(
    head_dim: int, num_kv: int, options: dict[str, object]
) -> None:
    """Without ``fast_math`` the seeds of a body that offers polynomial packets
    differ from the fast_math seeds in the packet value alone: the packet
    loop's seeds, the measured hybrid body and the pruned hybrid variant all
    carry the structure their packet pins on the exact substitute, and no
    seed is added or dropped."""
    with patch.dict(os.environ, {}, clear=True):
        seeds = {
            fast_math: cute_flash.flash_attention_seed_configs(
                head_dim, num_kv, fast_math=fast_math, **{"num_bh": 64, **options}
            )
            for fast_math in (False, True)
        }
    packet_key = cute_flash.FLASH_EXP2_PACKET_KEY
    assert len(seeds[False]) == len(seeds[True])
    assert _seeds_modulo(seeds[False], packet_key) == _seeds_modulo(
        seeds[True], packet_key
    )
    packets = {
        fast_math: {seed.config[packet_key] for seed in seeds[fast_math]}
        for fast_math in (False, True)
    }
    withheld = packets[True] - packets[False]
    assert withheld and withheld <= cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
    assert not packets[False] & cute_flash._FLASH_FAST_MATH_EXP2_PACKETS


@pytest.mark.parametrize(("head_dim", "num_kv", "options"), _NEVER_POLYNOMIAL_BODIES)
def test_bodies_without_polynomial_packets_seed_alike_with_and_without_fast_math(
    head_dim: int, num_kv: int, options: dict[str, object]
) -> None:
    """A body the fast_math surface offers no polynomial packet to seeds the
    same list with and without the setting: the substitutes stand in for
    withheld packets only, so the pruned hybrid variant is not seeded where
    the hybrid packet was never eligible (hd128, the document-id mask)."""
    packet_key = cute_flash.FLASH_EXP2_PACKET_KEY
    with patch.dict(os.environ, {}, clear=True):
        for fast_math in (True, False):
            fragment = cute_flash.flash_autotune_fragments(
                head_dim, num_kv, fast_math=fast_math, **{"num_bh": 64, **options}
            )[packet_key]
            assert not set(_active(fragment)) & cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
        seeds = {
            fast_math: cute_flash.flash_attention_seed_configs(
                head_dim, num_kv, fast_math=fast_math, **{"num_bh": 64, **options}
            )
            for fast_math in (False, True)
        }
    assert [seed.config for seed in seeds[False]] == [
        seed.config for seed in seeds[True]
    ]


@pytest.mark.parametrize("is_causal", (True, False), ids=("causal", "dense"))
def test_sm103_target_seeds_fall_back_to_exact_packets_without_fast_math(
    is_causal: bool,
) -> None:
    """The sm_103 tables are written against polynomial packets (the causal
    template against the degree-2 packet, the dense rows against the short
    degree-1 one). Without ``fast_math`` the target seed keeps the table's
    structure on the exact default packet and the policy widening at the end
    of ``flash_autotune_fragments`` never re-admits the polynomial packet; with
    it the tables are seeded as written."""
    num_kv = 512 if is_causal else 256
    options = {
        "dtype": torch.float16,
        "is_causal": is_causal,
        "standard_dense_output": not is_causal,
        "standard_causal_output": is_causal,
        "target_device_capability": (10, 3),
    }
    table_packet = _DEG2_PACKET if is_causal else _DEG1_SHORT_PACKET
    target_seeds: dict[bool, helion.Config] = {}
    for fast_math in (False, True):
        fragment = cute_flash.flash_autotune_fragments(
            64, num_kv, fast_math=fast_math, **options
        )[cute_flash.FLASH_EXP2_PACKET_KEY]
        assert isinstance(fragment, EnumFragment)
        assert (table_packet in fragment.choices) is fast_math
        # The compiler seeds the complete template union of the target; select
        # the row of this length (``_policy_template_seed``).
        seed = _policy_template_seed(
            num_kv, is_causal=is_causal, capability=(10, 3), fast_math=fast_math
        )
        assert seed is not None
        target_seeds[fast_math] = seed
        if fast_math:
            assert seed.config[cute_flash.FLASH_EXP2_PACKET_KEY] == table_packet
            continue
        seeds = cute_flash.flash_attention_seed_configs(
            64, num_kv, fast_math=fast_math, **options
        )
        assert seed in seeds
        assert not any(
            candidate.config.get(cute_flash.FLASH_EXP2_PACKET_KEY)
            in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
            for candidate in seeds
        )
        if is_causal:
            # The template's structure: fa4, the 16/6 cadence, the three-deep
            # PASS2, the descending split, the TMA store and the row's ring.
            assert seed.config[cute_flash.FLASH_EXP2_PACKET_KEY] == "1x1"
            assert seed.config[cute_flash.FLASH_PIPELINE_FAMILY_KEY] == "fa4"
            assert seed.config[cute_flash.FLASH_E2E_SCHEDULE_KEY] == "16/6"
            assert seed.config[cute_flash.FLASH_DISC_PIPE_KEY] == 3
            assert seed.config[cute_flash.FLASH_KV_STAGE_KEY] == 8
            assert seed.config[cute_flash.FLASH_EPI_TMA_KEY] is True
            assert seed.config[cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY] is True
            assert seed.config[cute_flash.FLASH_CAUSAL_KV_ORDER_KEY] == "descending"
            assert seed.config[cute_flash.FLASH_SOFTMAX_REGS_KEY] == 200
            # The knobs the degree-2 packet implied follow the exact packet:
            # the resident-native route pinned the staggered walk off for the
            # polynomial packet, so the substitute takes the surface's default
            # (on, the ring is deep enough), and the masked 16/6 cadence, equal
            # to the main one, normalizes to ``inherit``.
            assert seed.config[cute_flash.FLASH_CAUSAL_STAGGER_KEY] is True
            assert seed.config[cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY] == "inherit"
        else:
            # The dense row's structure on the pinned-2CTA surface's default
            # packet: the 8/2 cadence, the single-slot handoff, the 160-wide
            # KV tile and the whole-row sum.
            assert seed.config[cute_flash.FLASH_EXP2_PACKET_KEY] == "8x2"
            assert seed.config[cute_flash.FLASH_PIPELINE_FAMILY_KEY] == "fa4_2cta"
            assert seed.config[cute_flash.FLASH_E2E_SCHEDULE_KEY] == "8/2"
            assert seed.config[cute_flash.FLASH_STAT_TRANSPORT_KEY] == "single"
            assert seed.config[cute_flash.FLASH_KV_TILE_N_KEY] == 160
            assert seed.config[cute_flash.FLASH_SP_ROW_SUM_KEY] == "whole"
            assert seed.config[cute_flash.FLASH_SOFTMAX_DISC_KEY] is False
        # The seed equals its normalized form on the target.
        spec = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 3),
            device=torch.device("cpu"),
            num_sm=148,
        )
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=64,
            num_kv=num_kv,
            dtype=torch.float16,
            block_size_targets={0: 1, 1: 128, 2: 128},
            is_causal=is_causal,
            standard_dense_output=not is_causal,
            standard_causal_output=is_causal,
        )
        normalized = helion.Config(**seed.config)
        spec.normalize(normalized)
        assert all(
            normalized.config[key] == value for key, value in seed.config.items()
        )
    # The substitute is the table with the packet swapped and nothing else
    # but the knobs that packet implied.
    differing = {
        key
        for key in set(target_seeds[True].config) | set(target_seeds[False].config)
        if target_seeds[True].config.get(key) != target_seeds[False].config.get(key)
    }
    assert differing == (
        {
            cute_flash.FLASH_EXP2_PACKET_KEY,
            cute_flash.FLASH_CAUSAL_STAGGER_KEY,
            cute_flash.FLASH_MASKED_E2E_SCHEDULE_KEY,
        }
        if is_causal
        else {cute_flash.FLASH_EXP2_PACKET_KEY}
    )


@pytest.mark.parametrize(
    ("head_dim", "dtype", "is_causal", "packet", "family"),
    (
        (64, torch.float16, False, _DEG2_PACKET, "fa4_2cta"),
        (64, torch.float16, False, _DEG1_SHORT_PACKET, "fa4_2cta"),
        (64, torch.float16, True, _HYBRID_PACKET, "fa4"),
        (128, torch.bfloat16, True, _CAUSAL_HD128_RESIDENT_PACKET, "fa4"),
    ),
    ids=("deg2", "deg1-corr10", "hybrid", "resident"),
)
def test_pinned_polynomial_config_needs_the_fast_math_spec(
    head_dim: int,
    dtype: torch.dtype,
    is_causal: bool,
    packet: str,
    family: str,
) -> None:
    """A saved config carrying a polynomial packet is rejected by the config
    spec of a kernel without ``fast_math`` (``InvalidConfig``) and accepted,
    with the packet's cadence pinned, by the spec of one with it."""
    config = helion.Config(
        block_sizes=[1, 128, 128],
        **{
            cute_flash.FLASH_PIPELINE_FAMILY_KEY: family,
            cute_flash.FLASH_EXP2_PACKET_KEY: packet,
        },
    )
    specs = {}
    for fast_math in (False, True):
        spec = ConfigSpec(
            backend=CuteBackend(),
            target_device_capability=(10, 0),
            device=torch.device("cpu"),
            num_sm=148,
        )
        for block_id, size_hint in enumerate((1, 128, 128)):
            spec.block_sizes.append(
                BlockSizeSpec(block_id=block_id, size_hint=size_hint)
            )
        enable_cute_flash_search(
            spec,
            head_dim=head_dim,
            num_kv=512,
            dtype=dtype,
            block_size_targets={0: 1, 1: 128, 2: 128},
            is_causal=is_causal,
            standard_dense_output=not is_causal,
            standard_causal_output=is_causal,
            fast_math=fast_math,
        )
        assert spec._cute_flash_fast_math is fast_math
        specs[fast_math] = spec
    # The spec's resolver withholds the packet on its own, ahead of the
    # fragment-choice check normalization applies.
    pinned = {
        key: value for key, value in config.config.items() if key != "block_sizes"
    }
    with patch.dict(os.environ, {}, clear=True):
        resolved = {
            fast_math: _resolve_cute_flash_config(specs[fast_math], pinned)
            for fast_math in (False, True)
        }
    assert resolved[True].exp2_packet == packet
    assert resolved[False].exp2_packet not in cute_flash._FLASH_FAST_MATH_EXP2_PACKETS
    with pytest.raises(helion.exc.InvalidConfig, match=packet):
        specs[False].normalize(helion.Config(**config.config))
    normalized = helion.Config(**config.config)
    specs[True].normalize(normalized)
    assert normalized.config[cute_flash.FLASH_EXP2_PACKET_KEY] == packet
    assert normalized.config[
        cute_flash.FLASH_E2E_SCHEDULE_KEY
    ] == cute_flash._flash_manual_exp2_packet_schedule_name(packet)
    assert normalized.config[cute_flash.FLASH_PIPELINE_FAMILY_KEY] == family


def test_polynomial_packets_on_the_kernels_require_fast_math() -> None:
    """End to end through the device IR: the bound kernel's surface records
    the setting (``ConfigSpec._cute_flash_fast_math``); without it a pinned
    polynomial config is invalid, with it the polynomial pass is emitted and
    stays within the output's tolerance."""
    torch.manual_seed(110)
    q, k, v = (
        torch.randn(1, 1, 32_768, 64, dtype=torch.float16, device=DEVICE)
        for _ in range(3)
    )
    dense_config = next(
        seed.config
        for seed in cute_flash.flash_attention_seed_configs(
            64,
            256,
            dtype=torch.float16,
            standard_dense_output=True,
            fast_math=True,
        )
        if seed.config.get(cute_flash.FLASH_EXP2_PACKET_KEY) == _DEG2_PACKET
    )
    bound = _dense_attention_output.bind((q, k, v))
    assert not bound.config_spec._cute_flash_fast_math
    with pytest.raises(helion.exc.InvalidConfig, match=_DEG2_PACKET):
        bound.set_config(helion.Config(**dense_config))
    fast = _dense_attention_output_fast_math.bind((q, k, v))
    assert fast.config_spec._cute_flash_fast_math
    active = helion.Config(**dense_config)
    fast.set_config(active)
    assert "degree2=True" in fast.to_code(active)
    out = fast(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.05, rtol=0.02)

    hybrid_config = _hybrid_runtime_config()
    causal = _causal_attention_output.bind((q, k, v))
    with pytest.raises(helion.exc.InvalidConfig, match=_HYBRID_PACKET):
        causal.set_config(helion.Config(**hybrid_config))
    fast_causal = _causal_attention_output_fast_math.bind((q, k, v))
    active = helion.Config(**hybrid_config)
    fast_causal.set_config(active)
    code = fast_causal.to_code(active)
    assert "degree1=True" in code
    assert "degree2=True" in code
    out = fast_causal(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0.05, rtol=0.02)
