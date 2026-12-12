"""Tests for custom literal, unscaled, and runtime softmax scales in CuTe flash attention."""

from __future__ import annotations

import math

import pytest
import torch

import helion
from helion._compiler.cute import cute_flash
from helion._compiler.cute.analysis import attention_match as _attention_match
from helion._compiler.cute.attention_plan import TENSOR_BIAS_KIND
from helion._compiler.cute.attention_plan import AttentionScoreModifier
from helion._compiler.cute.attention_plan import AttentionScorePlan
from helion._compiler.cute.attention_plan import FlexKvWalk
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_flash_kernels import flash_causal_unscaled_exp2
from helion._testing.cute_flash_kernels import flash_runtime_scale_exp2
from helion._testing.cute_flash_kernels import flash_unscaled_exp2
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True, backend="cute", fast_math=True)
def _attn_pre_dot_literal_scale_exp2(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    scale: hl.constexpr,
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    assert n_dim == v_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = scale
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q_tile = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            q_scaled = q_tile * qk_scale
            k_tile = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q_scaled, k_tile.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v_tile = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(v_tile.dtype), v_tile)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(static_shapes=True, backend="cute", fast_math=True)
def _attn_post_dot_literal_scale_exp2(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    scale: hl.constexpr,
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    assert n_dim == v_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = scale
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q_tile = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            k_tile = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q_tile, k_tile.transpose(1, 2), torch.float32) * qk_scale
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v_tile = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(v_tile.dtype), v_tile)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(static_shapes=True, backend="cute", fast_math=True)
def _attn_biased_custom_scale_exp2(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    bias_in: torch.Tensor,
    scale: hl.constexpr,
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    assert n_dim == v_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    b_view = bias_in.reshape([-1, m_dim, n_dim])
    out = torch.empty_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q_tile = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            k_tile = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q_tile, k_tile.transpose(1, 2), torch.float32) * scale
            qk = qk + b_view[tile_b, tile_m, tile_n]
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v_tile = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(v_tile.dtype), v_tile)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(static_shapes=True, backend="cute", fast_math=True)
def _attn_unscaled_sentinel_start(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    assert n_dim == v_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q_tile = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            k_tile = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q_tile, k_tile.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v_tile = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(v_tile.dtype), v_tile)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


def _match_pattern(
    bound: helion.runtime.BoundKernel,
) -> _attention_match.AttentionSoftmaxPattern | None:
    graphs = [
        g
        for g in bound.host_function.device_ir.graphs
        if isinstance(g, ForLoopGraphInfo) and len(g.block_ids) == 1
    ]
    assert len(graphs) == 1
    with bound.env, bound.host_function:
        return _attention_match._attention_softmax_pattern_head_dim(
            graphs[0].graph, kv_block_id=graphs[0].block_ids[0]
        )


def _qkv(b: int = 128, s: int = 2048, d: int = 128) -> tuple[torch.Tensor, ...]:
    return tuple(torch.empty((b, s, d), dtype=torch.bfloat16) for _ in range(3))


def test_unscaled_custom_literal_and_runtime_scales_unlock_standard_dense_seeds() -> (
    None
):
    """Unscaled ``exp2``, pre-dot ``scale=1.0``, post-dot muP ``1/D``, standard
    ``1/sqrt(D)`` snap, and dense ``runtime_scale`` kernels all match tcgen05
    flash attention with ``standard_dense_output=True`` and emit ``xu`` and
    ``deg2_16x6`` ``fa4_2cta`` schedules."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(128, 2048, 128)
        cases = (
            (flash_unscaled_exp2, (q, k, v), 1.0, False),
            (_attn_pre_dot_literal_scale_exp2, (q, k, v, 1.0), 1.0, False),
            (
                _attn_post_dot_literal_scale_exp2,
                (q, k, v, 1.0 / 128.0),
                1.0 / 128.0,
                False,
            ),
            (_attn_post_dot_literal_scale_exp2, (q, k, v, 4.0), 4.0, False),
            (
                _attn_pre_dot_literal_scale_exp2,
                (q, k, v, 1.44269504 / math.sqrt(128.0)),
                math.log2(math.e) / math.sqrt(128.0),
                False,
            ),
            (flash_runtime_scale_exp2, (q, k, v, 1.0), 1.0, True),
        )
        for kernel, args, expected_log2, expect_rt in cases:
            bound = kernel._bind_isolated(args)
            pattern = _match_pattern(bound)
            assert pattern is not None
            plan = pattern.score_plan
            assert math.isclose(plan.qk_scale_log2, expected_log2, rel_tol=1e-9)
            assert (plan.runtime_scale is not None) == expect_rt
            assert cute_flash._standard_dense_score_plan_supported(plan)
            assert bound.config_spec._cute_flash_standard_dense_output

            seeds = [
                cfg
                for _, cfg in ConfigGeneration(
                    bound.config_spec
                ).seed_flat_config_pairs()
            ]
            assert any(c.config.get("cute_flash_e2e_schedule") == "xu" for c in seeds)
            deg2_seed = next(
                (
                    c
                    for c in seeds
                    if c.config.get("cute_flash_exp2_packet") == "deg2_16x6"
                ),
                None,
            )
            assert deg2_seed is not None
            code = bound.to_code(deg2_seed)
            assert "_flash_scale_log2" in code
            if expect_rt:
                assert "'scale_idx':" in code
                assert "scale_log2_multiplier" in code


def test_custom_scale_causal_unlocks_standard_causal_output() -> None:
    """Unscaled causal ``exp2`` matches with ``standard_causal_output=True``
    and renders a causal ``tcgen05`` flash schedule."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(32, 2048, 128)
        bound = flash_causal_unscaled_exp2._bind_isolated((q, k, v))
        pattern = _match_pattern(bound)
        assert pattern is not None
        plan = pattern.score_plan
        assert math.isclose(plan.qk_scale_log2, 1.0, rel_tol=1e-9)
        assert cute_flash._standard_causal_score_plan_supported(plan)
        assert bound.config_spec._cute_flash_standard_causal_output
        code = bound.to_code(bound.config_spec.default_config())
        assert "_flash_scale_log2" in code


def test_custom_scale_tensor_bias_emits_converted_bias_scale() -> None:
    """A biased kernel at custom literal scale ``0.25`` converts the additive
    bias into raw-QK units via ``score_bias_scale = 1 / 0.25 = 4.0``."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(8, 512, 64)
        bias = torch.empty((8, 512, 512), dtype=torch.bfloat16)
        bound = _attn_biased_custom_scale_exp2._bind_isolated((q, k, v, bias, 0.25))
        pattern = _match_pattern(bound)
        assert pattern is not None
        plan = pattern.score_plan
        assert math.isclose(plan.qk_scale_log2, 0.25, rel_tol=1e-9)
        assert len(plan.tensor_biases) == 1
        code = bound.to_code(bound.config_spec.default_config())
        assert "'score_bias_scale': 4.0" in code
        # A custom scale below 1/sqrt(head_dim) would amplify additive bias
        # factors past the standard-scale ratio and must decline.
        small_bound = _attn_biased_custom_scale_exp2._bind_isolated(
            (q, k, v, bias, 0.0625)
        )
        assert _match_pattern(small_bound) is None


def test_literal_scale_flex_dense_keeps_standard_dense_support() -> None:
    """Literal-scale ``flex_dense`` plans (``is_flex=True``,
    ``flex_envelope=False``, ``scale_arg=None``) stay admitted by
    ``_standard_dense_score_plan_supported``, while flex runtime ``scale_arg``
    plans remain excluded."""
    walk = FlexKvWalk(
        part_cnt_name="pc",
        part_idx_name="pi",
        full_cnt_name="fc",
        full_idx_name="fi",
        q_block=128,
        kv_block=512,
        table_batch=1,
        table_heads=1,
        trivial=True,
    )
    lit_flex = AttentionScorePlan(
        head_dim=64,
        qk_scale_log2=math.log2(math.e) / 8.0,
        q_seq=512,
        kv_seq=512,
        kv_walk=walk,
        flex_dense=True,
    )
    rt_flex = AttentionScorePlan(
        head_dim=64,
        qk_scale_log2=math.log2(math.e),
        q_seq=512,
        kv_seq=512,
        kv_walk=walk,
        scale_arg="scale",
        flex_dense=True,
    )
    assert lit_flex.is_flex and lit_flex.flex_dense and not lit_flex.flex_envelope
    assert rt_flex.is_flex and rt_flex.flex_dense and not rt_flex.flex_envelope
    assert cute_flash._standard_dense_score_plan_supported(lit_flex)
    assert not cute_flash._standard_dense_score_plan_supported(rt_flex)


@pytest.mark.parametrize(
    "bad_scale", [0.0, -0.5, float("inf"), 2.0**-11, 1.5, 15.999999046325684, 32.0]
)
def test_nonpositive_nonfinite_and_out_of_range_literal_scales_decline(
    bad_scale: float,
) -> None:
    """Non-positive, non-finite, and extreme out-of-range literal scales
    decline the flash attention matcher."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(4, 256, 64)
        bound = _attn_post_dot_literal_scale_exp2._bind_isolated((q, k, v, bad_scale))
        assert _match_pattern(bound) is None


def test_small_pre_dot_scale_below_standard_declines() -> None:
    """A pre-dot literal scale smaller than ``1 / sqrt(head_dim)`` declines so
    moving scaling past ``Q @ K^T`` never widens fp32 dot overflow."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(4, 256, 64)
        bound = _attn_pre_dot_literal_scale_exp2._bind_isolated((q, k, v, 0.0625))
        assert _match_pattern(bound) is None


def test_unscaled_sentinel_start_declines_flash_surface() -> None:
    """Finite sentinel starts (``-1e30``) stay restricted to standard /
    runtime-scale plans so custom literal scales do not widen
    ``cute-flash-sentinel-start-taken-for-minus-inf``."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(4, 256, 64)
        bound = _attn_unscaled_sentinel_start._bind_isolated((q, k, v))
        assert not bound.config_spec._cute_flash_standard_dense_output
        assert (
            "cute_flash_pipeline_family"
            not in bound.config_spec.default_config().config
        )


def test_small_biased_body_stays_guarded_to_standard_inv_sqrt_d() -> None:
    """The small-biased seq=128 SIMT body hardcodes ``1 / sqrt(head_dim)``
    and keeps rejecting custom literal scales."""
    bias = (
        AttentionScoreModifier(kind=TENSOR_BIAS_KIND, scale_log2=math.log2(math.e)),
    )
    std_plan = AttentionScorePlan(
        head_dim=64,
        qk_scale_log2=math.log2(math.e) / 8.0,
        modifiers=bias,
    )
    custom_plan = AttentionScorePlan(
        head_dim=64,
        qk_scale_log2=math.log2(math.e),
        modifiers=bias,
    )
    assert cute_flash._small_biased_attention_score_plan_supported(
        std_plan,
        seq=128,
        head_dim=64,
        io_dtype=torch.bfloat16,
        has_lse=False,
        bias_arg_count=1,
    )
    assert not cute_flash._small_biased_attention_score_plan_supported(
        custom_plan,
        seq=128,
        head_dim=64,
        io_dtype=torch.bfloat16,
        has_lse=False,
        bias_arg_count=1,
    )


@pytest.mark.parametrize("bad_log2", [0.0, -0.5, float("inf"), float("nan")])
def test_peeled_positive_scale_rejects_nonpositive_and_nonfinite(
    bad_log2: float,
) -> None:
    plan = AttentionScorePlan(head_dim=64, qk_scale_log2=bad_log2)
    assert not cute_flash._standard_dense_score_plan_supported(plan)


@helion.kernel(static_shapes=True, backend="cute", fast_math=True)
def _attn_unscaled_natural_exp(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
) -> torch.Tensor:
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    assert n_dim == v_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q_tile = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            k_tile = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q_tile, k_tile.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            l_ij = torch.sum(p, -1)
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v_tile = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(v_tile.dtype), v_tile)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


def test_unscaled_natural_exp_declines() -> None:
    """Custom non-standard literals require ``exp2`` power-of-two scales, so
    unscaled natural ``torch.exp`` declines."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = _qkv(4, 256, 64)
        bound = _attn_unscaled_natural_exp._bind_isolated((q, k, v))
        assert _match_pattern(bound) is None


def test_custom_and_runtime_scale_disable_probability_log2_shift_on_gb300_fp16() -> (
    None
):
    """On GB300 fp16 D=64 (``S=32768``, ``num_kv=256``), the standard-scale
    control folds ``probability_log2_shift = 7`` into its centering constant,
    while both custom power-of-two literal and dense ``runtime_scale`` plans
    keep ``effective_probability_log2_shift = 0`` so their centering constant
    stays unshifted ``(0.0 - flash_row_max_safe) * _flash_scale_log2``."""
    with gb300_target(), patch_target_facts(num_sm=148):
        q, k, v = (torch.empty((1, 32768, 64), dtype=torch.float16) for _ in range(3))
        ctrl_bound = _attn_pre_dot_literal_scale_exp2._bind_isolated(
            (q, k, v, 1.44269504 / 8.0)
        )
        ctrl_seeds = [
            cfg
            for _, cfg in ConfigGeneration(
                ctrl_bound.config_spec
            ).seed_flat_config_pairs()
        ]
        # The first GB300 fp16 FA4 2-CTA seed emits the shifted constant.
        shifted_cfg = ctrl_seeds[0]
        assert "cutlass.Float32(7.0) - flash_row_max_safe" in ctrl_bound.to_code(
            shifted_cfg
        )

        for label, bound in (
            ("custom_literal", flash_unscaled_exp2._bind_isolated((q, k, v))),
            (
                "runtime_scale",
                flash_runtime_scale_exp2._bind_isolated((q, k, v, 1.0)),
            ),
        ):
            cfg = helion.Config.from_dict(dict(shifted_cfg.config))
            bound.config_spec.normalize(cfg, _fix_invalid=True)
            code = bound.to_code(cfg)
            assert "cutlass.Float32(7.0) - flash_row_max_safe" not in code, label
            assert "(0.0 - flash_row_max_safe) * _flash_scale_log2" in code, label
