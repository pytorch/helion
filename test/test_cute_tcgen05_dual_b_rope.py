"""Head-batched split-half RoPE epilogue tests on dual-B tcgen05.

Covers CPU codegen (CtaGroup.TWO 256x{32,64}x{64,128} static + CLC, 1-CTA
decode M=16/128 + batched split-K tile count, deduplicated 2-D cos/sin aux
loads with pre-wait hoisting on full tiles and predicated reads on partial-M
2-CTA tiles like M=384, batched interleaved [M, H, J, 2] TMA store),
rejection/fallback invariants (non-unit head block, shifted aux loads,
oversized output, non-16B-aligned slot weights, extra atomic side effects
declining dual-B, misaligned output view falling back cleanly), and SM10x hardware
accuracy across D=64/128/256, M=384 partial-M 2-CTA, 1-CTA M=16 edge +
split-K, and misaligned output fallback.
"""

from __future__ import annotations

import math
import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl
from helion.runtime.cute.plan_facts import Tcgen05StaticTensorMap

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _tensor_map_layout(t: torch.Tensor) -> tuple[tuple[int, bool, int], ...]:
    eb = t.element_size()
    return tuple(
        (s, st == 1, st * eb) for s, st in zip(t.shape, t.stride(), strict=True)
    )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _qk_proj_rope(
    x: torch.Tensor,
    w4: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out4: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m, tile_j in hl.tile([h, m, j], block_size=[1, None, None]):
        acc_e = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, tile_j, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, tile_j, 1, tile_k].T)
        x1 = acc_e.to(x.dtype).to(torch.float32)
        x2 = acc_o.to(x.dtype).to(torch.float32)
        c = cos[tile_m, tile_j].to(torch.float32)
        s = sin[tile_m, tile_j].to(torch.float32)
        out4[tile_m, tile_h.begin, tile_j, 0] = (x1 * c - x2 * s).to(x.dtype)
        out4[tile_m, tile_h.begin, tile_j, 1] = (x1 * s + x2 * c).to(x.dtype)
    return out4


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_slot3_axis0(x: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, i, _ = w3.size()
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, w3[0, tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, w3[1, tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        out[tile_m, tile_i] = (
            torch.nn.functional.silu(g.to(torch.float32)).to(x.dtype).to(torch.float32)
            * u.to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _unbatched_pair_rot(
    x: torch.Tensor,
    w3: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out3: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    j, _, _ = w3.size()
    for tile_m, tile_j in hl.tile([m, j]):
        acc_e = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w3[tile_j, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w3[tile_j, 1, tile_k].T)
        x1 = acc_e.to(x.dtype).to(torch.float32)
        x2 = acc_o.to(x.dtype).to(torch.float32)
        c = cos[tile_m, tile_j].to(torch.float32)
        s = sin[tile_m, tile_j].to(torch.float32)
        out3[tile_m, tile_j, 0] = (x1 * c - x2 * s).to(x.dtype)
        out3[tile_m, tile_j, 1] = (x1 * s + x2 * c).to(x.dtype)
    return out3


@helion.kernel(static_shapes=True, autotune_effort="none")
def _qk_proj_rope_head_block2(
    x: torch.Tensor,
    w4: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out4: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m, tile_j in hl.tile([h, m, j], block_size=[2, None, None]):
        acc_e = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, tile_j, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, tile_j, 1, tile_k].T)
        x1 = acc_e.to(x.dtype).to(torch.float32)
        x2 = acc_o.to(x.dtype).to(torch.float32)
        c = cos[tile_m, tile_j].to(torch.float32)
        s = sin[tile_m, tile_j].to(torch.float32)
        out4[tile_m, tile_h.begin, tile_j, 0] = (x1 * c - x2 * s).to(x.dtype)
        out4[tile_m, tile_h.begin, tile_j, 1] = (x1 * s + x2 * c).to(x.dtype)
    return out4


@helion.kernel(static_shapes=True, autotune_effort="none")
def _qk_proj_rope_shifted_aux(
    x: torch.Tensor,
    w4: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out4: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m, tile_j in hl.tile([h, m, j], block_size=[1, None, None]):
        acc_e = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, tile_j, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, tile_j, 1, tile_k].T)
        x1 = acc_e.to(x.dtype).to(torch.float32)
        x2 = acc_o.to(x.dtype).to(torch.float32)
        c = cos[tile_m.index + 1, tile_j].to(torch.float32)
        s = sin[tile_m, tile_j].to(torch.float32)
        out4[tile_m, tile_h.begin, tile_j, 0] = (x1 * c - x2 * s).to(x.dtype)
        out4[tile_m, tile_h.begin, tile_j, 1] = (x1 * s + x2 * c).to(x.dtype)
    return out4


@helion.kernel(static_shapes=True, autotune_effort="none")
def _qk_proj_rope_with_atomic(
    x: torch.Tensor,
    w4: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out4: torch.Tensor,
    counter: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m, tile_j in hl.tile([h, m, j], block_size=[1, None, None]):
        acc_e = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, tile_j, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, tile_j, 1, tile_k].T)
        x1 = acc_e.to(x.dtype).to(torch.float32)
        x2 = acc_o.to(x.dtype).to(torch.float32)
        c = cos[tile_m, tile_j].to(torch.float32)
        s = sin[tile_m, tile_j].to(torch.float32)
        out4[tile_m, tile_h.begin, tile_j, 0] = (x1 * c - x2 * s).to(x.dtype)
        out4[tile_m, tile_h.begin, tile_j, 1] = (x1 * s + x2 * c).to(x.dtype)
        hl.atomic_add(counter, [0], 1)
    return out4


@helion.kernel(static_shapes=True)
def _unbatched_pair_rot_mutated_aux(
    x: torch.Tensor,
    w3: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out3: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    j = w3.size(0)
    for tile_m, tile_j in hl.tile([m, j]):
        acc_e = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w3[tile_j, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w3[tile_j, 1, tile_k].T)
        c = cos[tile_m, tile_j].to(torch.float32)
        cos[tile_m, tile_j] = hl.zeros([tile_m, tile_j], dtype=cos.dtype)
        s = sin[tile_m, tile_j].to(torch.float32)
        out3[tile_m, tile_j, 0] = (acc_e * c - acc_o * s).to(out3.dtype)
        out3[tile_m, tile_j, 1] = (acc_e * s + acc_o * c).to(out3.dtype)
    return out3


def _ref_rope(
    x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, d: int
) -> torch.Tensor:
    m = x.size(0)
    n = w.size(0)
    y = x @ w.t()
    t = y.view(m, n // d, d // 2, 2).float()
    c = cos.float()[:, None, :]
    s = sin.float()[:, None, :]
    x1, x2 = t[..., 0], t[..., 1]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).view(m, n).to(x.dtype)


@pytest.mark.parametrize(
    ("m", "n", "k", "d", "expect_bm"),
    [
        (4096, 4096, 4096, 128, 256),
        (4096, 2048, 2048, 64, 256),
        (128, 4096, 4096, 256, 128),
        (16, 4096, 4096, 128, 128),
    ],
)
def test_dual_b_rope_codegen_and_seeds(
    m: int, n: int, k: int, d: int, expect_bm: int
) -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        h = n // d
        x = torch.empty(m, k, dtype=torch.bfloat16)
        w4 = torch.empty(h, d // 2, 2, k, dtype=torch.bfloat16)
        cos = torch.empty(m, d // 2, dtype=torch.bfloat16)
        sin = torch.empty(m, d // 2, dtype=torch.bfloat16)
        out4 = torch.empty(m, h, d // 2, 2, dtype=torch.bfloat16)
        bound = _qk_proj_rope._bind_isolated((x, w4, cos, sin, out4))
        tc = bound.config_spec._cute_tcgen05_config
        assert tc.search_enabled
        assert tc.dual_b_count == 2
        assert tc.dual_b_has_preact
        assert tc.dual_b_interleaved_only
        seeds = bound.config_spec.compiler_seed_configs
        assert seeds
        s0 = seeds[0]
        assert s0.config["block_sizes"][0] == expect_bm
        assert s0.config["tcgen05_cluster_m"] == 2
        if expect_bm == 128:
            assert s0.config["tcgen05_cta_group"] == "two"
        src = bound.to_triton_code(s0)
        assert "'rhs_slot_axis': 2" in src
        assert "'d_interleaved_pair': True" in src
        assert "'d_leading_passthrough': True" in src
        assert "tcgen05_dual_t2r" in src
        assert "CtaGroup.TWO" in src
        if expect_bm == 128:
            assert "'use_2cta_instrs': True" in src
            assert "tcgen05_dual_t2r_pair" in src
            assert "tcgen05_dual_sXchg" in src
            assert "cute.autovec_copy" in src
        # Verify cos and sin are each loaded once per subtile (deduplicated).
        assert "tcgen05_dual_rAux_aux_0" in src
        assert "tcgen05_dual_rAux_aux_1" in src
        assert "tcgen05_dual_rAux_aux_2" not in src
        # Verify CLC and bk=128 2-CTA seeds render cleanly on prefill.
        if expect_bm == 256 and d == 128:
            clc_seed = next(
                s
                for s in seeds
                if s.config.get("tcgen05_persistence_model") == "clc_persistent"
            )
            bk128_seed = next(s for s in seeds if s.config["block_sizes"][2] == 128)
            src_clc = bound.to_triton_code(clc_seed)
            assert "clc_response" in src_clc and "tcgen05_dual_t2r" in src_clc
            src_bk128 = bound.to_triton_code(bk128_seed)
            assert "CtaGroup.TWO" in src_bk128 and "tcgen05_dual_t2r" in src_bk128
        # Verify batched split-K renders with exact H * M_tiles * N_tiles count.
        if m <= 128:
            sk_seed = next(s for s in seeds if s.config.get("tcgen05_split_k", 1) > 1)
            bm, bn, _bk = sk_seed.config["block_sizes"]
            expected_tiles = h * -(-m // bm) * -(-(d // 2) // bn)
            src_sk = bound.to_triton_code(sk_seed)
            assert "'helion_tcgen05_split_k'" in src_sk
            assert f"'tiles': {expected_tiles}" in src_sk
            assert "tcgen05_split_k_last" in src_sk


def test_the_rope_reads_an_x_stored_by_columns() -> None:
    # All heads read one x. By columns, no config compiled: the plan loads the two
    # products by TMA, and only an x with a batch of its own had a TensorMap.
    m, h, j, k = 512, 16, 64, 1024
    x = torch.empty(k, m, dtype=torch.bfloat16)
    args = [torch.empty(s, dtype=x.dtype) for s in ((h, j, 2, k), (m, j), (m, j))]
    out = torch.empty(m, h, j, 2, dtype=x.dtype)
    with gb300_target(), forbid_cuda_work():
        bound = _qk_proj_rope._bind_isolated((x.T, *args, out))
        rows = _qk_proj_rope._bind_isolated((x.view(m, k), *args, out))
        seeds = bound.config_spec.compiler_seed_configs
        assert seeds == rows.config_spec.compiler_seed_configs
        for config in (bound.config_spec.default_config(), seeds[0], seeds[-1]):
            source = bound.to_code(config)
            assert "'a_k_major': False" in source
            assert "dot_acc" not in source


def test_dual_b_rope_partial_m_2cta_predicates_aux_loads() -> None:
    """When M % 256 != 0 (e.g. M=384, where M % 128 == 0), CTA 1 of the final
    2-CTA pair sits past M, so its threads must not copy the rows of an aux."""
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        m, h, j, k = 384, 8, 64, 512
        x = torch.empty(m, k, dtype=torch.bfloat16)
        w4 = torch.empty(h, j, 2, k, dtype=torch.bfloat16)
        cos = torch.empty(m, j, dtype=torch.bfloat16)
        sin = torch.empty(m, j, dtype=torch.bfloat16)
        out4 = torch.empty(m, h, j, 2, dtype=torch.bfloat16)
        bound = _qk_proj_rope._bind_isolated((x, w4, cos, sin, out4))
        cfg = helion.Config(
            block_sizes=[256, 64, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        src = bound.to_triton_code(cfg)
        assert "CtaGroup.TWO" in src
        tests = re.findall(r"(if .*)\n *cute\.autovec_copy", src)
        assert len(tests) == src.count("cute.autovec_copy") == 2
        assert all(f"< cutlass.Int32({m})" in test for test in tests)
        assert f"_aux_r < cutlass.Int32({m})" in src


def test_dual_b_general_slot_axis_and_unbatched_pair_codegen() -> None:
    """Verify 2-slot RHS views generalize to unbatched rank-3 tensors
    ([2, I, K] slot_axis=0 and [I, 2, K] slot_axis=1) and unbatched [M, I, 2]
    interleaved-only stores with 2-D aux loads, reusing member_b on 1-CTA."""
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(512, 512, dtype=torch.bfloat16)
        w3_a0 = torch.empty(2, 256, 512, dtype=torch.bfloat16)
        b_a0 = _glu_slot3_axis0._bind_isolated((x, w3_a0))
        assert b_a0.config_spec._cute_tcgen05_config.dual_b_count == 2
        src_2cta = b_a0.to_triton_code(b_a0.config_spec.compiler_seed_configs[0])
        assert "'rhs_slot_axis': 0" in src_2cta
        assert "'rhs_slot_rank': 3" in src_2cta
        assert "'dual_b': True" in src_2cta
        cfg_1cta = helion.Config(
            block_sizes=[64, 64, 64],
            pid_type="flat",
            tcgen05_cluster_m=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        src_1cta = b_a0.to_triton_code(cfg_1cta)
        assert "'rhs_slot_axis': 0" in src_1cta
        assert "'rhs_member_idxs':" in src_1cta
        assert "'dual_b': True" not in src_1cta

        # Unbatched [I, 2, K] (slot_axis=1) + [M, I, 2] interleaved-only with
        # 2-D cos/sin aux loads (not gated on rank-4 batched RoPE).
        w3_a1 = torch.empty(256, 2, 512, dtype=torch.bfloat16)
        cos = torch.empty(512, 256, dtype=torch.bfloat16)
        sin = torch.empty(512, 256, dtype=torch.bfloat16)
        out3 = torch.empty(512, 256, 2, dtype=torch.bfloat16)
        b_a1 = _unbatched_pair_rot._bind_isolated((x, w3_a1, cos, sin, out3))
        assert b_a1.config_spec._cute_tcgen05_config.dual_b_count == 2
        assert b_a1.config_spec._cute_tcgen05_config.dual_b_interleaved_only
        src_rot = b_a1.to_triton_code(b_a1.config_spec.compiler_seed_configs[0])
        assert "'rhs_slot_axis': 1" in src_rot
        assert "'rhs_slot_rank': 3" in src_rot
        assert "'d_interleaved_pair': True" in src_rot
        assert "'d_leading_passthrough'" not in src_rot


def test_dual_b_rope_rejects_unsupported_variants() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(256, 512, dtype=torch.bfloat16)
        w4 = torch.empty(8, 64, 2, 512, dtype=torch.bfloat16)
        cos = torch.empty(256, 64, dtype=torch.bfloat16)
        sin = torch.empty(256, 64, dtype=torch.bfloat16)
        out4 = torch.empty(256, 8, 64, 2, dtype=torch.bfloat16)
        # Non-unit head block size must not match dual-B.
        assert (
            _qk_proj_rope_head_block2._bind_isolated(
                (x, w4, cos, sin, out4)
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        # Shifted auxiliary tensor load must not match dual-B.
        assert (
            _qk_proj_rope_shifted_aux._bind_isolated(
                (x, w4, cos, sin, out4)
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        # Oversized output tensor must not match dual-B.
        assert (
            _qk_proj_rope._bind_isolated(
                (x, w4, cos, sin, torch.empty(320, 8, 64, 2, dtype=torch.bfloat16))
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        # Non-16B-aligned slot weight stride (slot stride 516 * 2 = 1032 B % 16
        # != 0 while x stays 16B-aligned at K=512) must not match dual-B.
        assert (
            _qk_proj_rope._bind_isolated(
                (
                    x,
                    torch.empty(8, 64, 2, 516, dtype=torch.bfloat16)[..., :512],
                    cos,
                    sin,
                    out4,
                )
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        # Auxiliary tensor written inside the kernel (e.g. cos[tile_m, tile_j]
        # = 0 after loading cos) must decline dual-B fusion because hoisting or
        # re-reading at epilogue splice would observe the overwritten memory.
        assert (
            _unbatched_pair_rot_mutated_aux._bind_isolated(
                (
                    torch.empty(128, 128, dtype=torch.bfloat16),
                    torch.empty(64, 2, 128, dtype=torch.bfloat16),
                    torch.empty(128, 64, dtype=torch.bfloat16),
                    torch.empty(128, 64, dtype=torch.bfloat16),
                    torch.empty(128, 64, 2, dtype=torch.bfloat16),
                )
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )

        # Runtime TensorMap descriptor validation refuses misaligned 2-slot RHS
        # and rank-4 interleaved-pair layouts loudly.
        slot_map = Tcgen05StaticTensorMap("A/B", 0, 3, 4, rhs_slot_axis=2)
        slot_map.refuse_unless_described(
            16,
            _tensor_map_layout(torch.empty(4, 64, 2, 128, dtype=torch.bfloat16)),
            baked=False,
        )
        with pytest.raises(helion.exc.BackendUnsupported):
            slot_map.refuse_unless_described(
                16,
                _tensor_map_layout(
                    torch.empty(4, 64, 2, 130, dtype=torch.bfloat16)[..., :128]
                ),
                baked=False,
            )
        inter4_map = Tcgen05StaticTensorMap("D", 0, 3, 4, interleaved_pair=True)
        inter4_map.refuse_unless_described(
            16,
            _tensor_map_layout(torch.empty(128, 4, 64, 2, dtype=torch.bfloat16)),
            baked=False,
        )
        with pytest.raises(helion.exc.BackendUnsupported):
            inter4_map.refuse_unless_described(
                16,
                _tensor_map_layout(
                    torch.empty(128, 4, 66, 2, dtype=torch.bfloat16)[:, :, :64, :]
                ),
                baked=False,
            )

        # An extra atomic side effect alongside the RoPE stores declines dual-B
        # fusion so absorbed/async TMA stores are never reordered past it.
        b_atom = _qk_proj_rope_with_atomic._bind_isolated(
            (
                torch.empty(16, 512, dtype=torch.bfloat16),
                w4,
                torch.empty(16, 64, dtype=torch.bfloat16),
                torch.empty(16, 64, dtype=torch.bfloat16),
                torch.empty(16, 8, 64, 2, dtype=torch.bfloat16),
                torch.zeros(1, dtype=torch.int32),
            )
        )
        assert b_atom.config_spec._cute_tcgen05_config.dual_b_count == 1


@pytest.mark.cuda
def test_dual_b_rope_2cta_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(0)
    # Full-tile D=128 & D=64, partial-M M=384 on bm=256, and small-M M=128/M=16
    # on bm=128 CtaGroup.TWO (t2r_pair + sXchg + flat_tmem2 + row-predicated
    # pre-wait hoisted aux loads).
    for m, n, k, d, bm, bn, bk, cn, cg in (
        (512, 1024, 512, 128, 256, 64, 64, 1, "auto"),
        (512, 512, 512, 64, 256, 32, 64, 1, "auto"),
        (384, 1024, 512, 128, 256, 64, 64, 1, "auto"),
        (128, 1024, 512, 256, 128, 32, 128, 2, "two"),
        (16, 1024, 512, 128, 128, 32, 128, 1, "two"),
    ):
        h = n // d
        x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.2
        w = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE) * 0.2
        ang = torch.rand(m, d // 2, device=DEVICE) * math.tau
        cos = ang.cos().to(torch.bfloat16)
        sin = ang.sin().to(torch.bfloat16)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=DEVICE)
        cfg = helion.Config(
            block_sizes=[bm, bn, bk],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=cn,
            tcgen05_cta_group=cg,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        args = (x, w.view(h, d // 2, 2, k), cos, sin, out.view(m, h, d // 2, 2))
        kern = helion.kernel(_qk_proj_rope.fn, config=cfg, static_shapes=True)
        src = kern.bind(args).to_triton_code(cfg)
        assert "'rhs_slot_axis': 2" in src
        if bm == 128:
            assert "'use_2cta_instrs': True" in src
        ref = _ref_rope(x, w, cos, sin, d)
        for stored in (x, x.T.contiguous().T):
            kern(stored, *args[1:])
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.cuda
def test_dual_b_rope_1cta_edge_split_k_and_misaligned_fallback_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(1)
    # M=16 partial-M decode with predicated aux loads + batched split-K, and
    # D=256 exercising both the fast 64x32 tile and the unhoisted n_sub=4
    # full-tile aux path with 128-row split-K.
    for m, n, k, d, bm, bn, sk in (
        (16, 1024, 512, 128, 64, 64, 1),
        (16, 1024, 512, 128, 64, 64, 2),
        (128, 1024, 512, 256, 64, 32, 1),
        (128, 1024, 512, 256, 128, 128, 2),
    ):
        h = n // d
        x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.2
        w = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE) * 0.2
        ang = torch.rand(m, d // 2, device=DEVICE) * math.tau
        cos = ang.cos().to(torch.bfloat16)
        sin = ang.sin().to(torch.bfloat16)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=DEVICE)
        cfg = helion.Config(
            block_sizes=[bm, bn, 64],
            pid_type="flat",
            tcgen05_cluster_m=1,
            tcgen05_ab_stages=3,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
            **({"tcgen05_split_k": sk} if sk > 1 else {}),
        )
        args = (x, w.view(h, d // 2, 2, k), cos, sin, out.view(m, h, d // 2, 2))
        kern = helion.kernel(_qk_proj_rope.fn, config=cfg, static_shapes=True)
        src_1cta = kern.bind(args).to_triton_code(cfg)
        assert "'rhs_slot_axis': 2" in src_1cta
        assert "'rhs_member_idxs':" in src_1cta
        assert "tcgen05_member_sB_m0" in src_1cta
        ref = _ref_rope(x, w, cos, sin, d)
        # x by rows and by columns
        for stored in (x, x.T.contiguous().T):
            kern(stored, *args[1:])
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # Misaligned output view (offset by 1 bf16 = 2B) must decline dual-B TMA
    # and run cleanly on the fallback path instead of failing at launch.
    m, n, k, d = 64, 512, 256, 128
    h = n // d
    x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ang = torch.rand(m, d // 2, device=DEVICE) * math.tau
    cos = ang.cos().to(torch.bfloat16)
    sin = ang.sin().to(torch.bfloat16)
    out_mis = torch.empty(m * n + 1, dtype=torch.bfloat16, device=DEVICE)[1:].view(m, n)
    args_fb = (x, w.view(h, d // 2, 2, k), cos, sin, out_mis.view(m, h, d // 2, 2))
    kern_fb = helion.kernel(
        _qk_proj_rope.fn, static_shapes=True, autotune_effort="none"
    )
    bound_fb = kern_fb.bind(args_fb)
    assert bound_fb.config_spec._cute_tcgen05_config.dual_b_count == 1
    kern_fb(*args_fb)
    ref_fb = _ref_rope(x, w, cos, sin, d)
    torch.testing.assert_close(out_mis, ref_fb, atol=1e-2, rtol=1e-2)

    # Generalized rank-3 2-slot RHS ([2, I, K] slot_axis=0 on 2-CTA & 1-CTA)
    # and unbatched [I, 2, K] (slot_axis=1) + [M, I, 2] interleaved-only with
    # 2-D aux loads.
    x_s3 = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w_s3 = torch.randn(2, 256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    g_ref = (x_s3.float() @ w_s3[0].float().T).to(torch.bfloat16)
    u_ref = (x_s3.float() @ w_s3[1].float().T).to(torch.bfloat16)
    glu_ref = (
        torch.nn.functional.silu(g_ref.float()).to(torch.bfloat16).float()
        * u_ref.float()
    ).to(torch.bfloat16)
    for cfg_s3 in (
        helion.Config(
            block_sizes=[256, 128, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        ),
        helion.Config(
            block_sizes=[64, 64, 64],
            pid_type="flat",
            tcgen05_cluster_m=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        ),
    ):
        k_s3 = helion.kernel(_glu_slot3_axis0.fn, config=cfg_s3, static_shapes=True)
        torch.testing.assert_close(k_s3(x_s3, w_s3), glu_ref, atol=1e-2, rtol=1e-2)

    w_a1 = w_s3.permute(1, 0, 2).contiguous()
    ang_u = torch.rand(256, 256, device=DEVICE) * math.tau
    cos_u = ang_u.cos().to(torch.bfloat16)
    sin_u = ang_u.sin().to(torch.bfloat16)
    out_u = torch.empty(256, 256, 2, dtype=torch.bfloat16, device=DEVICE)
    cfg_u = helion.Config(
        block_sizes=[256, 128, 64],
        l2_groupings=[1],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    k_u = helion.kernel(_unbatched_pair_rot.fn, config=cfg_u, static_shapes=True)
    k_u(x_s3, w_a1, cos_u, sin_u, out_u)
    torch.testing.assert_close(
        out_u[..., 0],
        (g_ref.float() * cos_u.float() - u_ref.float() * sin_u.float()).to(
            torch.bfloat16
        ),
        atol=1e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        out_u[..., 1],
        (g_ref.float() * sin_u.float() + u_ref.float() * cos_u.float()).to(
            torch.bfloat16
        ),
        atol=1e-2,
        rtol=1e-2,
    )
