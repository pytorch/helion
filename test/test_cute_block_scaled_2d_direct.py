"""CPU codegen, seed, and validation tests for 2-D direct block-scaled MMA."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._compiler.cute.block_scaled_config import normalize_block_scaled_config
from helion._compiler.cute.block_scaled_config import nvfp4_stage_bytes
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan
from helion._testing.cute_nvfp4 import fused_plan
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.launch_descriptor import _alias_plan
from helion.runtime.cute.launch_descriptor import block_scaled_aligned_inputs

pytestmark = pytest.mark.cpu_only

_nvfp4_gemm = import_example("nvfp4_gemm")


def _swz_atom(rows: object, grp: object, padded_groups: int) -> object:
    return (
        (rows // 128) * (padded_groups // 4) * 512
        + (grp // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (grp % 4)
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dot_scaled_fp4_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    group_bytes: hl.constexpr,
) -> torch.Tensor:
    m, k2 = a.size()
    n, _ = b.size()
    groups = k2 // group_bytes
    pg = (groups + 3) // 4 * 4
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        g = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], g[None, :], pg)]
        lb = sb[_swz_atom(tile_n.index[:, None], g[None, :], pg)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[tile_n, :].T, lb, "e2m1")
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dot_scaled_mxfp8_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n, _ = b.size()
    groups = k // 32
    pg = (groups + 3) // 4 * 4
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        g = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], g[None, :], pg)]
        lb = sb[_swz_atom(tile_n.index[:, None], g[None, :], pg)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e4m3", b[tile_n, :].T, lb, "e4m3")
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dot_scaled_fp4_k_leading_rhs(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k2 = a.size()
    _, n = b.size()
    groups = k2 // 16
    pg = (groups + 3) // 4 * 4
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        g = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], g[None, :], pg)]
        lb = sb[_swz_atom(tile_n.index[:, None], g[None, :], pg)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[:, tile_n], lb, "e2m1")
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


def _fp4_args(
    m: int, n: int, k: int, *, fmt: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    group_k = 16 if fmt == "nvfp4" else 32
    group_bytes = 8 if fmt == "nvfp4" else 16
    groups = k // group_k
    pg = (groups + 3) // 4 * 4
    scale_dtype = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
    a = torch.empty((m, k // 2), dtype=torch.float4_e2m1fn_x2)
    b = torch.empty((n, k // 2), dtype=torch.float4_e2m1fn_x2)
    sa = torch.empty(((m + 127) // 128 * 128 * pg,), dtype=scale_dtype)
    sb = torch.empty(((n + 127) // 128 * 128 * pg,), dtype=scale_dtype)
    return a, b, sa, sb, group_bytes


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_2d_dot_scaled_fp4_binds_promotes_and_emits_direct_plan(fmt: str) -> None:
    args = _fp4_args(512, 512, 512, fmt=fmt)
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d, args)
        assert bound.config_spec.cute_scaled_mma_available
        assert bound.config_spec.tcgen05.direct_2d_scaled_offered
        assert bound.config_spec.tcgen05.direct_2d_dot_format == fmt
        assert CuteBlockScaledMmaHeuristic.should_promote(bound.env)
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        assert len(seeds) >= 6
        plan = sole_block_scaled_plan(bound.to_code(seeds[0]))
    assert plan["format"] == fmt
    assert plan["prepare"] == "fused"
    assert plan["scale_fold_threads"] == 0
    assert plan["accumulator_stages"] == 2
    assert plan["tma_output"] is True
    assert plan["workspace_bytes"] == 1
    assert plan["cluster_m"] == 2


def test_2d_dot_scaled_mxfp8_emits_direct_plan() -> None:
    m, n, k = 512, 512, 512
    pg = (k // 32 + 3) // 4 * 4
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    sa = torch.empty(((m + 127) // 128 * 128 * pg,), dtype=torch.uint8)
    sb = torch.empty(((n + 127) // 128 * 128 * pg,), dtype=torch.uint8)
    with cpu_target():
        bound = cpu_bind(_dot_scaled_mxfp8_2d, (a, b, sa, sb))
        assert bound.config_spec.tcgen05.direct_2d_dot_format == "mxfp8"
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        assert seeds
        plan = sole_block_scaled_plan(bound.to_code(seeds[0]))
    assert plan["format"] == "mxfp8"
    guard = _alias_plan([plan])
    assert guard is not None
    roles = ("lhs", "rhs", "lhs_scale", "rhs_scale", "out")
    assert guard["tensor_idx"] == [plan[f"{role}_idx"] for role in roles]
    assert guard["stored"] == [False, False, False, False, True]
    assert block_scaled_aligned_inputs(plan) == tuple(
        f"{role}_idx" for role in roles[:-1]
    )
    assert plan["scale_fold_threads"] == 0
    assert plan["accumulator_stages"] == 2
    assert plan["tma_output"] is True
    assert plan["workspace_bytes"] == 1


def test_2d_signed_nvfp4_contraction_unlocks_paired_direct_tma_and_swizzle() -> None:
    m, n, k = 512, 512, 512
    kg = k // 16
    args = (
        torch.empty((m, kg, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((m, n), dtype=torch.bfloat16),
        1.0,
    )
    with cpu_target():
        bound = cpu_bind(_nvfp4_gemm._nvfp4_w4a4_matmul_kernel, args)
        assert bound.config_spec.tcgen05.direct_2d_scaled_offered
        assert bound.config_spec.tcgen05.direct_2d_dot_format is None
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        cfg = seeds[0]
        assert cfg.config["cute_scaled_cluster_m"] == 2
        assert cfg.config["cute_scaled_prepare"] == "fused"
        assert cfg.config["cute_scaled_accumulator_stages"] == 2
        assert cfg.config["cute_scaled_tma_output"] is True
        plan = sole_block_scaled_plan(bound.to_code(cfg))
    assert plan["prepare"] == "fused"
    assert plan["fused"] == {"lhs": ("direct", k // 2), "rhs": ("direct", k // 2)}
    assert plan["accumulator_stages"] == 2
    assert plan["tma_output"] is True
    assert plan["workspace_bytes"] == 1
    assert "scale_fold_threads" not in plan


def test_2d_dot_scaled_fp4_rejects_mismatched_scales_and_k_leading_rhs() -> None:
    m, n, k = 256, 256, 256
    pg = (k // 32 + 3) // 4 * 4
    a = torch.empty((m, k // 2), dtype=torch.float4_e2m1fn_x2)
    b = torch.empty((n, k // 2), dtype=torch.float4_e2m1fn_x2)
    sa = torch.empty(((m + 127) // 128 * 128 * pg,), dtype=torch.uint8)
    sb_bad = torch.empty(((n + 127) // 128 * 128 * pg,), dtype=torch.float8_e4m3fn)
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d, (a, b, sa, sb_bad, 16))
        assert not bound.config_spec.cute_scaled_mma_available
        b_kl = torch.empty((k // 2, n), dtype=torch.float4_e2m1fn_x2)
        sb_ok = torch.empty(((n + 127) // 128 * 128 * pg,), dtype=torch.uint8)
        bound_kl = cpu_bind(_dot_scaled_fp4_k_leading_rhs, (a, b_kl, sa, sb_ok))
        assert not bound_kl.config_spec.cute_scaled_mma_available


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_2d_row_scale_reuse_names_the_supported_batches(fmt: str) -> None:
    with pytest.raises(InvalidConfig, match="batched NVFP4 or MXFP8 contraction"):
        normalize_block_scaled_config(
            {"cute_scaled_mma": True, "cute_scaled_reuse_row_scale": "tile"},
            available=True,
            capability=(10, 0),
            fix_invalid=False,
            single_output=True,
            direct_2d=True,
            direct_2d_dot=fmt,
        )


def test_2d_direct_config_validation_rejects_invalid_l2_group_and_smem_overflow() -> (
    None
):
    bad_l2: dict[str, object] = {
        "cute_scaled_mma": True,
        "cute_scaled_persistent": False,
        "cute_scaled_l2_group_m": 4,
    }
    with pytest.raises(InvalidConfig, match="cute_scaled_l2_group_m"):
        normalize_block_scaled_config(
            bad_l2,
            available=True,
            capability=(10, 0),
            fix_invalid=False,
            single_output=True,
            direct_2d=True,
            direct_2d_dot="mxfp4",
        )
    args = _fp4_args(512, 512, 512, fmt="mxfp4")
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d, args)
        overflow = helion.Config(
            block_sizes=[16, 16],
            cute_scaled_mma=True,
            cute_scaled_prepare="fused",
            cute_scaled_cluster_m=2,
            cute_scaled_tile_n=256,
            cute_scaled_tile_k=256,
            cute_scaled_stages=6,
            cute_scaled_persistent=True,
            cute_scaled_epilogue_n=32,
            cute_scaled_accumulator_stages=2,
            cute_scaled_tma_output=True,
        )
        with pytest.raises((InvalidConfig, BackendUnsupported)):
            bound.to_code(overflow)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dot_scaled_fp4_2d_dtype(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    group_bytes: hl.constexpr,
    out_dtype: hl.constexpr,
) -> torch.Tensor:
    m, k2 = a.size()
    n, _ = b.size()
    groups = k2 // group_bytes
    padded_groups = ((groups + 3) // 4) * 4
    out = torch.empty([m, n], dtype=out_dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], gs[None, :], padded_groups)]
        lb = sb[_swz_atom(tile_n.index[:, None], gs[None, :], padded_groups)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[tile_n, :].T, lb, "e2m1")
        out[tile_m, tile_n] = acc.to(out_dtype)
    return out


def test_nvfp4_narrow_tile_stages_a_full_b_scale_chunk() -> None:
    # A and B each need 128 rows of scales. Eight input stages already
    # occupy 224 KiB before the 4 KiB BF16 epilogue and the barriers.
    assert nvfp4_stage_bytes(64, 256, 1) == 28672
    config = helion.Config(
        block_sizes=[16, 16],
        cute_scaled_mma=True,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=1,
        cute_scaled_tile_n=64,
        cute_scaled_tile_k=256,
        cute_scaled_stages=8,
        cute_scaled_epilogue_n=16,
        cute_scaled_tma_output=False,
    )
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d, _fp4_args(256, 256, 2048, fmt="nvfp4"))
        generic = config.config | {"cute_scaled_mma": False}
        bound.config_spec.normalize(generic)
        assert generic["cute_scaled_stages"] == 8
        with pytest.raises(InvalidConfig, match="fit shared memory"):
            bound.to_code(config)
        repaired = dict(config.config)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        plan = sole_block_scaled_plan(bound.to_code(helion.Config.from_dict(repaired)))
    assert (plan["bn"], plan["bk"], plan["stages"]) == (64, 256, 7)


def test_nvfp4_narrow_transposed_tile_keeps_its_six_stages() -> None:
    # A transposed weight uses one additional raw tile.
    plan = fused_plan((256, 128, 256), cute_scaled_stages=6, cute_scaled_epilogue_n=32)
    assert plan["fused"]["rhs"][0] == "transpose"
    assert (plan["bn"], plan["bk"], plan["stages"]) == (64, 256, 6)


def test_nvfp4_narrow_tile_rechecks_the_fp32_epilogue() -> None:
    # Seven input stages fit beside 64 BF16 columns but not 64 FP32 columns.
    config = helion.Config(
        block_sizes=[16, 16],
        cute_scaled_mma=True,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=1,
        cute_scaled_tile_n=64,
        cute_scaled_tile_k=256,
        cute_scaled_stages=7,
        cute_scaled_epilogue_n=64,
    )
    args = (*_fp4_args(256, 256, 2048, fmt="nvfp4"), torch.float32)
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d_dtype, args)
        with pytest.raises(BackendUnsupported, match="at most 6 fit"):
            bound.to_code(config)


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_2d_dot_scaled_non_bf16_output_default_config_disables_tma_output(
    out_dtype: torch.dtype,
) -> None:
    args = (*_fp4_args(512, 512, 512, fmt="nvfp4"), out_dtype)
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d_dtype, args)
        cfg = bound.config_spec.default_config()
        assert cfg.config.get("cute_scaled_tma_output", False) is False
        plan = sole_block_scaled_plan(bound.to_code(cfg))
        assert plan.get("tma_output") is not True


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dot_scaled_fp4_2d_out(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    group_bytes: hl.constexpr,
) -> torch.Tensor:
    m, k2 = a.size()
    n, _ = b.size()
    groups = k2 // group_bytes
    padded_groups = ((groups + 3) // 4) * 4
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], gs[None, :], padded_groups)]
        lb = sb[_swz_atom(tile_n.index[:, None], gs[None, :], padded_groups)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[tile_n, :].T, lb, "e2m1")
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_2d_dot_scaled_unaligned_bf16_output_view_disables_tma_output() -> None:
    a, b, sa, sb, group_bytes = _fp4_args(512, 256, 512, fmt="nvfp4")
    # Row stride 257 is not 8-element aligned, so TMA output must be excluded.
    out_view = torch.empty((512, 257), dtype=torch.bfloat16)[:, :256]
    with cpu_target():
        bound = cpu_bind(_dot_scaled_fp4_2d_out, (a, b, sa, sb, out_view, group_bytes))
        cfg = bound.config_spec.default_config()
        assert cfg.config.get("cute_scaled_tma_output", False) is False
        plan = sole_block_scaled_plan(bound.to_code(cfg))
        assert plan.get("tma_output") is not True


def test_2d_dot_scaled_unpaired_and_non_multiple_shapes_default_safely() -> None:
    with cpu_target():
        bound_128 = cpu_bind(_dot_scaled_fp4_2d, _fp4_args(128, 256, 512, fmt="nvfp4"))
        cfg = bound_128.config_spec.default_config()
        assert cfg.config["cute_scaled_cluster_m"] == 1
        plan = sole_block_scaled_plan(bound_128.to_code(cfg))
        assert plan["cluster_m"] == 1

        bound_64 = cpu_bind(_dot_scaled_fp4_2d, _fp4_args(256, 64, 512, fmt="nvfp4"))
        assert (
            CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound_64.env, bound_64.host_function.device_ir
            )
            == []
        )


def test_packed_epilogue_neg_zero_and_row_prefix_declines() -> None:
    from helion._compiler.cute.block_scaled_epilogue import _emit_ir_op

    # Packed f32x2 epilogue must preserve IEEE -0.0 via bitcast, never Float32(-0.0).
    neg0_packed = _emit_ir_op(("add", "v1", "a", "#-0.0"), packed=True, allow_fma=True)
    neg0_scalar = _emit_ir_op(("add", "v1", "a", "#-0.0"), packed=False, allow_fma=True)
    assert "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)" in neg0_packed
    assert "Float32(-0.0)" not in neg0_packed
    assert "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)" in neg0_scalar
    assert "-0.0" not in neg0_scalar

    # 2-D dot_scaled with a device row-prefix mask declines cleanly instead of
    # reaching a runtime assert in the host/runtime wrapper.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _prefix_dot_scaled(
        a: torch.Tensor,
        b: torch.Tensor,
        sa: torch.Tensor,
        sb: torch.Tensor,
        bounds: torch.Tensor,
    ) -> torch.Tensor:
        m, k = a.size()
        n, _ = b.size()
        groups = k // 32
        pg = (groups + 3) // 4 * 4
        out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
        for tm, tn in hl.tile([m, n]):
            g = hl.arange(groups)
            la = sa[_swz_atom(tm.index[:, None], g[None, :], pg)]
            lb = sb[_swz_atom(tn.index[:, None], g[None, :], pg)]
            acc = hl.dot_scaled(a[tm, :], la, "e4m3", b[tn, :].T, lb, "e4m3")
            hl.store(
                out,
                [tm, tn],
                acc.to(torch.bfloat16),
                extra_mask=(tm.index < bounds[1])[:, None],
            )
        return out

    m, n, k = 512, 256, 512
    pg = (k // 32 + 3) // 4 * 4
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    sa = torch.empty(((m + 127) // 128 * 128 * pg,), dtype=torch.uint8)
    sb = torch.empty(((n + 127) // 128 * 128 * pg,), dtype=torch.uint8)
    bounds = torch.tensor([0, 256], dtype=torch.int32)
    with cpu_target():
        bound = cpu_bind(_prefix_dot_scaled, (a, b, sa, sb, bounds))
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        assert seeds
        with pytest.raises(helion.exc.BackendUnsupported):
            bound.to_code(seeds[0])
