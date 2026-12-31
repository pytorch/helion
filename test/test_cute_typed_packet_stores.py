"""Tests for CuTe typed tile packet stores and flattened multi-dim inner-row loads."""

from __future__ import annotations

import ast
import math
from unittest.mock import PropertyMock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics import CutePointwiseVecHeuristic
from helion._compiler.cute.packet_store_policy import lower_packet_store_policy
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_by_dtype(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        idx = tile.index
        if out.dtype == torch.bool:
            out[tile] = (idx % 3) == 0
        else:
            out[tile] = (idx - 7).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_constant(out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        if out.dtype == torch.bool:
            out[tile] = hl.full([tile], True, dtype=torch.bool)
        else:
            out[tile] = hl.full([tile], 5, dtype=out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_fresh_alloc(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] > 0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_cat_bn(
    in0: torch.Tensor,
    in1: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> None:
    b, c_total, hw = out.shape
    c0 = in0.size(1)
    c1 = c_total - c0
    for tile_z, tile_y, tile_x in hl.tile([b, c_total, hw]):
        y_idx = tile_y.index.to(torch.int64)
        m0 = y_idx < c0
        m1 = y_idx >= c0
        v0 = hl.load(
            in0,
            [tile_z, tile_y, tile_x],
            extra_mask=m0.reshape([tile_y, 1]),
        ).to(torch.float32)
        v1 = hl.load(
            in1,
            [(y_idx - c0) + c1 * tile_z.index.reshape([tile_z, 1]), tile_x],
            extra_mask=m1.reshape([tile_y, 1]),
        ).to(torch.float32)
        val = torch.where(m0.reshape([tile_y, 1]), v0, v1)
        out[tile_z, tile_y, tile_x] = (
            val + bias[tile_y].to(torch.float32).reshape([tile_y, 1])
        ).to(torch.bfloat16)


# 7 dtypes cover each new packet-store carrier width: 1B (bool/int8/uint8),
# 2B (int16), 4B (int32), and 8B (int64/float64).
@pytest.mark.parametrize(
    ("dtype", "helper"),
    [
        (torch.bool, "_cute_store_u8_vec"),
        (torch.int8, "_cute_store_u8_vec"),
        (torch.uint8, "_cute_store_u8_vec"),
        (torch.int16, "_cute_store_u16_vec"),
        (torch.int32, "_cute_store_u32_vec"),
        (torch.int64, "_cute_store_u64_vec"),
        (torch.float64, "_cute_store_u64_vec"),
    ],
)
def test_typed_tile_packet_store_codegen(dtype: torch.dtype, helper: str) -> None:
    with cpu_render_target():
        bound = cpu_bind(_store_by_dtype, (torch.empty(64, dtype=dtype),))
        cfg = helion.Config(
            block_sizes=[64],
            num_threads=[32],
            cute_vector_widths=[2],
            cute_lane_layouts=["blocked"],
        )
        code = bound.to_code(cfg)
    assert helper in code
    assert ").store(" not in code


@pytest.mark.parametrize("width", [2, 4])
def test_u64_packet_store_policy_codegen(width: int) -> None:
    with cpu_render_target():
        bound = cpu_bind(_store_by_dtype, (torch.empty(128, dtype=torch.int64),))
        cfg = helion.Config(
            block_sizes=[128],
            num_threads=[128 // width],
            cute_vector_widths=[width],
            cute_lane_layouts=["blocked"],
            cute_store_policy="streaming",
        )
        code = bound.to_code(cfg)
    assert "_cute_store_u64_vec_streaming" in code
    if width == 4:
        # 32B packet splits into two 16B policy flushes.
        assert code.count("_cute_store_u64_vec_streaming(") == 2

    # Direct policy lowering covers l2_evict_last on validated SM100+CUDA 13.0.
    source = """
vals = []
for lane in cutlass.range_constexpr(2):
    vals.append(cutlass.Int64(lane).bitcast(cutlass.Uint64))
_cute_store_u64_vec(out.iterator + 0, vals)
"""
    lowered = lower_packet_store_policy(
        ast.parse(source).body,
        policy="l2_evict_last",
        global_tensor_names=frozenset({"out"}),
        target_device_capability=(10, 3),
        cuda_version="13.0",
    )
    rendered = ast.unparse(ast.Module(body=lowered, type_ignores=[]))
    assert "_cute_store_u64_vec_l2_evict_last(" in rendered


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64])
def test_unversioned_aot_declines_input_backed_typed_store_packet(
    dtype: torch.dtype,
) -> None:
    with cpu_render_target():
        bound = cpu_bind(_store_by_dtype, (torch.empty(64, dtype=dtype),))
        cfg = helion.Config(
            block_sizes=[64],
            num_threads=[32],
            cute_vector_widths=[2],
            cute_lane_layouts=["blocked"],
        )
        with patch.object(
            type(bound.env.config_spec),
            "unversioned_aot_code",
            new_callable=PropertyMock,
            return_value=True,
        ):
            code = bound.to_code(cfg)
    assert "_cute_store_u8_vec" not in code
    assert "_cute_store_u64_vec" not in code
    assert ").store(" in code

    # A stage of a kernel that such a bundle holds is held with it: its own
    # config spec does not say so, the waiting kernel's does.
    with cpu_render_target():
        held = cpu_bind(_store_by_dtype, (torch.empty(64, dtype=dtype),))
        held.config_spec.unversioned_aot_owner = True
        with held.env, held.env.suspend():
            assert bound.to_code(cfg) == code
        assert bound.to_code(cfg) != code

    # Fresh compiler-allocated outputs stay vectorized under unversioned AOT.
    with cpu_render_target():
        bound_alloc = cpu_bind(
            _store_fresh_alloc, (torch.empty(256, dtype=torch.bfloat16),)
        )
        cfg_alloc = helion.Config(
            block_sizes=[256],
            num_threads=[32],
            cute_vector_widths=[8],
            cute_lane_layouts=["blocked"],
        )
        with patch.object(
            type(bound_alloc.env.config_spec),
            "unversioned_aot_code",
            new_callable=PropertyMock,
            return_value=True,
        ):
            code_alloc = bound_alloc.to_code(cfg_alloc)
    assert "_cute_store_u8_vec" in code_alloc


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_non_trailing_stride1_masked_load(x: torch.Tensor, out: torch.Tensor) -> None:
    rows, cols = out.shape
    for tile_r, tile_c in hl.tile([rows, cols]):
        mask = tile_r.index < 4
        val = hl.load(x, [tile_r, tile_c, 0], extra_mask=mask.reshape([tile_r, 1]))
        out[tile_r, tile_c] = val


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_1d_linearized_masked_load(in0: torch.Tensor, out: torch.Tensor) -> None:
    b, c, hw = out.shape
    for tile_z, tile_y, tile_x in hl.tile([b, c, hw]):
        mask = tile_y.index < (c - 1)
        idx = (
            tile_x.index
            + hw * tile_y.index.reshape([tile_y, 1])
            + (c * hw) * tile_z.index.reshape([tile_z, 1, 1])
        )
        out[tile_z, tile_y, tile_x] = hl.load(
            in0, [idx], extra_mask=mask.reshape([tile_y, 1])
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _looped_int32_reduction(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        out[tile, :] = row - row.amax(-1, keepdim=True)


def test_flattened_multidim_inner_row_packet_loads_and_seeds() -> None:
    # Non-power-of-two inner extent (784) with extra_mask loads: keeps the
    # primary N-D tile seed first and appends guarded flattened seeds.
    args = (
        torch.empty(4, 16, 784, dtype=torch.bfloat16),
        torch.empty(32, 784, dtype=torch.bfloat16),
        torch.empty(24, dtype=torch.bfloat16),
        torch.empty(4, 24, 784, dtype=torch.bfloat16),
    )
    with cpu_render_target():
        bound = cpu_bind(_flat_cat_bn, args)
        cfg = helion.Config(
            block_sizes=[1, 2, 1024],
            flatten_loops=[True],
            num_threads=[1, 1, 128],
            cute_vector_widths=[1, 1, 8],
            cute_guarded_lanes=True,
            cute_proven_bounds=True,
        )
        code = bound.to_code(cfg)
        seeds = CutePointwiseVecHeuristic._tile_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    # Both masked/gathered inputs load as 16B predicated packets and the output
    # flushes as a 16B packet store.
    assert code.count("_cute_load_v16b_if(") == 2
    assert "_cute_store_u16_vec(" in code
    # Primary N-D tile seed stays first; guarded flattened seeds are appended.
    assert seeds
    assert not seeds[0].config.get("flatten_loops", [False])[0]
    flat_seeds = [s for s in seeds[1:] if s.config.get("flatten_loops") == [True]]
    assert flat_seeds
    assert all(s.config.get("cute_guarded_lanes") is True for s in flat_seeds)
    # On SM100 (B200/GB300), 784 % 16 == 0 also seeds the 32B (vw=16) twin.
    assert any(s.config.get("cute_vector_widths") == [1, 1, 16] for s in flat_seeds)

    # On SM90 (H100, widest packet 16B), vw=16 is NOT seeded.
    with cpu_render_target(capability=(9, 0)):
        sm90_bound = cpu_bind(_flat_cat_bn, args, capability=(9, 0))
        sm90_seeds = CutePointwiseVecHeuristic._tile_seed_configs(
            sm90_bound.env, sm90_bound.host_function.device_ir
        )
    sm90_flat = [s for s in sm90_seeds[1:] if s.config.get("flatten_loops") == [True]]
    assert sm90_flat
    assert not any(s.config.get("cute_vector_widths") == [1, 1, 16] for s in sm90_flat)

    # Power-of-two inner extent (512): N-D tile has zero padding waste, so no
    # flattened twin is appended.
    pow2_args = (
        torch.empty(4, 16, 512, dtype=torch.bfloat16),
        torch.empty(32, 512, dtype=torch.bfloat16),
        torch.empty(24, dtype=torch.bfloat16),
        torch.empty(4, 24, 512, dtype=torch.bfloat16),
    )
    with cpu_render_target():
        pow2_bound = cpu_bind(_flat_cat_bn, pow2_args)
        pow2_seeds = CutePointwiseVecHeuristic._tile_seed_configs(
            pow2_bound.env, pow2_bound.host_function.device_ir
        )
    assert pow2_seeds
    assert not any(s.config.get("flatten_loops") == [True] for s in pow2_seeds)

    # 1-D linearized masked load: flat_inner_base only vectorizes multi-dim
    # loads, so no flattened twin is appended.
    lin_args = (
        torch.empty(4 * 24 * 784, dtype=torch.bfloat16),
        torch.empty(4, 24, 784, dtype=torch.bfloat16),
    )
    with cpu_render_target():
        lin_bound = cpu_bind(_flat_1d_linearized_masked_load, lin_args)
        lin_seeds = CutePointwiseVecHeuristic._tile_seed_configs(
            lin_bound.env, lin_bound.host_function.device_ir
        )
    assert lin_seeds
    assert not any(s.config.get("flatten_loops") == [True] for s in lin_seeds)


def test_flattened_transposed_non_trailing_stride1_stays_scalar() -> None:
    # Stride-1 dimension is dim 1 of x (not the trailing dim 2): must stay
    # scalar rather than writing lane_base % inner into the trailing coordinate.
    x = torch.empty(4, 2, 48, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(8, 48, dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(_flat_non_trailing_stride1_masked_load, (x, out))
        cfg = helion.Config(
            block_sizes=[1, 64],
            flatten_loops=[True],
            num_threads=[1, 8],
            cute_vector_widths=[1, 8],
            cute_guarded_lanes=True,
        )
        code = bound.to_code(cfg)
    assert "_cute_load_v16b_if(" not in code
    assert "cute.arch.load(x.iterator" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_padded_masked_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    for t0, t1, t2, t3 in hl.tile(out.size()):
        mask = t3.index < x.size(3)
        val = hl.load(x, [t0, t1, t2, t3], extra_mask=mask)
        out[t0, t1, t2, t3] = torch.where(mask, val, 0.0).to(out.dtype)


def test_flattened_masked_load_full_cta_aligned_seed_and_loop_order() -> None:
    # Non-pow2 inner extent (40) padding a narrower stride/extent (36, gcd=4):
    # primary N-D tile is an under-filled 8-thread CTA at vw=8, so the
    # heuristic seeds full-CTA (128-thread) flattened guarded strided tiles at
    # vw=4, and config normalization must preserve identity loop_orders on
    # flattened loop groups so both the masked load and the store vectorize.
    x = torch.empty_strided(
        (512, 4, 256, 36), (110592, 36, 432, 1), dtype=torch.bfloat16
    )
    out = torch.empty_strided(
        (512, 4, 256, 40), (40960, 10240, 40, 1), dtype=torch.bfloat16
    )
    with cpu_render_target(capability=(10, 3)):
        bound = cpu_bind(
            _flat_padded_masked_copy, (x, out), capability=(10, 3), num_sm=160
        )
        cg = bound.config_spec.create_config_generation()
        seeds = [cfg for _, cfg in cg.seed_flat_config_pairs()]
    aligned_flat = [
        cfg
        for cfg in seeds
        if cfg.config.get("flatten_loops") == [True]
        and cfg.config.get("cute_guarded_lanes") is True
        and cfg.config.get("cute_vector_widths") == [1, 1, 1, 4]
        and math.prod(cfg.config.get("num_threads") or [1]) == 128
    ]
    assert aligned_flat
    for cfg in aligned_flat:
        assert cfg.config.get("loop_orders") == [[0, 1, 2, 3]]
    code = bound.to_code(aligned_flat[0])
    assert "_cute_load_v8b_if(" in code
    assert "_cute_store_u16_vec(" in code


@pytest.mark.cuda
def test_flattened_masked_load_full_cta_aligned_gpu_numerics() -> None:
    x = torch.randn(32, 4, 32, 36, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty(32, 4, 32, 40, device=DEVICE, dtype=torch.bfloat16)
    b = _flat_padded_masked_copy.bind((x, out))
    cfg = helion.Config(
        block_sizes=[4, 1, 16, 8],
        flatten_loops=[True],
        loop_orders=[[0, 1, 2, 3]],
        num_threads=[1, 1, 16, 8],
        cute_vector_widths=[1, 1, 1, 4],
        cute_lane_layouts=["blocked", "blocked", "blocked", "strided"],
        cute_guarded_lanes=True,
        cute_proven_bounds=True,
    )
    b.compile_config(cfg)(x, out)
    expected = torch.nn.functional.pad(x, (0, 4))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_looped_int32_reduction_store_stays_scalar() -> None:
    # New integer packet stores are tile-unroll only; looped reductions keep
    # their existing float/FP8 store set so unversioned AOT does not widen.
    # Confirm with an identical float32 twin that the config itself vectorizes.
    cfg = helion.Config(
        block_sizes=[1],
        num_threads=[1, 16],
        reduction_loops=[128],
        cute_vector_widths=[4, 4],
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound_i32 = cpu_bind(
            _looped_int32_reduction,
            (
                torch.empty(4, 256, dtype=torch.int32),
                torch.empty(4, 256, dtype=torch.int32),
            ),
        )
        code_i32 = bound_i32.to_code(cfg)
        bound_f32 = cpu_bind(
            _looped_int32_reduction,
            (
                torch.empty(4, 256, dtype=torch.float32),
                torch.empty(4, 256, dtype=torch.float32),
            ),
        )
        code_f32 = bound_f32.to_code(cfg)
    assert "_cute_store_u32_vec(" not in code_i32
    assert ").store(" in code_i32
    assert "_cute_store_u32_vec(" in code_f32


def test_flattened_multidim_non_divisible_inner_stays_scalar() -> None:
    args = (
        torch.empty(4, 16, 50, dtype=torch.bfloat16),
        torch.empty(32, 50, dtype=torch.bfloat16),
        torch.empty(24, dtype=torch.bfloat16),
        torch.empty(4, 24, 50, dtype=torch.bfloat16),
    )
    with cpu_render_target():
        bound = cpu_bind(_flat_cat_bn, args)
        cfg = helion.Config(
            block_sizes=[1, 2, 64],
            flatten_loops=[True],
            num_threads=[1, 1, 16],
            cute_vector_widths=[1, 1, 8],
            cute_guarded_lanes=True,
        )
        code = bound.to_code(cfg)
    assert "_cute_load_v16b_if(" not in code


@pytest.mark.cuda
def test_typed_packet_stores_gpu_numerics() -> None:
    idx = torch.arange(128, device=DEVICE)
    cfg = helion.Config(
        block_sizes=[64],
        num_threads=[32],
        cute_vector_widths=[2],
        cute_lane_layouts=["blocked"],
    )
    for dtype in (
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float64,
    ):
        out = torch.empty(128, device=DEVICE, dtype=dtype)
        b = _store_by_dtype.bind((out,))
        b.compile_config(cfg)(out)
        expected = ((idx % 3) == 0) if dtype == torch.bool else (idx - 7).to(dtype)
        torch.testing.assert_close(out, expected)

        out_c = torch.empty(128, device=DEVICE, dtype=dtype)
        bc = _store_constant.bind((out_c,))
        bc.compile_config(cfg)(out_c)
        expected_c = torch.full(
            (128,), True if dtype == torch.bool else 5, device=DEVICE, dtype=dtype
        )
        torch.testing.assert_close(out_c, expected_c)

    # Unaligned slice: alignment specialization must fall back safely without
    # misaligned vector stores.
    base_i64 = torch.zeros(129, device=DEVICE, dtype=torch.int64)
    unaligned_i64 = base_i64[1:]
    bound_unaligned = _store_by_dtype.bind((unaligned_i64,))
    bound_unaligned.compile_config(cfg)(unaligned_i64)
    torch.testing.assert_close(unaligned_i64, (idx - 7).to(torch.int64))
    assert int(base_i64[0].item()) == 0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _strided_pool_channel_affine(
    in0: torch.Tensor,
    in1: torch.Tensor,
    bias: torch.Tensor,
    out0: torch.Tensor,
) -> None:
    z, y, x = out0.size()
    c = bias.size(0)
    for tile_z, tile_y, tile_x in hl.tile([z, y, x]):
        v0 = in0[tile_z, tile_y, tile_x].to(torch.float32)
        v1 = in1[tile_z, tile_y, tile_x].to(torch.float32)
        b = bias[tile_z.index % c].to(torch.float32).reshape([tile_z, 1, 1])
        out0[tile_z, tile_y, tile_x] = ((v0 + v1) * 0.5 + b).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _adjacent_indexed_outer_table(table: torch.Tensor, out0: torch.Tensor) -> None:
    z, y, x = out0.size()
    for tile_z, tile_y, tile_x in hl.tile([z, y, x]):
        bucket = (tile_y.index + tile_z.index.reshape([tile_z, 1])) % table.size(0)
        out0[tile_z, tile_y, tile_x] = table[bucket, tile_x]


def test_subwarp_nonpow2_index_group_seeds_full_cta_flattened() -> None:
    """When an index-reading group's non-power-of-two inner axis (extent 14 ->
    gcd(8, 14) = 2, block 16, 8 threads) leaves a sub-warp primary CTA,
    CutePointwiseVecHeuristic appends full-CTA flattened seeds at the hoisted
    width gcd(8, 14*14) = 4, and declines when the innermost indexed outer axis
    leaves no hoisted width wider than ``vec``."""
    base = torch.empty((1024, 14, 28), dtype=torch.bfloat16)
    in0 = torch.as_strided(base, (1024, 14, 14), (392, 28, 2), 0)
    in1 = torch.as_strided(base, (1024, 14, 14), (392, 28, 2), 1)
    bias = torch.empty((256,), dtype=torch.bfloat16)
    out0 = torch.empty((1024, 14, 14), dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(
            _strided_pool_channel_affine, (in0, in1, bias, out0), capability=(10, 3)
        )
        flat_seeds = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("flatten_loops") == [True]
        ]
        assert flat_seeds
        assert all(s.config["cute_vector_widths"][-1] == 4 for s in flat_seeds)
        assert any(
            math.prod(t for t in s.config["num_threads"] if t > 0) == 128
            for s in flat_seeds
        )
        code = bound.to_code(flat_seeds[0])
        assert "_cute_store_u16_vec(" in code
        assert "lane_base_0_1_2 // 196" in code or "Uint32(196)" in code

    # Indexing the axis directly above inner extent 6 leaves inner_prod = 6 and
    # hoist_vec = gcd(8, 6) = 2 == vec: must not seed unhoisted vw=8 flattening.
    with cpu_render_target():
        bound_unhoisted = cpu_bind(
            _adjacent_indexed_outer_table,
            (
                torch.empty((32, 6), dtype=torch.bfloat16),
                torch.empty((256, 128, 6), dtype=torch.bfloat16),
            ),
            capability=(10, 3),
        )
        assert not any(
            s.config.get("flatten_loops") == [True]
            for s in bound_unhoisted.config_spec.compiler_seed_configs
        )

    # Non-power-of-two inner axis that already achieves full 16B vectorization
    # (extent 48 -> vec = 8 == full_vec) or wide inner axis (extent 384 ->
    # nt = 64 >= 32) does not trigger the sub-warp flattened fallback.  (Its
    # flattened seeds are the full-packet tiles under proven bounds alone,
    # another family: ``_proven_flat_tile_seeds``.)
    for inner_x in (48, 384):
        base_skip = torch.empty((16, 4, inner_x * 2), dtype=torch.bfloat16)
        w0 = torch.as_strided(
            base_skip, (16, 4, inner_x), (inner_x * 8, inner_x * 2, 2), 0
        )
        w1 = torch.as_strided(
            base_skip, (16, 4, inner_x), (inner_x * 8, inner_x * 2, 2), 1
        )
        out_w = torch.empty((16, 4, inner_x), dtype=torch.bfloat16)
        with cpu_render_target():
            bound_skip = cpu_bind(
                _strided_pool_channel_affine, (w0, w1, bias, out_w), capability=(10, 3)
            )
            assert not any(
                s.config.get("flatten_loops") == [True]
                and not s.config.get("cute_proven_bounds")
                for s in bound_skip.config_spec.compiler_seed_configs
            )


@pytest.mark.cuda
def test_subwarp_nonpow2_flattened_seed_gpu_numerics() -> None:
    base = torch.randn((512, 14, 28), dtype=torch.bfloat16, device=DEVICE)
    in0 = torch.as_strided(base, (512, 14, 14), (392, 28, 2), 0)
    in1 = torch.as_strided(base, (512, 14, 14), (392, 28, 2), 1)
    bias = torch.randn((256,), dtype=torch.bfloat16, device=DEVICE)
    out0 = torch.empty((512, 14, 14), dtype=torch.bfloat16, device=DEVICE)
    bound = _strided_pool_channel_affine.bind((in0, in1, bias, out0))
    vw4_seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("flatten_loops") == [True]
        and s.config["cute_vector_widths"][-1] == 4
    )
    bound.compile_config(vw4_seed)(in0, in1, bias, out0)
    z_idx = torch.arange(512, device=DEVICE) % 256
    expected = (
        (in0.float() + in1.float()) * 0.5 + bias[z_idx].float()[:, None, None]
    ).to(torch.bfloat16)
    torch.testing.assert_close(out0, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
def test_flattened_multidim_inner_row_packets_gpu_numerics() -> None:
    in0 = torch.randn(4, 16, 48, device=DEVICE, dtype=torch.bfloat16)
    in1 = torch.randn(32, 48, device=DEVICE, dtype=torch.bfloat16)
    bias = torch.randn(24, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty(4, 24, 48, device=DEVICE, dtype=torch.bfloat16)
    b = _flat_cat_bn.bind((in0, in1, bias, out))
    cfg = helion.Config(
        block_sizes=[1, 2, 64],
        flatten_loops=[True],
        num_threads=[1, 1, 16],
        cute_vector_widths=[1, 1, 8],
        cute_guarded_lanes=True,
        cute_proven_bounds=True,
    )
    b.compile_config(cfg)(in0, in1, bias, out)
    cat = torch.cat([in0, in1.view(4, 8, 48)], dim=1).float()
    expected = (cat + bias.float()[None, :, None]).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_row_shifted_3d(in0: torch.Tensor, out0: torch.Tensor) -> None:
    m, k, n = out0.size()
    for tile_z, tile_y, tile_x in hl.tile([m, k, n]):
        idx = (
            tile_x.index
            + 40 * (tile_z.index.reshape([tile_z, 1, 1]) % 16)
            + 640 * tile_y.index.reshape([tile_y, 1])
            + 2560 * (tile_z.index.reshape([tile_z, 1, 1]) // 16)
        )
        out0[tile_z, tile_y, tile_x] = in0[idx].to(torch.float32).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_row_shifted_masked(in0: torch.Tensor, out0: torch.Tensor) -> None:
    m, n = out0.size()
    for tile_y, tile_x in hl.tile([m, n]):
        mask = (tile_y.index > 0).reshape([tile_y, 1])
        idx = tile_x.index + 40 * tile_y.index.reshape([tile_y, 1]) - 40
        out0[tile_y, tile_x] = hl.load(in0, [idx], extra_mask=mask)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_row_shifted_unaligned_factor(in0: torch.Tensor, out0: torch.Tensor) -> None:
    m, n = out0.size()
    for tile_y, tile_x in hl.tile([m, n]):
        idx = tile_x.index + 42 * tile_y.index.reshape([tile_y, 1])
        out0[tile_y, tile_x] = in0[idx]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_row_shifted_lane_mask(in0: torch.Tensor, out0: torch.Tensor) -> None:
    m, n = out0.size()
    for tile_y, tile_x in hl.tile([m, n]):
        mask = (tile_x.index < 30).reshape([1, tile_x])
        idx = tile_x.index + 40 * tile_y.index.reshape([tile_y, 1])
        out0[tile_y, tile_x] = hl.load(in0, [idx], extra_mask=mask)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_row_shifted_inplace(in0: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([8, 36]):
        idx = tile_x.index + 40 * tile_y.index.reshape([tile_y, 1])
        in0[idx] = in0[idx] + 1.0


def test_flattened_multidim_1d_flat_row_shifted_loads_codegen() -> None:
    """1-D flat-row shifted loads inside flattened multi-dim tiles emit vector
    loads when inner_numel, shift factors, alignment, and bounds match V, and
    stay scalar when any soundness guard fails."""
    bf16 = torch.bfloat16
    cfg3 = helion.Config(
        block_sizes=[16, 1, 4],
        num_threads=[4, 1, 4],
        cute_vector_widths=[1, 1, 4],
        cute_lane_layouts=["strided", "strided", "strided"],
        cute_proven_bounds=True,
        flatten_loops=[True],
    )
    cfg2 = helion.Config(
        block_sizes=[8, 16],
        num_threads=[8, 4],
        cute_vector_widths=[1, 4],
        flatten_loops=[True],
    )
    with cpu_render_target():
        # Positive: 3-D flattened tile with padded 1-D row stride 40 (mult of 4).
        b = cpu_bind(
            _flat_row_shifted_3d,
            (torch.empty(64 * 4 * 40, dtype=bf16), torch.empty(64, 4, 36, dtype=bf16)),
            capability=(10, 3),
        )
        code = b.to_triton_code(cfg3)
        assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in code
        assert "_cute_store_u16_vec(" in code

        # Positive: uniform outer extra_mask with negative row offset at tile_y==0.
        b_mask = cpu_bind(
            _flat_row_shifted_masked,
            (torch.empty(400, dtype=bf16), torch.empty(8, 36, dtype=bf16)),
            capability=(10, 3),
        )
        code_mask = b_mask.to_triton_code(cfg2)
        assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in code_mask

        # Positive: each lane stores the element that it has loaded.
        b_inplace = cpu_bind(
            _flat_row_shifted_inplace,
            (torch.empty(400, dtype=bf16),),
            capability=(10, 3),
        )
        code_inplace = b_inplace.to_triton_code(cfg2)
        assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in code_inplace
        assert "_cute_store_u16_vec(" in code_inplace

        # Negative guards: non-multiple shift factor (42), non-multiple inner
        # extent (34), non-uniform lane mask (tile_x < 30), non-uniform
        # unelided tensor bounds check (idx < 318 where 318 % 4 != 0 under
        # cute_proven_bounds=False), unaligned storage offset (+2), and
        # non-identity loop order must all stay scalar.
        for fn, args, cfg in (
            (
                _flat_row_shifted_unaligned_factor,
                (torch.empty(400, dtype=bf16), torch.empty(8, 36, dtype=bf16)),
                cfg2,
            ),
            (
                _flat_row_shifted_masked,
                (torch.empty(400, dtype=bf16), torch.empty(8, 34, dtype=bf16)),
                cfg2,
            ),
            (
                _flat_row_shifted_lane_mask,
                (torch.empty(400, dtype=bf16), torch.empty(8, 36, dtype=bf16)),
                cfg2,
            ),
            (
                _flat_row_shifted_masked,
                (torch.empty(318, dtype=bf16), torch.empty(8, 36, dtype=bf16)),
                cfg2,
            ),
            (
                _flat_row_shifted_masked,
                (
                    torch.empty(500, dtype=bf16)[2:402],
                    torch.empty(8, 36, dtype=bf16),
                ),
                cfg2,
            ),
            (
                _flat_row_shifted_masked,
                (torch.empty(400, dtype=bf16), torch.empty(8, 36, dtype=bf16)),
                helion.Config(
                    block_sizes=[8, 16],
                    num_threads=[8, 4],
                    cute_vector_widths=[1, 4],
                    flatten_loops=[True],
                    loop_orders=[[1, 0]],
                ),
            ),
        ):
            code_neg = cpu_bind(fn, args, capability=(10, 3)).to_triton_code(cfg)
            assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" not in code_neg


@pytest.mark.cuda
def test_flattened_multidim_1d_flat_row_shifted_loads_gpu_numerics() -> None:
    x = torch.randn((4, 4, 16, 40), device=DEVICE, dtype=torch.bfloat16)
    in0 = x.reshape(-1)
    out0 = torch.empty((64, 4, 36), device=DEVICE, dtype=torch.bfloat16)
    b = _flat_row_shifted_3d.bind((in0, out0))
    cfg = helion.Config(
        block_sizes=[16, 1, 4],
        num_threads=[4, 1, 4],
        cute_vector_widths=[1, 1, 4],
        cute_lane_layouts=["strided", "strided", "strided"],
        cute_proven_bounds=True,
        flatten_loops=[True],
    )
    assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in b.to_triton_code(cfg)
    b.compile_config(cfg)(in0, out0)
    expected = x[:, :, :, :36].permute(0, 2, 1, 3).contiguous().view(64, 4, 36)
    torch.testing.assert_close(out0, expected, rtol=0, atol=0)

    # Also verify uniform outer mask + negative offset at tile_y == 0 + tail CTA.
    in_m = torch.randn(400, device=DEVICE, dtype=torch.bfloat16)
    out_m = torch.empty((7, 36), device=DEVICE, dtype=torch.bfloat16)
    bm = _flat_row_shifted_masked.bind((in_m, out_m))
    cfg_m = helion.Config(
        block_sizes=[8, 16],
        num_threads=[8, 4],
        cute_vector_widths=[1, 4],
        flatten_loops=[True],
    )
    assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in bm.to_triton_code(
        cfg_m
    )
    bm.compile_config(cfg_m)(in_m, out_m)
    ref_m = torch.zeros_like(out_m)
    for y in range(1, 7):
        ref_m[y] = in_m[(y - 1) * 40 : (y - 1) * 40 + 36]
    torch.testing.assert_close(out_m, ref_m, rtol=0, atol=0)

    # An update in place: rows of 36 change, the 4 elements between them stay.
    ref_i = in_m.clone()
    ref_i.view(10, 40)[:8, :36] += 1.0
    _flat_row_shifted_inplace.bind((in_m,)).compile_config(cfg_m)(in_m)
    torch.testing.assert_close(in_m, ref_i, rtol=0, atol=0)
