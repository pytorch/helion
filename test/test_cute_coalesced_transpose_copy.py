# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.coalesced_transpose_copy import (
    CuteCoalescedTransposeCopyHeuristic,
)
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True, backend="cute")
def _blackwell_sf_u8(sf: torch.Tensor) -> torch.Tensor:
    m, k = sf.size()
    rm, rk = m // 128, k // 4
    sf5 = sf.view(rm, 4, 32, rk, 4)
    out = torch.empty([1, rm, rk, 32, 4, 4], dtype=torch.uint8, device=sf.device)
    for bi, bj, r in hl.tile([rm, rk, 32], block_size=[1, 1, None]):
        for q in hl.tile(4, block_size=1):
            out[0, bi.id, bj.id, r, q.id, :] = sf5[bi.id, q.id, r, bj.id, :]
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _blackwell_sf_f32_to_e4m3(sf: torch.Tensor) -> torch.Tensor:
    m, k = sf.size()
    rm, rk = m // 128, k // 4
    sf5 = sf.view(rm, 4, 32, rk, 4)
    out = torch.empty(
        [1, rm, rk, 32, 4, 4], dtype=torch.float8_e4m3fn, device=sf.device
    )
    for bi, bj, r in hl.tile([rm, rk, 32], block_size=[1, 1, None]):
        for q in hl.tile(4, block_size=1):
            out[0, bi.id, bj.id, r, q.id, :] = sf5[bi.id, q.id, r, bj.id, :].to(
                torch.float8_e4m3fn
            )
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _blackwell_sf_f32_to_e5m2(sf: torch.Tensor) -> torch.Tensor:
    m, k = sf.size()
    rm, rk = m // 128, k // 4
    sf5 = sf.view(rm, 4, 32, rk, 4)
    out = torch.empty(rm, rk, 32, 4, 4, dtype=torch.float8_e5m2, device=sf.device)
    for bi, bj, r in hl.tile([rm, rk, 32], block_size=[1, 1, None]):
        for q in hl.tile(4, block_size=1):
            out[bi.id, bj.id, r, q.id, :] = sf5[bi.id, q.id, r, bj.id, :].to(
                torch.float8_e5m2
            )
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _hopper_sf_32x16_r8_q4(sf: torch.Tensor) -> torch.Tensor:
    m, k = sf.size()
    rm, rk = m // 32, k // 16
    sf5 = sf.view(rm, 4, 8, rk, 16)
    out = torch.empty(rm, rk, 8, 4, 16, dtype=torch.uint8, device=sf.device)
    for bi, bj, r in hl.tile([rm, rk, 8], block_size=[1, 1, None]):
        for q in hl.tile(4, block_size=1):
            out[bi.id, bj.id, r, q.id, :] = sf5[bi.id, q.id, r, bj.id, :]
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _hopper_sf_32x16_r16_q2(sf: torch.Tensor) -> torch.Tensor:
    m, k = sf.size()
    rm, rk = m // 32, k // 16
    sf5 = sf.view(rm, 2, 16, rk, 16)
    out = torch.empty(rm, rk, 16, 2, 16, dtype=torch.uint8, device=sf.device)
    for bi, bj, r in hl.tile([rm, rk, 16], block_size=[1, 1, None]):
        for q in hl.tile(2, block_size=1):
            out[bi.id, bj.id, r, q.id, :] = sf5[bi.id, q.id, r, bj.id, :]
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _nd_block_loopless_r32_s16(x: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    rm, rk = m // 32, k // 16
    x4 = x.view(rm, 32, rk, 16)
    out = torch.empty(rm, rk, 32, 16, dtype=x.dtype, device=x.device)
    for bi, bj, r in hl.tile([rm, rk, 32], block_size=[1, 1, None]):
        out[bi.id, bj.id, r, :] = x4[bi.id, r, bj.id, :]
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _transpose_2d_copy(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tn, tm] = x[tm, tn].T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _transpose_3d_batched_bf16(x: torch.Tensor) -> torch.Tensor:
    b, m, n = x.size()
    out = torch.empty([b, n, m], dtype=x.dtype, device=x.device)
    for tb, tm, tn in hl.tile([b, m, n], block_size=[1, None, None]):
        out[tb.id, tn, tm] = x[tb.id, tm, tn].T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _transpose_2d_f32_to_bf16(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([n, m], dtype=torch.bfloat16, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tn, tm] = x[tm, tn].to(torch.bfloat16).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _transpose_2d_f32_to_fp16(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([n, m], dtype=torch.float16, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tn, tm] = x[tm, tn].to(torch.float16).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _transpose_2d_f32_to_e4m3(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([n, m], dtype=torch.float8_e4m3fn, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tn, tm] = x[tm, tn].to(torch.float8_e4m3fn).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _transpose_2d_f32_to_e5m2(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([n, m], dtype=torch.float8_e5m2, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tn, tm] = x[tm, tn].to(torch.float8_e5m2).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _swizzle_shifted_origin(sf: torch.Tensor) -> torch.Tensor:
    m, k = sf.size()
    rm, rk = m // 128, k // 4
    sf5 = sf.view(rm, 4, 32, rk, 4)
    out = torch.empty(rm, rk, 32, 4, 4, dtype=torch.uint8, device=sf.device)
    for bi, bj, r in hl.tile([0, 2, 0], [rm, rk, 32], block_size=[1, 1, None]):
        for q in hl.tile(4, block_size=1):
            out[bi.id, bj.id, r, q.id, :] = sf5[bi.id, q.id, r, bj.id, :]
    return out


def _smem_transpose_seed(bound: object) -> helion.Config:
    for s in bound.config_spec.compiler_seed_configs:  # type: ignore[attr-defined]
        vws = s.config.get("cute_vector_widths")
        # (a seed of ``cute_staged_load`` stages the same tile in another pass)
        if (vws is None or all(v == 1 for v in vws)) and not s.config.get(
            "cute_staged_load"
        ):
            bs = s.config.get("block_sizes")
            if bs is not None and bs[-1] == bs[-2] and bs[-1] in (32, 64):
                return s
    raise AssertionError("SMEM-transpose seed not found")


def test_blackwell_sf_swizzle_u8_and_f32_to_e4m3_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        sf_u8 = torch.empty((4096, 128), dtype=torch.uint8)
        bk_u8 = cpu_bind(_blackwell_sf_u8, (sf_u8,))
        cfg = bk_u8.config_spec.default_config()
        assert cfg.get("cute_tiles_per_block") == 8
        assert cfg.get("cute_pdl") is True
        code_u8 = bk_u8.to_code(cfg)
        assert "_cute_ctc_ldg_u32(" in code_u8
        assert "_cute_ctc_stg_u32x4(" in code_u8
        assert "alloc_smem(cutlass.Uint32, 1024)" in code_u8
        assert "iterator.alignment >= 4" in code_u8
        assert "iterator.alignment >= 16" in code_u8
        assert "cute.arch.griddepcontrol_wait()" in code_u8

        sf_f32 = torch.empty((4096, 256), dtype=torch.float32)
        bk_e4 = cpu_bind(_blackwell_sf_f32_to_e4m3, (sf_f32,))
        code_e4 = bk_e4.to_code(bk_e4.config_spec.default_config())
        assert "_cute_ctc_ldg_f32x4_to_e4m3x4(" in code_e4
        assert "_cute_ctc_stg_u32x4(" in code_e4
        assert "iterator.alignment >= 16" in code_e4


def test_hopper_sf_32x16_and_loopless_block_swizzle_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        sf = torch.empty((2048, 256), dtype=torch.uint8)
        for kernel, expected_stores in (
            (_hopper_sf_32x16_r8_q4, 4),
            (_hopper_sf_32x16_r16_q2, 2),
            (_nd_block_loopless_r32_s16, 1),
        ):
            bk = cpu_bind(kernel, (sf,))
            code = bk.to_code(bk.config_spec.default_config())
            assert "_cute_ctc_ldg_u32x4(" in code
            assert code.count("_cute_ctc_stg_u32x4(") == expected_stores
            assert "cute.arch.sync_threads()" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _e4m3_squeeze_dims_copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size()):
        out[t] = x[t].unsqueeze(0).squeeze((0,))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _e4m3_where_copy(
    mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size()):
        out[t] = torch.where(mask[t], x[t], y[t])
    return out


def test_tile_transpose_and_cast_transpose_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        for kernel, inp, load_tok in (
            (
                _transpose_2d_copy,
                torch.empty((256, 256), dtype=torch.float32),
                "_cute_ctc_ldg_u32x4(",
            ),
            (
                _transpose_2d_copy,
                torch.empty((256, 256), dtype=torch.bfloat16),
                "_cute_ctc_ldg_u32x4(",
            ),
            (
                _transpose_2d_copy,
                torch.empty((256, 256), dtype=torch.uint8),
                "_cute_ctc_ldg_u32x4(",
            ),
            (
                _transpose_3d_batched_bf16,
                torch.empty((4, 256, 256), dtype=torch.bfloat16),
                "_cute_ctc_ldg_u32x4(",
            ),
            (
                _transpose_2d_f32_to_bf16,
                torch.empty((256, 256), dtype=torch.float32),
                "_cute_ctc_ldg_f32x2_to_bf16x2(",
            ),
            (
                _transpose_2d_f32_to_fp16,
                torch.empty((256, 256), dtype=torch.float32),
                "_cute_ctc_ldg_f32x2_to_fp16x2(",
            ),
            (
                _transpose_2d_f32_to_e4m3,
                torch.empty((256, 256), dtype=torch.float32),
                "_cute_ctc_ldg_f32x4_to_e4m3x4(",
            ),
        ):
            bk = cpu_bind(kernel, (inp,))
            seed = _smem_transpose_seed(bk)
            code = bk.to_code(seed)
            assert load_tok in code
            assert "_cute_ctc_stg_u32x4(" in code
            assert "cute.arch.sync_threads()" in code

        # CPU-lane check: same-dtype e4m3fn transpose, view-wrapped copies
        # (unsqueeze + squeeze.dims), and torch.where over e4m3fn loads
        # preserve raw bytes via bitcast rather than emitting uint8->float8
        # uitofp conversions.
        x_e4 = torch.empty((64, 64), dtype=torch.float8_e4m3fn)
        bk_e4 = cpu_bind(_transpose_2d_copy, (x_e4,))
        code_e4 = bk_e4.to_code(bk_e4.config_spec.default_config())
        assert ".bitcast(cutlass.Float8E4M3FN)" in code_e4

        bk_sq = cpu_bind(_e4m3_squeeze_dims_copy, (x_e4,))
        code_sq = bk_sq.to_code(bk_sq.config_spec.default_config())
        assert ".bitcast(cutlass.Float8E4M3FN)" in code_sq

        m_b = torch.empty((64, 64), dtype=torch.bool)
        bk_wh = cpu_bind(_e4m3_where_copy, (m_b, x_e4, x_e4))
        code_wh = bk_wh.to_code(bk_wh.config_spec.default_config())
        assert ".bitcast(cutlass.Float8E4M3FN)" in code_wh


def test_negative_guards_reject_e5m2_and_shifted_origin() -> None:
    with gb300_target(), forbid_cuda_work():
        sf_f32 = torch.empty((4096, 256), dtype=torch.float32)
        bk_e5 = cpu_bind(_blackwell_sf_f32_to_e5m2, (sf_f32,))
        assert "_cute_ctc_stg_u32x4(" not in bk_e5.to_code(
            bk_e5.config_spec.default_config()
        )

        x_f32 = torch.empty((256, 256), dtype=torch.float32)
        bk_t_e5 = cpu_bind(_transpose_2d_f32_to_e5m2, (x_f32,))
        assert (
            "cute_coalesced_transpose_copy"
            not in bk_t_e5.config_spec.autotuner_heuristics
        )

        sf_u8 = torch.empty((4096, 128), dtype=torch.uint8)
        bk_sh = cpu_bind(_swizzle_shifted_origin, (sf_u8,))
        assert "_cute_ctc_stg_u32x4(" not in bk_sh.to_code(
            bk_sh.config_spec.default_config()
        )

        # Persistent pid_type wraps the root body in a multi-tile loop; the
        # tile_transpose SMEM path must decline it to avoid a WAR race.
        bk_p = cpu_bind(_transpose_2d_copy, (x_f32,))
        seed_p = _smem_transpose_seed(bk_p)
        pers_cfg = bk_p.config_spec.normalized_config(
            helion.Config(**{**seed_p.config, "pid_type": "persistent_blocked"})
        )
        assert "_cute_ctc_stg_u32x4(" not in bk_p.to_code(pers_cfg)


def _swizzle_batches(x: torch.Tensor, out: torch.Tensor, one: int) -> None:
    batch = hl.register_block_size(one, one)
    for g, k, r in hl.tile([3, 16, 32], block_size=[batch, 1, None]):
        out[g, k, r, :] = x[g, r, k, :].transpose(1, 2)


def _swizzle_columns(x: torch.Tensor, out: torch.Tensor, one: int) -> None:
    column = hl.register_block_size(one, one)
    for k, r in hl.tile([16, 32], block_size=[column, None]):
        out[k, r, :] = x[r, k, :].transpose(0, 1)


def _swizzle_planes(x: torch.Tensor, out: torch.Tensor, one: int) -> None:
    plane = hl.register_block_size(one, one)
    for k, r in hl.tile([16, 32], block_size=[1, None]):
        for q in hl.tile(4, block_size=plane):
            out[k.id, r, q.id, :] = x[q.begin, r, k.id, :]


@pytest.mark.parametrize(
    ("fn", "shapes"),
    [
        (_swizzle_batches, ((3, 32, 16, 16), (3, 16, 32, 16))),
        (_swizzle_planes, ((4, 32, 16, 4), (16, 32, 4, 4))),
    ],
)
def test_block_swizzle_takes_tiles_of_one_element(
    fn: Callable[[torch.Tensor, torch.Tensor, int], None],
    shapes: tuple[tuple[int, ...], ...],
) -> None:
    """The rewritten body copies one batch in a block and every plane. With tiles of 4
    batches the launch has no blocks for the others, and it once left two of three out."""
    args = (*(torch.empty(shape, dtype=torch.uint8) for shape in shapes), 1)
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    with gb300_target(), forbid_cuda_work():
        bound = cpu_bind(kernel, args)
        for size in (1, 4):
            # The block registered as (1, 1) comes first.
            config = helion.Config(
                block_sizes=[size, 32], num_threads=[1, 32, 1], cute_tiles_per_block=8
            )
            source = bound.to_code(config)
            assert ("_cute_ctc_stg_u32x4(" in source) is (size == 1)


@pytest.mark.parametrize(
    ("fn", "shapes"),
    [
        (_swizzle_batches, ((3, 32, 16, 16), (3, 16, 32, 16))),
        (_swizzle_columns, ((32, 16, 16), (16, 32, 16))),
        (_swizzle_planes, ((4, 32, 16, 4), (16, 32, 4, 4))),
    ],
)
def test_registered_unit_swizzle_uses_packing_only_at_aligned_addresses(fn, shapes):
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)

    def view(shape, offset):
        storage = torch.empty(torch.Size(shape).numel() + offset, dtype=torch.uint8)
        return storage[offset:].view(shape)

    with gb300_target(), forbid_cuda_work():
        for a, b in ((0, 0), (1, 0), (0, 1), (0, 0)):
            inputs = (view(shapes[0], a), view(shapes[1], b), 1)
            bound = cpu_bind(kernel, inputs)
            spec = bound.config_spec
            config = spec.default_config()
            aligned = a == b == 0
            assert (config.get("cute_tiles_per_block", 1) == 8) is aligned
            assert (
                any(
                    seed.get("cute_tiles_per_block", 1) == 8
                    and seed.block_sizes == [1, 32]
                    for seed in spec.compiler_seed_configs
                )
                is aligned
            )
            assert ("_cute_ctc_stg_u32x4(" in bound.to_code(config)) is aligned


def _literal_swizzle(x: torch.Tensor, out: torch.Tensor) -> None:
    for k, r in hl.tile([16, 32], block_size=[1, None]):
        out[k, r, :] = x[r, k, :].transpose(0, 1)


def _extra_slot(x: torch.Tensor, out: torch.Tensor) -> None:
    _extra = hl.register_block_size(4, 16)
    for k, r in hl.tile([16, 32], block_size=[1, None]):
        out[k, r, :] = x[r, k, :].transpose(0, 1)


def test_swizzle_uses_only_its_own_slots_and_binding_addresses(tmp_path):
    with gb300_target(), forbid_cuda_work():
        storage = torch.empty(32 * 16 * 16 + 1, dtype=torch.uint8)
        out = torch.empty((16, 32, 16), dtype=torch.uint8)
        aligned, shifted = (
            storage[i : i + out.numel()].view(32, 16, 16) for i in (0, 1)
        )
        kernel = helion.kernel(_literal_swizzle, backend="cute", static_shapes=True)
        for x in (aligned, shifted):
            spec = cpu_bind(kernel, (x, out)).config_spec
            assert (spec.default_config().get("cute_tiles_per_block", 1) == 8) is (
                x is aligned
            )
        extra = helion.kernel(_extra_slot, backend="cute", static_shapes=True)
        spec = cpu_bind(extra, (aligned, out)).config_spec
        assert spec.default_config().block_sizes[0] >= 4
        assert spec.default_config().get("cute_tiles_per_block", 1) == 1

        kernel = helion.kernel(_swizzle_columns, backend="cute", static_shapes=True)
        args = (aligned, out, 1)
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert spec.seeds_rest_on_addresses
        spec.unversioned_aot_owner = True
        bound._rank_compiler_seeds_again(args)
        code = bound.to_code(spec.default_config())
        assert "_cute_ctc_stg_u32x4(" not in code
        generate_standalone_file("_swizzle_columns", [code], "", tmp_path)


def test_unversioned_export_of_a_tiled_transpose(tmp_path):
    args = (torch.empty((256, 256)),)
    with gb300_target(), forbid_cuda_work():
        bound = cpu_bind(_transpose_2d_copy, args)
        spec = bound.config_spec
        spec.unversioned_aot_owner = True
        bound._rank_compiler_seeds_again(args)
        code = bound.to_code(spec.default_config())
        generate_standalone_file("_transpose_2d_copy", [code], "", tmp_path)


def test_primary_transpose_seed_matches_the_ranked_candidates():
    with gb300_target(), forbid_cuda_work():
        bound = cpu_bind(_transpose_2d_copy, (torch.empty((256, 256)),))
        with bound.env:
            ir = bound.host_function.device_ir
            family = CuteCoalescedTransposeCopyHeuristic
            assert (
                family.get_seed_config(bound.env, ir)
                == family.get_seed_configs(bound.env, ir)[0]
            )


@pytest.mark.cuda
def test_coalesced_transpose_copy_sm90_gpu_parity() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("SM90+ CUDA device required")
    device = torch.device("cuda")

    # 1. Blackwell (128, 4) u8 copy (both default K_PACK=8 and K_PACK=4).
    sf_u8 = torch.randint(0, 256, (1024, 128), dtype=torch.uint8, device=device)
    ref_u8 = (
        sf_u8.view(8, 4, 32, 32, 4).permute(0, 3, 2, 1, 4).contiguous().unsqueeze(0)
    )
    bk_u8 = _blackwell_sf_u8.bind((sf_u8,))
    cfg8 = bk_u8.config_spec.default_config()
    assert "_cute_ctc_stg_u32x4(" in bk_u8.to_code(cfg8)
    assert torch.equal(bk_u8.compile_config(cfg8)(sf_u8), ref_u8)
    cfg4 = next(
        s
        for s in bk_u8.config_spec.compiler_seed_configs
        if s.get("cute_tiles_per_block") == 4
    )
    assert "_cute_ctc_stg_u32x4(" in bk_u8.to_code(cfg4)
    assert torch.equal(bk_u8.compile_config(cfg4)(sf_u8), ref_u8)

    # 2. Blackwell (128, 4) f32 -> e4m3fn including overflow, +-inf, +-0.0, NaN.
    sf_f32 = torch.randn((1024, 128), dtype=torch.float32, device=device) * 100.0
    sf_f32[0, :8] = torch.tensor(
        [0.0, -0.0, 448.0, 1000.0, -1000.0, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
        device=device,
    )
    ref_e4 = (
        sf_f32.view(8, 4, 32, 32, 4)
        .to(torch.float8_e4m3fn)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .unsqueeze(0)
    )
    bk_e4 = _blackwell_sf_f32_to_e4m3.bind((sf_f32,))
    out_e4 = bk_e4.compile_config(bk_e4.config_spec.default_config())(sf_f32)
    assert torch.equal(out_e4.view(torch.uint8), ref_e4.view(torch.uint8))

    # 3. Hopper (32, 16) SF swizzles (r8_q4, r16_q2, loopless r32_s16).
    sf_h = torch.randint(0, 256, (512, 256), dtype=torch.uint8, device=device)
    for kern, ref in (
        (
            _hopper_sf_32x16_r8_q4,
            sf_h.view(16, 4, 8, 16, 16).permute(0, 3, 2, 1, 4).contiguous(),
        ),
        (
            _hopper_sf_32x16_r16_q2,
            sf_h.view(16, 2, 16, 16, 16).permute(0, 3, 2, 1, 4).contiguous(),
        ),
        (
            _nd_block_loopless_r32_s16,
            sf_h.view(16, 32, 16, 16).permute(0, 2, 1, 3).contiguous(),
        ),
    ):
        bk = kern.bind((sf_h,))
        cfg = bk.config_spec.default_config()
        assert "_cute_ctc_stg_u32x4(" in bk.to_code(cfg)
        assert torch.equal(bk.compile_config(cfg)(sf_h), ref)

    # 4. 2-D/3-D block transposes & cast-transposes (f32, bf16, u8, f32->bf16/fp16/e4m3fn).
    x_f32 = torch.randn((256, 320), dtype=torch.float32, device=device)
    x_f32[0, :8] = torch.tensor(
        [0.0, -0.0, 448.0, 1000.0, -1000.0, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
        device=device,
    )
    x_bf16 = x_f32.to(torch.bfloat16)
    x_u8 = torch.randint(0, 256, (256, 320), dtype=torch.uint8, device=device)
    x_3d = torch.randn((4, 192, 256), dtype=torch.bfloat16, device=device)
    for kern, inp, ref in (
        (_transpose_2d_copy, x_f32, x_f32.T.contiguous()),
        (_transpose_2d_copy, x_bf16, x_bf16.T.contiguous()),
        (_transpose_2d_copy, x_u8, x_u8.T.contiguous()),
        (_transpose_3d_batched_bf16, x_3d, x_3d.transpose(-2, -1).contiguous()),
        (_transpose_2d_f32_to_bf16, x_f32, x_f32.to(torch.bfloat16).T.contiguous()),
        (_transpose_2d_f32_to_fp16, x_f32, x_f32.to(torch.float16).T.contiguous()),
        (
            _transpose_2d_f32_to_e4m3,
            x_f32,
            x_f32.to(torch.float8_e4m3fn).T.contiguous(),
        ),
    ):
        bk = kern.bind((inp,))
        seed = _smem_transpose_seed(bk)
        assert "_cute_ctc_stg_u32x4(" in bk.to_code(seed)
        got = bk.compile_config(seed)(inp)
        view_dt = (
            torch.uint8
            if ref.dtype.itemsize == 1
            else (torch.int16 if ref.dtype.itemsize == 2 else torch.int32)
        )
        assert torch.equal(got.view(view_dt), ref.view(view_dt))

    # 5. Misaligned view (16B-aligned row stride, 4B-aligned base pointer)
    #    exercises the cutlass.const_expr alignment fallback cleanly.
    unaligned_buf = torch.randn((256, 324), dtype=torch.float32, device=device)
    unaligned_view = unaligned_buf[:, 1:321]
    assert unaligned_view.data_ptr() % 16 == 4
    bk_unaligned = _transpose_2d_copy.bind((unaligned_view,))
    seed_u = _smem_transpose_seed(bk_unaligned)
    assert "_cute_ctc_stg_u32x4(" in bk_unaligned.to_code(seed_u)
    got_u = bk_unaligned.compile_config(seed_u)(unaligned_view)
    assert torch.equal(
        got_u.view(torch.int32), unaligned_view.T.contiguous().view(torch.int32)
    )

    # 6. Same-dtype float8_e4m3fn transpose on both default config and
    #    misaligned-base const_expr fallback preserves raw FP8 bytes (bitcast,
    #    never uint8->float8 uitofp).
    x_e4m3 = torch.randint(0, 256, (64, 80), dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    x_e4m3_misaligned = x_e4m3[:, 1:65]
    bk_e4_def = _transpose_2d_copy.bind((x_e4m3_misaligned,))
    def_cfg = bk_e4_def.config_spec.default_config()
    code_e4_def = bk_e4_def.to_code(def_cfg)
    assert ".bitcast(cutlass.Float8E4M3FN)" in code_e4_def
    got_e4_def = bk_e4_def.compile_config(def_cfg)(x_e4m3_misaligned)
    assert torch.equal(
        got_e4_def.view(torch.uint8), x_e4m3_misaligned.T.contiguous().view(torch.uint8)
    )
    seed_e4 = _smem_transpose_seed(bk_e4_def)
    got_e4_fb = bk_e4_def.compile_config(seed_e4)(x_e4m3_misaligned)
    assert torch.equal(
        got_e4_fb.view(torch.uint8), x_e4m3_misaligned.T.contiguous().view(torch.uint8)
    )

    # Also verify squeeze.dims and torch.where over e4m3fn loads on GPU keep
    # raw FP8 bytes (0x38 for 1.0) intact instead of uitofp-converting them.
    x_e4_ones = torch.ones((64, 64), dtype=torch.float8_e4m3fn, device=device)
    got_e4_sq = _e4m3_squeeze_dims_copy(x_e4_ones)
    assert torch.equal(got_e4_sq.view(torch.uint8), x_e4_ones.view(torch.uint8))

    y_e4_zeros = torch.zeros((64, 64), dtype=torch.float8_e4m3fn, device=device)
    mask_all = torch.ones((64, 64), dtype=torch.bool, device=device)
    got_e4_wh = _e4m3_where_copy(mask_all, x_e4_ones, y_e4_zeros)
    assert torch.equal(got_e4_wh.view(torch.uint8), x_e4_ones.view(torch.uint8))
