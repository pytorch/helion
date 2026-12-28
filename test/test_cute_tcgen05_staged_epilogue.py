"""CPU-only codegen & analysis tests for the unified tcgen05 staged epilogue
spine (``epilogue_dag.py`` + ``staged_epilogue.py`` + ``pointwise_epilogue.py``).

Covers all multi-stage and sub-group regimes lowered through one shared
``PointwiseLowering`` FX DAG without parallel mini-ASTs or source rewriters:
- Online single-pass LSE + tail-N + target-logit gather (``lse_ce``)
- Sub-group block quantization ``G=32`` (``mxfp8`` 1-CTA & 2-CTA ``bm=256``)
- Sub-group ``G=16`` + 4-bit nibble-packed ``uint8`` TMA store + 0-D scalar (``nvfp4``)
- Two-pass full-row normalization with runtime float scalar & col aux (``rmsnorm``)
- Two-pass with 2-D row-col auxiliary tensor (``qk_norm_rc``)
- Online softmax + register top-k ``k <= 8`` + renorm (``router_topk``)
- Row reductions shared across lanes on 1-CTA ``bm=64``
"""

from __future__ import annotations

import re
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import helion
from helion import exc
from helion._compiler.cute.tcgen05.epilogue_dag import analyze_tcgen05_staged_epilogue
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion._testing.cute_dense_tcgen05 import residual_mm_into
from helion._testing.cute_row_reduction import biased_row_sums
from helion._testing.cute_row_reduction import full_width_stats
from helion._testing.cute_row_reduction import full_width_store
from helion._testing.cute_row_reduction import packed_signs
from helion._testing.cute_row_reduction import scale_by_row_sum
from helion._testing.cute_row_reduction import staged_pair_config
from helion._testing.cute_row_reduction import staged_rounded_row_sum
from helion._testing.cute_row_reduction import staged_row_sum_into
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import L2GroupingSpec
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lse_ce_kernel(
    x: torch.Tensor,
    wt: torch.Tensor,
    tgt: torch.Tensor,
    pmax: torch.Tensor,
    psum: torch.Tensor,
    ptgt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    logits = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        v = acc.to(x.dtype)
        logits[tile_m, tile_n] = v
        vf = v.to(torch.float32)
        mx = torch.amax(vf, 1)
        pmax[tile_m, tile_n.id] = mx
        psum[tile_m, tile_n.id] = torch.sum(torch.exp(vf - mx[:, None]), 1)
        hit = tile_n.index[None, :] == tgt[tile_m][:, None]
        ptgt[tile_m, tile_n.id] = torch.sum(torch.where(hit, vf, 0.0), 1)
    return logits, pmax, psum, ptgt


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_wide_kernel(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    q = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty([m, n // 32], dtype=torch.uint8, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(torch.bfloat16).to(torch.float32) + b[tile_n].to(torch.float32)
        nb = tile_n.block_size // 32
        yb = y.reshape(tile_m, nb, 32)
        s = torch.amax(torch.abs(yb), -1) / 448.0
        e = torch.clamp(torch.ceil(torch.log2(s)), -127.0, 127.0)
        e = torch.where(s == 0.0, torch.full_like(e, -127.0), e)
        q[tile_m, tile_n] = (
            (yb / torch.exp2(e)[:, :, None])
            .reshape(tile_m, tile_n)
            .to(torch.float8_e4m3fn)
        )
        sf[tile_m, tile_n.begin // 32 + hl.arange(0, nb)] = (e + 127.0).to(torch.uint8)
    return q, sf


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _nvfp4_wide_kernel(
    x: torch.Tensor, wt: torch.Tensor, norm: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    q = torch.empty([m, n // 2], dtype=torch.uint8, device=x.device)
    sf = torch.empty([m, n // 16], dtype=torch.float8_e4m3fn, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(torch.bfloat16).to(torch.float32)
        nb = tile_n.block_size // 16
        yb = y.reshape(tile_m, nb, 16)
        s = torch.clamp(torch.amax(torch.abs(yb), -1) / (6.0 * norm[0]), max=448.0).to(
            torch.float8_e4m3fn
        )
        sfd = s.to(torch.float32) * norm[0]
        r = torch.where(sfd > 0.0, 1.0 / sfd, 0.0)
        z = yb * r[:, :, None]
        az = torch.abs(z)
        code = torch.where(
            az >= 5.0,
            7,
            torch.where(
                az >= 3.5,
                6,
                torch.where(
                    az >= 2.5,
                    5,
                    torch.where(
                        az >= 1.75,
                        4,
                        torch.where(
                            az >= 1.25,
                            3,
                            torch.where(az >= 0.75, 2, torch.where(az >= 0.25, 1, 0)),
                        ),
                    ),
                ),
            ),
        )
        code = torch.where(z < 0.0, code + 8, code)
        packed = torch.sum(
            code.reshape(tile_m, tile_n.block_size // 2, 2) << (hl.arange(0, 2) * 4),
            -1,
        ).to(torch.uint8)
        q[tile_m, tile_n.begin // 2 + hl.arange(0, tile_n.block_size // 2)] = packed
        sf[tile_m, tile_n.begin // 16 + hl.arange(0, nb)] = s
    return q, sf


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rmsnorm_2pass_kernel(
    x: torch.Tensor, wt: torch.Tensor, nw: torch.Tensor, eps: float, limit: int
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    bm = hl.register_block_size(16, limit)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        t = acc.to(x.dtype).to(torch.float32)
        rstd = torch.rsqrt(torch.mean(t * t, -1, keepdim=True) + eps)
        out[tile_m, tile_n] = (t * rstd * nw[None, tile_n].to(torch.float32)).to(
            x.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _qknorm_rc_kernel(
    x: torch.Tensor,
    wt: torch.Tensor,
    nw: torch.Tensor,
    cos: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        t = acc.to(x.dtype).to(torch.float32)
        rstd = torch.rsqrt(torch.mean(t * t, -1, keepdim=True) + eps)
        out[tile_m, tile_n] = (
            t
            * rstd
            * nw[None, tile_n].to(torch.float32)
            * cos[tile_m, tile_n].to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _router_topk_kernel(
    x: torch.Tensor, w: torch.Tensor, transposed: hl.constexpr = True
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0) if transposed else w.size(1)
    out_w = torch.empty([m, 4], dtype=torch.float32, device=x.device)
    out_i = torch.empty([m, 4], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            if transposed:
                acc = torch.addmm(acc, x[tile_m, tile_k], w[:, tile_k].T)
            else:
                acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, :])
        p = torch.softmax(acc, -1)
        v, i = torch.topk(p, 4, -1)
        v = v / torch.sum(v, -1, keepdim=True)
        out_w[tile_m, :] = v
        out_i[tile_m, :] = i.to(torch.int32)
    return out_w, out_i


def _staged_plan(bk: object) -> object:
    with bk.env, bk.host_function:  # type: ignore[attr-defined]
        graphs = bk.host_function.device_ir.graphs  # type: ignore[attr-defined]
        mma = next(
            fx_node
            for g in graphs
            for fx_node in g.graph.nodes
            if fx_node.target is torch.ops.aten.addmm.default
        )
        return analyze_tcgen05_staged_epilogue(graphs, mma)


@pytest.mark.parametrize("n", [32, 128])
@pytest.mark.parametrize(
    "dtype, cast", [(torch.bfloat16, "BFloat16"), (torch.float16, "Float16")]
)
def test_staged_scalar_store_dtype(n: int, dtype: torch.dtype, cast: str) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, n), dtype=torch.bfloat16)
        sums = torch.empty((512, 1), dtype=dtype)
        bk = staged_rounded_row_sum._bind_isolated((x, wt, sums))
        code = bk.to_code(
            helion.Config(
                block_sizes=[128, 64],
                pid_type="flat",
                tcgen05_persistence_model="non_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_c_stages=2,
            )
        )
        # The subgroup and full-row paths share the rounded sum with FP32 math.
        assert f"tcgen05_st_s1b = cutlass.Float32(cutlass.{cast}(" in code
        assert f"] = cutlass.{cast}(tcgen05_st_s1b)" in code


@pytest.mark.parametrize("strides", [(128, 1), (101, 1), (1, 1024)])
def test_staged_store_view(strides: tuple[int, int]) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1000, 64), dtype=torch.bfloat16)
        w = torch.empty((97, 64), dtype=x.dtype)
        out = torch.empty_strided((1000, 97), strides, dtype=x.dtype)
        bk = staged_row_sum_into._bind_isolated((x, w, out))
        code = bk.to_code(bk.config_spec.default_config())
        assert "out[tcgen05_st_sub_c[" in code
        if strides == (128, 1):
            assert "'d_extents': [1000, 97]" in code
            assert "'d_tma_extents': [1000, 96]" in code
            assert ">= cutlass.Int32(96)" in code
        else:
            assert "'kind': 'tcgen05_d_tma'" not in code
            assert "_helion_cute_compiled_dtypes = {2: 'cutlass.BFloat16'}" in code


@pytest.mark.parametrize("rows, n", [(1023, 128), (640, 97)])
def test_staged_store_into_fewer_rows(rows: int, n: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1024, 64), dtype=torch.bfloat16)
        w = torch.empty((n, 64), dtype=x.dtype)
        out = torch.empty((1024, 128), dtype=x.dtype)[:rows, :n]
        bk = staged_row_sum_into._bind_isolated((x, w, out))
        code = bk.to_code(bk.config_spec.default_config())
    # The kernel prefetched the descriptor of a TMA store on entry that the
    # epilogue had given up, and nothing passed it that descriptor.
    kernel = code.split("@cute.kernel\ndef ")[1]
    parameters = kernel.split("):", 1)[0]
    for atom in re.findall(r"prefetch_descriptor\((\w+)\)", kernel):
        assert atom in parameters
    assert "'kind': 'tcgen05_d_tma'" in code
    # The map stops at the output's rows, and the tiles keep their positions.
    assert f"'d_extents': [{rows}, {n}]" in code
    assert f"'d_grid_extents': [1024, {n}]" in code


@pytest.mark.parametrize("ab_stages, staged", [(4, True), (5, False)])
def test_staged_store_leaves_room_for_an_auxiliary_ring(
    ab_stages: int, staged: bool
) -> None:
    # TMA cannot store rows of 1001 BF16 elements, and a warp of its own loads
    # the FP32 residual. With five AB stages the three asked for 232524 bytes
    # of shared memory, 76 more than a CTA can have.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((4096, 512), dtype=torch.bfloat16)
        w = torch.empty((512, 1001), dtype=x.dtype).T.contiguous().T
        residual = torch.empty((4096, 1001))
        out = torch.empty((4096, 1002), dtype=x.dtype)[:, :1001]
        bk = residual_mm_into._bind_isolated((x, w, residual, out))
        config = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_ab_stages=ab_stages,
            tcgen05_warp_spec_c_input_warps=1,
            tcgen05_warp_spec_scheduler_warps=1,
        )
        code = bk.to_code(config)
    assert "tcgen05_aux_smem_ptr_0 = " in code
    assert ("tcgen05_staged_ptr = " in code) == staged


def test_packed_store_ends_its_map_on_a_packet() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1024, 256), dtype=torch.bfloat16)
        w = torch.empty((256, 144), dtype=x.dtype)
        out = torch.empty((1024, 128), dtype=torch.uint8)[:1000, :72]
        bk = packed_signs._bind_isolated((x, w, out, torch.empty(1024, 9)))
        code = bk.to_code(bk.config_spec.default_config())
    # TMA writes whole packets, so bytes 64 to 71 of a row are stored directly.
    assert "'d_extents': [1000, 72], 'd_tma_extents': [1000, 64]" in code
    assert "'d_grid_extents': [1024, 72]" in code
    assert ">= cutlass.Int32(64):" in code


@pytest.mark.parametrize("shape", [(1590,), (4301,), (4301, 1590)])
def test_biased_row_sums(shape: tuple[int, ...]) -> None:
    # No store of the tile is left to load the bias, as in
    # torch.addmm(bias, a, b).float().sum(-1) in Inductor.
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((4301, 52), dtype=torch.bfloat16)
        b = torch.empty((52, 1590), dtype=a.dtype)
        bk = biased_row_sums._bind_isolated((a, b, torch.empty(shape, dtype=a.dtype)))
        code = bk.to_code(bk.config_spec.default_config())
        assert code.count("cute.gemm(") == 1
        assert "sums[tcgen05_st_row, tile_offset_" in code
        # The padding of the last tile past N adds nothing.
        assert "< cutlass.Int32(1590) else cutlass.Float32(0.0)" in code


def test_staged_warp_pair_uses_same_tile_for_tmem_and_tma() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 512), dtype=torch.bfloat16)
        wt = torch.empty((128, 512), dtype=torch.bfloat16).T
        sums = torch.empty((16384, 1), dtype=x.dtype)
        bk = staged_rounded_row_sum._bind_isolated((x, wt, sums))
        code = bk.to_code(staged_pair_config())
        tile = "cutlass.utils.blackwell_helpers.compute_epilogue_tile_shape((64, 128), True"
        assert f"cute.flat_divide(tcgen05_st_tAcc, {tile}" in code
        assert f"'epi_tile_raw_expr': '{tile}" in code
        assert code.count("tcgen05_st_wp_bar.arrive_and_wait()") == 4


@pytest.mark.parametrize(
    "n, side",
    # Keep the boundary cases and one symbolic full slice with a matrix store.
    [
        (16, False),
        (32, True),
        (64, False),
        (112, True),
        (128, True),
        (256, False),
        (256, True),
    ],
)
def test_full_width_store_default(n: int, side: bool) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 512), dtype=torch.bfloat16)
        wt = torch.empty((n, 512), dtype=torch.bfloat16).T
        bk = full_width_store._bind_isolated((x, wt, side))
        code = bk.to_code(bk.config_spec.default_config())
        assert "sums[tcgen05_st_row] = cutlass.BFloat16(" in code
        assert "_cute_bf16_roundtrip_f32x2(tcgen05_st_" in code
        assert "'stride_dims': [1, 0]" in code
        assert ("'kind': 'tcgen05_d_tma'" in code) is side
        if n == 112:
            assert "cute.flat_divide(tcgen05_st_tAcc, (64, 16))" in code


@pytest.mark.parametrize("side", [False, True])
def test_full_width_store_n_major_rhs(side: bool) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 512), dtype=torch.bfloat16)
        wt = torch.empty((512, 128), dtype=torch.bfloat16)
        bk = full_width_store._bind_isolated((x, wt, side))
        code = bk.to_code(bk.config_spec.default_config())
        assert "sums[tcgen05_st_row] = cutlass.BFloat16(" in code
        assert "OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN" in code
        assert "'stride_dims': [1, 0]" in code
        assert ("'kind': 'tcgen05_d_tma'" in code) is side


@pytest.mark.parametrize("strides", [(129, 1), (1, 513), (0, 1), (1, 1), (256, 2)])
def test_full_width_store_requires_tma_rhs(strides: tuple[int, int]) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 512), dtype=torch.bfloat16)
        wt = torch.empty_strided((512, 128), strides, dtype=torch.bfloat16)
        bk = full_width_store._bind_isolated((x, wt, False))
        assert _staged_plan(bk) is None


@pytest.mark.parametrize(
    "n,strides",
    # A short pitch, a partial last vector with aligned pitch, and a
    # column-major view with no unit-stride axis along the row.
    [(17, (17, 1)), (17, (24, 1)), (63, (63, 1)), (112, (1, 1024))],
)
def test_full_width_store_layout(n: int, strides: tuple[int, int]) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1024, 256), dtype=torch.bfloat16)
        w = torch.empty((n, 256), dtype=x.dtype)
        out = torch.empty_strided((1024, n), strides, dtype=x.dtype)
        sums = torch.empty((1024,), dtype=torch.float32)
        bk = full_width_stats._bind_isolated((x, w.T, out, sums, False))
        code = bk.to_code(bk.config_spec.default_config())
        assert "cute.gemm(" in code
        assert "sums[tcgen05_st_row]" in code
        assert "y[tcgen05_st_sub_c[" in code
        if strides == (24, 1):
            assert "'d_tma_extents': [1024, 16]" in code
        else:
            assert "'kind': 'tcgen05_d_tma'" not in code


def test_full_width_mean_tail_divisor() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((144, 768), dtype=torch.bfloat16)
        w = torch.empty((29, 768), dtype=x.dtype)
        out = torch.empty((144, 29), dtype=x.dtype)
        means = torch.empty((144,), dtype=torch.float32)
        bk = full_width_stats._bind_isolated((x, w.T, out, means, True))
        code = bk.to_code(bk.config_spec.default_config())
        assert "tcgen05_st_mean_w = cutlass.Int32(cutlass.select_(" in code
        assert "/ cutlass.Float32(tcgen05_st_mean_w)" in code


def test_full_width_stats_has_no_grouping() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 1024), dtype=torch.bfloat16)
        wt = torch.empty((256, 1024), dtype=torch.bfloat16).T
        out = torch.empty((16384, 256), dtype=x.dtype)
        sums = torch.empty((16384,), dtype=torch.float32)
        bk = full_width_stats._bind_isolated((x, wt, out, sums, False))
        spec = bk.config_spec
        assert not spec.l2_groupings
        assert not seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05)
        config = dict(spec.default_config().config)
        repair.fix_search_config(spec.tcgen05, config)
        assert not config.get("l2_groupings")
        code = bk.to_code(spec.default_config())
        assert "sums[tcgen05_st_row] = " in code
        assert "_cute_bf16_roundtrip_f32x2(tcgen05_st_" in code

        # A second root's grouping cannot be used for the full-width dot.
        spec.l2_groupings.append(L2GroupingSpec([2, 3]))
        assert not seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05)


def test_full_width_store_paired_ctas() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 512), dtype=torch.bfloat16)
        wt = torch.empty((128, 512), dtype=torch.bfloat16).T
        bk = full_width_store._bind_isolated((x, wt, False))
        code = bk.to_code(staged_pair_config())
        assert code.count("tcgen05_st_wp_bar.arrive_and_wait()") == 2


@pytest.mark.parametrize("pid_type", ["flat", "persistent_interleaved"])
def test_full_width_store_one_cta_search(pid_type: str) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((8192, 4096), dtype=torch.bfloat16)
        b = torch.empty((4096, 128), dtype=x.dtype)
        bk = full_width_store._bind_isolated((x, b, True))
        spec = bk.config_spec.tcgen05
        sample: dict[str, object] = {
            "block_sizes": [512, 64],
            "pid_type": pid_type,
            "tcgen05_cluster_m": 1,
        }
        repair.fix_search_config(spec, sample)
        assert sample["block_sizes"] == [128, 64]
        code = bk.to_code(helion.Config.from_dict(sample))
        assert "tcgen05_st_row" in code
        assert "dot_product_0 = " not in code
        pair = dict(staged_pair_config())
        pair["block_sizes"] = [256, 64]
        repair.fix_search_config(spec, pair)
        assert pair["block_sizes"] == [256, 64]
        assert pair["tcgen05_cluster_m"] == 2


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("block_k", [16, 64, None])
def test_full_width_store_shared_row(side: bool, block_k: int | None) -> None:
    with gb300_target(), forbid_cuda_work():
        m = 64 if block_k is None else 16384
        x = torch.empty((m, 512), dtype=torch.bfloat16)
        wt = torch.empty((128, 512), dtype=torch.bfloat16).T
        bk = full_width_store._bind_isolated((x, wt, side))
        config = (
            bk.config_spec.default_config()
            if block_k is None
            else helion.Config(block_sizes=[64, block_k], pid_type="flat")
        )
        code = bk.to_code(config)
        assert "_BLOCK_SIZE_0 = 64" in code
        assert "cute.gemm(" in code
        assert "shuffle_sync_bfly(" in code
        assert "tcgen05_st_row" in code


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("a_offset, b_offset", [(1, 0), (0, 1), (8, 0), (0, 8)])
def test_full_width_store_operand_alignment(
    a_offset: int, b_offset: int, side: bool
) -> None:
    with gb300_target(), forbid_cuda_work():
        # Both operands stay below the host staging threshold. Eight BF16
        # elements preserve 16-byte alignment even at a nonzero offset.
        x = torch.empty(256 * 512 + a_offset, dtype=torch.bfloat16)
        b = torch.empty(128 * 512 + b_offset, dtype=x.dtype)
        args = (x[a_offset:].view(256, 512), b[b_offset:].view(128, 512).T, side)
        bk = full_width_store._bind_isolated(args)
        config = (
            helion.Config(block_sizes=[128, 64], pid_type="flat")
            if side
            else bk.config_spec.default_config()
        )
        code = bk.to_code(config)
        aligned = max(a_offset, b_offset) == 8
        assert ("tcgen05_st_row" in code) is aligned
        assert ("dot_product_0 = " in code) is not aligned


@pytest.mark.parametrize("expand", [False, True])
def test_tiled_whole_tile_sum_is_not_a_row_sum(expand: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def whole_tile(
        x: torch.Tensor, b: torch.Tensor, expand: hl.constexpr
    ) -> torch.Tensor:
        m, k = x.size()
        n = b.size(1)
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        for i, j in hl.tile([m, n]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for t in hl.tile(k):
                acc = torch.addmm(acc, x[i, t], b[t, j])
            v = acc.to(x.dtype).float()
            flat = v.reshape(1, -1)
            if expand:
                total = flat.expand(v.size(0), -1).sum(1)
            else:
                total = flat.sum(1).expand(v.size(0))
            out[i, j] = (v + total[:, None]).to(x.dtype)
        return out

    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 512), dtype=torch.bfloat16)
        b = torch.empty((128, 512), dtype=x.dtype).T
        bk = whole_tile._bind_isolated((x, b, expand))
        assert _staged_plan(bk) is None


@pytest.mark.parametrize(
    "form, staged",
    [
        ("row", True),
        ("none", False),
        ("view", False),
        ("expand", False),
        ("softmax", False),
        ("mask columns", True),
        ("mask rows", False),
    ],
)
def test_staged_values_keep_their_tile_axis(form: str, staged: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def top(x: torch.Tensor, b: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
        m, k = x.size()
        n = b.size(1)
        out = torch.empty((m, 4), device=x.device, dtype=torch.float32)
        for i, j in hl.tile([m, n], block_size=[128, 128]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for t in hl.tile(k):
                acc = torch.addmm(acc, x[i, t], b[t, j])
            v = torch.exp(acc - acc.amax(1)[:, None])
            total = v.sum(1)
            if form == "none":
                p = v / total[None, :]
            elif form == "view":
                p = v / total.view(1, acc.size(1))
            elif form == "expand":
                p = v / total[None, :].expand(acc.size(0), acc.size(1))
            elif form == "softmax":
                p = torch.exp(acc - acc.amax(1)[None, :]) / total[:, None]
            elif form == "mask columns":
                p = torch.where(j.index[None, :].expand_as(acc) < 64, acc, 0.0)
            elif form == "mask rows":
                p = torch.where(j.index[:, None].expand_as(acc) < 64, acc, 0.0)
            else:
                p = v / total[:, None]
            out[i, :] = torch.topk(p, 4, -1).values
        return out

    # The tiles are square, so total[None, :] broadcasts like a column
    # vector. A staged plan would divide by the row's own sum. For
    # j.index[:, None] it would mask columns, where eager masks rows.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 512), dtype=torch.bfloat16)
        b = torch.empty((512, 128), dtype=x.dtype)
        assert (_staged_plan(top._bind_isolated((x, b, form))) is not None) == staged


def test_row_sums_read_as_column_sums_are_not_folded_in_place() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def center(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        for i, j in hl.tile([x.size(0), w.size(1)], block_size=[128, 128]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[i, k], w[k, j])
            total = torch.sum(acc, 1)
            out[i, j] = acc - total[None, :]

    # Eager subtracts row c's sum from column c. The epilogue has the sum
    # of its own row in a register and generated acc[r, c] - total[r].
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((256, 256), dtype=torch.bfloat16)
        bk = center._bind_isolated((x, x.clone(), torch.empty((256, 256))))
        try:
            code = bk.to_code(bk.config_spec.default_config())
        except exc.BackendUnsupported:
            return
    assert "cute.gemm(" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reapply_sum(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = b.size(1)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], b[t, :])
        v = acc.to(x.dtype).float()
        out[i, :] = (v + v.sum(1)[:, None]).to(x.dtype)
    return out


@pytest.mark.parametrize("m, n", [(64, 128), (512, 128), (512, 8)])
def test_full_width_tile_only(m: int, n: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((m, 512), dtype=torch.bfloat16)
        b = torch.empty((n, 512), dtype=x.dtype).T
        bk = _reapply_sum._bind_isolated((x, b))
        cfg = (
            bk.config_spec.default_config()
            if m == 64
            else helion.Config(
                block_sizes=[64, 64] if n == 128 else [128, 16], pid_type="flat"
            )
        )
        assert "tcgen05_st_row" not in bk.to_code(cfg)


def test_full_width_fixed_k_search() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def fixed(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        out = torch.empty(m, device=x.device, dtype=torch.float32)
        for i in hl.tile(m):
            acc = hl.zeros([i, b.size(1)], dtype=torch.float32)
            for t in hl.tile(k, block_size=k):
                acc = torch.addmm(acc, x[i, t], b[t, :])
            out[i] = acc.sum(1)
        return out

    with gb300_target(), forbid_cuda_work():
        x = torch.empty((4096, 16), dtype=torch.bfloat16)
        b = torch.empty((64, 16), dtype=x.dtype).T
        bk = fixed._bind_isolated((x, b))
        assert not bk.config_spec.tcgen05.full_row_simt_search
        assert "tcgen05_st_row" in bk.to_code(bk.config_spec.default_config())


@pytest.mark.parametrize("n, k", [(63, 32), (64, 16)])
def test_full_width_single_k_tile_search(n: int, k: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((4096, k), dtype=torch.bfloat16)
        b = torch.empty((n, k), dtype=x.dtype).T
        bk = full_width_store._bind_isolated((x, b, True))
        gen = ConfigGeneration(bk.config_spec)
        default = bk.config_spec.default_config()
        assert "tcgen05_st_row" in bk.to_code(gen.unflatten(gen.flatten(default)))
        for threads in ([0, 2, 4], [0, k, 4]):
            cfg = helion.Config(block_sizes=[4, k], num_threads=threads)
            sample = gen.unflatten(gen.flatten(cfg))
            assert sample["block_sizes"] == [4, k]
            assert sample["num_threads"][1] == (1 if threads[1] == k else 2)
            assert "dot_product_0 = " in bk.to_code(sample)
        cfg = helion.Config(block_sizes=[64, k], num_threads=[4, 2, 4])
        sample = gen.unflatten(gen.flatten(cfg))
        assert sample["block_sizes"] == [64, k]
        assert sample.get("num_threads") is None
        assert "tcgen05_st_row" in bk.to_code(sample)


@pytest.mark.parametrize("m, n", [(2, 16), (8, 48)])
def test_full_width_small_tile_uses_scalar_dot(m: int, n: int) -> None:
    # The MMA of one warp loaded w[_gk, 0] for every column at (2, 16).
    # At (8, 48) the row sum could not cross its lane loop over the columns.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((m, 64), dtype=torch.bfloat16)
        w = torch.empty((n, 64), dtype=x.dtype).T
        bk = full_width_store._bind_isolated((x, w, True))
        code = bk.to_code(bk.config_spec.default_config())
        assert "dot_product_0 = " in code
        assert "acc_frag" not in code


def test_full_width_store_narrow_rhs() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16384, 512), dtype=torch.bfloat16)
        wt = torch.empty((8, 512), dtype=torch.bfloat16).T
        bk = full_width_store._bind_isolated((x, wt, False))
        assert _staged_plan(bk) is None
        code = bk.to_code(helion.Config(block_sizes=[128, 16], pid_type="flat"))
        assert "dot_product_0 = " in code


@pytest.mark.parametrize("staged", [False, True])
def test_exact_aux_in_row_reduction_skips_flat_roles(staged: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def reduce(
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        out: torch.Tensor,
        sums: torch.Tensor,
        staged: hl.constexpr,
    ) -> None:
        for i, j in hl.tile([a.size(0), b.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[i, k], b[k, j])
            if staged:
                v = (acc + c[i, j]).to(a.dtype)
                out[i, j] = v
                w = v.float()
                sums[i, j.id] = (w - w.amax(1)[:, None]).exp().sum(1)
            else:
                out[i, j] = acc.to(a.dtype)
                sums[i, j.id] = (acc * c[i, j]).sum(1)

    with gb300_target(), forbid_cuda_work():
        a = torch.empty((2048, 2048), dtype=torch.bfloat16)
        sums = torch.empty((2048, 256))
        args = (a, a.clone().T, a.clone(), a.clone(), sums, staged)
        bound = reduce._bind_isolated(args)
        spec = bound.config_spec
        assert spec.tcgen05.staged_epilogue == staged
        assert not seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05)
        assert "cute.gemm(" in bound.to_code(spec.default_config())


def test_staged_epilogue_requires_one_accumulator() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((8192, 1024), dtype=torch.bfloat16)
        wt = torch.empty((32768, 1024), dtype=torch.bfloat16).T
        tgt = torch.empty((8192,), dtype=torch.int64)
        partials = tuple(torch.empty((8192, 128)) for _ in range(3))
        bound = _lse_ce_kernel._bind_isolated((x, wt, tgt, *partials))
        spec = bound.config_spec
        seed_configs = spec.compiler_seed_configs
        assert all(seed["block_sizes"][0] != 512 for seed in seed_configs)
        config = next(
            dict(seed)
            for seed in seed_configs
            if seed["block_sizes"] == [256, 256, 64]
            and seed.get("tcgen05_cluster_m") == 2
            and seed.get("tcgen05_persistence_model") == "clc_persistent"
        )
        config.update(
            block_sizes=[512, 256, 64], tcgen05_acc_stages=2, tcgen05_ab_stages=2
        )
        for blocks in ([512, 256, 64], [256, 512, 64]):
            with pytest.raises(exc.BackendUnsupported, match="one accumulator"):
                bound.to_code(helion.Config(**{**config, "block_sizes": blocks}))
        spec.normalize(config, _fix_invalid=True)
        assert config["block_sizes"] == [256, 256, 64]
        code = bound.to_code(helion.Config(**config))
        assert "tcgen05_st_lse_nm" in code
        assert code.count("tcgen05_acc_pipeline.producer_commit(") == 1
        assert code.count("tcgen05_acc_pipeline.consumer_release(") == 1


@pytest.mark.parametrize("block_m", [64, 128])
def test_lse_ce_online_single_pass_and_tail_n_codegen(block_m: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 504), dtype=torch.bfloat16)
        tgt = torch.empty((512,), dtype=torch.int32)
        p = torch.empty((512, 4), dtype=torch.float32)
        bk = _lse_ce_kernel._bind_isolated((x, wt, tgt, p, p, p))
        plan = _staged_plan(bk)
        assert plan is not None
        assert not plan.needs_second_tmem_pass
        assert len(plan.online_lse_pairs) == 1
        cfg = helion.Config(
            block_sizes=[block_m, 128, 64],
            pid_type="flat",
            tcgen05_persistence_model="non_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        code = bk.to_code(cfg)
        assert "tcgen05_st_lse_nm" in code
        if block_m == 64:
            assert "Ld16x64bOp(" in code
            assert "shuffle_sync_bfly(" in code and "offset=2)" in code
        assert "cute.where(" in code
        assert "if tcgen05_warp_idx == cutlass.Int32(0):" in code
        assert "for _st_s2 in" not in code
        assert "unroll_full=True" not in code


def test_mxfp8_subgroup_1cta_and_2cta_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 512), dtype=torch.bfloat16)
        b = torch.empty((512,), dtype=torch.bfloat16)
        bk = _mxfp8_wide_kernel._bind_isolated((x, wt, b))
        plan = _staged_plan(bk)
        assert plan is not None
        assert plan.subgroup_width == 32
        assert not plan.needs_second_tmem_pass
        assert len(plan.stage2_dag.steps) <= 3
        cfg_2cta = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_c_stages=2,
        )
        code = bk.to_code(cfg_2cta)
        assert "cutlass.Float8E4M3FN" in code
        assert "tcgen05_st_gred" in code
        assert "(128, 64)" in code
        assert "tcgen05_st_sf_ptr" in code
        assert "tcgen05_st_s1b_v" in code
        assert "tcgen05_st_qtmp" not in code
        assert "if tcgen05_warp_idx == cutlass.Int32(0):" in code
        assert "tcgen05_st_s2" in code
        assert "block_idx()[0] & cutlass.Int32(1)" in code

        # Tail N (N=480 with BN=128, G=32, epi_tile_n=64): col_guard_needed is
        # True, so coalesced Uint32 sf stores are declined cleanly and scalar
        # guarded sf stores are emitted instead.
        wt_tail = torch.empty((256, 480), dtype=torch.bfloat16)
        b_tail = torch.empty((480,), dtype=torch.bfloat16)
        bk_tail = _mxfp8_wide_kernel._bind_isolated((x, wt_tail, b_tail))
        code_tail = bk_tail.to_code(
            helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_c_stages=2,
            )
        )
        assert "tcgen05_st_sf_ptr" not in code_tail
        assert "cutlass.Int32(15)" in code_tail


def test_nvfp4_subgroup_nibble_pack_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 512), dtype=torch.bfloat16)
        norm = torch.empty((1,), dtype=torch.float32)
        bk = _nvfp4_wide_kernel._bind_isolated((x, wt, norm))
        plan = _staged_plan(bk)
        assert plan is not None
        assert plan.subgroup_width == 16
        assert any(s.kind == "tile_tma_nibble_pack" for s in plan.stores)
        cfg = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        code = bk.to_code(cfg)
        assert "_np_lo + _np_hi" in code
        assert "tcgen05_st_s0" in code


@pytest.mark.parametrize("limit", [32, 64, 128])
def test_staged_epilogue_respects_registered_m(limit: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1000, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 128), dtype=x.dtype)
        nw = torch.empty(128, dtype=x.dtype)
        bound = _rmsnorm_2pass_kernel._bind_isolated((x, wt, nw, 1e-6, limit))
        spec = bound.config_spec
        default = spec.default_config()
        assert 16 <= default.block_sizes[0] <= limit
        code = bound.to_code(default)
        if limit < 64:
            assert "dot_product_0" in code
        else:
            assert "cute.gemm(" in code
            assert "for _st_s2 in" in code
        gen = ConfigGeneration(spec)
        for _ in range(8):
            assert 16 <= gen.unflatten(gen.random_flat()).block_sizes[0] <= limit


@pytest.mark.parametrize("block_m", [64, 128])
def test_rmsnorm_qknorm_2pass_codegen(block_m: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 128), dtype=torch.bfloat16)
        nw = torch.empty((128,), dtype=torch.bfloat16)
        cos = torch.empty((512, 128), dtype=torch.bfloat16)
        bk_rms = _rmsnorm_2pass_kernel._bind_isolated((x, wt, nw, 1e-6, 256))
        plan_rms = _staged_plan(bk_rms)
        assert plan_rms is not None
        assert plan_rms.needs_second_tmem_pass
        cfg = helion.Config(
            block_sizes=[block_m, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        code_rms = bk_rms.to_code(cfg)
        assert "for _st_s1 in" in code_rms
        assert "for _st_s2 in" in code_rms
        # nw is only used in Pass 2 — never loaded redundantly in Pass 1.
        s1_idx = code_rms.index("for _st_s1 in")
        s2_idx = code_rms.index("for _st_s2 in")
        assert "tcgen05_st_caux_r" not in code_rms[s1_idx:s2_idx]
        assert "tcgen05_st_caux_r" in code_rms[s2_idx:]

        bk_rc = _qknorm_rc_kernel._bind_isolated((x, wt, nw, cos, 1e-6))
        code_rc = bk_rc.to_code(cfg)
        assert "tcgen05_st_rcaux_r" in code_rc


def test_staged_epilogue_keeps_single_group_default() -> None:
    """The staged softmax already uses one group, even on full tiles."""
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((65536, 1024), dtype=torch.bfloat16)
        w = torch.empty((128, 1024), dtype=torch.bfloat16)
        bound = _router_topk_kernel._bind_isolated((x, w))
        spec = bound.config_spec
        assert spec._cute_tcgen05_config.staged_epilogue
        assert spec.compiler_default_config is not None
        default = spec.default_config()
        assert default.block_sizes == [256, 64]
        assert default.config.get("tcgen05_epi_warp_groups", 1) == 1
        bound.to_code(default)


@pytest.mark.parametrize("m, rows, ctas", [(64, 64, 1), (512, 128, 2)])
def test_topk_full_row_search(m: int, rows: int, ctas: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((m, 256), dtype=torch.bfloat16)
        w = torch.empty((64, 256), dtype=torch.bfloat16)
        bound = _router_topk_kernel._bind_isolated((x, w.T, False))
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        # Check all seeds, but render only the default for each ownership.
        layouts = set()
        for seed in spec.autotune_seed_configs():
            group = seed.config.get("tcgen05_cluster_m", 1)
            assert (seed.config.get("tcgen05_cta_group") == "two") == (group == 2)
            layouts.add((seed.block_sizes[0], group))
        assert (rows, ctas) in layouts
        assert layouts <= {(64, 1), (128, 1), (128, 2), (256, 2)}
        default = spec.default_config()
        assert default.block_sizes[0] == rows
        assert default.config["tcgen05_cluster_m"] == ctas
        source = bound.to_code(default)
        assert "cute.gemm(" in source
        assert "tcgen05_st_tk_rsum" in source
        assert ("tcgen05_st_exch" in source) == (ctas == 2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _topk_full_slice(
    x: torch.Tensor,
    wt: torch.Tensor,
    values: torch.Tensor,
    side: torch.Tensor,
    other: torch.Tensor,
    op: hl.constexpr,
) -> None:
    m, k = x.size()
    for i in hl.tile(m):
        acc = hl.zeros([i, wt.size(1)], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], wt[t, :])
        values[i, :] = torch.topk(acc, 4, -1).values
        if op == "sum":
            other[i, 0] = side[i, :].sum(-1)
        elif op == "store":
            other[i, :] = side[i, :] + 1


@pytest.mark.parametrize("op", ["none", "sum", "store"])
def test_topk_full_slice_ownership(op: str) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((64, 256), dtype=x.dtype).T
        outputs = tuple(torch.empty((512, 4)) for _ in range(3))
        bound = _topk_full_slice._bind_isolated((x, wt, *outputs, op))
        spec = bound.config_spec
        assert spec.tcgen05.staged_epilogue
        # The four-column slice has an ID even without a reduction over it.
        # Neither a sum nor a store beside top-k belongs to the epilogue.
        assert spec.reduction_block_ids
        facts = spec.tcgen05.pipeline_smem_facts
        if op != "none":
            assert not spec.tcgen05.split_k_row_stores
            assert facts is None
            return
        assert facts is not None and facts.exchange_bytes == 64 * 4 * 2 * 4
        single = bound.to_code(helion.Config(block_sizes=[64, 64], pid_type="flat"))
        assert "shuffle_sync_bfly(tcgen05_st_tkv_" in single
        assert "shuffle_sync_bfly(tcgen05_st_tki_" in single
        pair = bound.to_code(staged_pair_config())
        assert (
            "tcgen05_st_exch = cute.arch.alloc_smem(cutlass.Float32, cutlass.Int32(512))"
            in pair
        )
        assert " = tcgen05_st_tki_0_3.bitcast(cutlass.Float32)" in pair


def test_row_cluster_split_search() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((4096, 4096), dtype=torch.bfloat16)
        w = torch.empty((16, 4096), dtype=x.dtype)
        for bound in (
            full_width_store._bind_isolated((x, w.T, False)),
            _router_topk_kernel._bind_isolated((x, w[:8])),
        ):
            spec = bound.config_spec
            assert not spec.tcgen05.split_k_plain_body
            assert spec.tcgen05.split_k_row_stores
            assert not surface.split_k_admissible_choices(spec.tcgen05)
            # Full slices pin N. Only M and K belong in block_sizes.
            splits = set()
            for seed in spec.autotune_seed_configs():
                if seed.get("tcgen05_split_k", 1) > 1:
                    assert seed.get("tcgen05_split_k_cluster")
                    assert len(seed.block_sizes) == 2
                    spec.normalize(dict(seed.config))
                    splits.add(seed.get("tcgen05_split_k"))
            assert splits == {2, 4}


def test_row_cluster_split_owners() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1024, 2048), dtype=torch.bfloat16)
        w = torch.empty((16, 2048), dtype=x.dtype)
        bound = _router_topk_kernel._bind_isolated((x, w))
        spec = bound.config_spec
        config = {
            "block_sizes": [64, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_split_k_cluster": True,
            "tcgen05_split_k": 4,
            "tcgen05_ab_stages": 4,
        }
        code = bound.to_code(helion.Config(**config))
        scatter = code.index("st_async_f32x4")
        owner = code.index("if skc_owner == tcgen05_split_k_idx:", scatter)
        assert code.index("tcgen05_st_tkv_") > owner
        assert "shuffle_sync_bfly(tcgen05_st_tki_2_0, offset=2)" in code
        for split in (2, 4):
            spec.normalize(config | {"tcgen05_split_k": split})
        for override in (
            {"tcgen05_split_k": 8},
            {"tcgen05_split_k_cluster": False},
            {"pid_type": "flat"},
            {"tcgen05_split_k_exchange": "output"},
            {"tcgen05_warp_spec_ab_load_warps": 2},
        ):
            with pytest.raises(exc.InvalidConfig):
                spec.normalize(config | override)
            fixed = config | override
            spec.normalize(fixed, _fix_invalid=True)
            assert fixed.get("tcgen05_split_k", 1) == 1
            spec.normalize(fixed)
        # A subtile owner only sees some columns. It cannot reduce a row.
        wide = torch.empty((64, 2048), dtype=x.dtype)
        wide_spec = _router_topk_kernel._bind_isolated((x, wide)).config_spec
        with pytest.raises(exc.InvalidConfig, match="thread-owned"):
            wide_spec.normalize(dict(config))
        wide_spec.normalize(config | {"tcgen05_c_store_mode": "direct"})

        # An incomplete M tile cannot exchange all of its rows. A matrix
        # store beside the sum needs a separate owner for each column.
        edge = _router_topk_kernel._bind_isolated((x[:-1], w))
        matrix = full_width_store._bind_isolated((x, w.T, True))
        for bound in (edge, matrix):
            with pytest.raises(exc.InvalidConfig):
                bound.config_spec.normalize(dict(config))


def test_staged_single_store_needs_the_complete_accumulator() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1024, 2048), dtype=torch.bfloat16)
        w = torch.empty((128, 2048), dtype=x.dtype)
        out = torch.empty((1024, 128), dtype=x.dtype)
        spec = scale_by_row_sum._bind_isolated((x, w, out)).config_spec
        # A single matrix store can still require two TMEM passes.
        # For all ones, writing y * y.sum(1) from half the K loop gives
        # 1024 * (128 * 1024) instead of 2048 * (128 * 2048).
        for pid, cluster in (
            ("flat", 1),
            ("persistent_blocked", 1),
            ("persistent_blocked", 2),
        ):
            config = {
                "pid_type": pid,
                "block_sizes": [128 * cluster, 64],
                "tcgen05_cluster_m": cluster,
                "tcgen05_cluster_n": cluster,
                "tcgen05_ab_stages": 3,
            }
            if cluster == 1:
                spec.normalize(dict(config))
            with pytest.raises(exc.InvalidConfig, match="tcgen05_split_k"):
                spec.normalize(config | {"tcgen05_split_k": 2})


def test_router_topk_softmax_analysis() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        w = torch.empty((64, 256), dtype=torch.bfloat16)
        bk = _router_topk_kernel._bind_isolated((x, w))
        plan = _staged_plan(bk)
        assert plan is not None
        assert not plan.needs_second_tmem_pass
        assert len(plan.online_lse_pairs) == 1
        assert any(
            r.op == "topk" and r.k_top == 4 and r.softmax_fused for r in plan.reductions
        )
        assert any(s.kind == "topk_values" and s.topk_renormalize for s in plan.stores)
        assert not plan.has_tile_store


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiled_softmax_topk_codegen_kernel(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_w = torch.empty([m, 4], dtype=torch.float32, device=x.device)
    out_i = torch.empty([m, 4], dtype=torch.int32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        p = torch.softmax(acc, -1)
        v, i = torch.topk(p, 4, -1)
        v = v / torch.sum(v, -1, keepdim=True)
        out_w[tile_m, :] = v
        out_i[tile_m, :] = i.to(torch.int32)
    return out_w, out_i


def test_tiled_softmax_topk_codegen_and_all_neg_inf_lse_nan() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 128), dtype=torch.bfloat16)
        bk = _tiled_softmax_topk_codegen_kernel._bind_isolated((x, wt))
        cfg = helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
        )
        code = bk.to_code(cfg)
        assert "tcgen05_st_tkv_" in code
        assert "tcgen05_st_lse_nm" in code
        assert "tcgen05_st_tk_rsum" in code
        assert "float('nan')" in code

        # Masked load of tile_n.index in an online-LSE epilogue: accepted
        # without extra_mask, declined with extra_mask (never drop extra_mask).
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def _unmasked_lse_tile_index_kernel(
            x_in: torch.Tensor, w_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m_d, k_d = x_in.size()
            _, n_d = w_in.size()
            pm = torch.empty([m_d, 1], dtype=torch.float32, device=x_in.device)
            ps = torch.empty([m_d, 1], dtype=torch.float32, device=x_in.device)
            pt = torch.empty([m_d, 1], dtype=torch.float32, device=x_in.device)
            for tm, tn in hl.tile([m_d, n_d], block_size=[None, 128]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_d):
                    acc = torch.addmm(acc, x_in[tm, tk], w_in[tk, tn])
                mx = torch.amax(acc, 1)
                se = torch.sum(torch.exp(acc - mx[:, None]), 1)
                cols = tn.index
                pt[tm, tn.id] = torch.sum(torch.where(cols[None, :] == 0, acc, 0.0), 1)
                pm[tm, tn.id] = mx
                ps[tm, tn.id] = se
            return pm, ps, pt

        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def _masked_lse_tile_index_kernel(
            x_in: torch.Tensor, w_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m_d, k_d = x_in.size()
            _, n_d = w_in.size()
            pm = torch.empty([m_d, 1], dtype=torch.float32, device=x_in.device)
            ps = torch.empty([m_d, 1], dtype=torch.float32, device=x_in.device)
            pt = torch.empty([m_d, 1], dtype=torch.float32, device=x_in.device)
            for tm, tn in hl.tile([m_d, n_d], block_size=[None, 128]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_d):
                    acc = torch.addmm(acc, x_in[tm, tk], w_in[tk, tn])
                mx = torch.amax(acc, 1)
                se = torch.sum(torch.exp(acc - mx[:, None]), 1)
                cols = hl.load(tn.index, [slice(None)], extra_mask=tn.index >= 16)
                pt[tm, tn.id] = torch.sum(torch.where(cols[None, :] == 0, acc, 0.0), 1)
                pm[tm, tn.id] = mx
                ps[tm, tn.id] = se
            return pm, ps, pt

        bk_unmasked = _unmasked_lse_tile_index_kernel._bind_isolated((x, wt))
        assert bk_unmasked.config_spec.tcgen05.staged_epilogue
        bk_masked = _masked_lse_tile_index_kernel._bind_isolated((x, wt))
        assert not bk_masked.config_spec.tcgen05.staged_epilogue

        # Stage-2 nibble-pack int64 proof: bounded OR+add chain is accepted,
        # while the OR+add chain whose bound exceeds 32767 is declined.
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def _bounded_or_nibble_stage2_kernel(
            x_in: torch.Tensor, w_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m_d, k_d = x_in.size()
            _, n_d = w_in.size()
            q = torch.empty([m_d, n_d // 2], dtype=torch.uint8, device=x_in.device)
            sf = torch.empty([m_d, n_d // 16], dtype=torch.float32, device=x_in.device)
            for tm, tn in hl.tile([m_d, n_d], block_size=[None, 128]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_d):
                    acc = torch.addmm(acc, x_in[tm, tk], w_in[tk, tn])
                nb = tn.block_size // 16
                s = torch.amax(acc.abs().reshape(tm, nb, 16), 2)
                scaled = (acc.reshape(tm, nb, 16) / (s[:, :, None] + 1e-6)).reshape(
                    tm, tn
                )
                c = scaled > 0.0
                a_i = torch.where(c, 1, 2)
                b_i = torch.where(c, 2, 1)
                t_i = (a_i | b_i) + 4
                code = torch.where(c, t_i, 1)
                packed = torch.sum(
                    code.reshape(tm, tn.block_size // 2, 2)
                    << (hl.arange(0, 2) * 4)[None, None, :],
                    2,
                ).to(torch.uint8)
                q[tm, tn.begin // 2 + hl.arange(0, tn.block_size // 2)] = packed
                sf[tm, tn.begin // 16 + hl.arange(0, nb)] = s
            return q, sf

        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def _overflow_or_nibble_stage2_kernel(
            x_in: torch.Tensor, w_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m_d, k_d = x_in.size()
            _, n_d = w_in.size()
            q = torch.empty([m_d, n_d // 2], dtype=torch.uint8, device=x_in.device)
            sf = torch.empty([m_d, n_d // 16], dtype=torch.float32, device=x_in.device)
            for tm, tn in hl.tile([m_d, n_d], block_size=[None, 128]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_d):
                    acc = torch.addmm(acc, x_in[tm, tk], w_in[tk, tn])
                nb = tn.block_size // 16
                s = torch.amax(acc.abs().reshape(tm, nb, 16), 2)
                scaled = (acc.reshape(tm, nb, 16) / (s[:, :, None] + 1e-6)).reshape(
                    tm, tn
                )
                c = scaled > 0.0
                a_i = torch.where(c, 1, 2)
                b_i = torch.where(c, 2, 1)
                c32767 = torch.where(c, 32767, 32767)
                code = ((a_i | b_i) + 32765) | c32767
                packed = torch.sum(
                    code.reshape(tm, tn.block_size // 2, 2)
                    << (hl.arange(0, 2) * 4)[None, None, :],
                    2,
                ).to(torch.uint8)
                q[tm, tn.begin // 2 + hl.arange(0, tn.block_size // 2)] = packed
                sf[tm, tn.begin // 16 + hl.arange(0, nb)] = s
            return q, sf

        bk_ok_or = _bounded_or_nibble_stage2_kernel._bind_isolated((x, wt))
        assert bk_ok_or.config_spec.tcgen05.staged_epilogue
        bk_ovf = _overflow_or_nibble_stage2_kernel._bind_isolated((x, wt))
        assert not bk_ovf.config_spec.tcgen05.staged_epilogue


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _amin_and_mean_2pass_kernel(
    x: torch.Tensor, wt: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        mn = torch.amin(acc, 1, keepdim=True)
        mu = torch.mean(acc, 1, keepdim=True)
        out[tile_m, tile_n] = ((acc - mn - mu) * scale[1]).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lse_ce_int64_target_kernel(
    x: torch.Tensor,
    wt: torch.Tensor,
    target: torch.Tensor,
    pmax: torch.Tensor,
    psum: torch.Tensor,
    ptl: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        vf = acc.to(x.dtype).to(torch.float32)
        mx = torch.amax(vf, 1)
        pmax[tile_m, tile_n.id] = mx
        psum[tile_m, tile_n.id] = torch.sum(torch.exp(vf - mx[:, None]), 1)
        hit = tile_n.index[None, :] == target[tile_m][:, None]
        ptl[tile_m, tile_n.id] = torch.sum(torch.where(hit, vf, 0.0), 1)
    return pmax, psum, ptl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bad_multi_tile_store_kernel(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    a_out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    b_out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        mx = torch.amax(acc, 1, keepdim=True)
        a_out[tile_m, tile_n] = acc.to(x.dtype)
        b_out[tile_m, tile_n] = (acc - mx).to(x.dtype)
    return a_out, b_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bad_dependent_var_kernel(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        mu = torch.mean(acc, 1, keepdim=True)
        var = torch.mean((acc - mu) * (acc - mu), 1, keepdim=True)
        out[tile_m, tile_n] = ((acc - mu) * torch.rsqrt(var + 1e-6)).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bad_topk_smallest_kernel(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0)
    out_w = torch.empty([m, 4], dtype=torch.float32, device=x.device)
    out_i = torch.empty([m, 4], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[:, tile_k].T)
        v, i = torch.topk(acc, 4, -1, largest=False)
        out_w[tile_m, :] = v
        out_i[tile_m, :] = i.to(torch.int32)
    return out_w, out_i


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bad_row_index_mask_kernel(
    x: torch.Tensor, wt: torch.Tensor, pmax: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        masked = torch.where(
            tile_m.index[:, None] >= tile_n.index[None, :], acc, float("-inf")
        )
        mx = torch.amax(masked, 1)
        pmax[tile_m, tile_n.id] = mx
    return pmax


def test_staged_epilogue_guards_amin_mean_int64_target_and_ewg_refusal() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 512), dtype=torch.bfloat16)
        scale = torch.empty((2,), dtype=torch.float32)
        bk_am = _amin_and_mean_2pass_kernel._bind_isolated((x, wt, scale))
        cfg = helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        code_am = bk_am.to_code(cfg)
        assert "cute.arch.fmin(" in code_am
        assert "scale[1]" in code_am
        # Tiled mean divides by active tile width 128 (1/128 = 0.0078125), NOT global N=512.
        assert "0.0078125" in code_am

        # tcgen05_epi_warp_groups=2 is cleanly refused during normalization.
        cfg_ewg2 = helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_epi_warp_groups=2,
            tcgen05_c_stages=2,
        )
        with pytest.raises(exc.InvalidConfig):
            bk_am.to_code(cfg_ewg2)

        # int64 target row gather lowers with safe [0, n_size) Int32 clamping & -inf LSE guard.
        target = torch.empty((512,), dtype=torch.int64)
        pmax = torch.empty((512, 4), dtype=torch.float32)
        psum = torch.empty((512, 4), dtype=torch.float32)
        ptl = torch.empty((512, 4), dtype=torch.float32)
        bk_ce = _lse_ce_int64_target_kernel._bind_isolated(
            (x, wt, target, pmax, psum, ptl)
        )
        plan_ce = _staged_plan(bk_ce)
        assert plan_ce is not None
        code_ce = bk_ce.to_code(cfg)
        assert "cutlass.Int64(" in code_ce
        assert "tcgen05_st_lse_msub" in code_ce

        # Negative admission guards: multi tile store, non-LSE dependent reduction,
        # topk(largest=False), and tile_m.index must all be declined.
        assert (
            _staged_plan(_bad_multi_tile_store_kernel._bind_isolated((x, wt))) is None
        )
        assert _staged_plan(_bad_dependent_var_kernel._bind_isolated((x, wt))) is None
        w64 = torch.empty((64, 256), dtype=torch.bfloat16)
        assert _staged_plan(_bad_topk_smallest_kernel._bind_isolated((x, w64))) is None
        assert (
            _staged_plan(_bad_row_index_mask_kernel._bind_isolated((x, wt, pmax)))
            is None
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gelu_bf16_new_var_lshift_slot_aux_kernel(
    x: torch.Tensor,
    wt: torch.Tensor,
    b2: torch.Tensor,
    tanh_approx: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=torch.uint8, device=x.device)
    pmax = torch.empty([m, n // 128], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc
        y = y + b2[tile_n, 1].to(torch.float32)
        y16 = y.to(torch.bfloat16)
        if tanh_approx:
            g = F.gelu(y16, approximate="tanh").to(torch.float32)
        else:
            g = F.gelu(y16).to(torch.float32)
        mx = torch.amax(torch.abs(g), 1)
        pmax[tile_m, tile_n.id] = mx
        code = ((g > mx[:, None] * 0.5).to(torch.int32) << 3) | (g > 0.0).to(
            torch.int32
        )
        out[tile_m, tile_n] = code.to(torch.uint8)
    return out, pmax


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=True, autotune_effort="none"
)
def _lse_fastmath_overalloc_partials_kernel(
    x: torch.Tensor, wt: torch.Tensor, pmax: torch.Tensor, psum: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    logits = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        logits[tile_m, tile_n] = acc.to(x.dtype)
        mx = torch.amax(acc, 1)
        pmax[tile_m, tile_n.id] = mx
        psum[tile_m, tile_n.id] = torch.sum(torch.exp(acc - mx[:, None]), 1)
    return logits, pmax, psum


def test_gelu_bf16_rounding_new_var_lshift_slot_aux_and_fastmath_lse_codegen() -> None:
    """Verify _new_var aliasing, bf16 result rounding on _gelu_erf and
    _gelu_tanh_approx, constant-shift bitwise_left_shift, tiled col_aux
    t[tile_n, slot], fast_math=True online-LSE, and that over-allocated
    partial_row buffers still index by the physical tile BN."""
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 512), dtype=torch.bfloat16)
        b2 = torch.empty((512, 2), dtype=torch.bfloat16)
        cfg128 = helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        for tanh_approx, gelu_marker in (
            (False, "_cute_gelu_erf_exact_f32x2"),
            (True, "tanh("),
        ):
            bk = _gelu_bf16_new_var_lshift_slot_aux_kernel._bind_isolated(
                (x, wt, b2, tanh_approx)
            )
            assert _staged_plan(bk) is not None
            code = bk.to_code(cfg128)
            assert gelu_marker in code
            # bf16 GELU rounds back to BFloat16 before widening to Float32.
            assert ".to(cutlass.BFloat16).to(cutlass.Float32)" in code
            # Constant << 3 lowers to bit-exact * cutlass.Int32(8) on TensorSSA.
            assert "* cutlass.Int32(8)" in code
            # Tiled col_aux b2[tile_n, 1] indexes slot 1.
            assert ", cutlass.Int32(1)]" in code

        # fast_math=True online-LSE with over-allocated [512, 4] partials at
        # BN=256 must keep tile_n.id == n_off // 256 (never infer 128-col strips).
        pmax = torch.empty((512, 4), dtype=torch.float32)
        psum = torch.empty((512, 4), dtype=torch.float32)
        bk_lse = _lse_fastmath_overalloc_partials_kernel._bind_isolated(
            (x, wt, pmax, psum)
        )
        assert _staged_plan(bk_lse) is not None
        cfg256 = helion.Config(
            block_sizes=[128, 256, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        code_lse = bk_lse.to_code(cfg256)
        assert "fastmath=True" in code_lse
        assert "tcgen05_st_lse_msub" in code_lse
        assert "// cutlass.Int32(256)" in code_lse
        assert "_st_strip" not in code_lse
        # Unused terminal float->float cast is skipped in emit_fx_dag.
        assert "tcgen05_st_p1_1" not in code_lse
        assert "(128, 64)" in code_lse


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_where_stage2_and_f32_sf_kernel(
    x: torch.Tensor,
    wt: torch.Tensor,
    use_where: hl.constexpr,
    bf16_div: hl.constexpr = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    q = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty([m, n // 32], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        g = acc.reshape(tile_m, -1, 32)
        amax = torch.amax(torch.abs(g), dim=-1)
        scale = torch.where(amax > 0.0, amax / 448.0, 1.0)
        sf[tile_m, tile_n.begin // 32 + hl.arange(0, tile_n.block_size // 32)] = scale
        if use_where:
            qv = torch.where((amax > 0.0)[:, :, None], g / scale[:, :, None], 0.0)
        elif bf16_div:
            qv = (g.to(torch.bfloat16) / scale.to(torch.bfloat16)[:, :, None]).to(
                torch.float32
            )
        else:
            qv = g / scale[:, :, None]
        q[tile_m, tile_n] = qv.reshape(tile_m, tile_n).to(torch.float8_e4m3fn)
    return q, sf


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _aliased_terminal_cast_topk_kernel(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    logits = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    vals = torch.empty([m, 4], dtype=torch.float32, device=x.device)
    idxs = torch.empty([m, 4], dtype=torch.int32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        v = acc.to(torch.bfloat16)
        logits[tile_m, tile_n] = v
        u = v
        tv, ti = torch.topk(u.to(torch.float32), 4, dim=-1)
        vals[tile_m, :] = tv
        idxs[tile_m, :] = ti.to(torch.int32)
    return logits, vals, idxs


def test_hoist_s2_where_refusal_u64_sf_and_aliased_cast_skip_codegen() -> None:
    """Verify (1) multi-group Stage 2 containing a scalar-broadcast ``where``
    declines ``hoist_s2_vec`` (never passing a TensorSSA to ``cute.full``),
    (2) contiguous 4-byte float32 scale factors coalesce into ``cutlass.Uint64``
    stores, and (3) a terminal cast read through an alias is NOT skipped."""
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 512), dtype=torch.bfloat16)
        cfg = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        # 1. Pure div Stage 2 hoists cleanly AND float32 sf coalesces via Uint64;
        #    without fast_math it preserves vector division, while with fast_math
        #    it broadcasts 1.0 / s1b_var and multiplies.
        bk_div = _mxfp8_where_stage2_and_f32_sf_kernel._bind_isolated((x, wt, False))
        code_div = bk_div.to_code(cfg)
        assert "tcgen05_st_s1b_v" in code_div
        assert "dtype=cutlass.Uint64" in code_div
        assert "// cutlass.Int32(64)" in code_div
        assert "cutlass.Float32(1.0) /" not in code_div

        fm_k = helion.kernel(
            _mxfp8_where_stage2_and_f32_sf_kernel.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            fast_math=True,
        )
        bk_div_fm = fm_k._bind_isolated((x, wt, False, False))
        code_div_fm = bk_div_fm.to_code(cfg)
        assert "cutlass.Float32(1.0) /" in code_div_fm
        assert "* tcgen05_st_s1b_l" in code_div_fm

        # Low-precision (bf16) quotient must decline the reciprocal rewrite so
        # its explicit 16-bit rounding is preserved even under fast_math=True.
        bk_div_bf16 = fm_k._bind_isolated((x, wt, False, True))
        code_div_bf16 = bk_div_bf16.to_code(cfg)
        assert "cutlass.Float32(1.0) /" not in code_div_bf16
        assert "_cute_bf16_roundtrip_f32x2" in code_div_bf16

        # 2. Scalar-broadcast ``where`` in Stage 2 declines hoist_s2_vec cleanly.
        bk_wh = _mxfp8_where_stage2_and_f32_sf_kernel._bind_isolated((x, wt, True))
        code_wh = bk_wh.to_code(cfg)
        assert "tcgen05_st_s1b_v" not in code_wh
        assert "cute.full(" in code_wh

        # 3. Aliased terminal cast consumed by top-k must NOT be skipped
        #    (bf16 -> f32 roundtrip lowers to packed _cute_bf16_roundtrip_f32x2).
        wt_tk = torch.empty((256, 128), dtype=torch.bfloat16)
        bk_tk = _aliased_terminal_cast_topk_kernel._bind_isolated((x, wt_tk))
        assert _staged_plan(bk_tk) is not None
        code_tk = bk_tk.to_code(cfg)
        assert "tcgen05_st_tkv_" in code_tk
        assert "_cute_bf16_roundtrip_f32x2(tcgen05_st_acc1)" in code_tk

        # 4. Reduction over a broadcast scalar constant (torch.full_like) must
        #    be declined by analyze_tcgen05_staged_epilogue (falls back cleanly).
        bk_const = _const_reduction_staged_decline_kernel._bind_isolated((x, wt_tk))
        assert _staged_plan(bk_const) is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _const_reduction_staged_decline_kernel(
    x: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        mu = torch.mean(torch.full_like(acc, 1.0), dim=1, keepdim=True)
        out[tile_m, tile_n] = (acc * mu).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _full_width_reduce_to_float(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, mode: hl.constexpr
) -> None:
    m, k = x.shape
    n = w.size(1)
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], w[t, :])
        v = acc.to(x.dtype)
        if mode == "sum":
            out[i] = v.sum(1).float()
        elif mode == "mean":
            out[i] = v.mean(1).float() + 0.5
        elif mode == "fp32":
            out[i] = v.sum(1, dtype=torch.float32)
        elif mode == "offset":
            out[i + 1] = v.sum(1).float()
        elif mode == "broadcast":
            out[i] = v.reshape(1, -1).sum(1).expand(v.size(0)).float()
        elif mode == "narrow_exp":
            out[i] = torch.exp(v - v.amax(1)[:, None]).sum(1, dtype=torch.float32)
        elif mode == "narrow_input":
            out[i] = acc.sum(1, dtype=x.dtype).float()
        elif mode == "integer":
            out[i] = v.int().sum(1).float()


@pytest.mark.parametrize(
    "dtype,cast", [(torch.bfloat16, "BFloat16"), (torch.float16, "Float16")]
)
def test_full_width_reduction_rounds_before_widening(
    dtype: torch.dtype, cast: str
) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=dtype)
        w = torch.empty((32, 256), dtype=dtype).T
        out = torch.empty((512,), dtype=torch.float32)

        def render(mode: str) -> str:
            bk = _full_width_reduce_to_float._bind_isolated((x, w, out, mode))
            return bk.to_code(bk.config_spec.default_config())

        rounded = f"cutlass.Float32(cutlass.{cast}(tcgen05_st_r0))"
        assert f"out[tcgen05_st_row] = {rounded}" in render("sum")
        mean = render("mean")
        assert mean.index("tcgen05_st_r0 * cutlass.Float32(0.03125)") < mean.index(
            f"{rounded} + 0.5"
        )
        assert "out[tcgen05_st_row] = tcgen05_st_r0" in render("fp32")


@pytest.mark.parametrize(
    "mode,size",
    [
        ("sum", 513),
        ("offset", 512),
        ("integer", 512),
        ("broadcast", 512),
        ("narrow_input", 512),
        ("narrow_exp", 512),
    ],
)
def test_full_width_reduction_declines_unsupported_store(mode: str, size: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        w = torch.empty((32, 256), dtype=torch.bfloat16).T
        out = torch.empty((size,), dtype=torch.float32)
        bk = _full_width_reduce_to_float._bind_isolated((x, w, out, mode))
        assert _staged_plan(bk) is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _subgroup_sum_to_float(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = w.size(1)
    sums = torch.empty((m, n // 32), dtype=torch.float32, device=x.device)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], w[t, j])
        groups = acc.to(x.dtype).reshape(i.block_size, -1, 32)
        sums[i, j.begin // 32 + hl.arange(0, j.block_size // 32)] = groups.sum(
            -1
        ).float()
    return sums


def test_subgroup_sum_rounds_before_widening() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        w = torch.empty((256, 128), dtype=torch.bfloat16)
        bk = _subgroup_sum_to_float._bind_isolated((x, w))
        code = bk.to_code(helion.Config(block_sizes=[128, 128, 64], pid_type="flat"))
        assert "cutlass.Float32(cutlass.BFloat16(tcgen05_st_gred))" in code
        with pytest.raises(exc.BackendUnsupported, match="sub-group"):
            bk.to_code(helion.Config(block_sizes=[64, 128, 64], pid_type="flat"))


@pytest.mark.parametrize("block_m", [64, 128])
def test_staged_epilogue_divides_physical_width(block_m: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1024, 256), dtype=torch.bfloat16)
        w = torch.empty((80, 256), dtype=x.dtype)
        out = torch.empty((1024, 80), dtype=x.dtype)
        bk = scale_by_row_sum._bind_isolated((x, w, out))
        code = bk.to_code(helion.Config(block_sizes=[block_m, 64], pid_type="flat"))
        assert f"cute.flat_divide(tcgen05_st_tAcc, ({block_m}, 16))" in code
        assert "'epi_tile_n': 16" in code


@pytest.mark.parametrize(
    "l2_bytes,group",
    [
        (135_528_448, 1),  # GB300, all 16 row tiles fit in one group.
        (126 << 20, 8),
    ],
)
def test_staged_epilogue_searches_resident_clc(l2_bytes: int, group: int) -> None:
    with (
        gb300_target(),
        forbid_cuda_work(),
        patch(
            "helion._compiler.cute.autotune.heuristics.cute._device_l2_bytes",
            return_value=l2_bytes,
        ),
    ):
        x = torch.empty((4096, 4096), dtype=torch.bfloat16)
        wt = torch.empty((32000, 4096), dtype=torch.bfloat16).T
        tgt = torch.empty((4096,), dtype=torch.int64)
        partials = tuple(torch.empty((4096, 125)) for _ in range(3))
        staged = _lse_ce_kernel._bind_isolated((x, wt, tgt, *partials))
        plain = plain_mm._bind_isolated((x, wt))
        for bound in (plain, staged):
            generation = bound.config_spec.create_config_generation()
            deep = [
                config
                for _, config in generation.seed_flat_config_pairs()
                if config.block_sizes == [256, 256, 64]
                and config.get("tcgen05_ab_stages") == 6
                and config.get("tcgen05_persistence_model") == "clc_persistent"
                and config.get("tcgen05_cluster_n") == 1
            ]
            assert any(c.get("l2_groupings") == [4] for c in deep)
            resident = [
                c
                for c in deep
                if c.get("l2_groupings") == [group]
                and c.get("cute_compiler_pipeline") == "opt2"
            ]
            if bound is plain:
                assert not resident
                continue
            assert len(resident) == 1
            if group == 1:
                code = bound.to_code(resident[0])
                assert "PipelineClcFetchAsync" in code
                assert "tcgen05_st_lse_nm" in code
                assert "num_pid_in_group" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_group_softmax(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for g, i in hl.tile([w.size(0), x.size(0)], block_size=[1, None]):
        acc = hl.zeros([i, w.size(1)], dtype=torch.float32)
        for t in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[i, t], w[g.begin, :, t].T)
        e = torch.exp(acc - acc.amax(-1, keepdim=True))
        out[i, g.begin, :] = (e / e.sum(-1, keepdim=True)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_group_rms(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for g, i in hl.tile([w.size(0), x.size(0)], block_size=[1, None]):
        acc = hl.zeros([i, w.size(1)], dtype=torch.float32)
        for t in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[i, t], w[g.begin, :, t].T)
        scale = torch.rsqrt((acc * acc).mean(-1, keepdim=True) + 1e-6)
        out[i, g.begin, :] = (acc * scale).to(out.dtype)


@pytest.mark.parametrize(
    "kernel, effort, tiles",
    [
        (_column_group_softmax, "full", [[256, 128]]),
        # HeuristicSearch starts from eight seeds and then tries opt2.
        (_column_group_softmax, "quick", []),
        (_column_group_rms, "full", []),
    ],
    ids=["exp per element", "quick search", "rsqrt per row"],
)
def test_opt2_seed_of_a_staged_epilogue(
    kernel: helion.Kernel[None], effort: str, tiles: list[list[int]]
) -> None:
    # On 6912 x 3200 with K = 1024, the softmax on the widest tile takes
    # 46.2 us as compiled by default and 34.4 with --opt-level 2 (GB300).
    # Every seed asked for the default, so a search dropped the tile.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((6912, 1024), dtype=torch.bfloat16)
        w = torch.empty((25, 128, 1024), dtype=x.dtype)
        out = torch.empty((6912, 25, 128), dtype=x.dtype)
        tuned = helion.kernel(
            kernel.fn, backend="cute", static_shapes=True, autotune_effort=effort
        )
        seeds = tuned._bind_isolated((x, w, out)).config_spec.compiler_seed_configs
    opt2 = [
        seed.config["block_sizes"]
        for seed in seeds
        if seed.config.get("cute_compiler_pipeline") == "opt2"
    ]
    assert opt2 == tiles
