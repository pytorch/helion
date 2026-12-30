from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
import helion.language as hl


def _require_sm100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family tcgen05 GPU required")


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_bshd_qk_fp32_gpu(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, skv], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            kt = k[tile_b.begin, tile_n, tile_h.begin, tile_k]
            acc = torch.addmm(acc, qt, kt.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_bshd_qk_swap_fp32_gpu(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_n, tile_m in hl.tile(
        [b, h, skv, sq], block_size=[1, 1, None, 16]
    ):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(d):
            kt = k[tile_b.begin, tile_n, tile_h.begin, tile_k]
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            acc = torch.addmm(acc, kt, qt.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc.T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_pv_nmajor_gpu(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bh, sq, skv = p.size()
    b, _, h, d = v.size()
    p4 = p.view(b, h, sq, skv)
    out = torch.empty([b, h, sq, d], dtype=p.dtype, device=p.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, d], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(skv):
            acc = torch.addmm(
                acc,
                p4[tile_b.begin, tile_h.begin, tile_m, tile_k],
                v[tile_b.begin, tile_k, tile_h.begin, tile_n],
            )
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out.view(bh, sq, d)


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_relu_gpu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([n, m], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = torch.relu(acc).to(out.dtype).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_col_major_gpu(
    a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device).T
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = acc.to(out.dtype).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_padded_gpu(
    a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.zeros([n + 128, m], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = acc.to(out.dtype).T
    return out


@helion.kernel(
    static_shapes=False,
    backend="cute",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _rank2_transposed_store_padded_dynamic_gpu(
    a: torch.Tensor, b_nk: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b_nk.size(0)
    m = hl.specialize(m)
    n = hl.specialize(n)
    k = hl.specialize(k)
    # Reshape on the host after specializing M/N/K so A/B have static shapes
    # and reach tcgen05 while ``out`` keeps symbolic extents.
    a2 = a.reshape(m, k)
    b2 = b_nk.reshape(n, k)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a2[tile_m, tile_k], b2[tile_n, tile_k].T)
        out[tile_n, tile_m] = acc.to(a.dtype).T
    return out


@helion.kernel(
    static_shapes=False,
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _product_into_one_known_extent_gpu(
    a: torch.Tensor, b_nk: torch.Tensor, out: torch.Tensor, known_dim: hl.constexpr
) -> None:
    m, k = a.size()
    n = b_nk.size(0)
    m = hl.specialize(m)
    n = hl.specialize(n)
    k = hl.specialize(k)
    # The other extent of ``out`` is known only when the kernel runs.
    hl.specialize(out.size(known_dim))
    a2 = a.reshape(m, k)
    b2 = b_nk.reshape(n, k)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a2[tile_m, tile_k], b2[tile_n, tile_k].T)
        out[tile_m, tile_n] = acc.to(a.dtype)


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _biased_product_into_gpu(
    a: torch.Tensor, b_nk: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = a.size()
    n = b_nk.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b_nk[tile_n, tile_k].T)
        out[tile_m, tile_n] = (acc + bias[tile_n].to(torch.float32)).to(a.dtype)


@pytest.mark.parametrize(
    ("biased", "m", "n", "rows", "cols", "block_sizes"),
    [
        (False, 4096, 64, 4100, 16, None),  # The default tile has 16 columns.
        (False, 4096, 512, 4100, 253, [128, 256, 64]),
        (False, 512, 512, 30, 520, [128, 256, 64]),
        (False, 4096, 512, 4100, 520, [128, 256, 64]),  # Nothing is cut off.
        (True, 512, 512, 30, 512, None),
        (True, 512, 512, 30, 512, [128, 256, 64]),
        (True, 4096, 512, 4096, 253, [128, 256, 64]),
    ],
)
def test_a_tile_past_a_short_output_stores_nothing_gpu(
    biased: bool, m: int, n: int, rows: int, cols: int, block_sizes: list[int] | None
) -> None:
    """With CuTe DSL 4.9.0 such a tile stored over the first one."""
    _require_sm100()

    def small_integers(*shape: int) -> torch.Tensor:
        # Every product and sum is exact in BF16.
        return torch.randint(-1, 2, shape, device=DEVICE, dtype=torch.bfloat16)

    a, b_nk = small_integers(m, 128), small_integers(n, 128)
    # TMA cannot store rows that lie an odd number of elements apart.
    storage = torch.full((rows, cols + 1 + cols % 2), 7.0, device=DEVICE, dtype=a.dtype)
    out = storage[:, :cols]
    product = (a.float() @ b_nk.float().T)[:rows, :cols]
    if biased:
        bias = small_integers(cols)
        product += bias
        kernel, args = _biased_product_into_gpu, (a, b_nk, bias, out)
    else:
        kernel, args = _product_into_one_known_extent_gpu, (a, b_nk, out, int(rows > m))
    bound = kernel._bind_isolated(args)
    config = bound.config_spec.default_config()
    if block_sizes is not None:
        config = helion.Config(**{**config.config, "block_sizes": block_sizes})
    assert "cute.nvgpu.tcgen05" in bound.to_code(config)
    expected = torch.full_like(storage, 7.0)
    expected[:m, : min(n, cols)] = product
    bound.compile_config(config)(*args)
    assert torch.equal(storage, expected)


def test_rank4_nested_batch_tma_and_clc_gpu() -> None:
    """Verify SM100 execution for rank-4 nested [1, 1] batched TMA matmuls
    (prefill static_persistent + clc_persistent, decode M=1, and N-major B PV)."""
    _require_sm100()
    torch.manual_seed(7)

    # 1. Prefill BSHD QK^T (static_persistent default + clc_persistent seed).
    q = torch.randn(2, 1024, 8, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    k = torch.randn(2, 1024, 8, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref = torch.matmul(q.permute(0, 2, 1, 3).float(), k.permute(0, 2, 3, 1).float())
    bk = _rank4_bshd_qk_fp32_gpu._bind_isolated((q, k))
    dc = bk.config_spec.default_config()
    dc_code = bk.to_code(dc)
    assert "tcgen05_ab_tma" in dc_code
    assert "tcgen05_d_tma" in dc_code
    out_dc = bk.compile_config(dc, allow_print=False)(q, k)
    assert torch.allclose(out_dc, ref, rtol=1e-2, atol=1e-2)

    clc_seeds = [
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.get("tcgen05_persistence_model") == "clc_persistent"
    ]
    assert clc_seeds, "expected clc_persistent seed"
    out_clc = bk.compile_config(clc_seeds[0], allow_print=False)(q, k)
    assert torch.allclose(out_clc, ref, rtol=1e-2, atol=1e-2)

    # 2. Decode M=1 rank-4 BSHD QK^T with 128-bit vector SIMT store.
    qd = torch.randn(8, 1, 16, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    kd = torch.randn(8, 1024, 16, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref_d = torch.matmul(qd.permute(0, 2, 1, 3).float(), kd.permute(0, 2, 3, 1).float())
    bk_d = _rank4_bshd_qk_fp32_gpu._bind_isolated((qd, kd))
    dc_d = bk_d.config_spec.default_config()
    assert "tcgen05_ab_tma" in bk_d.to_code(dc_d)
    out_d = bk_d.compile_config(dc_d, allow_print=False)(qd, kd)
    assert torch.allclose(out_d, ref_d, rtol=1e-2, atol=1e-2)

    # 3. N-major B rank-4 PV permute BMM.
    p = torch.randn(16, 512, 512, dtype=torch.bfloat16, device=DEVICE) * 0.125
    v = torch.randn(2, 512, 8, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref_pv = (
        torch.matmul(p.view(2, 8, 512, 512).float(), v.permute(0, 2, 1, 3).float())
        .to(torch.bfloat16)
        .view(16, 512, 128)
    )
    bk_pv = _rank4_pv_nmajor_gpu._bind_isolated((p, v))
    dc_pv = bk_pv.config_spec.default_config()
    pv_code = bk_pv.to_code(dc_pv)
    assert "tcgen05_ab_tma" in pv_code
    assert "tcgen05_d_tma" in pv_code
    out_pv = bk_pv.compile_config(dc_pv, allow_print=False)(p, v)
    assert torch.allclose(out_pv, ref_pv, rtol=2e-2, atol=2e-2)


def test_terminal_transpose_store_gpu() -> None:
    """Verify SM100 execution for terminal 2-D transpose output stores across
    rank-4 swap-AB BMM, rank-2 unary-epilogue transposed TMA store, column-major
    destination, and padded destination."""
    _require_sm100()
    torch.manual_seed(11)

    # 1. Rank-4 swap-AB BMM writing acc.T.
    q = torch.randn(2, 16, 4, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    k = torch.randn(2, 512, 4, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref = torch.matmul(q.permute(0, 2, 1, 3).float(), k.permute(0, 2, 3, 1).float())
    bk = _rank4_bshd_qk_swap_fp32_gpu._bind_isolated((q, k))
    cfg = bk.config_spec.compiler_seed_configs[0]
    assert "tcgen05_ab_tma" in bk.to_code(cfg)
    out = bk.compile_config(cfg, allow_print=False)(q, k)
    assert torch.allclose(out, ref, rtol=1e-2, atol=1e-2)

    # 2. Rank-2 GEMM (non-square M=256 != N=384) with unary relu + terminal
    #    transpose via transposed D TMA.
    a = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    b = torch.randn(128, 384, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref_relu = torch.relu(a.float() @ b.float()).to(torch.bfloat16).T.contiguous()
    bk_r = _rank2_transposed_store_relu_gpu._bind_isolated((a, b))
    dc_r = bk_r.config_spec.default_config()
    code_r = bk_r.to_code(dc_r)
    assert "tcgen05_ab_tma" in code_r
    assert "tcgen05_d_tma" in code_r
    out_r = bk_r.compile_config(dc_r, allow_print=False)(a, b)
    assert torch.allclose(out_r, ref_relu, rtol=2e-2, atol=2e-2)

    # 3. Column-major and padded non-square destinations via transposed SIMT store.
    ref_plain = (a.float() @ b.float()).to(torch.bfloat16).T
    bk_cm = _rank2_transposed_store_col_major_gpu._bind_isolated((a, b))
    out_cm = bk_cm.compile_config(
        bk_cm.config_spec.default_config(), allow_print=False
    )(a, b)
    assert torch.allclose(out_cm, ref_plain, rtol=2e-2, atol=2e-2)

    bk_pad = _rank2_transposed_store_padded_gpu._bind_isolated((a, b))
    out_pad = bk_pad.compile_config(
        bk_pad.config_spec.default_config(), allow_print=False
    )(a, b)
    assert torch.allclose(out_pad[:384], ref_plain, rtol=2e-2, atol=2e-2)
    assert torch.equal(out_pad[384:], torch.zeros_like(out_pad[384:]))

    # 4. Symbolically padded transposed output argument: rows 300:428 must stay 7.
    a_s = torch.randn(512, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    b_s = torch.randn(300, 128, dtype=torch.bfloat16, device=DEVICE) * 0.25
    out_s = torch.full((428, 512), 7.0, dtype=torch.bfloat16, device=DEVICE)
    ref_s = (a_s.float() @ b_s.float().T).to(torch.bfloat16).T
    bk_s = _rank2_transposed_store_padded_dynamic_gpu._bind_isolated((a_s, b_s, out_s))
    cfg_s = dict(bk_s.config_spec.default_config().config) | {
        "block_sizes": [256, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
    }
    bk_s.config_spec.normalize(cfg_s, _fix_invalid=True)
    cfg_s_obj = helion.Config(**cfg_s)
    code_s = bk_s.to_code(cfg_s_obj)
    assert "cute.nvgpu.tcgen05" in code_s
    assert "tcgen05_d_tma" not in code_s
    fn_s = bk_s.compile_config(cfg_s_obj, allow_print=False)
    fn_s(a_s, b_s, out_s)
    assert torch.allclose(out_s[:300], ref_s, rtol=2e-2, atol=2e-2)
    assert torch.equal(out_s[300:], torch.full_like(out_s[300:], 7.0))

    # 5. Symbolically smaller transposed output slice ``buf[:280]`` (N=300):
    #    rows 280:428 of the backing buffer must stay 7.
    buf_small = torch.full((428, 512), 7.0, dtype=torch.bfloat16, device=DEVICE)
    fn_s(a_s, b_s, buf_small[:280])
    assert torch.allclose(buf_small[:280], ref_s[:280], rtol=2e-2, atol=2e-2)
    assert torch.equal(buf_small[280:], torch.full_like(buf_small[280:], 7.0))


@helion.kernel(static_shapes=True, backend="cute")
def _one_x_for_all_heads_gpu(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    h, n, _ = w.size()
    out = torch.empty([h, m, n], dtype=x.dtype, device=x.device)
    for tile_h, tile_m, tile_n in hl.tile([h, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_h.begin, tile_n, tile_k].T)
        out[tile_h.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_one_x_of_a_batch_by_columns_gpu() -> None:
    # 320 rows leave the last tile of 256 with 64.
    _require_sm100()
    torch.manual_seed(5)
    x = torch.randn(192, 320, dtype=torch.bfloat16, device=DEVICE).T * 0.25
    w = torch.randn(3, 128, 192, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref = (x.float() @ w.float().mT).to(torch.bfloat16)
    bound = _one_x_for_all_heads_gpu.bind((x, w))
    for config in (
        helion.Config(
            block_sizes=[256, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=4,
        ),
        helion.Config(block_sizes=[64, 64, 64], pid_type="flat", tcgen05_ab_stages=4),
    ):
        out = bound.compile_config(config, allow_print=False)(x, w)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_ragged_batched_one_cta_persistent_gpu() -> None:
    """Verify SM100 execution of 1-CTA role-local persistent schedules on
    ragged M-edge + K-tail rank-4 batched GEMMs (whole N=64)."""
    _require_sm100()
    torch.manual_seed(17)
    # 2 x 4 batches of [300, 200] @ [200, 64]: M % 128 != 0 and K % 64 != 0.
    p = torch.randn(8, 300, 200, dtype=torch.bfloat16, device=DEVICE) * 0.125
    v = torch.randn(2, 200, 4, 64, dtype=torch.bfloat16, device=DEVICE) * 0.25
    ref = (
        torch.matmul(p.view(2, 4, 300, 200).float(), v.permute(0, 2, 1, 3).float())
        .to(torch.bfloat16)
        .view(8, 300, 64)
    )
    bk = _rank4_pv_nmajor_gpu._bind_isolated((p, v))
    cfg = helion.Config(
        block_sizes=[128, 64, 64],
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_batch_raster="batch_slowest",
        tcgen05_warp_spec_ab_load_warps=2,
        cute_pdl=True,
    )
    code = bk.to_code(cfg)
    assert "tcgen05_ab_tma" in code
    assert "tcgen05_d_tma" in code
    assert "work_tile" in code
    out = bk.compile_config(cfg, allow_print=False)(p, v)
    assert torch.allclose(out, ref, rtol=2e-2, atol=2e-2)


@helion.kernel(static_shapes=True)
def _batched_unit_n_bn16(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tb, th, tn, tm in hl.tile([b, h, skv, sq], block_size=[1, 1, None, 16]):
        acc = hl.zeros([tn, tm], dtype=torch.float32)
        for tk in hl.tile(d):
            acc = torch.addmm(
                acc, k[tb.begin, tn, th.begin, tk], q[tb.begin, tm, th.begin, tk].T
            )
        out[tb.begin, th.begin, tm, tn] = acc.T
    return out


def test_batched_unit_n_fixed_bn16_gpu() -> None:
    """Rank-4 batched unit-N matmul with fixed block_size=16 runs native 1-CTA
    tcgen05 and matches fp32 reference."""
    _require_sm100()
    torch.manual_seed(0)
    q = torch.randn((4, 1, 8, 256), device=DEVICE, dtype=torch.bfloat16) * 0.25
    k = torch.randn((4, 256, 8, 256), device=DEVICE, dtype=torch.bfloat16) * 0.25
    ref = torch.matmul(q.permute(0, 2, 1, 3).float(), k.permute(0, 2, 3, 1).float())
    bound = _batched_unit_n_bn16.bind((q, k))
    tc_seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_ab_stages")
    )
    torch.testing.assert_close(
        bound.compile_config(tc_seed)(q, k), ref, atol=1e-2, rtol=1e-2
    )
