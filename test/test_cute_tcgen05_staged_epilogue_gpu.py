"""Blackwell GPU end-to-end numerical verification for the unified tcgen05
staged epilogue spine (``epilogue_dag.py`` + ``staged_epilogue.py``)."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import repair
from helion._testing import DEVICE
from helion._testing.cute_row_reduction import full_width_stats
from helion._testing.cute_row_reduction import full_width_store
from helion._testing.cute_row_reduction import grouped_config
from helion._testing.cute_row_reduction import grouped_rotary
from helion._testing.cute_row_reduction import packed_signs
from helion._testing.cute_row_reduction import scale_by_row_sum
from helion._testing.cute_row_reduction import staged_pair_config
from helion._testing.cute_row_reduction import staged_rounded_row_sum
from helion._testing.cute_row_reduction import staged_row_sum_into
import helion.language as hl


def _requires_sm100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires Blackwell (SM100+) GPU")


@pytest.mark.parametrize("n", [24, 29, 32])
def test_full_width_mean_divisor(n: int) -> None:
    _requires_sm100()
    m, k = 144, 768
    x = torch.randint(-2, 3, (m, k), device=DEVICE).bfloat16()
    w = torch.randint(-2, 3, (n, k), device=DEVICE).bfloat16().T
    out = torch.empty((m, n), dtype=x.dtype, device=DEVICE)
    means = torch.empty(m, dtype=torch.float32, device=DEVICE)
    full_width_stats(x, w, out, means, True)
    expected = x @ w
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(means, expected.float().mean(1))


@pytest.mark.parametrize("pitch", [128, 101, None])
def test_staged_store_view(pitch: int | None) -> None:
    _requires_sm100()
    x = torch.randint(-1, 2, (1000, 64), device=DEVICE).bfloat16()
    w = torch.randint(-1, 2, (97, 64), device=DEVICE).bfloat16()
    shape = (1000, pitch) if pitch is not None else (97, 1024)
    buf = torch.full(shape, torch.inf, dtype=x.dtype, device=DEVICE)
    out = buf[:, :97] if pitch is not None else buf[:, :1000].T
    bound = staged_row_sum_into._bind_isolated((x, w, out))
    fn = bound.compile_config(bound.config_spec.default_config())
    fn(x, w, out)
    y = x.float() @ w.float().T
    expected = (y - y.sum(1, keepdim=True)).bfloat16()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    padding = buf[:, 97:] if pitch is not None else buf[:, 1000:]
    assert (padding == torch.inf).all()
    half = torch.empty_strided(
        out.shape, out.stride(), device=DEVICE, dtype=torch.float16
    )
    with pytest.raises(
        helion.exc.BackendUnsupported, match="kernel was compiled for cutlass.BFloat16"
    ):
        fn(x, w, half)


@pytest.mark.parametrize("pitch", [63, 64, None])
def test_full_width_stats_store_view(pitch: int | None) -> None:
    _requires_sm100()
    m, k, n = 4096, 32, 63
    x = torch.randint(-2, 3, (m, k), device=DEVICE).bfloat16()
    w = torch.randint(-2, 3, (n, k), device=DEVICE).bfloat16().T
    shape = (m + 1, pitch) if pitch is not None else (n, m + 8)
    buf = torch.full(shape, torch.inf, dtype=x.dtype, device=DEVICE)
    out = buf[:m, :n] if pitch is not None else buf[:, :m].T
    sums = torch.empty((m,), dtype=torch.float32, device=DEVICE)
    full_width_stats(x, w, out, sums, False)
    y = x @ w
    torch.testing.assert_close(out, y, atol=0, rtol=0)
    torch.testing.assert_close(sums, y.float().sum(1), atol=0, rtol=0)
    if pitch is not None:
        assert (buf[:, n:] == torch.inf).all()
        assert (buf[m:] == torch.inf).all()
    else:
        assert (buf[:, m:] == torch.inf).all()


@pytest.mark.parametrize("rows, n", [(1023, 128), (100, 64), (640, 97)])
def test_staged_store_into_fewer_rows(rows: int, n: int) -> None:
    _requires_sm100()
    x = torch.randint(-3, 4, (1024, 256), device=DEVICE).bfloat16()
    w = torch.randint(-3, 4, (n, 256), device=DEVICE).bfloat16()
    buf = torch.full((1024, 128), torch.inf, dtype=x.dtype, device=DEVICE)
    args = x, w, buf[:rows, :n]
    config = helion.Config(block_sizes=[128, 64], pid_type="flat")
    staged_row_sum_into.bind(args).compile_config(config)(*args)
    y = (x.float() @ w.float().T).bfloat16().float()
    expected = (y - y.sum(1, keepdim=True)).bfloat16()[:rows]
    torch.testing.assert_close(buf[:rows, :n], expected, atol=0, rtol=0)
    assert (buf[rows:] == torch.inf).all()
    assert (buf[:, n:] == torch.inf).all()


@pytest.mark.parametrize("rows, columns", [(512, 72), (500, 72), (100, 72), (512, 96)])
def test_packed_store_keeps_the_bytes_beside_it(rows: int, columns: int) -> None:
    _requires_sm100()
    # 144 columns pack into 72 bytes, eight past a whole packet.
    x = torch.randint(-3, 4, (512, 256), device=DEVICE).bfloat16()
    w = torch.randint(-3, 4, (256, 144), device=DEVICE).bfloat16()
    buf = torch.full((520, 128), 0xAA, dtype=torch.uint8, device=DEVICE)
    scale = torch.empty((512, 9), device=DEVICE)
    packed_signs(x, w, buf[:rows, :columns], scale)
    y = x.float() @ w.float()
    peak = y.abs().view(512, 9, 16).amax(-1)
    code = torch.where(y / (peak.repeat_interleave(16, 1) + 1e-6) > 0, 3, 1)
    expected = (code[:, ::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    torch.testing.assert_close(scale, peak, atol=0, rtol=0)
    torch.testing.assert_close(buf[:rows, :72], expected[:rows], atol=0, rtol=0)
    assert (buf[rows:] == 0xAA).all()
    assert (buf[:, 72:] == 0xAA).all()


@pytest.mark.parametrize("rows", [1024, 1000, 100, 1])
def test_grouped_store_into_fewer_rows(rows: int) -> None:
    _requires_sm100()
    x = torch.randint(-3, 4, (1024, 320), device=DEVICE).bfloat16()
    w = torch.randint(-3, 4, (4, 64, 2, 320), device=DEVICE).bfloat16()
    cos = torch.ones((1024, 64), device=DEVICE)
    buf = torch.full((1032, 4, 64, 2), torch.inf, dtype=x.dtype, device=DEVICE)
    args = x, w, cos, torch.zeros_like(cos), buf[:rows]
    config = grouped_config(256, 2, ab_stages=4)
    grouped_rotary.bind(args).compile_config(config)(*args)
    y = (x.float() @ w.flatten(0, 2).float().T).view(1024, 4, 128)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)
    expected = y.view(1024, 4, 64, 2)[:rows].bfloat16()
    torch.testing.assert_close(buf[:rows], expected, atol=2e-2, rtol=2e-2)
    assert (buf[rows:] == torch.inf).all()


def test_staged_paired_ctas_preserve_rounded_sum() -> None:
    _requires_sm100()
    # Integer dots and sums are exact in FP32, so a duplicated TMEM
    # subtile (previously twice the expected sum) is unambiguous.
    x = torch.randint(-3, 4, (16384, 512), device=DEVICE).bfloat16()
    wt = torch.randint(-3, 4, (128, 512), device=DEVICE).bfloat16().T
    sums = torch.empty((16384, 1), dtype=x.dtype, device=DEVICE)
    fn = staged_rounded_row_sum.bind((x, wt, sums)).compile_config(staged_pair_config())
    out = fn(x, wt, sums)
    v = (x.float() @ wt.float()).bfloat16().float()
    expected = v.sum(1, keepdim=True).bfloat16()
    torch.testing.assert_close(sums, expected, atol=0, rtol=0)
    torch.testing.assert_close(out, (v + expected.float()).bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("n_major", [False, True])
def test_full_width_sum_paired_ctas(side: bool, n_major: bool) -> None:
    _requires_sm100()
    x = torch.randint(-3, 4, (16384, 512), device=DEVICE).bfloat16()
    wt = torch.randint(-3, 4, (128, 512), device=DEVICE).bfloat16().T
    if n_major:
        wt = wt.contiguous()
    args = (x, wt, side)
    fn = full_width_store.bind(args).compile_config(staged_pair_config())
    got = fn(*args)
    y = (x.float() @ wt.float()).bfloat16()
    if side:
        out, got = got
        torch.testing.assert_close(out, torch.relu(y), atol=0, rtol=0)
    torch.testing.assert_close(got, y.sum(1), atol=0, rtol=0)


# Cross both layouts with both store modes. Cover a padded width,
# a non-power-of-two multiple of 32 and two odd multiples of 16.
@pytest.mark.parametrize(
    "n, columns, side",
    [(40, True, False), (96, False, True), (112, True, True), (176, False, False)],
)
def test_full_width_sum_subtiles(n: int, columns: bool, side: bool) -> None:
    _requires_sm100()
    # Integer inputs keep the product and the FP32 sum exact.
    m, k = 1024, 256
    a = torch.zeros((m, k), device=DEVICE, dtype=torch.bfloat16)
    b = torch.zeros((n, k), device=DEVICE, dtype=torch.bfloat16)
    a[:, 0] = torch.arange(m, device=DEVICE) // 128 + 1
    b[:, 0] = torch.arange(n, device=DEVICE) // 16 + 1
    # A column sum over b @ a.T reads b.T as the right operand.
    # Exercise the other contiguous axis for the row sum.
    if columns:
        y = b @ a.T
        args = (a, b.T, side)
    else:
        bt = b.T.contiguous()
        y = a @ bt
        args = (a, bt, side)
    got = full_width_store(*args)
    if side:
        out, got = got
        torch.testing.assert_close(out.T if columns else out, y, atol=0, rtol=0)
    expected = y.float().sum(0 if columns else 1).bfloat16()
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.mark.parametrize("pid_type", ["flat", "persistent_interleaved"])
def test_full_width_sum_repaired_tile(pid_type: str) -> None:
    _requires_sm100()
    x = torch.randint(-3, 4, (8192, 4096), device=DEVICE).bfloat16()
    b = torch.randint(-3, 4, (4096, 128), device=DEVICE).bfloat16()
    args = (x, b, True)
    bound = full_width_store.bind(args)
    sample: dict[str, object] = {
        "block_sizes": [512, 64],
        "pid_type": pid_type,
        "tcgen05_cluster_m": 1,
    }
    repair.fix_search_config(bound.config_spec.tcgen05, sample)
    assert sample["block_sizes"] == [128, 64]
    fn = bound.compile_config(helion.Config.from_dict(sample))
    out, sums = fn(*args)
    y = (x.float() @ b.float()).bfloat16()
    torch.testing.assert_close(out, torch.relu(y), atol=0, rtol=0)
    torch.testing.assert_close(sums, y.float().sum(1).bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("side", [False, True])
def test_full_width_sum_unaligned_rhs(side: bool) -> None:
    _requires_sm100()
    x = torch.randint(-1, 2, (512, 512), device=DEVICE).bfloat16()
    w = torch.randint(-1, 2, (128 * 512 + 1,), device=DEVICE).bfloat16()
    wt = w[1:].view(128, 512).T
    got = full_width_store(x, wt, side)
    y = (x.float() @ wt.float()).bfloat16()
    if side:
        out, got = got
        torch.testing.assert_close(out, torch.relu(y), atol=0, rtol=0)
    torch.testing.assert_close(got, y.sum(1), atol=0, rtol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lse_ce_gpu(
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
def _mxfp8_gpu(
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
def _nvfp4_gpu(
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
def _qknorm_rc_gpu(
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


@pytest.mark.parametrize("block_m", [64, 128])
def test_staged_epilogue_lse_ce_tail_n_and_target_gather_gpu(block_m: int) -> None:
    _requires_sm100()
    torch.manual_seed(0)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wt = torch.randn(256, 504, dtype=torch.bfloat16, device=DEVICE) * 0.2
    tgt = torch.randint(0, 504, (512,), dtype=torch.int32, device=DEVICE)
    pmax = torch.empty(512, 4, dtype=torch.float32, device=DEVICE)
    psum = torch.empty(512, 4, dtype=torch.float32, device=DEVICE)
    ptgt = torch.empty(512, 4, dtype=torch.float32, device=DEVICE)
    cfg = helion.Config(
        block_sizes=[block_m, 128, 64],
        pid_type="flat",
        tcgen05_persistence_model="non_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_c_stages=2,
    )
    fn = _lse_ce_gpu.bind((x, wt, tgt, pmax, psum, ptgt)).compile_config(cfg)
    logits, pmax, psum, ptgt = fn(x, wt, tgt, pmax, psum, ptgt)
    ref_v = (x.float() @ wt.float()).to(torch.bfloat16)
    ref_vf = ref_v.float()
    torch.testing.assert_close(logits, ref_v, atol=2e-2, rtol=2e-2)
    for c in range(4):
        lo, hi = c * 128, min((c + 1) * 128, 504)
        sl = ref_vf[:, lo:hi]
        rmx = sl.amax(-1)
        rsm = torch.exp(sl - rmx.unsqueeze(-1)).sum(-1)
        cols = torch.arange(lo, hi, device=DEVICE, dtype=torch.int32)[None, :]
        rtg = torch.where(cols == tgt[:, None], sl, 0.0).sum(-1)
        torch.testing.assert_close(pmax[:, c], rmx, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(psum[:, c], rsm, atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(ptgt[:, c], rtg, atol=2e-2, rtol=2e-2)


def test_staged_epilogue_mxfp8_2cta_and_nvfp4_nibble_pack_gpu() -> None:
    _requires_sm100()
    torch.manual_seed(1)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wt = torch.randn(256, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    b = torch.randn(512, dtype=torch.bfloat16, device=DEVICE) * 0.2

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
    q_mx, sf_mx = _mxfp8_gpu.bind((x, wt, b)).compile_config(cfg_2cta)(x, wt, b)
    ref_y = (x.float() @ wt.float()).to(torch.bfloat16).float() + b.float()
    ref_yb = ref_y.view(512, 16, 32)
    ref_s = ref_yb.abs().amax(-1) / 448.0
    ref_e = torch.where(
        ref_s == 0.0,
        torch.full_like(ref_s, -127.0),
        torch.clamp(torch.ceil(torch.log2(ref_s)), -127.0, 127.0),
    )
    ref_sf = (ref_e + 127.0).to(torch.uint8)
    ref_q = (
        (ref_yb / torch.exp2(ref_e).unsqueeze(-1))
        .view(512, 512)
        .to(torch.float8_e4m3fn)
    )
    assert (sf_mx == ref_sf).float().mean().item() > 0.995
    q_deq = q_mx.float() * torch.exp2(sf_mx.float() - 127.0).repeat_interleave(
        32, dim=-1
    )
    ref_deq = ref_q.float() * torch.exp2(ref_sf.float() - 127.0).repeat_interleave(
        32, dim=-1
    )
    torch.testing.assert_close(q_deq, ref_deq, atol=5e-2, rtol=5e-2)

    norm = torch.tensor([0.5], dtype=torch.float32, device=DEVICE)
    cfg_1cta = helion.Config(
        block_sizes=[128, 128, 64],
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_c_stages=2,
    )
    q_fp4, sf_fp4 = _nvfp4_gpu.bind((x, wt, norm)).compile_config(cfg_1cta)(x, wt, norm)
    ref_y4 = (x.float() @ wt.float()).to(torch.bfloat16).float().view(512, 32, 16)
    ref_s4 = torch.clamp(ref_y4.abs().amax(-1) / (6.0 * norm[0]), max=448.0).to(
        torch.float8_e4m3fn
    )
    ref_sfd = ref_s4.float() * norm[0]
    ref_r = torch.where(ref_sfd > 0.0, 1.0 / ref_sfd, 0.0)
    ref_z = ref_y4 * ref_r.unsqueeze(-1)
    ref_az = ref_z.abs()
    ref_c = torch.where(
        ref_az >= 5.0,
        7,
        torch.where(
            ref_az >= 3.5,
            6,
            torch.where(
                ref_az >= 2.5,
                5,
                torch.where(
                    ref_az >= 1.75,
                    4,
                    torch.where(
                        ref_az >= 1.25,
                        3,
                        torch.where(
                            ref_az >= 0.75, 2, torch.where(ref_az >= 0.25, 1, 0)
                        ),
                    ),
                ),
            ),
        ),
    )
    ref_c = torch.where(ref_z < 0.0, ref_c + 8, ref_c)
    ref_q4 = (
        (ref_c.view(512, 256, 2)[:, :, 0] & 0xF)
        | ((ref_c.view(512, 256, 2)[:, :, 1] & 0xF) << 4)
    ).to(torch.uint8)
    assert (sf_fp4 == ref_s4).float().mean().item() > 0.99
    assert (q_fp4 == ref_q4).float().mean().item() > 0.99


@pytest.mark.parametrize("block_m", [64, 128])
def test_staged_epilogue_qknorm_rc_2pass_gpu(block_m: int) -> None:
    _requires_sm100()
    torch.manual_seed(2)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wt = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    nw = torch.randn(128, dtype=torch.bfloat16, device=DEVICE)
    cos = torch.randn(512, 128, dtype=torch.bfloat16, device=DEVICE)
    cfg = helion.Config(
        block_sizes=[block_m, 64],
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_c_stages=2,
    )
    out = _qknorm_rc_gpu.bind((x, wt, nw, cos, 1e-6)).compile_config(cfg)(
        x, wt, nw, cos, 1e-6
    )
    ref_t = (x.float() @ wt.float()).to(torch.bfloat16).float()
    ref_rstd = torch.rsqrt((ref_t * ref_t).mean(-1, keepdim=True) + 1e-6)
    ref = (ref_t * ref_rstd * nw.float() * cos.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_then_widen(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    n = w.size(1)
    narrow = torch.empty((m,), device=x.device, dtype=torch.float32)
    wide = torch.empty_like(narrow)
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], w[t, :])
        v = acc.to(x.dtype)
        narrow[i] = v.sum(1).float()
        wide[i] = v.sum(1, dtype=torch.float32)
    return narrow, wide


def test_full_width_bf16_sum_then_widen() -> None:
    _requires_sm100()
    x = torch.zeros((512, 256), device=DEVICE, dtype=torch.bfloat16)
    x[:, 0] = 1
    w = torch.ones((32, 256), device=DEVICE, dtype=torch.bfloat16)
    w[-1, 0] = 1 / 32
    narrow, wide = _sum_then_widen(x, w.T)
    # Both destinations are FP32. Only the first sum rounds through BF16.
    torch.testing.assert_close(narrow, torch.full_like(narrow, 31), atol=0, rtol=0)
    torch.testing.assert_close(wide, torch.full_like(wide, 31 + 1 / 32), atol=0, rtol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _narrow_exp_sum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = w.size(1)
    out = torch.empty((m,), device=x.device, dtype=torch.float32)
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], w[t, :])
        v = acc.to(x.dtype)
        out[i] = torch.exp(v - v.amax(1)[:, None]).sum(1, dtype=torch.float32)
    return out


def test_full_width_sum_of_bf16_exp() -> None:
    _requires_sm100()
    x = torch.zeros((512, 256), device=DEVICE, dtype=torch.bfloat16)
    w = x.new_zeros((32, 256))
    x[:, 0] = 1
    w[0, 0] = -1
    got = _narrow_exp_sum(x, w.T)
    # The exponential rounds to BF16 before the FP32 sum.
    torch.testing.assert_close(got, torch.full_like(got, 31.3671875), atol=0, rtol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _staged_topk(
    x: torch.Tensor,
    w: torch.Tensor,
    softmax: hl.constexpr,
    renorm: hl.constexpr,
    transposed: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0) if transposed else w.size(1)
    vals = torch.empty((m, 4), device=x.device, dtype=torch.float32)
    ids = torch.empty((m, 4), device=x.device, dtype=torch.int32)
    for tm in hl.tile(m):
        acc = hl.zeros([tm, n], dtype=torch.float32)
        for tk in hl.tile(k):
            if transposed:
                acc = torch.addmm(acc, x[tm, tk], w[:, tk].T)
            else:
                acc = torch.addmm(acc, x[tm, tk], w[tk, :])
        if softmax:
            v, i = torch.topk(torch.softmax(acc, -1), 4, -1)
        else:
            v, i = torch.topk(acc, 4, -1)
        if renorm:
            v = v / v.sum(-1, keepdim=True)
        vals[tm, :] = v
        ids[tm, :] = i.to(torch.int32)
    return vals, ids


def test_staged_cluster_split_k_single_store() -> None:
    _requires_sm100()
    # Without the exchange both CTAs see 1024 ones per dot and each
    # writes 16384 to the same row instead of one owner writing 32768.
    x = torch.ones((1024, 2048), device=DEVICE, dtype=torch.bfloat16)
    w = torch.ones((16, 2048), device=DEVICE, dtype=x.dtype)
    args = (x, w.T, False)
    config = helion.Config(
        block_sizes=[128, 64],
        pid_type="persistent_blocked",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
        tcgen05_split_k=2,
        tcgen05_split_k_cluster=True,
        tcgen05_c_store_mode="direct",
    )
    launch = full_width_store.bind(args).compile_config(config)
    torch.testing.assert_close(launch(*args), (x @ w.T).sum(1), atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,splits,n,normalize",
    [(64, 4, 8, False), (128, 2, 16, False), (64, 4, 32, False), (64, 4, 8, True)],
)
def test_staged_cluster_split_k_whole_rows(
    rows: int, splits: int, n: int, normalize: bool
) -> None:
    _requires_sm100()
    # Every K slice contributes a different offset. Choosing a winner on
    # the local logits before the exchange would give incorrect values.
    x = torch.zeros((1024, 1024), device=DEVICE, dtype=torch.bfloat16)
    w = torch.zeros((n, 1024), device=DEVICE, dtype=x.dtype)
    cols = torch.arange(n, device=DEVICE)
    for s in range(splits):
        k = s * (1024 // splits)
        x[:, k] = s + 1
        w[:, k] = cols if s == splits - 1 else 1
    # Give each row a distinct (offset, slope) pair so swapping two
    # rows or reusing another warp's partial fails the value check.
    row = torch.arange(x.size(0), device=DEVICE)
    x[:, 0] = row // 32 + 1
    if normalize:
        w.mul_(1 / 32)
    args = (x, w.T, normalize, normalize, False)
    cfg = helion.Config(
        block_sizes=[rows, 64],
        pid_type="persistent_blocked",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_split_k=splits,
        tcgen05_split_k_cluster=True,
        tcgen05_ab_stages=4,
    )
    bound = _staged_topk.bind(args)
    assert "st_async_f32x4" in bound.to_code(cfg)
    launch = bound.compile_config(cfg)
    for sign in (1, -1):
        x[:, -1024 // splits] = sign * (row % 32 + 1)
        values, ids = launch(*args)
        scores = x.float() @ w.float().T
        if normalize:
            scores = scores.softmax(-1)
        expected, indices = torch.topk(scores, 4, -1)
        if normalize:
            torch.testing.assert_close(values, expected / expected.sum(-1, True))
        else:
            torch.testing.assert_close(values, expected, atol=0, rtol=0)
        torch.testing.assert_close(ids, indices.int())


# Exercise the three store paths (raw logits, probabilities and renormalized
# picks) with a padded tile, a single fragment, a partial warp and a full warp.
# Recheck each store after merging 64-row lane pairs (including a padded
# half) and after the warp-pair SMEM exchange across a two-CTA tile. A
# placeholder beating a real -inf or NaN gives an invalid index, and using
# just half the logits to normalize changes the probabilities.
@pytest.mark.parametrize(
    ("softmax", "renorm"), [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "n, transposed, rows, ctas",
    [
        (8, True, 128, 1),
        (24, True, 128, 1),
        (32, True, 128, 1),
        (17, False, 128, 1),
        (8, True, 64, 1),
        (17, False, 64, 1),
        (64, True, 128, 2),
    ],
)
def test_staged_topk_keeps_valid_columns(
    n: int, softmax: bool, renorm: bool, transposed: bool, rows: int, ctas: int
) -> None:
    _requires_sm100()
    x = torch.zeros(512, 256, device=DEVICE, dtype=torch.bfloat16)
    w = torch.zeros(n, 256, device=DEVICE, dtype=torch.bfloat16)
    x[:, 0] = 1
    cfg = helion.Config(
        block_sizes=[rows, 64],
        tcgen05_cta_group="two" if ctas == 2 else "auto",
        tcgen05_cluster_m=ctas,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    args = (x, w if transposed else w.T, softmax, renorm, transposed)
    bound = _staged_topk.bind(args)
    assert "tcgen05_st_tkv_" in bound.to_code(cfg)
    launch = bound.compile_config(cfg)
    # The first product supplies each logit exactly, including infinities.
    # For k=4, a row with only two finite logits needs two distinct -inf
    # columns. Empty slots used to supply index zero repeatedly.
    for first in (
        [-torch.inf] * 4,
        [1.0, 0.0, -torch.inf, -torch.inf],
        [1.0, torch.inf, torch.nan, torch.nan],
        [torch.nan] * n,
        [0.0] * (n - 1) + [torch.nan],
        [torch.inf, 1.0, 0.0, -1.0],
        [0.0] * 4,
    ):
        w[:, 0] = -torch.inf
        w[-len(first) :, 0] = torch.tensor(first, device=DEVICE, dtype=w.dtype)
        scores = w[:, 0].float()
        if softmax:
            scores = scores.softmax(-1)
        values, ids = launch(*args)
        assert ((ids >= 0) & (ids < n)).all()
        assert (ids.sort(-1).values.diff(dim=-1) != 0).all()
        # Torch does not specify the index order within ties.
        for expected in (scores.topk(4).values.expand_as(values), scores[ids.long()]):
            if renorm:
                expected = expected / expected.sum(-1, keepdim=True)
            torch.testing.assert_close(values, expected, equal_nan=True)


def test_softmax_sums_that_share_a_maximum() -> None:
    _requires_sm100()

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sums(x: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        p = torch.empty((m, 1), device=x.device, dtype=torch.float32)
        q = torch.empty_like(p)
        for i, j in hl.tile([m, b.size(1)], block_size=[128, 128]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for t in hl.tile(k):
                acc = torch.addmm(acc, x[i, t], b[t, j])
            v = acc - acc.amax(1)[:, None]
            p[i, j.id] = torch.exp(v).sum(1)
            q[i, j.id] = torch.exp2(v).sum(1)
        return p, q

    # The maximum of every row is in its last column. One warp of a pair
    # sums the first 64 columns below a maximum of 0, and the other warp
    # rescales both sums when it combines them with its own.
    x = torch.zeros((128, 128), device=DEVICE, dtype=torch.bfloat16)
    b = torch.zeros_like(x)
    x[:, 0] = 1
    b[0, 127] = 8
    bound = sums._bind_isolated((x, b))
    config = bound.config_spec.default_config()
    assert "tcgen05_st_wp_nm" in bound.to_code(config)
    p, q = bound.compile_config(config)(x, b)
    v = x.float() @ b.float() - 8
    torch.testing.assert_close(p, v.exp().sum(1, keepdim=True))
    torch.testing.assert_close(q, v.exp2().sum(1, keepdim=True))


@pytest.mark.parametrize(
    "m,n,dtype,row_bias",
    [
        (128, 256, torch.bfloat16, False),
        (131, 200, torch.float16, True),
        (129, 193, torch.float32, False),
    ],
)
def test_staged_lane_partials(
    m: int, n: int, dtype: torch.dtype, row_bias: bool
) -> None:
    _requires_sm100()

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def kernel(
        a: torch.Tensor,
        b: torch.Tensor,
        bias: torch.Tensor,
        sums: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        for i, j in hl.tile([a.size(0), b.size(1)]):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[i, k], b[k, j])
            if bias.size(0) == a.size(0):
                y = acc + bias[i][:, None].float()
            else:
                y = acc + bias[j].float()
            total = y.sum(1).to(sums.dtype)
            sums[i, j.id] = total
            out[i, j] = y + total[:, None].float()

    # Distinct rows and even/odd columns expose a missing lane exchange.
    # Integer sums are exact in FP32 and round when stored in BF16 or FP16.
    a = torch.zeros((m, 64), dtype=torch.bfloat16, device=DEVICE)
    w = torch.zeros((n, 64), dtype=a.dtype, device=DEVICE)
    a[:, 0] = torch.arange(m, device=DEVICE) % 13 + 1
    w[:, 0] = torch.arange(n, device=DEVICE) % 11 + 1
    bias = (torch.arange(m if row_bias else n, device=DEVICE) % 7).to(a.dtype)
    sums = torch.full((m + 1, 3), torch.inf, dtype=dtype, device=DEVICE)
    out = torch.full((m + 1, 256), torch.inf, device=DEVICE)
    args = (a, w.T, bias, sums[:m, :2], out[:m, :n])
    config = helion.Config(block_sizes=[64, 128, 64], pid_type="flat")
    kernel._bind_isolated(args).compile_config(config)(*args)
    y = a.float() @ w.float().T + (bias[:, None] if row_bias else bias).float()
    for j, part in enumerate(y.split(128, dim=1)):
        total = part.sum(1).to(dtype)
        torch.testing.assert_close(sums[:m, j], total, atol=0, rtol=0)
        actual = out[:m, j * 128 : j * 128 + part.size(1)]
        torch.testing.assert_close(
            actual, part + total[:, None].float(), atol=0, rtol=0
        )
    assert sums[m].isinf().all() and sums[:, 2].isinf().all()
    assert out[m].isinf().all() and out[:, n:].isinf().all()


@pytest.mark.parametrize("m, n", [(2, 16), (8, 48)])
def test_full_width_small_tile(m: int, n: int) -> None:
    _requires_sm100()
    x = torch.randint(-1, 2, (m, 64), device=DEVICE).bfloat16()
    w = torch.randint(-1, 2, (n, 64), device=DEVICE).bfloat16().T
    out, sums = full_width_store(x, w, True)
    y = x.float() @ w.float()
    torch.testing.assert_close(out, torch.relu(y).bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(sums, y.sum(1).bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("n,block_m", [(8, 64), (8, 128), (63, 64), (128, 64)])
def test_full_width_tile_only(n: int, block_m: int) -> None:
    _requires_sm100()

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def add_sum(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        for i in hl.tile(a.size(0)):
            acc = hl.zeros([i, b.size(1)], dtype=torch.float32)
            for t in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[i, t], b[t, :])
            y = acc.to(a.dtype).float()
            out[i, :] = (y + y.sum(1)[:, None]).to(out.dtype)

    x = torch.randint(-1, 2, (131, 64), device=DEVICE).bfloat16()
    w = torch.randint(-1, 2, (n, 64), device=DEVICE).bfloat16()
    y = (x @ w.T).float()
    total = y.sum(1)[:, None]
    buf = x.new_full((132, 128), torch.inf)
    # At N=8, K-major TMA requires a 64-byte row of BF16 values.
    for kernel, rhs, block_k, expected in (
        (add_sum, w.T.contiguous() if n == 8 else w.T, 16, y + total),
        (scale_by_row_sum, w, 32 if n == 8 else 16, y * total),
    ):
        config = helion.Config(block_sizes=[block_m, block_k], pid_type="flat")
        buf.fill_(torch.inf)
        args = (x, rhs, buf[:131, :n])
        kernel._bind_isolated(args).compile_config(config)(*args)
        torch.testing.assert_close(args[-1], expected.bfloat16(), atol=0, rtol=0)
        assert buf[131].isinf().all() and buf[:, n:].isinf().all()


@pytest.mark.parametrize("n, dtype", [(80, torch.bfloat16), (72, torch.float16)])
def test_staged_epilogue_exact_subtiles(n: int, dtype: torch.dtype) -> None:
    _requires_sm100()
    # Tensor memory keeps the last kernel's values. The first product fills
    # the columns after the 80-column accumulator on every SM, so a sum that
    # reads past it changes. With 72 columns the tile's padding is masked too.
    # The dots and FP32 sums are exact.
    m, k = 1024, 256
    for rows, cols in ((40 * m, 256), (m, n)):
        x = torch.zeros((rows, k), device=DEVICE, dtype=dtype)
        w = torch.zeros((cols, k), device=DEVICE, dtype=dtype)
        x[:, 0] = torch.arange(rows, device=DEVICE) // 128 % 8 + 1
        w[:, 0] = torch.arange(cols, device=DEVICE) // 16 + 1
        out = torch.empty((rows, cols), device=DEVICE, dtype=dtype)
        scale_by_row_sum(x, w, out)
    y = (x @ w.T).float()
    torch.testing.assert_close(out, (y * y.sum(1)[:, None]).to(dtype), atol=0, rtol=0)
