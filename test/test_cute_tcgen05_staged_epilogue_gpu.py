"""Blackwell GPU end-to-end numerical verification for the unified tcgen05
staged epilogue spine (``epilogue_dag.py`` + ``staged_epilogue.py``)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.tcgen05_config import repair
from helion._testing import DEVICE
from helion._testing.cute_row_reduction import full_width_stats
from helion._testing.cute_row_reduction import full_width_store
from helion._testing.cute_row_reduction import full_width_variance
from helion._testing.cute_row_reduction import grouped_config
from helion._testing.cute_row_reduction import grouped_layer_norm
from helion._testing.cute_row_reduction import grouped_rotary
from helion._testing.cute_row_reduction import staged_integer_topk
from helion._testing.cute_row_reduction import staged_masked_topk
from helion._testing.cute_row_reduction import staged_pair_config
from helion._testing.cute_row_reduction import staged_rounded_row_sum
from helion._testing.cute_row_reduction import weighted_variance
import helion.language as hl


def _requires_sm100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires Blackwell (SM100+) GPU")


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
    full_width_stats(x, w, out, sums)
    y = x @ w
    torch.testing.assert_close(out, y, atol=0, rtol=0)
    torch.testing.assert_close(sums, y.float().sum(1), atol=0, rtol=0)
    if pitch is not None:
        assert (buf[:, n:] == torch.inf).all()
        assert (buf[m:] == torch.inf).all()
    else:
        assert (buf[:, m:] == torch.inf).all()


def test_full_width_dependent_variance_paired_ctas() -> None:
    _requires_sm100()
    # Two small integer terms per dot keep the centered squares and their
    # sums exact in FP32, even when the warps combine their halves last.
    x = torch.zeros((4096, 256), device=DEVICE, dtype=torch.bfloat16)
    x[:, :2] = torch.randint(-1, 2, (4096, 2), device=DEVICE)
    wt = torch.randint(-1, 2, (128, 256), device=DEVICE).bfloat16().T
    fn = full_width_variance.bind((x, wt)).compile_config(staged_pair_config())
    out, variance = fn(x, wt)
    y = x.float() @ wt.float()
    centered = y - y.mean(1, keepdim=True)
    var = centered.square().mean(1)
    torch.testing.assert_close(variance, var, atol=0, rtol=0)
    expected = centered * torch.rsqrt(var[:, None] + 1e-6)
    torch.testing.assert_close(out, expected.bfloat16())


def test_dependent_scan_reads_weighted_rows() -> None:
    _requires_sm100()
    # Halves of different weights: a scan that read a subtile of the other
    # half would sum the wrong ones. Small integers keep every sum exact.
    x = torch.zeros((4096, 512), device=DEVICE, dtype=torch.bfloat16)
    x[:, :2] = torch.randint(-1, 2, (4096, 2), device=DEVICE)
    wt = torch.randint(-1, 2, (256, 512), device=DEVICE).bfloat16().T
    weights = torch.ones((4096, 256), device=DEVICE)
    weights[:, 128:] = 4
    args = x, wt, weights
    config = grouped_config(256, 1, ab_stages=3)
    _, variance = weighted_variance.bind(args).compile_config(config)(*args)
    y = x.float() @ wt.float()
    centered = y - y.mean(1, keepdim=True)
    expected = (centered.square() * weights).mean(1)
    torch.testing.assert_close(variance, expected, atol=0, rtol=0)


# Rows: 1152 end with half a tile of 256, 1100 inside the rows of one CTA,
# which only a pair of CTAs takes. Tiles: one CTA of 128 rows or a pair of 256.
# Factor: one group of columns per tile or two side by side.
@pytest.mark.parametrize(
    "m, block_m, factor",
    [
        (1024, 128, 1),
        (1152, 128, 2),
        (1024, 256, 2),
        (1152, 256, 1),
        (1100, 256, 1),
        (1100, 256, 2),
    ],
)
def test_grouped_layer_norm(m: int, block_m: int, factor: int) -> None:
    _requires_sm100()
    x = torch.randint(-3, 4, (m, 256), device=DEVICE).bfloat16()
    w = torch.randint(-3, 4, (4, 128, 256), device=DEVICE).bfloat16()
    buf = torch.full((m + 8, 4, 128), torch.inf, dtype=x.dtype, device=DEVICE)
    args = x, w, buf[:m]
    grouped_layer_norm.bind(args).compile_config(grouped_config(block_m, factor))(*args)
    y = (x.float() @ w.flatten(0, 1).float().T).view(m, 4, 128)
    expected = F.layer_norm(y, (128,), eps=1e-5).bfloat16()
    torch.testing.assert_close(buf[:m], expected)
    assert (buf[m:] == torch.inf).all()


def _row_operand(values: torch.Tensor, form: str) -> torch.Tensor:
    """``values`` behind another pitch, stride or base address."""
    m, n = values.shape
    if form == "pitch":
        out = torch.empty((m, n + 16), dtype=values.dtype, device=DEVICE)[:, :n]
    elif form == "stride":
        out = torch.empty((m, 2 * n), dtype=values.dtype, device=DEVICE)[:, ::2]
    elif form == "unaligned":
        out = torch.empty(m * n + 1, dtype=values.dtype, device=DEVICE)[1:].view(m, n)
    else:
        return values
    return out.copy_(values)


# Each tile holds both matrices of its rows in another way: the A/B ring leaves
# room for a whole group, for a ring of two subtiles or for neither. 1152 rows
# end with half a pair and 1100 inside a CTA, whose copies must stop there. A
# row of BF16 has half the packets of FP32.
@pytest.mark.parametrize(
    "pairs, block_m, factor, ab_stages, m, dtype",
    [
        # whole groups
        (64, 256, 2, 4, 1100, torch.float32),
        (64, 256, 2, 4, 1152, torch.bfloat16),
        (64, 256, 1, 6, 1100, torch.float32),
        (64, 256, 1, 7, 1152, torch.bfloat16),
        (64, 128, 1, 4, 1152, torch.float32),
        (64, 128, 1, 4, 1024, torch.bfloat16),
        (128, 256, 1, 4, 1100, torch.bfloat16),
        (128, 128, 1, 2, 1024, torch.bfloat16),
        # rings
        (64, 256, 1, 7, 1100, torch.float32),
        (128, 256, 1, 4, 1100, torch.float32),
        (128, 256, 1, 4, 1024, torch.float32),
        (128, 128, 1, 2, 1152, torch.float32),
        # direct loads
        (64, 256, 2, 6, 1100, torch.float32),
    ],
)
def test_grouped_rotary(
    pairs: int, block_m: int, factor: int, ab_stages: int, m: int, dtype: torch.dtype
) -> None:
    _check_grouped_rotary(m, pairs, block_m, factor, ab_stages, dtype, "dense")


@pytest.mark.parametrize("form", ["pitch", "stride", "unaligned"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_rotary_views(form: str, dtype: torch.dtype) -> None:
    _check_grouped_rotary(1152, 64, 256, 2, 4, dtype, form)


def _check_grouped_rotary(
    m: int,
    pairs: int,
    block_m: int,
    factor: int,
    ab_stages: int,
    dtype: torch.dtype,
    form: str,
) -> None:
    _requires_sm100()
    x = torch.randint(-3, 4, (m, 320), device=DEVICE).bfloat16()
    w = torch.randint(-3, 4, (4, pairs, 2, 320), device=DEVICE).bfloat16()
    angle = torch.arange(m * pairs, device=DEVICE).view(m, pairs) * 0.37
    cos = _row_operand(angle.cos().to(dtype), form)
    sin = _row_operand(angle.sin().to(dtype), form)
    buf = torch.full((m + 8, 4, pairs, 2), torch.inf, dtype=x.dtype, device=DEVICE)
    args = x, w, cos, sin, buf[:m]
    config = grouped_config(block_m, factor, ab_stages=ab_stages)
    grouped_rotary.bind(args).compile_config(config)(*args)
    y = (x.float() @ w.flatten(0, 2).float().T).view(m, 4, 2 * pairs)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)
    a, b = y.view(m, 4, pairs, 2).unbind(-1)
    c, s = cos[:, None].float(), sin[:, None].float()
    expected = torch.stack((c * a - s * b, s * a + c * b), dim=-1)
    torch.testing.assert_close(buf[:m], expected.bfloat16(), atol=2e-2, rtol=2e-2)
    assert (buf[m:] == torch.inf).all()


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


@pytest.mark.parametrize("n", [128, 120])
def test_online_softmax_sums_small_terms(n: int) -> None:
    _requires_sm100()
    # exp(-17) is below half an FP32 ulp at 1. Adding the terms
    # individually to the leading 1 loses the rest of the subtile.
    x = torch.zeros(256, 64, dtype=torch.bfloat16, device=DEVICE)
    x[:, 0] = 1
    wt = x.new_full((64, n), -17)
    wt[0, 0] = 0
    tgt = torch.zeros(256, dtype=torch.int32, device=DEVICE)
    p = torch.empty(256, 1, dtype=torch.float32, device=DEVICE)
    args = (x, wt, tgt, p, torch.empty_like(p), torch.empty_like(p))
    config = helion.Config(block_sizes=[128, 128, 64], pid_type="flat")
    fn = _lse_ce_gpu.bind(args).compile_config(config)
    _, _, sums, _ = fn(*args)
    ref = wt[0].double().exp().sum().float().expand_as(sums)
    torch.testing.assert_close(
        sums, ref, atol=2 * torch.finfo(torch.float32).eps, rtol=0
    )


def test_staged_epilogue_lse_ce_tail_n_and_target_gather_gpu() -> None:
    _requires_sm100()
    torch.manual_seed(0)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wt = torch.randn(256, 504, dtype=torch.bfloat16, device=DEVICE) * 0.2
    tgt = torch.randint(0, 504, (512,), dtype=torch.int32, device=DEVICE)
    pmax = torch.empty(512, 4, dtype=torch.float32, device=DEVICE)
    psum = torch.empty(512, 4, dtype=torch.float32, device=DEVICE)
    ptgt = torch.empty(512, 4, dtype=torch.float32, device=DEVICE)
    cfg = helion.Config(
        block_sizes=[128, 128, 64],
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


def test_staged_epilogue_qknorm_rc_2pass_gpu() -> None:
    _requires_sm100()
    torch.manual_seed(2)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wt = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    nw = torch.randn(128, dtype=torch.bfloat16, device=DEVICE)
    cos = torch.randn(512, 128, dtype=torch.bfloat16, device=DEVICE)
    cfg = helion.Config(
        block_sizes=[128, 64],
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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ranked_scores(
    x: torch.Tensor, w: torch.Tensor, form: hl.constexpr, n_top: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    vals = torch.empty((m, n_top), device=x.device, dtype=torch.float32)
    ids = torch.empty((m, n_top), device=x.device, dtype=torch.int64)
    scores = torch.empty((m, n), device=x.device, dtype=x.dtype)
    for tm in hl.tile(m):
        acc = hl.zeros([tm, n], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, :])
        rounded = acc.to(x.dtype)
        s = rounded.to(torch.float32)
        if form == "stored":
            scores[tm, :] = rounded
        if form == "sigmoid":
            v, i = torch.topk(torch.sigmoid(s), n_top, -1)
            v = v / torch.sum(v, -1, keepdim=True).clamp(min=1e-9) * 2.0
        elif form == "last":
            # The softmax of the winners alone.
            v, i = torch.topk(rounded, n_top, -1)
            v = v.to(torch.float32)
            v = torch.exp(v - torch.amax(v, -1)[:, None])
            v = v / torch.sum(v, -1)[:, None]
        elif form == "stored" or form == "raw":
            v, i = torch.topk(rounded, n_top, -1)
            v = v.to(torch.float32)
        else:
            v, i = torch.topk(torch.softmax(s, -1).to(x.dtype), n_top, -1)
            v = v.to(torch.float32) / (torch.sum(v, -1, keepdim=True) + 1e-9)
        vals[tm, :] = v
        ids[tm, :] = i
    return vals, ids, scores


# A 16-bit score and its column share a word. Cover each owner of a row (a
# lane, two lanes of 64 rows, two warps of a CTA pair), padded columns, both
# 16-bit formats and as many ranks as columns. Rows scale one set of scores
# by -1.5 to 1.75, so each product rounds.
@pytest.mark.parametrize(
    "form, n, n_top, rows, ctas, dtype",
    [
        ("raw", 64, 8, 128, 2, torch.bfloat16),
        ("raw", 17, 2, 64, 1, torch.float16),
        ("stored", 24, 4, 128, 1, torch.bfloat16),
        ("softmax", 32, 4, 128, 1, torch.float16),
        ("softmax", 8, 2, 64, 1, torch.bfloat16),
        ("sigmoid", 64, 4, 128, 2, torch.float16),
        ("sigmoid", 256, 1, 128, 1, torch.bfloat16),
        ("last", 17, 4, 128, 1, torch.bfloat16),
        ("last", 64, 2, 64, 1, torch.bfloat16),
        ("stored", 8, 8, 128, 1, torch.float16),
        ("raw", 8, 8, 64, 1, torch.float16),
    ],
)
def test_staged_topk_ranks_rounded_scores(
    form: str, n: int, n_top: int, rows: int, ctas: int, dtype: torch.dtype
) -> None:
    _requires_sm100()
    x = torch.zeros(512, 256, device=DEVICE, dtype=dtype)
    w = torch.zeros(n, 256, device=DEVICE, dtype=dtype)
    x[:, 0] = (torch.arange(512, device=DEVICE) % 14 - 6) / 4
    cfg = helion.Config(
        block_sizes=[rows, 64],
        tcgen05_cta_group="two" if ctas == 2 else "auto",
        tcgen05_cluster_m=ctas,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    args = (x, w.T, form, n_top)
    bound = _ranked_scores.bind(args)
    code = bound.to_code(cfg)
    assert "cutlass.Int32(-2147483648)" in code
    assert "tcgen05_st_tki_" in code
    launch = bound.compile_config(cfg)
    gen = torch.Generator(device=DEVICE).manual_seed(n)
    spread = torch.randn(n, generator=gen, device=DEVICE, dtype=torch.float32)
    ties = (torch.arange(n, device=DEVICE) % 3 - 1.0) / 3
    special = spread.clone()
    special[0], special[n // 2], special[-1] = -torch.inf, torch.inf, 0.0
    missing = spread.clone()
    missing[n // 3] = torch.nan
    for logits in (spread, ties, special, missing, torch.zeros_like(spread)):
        w[:, 0] = logits.to(dtype)
        expected = (x[:, :1].float() * w[:, 0].float()).to(dtype)
        scores = expected.float()
        if form == "sigmoid":
            scores = scores.sigmoid()
        elif form == "softmax":
            scores = scores.softmax(-1).to(dtype)
        best = scores.topk(n_top).values
        if form == "sigmoid":
            result = best / best.sum(-1, keepdim=True).clamp(min=1e-9) * 2.0
        elif form == "last":
            result = best.softmax(-1)
        elif form == "softmax":
            result = best.float() / (best.sum(-1, keepdim=True) + 1e-9)
        else:
            result = best
        values, ids, stored = launch(*args)
        exact = {"rtol": 0, "atol": 0} if form in ("raw", "stored") else {}
        torch.testing.assert_close(values, result, equal_nan=True, **exact)
        assert ((ids >= 0) & (ids < n)).all()
        assert (ids.sort(-1).values.diff(dim=-1) > 0).all()
        # The order of equal scores is not specified, their columns are.
        torch.testing.assert_close(
            scores.gather(1, ids), best, equal_nan=True, rtol=0, atol=0
        )
        if form == "stored":
            torch.testing.assert_close(stored, expected, equal_nan=True, rtol=0, atol=0)


def test_staged_topk_folds_integers() -> None:
    _requires_sm100()
    x = torch.zeros(512, 256, device=DEVICE, dtype=torch.bfloat16)
    w = torch.zeros(64, 256, device=DEVICE, dtype=torch.bfloat16)
    x[:, 0] = 1
    # The INT32 sum of the two best scores has no FP32 value.
    w[5, 0], w[40, 0] = 1, 16777216
    best = torch.tensor([16777216, 1], device=DEVICE, dtype=torch.int32)
    for op, fold in (("sum", 16777217), ("amax", 16777216), ("amin", 1)):
        out = torch.empty((512, 2), device=DEVICE, dtype=torch.int32)
        bound = staged_integer_topk._bind_isolated((x, w.T, out, op))
        bound.compile_config(bound.config_spec.default_config())(x, w.T, out, op)
        assert (out == best - fold).all(), op


def test_staged_topk_masks_scores() -> None:
    _requires_sm100()
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randint(-2, 3, (512, 256), device=DEVICE, generator=gen).bfloat16()
    w = torch.randint(-2, 3, (64, 256), device=DEVICE, generator=gen).bfloat16()
    mask = torch.rand((512, 64), device=DEVICE, generator=gen) < 0.3
    mask[:, :2] = True
    values = torch.empty((512, 2), device=DEVICE)
    columns = torch.empty((512, 2), device=DEVICE, dtype=torch.int64)
    args = (x, w.T, mask, values, columns)
    bound = staged_masked_topk._bind_isolated(args)
    bound.compile_config(bound.config_spec.default_config())(*args)
    scores = torch.where(mask, x.float() @ w.float().T, -torch.inf)
    expected = scores.topk(2).values
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    torch.testing.assert_close(scores.gather(1, columns), expected, rtol=0, atol=0)
