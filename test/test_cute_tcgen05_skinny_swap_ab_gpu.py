"""SM10x GPU numerical tests for dense ``tcgen05_swap_ab`` (N,M orientation)."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_constants import TCGEN05_SWAP_AB_CONFIG_KEY
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


@helion.kernel(backend="cute", static_shapes=True)
def _plain_mm(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bias_silu_mm(x: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = torch.nn.functional.silu(
            acc + bias[tile_n].to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _residual_mm(x: torch.Tensor, b: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _col_out_mm(x: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _multi_out_mm(
    x: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = b.size()
    out1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        y = acc + bias[tile_n].to(torch.float32)
        out1[tile_m, tile_n] = y.to(x.dtype)
        out2[tile_m, tile_n] = torch.nn.functional.silu(y).to(x.dtype)
    return out1, out2


def _run_swap_ab(
    kernel: helion.runtime.kernel.Kernel,
    args: tuple[torch.Tensor, ...],
    *,
    block_sizes: list[int],
    pid_type: str = "persistent_interleaved",
    ab_stages: int = 4,
    cluster_m: int = 1,
    direct_aux_placement: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    bound = kernel._bind_isolated(args)
    cfg = dict(bound.config_spec.default_config().config) | {
        "block_sizes": block_sizes,
        "pid_type": pid_type,
        "tcgen05_persistence_model": (
            "non_persistent" if pid_type == "flat" else "static_persistent"
        ),
        "tcgen05_cluster_m": cluster_m,
        "tcgen05_ab_stages": ab_stages,
        TCGEN05_SWAP_AB_CONFIG_KEY: True,
    }
    if "tcgen05_split_k" in cfg:
        cfg["tcgen05_split_k"] = 1
    if direct_aux_placement is not None:
        cfg["tcgen05_c_store_mode"] = "direct"
        cfg["tcgen05_aux_load_placement"] = direct_aux_placement
    bound.config_spec.normalize(cfg, _fix_invalid=False)
    fn = bound.compile_config(helion.Config(**cfg), allow_print=False)
    return fn(*args)


def test_swap_ab_decode_bias_act_and_b_layouts() -> None:
    torch.manual_seed(0)
    x = torch.randn((1, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    bias = torch.randn((256,), device=DEVICE, dtype=torch.bfloat16) * 0.1
    for b in (
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1,
    ):
        got = _run_swap_ab(_bias_silu_mm, (x, b, bias), block_sizes=[8, 64, 128])
        assert isinstance(got, torch.Tensor)
        ref = torch.nn.functional.silu(x.float() @ b.float() + bias.float()).to(x.dtype)
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-2)

    x16 = torch.randn((1, 256), device=DEVICE, dtype=torch.float16) * 0.1
    b16 = torch.randn((256, 256), device=DEVICE, dtype=torch.float16) * 0.1
    got16 = _run_swap_ab(
        _plain_mm, (x16, b16), block_sizes=[8, 64, 128], pid_type="flat"
    )
    assert isinstance(got16, torch.Tensor)
    torch.testing.assert_close(
        got16, (x16.float() @ b16.float()).to(x16.dtype), rtol=1e-2, atol=2e-2
    )


def test_swap_ab_partial_and_full_m_epilogues() -> None:
    torch.manual_seed(1)
    # Odd M=13 over N=192 (non-multiple of 128).
    x13 = torch.randn((13, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    b13 = torch.randn((192, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1
    bias13 = torch.randn((192,), device=DEVICE, dtype=torch.bfloat16) * 0.1
    got13 = _run_swap_ab(_bias_silu_mm, (x13, b13, bias13), block_sizes=[8, 64, 64])
    assert isinstance(got13, torch.Tensor)
    ref13 = torch.nn.functional.silu(x13.float() @ b13.float() + bias13.float()).to(
        x13.dtype
    )
    torch.testing.assert_close(got13, ref13, rtol=1e-2, atol=2e-2)

    # Odd M=31 with 2-D exact-shape residual add.
    x31 = torch.randn((31, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    b31 = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1
    res31 = torch.randn((31, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    got31 = _run_swap_ab(_residual_mm, (x31, b31, res31), block_sizes=[16, 128, 64])
    assert isinstance(got31, torch.Tensor)
    torch.testing.assert_close(
        got31,
        (x31.float() @ b31.float() + res31.float()).to(x31.dtype),
        rtol=1e-2,
        atol=2e-2,
    )

    # Full-tile M=32 with bm=32 and contiguous B.
    x32 = torch.randn((32, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    b32 = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    got32 = _run_swap_ab(_plain_mm, (x32, b32), block_sizes=[32, 64, 128])
    assert isinstance(got32, torch.Tensor)
    torch.testing.assert_close(
        got32, (x32.float() @ b32.float()).to(x32.dtype), rtol=1e-2, atol=2e-2
    )


def test_swap_ab_direct_aux_wait_placement() -> None:
    torch.manual_seed(3)
    x = torch.randn((16, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    b = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1
    res = torch.randn_like(x) * 0.1
    ref = (x.float() @ b.float() + res.float()).to(x.dtype)
    results = []
    for placement in ("post_acc_wait", "pre_acc_wait"):
        got = _run_swap_ab(
            _residual_mm,
            (x, b, res),
            block_sizes=[8, 64, 128],
            direct_aux_placement=placement,
        )
        assert isinstance(got, torch.Tensor)
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-2)
        results.append(got)
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def test_swap_ab_col_major_and_multi_output() -> None:
    torch.manual_seed(2)
    x7 = torch.randn((7, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    b7 = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1
    out7 = torch.empty((256, 7), device=DEVICE, dtype=torch.bfloat16).T
    got7 = _run_swap_ab(_col_out_mm, (x7, b7, out7), block_sizes=[8, 64, 128])
    assert isinstance(got7, torch.Tensor)
    torch.testing.assert_close(
        got7, (x7.float() @ b7.float()).to(x7.dtype), rtol=1e-2, atol=2e-2
    )

    x5 = torch.randn((5, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    b5 = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1
    bias5 = torch.randn((256,), device=DEVICE, dtype=torch.bfloat16) * 0.1
    got5 = _run_swap_ab(_multi_out_mm, (x5, b5, bias5), block_sizes=[8, 64, 128])
    assert isinstance(got5, tuple)
    y5 = x5.float() @ b5.float() + bias5.float()
    torch.testing.assert_close(got5[0], y5.to(x5.dtype), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(
        got5[1], torch.nn.functional.silu(y5).to(x5.dtype), rtol=1e-2, atol=2e-2
    )

    x63 = torch.randn((63, 256), device=DEVICE, dtype=torch.float16) * 0.1
    b63 = torch.randn((256, 256), device=DEVICE, dtype=torch.float16).T * 0.1
    bias63 = torch.randn((256,), device=DEVICE, dtype=torch.float16) * 0.1
    got63 = _run_swap_ab(_bias_silu_mm, (x63, b63, bias63), block_sizes=[32, 128, 64])
    assert isinstance(got63, torch.Tensor)
    ref63 = torch.nn.functional.silu(x63.float() @ b63.float() + bias63.float()).to(
        x63.dtype
    )
    torch.testing.assert_close(got63, ref63, rtol=1e-2, atol=2e-2)


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_hl_dot_bias_silu_mm(
    x: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = torch.nn.functional.silu(
            acc + bias[tile_n].to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_rowwise_gelu_mm(
    x: torch.Tensor,
    bt: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = bt.size()
    sa1 = sa.reshape(m)
    sb1 = sb.reshape(n)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], bt[tile_k, tile_n], acc=acc)
        y = acc * sa1[tile_m][:, None] * sb1[tile_n] + bias[tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.nn.functional.gelu(y).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_rowwise_plain_mm(
    x: torch.Tensor, bt: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = bt.size()
    sa1 = sa.reshape(m)
    sb1 = sb.reshape(n)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], bt[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc * sa1[tile_m][:, None] * sb1[tile_n]).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_tensorwise_gelu_mm(
    x: torch.Tensor,
    bt: torch.Tensor,
    sa: float,
    sb: float,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = bt.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], bt[tile_k, tile_n], acc=acc)
        y = acc * sa * sb + bias[tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.nn.functional.gelu(y).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_rowwise_requant_mm(
    x: torch.Tensor,
    bt: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    so: float,
) -> torch.Tensor:
    m, k = x.size()
    _, n = bt.size()
    sa1 = sa.reshape(m)
    sb1 = sb.reshape(n)
    out = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], bt[tile_k, tile_n], acc=acc)
        y = acc * sa1[tile_m][:, None] * sb1[tile_n]
        out[tile_m, tile_n] = (y * so).to(torch.float8_e4m3fn)
    return out


def test_swap_ab_fp8_decode_epilogues() -> None:
    torch.manual_seed(3)
    for m in (1, 13, 16):
        x = (torch.randn((m, 256), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
        b = (torch.randn((256, 256), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
        bt = b.T
        sa = torch.rand((m, 1), device=DEVICE, dtype=torch.float32) * 0.5 + 0.5
        sb = torch.rand((1, 256), device=DEVICE, dtype=torch.float32) * 0.5 + 0.5
        bias = torch.randn((256,), device=DEVICE, dtype=torch.bfloat16) * 0.2

        got = _run_swap_ab(
            _fp8_rowwise_gelu_mm,
            (x, bt, sa, sb, bias),
            block_sizes=[16, 128, 128],
            ab_stages=6,
        )
        assert isinstance(got, torch.Tensor)
        ref = torch.nn.functional.gelu(
            (x.float() @ bt.float()) * sa * sb + bias.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    # M=16 full tile (FP8 prefer_simt_narrow_store keeps SIMT store at bm=16):
    # rowwise plain (1 colvec + 1 rowvec), tensorwise gelu, and FP8 requant out.
    x16 = (torch.randn((16, 256), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    b16 = (torch.randn((256, 256), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    bt16 = b16.T
    sa16 = torch.rand((16, 1), device=DEVICE, dtype=torch.float32) * 0.5 + 0.5
    sb16 = torch.rand((1, 256), device=DEVICE, dtype=torch.float32) * 0.5 + 0.5
    bias16 = torch.randn((256,), device=DEVICE, dtype=torch.bfloat16) * 0.2

    got_plain = _run_swap_ab(
        _fp8_rowwise_plain_mm,
        (x16, bt16, sa16, sb16),
        block_sizes=[16, 128, 128],
        ab_stages=6,
    )
    assert isinstance(got_plain, torch.Tensor)
    torch.testing.assert_close(
        got_plain,
        ((x16.float() @ bt16.float()) * sa16 * sb16).to(torch.bfloat16),
        rtol=2e-2,
        atol=2e-2,
    )

    sa_s = 0.75
    sb_s = 0.5
    got_tw = _run_swap_ab(
        _fp8_tensorwise_gelu_mm,
        (x16, bt16, sa_s, sb_s, bias16),
        block_sizes=[16, 128, 128],
        ab_stages=6,
    )
    assert isinstance(got_tw, torch.Tensor)
    ref_tw = torch.nn.functional.gelu(
        (x16.float() @ bt16.float()) * sa_s * sb_s + bias16.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(got_tw, ref_tw, rtol=2e-2, atol=2e-2)

    # M=32 full tile: FP8 tensorwise gelu reaches the 1-CTA hoisted-bias TMA
    # store (tcgen05_d_tma), while rowwise plain stays on transposed SIMT store.
    x32 = (torch.randn((32, 256), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    sa32 = torch.rand((32, 1), device=DEVICE, dtype=torch.float32) * 0.5 + 0.5
    got_tw32 = _run_swap_ab(
        _fp8_tensorwise_gelu_mm,
        (x32, bt16, sa_s, sb_s, bias16),
        block_sizes=[32, 128, 128],
        ab_stages=6,
    )
    assert isinstance(got_tw32, torch.Tensor)
    ref_tw32 = torch.nn.functional.gelu(
        (x32.float() @ bt16.float()) * sa_s * sb_s + bias16.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(got_tw32, ref_tw32, rtol=2e-2, atol=2e-2)

    got_rw32 = _run_swap_ab(
        _fp8_rowwise_plain_mm,
        (x32, bt16, sa32, sb16),
        block_sizes=[32, 128, 128],
        ab_stages=6,
    )
    assert isinstance(got_rw32, torch.Tensor)
    torch.testing.assert_close(
        got_rw32,
        ((x32.float() @ bt16.float()) * sa32 * sb16).to(torch.bfloat16),
        rtol=2e-2,
        atol=2e-2,
    )

    so = 1.5
    got_rq = _run_swap_ab(
        _fp8_rowwise_requant_mm,
        (x16, bt16, sa16, sb16, so),
        block_sizes=[16, 128, 128],
        ab_stages=6,
    )
    assert isinstance(got_rq, torch.Tensor)
    ref_rq = ((x16.float() @ bt16.float()) * sa16 * sb16 * so).to(torch.float8_e4m3fn)
    torch.testing.assert_close(got_rq.float(), ref_rq.float(), rtol=1e-1, atol=1e-1)

    # 16-bit accumulating hl.dot(..., acc=acc) on skinny swap-AB hoisted-bias TMA store.
    xb = torch.randn((16, 256), device=DEVICE, dtype=torch.bfloat16) * 0.1
    bb = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16).T * 0.1
    got_dot = _run_swap_ab(
        _bf16_hl_dot_bias_silu_mm,
        (xb, bb, bias16),
        block_sizes=[16, 128, 64],
        ab_stages=4,
    )
    assert isinstance(got_dot, torch.Tensor)
    ref_dot = torch.nn.functional.silu(xb.float() @ bb.float() + bias16.float()).to(
        torch.bfloat16
    )
    torch.testing.assert_close(got_dot, ref_dot, rtol=1e-2, atol=2e-2)


def test_swap_ab_m64_two_cta_whole_and_partial_n() -> None:
    """M=64 16-bit wide-N swapped 2-CTA 128x64x128 ab=8 (both whole N % 128 == 0
    and partial-64-row N % 128 == 64 like N=30528)."""
    torch.manual_seed(9)
    for n_dim in (8192, 8256):
        x64 = torch.randn((64, 1024), device=DEVICE, dtype=torch.bfloat16) * 0.1
        b64 = torch.randn((n_dim, 1024), device=DEVICE, dtype=torch.bfloat16).T * 0.1
        got64 = _run_swap_ab(
            _plain_mm,
            (x64, b64),
            block_sizes=[64, 128, 128],
            ab_stages=8,
            cluster_m=2,
        )
        assert isinstance(got64, torch.Tensor)
        torch.testing.assert_close(
            got64, (x64.float() @ b64.float()).to(x64.dtype), rtol=2e-2, atol=2e-2
        )
