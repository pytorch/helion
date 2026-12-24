"""Runtime numerics of tcgen05 epilogues that store row reductions of the
accumulator per output tile (sm_100 GPU).

The CPU side, which pins the rendered walk, is
``test_cute_tcgen05_row_reduction``.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import plain_bmm_into
from helion._testing.cute_row_reduction import batched_row_partials
from helion._testing.cute_row_reduction import bmm_xy_partials
from helion._testing.cute_row_reduction import configured
from helion._testing.cute_row_reduction import ln_args
from helion._testing.cute_row_reduction import matmul_args
from helion._testing.cute_row_reduction import mm_acc_stats
from helion._testing.cute_row_reduction import mm_independent_rounded_sum
from helion._testing.cute_row_reduction import mm_relu_rowsum
from helion._testing.cute_row_reduction import mm_res_ln_stats
from helion._testing.cute_row_reduction import mm_row_stats
from helion._testing.cute_row_reduction import mm_rowsum
from helion._testing.cute_row_reduction import mm_rowsum_then_relu
from helion._testing.cute_row_reduction import partials
from helion._testing.cute_row_reduction import reference_partials
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


# Each way the TMEM load spreads a CTA's rows (``row_reduction_epilogue``):
# one row per thread (a one-CTA 128-row tile and the 256-row CTA pair), two
# warps per row (the bm=128 CTA pair, 1024^3's default) and lanes sharing two
# rows per thread (a 64-row tile); the pair and the lanes over M and N edges.
_STATS_CASES = {
    "thread": (
        (1024, 1024, 512),
        {
            "block_sizes": [128, 128, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_ab_stages": 3,
        },
    ),
    "thread_pair_edges": (
        (1000, 1000, 512),
        {
            "block_sizes": [256, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
        },
    ),
    "warp_pair": ((1024, 1024, 512), {}),
    "lanes_edges": (
        (1000, 1000, 256),
        {"block_sizes": [64, 128, 64], "pid_type": "flat", "tcgen05_cluster_m": 1},
    ),
}


@pytest.mark.parametrize("case", sorted(_STATS_CASES))
def test_row_stats_match_torch(case: str) -> None:
    (m, n, k), overrides = _STATS_CASES[case]
    x, w = matmul_args(m, n, k, device=DEVICE)
    probe = mm_row_stats.bind((x, w, *partials(m, n, 128, 3, device=DEVICE)))
    config = configured(probe, overrides)
    block_n = config.config["block_sizes"][1]
    s1, s2, mx = partials(m, n, block_n, 3, device=DEVICE)
    bound = mm_row_stats.bind((x, w, s1, s2, mx))
    bound.set_config(config)
    out = bound(x, w, s1, s2, mx)
    y = (x.float() @ w.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, y, atol=0.0625, rtol=1.6e-2)
    # Each partial against its own (row, N tile), from the stored output.
    yf = out.float()
    torch.testing.assert_close(
        s1, reference_partials(yf, block_n, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(
        s2, reference_partials(yf * yf, block_n, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(
        mx, reference_partials(yf, block_n, "max"), atol=0, rtol=0
    )


@pytest.mark.parametrize("case", sorted(_STATS_CASES))
def test_accumulator_stats_match_torch(case: str) -> None:
    """The walk's statistics of the accumulator, each partial against its
    own (row, N tile)."""
    (m, n, k), overrides = _STATS_CASES[case]
    x, w = matmul_args(m, n, k, device=DEVICE)
    probe = mm_acc_stats.bind((x, w, *partials(m, n, 128, 3, device=DEVICE)))
    config = configured(probe, overrides)
    block_n = config.config["block_sizes"][1]
    s1, s2, mx = partials(m, n, block_n, 3, device=DEVICE)
    bound = mm_acc_stats.bind((x, w, s1, s2, mx))
    bound.set_config(config)
    bound(x, w, s1, s2, mx)
    acc = x.float() @ w.float()
    torch.testing.assert_close(
        s1, reference_partials(acc, block_n, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(
        s2, reference_partials(acc * acc, block_n, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(
        mx, reference_partials(acc, block_n, "max"), atol=1e-4, rtol=1e-5
    )


@pytest.mark.parametrize(
    ("kernel", "dtype"),
    (
        (mm_relu_rowsum, torch.float32),
        (mm_rowsum_then_relu, torch.float32),
        (mm_relu_rowsum, torch.bfloat16),
    ),
    ids=("relu_first", "sum_first", "bf16_partials"),
)
def test_relu_and_row_sums_match_torch(kernel: object, dtype: torch.dtype) -> None:
    """The default config of a pointwise output beside the row sums, either
    store first, and partials rounded to bf16."""
    x, w = matmul_args(2048, 1024, 512, device=DEVICE)
    probe = kernel.bind((x, w, *partials(2048, 1024, 128, 1, device=DEVICE)))  # pyrefly: ignore [missing-attribute]
    config = configured(probe, {})
    block_n = config.config["block_sizes"][1]
    part = partials(2048, 1024, block_n, 1, device=DEVICE)[0].to(dtype)
    bound = kernel.bind((x, w, part))  # pyrefly: ignore [missing-attribute]
    bound.set_config(config)
    out = bound(x, w, part)
    y = x.float() @ w.float()
    torch.testing.assert_close(out.float(), torch.relu(y), atol=0.0625, rtol=1.6e-2)
    expected = reference_partials(y, block_n, "sum")
    if dtype == torch.float32:
        torch.testing.assert_close(part, expected, atol=1e-3, rtol=1e-4)
    else:
        torch.testing.assert_close(part, expected.to(dtype), atol=1e-2, rtol=1.6e-2)


def test_row_sums_alone_match_torch() -> None:
    """Row sums with no tile store, over the default's tunable N tile."""
    x, w = matmul_args(1000, 1000, 512, device=DEVICE)
    bound = mm_rowsum.bind((x, w))
    # the registered N tile is the first block size
    block_n = bound.config_spec.default_config().config["block_sizes"][0]
    part = mm_rowsum(x, w)
    torch.testing.assert_close(
        part,
        reference_partials(x.float() @ w.float(), block_n, "sum"),
        atol=1e-3,
        rtol=1e-4,
    )


@pytest.mark.parametrize("case", sorted(_STATS_CASES))
def test_ln_stats_of_the_stored_value_match_torch(case: str) -> None:
    """The store's walk folds the sums of its own ``bias + residual`` value."""
    (m, n, k), overrides = _STATS_CASES[case]
    x, w = matmul_args(m, n, k, device=DEVICE)
    bias, res = ln_args(m, n, device=DEVICE)
    probe = mm_res_ln_stats.bind(
        (x, w, bias, res, *partials(m, n, 128, 2, device=DEVICE))
    )
    config = configured(probe, overrides)
    block_n = config.config["block_sizes"][1]
    s1, s2 = partials(m, n, block_n, 2, device=DEVICE)
    bound = mm_res_ln_stats.bind((x, w, bias, res, s1, s2))
    bound.set_config(config)
    h = bound(x, w, bias, res, s1, s2)
    g = ((x.float() @ w.float()) + bias.float()).to(torch.bfloat16).float()
    torch.testing.assert_close(
        h, (g + res.float()).to(torch.bfloat16), atol=0.0625, rtol=1.6e-2
    )
    hf = h.float()
    torch.testing.assert_close(
        s1, reference_partials(hf, block_n, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(
        s2, reference_partials(hf * hf, block_n, "sum"), atol=1e-3, rtol=1e-4
    )


def test_row_stats_on_an_odd_width_subtile_match_torch() -> None:
    """The aligned-N pair at physical width 144 stores (128, 48) subtiles,
    whose 48 values per thread the riders' tree folds."""
    a, b, _ = bf16_mm_args(1024, 144, 512, device=DEVICE)
    s1, s2, mx = partials(1024, 144, 256, 3, device=DEVICE)
    bound = mm_row_stats.bind((a, b, s1, s2, mx))
    bound.set_config(aligned_n_bf16_config(tcgen05_tile_n=144, tcgen05_ab_stages=6))
    out = bound(a, b, s1, s2, mx)
    yf = out.float()
    torch.testing.assert_close(
        out, (a.float() @ b.float()).to(torch.bfloat16), atol=0.0625, rtol=1.6e-2
    )
    torch.testing.assert_close(
        s1, reference_partials(yf, 256, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(
        s2, reference_partials(yf * yf, 256, "sum"), atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(mx, reference_partials(yf, 256, "max"), atol=0, rtol=0)


def test_negative_row_maxima_past_n_match_torch() -> None:
    """Rows whose values are all negative over a partial last N tile: the
    narrow (bf16) maxima mask the columns past N to -inf rather than read
    the zeros the accumulator holds there."""
    m, n, k = 1000, 1000, 512
    _, overrides = _STATS_CASES["thread_pair_edges"]
    x = torch.rand(m, k, device=DEVICE).to(torch.bfloat16)
    w = (-torch.rand(k, n, device=DEVICE) / k**0.5).to(torch.bfloat16)
    probe = mm_row_stats.bind((x, w, *partials(m, n, 128, 3, device=DEVICE)))
    config = configured(probe, overrides)
    block_n = config.config["block_sizes"][1]
    s1, s2, mx = partials(m, n, block_n, 3, device=DEVICE)
    bound = mm_row_stats.bind((x, w, s1, s2, mx))
    bound.set_config(config)
    out = bound(x, w, s1, s2, mx)
    assert bool((out.float() < 0).all())
    torch.testing.assert_close(
        mx, reference_partials(out.float(), block_n, "max"), atol=0, rtol=0
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gpu_ln_gemm1_atomic(
    x: torch.Tensor, wo: torch.Tensor, bo: torch.Tensor, res: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wo.size(0)
    h = torch.empty([m, n], dtype=x.dtype, device=x.device)
    stats = torch.zeros([2, m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wo[tile_n, tile_k].T)
        lin = (acc + bo[tile_n].to(torch.float32)).to(x.dtype)
        hv = (lin.to(torch.float32) + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        h[tile_m, tile_n] = hv
        hf = hv.to(torch.float32)
        hl.atomic_add(stats, [0, tile_m], hf.sum(1))
        hl.atomic_add(stats, [1, tile_m], (hf * hf).sum(1))
    return h, stats


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _gpu_ln_gemm2_colvec(
    h: torch.Tensor,
    wf: torch.Tensor,
    c: torch.Tensor,
    bf: torch.Tensor,
    stats: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, d = h.size()
    n = wf.size(0)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf[tile_n, tile_k].T)
        mu = stats[0, tile_m] / d
        r = torch.rsqrt(stats[1, tile_m] / d - mu * mu + eps)
        out[tile_m, tile_n] = (
            r[:, None] * (acc - mu[:, None] * c[None, tile_n]) + bf[None, tile_n]
        ).to(h.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gpu_oproj_res_stats(
    attn: torch.Tensor, wo_t: torch.Tensor, res: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = attn.size()
    n = wo_t.size(1)
    h = torch.empty([m, n], dtype=attn.dtype, device=attn.device)
    ss = torch.zeros([m], dtype=torch.float32, device=attn.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, attn[tile_m, tile_k], wo_t[tile_k, tile_n])
        hv = (acc + res[tile_m, tile_n].to(torch.float32)).to(attn.dtype)
        h[tile_m, tile_n] = hv
        hf = hv.to(torch.float32)
        hl.atomic_add(ss, [tile_m], (hf * hf).sum(-1))
    return h, ss


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _gpu_qkv_row_affine(
    h: torch.Tensor, ss: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        r = torch.rsqrt(ss[tile_m] / k + 1e-5)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * r[:, None]).to(h.dtype)
    return out


@pytest.mark.parametrize("m", [512, 300])
def test_atomic_row_reduction_and_colvec_layernorm_chain_match_torch(m: int) -> None:
    """Two-launch LayerNorm chain (atomic row-reduction stats + 1-D colvec
    rsqrt/mu epilogue) matches eager PyTorch for full and partial-M tiles."""
    torch.manual_seed(0)
    k, d, n, eps = 256, 512, 512, 1e-5
    x = (torch.randn((m, k), device=DEVICE) * 0.25).to(torch.bfloat16)
    wo = (torch.randn((d, k), device=DEVICE) * (k**-0.5)).to(torch.bfloat16)
    bo = (torch.randn((d,), device=DEVICE) * 0.1).to(torch.bfloat16)
    res = (torch.randn((m, d), device=DEVICE) * 0.25).to(torch.bfloat16)
    lw = 1.0 + 0.1 * torch.randn((d,), device=DEVICE)
    lb = 0.1 * torch.randn((d,), device=DEVICE)
    w1 = (torch.randn((n, d), device=DEVICE) * (d**-0.5)).to(torch.bfloat16)
    b1 = (torch.randn((n,), device=DEVICE) * 0.1).to(torch.bfloat16)

    two_cta = {
        "block_sizes": [256, 256, 128],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 3,
    }
    b1_k = _gpu_ln_gemm1_atomic._bind_isolated((x, wo, bo, res))
    h, stats = b1_k.compile_config(configured(b1_k, two_cta), allow_print=False)(
        x, wo, bo, res
    )
    wf = (w1.float() * lw[None, :]).to(torch.bfloat16)
    c = wf.float().sum(1).contiguous()
    bf = (w1.float() @ lb + b1.float()).contiguous()
    b2_k = _gpu_ln_gemm2_colvec._bind_isolated((h, wf, c, bf, stats, eps))
    y = b2_k.compile_config(configured(b2_k, two_cta), allow_print=False)(
        h, wf, c, bf, stats, eps
    )

    h_ref = (torch.nn.functional.linear(x, wo, bo).float() + res.float()).to(
        torch.bfloat16
    )
    hn_ref = torch.nn.functional.layer_norm(h_ref.float(), (d,), lw, lb, eps).to(
        torch.bfloat16
    )
    y_ref = torch.nn.functional.linear(hn_ref, w1, b1)
    torch.testing.assert_close(h, h_ref, atol=6.25e-2, rtol=2e-2)
    torch.testing.assert_close(stats[0], h.float().sum(1), atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(
        stats[1], (h.float() * h.float()).sum(1), atol=1e-2, rtol=1e-3
    )
    torch.testing.assert_close(y, y_ref, atol=6.25e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("m", "d", "overrides"),
    [
        (
            64,
            512,
            {
                "block_sizes": [64, 64, 128],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
            },
        ),
        (
            64,
            520,
            {
                "block_sizes": [64, 64, 128],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
            },
        ),
        (
            512,
            512,
            {
                "block_sizes": [256, 256, 128],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 3,
            },
        ),
    ],
)
def test_atomic_row_reduction_bm64_lanes_and_pre_k_colvec_rmsnorm_match_torch(
    m: int, d: int, overrides: dict[str, object]
) -> None:
    """RMSNorm chain (1-D atomic row sum-of-squares + pre-K-loop colvec rsqrt
    epilogue) matches eager PyTorch on bm=64 ('lanes', full and partial-N) and
    2-CTA 256x256."""
    torch.manual_seed(1)
    k, n = 256, 512
    attn = (torch.randn((m, k), device=DEVICE) * 0.25).to(torch.bfloat16)
    wo_t = (torch.randn((d, k), device=DEVICE) * (k**-0.5)).to(torch.bfloat16).T
    res = (torch.randn((m, d), device=DEVICE) * 0.25).to(torch.bfloat16)
    g = (torch.rand((d,), device=DEVICE) + 0.5).to(torch.bfloat16)
    wt = (torch.randn((n, d), device=DEVICE) * (d**-0.5)).to(torch.bfloat16).T

    b1_k = _gpu_oproj_res_stats._bind_isolated((attn, wo_t, res))
    h, ss = b1_k.compile_config(configured(b1_k, overrides), allow_print=False)(
        attn, wo_t, res
    )
    h_ref = (attn.float() @ wo_t.float() + res.float()).to(torch.bfloat16)
    torch.testing.assert_close(h, h_ref, atol=6.25e-2, rtol=2e-2)
    torch.testing.assert_close(ss, (h.float() * h.float()).sum(1), atol=1e-2, rtol=1e-3)
    if d % 128 != 0:
        return
    wf_t = (wt.float() * g.float()[:, None]).to(torch.bfloat16)
    b2_k = _gpu_qkv_row_affine._bind_isolated((h, ss, wf_t))
    y = b2_k.compile_config(configured(b2_k, overrides), allow_print=False)(h, ss, wf_t)
    r_ref = torch.rsqrt(h_ref.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    y_ref = (h_ref.float() * r_ref * g.float()).to(torch.bfloat16) @ wt
    torch.testing.assert_close(y, y_ref, atol=6.25e-2, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gpu_colvec_post_broadcast_relu(
    h: torch.Tensor, stats: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * torch.relu(stats[0, tile_m][:, None])).to(h.dtype)
    return out


def test_colvec_relu_materialized_matches_torch() -> None:
    """Post-broadcast relu over a colvec slice materializes to TensorSSA on a
    2-CTA 256x256 single-row epilogue and matches eager PyTorch."""
    torch.manual_seed(2)
    m, k, n = 512, 256, 512
    h = (torch.randn((m, k), device=DEVICE) * 0.25).to(torch.bfloat16)
    stats = torch.randn((2, m), device=DEVICE, dtype=torch.float32)
    wf_t = (torch.randn((n, k), device=DEVICE) * (k**-0.5)).to(torch.bfloat16).T
    bk = _gpu_colvec_post_broadcast_relu._bind_isolated((h, stats, wf_t))
    cfg = configured(
        bk,
        {
            "block_sizes": [256, 256, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 3,
        },
    )
    got = bk.compile_config(cfg, allow_print=False)(h, stats, wf_t)
    ref = ((h.float() @ wf_t.float()) * torch.relu(stats[0])[:, None]).to(
        torch.bfloat16
    )
    torch.testing.assert_close(got, ref, atol=6.25e-2, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gpu_bmm_threshold_stats(
    q: torch.Tensor, k: torch.Tensor, pmax: torch.Tensor, pok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, m, kk = q.size()
    n = k.size(2)
    out = torch.empty([batch, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc, q[tile_b.begin, tile_m, tile_k], k[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc
        pmax[tile_b.begin, tile_m, tile_n.id] = torch.amax(acc, 1)
        ok = torch.where(acc > float("-inf"), 1.0, 0.0)
        pok[tile_b.begin, tile_m, tile_n.id] = torch.amax(ok, 1)
    return out, pmax, pok


def test_threshold_indicator_nan_and_neg_inf_bit_exact_gpu() -> None:
    """Post-store threshold indicator riding (2-CTA pair and 64-row 1-CTA
    ``lanes`` ownership) matches eager PyTorch bit-for-bit across all-``-inf``,
    all-``NaN``, mixed ``NaN`` + finite, and mixed ``NaN`` + ``-inf`` rows on
    Blackwell."""
    torch.manual_seed(3)
    batch, m, n, k = 2, 512, 512, 128
    q = (torch.randn((batch, m, k), device=DEVICE) * 0.2).to(torch.bfloat16)
    kk = (torch.randn((batch, k, n), device=DEVICE) * 0.2).to(torch.bfloat16)
    # Batch 0: kk strictly positive -> row 0 is strictly all -inf, row 1 all NaN.
    kk[0].fill_(0.25)
    q[0, 0, :].fill_(float("-inf"))
    q[0, 1, :].fill_(float("nan"))
    # Batch 1: col 0 of kk is NaN, cols 1.. strictly positive ->
    # row 0 has NaN at col 0 and finite > 0 at cols 1..;
    # row 1 has NaN at col 0 and -inf at cols 1..
    kk[1].fill_(0.25)
    kk[1, :, 0] = float("nan")
    q[1, 0, :].fill_(0.5)
    q[1, 1, :].fill_(float("-inf"))
    pmax = torch.empty((batch, m, n // 128), device=DEVICE, dtype=torch.float32)
    pok = torch.empty((batch, m, n // 128), device=DEVICE, dtype=torch.float32)
    bk = _gpu_bmm_threshold_stats._bind_isolated((q, kk, pmax, pok))
    cfg = configured(
        bk,
        {
            "block_sizes": [256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 6,
            "tcgen05_c_stages": 4,
            "tcgen05_epi_subtile_n": 16,
            "tcgen05_sched_stage_count": 1,
            "tcgen05_l2_swizzle_size": 2,
            "indexing": ["tensor_descriptor"] * 5,
        },
    )
    out, got_pmax, got_pok = bk.compile_config(cfg, allow_print=False)(q, kk, pmax, pok)
    # Confirm every intended special-value row actually landed in ``out``.
    assert (out[0, 0] == float("-inf")).all()
    assert out[0, 1].isnan().all()
    assert out[1, 0, 0].isnan() and out[1, 0, 1:].isfinite().all()
    assert out[1, 1, 0].isnan() and (out[1, 1, 1:] == float("-inf")).all()
    ref_pmax = out.view(batch, m, n // 128, 128).amax(-1)
    ref_pok = (out.view(batch, m, n // 128, 128) > float("-inf")).any(-1).float()
    assert got_pok[1, 0, 0].item() == 1.0  # mixed NaN + finite -> 1.0
    assert got_pok[1, 1, 0].item() == 0.0  # mixed NaN + -inf -> 0.0
    assert torch.equal(got_pmax.isnan(), ref_pmax.isnan())
    assert torch.equal(got_pmax[~got_pmax.isnan()], ref_pmax[~ref_pmax.isnan()])
    assert torch.equal(got_pok, ref_pok)

    # Also verify non-scalar ``lanes`` ownership (2-D 64-row 1-CTA tile) on GPU.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _gpu_2d_lanes_threshold(
        a_t: torch.Tensor, b_t: torch.Tensor, pok_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_d, k_d = a_t.size()
        _, n_d = b_t.size()
        out_t = torch.empty([m_d, n_d], dtype=torch.float32, device=a_t.device)
        for tm, tn in hl.tile([m_d, n_d], block_size=[None, 128]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k_d):
                acc = torch.addmm(acc, a_t[tm, tk], b_t[tk, tn])
            out_t[tm, tn] = acc
            pok_t[tm, tn.id] = torch.amax(torch.where(acc > float("-inf"), 1.0, 0.0), 1)
        return out_t, pok_t

    q2d = q[1].contiguous()
    k2d = kk[1].contiguous()
    pok2d = torch.empty((m, n // 128), device=DEVICE, dtype=torch.float32)
    bk_lanes = _gpu_2d_lanes_threshold._bind_isolated((q2d, k2d, pok2d))
    cfg_lanes = configured(
        bk_lanes,
        {
            "block_sizes": [64, 64],
            "pid_type": "flat",
            "tcgen05_cluster_m": 1,
            "tcgen05_ab_stages": 2,
        },
    )
    out2d, got_pok2d = bk_lanes.compile_config(cfg_lanes, allow_print=False)(
        q2d, k2d, pok2d
    )
    ref_pok2d = (out2d.view(m, n // 128, 128) > float("-inf")).any(-1).float()
    assert got_pok2d[0, 0].item() == 1.0
    assert got_pok2d[1, 0].item() == 0.0
    assert torch.equal(got_pok2d, ref_pok2d)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gpu_fp8_rowwise_gelu(
    a: torch.Tensor,
    bt: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    _, n = bt.size()
    sa1 = sa.reshape(m)
    sb1 = sb.reshape(n)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], bt[tile_k, tile_n], acc=acc)
        y = acc * sa1[tile_m][:, None] * sb1[tile_n] + bias[tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.nn.functional.gelu(y).to(torch.bfloat16)
    return out


def test_fp8_rowwise_gelu_pair256_clipped_tile224_gpu() -> None:
    """FP8 general epilogue on 256x224x128 (clipped last N tile: 512 % 224 != 0)
    matches eager PyTorch on Blackwell."""
    torch.manual_seed(5)
    m, n, k = 512, 512, 256
    a = (torch.randn((m, k), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    sa = torch.rand((m, 1), device=DEVICE, dtype=torch.float32) * 0.25 + 0.05
    sb = torch.rand((1, n), device=DEVICE, dtype=torch.float32) * 0.25 + 0.05
    bias = (torch.randn((n,), device=DEVICE) * 0.5).to(torch.bfloat16)
    bk = _gpu_fp8_rowwise_gelu._bind_isolated((a, b.T, sa, sb, bias))
    cfg = configured(
        bk,
        {
            "block_sizes": [256, 256, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_tile_n": 224,
            "l2_groupings": [1],
        },
    )
    assert "(256, 224, 128)" in bk.to_code(cfg)
    got = bk.compile_config(cfg, allow_print=False)(a, b.T, sa, sb, bias)
    ref = torch.nn.functional.gelu(
        (a.float() @ b.float().T) * sa * sb + bias.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(got, ref, atol=6.25e-2, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gpu_gelu_bwd_pre_cast(
    a: torch.Tensor, b: torch.Tensor, pre: torch.Tensor, c1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    d = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        x = pre[tile_m, tile_n].to(torch.float32)
        cdf = (torch.erf(x * 0.7071067811865476) + 1.0) * 0.5
        pdf = torch.exp(x * x * -0.5) * 0.3989422804014327
        vf = acc * (cdf + x * pdf)
        d[tile_m, tile_n] = vf.to(a.dtype)
        c1[tile_m.id, tile_n] = torch.sum(vf, 0)
    return d, c1


@pytest.mark.parametrize("fast_math", (False, True))
def test_gelu_bwd_pre_cast_epi32_clc_and_tile224_gpu(fast_math: bool) -> None:
    """Pre-cast FP32 col-sink ride + packed ``erf``/``exp`` + ``epi_subtile_n=32``
    under CLC and clipped ``256x224`` match eager PyTorch."""
    torch.manual_seed(4)
    m, n, k = 512, 512, 256
    a = (torch.randn((m, k), device=DEVICE) * 0.2).to(torch.bfloat16)
    b = (torch.randn((n, k), device=DEVICE) * 0.2).to(torch.bfloat16).T
    pre = (torch.randn((m, n), device=DEVICE) * 2.0).to(torch.bfloat16)
    c1 = torch.empty((m // 256, n), device=DEVICE, dtype=torch.float32)
    x = pre.float()
    acc_ref = a.float() @ b.float()
    cdf = (torch.erf(x * 0.7071067811865476) + 1.0) * 0.5
    pdf = torch.exp(x * x * -0.5) * 0.3989422804014327
    vf_ref = acc_ref * (cdf + x * pdf)
    d_ref = vf_ref.to(torch.bfloat16)
    c1_ref = vf_ref.view(m // 256, 256, n).sum(1)

    kern = helion.kernel(
        _gpu_gelu_bwd_pre_cast.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=fast_math,
    )
    bk = kern._bind_isolated((a, b, pre, c1))
    for ov in (
        {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 5,
            "tcgen05_epi_subtile_n": 32,
            "tcgen05_aux_load_mode": "epi_tma",
            "indexing": ["tensor_descriptor"] * 5,
        },
        {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 4,
            "tcgen05_tile_n": 224,
            "tcgen05_aux_load_mode": "epi_tma",
        },
    ):
        cfg = configured(bk, ov)
        d_got, c1_got = bk.compile_config(cfg, allow_print=False)(a, b, pre, c1)
        torch.testing.assert_close(d_got, d_ref, atol=6.25e-2, rtol=2e-2)
        torch.testing.assert_close(c1_got, c1_ref, atol=1e-1, rtol=2e-2)


@pytest.mark.parametrize(
    ("sums", "n", "dtype"),
    [
        # Without sums, N=256 has CTA pairs to search instead.
        ("none", 240, torch.bfloat16),
        ("rows", 240, torch.float16),
        ("rows", 256, torch.bfloat16),
        ("only", 240, torch.bfloat16),
        ("only", 256, torch.float16),
    ],
)
def test_ragged_batch_default_is_one_wide_tile(
    sums: str, n: int, dtype: torch.dtype
) -> None:
    # 272 rows end in a tile with 16 of its 128 rows. The outputs start as
    # NaN and have a guard row.
    a = torch.randn((8, 272, 128), device=DEVICE, dtype=dtype) / 8
    b = torch.randn((8, 128, n), device=DEVICE, dtype=dtype)
    nan = float("nan")
    out = torch.full((8, 273, n), nan, device=DEVICE, dtype=dtype)[:, :272]
    args = (a, b, None if sums == "only" else out)
    kernel = plain_bmm_into if sums == "none" else batched_row_partials
    bound = kernel.bind(args)
    config = bound.config_spec.default_config()
    assert config.block_sizes[-3:-1] == [128, 128]
    assert "tcgen05_acc_pipeline" in bound.to_code(config)
    bound.set_config(config)
    rows = bound(*args)
    expected = torch.bmm(a.float(), b.float())
    if sums != "only":
        torch.testing.assert_close(out.float(), expected, rtol=0.02, atol=0.02)
        assert out._base[:, 272].isnan().all()
    if sums != "none":
        for actual, y in zip(rows, expected, strict=True):
            tiles = reference_partials(y, 128, "sum")
            torch.testing.assert_close(actual, tiles, rtol=1e-3, atol=0.05)


@pytest.mark.parametrize(
    "dtype,kind", [(torch.bfloat16, "sum"), (torch.float16, "max")]
)
def test_xy_partials_mask_the_last_tiles(dtype: torch.dtype, kind: str) -> None:
    # Neither output axis nor K ends at the tile boundary. All-negative
    # maxima catch using the sum identity (zero) in place of -inf.
    a = torch.rand((3, 144, 80), device=DEVICE, dtype=dtype)
    w = -torch.rand((3, 208, 80), device=DEVICE, dtype=dtype)
    args = (a, w.mT, kind)
    bound = bmm_xy_partials.bind(args)
    config = helion.Config(
        block_sizes=[128, 128, 64], pid_type="flat", tcgen05_cluster_m=1
    )
    assert "tcgen05_acc_pipeline" in bound.to_code(config)
    bound.set_config(config)
    out, x, y = bound(*args)
    torch.testing.assert_close(out, torch.bmm(a, w.mT), rtol=0.02, atol=0.01)
    reduce = torch.sum if kind == "sum" else torch.amax
    for dim, actual in ((2, x), (1, y)):
        expected = torch.stack(
            [reduce(t, dim=dim) for t in out.float().split(128, dim=dim)], dim=dim
        )
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-5)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("case", ("thread", "thread_pair_edges"))
def test_independent_sum_rounds_before_reducing(case: str, dtype: torch.dtype) -> None:
    (m, n, k), overrides = _STATS_CASES[case]
    x = torch.zeros(m, k, dtype=dtype, device=DEVICE)
    w = torch.zeros(n, k, dtype=dtype, device=DEVICE).T
    # A single nonzero term puts every accumulator exactly halfway
    # between two representable values. Summing before rounding differs.
    x[:, 0] = 1.0 + torch.finfo(dtype).eps
    w[0, :] = 1.5
    part = torch.empty(m, helion.cdiv(n, 128), device=DEVICE)
    bound = mm_independent_rounded_sum._bind_isolated((x, w, part))
    bound.set_config(configured(bound, overrides))
    result = bound(x, w, part)
    acc = x[:, :1].float() * w[:1, :].float()
    expected = reference_partials(acc.to(dtype).float(), 128, "sum")
    assert not torch.equal(expected, reference_partials(acc, 128, "sum"))
    torch.testing.assert_close(result, acc.square().to(dtype), atol=0, rtol=0)
    torch.testing.assert_close(part, expected, atol=0, rtol=0)
