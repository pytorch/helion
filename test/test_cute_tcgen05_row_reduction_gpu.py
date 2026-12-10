"""Runtime numerics of tcgen05 epilogues that store row reductions of the
accumulator per output tile (sm_100 GPU).

The CPU side, which pins the rendered walk, is
``test_cute_tcgen05_row_reduction``.
"""

from __future__ import annotations

import pytest
import torch

from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_row_reduction import configured
from helion._testing.cute_row_reduction import ln_args
from helion._testing.cute_row_reduction import matmul_args
from helion._testing.cute_row_reduction import mm_acc_stats
from helion._testing.cute_row_reduction import mm_relu_rowsum
from helion._testing.cute_row_reduction import mm_res_ln_stats
from helion._testing.cute_row_reduction import mm_row_stats
from helion._testing.cute_row_reduction import mm_rowsum
from helion._testing.cute_row_reduction import mm_rowsum_then_relu
from helion._testing.cute_row_reduction import partials
from helion._testing.cute_row_reduction import reference_partials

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
