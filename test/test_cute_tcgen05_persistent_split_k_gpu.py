"""GPU tests of the persistent tcgen05 split-K (``tcgen05_split_k`` on a
persistent pid type).

Each (output tile, split) is a unit of the persistent scheduler; the
epilogue role's exchange has every split but the last publish its fp32
slab, and the last split (the designated reducer) adds them in split order
in its store, which alone stores the tile.  These tests pin the
numerics against an fp32 reference on one-CTA and CtaGroup.TWO pair tiles,
one-shot grids and grids that walk several units per CTA, any split count,
the fp32 output, bitwise run-to-run repeatability (the sum order is fixed)
and repeated CUDA-graph replays (each tile's reducer resets its counter
for the next launch).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma
from helion._testing import DEVICE
from helion._testing import onlyBackends
from helion._testing import skipIfNotCUDA
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="tcgen05 needs Blackwell (sm_100+)",
)


@helion.kernel(static_shapes=True)
def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _gemm_fp32_out(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype).to(torch.float32)
    return out


def _config(
    bm: int, bn: int, split: int, *, pair: bool = False, c_stages: int = 2
) -> helion.Config:
    return helion.Config(
        block_sizes=[bm, bn, 64],
        pid_type="persistent_blocked",
        tcgen05_cta_group="two" if pair else "auto",
        tcgen05_cluster_m=2 if pair else 1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=c_stages,
        l2_groupings=[1],
        indexing=["tensor_descriptor"] * 3,
        tcgen05_split_k=split,
    )


def _operands(m: int, n: int, k: int, *, a_mn_major: bool):
    torch.manual_seed(0)
    a = (
        torch.randn(k, m, device=DEVICE, dtype=torch.bfloat16).T
        if a_mn_major
        else torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    )
    b = (torch.randn(k, n, device=DEVICE) / k**0.5).to(torch.bfloat16)
    return a, b


# Why each axis: one-CTA vs CtaGroup.TWO pairs of 256 and 128 rows (each
# pair CTA exchanges its own 128 or 64 rows); one wave vs several units per
# CTA (the persistent ``while``), with C-ring depths whose stage cycle a
# skipped store would break (two subtiles on four stages); power-of-two vs
# other splits (the counter reset); K-major vs MN-major A (a wgrad's dY^T);
# the 64-row one-CTA tile, whose 16-datapath TMEM read takes another atom
# for a bf16 output than for fp32 (the slabs follow the store's).
_CASES = (
    # (m, n, k, bm, bn, split, pair, a_mn_major, c_stages)
    (1024, 768, 8192, 128, 128, 3, False, False, 2),
    (2048, 768, 8192, 128, 128, 2, False, False, 2),
    (4096, 768, 8192, 128, 64, 2, False, False, 4),
    (2304, 768, 8192, 256, 128, 2, True, True, 2),
    (1024, 512, 8192, 256, 128, 6, True, True, 2),
    (1024, 512, 8192, 128, 128, 3, True, True, 2),
    (128, 512, 16384, 128, 64, 16, False, True, 2),
    (1024, 768, 8192, 64, 128, 2, False, False, 2),
)


@onlyBackends(["cute"])
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "m,n,k,bm,bn,split,pair,a_mn_major,c_stages",
    _CASES,
    ids=(
        "one-cta-s3",
        "one-cta-loop-s2",
        "one-cta-loop-c4-s2",
        "pair-s2",
        "pair-s6",
        "pair128-s3",
        "narrow-s16",
        "bm64-s2",
    ),
)
def test_persistent_split_matches_the_reference_bitwise_repeatably(
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    split: int,
    pair: bool,
    a_mn_major: bool,
    c_stages: int,
) -> None:
    a, b = _operands(m, n, k, a_mn_major=a_mn_major)
    bound = _gemm.bind((a, b))
    config = _config(bm, bn, split, pair=pair, c_stages=c_stages)
    code = bound.to_code(config)
    assert "tcgen05_sk_counter" in code
    fn = bound.compile_config(config)
    first = fn(a, b)
    second = fn(a, b)
    torch.testing.assert_close(
        first.float(), a.float() @ b.float(), rtol=1e-2, atol=1e-1
    )
    # the split order is fixed: the result is the same bits every launch
    assert torch.equal(first, second)


# All but 144 SMs reserved: 8 persistent CTAs on a 152-SM GB300, 4 on a
# 148-SM B200.
_gemm_few_ctas = helion.kernel(
    _gemm.fn, static_shapes=True, persistent_reserved_sms=144
)


@onlyBackends(["cute"])
@skipIfNotCUDA()
def test_persistent_split_with_many_units_per_cta() -> None:
    """512x128x16384 on 128x128 tiles in 16 splits: 64 units over 8 (or 4)
    persistent CTAs. Unit u is (tile u % 4, split u // 4), and a CTA walks
    u, u + grid, ...: every CTA runs eight (or sixteen) splits of one tile
    in a row. With 8 CTAs (GB300) two CTAs share each tile, so the reducer
    (split 15) waits on producers of both; with 4 (B200) one CTA runs all of
    a tile's splits, its producers before its reducer. A reducer waits only
    on units dealt before it, so the launch finishes, matches the
    reference, and gives the same bits every time."""
    a, b = _operands(512, 128, 16384, a_mn_major=False)
    bound = _gemm_few_ctas.bind((a, b))
    config = _config(128, 128, 16)
    assert "reserved_sms=144" in bound.to_code(config)
    fn = bound.compile_config(config)
    first = fn(a, b)
    second = fn(a, b)
    torch.testing.assert_close(
        first.float(), a.float() @ b.float(), rtol=1e-2, atol=1e-1
    )
    assert torch.equal(first, second)


@onlyBackends(["cute"])
@skipIfNotCUDA()
def test_persistent_split_replays_in_a_cuda_graph() -> None:
    a, b = _operands(1024, 768, 8192, a_mn_major=False)
    bound = _gemm.bind((a, b))
    fn = bound.compile_config(_config(128, 128, 3))
    expected = fn(a, b)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn(a, b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(a, b)
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        # (the capture took the workspace's one-time zeroing along, so the
        # eager launches above are what pin the reducers' counter reset)
        assert torch.equal(out, expected)


@onlyBackends(["cute"])
@skipIfNotCUDA()
def test_persistent_split_keeps_the_fp32_output_epilogue() -> None:
    a, b = _operands(2304, 768, 8192, a_mn_major=True)
    bound = _gemm_fp32_out.bind((a, b))
    fn = bound.compile_config(_config(256, 128, 2, pair=True))
    out = fn(a, b)
    assert out.dtype == torch.float32
    # the reducer runs the unsplit kernel's epilogue on the summed
    # accumulator: the same values as the unsplit config, up to the K order
    unsplit = bound.compile_config(_config(256, 128, 1, pair=True))(a, b)
    torch.testing.assert_close(out, unsplit, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-2, atol=1e-1)


@helion.kernel(static_shapes=True)
def _linear_backward(
    x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    t, ki = x.size()
    no = w.size(0)
    dx = torch.empty([t, ki], dtype=x.dtype, device=x.device)
    dw = torch.empty([no, ki], dtype=x.dtype, device=x.device)
    for tile_t, tile_k in hl.tile([t, ki]):
        acc = hl.zeros([tile_t, tile_k], dtype=torch.float32)
        for tile_n in hl.tile(no):
            acc = torch.addmm(acc, dy[tile_t, tile_n], w[tile_n, tile_k])
        dx[tile_t, tile_k] = acc.to(x.dtype)
    for tile_o, tile_i in hl.tile([no, ki]):
        acc = hl.zeros([tile_o, tile_i], dtype=torch.float32)
        for tile_r in hl.tile(t):
            acc = torch.addmm(acc, dy[tile_r, tile_o].T, x[tile_r, tile_i])
        dw[tile_o, tile_i] = acc.to(x.dtype)
    return dx, dw


def _merged_config(pid_type: str, split: int) -> helion.Config:
    """dX and dW merged on 128x256 pairs, dW split ``split`` ways."""
    return helion.Config(
        block_sizes=[128, 256, 64] * 2,
        pid_type="flat",
        tcgen05_merge_roots=True,
        tcgen05_region_pid_types=[pid_type] * 2,
        tcgen05_region_ab_stages=[6, 6],
        tcgen05_region_split_k=[1, split],
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_persistence_model="non_persistent",
        indexing=["tensor_descriptor"] * 6,
    )


# Why each case: the static schedulers and the CLC schedule deal the merged
# units their own way (round-robin, or as pairs free up); two splits add one
# slab to the reducer's own values, three add two in split order.  The
# 8192-token shape (dgrad_wgrad 6) deals 320 units over the pairs, several
# a pair; the 2048-token one 56 (32 dX + 8 dW * 3), one wave.
@onlyBackends(["cute"])
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "t,pid_type,split",
    [
        (8192, "persistent_blocked", 2),
        (8192, "persistent_clc", 2),
        (2048, "persistent_blocked", 3),
    ],
    ids=["static-s2", "clc-s2", "one-wave-s3"],
)
def test_merged_split_root_matches_the_reference(
    t: int, pid_type: str, split: int
) -> None:
    torch.manual_seed(0)
    no, ki = (1024, 1024) if t == 8192 else (512, 512)
    x = torch.randn(t, ki, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(no, ki, device=DEVICE) / no**0.5).to(torch.bfloat16)
    dy = (torch.randn(t, no, device=DEVICE) / t**0.5).to(torch.bfloat16)
    bound = _linear_backward.bind((x, w, dy))
    config = _merged_config(pid_type, split)
    code = bound.to_code(config)
    assert "tcgen05_split_k_idx = virtual_pid // cutlass.Int32(" in code
    fn = bound.compile_config(config)
    dx, dw = fn(x, w, dy)
    dx2, dw2 = fn(x, w, dy)
    torch.testing.assert_close(dx.float(), dy.float() @ w.float(), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(
        dw.float(), dy.float().T @ x.float(), rtol=1e-2, atol=5e-2
    )
    # the reducer adds the splits in split order: the same bits every launch
    assert torch.equal(dx, dx2)
    assert torch.equal(dw, dw2)


@onlyBackends(["cute"])
@skipIfNotCUDA()
def test_separate_clc_split_root_matches_the_reference() -> None:
    """Separate per-root CLC launches with root 1 split 2 ways read the unit's
    split from mailbox slot 2 rather than the merged unit decode."""
    torch.manual_seed(0)
    t, no, ki = 8192, 1024, 1024
    x = torch.randn(t, ki, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(no, ki, device=DEVICE) / no**0.5).to(torch.bfloat16)
    dy = (torch.randn(t, no, device=DEVICE) / t**0.5).to(torch.bfloat16)
    bound = _linear_backward.bind((x, w, dy))
    config = helion.Config.from_dict(
        {
            **_merged_config("persistent_clc", 2).config,
            "tcgen05_merge_roots": False,
        }
    )
    code = bound.to_code(config)
    assert "tcgen05_role_local_0_mailbox[2]" in code
    fn = bound.compile_config(config)
    dx, dw = fn(x, w, dy)
    dx2, dw2 = fn(x, w, dy)
    torch.testing.assert_close(dx.float(), dy.float() @ w.float(), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(
        dw.float(), dy.float().T @ x.float(), rtol=1e-2, atol=5e-2
    )
    assert torch.equal(dx, dx2)
    assert torch.equal(dw, dw2)


def _unpublished(render: Callable[..., str]) -> Callable[..., str]:
    """``render_split_k_exchange_persistent`` with the producers' barrier
    dropped and warps 1-3 of each producer delayed before their slab stores:
    thread 0 then releases the counter before the slab is complete, and the
    reducer reads stale parts (a negative control of the publication)."""

    def unpublished(**kwargs: str | int) -> str:
        src = render(**kwargs)
        tidx = str(kwargs["epi_tidx"])
        barrier = "    tcgen05_sk_bar.arrive_and_wait()\n"
        loop = "    for _tcgen05_sk_sub in cutlass.range("
        assert src.count(barrier) == 2 and src.count(loop) == 1
        delay = (
            f"    if {tidx} >= cutlass.Int32(32):\n"
            "        tcgen05_sk_t0 = cute.arch.clock64()\n"
            "        while cute.arch.clock64() - tcgen05_sk_t0 < "
            "cutlass.Int64(200000):\n"
            "            pass\n"
        )
        src = src.replace(loop, delay + loop, 1)
        return src.replace(barrier, "", 1)

    return unpublished


@onlyBackends(["cute"])
@skipIfNotCUDA()
def test_unpublished_slabs_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """The negative control of the exchange's publication: with the barrier
    ahead of the producers' release dropped (and the race window held open),
    the reducer sums stale slabs, which the reference check catches; the
    exchange as rendered never does, on the same inputs."""
    m, n, k = 1024, 768, 8192
    inputs = [_operands(m, n, k, a_mn_major=False)]
    torch.manual_seed(1)
    inputs.append(
        (
            torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16),
            (torch.randn(k, n, device=DEVICE) / k**0.5).to(torch.bfloat16),
        )
    )
    references = [a.float() @ b.float() for a, b in inputs]

    def wrong_launches(kernel: Kernel[torch.Tensor]) -> int:
        fn = kernel.bind(inputs[0]).compile_config(_config(128, 128, 2))
        wrong = 0
        # alternating inputs: a stale slab holds the other inputs' partials
        for i in range(8):
            (a, b), ref = inputs[i % 2], references[i % 2]
            out = fn(a, b).float()
            wrong += int(not torch.allclose(out, ref, rtol=1e-2, atol=1e-1))
        return wrong

    assert wrong_launches(helion.kernel(_gemm.fn, static_shapes=True)) == 0
    monkeypatch.setattr(
        cute_mma,
        "render_split_k_exchange_persistent",
        _unpublished(cute_mma.render_split_k_exchange_persistent),
    )
    assert wrong_launches(helion.kernel(_gemm.fn, static_shapes=True)) > 0
