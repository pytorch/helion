"""A 16-bit GEMM operand read transposed in the kernel, as nn.Linear reads
its weight (``w[tile_n, tile_k].T``), has the dense-GEMM facts and the
split-K workspace proof of its host-transposed twin (``b[tile_k, tile_n]``
with ``b = w.T``): the same logical layout, so the same families built on
them, and their seeds.  Both proofs used to refuse an operand whose source
order differs from the logical one, which left such kernels without the
aligned-N widths that balance a wave's tail and without the workspace."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_schedule_facts import Tcgen05FullTileScheduleFacts
from helion._compiler.cute.tcgen05_schedule_facts import analyze_native_gemm
from helion._compiler.cute.tcgen05_schedule_facts import prove_full_tile_schedule_facts
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def linear_bias(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = (acc + b[tile_n]).to(x.dtype)
    return y


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def mm_bias(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = wt.size(1)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y[tile_m, tile_n] = (acc + b[tile_n]).to(x.dtype)
    return y


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def mm_lhs_transposed(xt: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    k, m = xt.size()
    n = wt.size(1)
    y = torch.empty([m, n], dtype=xt.dtype, device=xt.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, xt[tile_k, tile_m].T, wt[tile_k, tile_n])
        y[tile_m, tile_n] = acc.to(xt.dtype)
    return y


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def mm(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = wt.size(1)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


def _facts_and_seeds(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> tuple[object, Tcgen05FullTileScheduleFacts | None, list[dict[str, object]]]:
    """The bound kernel's dense facts, the full-tile proof they build on, and
    its compiler seeds."""
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        with bound.env:
            proof = prove_full_tile_schedule_facts(
                analyze_native_gemm(bound.env, bound.host_function.device_ir)
            )
        return (
            bound.config_spec._cute_tcgen05_config.dense_gemm_facts,
            proof,
            [dict(seed.config) for seed in bound.config_spec.compiler_seed_configs],
        )


def _linear_args(
    m: int, n: int, k: int, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """bf16 x [m, k], a weight [n, k] and a bias row: random on a device,
    empty (enough to bind) on the CPU."""
    if device is None:
        return (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((n, k), dtype=torch.bfloat16),
            torch.empty((n,), dtype=torch.bfloat16),
        )
    return (
        torch.randn((m, k), dtype=torch.bfloat16, device=device),
        torch.randn((n, k), dtype=torch.bfloat16, device=device) / k**0.5,
        torch.randn((n,), dtype=torch.bfloat16, device=device),
    )


def test_a_transposed_weight_has_its_host_view_s_facts_and_seeds() -> None:
    # bf16 1000x5120x2880 with a bias row, the weight [N, K] read transposed:
    # on GB300's 76 SM pairs the seeds take 256x160 pairs (4 x 32 = 128
    # tiles) and 256x144 (4 x 36 = 144 tiles, 1.89 waves; cuBLAS runs
    # nvjet's 144x128 2-CTA tile, 140 tiles) over 80 tiles (1.05 waves) of
    # 256x256.
    x, w, b = _linear_args(1000, 5120, 2880)
    dense, full_tile, seeds = _facts_and_seeds(linear_bias, (x, w, b))
    assert dense is not None and full_tile is not None
    assert (dense, full_tile, seeds) == _facts_and_seeds(mm_bias, (x, w.T, b))
    assert {seed.get("tcgen05_tile_n") for seed in seeds} >= {144, 160}


def test_a_transposed_weight_takes_the_n_edge_cluster() -> None:
    # bf16 512x832x256: whole 256-row pairs and a partial last N tile of an
    # even count (832 = 3 x 256 + 64), the N-edge 2x2 cluster's geometry.
    x, w, _ = _linear_args(512, 832, 256)
    dense, full_tile, seeds = _facts_and_seeds(linear, (x, w))
    assert dense is not None and full_tile is not None
    assert (dense, full_tile, seeds) == _facts_and_seeds(mm, (x, w.T))
    assert any(seed.get("tcgen05_cluster_n") == 2 for seed in seeds)


def test_an_fp8_operand_read_transposed_stays_out() -> None:
    # The FP8 twin has the facts, the FP8 weight read transposed none: its
    # pipeline SMEM facts (``analyze_pipeline_smem_facts``) refuse a source
    # order, so it stays out of the schedules rather than take them without
    # the one-CTA pipeline's accounting.
    x = torch.empty((512, 256), dtype=torch.float8_e4m3fn)
    w = torch.empty((832, 256), dtype=torch.float8_e4m3fn)
    twin_dense, twin_full_tile, _ = _facts_and_seeds(mm_fp8, (x, w.T))
    assert twin_dense is not None and twin_full_tile is not None
    dense, full_tile, _ = _facts_and_seeds(linear_fp8, (x, w))
    assert dense is None and full_tile is None


def test_a_transposed_activation_has_its_host_view_s_facts_and_seeds() -> None:
    # A read transposed from its [K, M] source: an M-major A, as a
    # column-major view passed to a plain kernel is.
    xt = torch.empty((2880, 1024), dtype=torch.bfloat16)
    wt = torch.empty((2880, 5120), dtype=torch.bfloat16)
    dense, full_tile, seeds = _facts_and_seeds(mm_lhs_transposed, (xt, wt))
    assert dense is not None and full_tile is not None
    assert not full_tile.lhs_k_major
    assert (dense, full_tile, seeds) == _facts_and_seeds(mm, (xt.T, wt))


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def linear_fp8(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
        y[tile_m, tile_n] = acc.to(torch.bfloat16)
    return y


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def mm_fp8(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = wt.size(1)
    y = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], wt[tile_k, tile_n], acc=acc)
        y[tile_m, tile_n] = acc.to(torch.bfloat16)
    return y


def _workspace_seeds(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> list[dict[str, object]]:
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        return [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_split_k_workspace")
        ]


def test_a_transposed_weight_takes_the_split_k_workspace() -> None:
    # bf16 128x512x32768 (a narrow layer's weight gradient shape): the
    # split-K workspace's proof takes the weight read transposed as the
    # K-major view w.T, as for the host-transposed twin; the producer views
    # the weight's storage by those strides, 16 partitions of 2048 K:
    #     _helion_split_k_b = w.as_strided((16, 2048, 512), (2048, 1, 32768))
    x = torch.empty((128, 32768), dtype=torch.bfloat16)
    w = torch.empty((512, 32768), dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = linear._bind_isolated((x, w))
        seeds = [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_split_k_workspace")
        ]
        config = next(
            seed for seed in seeds if seed.get("cute_split_k_partitions") == 16
        )
        code = bound.to_code(helion.Config(**config))
    assert seeds == _workspace_seeds(mm, (x, w.T))
    assert "w.as_strided((16, 2048, 512), (2048, 1, 32768))" in code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_split_k_workspace_matches_torch_on_a_transposed_weight() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    x, w, _ = _linear_args(128, 512, 32768, device=DEVICE)
    bound = linear.bind((x, w))
    seed = next(
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_split_k_workspace")
        and seed.config.get("cute_split_k_partitions") == 16
    )
    out = bound.compile_config(seed)(x, w)
    expected = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_aligned_width_matches_torch_on_a_transposed_weight() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    x, w, b = _linear_args(1000, 5120, 2880, device=DEVICE)
    bound = linear_bias.bind((x, w, b))
    seed = next(
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_tile_n") == 144
    )
    out = bound.compile_config(seed)(x, w, b)
    expected = (x.float() @ w.float().T + b.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_n_edge_cluster_matches_torch_on_a_transposed_weight() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    x, w, _ = _linear_args(512, 832, 256, device=DEVICE)
    bound = linear.bind((x, w))
    seed = next(
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_cluster_n") == 2
    )
    out = bound.compile_config(seed)(x, w)
    expected = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
