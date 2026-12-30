from __future__ import annotations

import pytest
import torch

from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_aux import assert_aux_read_fence_order
from helion._testing.cute_aux import aux_config as _config
from helion._testing.cute_aux import aux_inputs as _inputs
from helion._testing.cute_aux import batched_aux
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_aux import rank_two_inputs
from helion._testing.cute_aux import rank_two_multi_aux


@pytest.mark.parametrize(
    "kind,mode",
    [
        ("batched", "simt"),
        ("rank_two", "tma"),
        ("rank_two", "simt"),
        ("rank_two_multi", "tma"),
        ("rank_two_multi", "simt"),
    ],
)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_staged_aux_read_completion_codegen(
    kind: str, mode: str, dtype: torch.dtype
) -> None:
    if kind == "batched":
        kernel = batched_aux
        args = _inputs(dtype=dtype)
    else:
        multi = kind == "rank_two_multi"
        kernel = rank_two_multi_aux if multi else rank_two_aux
        args = rank_two_inputs(2 if multi else 1, m=256, dtype=dtype)
    config = _config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode=mode)
    with cpu_codegen():
        code = kernel._bind_isolated(args).to_code(config)
    count = assert_aux_read_fence_order(code, use_tma_load=mode == "tma")
    if kind == "batched" and mode == "simt":
        # Batched auxiliaries use direct GMEM loads without a reusable shared
        # ring and must not acquire this fence.
        assert count == 0
        assert "tcgen05_aux_pipeline.consumer_release" not in code
        assert "cute.arch.fence_acq_rel_cta()" not in code
    else:
        assert count > 0
        assert "tcgen05_aux_pipeline.consumer_wait" in code


@pytest.mark.parametrize("tails", (False, True))
def test_direct_aux_loads_do_not_gain_ring_fence(tails: bool) -> None:
    # One output fringe is supported by this role-local one-CTA strategy;
    # its unrelated double-edge geometry is intentionally not requested.
    args = rank_two_inputs(2, m=257 if tails else 256, n=512)
    config = _config(
        block_sizes=[128, 128, 64],
        tcgen05_aux_load_mode="simt",
        tcgen05_warp_spec_c_input_warps=0,
    )
    with cpu_codegen():
        code = rank_two_multi_aux._bind_isolated(args).to_code(config)
    assert assert_aux_read_fence_order(code) == 0
    assert "tcgen05_aux_pipeline.consumer_release" not in code
    assert "cute.arch.fence_acq_rel_cta()" not in code
    assert "tcgen05_aux_loaded_" in code


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ("tma", "simt"))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_rank_two_aux_ring_repeatability(mode: str, dtype: torch.dtype) -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("requires TCgen05 F16/BF16 support")
    for seed in range(5):
        torch.manual_seed(seed)
        args = tuple(
            torch.randn_like(value, device=DEVICE) * 0.1
            for value in rank_two_inputs(2, m=512, n=8192, dtype=dtype)
        )
        before = tuple(value.clone() for value in args)
        lhs, rhs, bias, scale = args
        expected = (lhs.double() @ rhs.double()) * scale.double() + bias.double()
        bound = rank_two_multi_aux._bind_isolated(args)
        bound.set_config(
            _config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode=mode)
        )
        first = bound(*args)
        second = bound(*args)
        assert torch.equal(second, first)
        for _ in range(3):
            assert torch.equal(bound(*args), first)
        torch.testing.assert_close(first.double(), expected, atol=0.002, rtol=0.02)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = bound(*args)
        for _ in range(3):
            captured.fill_(float("nan"))
            graph.replay()
            assert torch.equal(captured, first)
        for current, previous in zip(args, before, strict=True):
            assert torch.equal(current, previous)


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_partial_tiles_beside_a_thread_store() -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("requires TCgen05 F16/BF16 support")
    torch.manual_seed(0)
    for m, n in ((100, 301), (300, 2187)):
        lhs, rhs = (torch.randn(k, 512, device=DEVICE).half() for k in (m, n))
        rhs = (rhs / 8).mT
        bias = torch.randn(m, n, device=DEVICE).half()
        bound = rank_two_aux._bind_isolated((lhs, rhs, bias))
        bound.set_config(
            _config(
                block_sizes=[256, 256, 128],
                tcgen05_cluster_m=2,
                tcgen05_aux_load_mode="simt",
            )
        )
        expected = lhs.double() @ rhs.double() + bias.double()
        out = bound(lhs, rhs, bias).double()
        torch.testing.assert_close(out, expected, atol=0.02, rtol=0.002)
