"""GPU twin of ``test_cute_stage_sweep_packets.py``: kernels whose sweeps
read their slice of the row from a shared-memory stage
(``cute_reduction_reloads`` ``"smem"`` / ``"smem_prefetch"``) compute what
eager computes.  The tests need sm_90: the configs of one row a CTA launch
clusters of four CTAs, and the two-axis one stages 64 KiB in a block, where
a block's static shared memory ends at 48 KiB below sm_90 and the pass
declines.  (The two-row case, 32 KiB and no cluster, is skipped with them.)"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_sweep_kernels import layer_norm
from helion._testing.cute_sweep_kernels import rms_norm
from helion._testing.cute_sweep_kernels import staged_row_config

_ISSUE = "_cute_stage_cp_async_16(cutlass.Int32("


# One case per shape of the staged code: the plain stage, the side packets
# in registers, two-unit packets over several chunks behind the lane unroll,
# a padded last slice (anchor packets), a row loop around the sweeps, two
# rows on a second thread axis (slots by the linear thread index), and the
# copies behind the wait for the grids before.
@pytest.mark.parametrize(
    ("n", "reloads", "knobs"),
    [
        (16384, "smem", {}),
        (16384, "smem_prefetch", {}),
        (
            16384,
            "smem_prefetch",
            {"vector_width": 16, "reduction_loops": [2048], "cute_lane_unroll": 4},
        ),
        (16000, "smem_prefetch", {}),
        (16384, "smem", {"block_sizes": [2]}),
        (16384, "smem", {"block_sizes": [2], "threads": 64, "row_threads": 2}),
        (16384, "smem_prefetch", {"cute_pdl": True}),
    ],
    ids=["stage", "prefetch", "two units", "padded", "two rows", "two axes", "pdl"],
)
@skipIfNotCUDA()
@skipUnlessCuteAvailable("CuTe DSL is required")
@skipIfCudaCapabilityLessThan((9, 0))
def test_staged_rms_norm_matches_eager(n: int, reloads: str, knobs: dict) -> None:
    torch.manual_seed(0)
    x = torch.randn(512, n, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
    kernel = helion.kernel(rms_norm, backend="cute", static_shapes=True)
    bound = kernel.bind((x, weight, 1e-5))
    config = staged_row_config(bound.config_spec, reloads, **knobs)
    code = bound.to_code(config)
    assert _ISSUE in code
    assert ("_cute_stage_0_side_0 = " in code) == (reloads == "smem_prefetch")
    if "row_threads" in knobs:
        assert "block=(64, 2, 1)" in code
        assert "cutlass.Int32(cute.arch.thread_idx()[1]) * 64" in code
    out = bound.compile_config(config)(x, weight, 1e-5)
    v = x.float()
    expected = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5) * weight.float()
    torch.testing.assert_close(out, expected.to(x.dtype), rtol=2e-2, atol=2e-2)


@skipIfNotCUDA()
@skipUnlessCuteAvailable("CuTe DSL is required")
@skipIfCudaCapabilityLessThan((9, 0))
def test_staged_layer_norm_matches_eager() -> None:
    # Three sweeps (mean, variance, store) read one stage of fp32 packets.
    torch.manual_seed(0)
    x = torch.randn(512, 8192, device=DEVICE, dtype=torch.float32)
    weight = torch.randn(8192, device=DEVICE, dtype=torch.float32)
    kernel = helion.kernel(layer_norm, backend="cute", static_shapes=True)
    bound = kernel.bind((x, weight, 1e-5))
    config = staged_row_config(
        bound.config_spec,
        "smem_prefetch",
        vector_width=4,
        reduction_loops=[2048],
    )
    code = bound.to_code(config)
    assert _ISSUE in code
    assert code.count("cute.arch.load(_cute_stage_0_0 + ") == 3
    out = bound.compile_config(config)(x, weight, 1e-5)
    centered = x - x.mean(-1, keepdim=True)
    variance = centered.pow(2).mean(-1, keepdim=True)
    expected = centered * torch.rsqrt(variance + 1e-5) * weight
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
