"""Native multi-SIMD regression for strict visible Metal max replay."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal import metal_jit
from helion._testing import skipUnlessBackends
from helion._testing.metal import explicit_row_max
from helion._testing.metal import render_msl

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]


@pytest.mark.parametrize(
    "width,ragged", [(128, False), (256, False), (128, True), (256, True)]
)
def test_visible_max_replay_preserves_original_multi_simd_result(
    width: int, ragged: bool
) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("requires a Metal GPU")
    if not hasattr(torch._C, "_mps_host_alias_storage"):
        pytest.skip("this PyTorch cannot prove disjoint MPS allocator-owned buffers")

    cols = 2 * width - (7 if ragged else 0)
    backing = torch.full(
        (6, 2 * width), float("nan"), dtype=torch.float32, device=torch.device("cpu")
    )
    rows = backing[:, :cols]
    rows[0, :width].fill_(-0.0)
    rows[0, width:].fill_(0.0)
    rows[1, :width].fill_(0.0)
    rows[1, width:].fill_(-0.0)
    rows[2].fill_(-1.0)
    rows[2, -1] = float("nan")  # A valid NaN in the later tile.
    rows[3] = torch.linspace(-4, -2, cols, device=torch.device("cpu"))
    rows[4].fill_(-float("inf"))
    rows[5].fill_(-1.0)
    rows[5, -1] = 3.0
    cpu_out = torch.empty(len(rows), dtype=rows.dtype, device=torch.device("cpu"))
    gpu_rows = backing.to("mps")[:, :cols]
    reference = torch.empty(len(rows), dtype=rows.dtype, device=torch.device("mps"))
    actual = torch.empty_like(reference)
    config = helion.Config(
        block_sizes=[1, width], num_threads=[1, width], num_warps=width // 32
    )
    # Run the launch capture with actual buffers so it must prove external
    # disjointness. Disable only the new replay for the reference schedule.
    with patch.object(metal_jit, "_can_replay_visible_max", return_value=False):
        original = render_msl(
            explicit_row_max, (rows, cpu_out), config, run_args=(gpu_rows, reference)
        )
    replayed = render_msl(
        explicit_row_max, (rows, cpu_out), config, run_args=(gpu_rows, actual)
    )
    for source in (original, replayed):
        assert f"required_threads_per_threadgroup({width}, 1, 1)" in source
    assert "metal::isnan(acc)" not in original
    assert "metal::isnan(acc)" in replayed
    assert original.count("helion_red::group_max(") == 1
    assert replayed.count("helion_red::group_max(") == 2

    # Distinct shader libraries avoid either arm reusing a cached plan.
    original_lib = torch.mps.compile_shader(original)  # type: ignore[attr-defined]
    replayed_lib = torch.mps.compile_shader(replayed)  # type: ignore[attr-defined]
    dims = {"threads": (width * len(rows), 1, 1), "group_size": (width, 1, 1)}
    original_lib._helion_explicit_row_max(gpu_rows, reference, **dims)
    replayed_lib._helion_explicit_row_max(gpu_rows, actual, **dims)
    torch.mps.synchronize()
    want, got = reference.cpu(), actual.cpu()
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
    assert torch.all(got[:2] == 0)
    assert torch.equal(torch.signbit(got[:2]), torch.signbit(want[:2]))
    assert torch.isnan(want[2]) and torch.isnan(got[2])
    assert got[3].item() == -2.0
    assert got[4].item() == -float("inf")
    assert got[5].item() == 3.0
