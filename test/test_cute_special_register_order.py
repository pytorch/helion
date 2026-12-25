"""A kernel whose thread index ptxas loads too late, compiled for a GB300 on CPU.

The kernel of ``cute-ptxas-o3-tile-loop-miscompile`` in KNOWN_GAPS.md: with the
assembler of cutlass-dsl 4.8.1 one config faults on the device at -O3, and is
right at -O2 or with other reduction reloads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import cute_epilogue
from helion._testing import cute_offline
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_sass import skip_unless_nvdisasm_runs
import helion.language as hl
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

ASSEMBLER = "Cuda compilation tools, release 13.4, V13.4.59"


def _layer(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    seed: torch.Tensor,
    keep_out: torch.Tensor,
    normalized_out: torch.Tensor,
    out: torch.Tensor,
    complex_out: torch.Tensor,
    rstd_out: torch.Tensor,
) -> torch.Tensor:
    for tile_x in hl.tile(x.size(0)):
        rdim = hl.zeros([tile_x, 768]).size(1)
        offsets = (hl.arange(rdim) + 768 * tile_x.index.reshape([tile_x, 1])).to(
            torch.int32
        )
        keep = (
            hl.rand([], seed=seed[()], offsets=offsets.to(torch.int64) & 0xFFFFFFFF)
            > 0.1
        )
        keep_out[tile_x, :] = keep
        dropped = (
            keep.to(torch.float32) * x[tile_x, :] * 1.1111111111111112
            + residual[tile_x, :]
        )
        centered = dropped - (torch.sum(dropped, -1) / 768.0).reshape([tile_x, 1])
        rstd = torch.rsqrt(torch.sum(centered * centered, -1) / 768.0 + 1e-12)
        normalized = centered * rstd.reshape([tile_x, 1])
        normalized_out[tile_x, :] = normalized
        y = normalized * weight[:] + bias[:]
        out[tile_x, :] = y
        complex_out[tile_x, :, 0] = y
        complex_out[tile_x, :, 1] = torch.zeros_like(y)
        rstd_out[tile_x] = rstd * 0.0013020833333333333
    return out


@pytest.mark.parametrize(
    ("reloads", "level", "in_order"),
    [("register", None, False), ("register", 2, True), ("auto", None, True)],
)
def test_a_thread_index_used_ahead_of_its_load_is_refused(
    reloads: str, level: int | None, in_order: bool, tmp_path: Path
) -> None:
    skip_unless_nvdisasm_runs()
    kernel = helion.kernel(
        _layer,
        backend="cute",
        static_shapes=True,
        cute_rng_stream="word0",
        cute_ptxas_opt_level=level,
    )
    rows = torch.empty(2048, 768)
    args = (
        *(rows, rows.clone(), torch.empty(768), torch.empty(768), torch.tensor(7)),
        *(rows.bool(), rows.clone(), rows.clone()),
        *(torch.empty(2048, 768, 2), torch.empty(2048)),
    )
    with cute_epilogue.gb300_render_target():
        code = cpu_bind(kernel, args, capability=(10, 3), num_sm=152).to_code(
            helion.Config(
                block_sizes=[4],
                num_threads=[1, 64],
                reduction_loops=[1024],
                cute_vector_widths=[1, 1],
                cute_lane_unroll=2,
                cute_reduction_reloads=[reloads],
            )
        )
    source = tmp_path / "layer.py"
    source.write_text(code)
    cubins = cute_offline.offline_cubins(
        source,
        kernel.name,
        args,
        target=cute_epilogue.gb300_render_target,
        arch="sm_103a",
        num_sm=152,
    )
    if sass_check.assembler(cubins[0]) != ASSEMBLER:
        pytest.skip("another assembler schedules this kernel its own way")
    if in_order:
        assert sass_check.verify_special_register_order(cubins, "layer")
        return
    with pytest.raises(exc.CuteSassCheckFailed, match=r"ahead of S2R R\d+, SR_TID\.X"):
        sass_check.verify_special_register_order(cubins, "layer")
