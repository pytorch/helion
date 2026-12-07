"""Batched tcgen05 schedules under both ``tcgen05_batch_raster`` walks, rendered
on CPU.

``tcgen05_batch_raster=batch_slowest`` moves a batched GEMM's batch axis to
the scheduler's slowest dim (``_tcgen05_scheduler_axes``).  These tests pin
the two pieces of the persistent machinery that decode scheduler coordinates
outside the monolithic role loops: the L2-swizzle padding guard and the
scheduler-warp mailbox decode.  test_cute_batch_raster_schedules.py runs the
mailbox schedules, and the two-CTA guard schedule, on the GPU.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

# An even M-tile count and an odd N-tile count (2 x 3 output tiles at bm=256,
# 4 x 3 at bm=128), which a swizzle of 2 pads on dim 1, with enough batches
# (26 x 4 x 3 = 312 CTAs, two-CTA pairs counted as two) to exceed one wave of
# SMs: the persistent raster, whose swizzle padding the guard exists for.  One
# wave of tiles takes the one-shot scheduler, which drops the swizzle and
# needs no guard.
_ODD_N_LOOPING_SHAPE = (26, 512, 256, 768)
# 12 batches of 2 x 4 tiles: 96 CtaGroup.TWO pair tiles, 48 four-CTA clusters
# at cluster_n=2, more than a B200 co-schedules (33), so the persistent
# clusters loop.
_LOOPING_SHAPE = (12, 512, 256, 1024)

_TWO_CTA: dict[str, object] = {
    "block_sizes": [1, 256, 256, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 4,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "l2_groupings": [1],
}
_ONE_CTA: dict[str, object] = {
    **_TWO_CTA,
    "block_sizes": [1, 128, 256, 64],
    "tcgen05_cluster_m": 1,
}
_WITH_SCHEDULER: dict[str, object] = {
    "tcgen05_strategy": "role_local_with_scheduler",
    "tcgen05_warp_spec_scheduler_warps": 1,
}


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    with (
        cpu_codegen_target(),
        forbid_cuda_work(),
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
    ):
        yield


@helion.kernel(backend="cute")
def batched_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([b, m, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc,
                x[tile_b, tile_m, tile_k],
                y[tile_b, tile_k, tile_n],
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


def _render(shape: tuple[int, int, int, int], **config: object) -> str:
    b, m, k, n = shape
    args = (
        torch.empty(b, m, k, dtype=torch.float16),
        torch.empty(b, k, n, dtype=torch.float16),
    )
    batched_matmul.reset()
    return batched_matmul.bind(args).to_code(helion.Config(**config))


def _guard_lines(code: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if "tile_idx[1] <" in line]


def _virtual_pid_lines(code: str) -> set[str]:
    return {
        line.strip()
        for line in code.splitlines()
        if line.strip().startswith("virtual_pid = ")
    }


def test_padding_guard_follows_the_scheduler_dims() -> None:
    """The swizzle guard is decided by the tile count on scheduler dim 1."""
    n_tiles = "(768 + _BLOCK_SIZE_2 - 1) // _BLOCK_SIZE_2"
    for grid in (_TWO_CTA, _ONE_CTA):
        slowest = _render(
            _ODD_N_LOOPING_SHAPE,
            **grid,
            tcgen05_batch_raster="batch_slowest",
            tcgen05_l2_swizzle_size=2,
        )
        # Dim 1 carries the three N tiles, padded to four: every role loop
        # admits only the logical ones.
        assert (
            f"{n_tiles}, 26), ({grid['tcgen05_cluster_m']}, 1, 1), swizzle_size=2"
            in slowest
        )
        guards = _guard_lines(slowest)
        assert len(guards) == 3, guards
        assert all(guard.endswith(f"tile_idx[1] < {n_tiles}:") for guard in guards)
        fastest = _render(
            _ODD_N_LOOPING_SHAPE,
            **grid,
            tcgen05_batch_raster="batch_fastest",
            tcgen05_l2_swizzle_size=2,
        )
        # Dim 1 carries the M tiles, a multiple of the swizzle: no padding.
        assert "swizzle_size=2" in fastest
        assert _guard_lines(fastest) == []


def test_scheduler_mailbox_decodes_the_raster() -> None:
    """Mailbox consumers read each PID axis from the slot of its scheduler dim."""
    m_tiles = "((512 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1)"

    def slot(index: int) -> str:
        return f"tcgen05_work_tile_smem[cutlass.Int32({index})]"

    for cluster_n in (1, 2):
        # batch_slowest: dims (m slots, n, batch) for either cluster shape.
        config = {
            **_TWO_CTA,
            **_WITH_SCHEDULER,
            "tcgen05_cluster_n": cluster_n,
            "tcgen05_batch_raster": "batch_slowest",
        }
        code = _render(_LOOPING_SHAPE, **config)
        expected = (
            f"virtual_pid = {slot(2)} + ({slot(0)} >> cutlass.Int32(1)) * 12 "
            f"+ {slot(1)} * (12 * {m_tiles})"
        )
        assert _virtual_pid_lines(code) == {expected}
        config["tcgen05_batch_raster"] = "batch_fastest"
        code = _render(_LOOPING_SHAPE, **config)
        # batch_fastest: dims (batch slots, m, n), or (batch slots, n, m)
        # when cluster_n=2 pairs the N tiles on dim 1.
        m_slot, n_slot = (1, 2) if cluster_n == 1 else (2, 1)
        expected = (
            f"virtual_pid = ({slot(0)} >> cutlass.Int32(1)) + {slot(m_slot)} * 12 "
            f"+ {slot(n_slot)} * (12 * {m_tiles})"
        )
        assert _virtual_pid_lines(code) == {expected}
