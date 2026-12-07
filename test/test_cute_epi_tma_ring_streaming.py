"""CPU codegen of the epilogue-issued auxiliary ring (``tcgen05_aux_load_mode=
"epi_tma"``) streaming across the epilogue's subtiles and tiles: a narrower
subtile than the one the SMEM model prices splits each priced stage (the
(128, 32) subtile of a bias row beside a residual keeps the bytes of two
(128, 64) stages in four stages), and on static, scheduler-warp, and batched
CLC persistent walks the last refills of a tile load the next tile's first
stages, which that tile then does not prefetch again. The GPU side is
``test_cute_backend``'s ``test_matmul_mma_tcgen05_epi_tma_ring_runs_across_tiles``
and ``test_cute_epi_tma_aux``'s ``test_gpu_clc_and_scheduler_warp_cross_tile_epi_tma``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bias_residual_mm_into
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_PAIR = {
    "block_sizes": [256, 256, 64],
    "tcgen05_cluster_m": 2,
    "pid_type": "persistent_blocked",
    "tcgen05_persistence_model": "static_persistent",
    "tcgen05_ab_stages": 5,
    "tcgen05_c_stages": 2,
    "tcgen05_aux_load_mode": "epi_tma",
}
_RING = (
    "make_smem_layout_epi(cutlass.BFloat16, "
    "cutlass.utils.layout.LayoutEnum.ROW_MAJOR, tcgen05_epi_tile, {})"
)
_LOOKAHEAD = "_aux_lookahead_sched = cutlass.utils.StaticPersistentTileScheduler"


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target(), forbid_cuda_work():
        yield


def _code(bound: BoundKernel, **changes: object) -> str:
    config = {
        key: value
        for key, value in bound.config_spec.default_config().config.items()
        if key not in ("tcgen05_persistence_model", "tcgen05_cta_group")
    }
    return bound.to_code(helion.Config.from_dict({**config, **_PAIR, **changes}))


def _bias_residual(m: int = 16384) -> BoundKernel:
    a = torch.randn(m, 512, dtype=torch.bfloat16)
    b = torch.randn(768, 512, dtype=torch.bfloat16).t()
    residual = torch.randn(m, 768, dtype=torch.bfloat16)
    bias = torch.randn(768, dtype=torch.bfloat16)
    return bias_residual_mm_into.bind(
        (a, b, bias, residual, torch.empty_like(residual))
    )


@pytest.mark.parametrize(
    ("aux_stages", "ab_stages", "ring_stages"), [(None, 5, 4), (3, 4, 6)]
)
def test_a_narrow_subtile_splits_the_priced_stages(
    aux_stages: int | None, ab_stages: int, ring_stages: int
) -> None:
    # the bias row beside the residual takes the (128, 32) subtile; the SMEM
    # model prices the ring at (128, 64) stages, so each splits in two (three
    # priced stages leave room for four AB stages)
    changes: dict[str, object] = {"tcgen05_ab_stages": ab_stages}
    if aux_stages is not None:
        changes["tcgen05_aux_stages"] = aux_stages
    code = _code(_bias_residual(), **changes)
    assert "tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(32))" in code
    assert _RING.format(ring_stages) in code
    assert f"PipelineTmaAsync.create(num_stages={ring_stages}," in code
    assert f"min({ring_stages}, tcgen05_subtile_count)" in code


def test_a_residual_alone_keeps_the_priced_stages() -> None:
    a = torch.randn(16384, 512, dtype=torch.bfloat16)
    b = torch.randn(768, 512, dtype=torch.bfloat16).t()
    code = _code(
        rank_two_aux.bind((a, b, torch.randn(16384, 768, dtype=torch.bfloat16)))
    )
    assert "compute_epilogue_tile_shape((256, 256)" in code
    assert "PipelineTmaAsync.create(num_stages=2," in code
    # one ring across the tiles all the same
    assert _LOOKAHEAD in code


def test_the_ring_runs_across_the_static_walks_tiles() -> None:
    code = _code(_bias_residual())
    assert _LOOKAHEAD in code
    assert "tcgen05_aux_next_issued = cutlass.Boolean(False)" in code
    # the tile prefetches only what its predecessor did not issue
    assert (
        "if tcgen05_warp_idx == cutlass.Int32(0) and (not tcgen05_aux_next_issued):"
        in code
    )
    # the last four refills load the next tile's first four stages
    assert (
        "tcgen05_aux_next_tma_gmem_part_0[None, cutlass.Int32(_tcgen05_subtile "
        "+ min(4, tcgen05_subtile_count) - tcgen05_subtile_count)]"
    ) in code
    assert "tcgen05_aux_next_issued = tcgen05_aux_next_valid" in code


def test_a_ring_deeper_than_the_tile_streams_every_refill() -> None:
    # two (128, 32) subtiles of the 128x64 per-CTA tile on a three-stage ring:
    # no refill loads the tile itself, so each loads the next tile's subtile
    # of the same index (the next tile skips its prefetch either way)
    code = _code(
        _bias_residual(),
        block_sizes=[256, 64, 64],
        tcgen05_ab_stages=4,
        tcgen05_aux_stages=3,
    )
    assert "PipelineTmaAsync.create(num_stages=3," in code
    assert "if _tcgen05_subtile + 3 < tcgen05_subtile_count:" in code
    assert (
        "tcgen05_aux_next_tma_gmem_part_0[None, cutlass.Int32(_tcgen05_subtile "
        "+ min(3, tcgen05_subtile_count) - tcgen05_subtile_count)]"
    ) in code


def test_the_partial_output_store_fills_the_ring_per_tile() -> None:
    # an aligned width's clipped last N tile runs every tile through the
    # partial-output store, whose staged rows keep the per-tile ring
    code = _code(_bias_residual(), tcgen05_tile_n=224, tcgen05_ab_stages=6)
    assert "PipelineTmaAsync.create(num_stages=2," in code
    assert _LOOKAHEAD not in code
    assert "tcgen05_aux_next" not in code


def test_scheduler_warp_streams_aux_ring_across_tiles() -> None:
    code = _code(
        _bias_residual(),
        indexing=["tensor_descriptor"] * 4,
        tcgen05_cta_group="auto",
        tcgen05_ab_stages=3,
        tcgen05_c_stages=4,
        tcgen05_aux_stages=2,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_sched_stage_count=1,
    )
    assert _LOOKAHEAD not in code
    assert "virtual_pid_aux_lookahead = " in code
    assert "tcgen05_aux_next_issued = cutlass.Boolean(False)" in code
    assert (
        "if tcgen05_warp_idx == cutlass.Int32(0) and (not tcgen05_aux_next_issued):"
        in code
    )
    assert (
        "tcgen05_aux_next_tma_gmem_part_0[None, cutlass.Int32(_tcgen05_subtile "
        "+ min(4, tcgen05_subtile_count) - tcgen05_subtile_count)]"
    ) in code
    assert "tcgen05_aux_next_issued = tcgen05_aux_next_valid" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_residual_stream(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_l, tile_m, tile_k], b[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc + r[tile_l, tile_m, tile_n].to(torch.float32)
        ).to(a.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_mask_stream(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc * scale + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        ).to(q.dtype)
    return out


def test_batched_clc_streams_rank3_and_broadcast_mask_across_tiles() -> None:
    a = torch.empty((192, 1024, 64), dtype=torch.bfloat16)
    b = torch.empty((192, 1024, 64), dtype=torch.bfloat16).transpose(1, 2)
    r3 = torch.empty((192, 1024, 1024), dtype=torch.bfloat16)
    mask = torch.empty((1024, 1024), dtype=torch.bfloat16)
    clc_overrides = {
        "block_sizes": [1, 256, 256, 64],
        "indexing": ["tensor_descriptor"] * 4,
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
        "tcgen05_sched_stage_count": 4,
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_cta_group": "auto",
        "tcgen05_ab_stages": 3,
        "tcgen05_acc_stages": 1,
        "tcgen05_c_stages": 4,
        "tcgen05_aux_load_mode": "epi_tma",
        "tcgen05_aux_stages": 4,
    }
    with gb300_target(), forbid_cuda_work():
        bk3 = _batched_residual_stream._bind_isolated((a, b, r3))
        cfg3 = dict(bk3.config_spec.default_config().config) | clc_overrides
        bk3.config_spec.normalize(cfg3, _fix_invalid=False)
        code3 = bk3.to_code(helion.Config(**cfg3))
        assert _LOOKAHEAD not in code3
        assert "virtual_pid_aux_lookahead = " in code3
        assert "tcgen05_aux_next_issued = cutlass.Boolean(False)" in code3
        assert "tcgen05_aux_next_gmem_tile_0_3d = cute.local_tile(" in code3
        assert "tile_offset_0_aux_lookahead" in code3

        bk2 = _batched_mask_stream._bind_isolated((a, b, mask, 0.125))
        cfg2 = dict(bk2.config_spec.default_config().config) | clc_overrides
        bk2.config_spec.normalize(cfg2, _fix_invalid=False)
        code2 = bk2.to_code(helion.Config(**cfg2))
        assert _LOOKAHEAD not in code2
        assert "virtual_pid_aux_lookahead = " in code2
        assert "tcgen05_aux_next_issued = cutlass.Boolean(False)" in code2
        assert "tcgen05_aux_next_gmem_tile_0 = cute.local_tile(" in code2
        assert "tile_offset_0_aux_lookahead" not in code2
