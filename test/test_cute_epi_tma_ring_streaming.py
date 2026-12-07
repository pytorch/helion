"""CPU codegen of the epilogue-issued auxiliary ring (``tcgen05_aux_load_mode=
"epi_tma"``) streaming across the epilogue's subtiles and tiles: a narrower
subtile than the one the SMEM model prices splits each priced stage (the
(128, 32) subtile of a bias row beside a residual keeps the bytes of two
(128, 64) stages in four stages), and on the static persistent walk the last
refills of a tile load the next tile's first stages, which that tile then
does not prefetch again. The GPU side is ``test_cute_backend``'s
``test_matmul_mma_tcgen05_epi_tma_ring_runs_across_tiles``.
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
