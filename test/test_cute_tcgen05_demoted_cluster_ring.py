"""CPU checks of the rings of a tcgen05 tile whose cluster codegen demotes.

An explicit config may name ``tcgen05_cluster_m=2`` on a tile that
``cute_mma`` renders as one CTA (a tile under 128 rows, or a cluster that M
holds too few tiles for).  The config layer prices the A/B ring for the
cluster the config names, half the operand bytes a stage; the one CTA that
renders holds the whole operand tile.  Rings past a CTA's shared memory used
to reach ptxas ("uses too much shared data"); codegen declines them by name.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import promoted_bias_mm_into
from helion._testing.cute_dense_tcgen05 import scale_bias_mm_into
from helion._testing.cute_radix_store import head_split_args
from helion._testing.cute_radix_store import head_split_mm
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _config(block_sizes: list[int], ab_stages: int, c_stages: int = 2) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes,
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=ab_stages,
        tcgen05_c_stages=c_stages,
        tcgen05_acc_stages=2,
    )


@pytest.mark.parametrize(
    ("shape", "block_sizes", "c_stages", "renders", "declined"),
    [
        # 40 KiB a stage as one CTA (20 KiB as the pair the config names):
        # five stages are 204 800 B of the 232 448 B a GB300 CTA has; six,
        # which strict normalization admits up to nine of, are 245 760 B.
        ((1024, 1024, 1024), [64, 256, 64], 2, 5, (6, 9)),
        # 20 KiB a stage: eleven are 225 280 B, which fit by themselves and
        # not beside the two 8 KiB (64, 64) C stages of the TMA store.
        ((1024, 1024, 1024), [64, 256, 32], 2, 10, (11, 12)),
        # 24 KiB a stage and a (64, 32) C subtile, 4 KiB a stage: nine AB
        # stages and two C stages are 229 376 B and render; ten are over.
        ((1024, 1024, 1024), [64, 128, 64], 2, 9, (10,)),
        # One 128-row tile over M: the cluster is demoted for want of a
        # second.  24 KiB a stage and a (128, 64) C subtile, 16 KiB a
        # stage: eight AB stages fit beside two C stages (229 376 B) and
        # not beside four (262 144 B).
        ((128, 1024, 1024), [128, 256, 32], 2, 8, ()),
        ((128, 1024, 1024), [128, 256, 32], 4, 2, (8,)),
        # A K tail (1000 = 15 x 64 + 40) keeps the tile off the TMA
        # pipeline; its A/B layouts are allocated at the configured depth
        # all the same.  48 KiB a stage: four are 196 608 B, five 245 760 B.
        ((128, 256, 1000), [128, 256, 64], 2, 4, (5,)),
    ],
    ids=[
        "ab_ring",
        "c_ring_64x64",
        "c_ring_64x32",
        "m_tiles",
        "m_tiles_c_ring",
        "k_tail_off_tma",
    ],
)
def test_rings_the_one_cta_cannot_hold_are_declined_by_name(
    shape: tuple[int, int, int],
    block_sizes: list[int],
    c_stages: int,
    renders: int,
    declined: tuple[int, ...],
) -> None:
    tile = "x".join(str(size) for size in block_sizes)
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(*shape, rhs_k_major=False))
        source = bound.to_code(_config(block_sizes, renders, c_stages))
        assert (
            f"make_smem_layout_a(tiled_mma, ({', '.join(map(str, block_sizes))}), "
            f"cutlass.BFloat16, {renders})"
        ) in source
        for ab_stages in declined:
            with pytest.raises(
                helion.exc.InvalidConfig,
                match=rf"tcgen05_ab_stages={ab_stages} does not fit: the {tile} "
                "tile renders as one CTA",
            ):
                bound.to_code(_config(block_sizes, ab_stages, c_stages))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_output_mm_into(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, out2: torch.Tensor
) -> None:
    """The accumulator stored twice, each store in its output's dtype."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc.to(out.dtype)
        out2[rows, cols] = (acc * 2).to(out2.dtype)


def test_every_output_store_has_its_c_ring() -> None:
    with gb300_target(), forbid_cuda_work():
        # Two BF16 outputs, two rings of two 8 KiB stages beside the 20 KiB
        # AB stages of the 64x256x32 tile: nine AB stages are 217 088 B, ten
        # 237 568 B.
        a, b, out = bf16_mm_args(1024, 1024, 1024, rhs_k_major=False)
        bound = _two_output_mm_into._bind_isolated((a, b, out, torch.empty_like(out)))
        source = bound.to_code(_config([64, 256, 32], 9))
        assert "cutlass.BFloat16, 9)" in source
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(_config([64, 256, 32], 10))
        # An FP32 and a BF16 output share the (128, 32) subtile of the FP32
        # width and stage it each in its own type, 32 KiB and 16 KiB for two
        # stages: seven 24 KiB AB stages are 221 184 B with them, eight
        # 245 760 B.
        a, b, out = bf16_mm_args(128, 1024, 1024, rhs_k_major=False)
        bound = _two_output_mm_into._bind_isolated(
            (a, b, torch.empty((128, 1024), dtype=torch.float32), out)
        )
        source = bound.to_code(_config([128, 256, 32], 7))
        assert "cutlass.BFloat16, 7)" in source
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(_config([128, 256, 32], 8))


def test_the_c_ring_is_priced_at_the_subtile_the_store_takes() -> None:
    # One 128-row tile over M, eight 24 KiB AB stages and four C stages.
    # CuTe's rule gives the 128x256 tile (128, 64) subtiles, 16 KiB a stage:
    # 262 144 B, declined.  A store that takes (128, 32) subtiles stages
    # half of that, 229 376 B, and renders.
    def config(ab_stages: int = 8, **changes: object) -> helion.Config:
        return helion.Config(**_config([128, 256, 32], ab_stages, 4).config, **changes)

    narrow = "tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(32))"
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(128, 1024, 1024, rhs_k_major=False)
        # CuTe's subtile for a plain kernel
        bound = plain_mm_into._bind_isolated((a, b, out))
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(config())
        # a row bias loaded before the accumulator wait (the promoted row
        # vector's subtile), against one loaded after it (CuTe's)
        bias = torch.empty(1024, dtype=torch.bfloat16)
        bound = promoted_bias_mm_into._bind_isolated((a, b, bias, out))
        assert narrow in bound.to_code(
            config(tcgen05_aux_load_placement="pre_acc_wait")
        )
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(config(tcgen05_aux_load_placement="post_acc_wait"))
        # the A/B ring alone is judged whatever the store takes
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(config(10, tcgen05_aux_load_placement="pre_acc_wait"))
        # a radix store's (64, 32) subtile on the 64x256x32 tile: ten 20 KiB
        # AB stages beside four 4 KiB C stages are 221 184 B
        bound = head_split_mm._bind_isolated(head_split_args(batch=2, heads=16, k=1024))
        source = bound.to_code(_config([64, 256, 32], 10, 4))
        assert (
            "tcgen05_epi_tile = (cute.make_layout(64), cute.make_layout(32))" in source
        )
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(_config([64, 256, 32], 11, 4))


def test_the_rows_a_store_stages_are_held_against_what_the_rings_leave() -> None:
    # One 128-row tile over M: eight 24 KiB AB stages and two 16 KiB C stages
    # leave 3 072 B of a GB300 CTA's 232 448 B.  An FP32 bias loaded before
    # the accumulator wait is staged once for each of the four epilogue
    # warps, 4 x 256 x 4 = 4 096 B (ptxas: 0x390a4 bytes, 0x38c00 max).
    def config(ab_stages: int) -> helion.Config:
        return helion.Config(
            **_config([128, 256, 32], ab_stages).config,
            tcgen05_aux_load_placement="pre_acc_wait",
        )

    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(128, 1024, 1024, rhs_k_major=False)
        bias = torch.empty(1024, dtype=torch.float32)
        bound = promoted_bias_mm_into._bind_isolated((a, b, bias, out))
        with pytest.raises(
            helion.exc.InvalidConfig,
            match="row vectors staged for .* take 4096 bytes .* leave 3072",
        ):
            bound.to_code(config(8))
        # one AB stage fewer leaves 27 648 B
        stage = "cute.make_layout((4, 256), stride=(256, 1))"
        assert stage in bound.to_code(config(7))
        # a BF16 bias is staged once, promoted: 256 x 4 = 1 024 B
        bias = torch.empty(1024, dtype=torch.bfloat16)
        bound = promoted_bias_mm_into._bind_isolated((a, b, bias, out))
        assert "cute.make_layout((256,), stride=(1,))" in bound.to_code(config(8))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_bias_mm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    bias2: torch.Tensor,
    out: torch.Tensor,
    out2: torch.Tensor,
) -> None:
    """The accumulator stored twice, each store adding a row bias of its own."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + bias[cols]).to(out.dtype)
        out2[rows, cols] = (acc + bias2[cols]).to(out2.dtype)


def test_the_rows_of_every_store_of_an_accumulator_are_summed() -> None:
    # Six 32 KiB AB stages of the 128x128x64 tile and the two stores' C
    # rings, 16 KiB each, leave 3 072 B.  Each store stages its FP32 bias
    # for the four epilogue warps, 4 x 128 x 4 = 2 048 B: either fits alone,
    # the two do not.
    def config(ab_stages: int) -> helion.Config:
        return helion.Config(
            **_config([128, 128, 64], ab_stages).config,
            tcgen05_aux_load_placement="pre_acc_wait",
        )

    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(128, 1024, 1024, rhs_k_major=False)
        bias = torch.empty(1024, dtype=torch.float32)
        bound = _two_bias_mm_into._bind_isolated(
            (a, b, bias, torch.empty_like(bias), out, torch.empty_like(out))
        )
        with pytest.raises(
            helion.exc.InvalidConfig,
            match="row vectors staged for .* take 4096 bytes .* leave 3072",
        ):
            bound.to_code(config(6))
        source = bound.to_code(config(5))
        assert source.count("cute.make_layout((4, 128), stride=(128, 1))") == 2


def test_a_store_body_that_stages_no_row_is_not_charged_for_one() -> None:
    # The diagnostic store mode emits neither the C ring nor the row stages:
    # seven 32 KiB AB stages of the 128x128x64 tile leave 3 072 B, which the
    # two FP32 rows of a scale and a bias (4 096 B) would not fit beside.
    def config(ab_stages: int, **changes: object) -> helion.Config:
        return helion.Config(
            **_config([128, 128, 64], ab_stages).config,
            tcgen05_aux_load_placement="pre_acc_wait",
            **changes,
        )

    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(128, 1024, 1024, rhs_k_major=False)
        row = torch.empty(1024, dtype=torch.float32)
        bound = scale_bias_mm_into._bind_isolated(
            (a, b, row, torch.empty_like(row), out)
        )
        source = bound.to_code(
            config(
                7,
                tcgen05_c_store_mode="skip_epilogue_store",
                tcgen05_diagnostic_invalid_output=True,
            )
        )
        assert "BFloat16, 7)" in source
        assert "cute.make_layout((4, 128), stride=(128, 1))" not in source
        # the store that runs stages both rows beside its C ring
        source = bound.to_code(config(6))
        assert source.count("cute.make_layout((4, 128), stride=(128, 1))") == 2
        with pytest.raises(helion.exc.InvalidConfig, match="tile renders as one CTA"):
            bound.to_code(config(7))


def test_a_cluster_that_renders_keeps_the_ring_it_was_priced_for() -> None:
    # The 256-row pair renders as the pair: nine stages of 20 KiB a CTA, a
    # depth one CTA of that tile could not hold (40 KiB a stage).
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(
            bf16_mm_args(1024, 1024, 1024, rhs_k_major=False)
        )
        source = bound.to_code(_config([256, 64, 64], 9))
        assert (
            "make_smem_layout_a(tiled_mma, (256, 64, 64), cutlass.BFloat16, 9)"
            in source
        )
