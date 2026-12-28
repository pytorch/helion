"""The one-CTA K-split cluster: ``tcgen05_split_k=S`` with
``tcgen05_split_k_cluster`` on a one-CTA tile (``tcgen05_cluster_m=1,
tcgen05_cluster_n=1``).

The S CTAs of a ``(1, S, 1)`` cluster take one output tile's S K slices: the
scheduler counts S virtual N tiles per tile and the virtual pid collapses
them, every role reads its slice from the CTA's cluster rank, the pipelines
stay CTA-local, and the epilogue reduce-scatters the fp32 partials through
DSMEM, each CTA storing ``1 / S`` of the epilogue subtiles
(``split_k_exchange.render_split_k_cluster_exchange``).  The source checks
render on the GB300 target; the CUDA checks compare against ``torch.mm`` and
the run before.
"""

from __future__ import annotations

import functools

import pytest
import torch

import helion
from helion._compiler.cute.target_facts import resident_clusters
from helion._compiler.cute.tcgen05_constants import tcgen05_cluster_split_k
from helion._compiler.cute.tcgen05_constants import tcgen05_cluster_split_k_one_cta
from helion._compiler.cute.tcgen05_constants import (
    tcgen05_one_cta_cluster_split_k_thread_owned,
)
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import plain_mm_into_output
from helion._testing.cute_dense_tcgen05 import user_bound_mm
from helion._testing.cute_radix_store import head_split_args
from helion._testing.cute_radix_store import head_split_mm
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _config(bm: int, bn: int, split: int, **overrides: object) -> helion.Config:
    return helion.Config.from_dict(
        {
            "block_sizes": [bm, bn, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_split_k": split,
            "tcgen05_split_k_cluster": True,
            "tcgen05_ab_stages": 4,
        }
        | overrides
    )


def _decode_args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    # (a decode GEMM computed transposed: weights [M, K], activations [N, K])
    return bf16_mm_args(m, n, k, lhs_k_major=True, rhs_k_major=True)


@functools.cache
def _code(m: int, n: int, k: int, bm: int, bn: int, split: int) -> str:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(_decode_args(m, n, k))
        return bound.to_code(_config(bm, bn, split))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="full")
def _pointwise_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        value = acc + row[j].float() + col[i].float().reshape([i, 1])
        out[i, j] = torch.relu(value + residual[i, j].float()).to(out.dtype)


def test_split_k_owner_loads_each_pointwise_operand_once() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, out = _decode_args(128, 768, 3072)
        row, col = torch.empty_like(out[0]), torch.empty_like(out[:, 0])
        bound = _pointwise_mm._bind_isolated(
            (a, b, row, col, torch.empty_like(out), out)
        )
        assert any(
            seed.get("tcgen05_split_k_cluster")
            for seed in bound.config_spec.autotune_seed_configs()
        )
        with pytest.raises(InvalidConfig, match="direct auxiliary loads"):
            bound.to_code(_config(64, 64, 8, tcgen05_aux_load_placement="pre_acc_wait"))
        for request in (
            {"tcgen05_aux_fragment_hoist": True},
            {"tcgen05_aux_prefetch_subtiles": 1},
        ):
            cfg = _config(
                64, 128, 2, tcgen05_aux_load_placement="pre_acc_wait", **request
            )
            with pytest.raises(InvalidConfig, match="owned subtile"):
                bound.config_spec.normalized_config(cfg)
        direct = bound.to_code(_config(64, 64, 8))
        tma = bound.to_code(_config(64, 128, 2))
        early = bound.to_code(
            _config(64, 128, 2, tcgen05_aux_load_placement="pre_acc_wait")
        )
    assert early.count("_tcgen05_subtile = skc_mine") == 2
    assert "tcgen05_aux_rmem_full" not in early
    owned = early.index("_tcgen05_subtile = skc_mine")
    wait = early.index("tcgen05_acc_pipeline.consumer_wait(", owned)
    summed = early.index("+ skc_recv_view[", wait)
    assert owned < early.index("tcgen05_aux_loaded_", owned) < wait
    assert summed < early.index("tcgen05_chain_step")
    assert early.index("_tcgen05_subtile = skc_mine + cutlass.Int32(1)") > summed
    for code in (direct, tma):
        wait = code.index("cute.arch.mbarrier_wait(tcgen05_split_k_recv_bar, 0)")
        summed = code.index("+ skc_recv_view[", wait)
        assert (
            summed
            < code.index("tcgen05_aux_loaded_")
            < code.index("tcgen05_chain_step")
        )
    assert "_tcgen05_subtile = skc_s" in direct
    assert "_tcgen05_subtile = skc_mine + cutlass.Int32(1)" in tma


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dtype", "bn", "split", "placement"),
    [
        (torch.float16, 64, 8, "post_acc_wait"),
        (torch.bfloat16, 128, 2, "post_acc_wait"),
        (torch.bfloat16, 128, 2, "pre_acc_wait"),
        (torch.float16, 64, 4, "pre_acc_wait"),
    ],
)
def test_pointwise_split_k_uses_each_bias_once(
    dtype: torch.dtype, bn: int, split: int, placement: str
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")

    def values(*shape: int) -> torch.Tensor:
        return torch.randint(-2, 3, shape, device=DEVICE, dtype=dtype)

    m, n, k = 128, 256, 4096
    a, b = values(m, k), values(n, k).T
    row, col, residual = values(n), values(m), values(m, n)
    out = torch.full_like(residual, float("nan"))
    args = (a, b, row, col, residual, out)
    bound = _pointwise_mm.bind(args)
    bound.compile_config(_config(64, bn, split, tcgen05_aux_load_placement=placement))(
        *args
    )
    expected = torch.relu(a.float() @ b.float() + row + col[:, None] + residual)
    torch.testing.assert_close(out, expected.to(dtype), rtol=0, atol=0)


def test_cluster_owns_the_subtile_of_a_promoted_bias() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, out = _decode_args(128, 256, 4096)
        args = (a, b, torch.empty_like(out[0]), out)
        code = bias_mm_into._bind_isolated(args).to_code(
            _config(128, 64, 4, tcgen05_aux_load_placement="pre_acc_wait")
        )
    # A promoted row ordinarily selects (128, 32). Four owners divide
    # these 64 columns into four (128, 16) subtiles.
    assert (
        "tcgen05_store_epi_tile = (cute.make_layout(128), cute.make_layout(16))" in code
    )
    assert code.index("tcgen05_aux_rowvec_smem_part_0_f32") < code.index(
        "tcgen05_acc_pipeline.consumer_wait("
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cluster_prefetches_promoted_bias() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a, b, out = bf16_mm_args(128, 256, 4096, device=DEVICE)
    a.random_(-2, 3)
    b.random_(-2, 3)
    bias = torch.empty_like(out[0]).random_(-2, 3)
    args = (a, b, bias, out)
    bias_mm_into.bind(args).compile_config(
        _config(128, 64, 4, tcgen05_aux_load_placement="pre_acc_wait")
    )(*args)
    expected = (a.float() @ b.float() + bias.float()).to(out.dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_the_knob_names_the_one_cta_cluster_split() -> None:
    plain = {"tcgen05_split_k_cluster": True}
    for split in (2, 4, 8, 16):
        config = plain | {"tcgen05_split_k": split}
        assert tcgen05_cluster_split_k_one_cta(config)
        assert tcgen05_cluster_split_k(config) == split
    # without the flag, or beside a clustered tile or a non-power-of-two split,
    # the split is the flat grid's (or none)
    assert tcgen05_cluster_split_k({"tcgen05_split_k": 4}) == 1
    assert not tcgen05_cluster_split_k_one_cta(plain | {"tcgen05_split_k": 6})
    assert not tcgen05_cluster_split_k_one_cta(plain | {"tcgen05_split_k": 32})
    assert not tcgen05_cluster_split_k_one_cta(
        plain | {"tcgen05_split_k": 4, "tcgen05_cluster_m": 2}
    )


def test_thread_owned_selection_and_resident_clusters() -> None:
    # Narrow tiles with fewer 16-column subtiles than splits take the
    # thread-owned direct-store exchange automatically.
    assert tcgen05_one_cta_cluster_split_k_thread_owned(bm=64, bn=8, splits=8)
    assert tcgen05_one_cta_cluster_split_k_thread_owned(bm=128, bn=16, splits=2)
    assert tcgen05_one_cta_cluster_split_k_thread_owned(bm=64, bn=32, splits=4)
    assert tcgen05_one_cta_cluster_split_k_thread_owned(bm=64, bn=64, splits=8)
    assert tcgen05_one_cta_cluster_split_k_thread_owned(bm=128, bn=64, splits=16)
    assert tcgen05_one_cta_cluster_split_k_thread_owned(bm=64, bn=128, splits=16)
    # Tiles with a subtile partition stay on TMA store unless direct is asked.
    assert not tcgen05_one_cta_cluster_split_k_thread_owned(bm=64, bn=64, splits=4)
    assert tcgen05_one_cta_cluster_split_k_thread_owned(
        bm=64, bn=64, splits=4, direct_store=True
    )
    # 128x128 exceeds the 64-float per-thread register budget (would spill).
    assert not tcgen05_one_cta_cluster_split_k_thread_owned(bm=128, bn=128, splits=16)
    assert not tcgen05_one_cta_cluster_split_k_thread_owned(
        bm=128, bn=128, splits=4, direct_store=True
    )
    # GPC floorsweeping caps co-resident 4-, 8- and 16-CTA clusters below
    # num_sm // cluster_size.
    assert resident_clusters((10, 0), 148, 2) == 74
    assert resident_clusters((10, 0), 148, 4) == 33
    assert resident_clusters((10, 0), 148, 8) == 15
    assert resident_clusters((10, 0), 148, 16) == 7
    assert resident_clusters((10, 3), 152, 2) == 76
    assert resident_clusters((10, 3), 152, 4) == 36
    assert resident_clusters((10, 3), 152, 8) == 15
    assert resident_clusters((10, 3), 152, 16) == 7


def test_the_ctas_of_a_cluster_take_the_tile_s_k_slices() -> None:
    """MLA's decode 2112x64x7168 on 64x64 tiles in 4 splits: 33 tiles, one
    (1, 4, 1) cluster each (132 CTAs), 28 of the 112 K tiles per CTA."""
    code = _code(2112, 64, 7168, 64, 64, 4)
    assert (
        "cutlass.utils.PersistentTileSchedulerParams(((2112 + _BLOCK_SIZE_0 - 1) "
        "// _BLOCK_SIZE_0, (64 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1 * 4, 1), "
        "(1, 4, 1))"
    ) in code
    assert "(tcgen05_role_local_0_work_tile.tile_idx[1] >> cutlass.Int32(2))" in code
    # one cluster per tile, launched as (1, 4, 1) clusters
    assert (
        "_launcher(_helion_plain_mm_into, (1, 4, (2112 + _BLOCK_SIZE_0 - 1) // "
        "_BLOCK_SIZE_0 * (((64 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1 * 4 + 4 - 1) "
        "// 4) * 1)"
    ) in code
    assert "_helion_cute_cluster_shape = (1, 4, 1)" in code
    # the CTA's K slice, from its cluster rank, in both K loops
    for line in (
        (
            "tcgen05_split_k_idx = cute.arch.make_warp_uniform("
            "cute.arch.block_idx_in_cluster())"
        ),
        "tcgen05_split_k_tile_begin = tcgen05_split_k_idx * cutlass.Int32(28)",
        "tcgen05_split_k_end = tcgen05_split_k_begin + cutlass.Int32(1792)",
    ):
        assert line in code
    assert (
        code.count(
            "for tile_offset_2 in range(tcgen05_split_k_begin, tcgen05_split_k_end, "
            "cutlass.Int32(_BLOCK_SIZE_2)):"
        )
        == 2
    )
    # CTA-local pipelines: no multicast, no cluster layout in the A/B ring
    assert "cutlass.pipeline.pipeline_init_arrive(" not in code
    assert "'cluster_m': 1, 'cluster_n': 1," in code


def test_the_ctas_reduce_scatter_their_partials() -> None:
    """Each CTA stores one of the four (64, 16) subtiles: it sends the other
    three its partials of theirs and sums its own with theirs of its, in
    split order, behind the cluster barrier that publishes the receive
    barrier."""
    code = _code(2112, 64, 7168, 64, 64, 4)
    # three peers' partials of one 64x16 subtile: 64 x 16 x 3 fp32
    assert (
        "tcgen05_split_k_recv = cute.arch.alloc_smem(cutlass.Float32, 3072, "
        "alignment=128)"
    ) in code
    assert "tcgen05_epi_tile = (cute.make_layout(64), cute.make_layout(16))" in code
    order = [
        code.index("cute.arch.mbarrier_init(tcgen05_split_k_recv_bar, 1)"),
        code.index("cute.arch.mbarrier_init_fence()"),
        code.index("cute.arch.cluster_arrive_relaxed()"),
        code.index(
            "cute.arch.mbarrier_arrive_and_expect_tx(tcgen05_split_k_recv_bar, "
            "3 * 1 * skc_frag * 128 * 4)"
        ),
        code.index("cute.arch.cluster_wait()"),
        code.index("for skc_d in cutlass.range_constexpr(1, 4):"),
        code.index("_helion_skc.st_async_f32x4(skc_remote_recv + "),
        code.index("cute.arch.mbarrier_wait(tcgen05_split_k_recv_bar, 0)"),
        code.index("tcgen05_bSG_gD[None, skc_mine + cutlass.Int32(0)]"),
    ]
    assert order == sorted(order)
    # the peer is the lane; its slot for this CTA is the lane less one past it
    assert (
        "skc_q = (tcgen05_split_k_idx + cutlass.Int32(skc_d)) % cutlass.Int32(4)"
        in code
    )
    assert "skc_peer = skc_q" in code
    assert (
        "skc_slot = tcgen05_split_k_idx - (tcgen05_split_k_idx + "
        "cutlass.Int32(skc_d)) // cutlass.Int32(4)"
    ) in code
    # own partial first, then the three slots, in that order every launch
    assert (
        "skc_own[0][4 * skc_j + skc_e] + skc_recv_view[0, 0, skc_j, "
        "tcgen05_epi_tidx, skc_e] + skc_recv_view[1, 0, skc_j, tcgen05_epi_tidx, "
        "skc_e] + skc_recv_view[2, 0, skc_j, tcgen05_epi_tidx, skc_e]"
    ) in code


@pytest.mark.parametrize(
    ("bm", "bn", "split", "subtile"),
    [
        (128, 64, 2, "(cute.make_layout(128), cute.make_layout(32))"),
        (128, 64, 4, "(cute.make_layout(128), cute.make_layout(16))"),
        (128, 128, 8, "(cute.make_layout(128), cute.make_layout(16))"),
        (64, 256, 16, "(cute.make_layout(64), cute.make_layout(16))"),
    ],
)
def test_the_epilogue_subtiles_divide_among_the_splits(
    bm: int, bn: int, split: int, subtile: str
) -> None:
    # the widest validated subtile of the tile's rows whose count S divides
    code = _code(2048, max(128, bn), 8192, bm, bn, split)
    assert f"tcgen05_epi_tile = {subtile}" in code
    assert f"_helion_cute_cluster_shape = (1, {split}, 1)" in code


def _spec(m: int, n: int, k: int):
    with gb300_target(), forbid_cuda_work():
        return plain_mm_into._bind_isolated(_decode_args(m, n, k)).config_spec


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        # a clustered tile, or a non-power-of-two split
        ({"tcgen05_cluster_m": 2}, "splits a one-CTA tile"),
        ({"tcgen05_split_k": 6}, "splits a one-CTA tile"),
        # the flat grid has no cluster to reduce in
        ({"pid_type": "flat"}, "static persistent scheduler"),
        # diagnostic store suppression would drop the exchange
        (
            {
                "tcgen05_c_store_mode": "skip_epilogue_store",
                "tcgen05_diagnostic_invalid_output": True,
            },
            "TMA-store epilogue",
        ),
        # thread-owned direct store refuses skip_epilogue_store too
        (
            {
                "tcgen05_split_k": 8,
                "tcgen05_c_store_mode": "skip_epilogue_store",
                "tcgen05_diagnostic_invalid_output": True,
            },
            "non-suppressed store mode",
        ),
        # codegen picks the subtile: two 32-column subtiles hold no 4 splits
        ({"tcgen05_epi_subtile_n": 32}, "its own epilogue subtile"),
        # thread-owned path also refuses explicit subtile overrides
        (
            {"tcgen05_split_k": 8, "tcgen05_epi_subtile_n": 32},
            "its own epilogue subtile",
        ),
    ],
)
def test_the_normalizer_keeps_the_envelope(
    changes: dict[str, object], match: str
) -> None:
    spec = _spec(2048, 64, 4096)
    with gb300_target(), pytest.raises(InvalidConfig, match=match):
        spec.normalize(dict(_config(64, 64, 4).config) | changes)


def test_128x128_refuses_thread_owned_split_k_16_and_direct_store() -> None:
    """128x128 exceeds the 64-float thread-owned register budget: S=16 has
    only eight 16-column subtiles and cannot fall back to thread-owned."""
    spec = _spec(512, 128, 32768)
    with gb300_target():
        with pytest.raises(InvalidConfig, match="64 \\* 128"):
            spec.normalize(dict(_config(128, 128, 16).config))
        with pytest.raises(InvalidConfig, match="TMA-store epilogue"):
            spec.normalize(
                dict(_config(128, 128, 4).config) | {"tcgen05_c_store_mode": "direct"}
            )


def test_thread_owned_renders_direct_store_and_warp_uniform_t2r() -> None:
    """Narrow tiles (64x32 in 8 splits, 128x16 in 2 splits) emit no D
    TensorMap or C ring, keep tcgen05.ld outside the skc_owner branch so
    S >= 8 does not deadlock, and store directly with CopyR2GOp."""
    code = _code(512, 32, 16384, 64, 32, 8)
    assert "_helion_cute_cluster_shape = (1, 8, 1)" in code
    assert "'kind': 'tcgen05_d_tma'" not in code
    assert "tcgen05_sD" not in code
    assert "_helion_cute_compiled_dtypes = {2: 'cutlass.BFloat16'}" in code
    assert "CopyR2GOp()" in code
    assert (
        "tcgen05_split_k_recv = cute.arch.alloc_smem(cutlass.Float32, 1792, "
        "alignment=128)"
    ) in code
    # tcgen05.ld (cute.copy(tiled_copy_t2r, ...)) MUST precede `if skc_owner !=`
    t2r_pos = code.index("cute.copy(tcgen05_tiled_copy_t2r,")
    branch_pos = code.index("if skc_owner != tcgen05_split_k_idx:")
    wait_pos = code.index("cute.arch.mbarrier_wait(tcgen05_split_k_recv_bar, 0)")
    store_pos = code.index("cute.copy(tcgen05_simt_atom,")
    assert t2r_pos < branch_pos < wait_pos < store_pos

    code_16 = _code(6144, 16, 4096, 128, 16, 2)
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code_16
    assert "'kind': 'tcgen05_d_tma'" not in code_16
    assert "skc_owner = tcgen05_epi_tidx // cutlass.Int32(64)" in code_16


def test_narrow_seeds_respect_resident_clusters_and_cover_swapped_decode() -> None:
    # 512x128x32768 on GB300 (152 SMs): 64x64 has 16 tiles > resident(S=8)=15,
    # so it stays on 1-wave S=4 instead of spilling 1 cluster to wave 2;
    # 128x64 has 8 tiles <= 15 and upgrades to thread-owned S=8; 128x128 stays
    # on subtile-owned S=8 (not spilled S=16).
    spec_dgw = _spec(512, 128, 32768)
    with gb300_target(), forbid_cuda_work():
        seeds_dgw = [
            (s["block_sizes"], s["tcgen05_split_k"])
            for s in spec_dgw.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster")
        ]
        assert seeds_dgw == [
            ([64, 64, 64], 4),
            ([64, 128, 64], 8),
            ([128, 64, 64], 8),
            ([128, 128, 64], 8),
        ]

    # Narrow N=32 (512x32x16384): 64x32 gets S=8 (8 <= 15) and 128x32 gets
    # S=16 (4 <= 7).
    spec_32 = _spec(512, 32, 16384)
    with gb300_target(), forbid_cuda_work():
        seeds_32 = [
            (s["block_sizes"], s["tcgen05_split_k"])
            for s in spec_32.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster")
        ]
        assert seeds_32 == [
            ([64, 32, 64], 8),
            ([128, 32, 64], 16),
            ([64, 32, 128], 8),
        ]

    # Plain 16-token decode (16x1024x8192) runs swapped (swap_ab=True) and
    # gets thread-owned cluster split-K seeds storing through cute.select.
    spec_sw = _spec(16, 1024, 8192)
    with gb300_target(), forbid_cuda_work():
        assert spec_sw.tcgen05.swap_ab
        sw_seeds = [
            s for s in spec_sw.compiler_seed_configs if s.get("tcgen05_split_k_cluster")
        ]
        assert [(s["block_sizes"], s["tcgen05_split_k"]) for s in sw_seeds] == [
            ([16, 64, 64], 4),
            ([16, 128, 64], 8),
            ([16, 64, 128], 4),
        ]
        bound_sw = plain_mm_into._bind_isolated(_decode_args(16, 1024, 8192))
        code_sw = bound_sw.to_code(sw_seeds[1])
        assert "cute.select(" in code_sw
        assert "skc_owner" in code_sw
        assert "CopyR2GOp()" in code_sw

    # Swapped 32x8192x8192 has 64 tiles of 128x32 (> resident(S=4)=36) so it
    # seeds S=2 on the subtile-owned TMA store with transposed D TensorMap.
    spec_sw_tma = _spec(32, 8192, 8192)
    with gb300_target(), forbid_cuda_work():
        assert spec_sw_tma.tcgen05.swap_ab
        sw_tma_seeds = [
            s
            for s in spec_sw_tma.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster")
        ]
        assert [(s["block_sizes"], s["tcgen05_split_k"]) for s in sw_tma_seeds] == [
            ([32, 128, 64], 2)
        ]
        bound_sw_tma = plain_mm_into._bind_isolated(_decode_args(32, 8192, 8192))
        code_sw_tma = bound_sw_tma.to_code(sw_tma_seeds[0])
        assert "'d_transposed': True" in code_sw_tma
        assert (
            "tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(16))"
            in code_sw_tma
        )

    # Swapped partial-tile direct store (16x1000x4096) sees swapped MMA extents
    # (1000 >= 128, 16 >= 16) and takes the mixed full-tile-predicate path
    # rather than falling into edge-only SIMT stores.
    with gb300_target(), forbid_cuda_work():
        bound_edge = plain_mm_into._bind_isolated(_decode_args(16, 1000, 4096))
        assert bound_edge.config_spec.tcgen05.swap_ab
        code_edge = bound_edge.to_code(
            helion.Config(
                block_sizes=[16, 128, 64],
                pid_type="persistent_blocked",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_c_store_mode="direct",
                tcgen05_ab_stages=4,
            )
        )
        assert "cute.select(" in code_edge
        assert "tcgen05_full_tile =" in code_edge
        assert "CopyR2GOp()" in code_edge


def test_the_receive_buffer_shares_the_smem_with_the_ring() -> None:
    """128x128 tiles in 8 splits receive 7/8 of the tile in fp32 (56 KiB):
    five 32 KiB stages fit beside it on GB300, six do not (ptxas: 262 KB of
    the 227 KB)."""
    spec = _spec(2048, 128, 8192)
    with gb300_target():
        spec.normalize(dict(_config(128, 128, 8).config) | {"tcgen05_ab_stages": 5})
        with pytest.raises(InvalidConfig, match="receive buffer"):
            spec.normalize(dict(_config(128, 128, 8).config) | {"tcgen05_ab_stages": 6})
        # the fix pass keeps the cluster on the deepest ring that fits
        deep = dict(_config(128, 128, 8).config) | {"tcgen05_ab_stages": 6}
        spec.normalize(deep, _fix_invalid=True)
        assert deep["tcgen05_split_k_cluster"] is True
        assert deep["tcgen05_ab_stages"] == 5


def test_the_fix_pass_repairs_or_drops_the_cluster() -> None:
    spec = _spec(2048, 64, 4096)
    with gb300_target():
        # a flat pid type drops the flag (the flat split may stay)
        flat = dict(_config(64, 64, 4).config) | {"pid_type": "flat"}
        spec.normalize(flat, _fix_invalid=True)
        assert not flat.get("tcgen05_split_k_cluster")
        # no split: the flag would only duplicate the unsplit kernel
        unsplit = dict(_config(64, 64, 4).config) | {"tcgen05_split_k": 1}
        spec.normalize(unsplit, _fix_invalid=True)
        assert not unsplit.get("tcgen05_split_k_cluster")


def test_a_few_tile_decode_is_seeded_with_the_cluster_split() -> None:
    spec = _spec(2112, 64, 7168)
    with gb300_target(), forbid_cuda_work():
        seeds = [
            dict(seed.config)
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_split_k_cluster")
        ]
        # 33 tiles of 64x64 in 4 splits (132 CTAs of GB300's 152)
        assert [(s["block_sizes"], s["tcgen05_split_k"]) for s in seeds] == [
            ([64, 64, 64], 4)
        ]
        gen = ConfigGeneration(spec)
        _flat, normalized = gen.strict_config_pair(helion.Config(**seeds[0]))
        assert normalized.config["tcgen05_split_k_cluster"] is True
    # a GEMM whose tiles fill the machine is not seeded
    many = _spec(4096, 4096, 4096)
    assert not any(
        seed.get("tcgen05_split_k_cluster") for seed in many.compiler_seed_configs
    )


def test_narrow_split_k_seeds_price_deep_k_tiles() -> None:
    with gb300_target(), forbid_cuda_work():
        # 64x16x128 gets nine AB stages alongside its fp32 receive buffer.
        spec = _spec(4096, 16, 8192)
        seed = next(
            s
            for s in spec.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster") and s["block_sizes"] == [64, 16, 128]
        )
        _, config = ConfigGeneration(spec).strict_config_pair(seed)
        assert config["tcgen05_split_k"] == 2
        assert config["tcgen05_ab_stages"] == 9

        # Its 128-row sibling holds eleven 64-deep stages, more K
        # than the five 128-deep stages that fit with the same split.
        assert {
            (s["block_sizes"][-1], s["tcgen05_ab_stages"])
            for s in spec.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster") and s["block_sizes"][0] == 128
        } == {(64, 11)}

        # user_bound_mm registers K before tiling M and N. The first
        # block size must stay within that user-specified range.
        a, b, _ = _decode_args(4096, 16, 8192)
        bounded = user_bound_mm._bind_isolated((a, b, 64))
        assert {
            s["block_sizes"][0]
            for s in bounded.config_spec.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster")
        } == {64}

        # At K=1536 a two-way split has twelve 64-deep trips but
        # only six 128-deep trips, fewer than the minimum eight.
        short = _spec(4096, 16, 1536)
        depths = {
            s["block_sizes"][-1]
            for s in short.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster")
        }
        assert depths == {64}


@pytest.mark.parametrize("n", [16, 64])
def test_column_major_output_seeds_cluster_split(n: int) -> None:
    # out.T = weights @ hidden.T uses a column-major output without
    # swapping the MMA. N=16 stores directly, N=64 uses a D TensorMap.
    with gb300_target(), forbid_cuda_work():
        m, k = 4096, 8192
        a, b, _ = _decode_args(m, n, k)
        out = torch.empty((n, m), dtype=a.dtype).T
        bound = plain_mm_into._bind_isolated((a, b, out))
        spec = bound.config_spec
        assert not spec.tcgen05.swap_ab
        seed = next(
            s
            for s in spec.compiler_seed_configs
            if s.get("tcgen05_split_k_cluster") and s["block_sizes"] == [64, n, 64]
        )
        assert seed["tcgen05_split_k"] == 2
        code = bound.to_code(seed)
        assert "tcgen05_split_k_recv" in code
        assert ("CopyR2GOp()" in code) == (n == 16)
        assert ("'kind': 'tcgen05_d_tma'" in code) == (n == 64)

        # A misaligned leading stride invalidates the TensorMap, but a
        # thread-owned store needs only the two input TensorMaps.
        padded = torch.empty((n, m + 1), dtype=a.dtype)[:, :m].T
        unaligned = plain_mm_into._bind_isolated((a, b, padded))
        assert any(
            s.get("tcgen05_split_k_cluster")
            for s in unaligned.config_spec.compiler_seed_configs
        ) == (n == 16)


@pytest.mark.cuda
@pytest.mark.parametrize("n", [16, 64])
def test_column_major_cluster_split_gpu(n: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    m, k = 4096, 8192
    a, b, _ = bf16_mm_args(m, n, k, device=DEVICE)
    out = torch.full((n, m), float("nan"), dtype=a.dtype, device=DEVICE).T
    bound = plain_mm_into._bind_isolated((a, b, out))
    seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.get("tcgen05_split_k_cluster") and s["block_sizes"] == [64, n, 64]
    )
    bound.compile_config(seed)(a, b, out)
    torch.testing.assert_close(out, torch.mm(a, b), atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
# Parametrization covers distinct axes (13 cases): subtile-owned TMA-store
# splits (S=2/4/8/16, multi-wave >capacity, swapped transposed D) and
# thread-owned direct-store splits (bn=8/16/32/64/128, warp-split S=8 and
# non-portable S=16, explicit direct store, swapped transposed_output).
@pytest.mark.parametrize(
    ("shape", "lhs_k_major", "bm", "bn", "split", "stages", "c_store_mode"),
    [
        # MLA's decode on its 64x64 seed: 33 clusters of 4 (132 CTAs)
        ((2112, 64, 7168), True, 64, 64, 4, 4, "normal"),
        # a weight gradient's few tiles (M-major A): 4 clusters of 8, at the
        # deepest ring the SMEM model fits beside the 56 KiB receive buffer
        ((128, 512, 8192), False, 128, 128, 8, 5, "normal"),
        ((2048, 128, 4096), True, 128, 64, 2, 4, "normal"),
        # 64 clusters of 8 (512 CTAs): more than the machine holds at once,
        # so later clusters wait for a whole cluster's SMs (each cluster is
        # gang-scheduled, so a CTA never waits on an unstarted peer)
        ((4096, 128, 2048), True, 64, 128, 8, 4, "normal"),
        # subtile-owned S=16 on 64x256 (16 subtiles of 64x16)
        ((256, 512, 8192), True, 64, 256, 16, 4, "normal"),
        # swapped plain decode taking subtile-owned TMA store on transposed D
        ((32, 8192, 8192), True, 32, 128, 2, 4, "normal"),
        # thread-owned bn=8, warp-split S=8 (T=16 threads/owner)
        ((512, 8, 4096), True, 64, 8, 8, 4, "normal"),
        # thread-owned bn=16, bm=128, S=8
        ((1024, 16, 4096), True, 128, 16, 8, 4, "normal"),
        # thread-owned bn=32, S=8
        ((512, 32, 4096), True, 64, 32, 8, 4, "normal"),
        # thread-owned bn=64, non-portable 16-CTA cluster (T=8 threads/owner)
        ((256, 64, 8192), True, 64, 64, 16, 4, "normal"),
        # thread-owned bn=128, bm=64, S=16 with M-major A
        ((256, 128, 8192), False, 64, 128, 16, 4, "normal"),
        # explicit direct store on a tile with a subtile partition
        ((512, 64, 4096), True, 64, 64, 4, 4, "direct"),
        # swapped plain decode taking thread-owned direct store
        ((16, 1024, 4096), True, 16, 128, 8, 4, "normal"),
    ],
    ids=(
        "decode-s4",
        "wgrad-s8",
        "s2",
        "past-capacity-s8",
        "bn256-s16-subtile",
        "swapped-m32-s2-subtile",
        "bn8-s8",
        "bn16-s8",
        "bn32-s8",
        "bn64-s16",
        "bn128-s16",
        "bn64-s4-direct",
        "swapped-m16-s8",
    ),
)
def test_the_split_matches_torch_mm_with_the_same_bits(
    shape: tuple[int, int, int],
    lhs_k_major: bool,
    bm: int,
    bn: int,
    split: int,
    stages: int,
    c_store_mode: str,
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    m, n, k = shape
    a, b, out = bf16_mm_args(
        m, n, k, lhs_k_major=lhs_k_major, rhs_k_major=True, device=DEVICE
    )
    bound = plain_mm_into.bind((a, b, out))
    bound.set_config(
        _config(
            bm, bn, split, tcgen05_ab_stages=stages, tcgen05_c_store_mode=c_store_mode
        )
    )
    out.fill_(float("nan"))
    bound(a, b, out)
    first = out.clone()
    torch.testing.assert_close(first, torch.mm(a, b), atol=2e-2, rtol=2e-2)
    out.fill_(float("nan"))
    bound(a, b, out)
    # each element is summed by the same CTA in the same order every launch
    assert torch.equal(first, out)


def test_the_one_cta_cluster_exchanges_fp32_partials() -> None:
    # The 16-bit exchange (``tcgen05_split_k_exchange="output"``) is the
    # 4-CTA cluster's pairs': under split_k_reduction="output", which offers
    # it, a one-CTA cluster still refuses it and the repair drops it.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into_output._bind_isolated(_decode_args(2048, 64, 4096))
        spec = bound.config_spec
        config = dict(_config(64, 64, 4).config) | {
            "tcgen05_split_k_exchange": "output"
        }
        with pytest.raises(InvalidConfig, match="applies to"):
            spec.normalize(dict(config))
        repaired = dict(config)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired.get("tcgen05_split_k_exchange", "accumulator") == "accumulator"
        assert repaired["tcgen05_split_k_cluster"] is True


def test_a_hierarchical_destination_keeps_its_own_subtile() -> None:
    # A radix store (out[b, h, s, d] of a 2-D GEMM) picks its own epilogue
    # subtile: the cluster split, which needs its own, is refused there.
    with gb300_target(), forbid_cuda_work():
        bound = head_split_mm._bind_isolated(head_split_args(k=4096))
        with pytest.raises(InvalidConfig, match="hierarchical destination"):
            bound.config_spec.normalize(dict(_config(128, 128, 2).config))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _relu_mm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        out[tm, tn] = torch.relu(acc).to(out.dtype)
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_thread_owned_cluster_split_relu_fp32_and_dtype_guard() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a, b, out = bf16_mm_args(
        512, 32, 4096, lhs_k_major=True, rhs_k_major=True, device=DEVICE
    )
    bound_relu = _relu_mm_into.bind((a, b, out))
    bound_relu.set_config(_config(64, 32, 8, tcgen05_ab_stages=4))
    out.fill_(float("nan"))
    bound_relu(a, b, out)
    first = out.clone()
    torch.testing.assert_close(first, torch.relu(torch.mm(a, b)), atol=2e-2, rtol=2e-2)
    out.fill_(float("nan"))
    bound_relu(a, b, out)
    assert torch.equal(first, out)

    out_f32 = torch.empty((256, 128), dtype=torch.float32, device=DEVICE)
    a2, b2, _ = bf16_mm_args(
        256, 128, 8192, lhs_k_major=False, rhs_k_major=True, device=DEVICE
    )
    bound_f32 = plain_mm_into.bind((a2, b2, out_f32))
    bound_f32.set_config(_config(64, 128, 16, tcgen05_ab_stages=4))
    out_f32.fill_(float("nan"))
    bound_f32(a2, b2, out_f32)
    ref_f32 = torch.mm(a2.float(), b2.float())
    torch.testing.assert_close(out_f32, ref_f32, atol=2e-2, rtol=2e-2)

    # Direct-store thread-owned kernels omit tcgen05_d_tma but emit
    # _helion_cute_compiled_dtypes, so launching with a mismatched output dtype
    # is rejected instead of silently reinterpreting elements.
    a3, b3, out3 = bf16_mm_args(
        512, 64, 4096, lhs_k_major=True, rhs_k_major=True, device=DEVICE
    )
    compiled = plain_mm_into.bind((a3, b3, out3)).compile_config(
        _config(64, 64, 8, tcgen05_ab_stages=4)
    )
    with pytest.raises(
        (TypeError, ValueError, RuntimeError), match="bfloat16|BFloat16|dtype"
    ):
        compiled(a3, b3, torch.empty_like(out3, dtype=torch.float16))


@helion.kernel(static_shapes=True)
def _decode_fp32_cast_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    out = torch.empty([m, n], dtype=w.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tn, tk].T)
        out[tm, tn] = acc.to(w.dtype)
    return out


@pytest.mark.cuda
def test_one_cta_cluster_split_k_swapped_decode_prologue_gpu() -> None:
    """Swapped M=1 decode fp32->bf16 cast prologue runs single-launch 1-CTA
    cluster split-K with predicated narrow-N store."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires Blackwell (sm_100+) GPU")
    torch.manual_seed(0)
    x = torch.randn((1, 1024), device=DEVICE, dtype=torch.float32) * 0.25
    w = torch.randn((512, 1024), device=DEVICE, dtype=torch.bfloat16) * 0.25
    ref = x.to(torch.bfloat16) @ w.T
    bound = _decode_fp32_cast_mm.bind((x, w))
    skc = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_split_k_cluster") is True
    )
    torch.testing.assert_close(
        bound.compile_config(skc)(x, w), ref, atol=5e-2, rtol=2e-2
    )
