"""The aligned-N family (``tcgen05_tile_n``) on a merged launch of
independent GEMM roots (``tcgen05_merge_roots``): each root proves its own
dense-GEMM facts (``materialized_dense_gemm_facts``) and plan, and the
roots share one physical width, whose tiles over every root fill the waves
(``seeds._merged_aligned_n_seed``)."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import facts
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def qkv(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, w2.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w2.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w2[tile_n, tile_k].T)
        y2[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1, y2


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def qkv_bias(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, w2.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = (acc + b0[tile_n]).to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = (acc + b1[tile_n]).to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w2.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w2[tile_n, tile_k].T)
        y2[tile_m, tile_n] = (acc + b2[tile_n]).to(x.dtype)
    return y0, y1, y2


def _args(
    m: int,
    k: int,
    ns: tuple[int, ...],
    *,
    bias: bool,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, ...]:
    """x [m, k] and nn.Linear weights [n, k] (with their bias rows): random
    on a device, empty (enough to bind) on the CPU."""
    make = (
        (lambda *shape: torch.empty(shape, dtype=torch.bfloat16))
        if device is None
        else (
            lambda *shape: (
                torch.randn(shape, dtype=torch.bfloat16, device=device)
                / (k**0.5 if len(shape) == 2 and shape[1] == k else 1.0)
            )
        )
    )
    args = [make(m, k)]
    for n in ns:
        args.append(make(n, k))
        if bias:
            args.append(make(n))
    return tuple(args)


def _bind(
    m: int, k: int, ns: tuple[int, ...], *, bias: bool = False
) -> helion.runtime.kernel.BoundKernel:
    with gb300_target(), forbid_cuda_work():
        return (qkv_bias if bias else qkv)._bind_isolated(_args(m, k, ns, bias=bias))


def _aligned_seeds(bound: helion.runtime.kernel.BoundKernel) -> list[dict[str, object]]:
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_tile_n")
    ]


# gpt-oss-20b's q/k/v projections (GQA with bias): 1000 tokens, K = 2880.
_GPT_OSS = (1000, 2880, (4096, 512, 512))


def test_each_root_proves_its_own_dense_facts() -> None:
    bound = _bind(*_GPT_OSS, bias=True)
    state = bound.config_spec._cute_tcgen05_config
    assert state.dense_gemm_facts is None
    roots = state.materialized_dense_gemm_facts
    assert [dense.shape for dense in roots] == [
        (1000, 4096, 2880),
        (1000, 512, 2880),
        (1000, 512, 2880),
    ]
    assert all(dense.rhs_k_major and dense.additive_aux for dense in roots)
    assert [dense.block_ids for dense in roots] == list(
        state.materialized_matmul_block_ids
    )


@pytest.mark.parametrize("bias", (False, True))
def test_the_merged_launch_is_seeded_at_the_width_that_fills_the_waves(
    bias: bool,
) -> None:
    # 148 tiles of 256x144 over the three roots (4 x 29 + 4 x 4 + 4 x 4),
    # 1.95 waves of GB300's 76 pairs, against 80 tiles of 256x256 (1.05).
    bound = _bind(*_GPT_OSS, bias=bias)
    (seed,) = _aligned_seeds(bound)
    assert seed["tcgen05_tile_n"] == 144
    assert seed["tcgen05_merge_roots"] is True
    assert seed["block_sizes"] == [256, 256, 64] * 3
    state = bound.config_spec._cute_tcgen05_config
    plans = facts.merged_aligned_n_plans(state, seed)
    assert plans is not None
    assert (
        seed["tcgen05_region_ab_stages"]
        == [min(plan.max_ab_stages for plan in plans)] * 3
    )
    if bias:
        # (the bias rows load after the accumulator wait, as the family pins)
        assert seed["tcgen05_aux_load_placement"] == "post_acc_wait"
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(helion.Config(**seed))
    # one scheduler over every root's tiles: 148 units of 2-CTA clusters
    assert "PersistentTileSchedulerParams((296, 1, 1), (2, 1, 1))" in code
    # the roots run one code, which counts from the first tile of each one,
    # but for the epilogues with a bias row of their own
    for start in (116, 132):
        assert f"virtual_pid = tcgen05_merged_tile - cutlass.Int32({start})" in code
        assert f"if tcgen05_merged_tile >= cutlass.Int32({start}):" in code


def test_a_launch_the_power_of_two_tile_fills_keeps_it() -> None:
    # Qwen2.5-7B's q/k/v at 4096 tokens: 288 tiles of 256x256 (3.8 waves)
    # beat every aligned width's (the best, 224: 352 tiles, 4.6 waves).
    assert not _aligned_seeds(_bind(4096, 3584, (3584, 512, 512)))


def test_the_normalizer_keeps_the_family_on_the_merged_launch() -> None:
    bound = _bind(*_GPT_OSS)
    spec = bound.config_spec
    (seed,) = _aligned_seeds(bound)
    with gb300_target():
        kept = dict(seed)
        spec.normalize(kept)
        assert kept["tcgen05_tile_n"] == 144
        separate = dict(seed) | {"tcgen05_merge_roots": False}
        with pytest.raises(helion.exc.InvalidConfig, match="merged launch"):
            spec.normalize(dict(separate))
        spec.normalize(separate, _fix_invalid=True)
        assert separate.get("tcgen05_tile_n", 0) == 0
        # a carrier that is not the width's: no root proves its plan
        narrow = dict(seed) | {"block_sizes": [256, 128, 64] * 3}
        with pytest.raises(helion.exc.InvalidConfig, match="aligned-N plan"):
            spec.normalize(dict(narrow))
        # the fix pass puts every root on the family's tile
        spec.normalize(narrow, _fix_invalid=True)
        assert narrow["tcgen05_tile_n"] == 144
        assert narrow["block_sizes"] == [256, 256, 64] * 3


@pytest.mark.parametrize(
    ("shape", "width"),
    [
        # 4096 ends in a partial 144-column tile, 576 in a whole one
        ((1000, 2880, (4096, 576, 576)), 144),
        # 3584 ends in a whole 224-column tile, 512 in a partial one
        ((4096, 3584, (3584, 512, 512)), 224),
    ],
)
def test_roots_that_end_their_n_axes_apart_keep_the_power_of_two_tile(
    shape: tuple[int, int, tuple[int, ...]], width: int
) -> None:
    # One merged kernel renders every root, so the roots' last N tiles must be
    # all partial or all whole on the width: the search does not sample it,
    # the normalizer refuses it, and its repair is a fixed point.
    bound = _bind(*shape)
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    assert width not in facts.region_aligned_n_widths(state)
    seed = next(
        dict(seed.config)
        for seed in spec.compiler_seed_configs
        if seed.config.get("tcgen05_merge_roots")
    )
    config = facts.merged_aligned_n_config(state, seed, width)
    with gb300_target():
        with pytest.raises(helion.exc.InvalidConfig, match="partial tile of the width"):
            spec.normalize(dict(config))
        spec.normalize(config, _fix_invalid=True)
        assert config.get("tcgen05_tile_n", 0) == 0
        spec.normalize(dict(config))


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def batched_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m, k = x.size()
    y0 = torch.empty([b, m, w0.size(2)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([b, m, w1.size(2)], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, w0.size(2)]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, x[tile_b, tile_m, tile_k], w0[tile_b, tile_k, tile_n]
            )
        y0[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    for tile_b, tile_m, tile_n in hl.tile([b, m, w1.size(2)]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, x[tile_b, tile_m, tile_k], w1[tile_b, tile_k, tile_n]
            )
        y1[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


def test_a_batched_root_keeps_its_grid_order_on_the_family() -> None:
    # 16 batches of 256 x 128 into 288 and 576: whole 96-column tiles. The
    # family pins each root's grid to its identity order, a batched root's
    # three axes included.
    with gb300_target(), forbid_cuda_work():
        bound = batched_projections._bind_isolated(
            (
                torch.empty(16, 256, 128, dtype=torch.bfloat16),
                torch.empty(16, 128, 288, dtype=torch.bfloat16),
                torch.empty(16, 128, 576, dtype=torch.bfloat16),
            )
        )
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    assert [dense.batch for dense in state.materialized_dense_gemm_facts] == [16, 16]
    assert facts.region_aligned_n_widths(state) == (96,)
    seed = next(
        dict(seed.config)
        for seed in spec.compiler_seed_configs
        if seed.config.get("tcgen05_merge_roots")
    )
    config = facts.merged_aligned_n_config(
        state, seed | {"loop_orders": [[1, 0, 2], [0, 2, 1]]}, 96
    )
    assert config["loop_orders"] == [[0, 1, 2], [0, 1, 2]]
    with gb300_target():
        spec.normalize(config, _fix_invalid=True)
        assert config["tcgen05_tile_n"] == 96
        spec.normalize(dict(config))


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def qk_residual(
    x: torch.Tensor,
    w0: torch.Tensor,
    r0: torch.Tensor,
    w1: torch.Tensor,
    r1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = (acc + r0[tile_m, tile_n].to(torch.float32)).to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = (acc + r1[tile_m, tile_n].to(torch.float32)).to(x.dtype)
    return y0, y1


def test_a_repair_that_turns_the_merge_off_takes_the_width_with_it() -> None:
    # A residual (an exact-shape operand) keeps a region launch on whole
    # tiles, and 1000 rows end in a partial 256-row tile: both roots prove
    # their aligned-N plans, but the region schedule's budgets refuse them,
    # so no width is sampled and the repair that turns the merge off drops
    # the width with it, a fixed point of the strict pass.
    m, k = 1000, 2880
    with gb300_target(), forbid_cuda_work():
        bound = qk_residual._bind_isolated(
            (
                torch.empty(m, k, dtype=torch.bfloat16),
                torch.empty(4096, k, dtype=torch.bfloat16),
                torch.empty(m, 4096, dtype=torch.bfloat16),
                torch.empty(512, k, dtype=torch.bfloat16),
                torch.empty(m, 512, dtype=torch.bfloat16),
            )
        )
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    assert facts.region_aligned_n_widths(state) == ()
    config = facts.merged_aligned_n_config(
        state,
        dict(spec.compiler_seed_configs[0].config)
        | {
            "pid_type": "flat",
            "tcgen05_merge_roots": True,
            "tcgen05_region_pid_types": ["persistent_blocked"] * 2,
        },
        144,
    )
    assert facts.merged_aligned_n_plans(state, config) is not None
    with gb300_target():
        spec.normalize(config, _fix_invalid=True)
        assert config.get("tcgen05_merge_roots") is not True
        assert config.get("tcgen05_tile_n", 0) == 0
        spec.normalize(dict(config))


def test_the_two_cta_pair_runs_256_rows_and_one_cta_is_admitted() -> None:
    # The 128-row two-CTA pair prices whole carrier tiles and is refused;
    # a one-CTA merged aligned-N tile (128x96 here, within its 7-stage
    # one-CTA budget) is admitted and renders as one merged launch.
    bound = _bind(2048, 2048, (2048, 256, 256))
    spec = bound.config_spec
    (seed,) = _aligned_seeds(bound)
    with gb300_target(), forbid_cuda_work():
        with pytest.raises(helion.exc.InvalidConfig, match="aligned-N plan"):
            spec.normalize(dict(seed) | {"block_sizes": [128, 256, 64] * 3})
        one_cta = dict(seed) | {
            "block_sizes": [128, 128, 64] * 3,
            "tcgen05_tile_n": 96,
            "tcgen05_cluster_m": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_region_ab_stages": [7, 7, 7],
        }
        spec.normalize(dict(one_cta))
        assert "_helion_qkv__merged" in bound.to_triton_code(helion.Config(**one_cta))


def test_skinny_64_row_roots_seed_one_cta_aligned_n_merged_launches() -> None:
    # bf16 64x8192 into (8192, 1024, 1024): 64x80 fills 129 CTAs in one
    # wave; 64x4096 into (4096, 1024, 1024): 64x48 fills 130 CTAs in one
    # wave. Both seed merged one-CTA aligned-N launches at bk=64 and bk=128
    # and render as one merged launch.
    for m, k, ns, width, expected_ab64 in (
        (64, 8192, (8192, 1024, 1024), 80, 12),
        (64, 4096, (4096, 1024, 1024), 48, 15),
    ):
        bound = _bind(m, k, ns)
        one_cta = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_merge_roots") is True
            and seed.config.get("tcgen05_cluster_m") == 1
            and seed.config.get("tcgen05_tile_n") == width
        ]
        assert {
            (
                tuple(s.config["block_sizes"][:3]),
                s.config["tcgen05_region_ab_stages"][0],
            )
            for s in one_cta
        } == {
            ((64, 128 if width == 80 else 64, 64), expected_ab64),
            ((64, 128 if width == 80 else 64, 128), expected_ab64 // 2),
        }
        with gb300_target(), forbid_cuda_work():
            assert "_helion_qkv__merged" in bound.to_triton_code(one_cta[0])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bias", (False, True))
def test_the_merged_aligned_launch_matches_torch(bias: bool) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    m, k, ns = 500, 512, (1024, 256, 256)
    args = _args(m, k, ns, bias=bias, device=DEVICE)
    kernel = qkv_bias if bias else qkv
    bound = kernel.bind(args)
    seed = next(
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_merge_roots")
    )
    config = facts.merged_aligned_n_config(
        bound.config_spec._cute_tcgen05_config, seed, 144
    )
    bound.config_spec.normalize(config, _fix_invalid=True)
    assert config["tcgen05_tile_n"] == 144
    outs = bound.compile_config(helion.Config(**config))(*args)
    step = 2 if bias else 1
    for i, out in enumerate(outs):
        expected = args[0].float() @ args[1 + step * i].float().T
        if bias:
            expected = expected + args[2 + step * i].float()
        torch.testing.assert_close(
            out, expected.to(torch.bfloat16), atol=2e-2, rtol=2e-2
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("ns", "width"),
    # partial last N tiles (80, 48) and whole N tiles (960, 480, 480 on 48)
    [((1024, 256, 256), 80), ((1024, 256, 256), 48), ((960, 480, 480), 48)],
)
def test_merged_one_cta_aligned_n_matches_torch(
    ns: tuple[int, int, int], width: int
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    args = _args(64, 512, ns, bias=False, device=DEVICE)
    bound = qkv.bind(args)
    state = bound.config_spec._cute_tcgen05_config
    base = next(
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_merge_roots")
    )
    config = facts.merged_one_cta_aligned_n_config(
        state, base, width, block_m=64, block_k=64
    )
    bound.config_spec.normalize(config, _fix_invalid=True)
    assert config["tcgen05_tile_n"] == width
    assert config["tcgen05_cluster_m"] == 1
    outs = bound.compile_config(helion.Config(**config))(*args)
    for i, out in enumerate(outs):
        expected = (args[0].float() @ args[1 + i].float().T).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
