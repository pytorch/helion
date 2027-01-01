"""The single-CTA aligned-N tile (``dense_aligned_n.one_cta_aligned_n_plan``).

A 64- or 128-row CtaGroup.ONE tile whose MMA N is a non-power-of-two
physical width behind its power-of-two carrier (``tcgen05_tile_n`` with
``tcgen05_cluster_m=1``), on the persistent one-CTA schedule.  CPU-only
pins (plans, seeds, the autotune-off default, the search's projection and
the generated source, bound on the GB300 model of 152 SMs); the runtime
numerics (sm_100 GPU) are at the end of the module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.dense_aligned_n import carrier_n
from helion._compiler.cute.dense_aligned_n import one_cta_aligned_n_defaults
from helion._compiler.cute.dense_aligned_n import one_cta_aligned_n_widths
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import seeds
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def transposed_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """helion.inductor's transposed product: out.T = b.T @ a.T into the
    column-major view of a row-major ``out``."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    out_t = out.t()
    bt = b.t()
    at = a.t()
    for rows, cols in hl.tile((n, m)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, bt[rows, inner], at[inner, cols])
        out_t[rows, cols] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def fp32_out_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``plain_mm`` storing its FP32 accumulator."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc
    return out


@pytest.fixture
def gb300() -> Iterator[None]:
    with gb300_target(), forbid_cuda_work():
        yield


def _operands(
    m: int,
    n: int,
    k: int,
    *,
    b_n_major: bool = False,
    fill: Callable[..., torch.Tensor] = torch.empty,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row-major a and a K-major b (an nn.Linear weight's ``w.T``), or an
    N-major b (a [K, N] row-major weight); a bind reads only their shapes
    and strides."""
    a = fill((m, k), dtype=torch.bfloat16, device=device)
    if b_n_major:
        return a, fill((k, n), dtype=torch.bfloat16, device=device)
    return a, fill((n, k), dtype=torch.bfloat16, device=device).T


def _bind(
    m: int, n: int, k: int, kernel: object = plain_mm, *, b_n_major: bool = False
) -> BoundKernel:
    return kernel.bind(  # pyrefly: ignore [missing-attribute]
        _operands(m, n, k, b_n_major=b_n_major)
    )


def _config(
    width: int, *, bm: int = 64, bk: int = 64, **changes: object
) -> helion.Config:
    return helion.Config.from_dict(
        {
            **one_cta_aligned_n_defaults(),
            "tcgen05_tile_n": width,
            "block_sizes": [bm, carrier_n(width), bk],
            "pid_type": "persistent_interleaved",
            "tcgen05_ab_stages": 10,
            "tcgen05_c_stages": 2,
        }
        | changes
    )


def _plan(bound: BoundKernel, config: helion.Config) -> object:
    return facts._dense_aligned_n_plan(
        bound.config_spec._cute_tcgen05_config, dict(config.config)
    )


def test_widths_rank_the_one_wave_grid() -> None:
    # 64x14336 on 152 SMs: 150 tiles of 64x96 in one wave (64 + 96 rows per
    # K step), 128 of 64x112, ahead of 112 of 64x128 (192) and the two waves
    # of 64x64 (2 x 128).
    assert one_cta_aligned_n_widths(64, 14336, block_m=64, sm_count=152) == (96, 112)
    # 64x4096: 128 tiles of 64x32 fill the wave better than any aligned width
    # (52 tiles of 64x80).
    assert one_cta_aligned_n_widths(64, 4096, block_m=64, sm_count=152) == ()
    # 64x11008: 138 tiles of 64x80.
    assert one_cta_aligned_n_widths(64, 11008, block_m=64, sm_count=152)[0] == 80


@pytest.mark.usefixtures("gb300")
def test_plan_prices_the_single_cta_ring() -> None:
    bound = _bind(64, 14336, 4096)
    plan = _plan(bound, _config(96))
    assert plan is not None
    assert plan.public_tile == (64, 128, 64)  # pyrefly: ignore [missing-attribute]
    assert plan.physical_tile == (64, 96, 64)  # pyrefly: ignore [missing-attribute]
    # (64 + 96) x 64 x 2 B = 20 KB per stage: ten beside two (64, 32) C
    # stages, on either store
    assert plan.max_ab_stages == 10  # pyrefly: ignore [missing-attribute]
    direct = _plan(bound, _config(96, tcgen05_c_store_mode="direct"))
    assert direct.max_ab_stages == 10  # pyrefly: ignore [missing-attribute]
    # the 128-wide K packet: five stages
    assert _plan(bound, _config(96, bk=128)).max_ab_stages == 5  # pyrefly: ignore [missing-attribute]


@pytest.mark.usefixtures("gb300")
@pytest.mark.parametrize(
    ("shape", "changes"),
    [
        # (a partial last M tile, a K tail, an N narrower than the width)
        ((96, 14336, 4096), {}),
        ((64, 14336, 4000), {}),
        ((64, 64, 4096), {}),
        # (a CTA pair, a flat launch, an explicit epilogue subtile, a K split)
        ((64, 14336, 4096), {"tcgen05_cta_group": "two"}),
        ((64, 14336, 4096), {"pid_type": "flat"}),
        ((64, 14336, 4096), {"tcgen05_epi_subtile_n": 32}),
        ((64, 14336, 4096), {"tcgen05_split_k": 2}),
    ],
)
def test_plan_refuses_what_the_tile_does_not_run(
    shape: tuple[int, int, int], changes: dict[str, object]
) -> None:
    assert _plan(_bind(*shape), _config(96, **changes)) is None


@pytest.mark.usefixtures("gb300")
def test_plan_takes_an_n_major_b_at_64_byte_swizzle_atoms() -> None:
    # One CTA stages an N-major B's whole width as one SMEM row: 96 columns
    # are 192-byte rows of 64-byte swizzle atoms, 112 columns 224-byte rows
    # of 32-byte ones (the CTA pair's rule, ``dense_aligned_n_mn_b_width``).
    # The search samples neither (only a K-major B was measured).
    bound = _bind(64, 14336, 4096, b_n_major=True)
    state = bound.config_spec._cute_tcgen05_config
    assert not state.dense_gemm_facts.rhs_k_major  # pyrefly: ignore [missing-attribute]
    assert _plan(bound, _config(96)) is not None
    assert _plan(bound, _config(112)) is None
    assert facts._one_cta_aligned_n_widths(state) == ()
    body = kernel_body(bound.to_code(_config(96)))
    assert "CtaGroup.ONE, (64, 96)" in body
    assert "cute.nvgpu.OperandMajorMode.MN" in body


@pytest.mark.usefixtures("gb300")
def test_plan_refuses_an_fp32_output() -> None:
    # (only the 16-bit store was measured)
    bound = _bind(64, 14336, 4096, fp32_out_mm)
    state = bound.config_spec._cute_tcgen05_config
    assert state.dense_gemm_facts is not None
    assert state.dense_gemm_facts.output_dtype == torch.float32
    assert _plan(bound, _config(96)) is None
    assert facts._one_cta_aligned_n_widths(state) == ()


@pytest.mark.usefixtures("gb300")
def test_explicit_config_keeps_one_cta_per_cluster() -> None:
    # A config of one CTA per cluster that leaves the CTA group out keeps the
    # single-CTA tile: the family's surface fills the absent keys, not the
    # CTA pair's.
    bound = _bind(64, 14336, 4096)
    config = helion.Config(
        block_sizes=[64, 128, 64],
        tcgen05_tile_n=96,
        tcgen05_cluster_m=1,
        pid_type="persistent_interleaved",
        tcgen05_ab_stages=10,
    )
    with bound.env:
        normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["tcgen05_cluster_m"] == 1
    assert normalized.config["tcgen05_cta_group"] == "auto"
    with bound.env, pytest.raises(InvalidConfig, match="AB stages 1..10"):
        bound.config_spec.normalized_config(
            helion.Config(**{**config.config, "tcgen05_ab_stages": 11})
        )


@pytest.mark.usefixtures("gb300")
def test_codegen_renders_the_physical_width_with_an_n_edge() -> None:
    # 14336 = 149 x 96 + 32: 150 persistent tiles, the last one 32 columns
    # wide, whose B box the producer issues whole (TMA zero-fills the rows
    # past N) and whose TMA store leaves out the columns past N.
    bound = _bind(64, 14336, 4096)
    body = kernel_body(bound.to_code(_config(96)))
    assert "CtaGroup.ONE, (64, 96)" in body
    assert "make_smem_layout_b(tiled_mma, (64, 96, 64)" in body
    assert "cute.local_tile(tma_tensor_b, (96, 64), (None, None))" in body
    assert "PipelineTmaUmma.create(num_stages=10" in body
    assert "(14336 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1" in body
    assert "tile_offset_1 < cutlass.Int32(14336)" in body
    assert "tcgen05_tma_store_atom" in body
    assert "cute.nvgpu.CopyR2GOp()" not in body


@pytest.mark.usefixtures("gb300")
def test_codegen_stores_a_128_row_n_edge_through_tma() -> None:
    # The 128-row tile's N edge takes the partial-output TMA store, which
    # clips the last tile at N (32768 = 292 x 112 + 64).
    bound = _bind(128, 32768, 512)
    body = kernel_body(bound.to_code(_config(112, bm=128, tcgen05_ab_stages=7)))
    assert "CtaGroup.ONE, (128, 112)" in body
    assert "cute.copy(tcgen05_tma_store_atom" in body


@pytest.mark.usefixtures("gb300")
def test_codegen_renders_the_transposed_product() -> None:
    # helion.inductor's transposed product of a 64-column N: out.T is 64 x
    # 14336 over a column-major output.
    bound = _bind(14336, 64, 4096, transposed_mm)
    state = bound.config_spec._cute_tcgen05_config
    assert state.dense_gemm_facts.output_column_major  # pyrefly: ignore [missing-attribute]
    assert facts._one_cta_aligned_n_widths(state) == (96, 112)
    body = kernel_body(bound.to_code(_config(96)))
    assert "CtaGroup.ONE, (64, 96)" in body


@pytest.mark.usefixtures("gb300")
def test_default_and_seeds_take_the_one_wave_width() -> None:
    # bf16 64x14336x4096 as written: no power-of-two seed has a one-wave
    # grid, so the default took the split-K tile; the 64x96 tile fills one
    # wave of 150 CTAs.
    bound = _bind(64, 14336, 4096)
    state = bound.config_spec._cute_tcgen05_config
    with bound.env:
        default = bound.config_spec.default_config().config
    assert default["tcgen05_tile_n"] == 96
    assert default["block_sizes"] == [64, 128, 64]
    assert default["tcgen05_cluster_m"] == 1
    assert default["tcgen05_ab_stages"] == 10
    assert default["tcgen05_c_store_mode"] == "normal"
    assert facts._dense_aligned_n_widths(state) == (96, 112)
    assert [
        (seed.config["tcgen05_tile_n"], seed.config["block_sizes"][2])
        for seed in seeds.one_cta_aligned_n_seed_configs(state)
    ][:2] == [(96, 64), (96, 128)]


@pytest.mark.usefixtures("gb300")
@pytest.mark.parametrize("shape", [(64, 4096, 4096), (128, 14336, 4096)])
def test_default_and_search_keep_other_grids(shape: tuple[int, int, int]) -> None:
    # (no aligned width ranks ahead at 64x4096; a 128-row M keeps the CTA
    # pairs: neither samples the single-CTA tile)
    bound = _bind(*shape)
    state = bound.config_spec._cute_tcgen05_config
    with bound.env:
        default = bound.config_spec.default_config().config
    assert not default.get("tcgen05_tile_n")
    assert facts._one_cta_aligned_n_widths(state) == ()
    assert seeds.one_cta_aligned_n_seed_configs(state) == []


@pytest.mark.usefixtures("gb300")
def test_search_projects_a_pair_sample_onto_the_single_cta_tile() -> None:
    # A 64-row M has no CTA pair: a pair sample at a sampled width becomes
    # the single-CTA tile (its height, the width's carrier, a K packet that
    # tiles K whole, a persistent launch and a ring that fits).
    bound = _bind(64, 14336, 4096)
    sample = dict(bound.config_spec.default_config().config)
    sample.update(
        tcgen05_tile_n=112,
        tcgen05_cluster_m=2,
        tcgen05_cta_group="two",
        block_sizes=[256, 256, 32],
        pid_type="flat",
        tcgen05_ab_stages=16,
    )
    with bound.env:
        bound.config_spec.normalize(sample, _fix_invalid=True)
    assert sample["tcgen05_cluster_m"] == 1
    assert sample["tcgen05_cta_group"] == "auto"
    assert sample["block_sizes"] == [64, 128, 128]
    assert sample["pid_type"] in ("persistent_interleaved", "persistent_blocked")
    plan = _plan(bound, helion.Config.from_dict(sample))
    assert plan is not None
    assert sample["tcgen05_ab_stages"] == plan.max_ab_stages  # pyrefly: ignore [missing-attribute]


def test_width_48_seeds_and_defaults_a_6144_wide_skinny_gemm() -> None:
    # bf16 64x6144x4096 on 152 SMs: 64x32 spills past one wave (192 CTAs),
    # 64x64 fills 63% (96 CTAs), and 64x48 fills 128 CTAs in one wave.
    # K-major B takes width 48 (seed and default); N-major B (96-byte rows,
    # 32-byte swizzle atoms) and a 2-CTA pair refuse it.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm._bind_isolated(_operands(64, 6144, 4096, b_n_major=False))
        default = dict(bound.config_spec.default_config().config)
        seeds_48 = [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_tile_n") == 48
        ]
        n_major = plain_mm._bind_isolated(_operands(64, 6144, 4096, b_n_major=True))
        n_major_48 = [
            seed
            for seed in n_major.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_tile_n") == 48
        ]
        pair_bound = plain_mm._bind_isolated(
            _operands(256, 6144, 4096, b_n_major=False)
        )
        pair_cfg = dict(pair_bound.config_spec.default_config().config) | {
            "block_sizes": [256, 64, 64],
            "tcgen05_cluster_m": 2,
            "tcgen05_cta_group": "two",
            "tcgen05_tile_n": 48,
        }
        with pytest.raises(helion.exc.InvalidConfig):
            pair_bound.config_spec.normalize(pair_cfg)
    assert default["tcgen05_tile_n"] == 48
    assert default["block_sizes"] == [64, 64, 64]
    assert default["tcgen05_cluster_m"] == 1
    assert {tuple(c["block_sizes"]) for c in seeds_48} == {(64, 64, 64), (64, 64, 128)}
    assert not n_major_48


# --------------------------------------------------------------------------
# Runtime numerics (sm_100 GPU)
# --------------------------------------------------------------------------


def _sm100_gpu(test: Callable[..., object]) -> Callable[..., object]:
    """Skip ``test`` without a CUDA GPU of capability 10.0 or newer."""
    return skipIfNotCUDA()(
        skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")(
            test
        )
    )


# Each kernel launches several times: a barrier-count mismatch or a TMEM leak
# shows up as a hang, a fault or a wrong result within a few launches.
LAUNCHES = 8


@_sm100_gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "shape", "b_n_major", "config"),
    [
        # 64 rows: 11 tiles of 64x96 over N = 1000 (the last 40 columns
        # wide), the register store at the N edge; the TMA store on whole
        # 64x112 tiles (N = 1120)
        (plain_mm, (64, 1000, 512), False, _config(96, tcgen05_ab_stages=6)),
        (plain_mm, (64, 1120, 512), False, _config(112, tcgen05_ab_stages=6)),
        # width 48 (carrier 64): whole (960 = 20 x 48) and N-edge (1000)
        (plain_mm, (64, 960, 512), False, _config(48, tcgen05_ab_stages=6)),
        (plain_mm, (64, 1000, 512), False, _config(48, tcgen05_ab_stages=6)),
        # 128 rows over an N edge: the partial-output TMA store
        (
            plain_mm,
            (128, 1000, 512),
            False,
            _config(112, bm=128, tcgen05_ab_stages=6),
        ),
        # the transposed product of a 64-column N (out.T column-major), and
        # an N-major B
        (transposed_mm, (1000, 64, 512), False, _config(96, tcgen05_ab_stages=6)),
        (plain_mm, (64, 1000, 512), True, _config(96, tcgen05_ab_stages=6)),
    ],
)
def test_single_cta_aligned_tile_matches_torch(
    kernel: object, shape: tuple[int, int, int], b_n_major: bool, config: helion.Config
) -> None:
    torch.manual_seed(0)
    m, n, k = shape
    a, b = _operands(m, n, k, b_n_major=b_n_major, fill=torch.randn, device=DEVICE)
    bound = kernel.bind((a, b))  # pyrefly: ignore [missing-attribute]
    bound.set_config(config)
    expected = (a.float() @ b.float()).to(torch.bfloat16)
    for _ in range(LAUNCHES):
        torch.testing.assert_close(bound(a, b), expected, rtol=2e-2, atol=2e-2)
