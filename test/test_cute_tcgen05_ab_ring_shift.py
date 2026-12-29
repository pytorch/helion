"""``tcgen05_ab_ring_shift``: stages moved between the two operands' rings of
the tcgen05 AB pipeline (a ring, a barrier array and a TMA-load warp per
operand instead of one ring for both)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_config.seeds import ring_shift_seed_configs
from helion._compiler.cute.tcgen05_config.seeds import whole_tile_ring_shift
from helion._compiler.cute.tcgen05_constants import TCGEN05_AB_RING_SHIFT_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES
from helion._compiler.cute.tcgen05_constants import TCGEN05_AB_RING_SHIFTS
from helion._compiler.cute.tcgen05_constants import tcgen05_split_ring_depths
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

SHIFT = TCGEN05_AB_RING_SHIFT_CONFIG_KEY
LOAD_WARPS = "tcgen05_warp_spec_ab_load_warps"

# Persistent CTA pairs (the shared two-warp producer), one-CTA tiles on the
# same producer, and the 2x2 cluster of pairs whose copies multicast.
PAIR = {
    "block_sizes": [256, 256, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_cta_group": "two",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 6,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    LOAD_WARPS: 2,
}
ONE_CTA = {
    "block_sizes": [64, 64, 64],
    "pid_type": "persistent_interleaved",
    "tcgen05_ab_stages": 12,
    "tcgen05_acc_stages": 1,
    "tcgen05_c_stages": 2,
    LOAD_WARPS: 2,
}
CLUSTER = {
    "block_sizes": [256, 256, 64],
    "pid_type": "persistent_blocked",
    "tcgen05_cta_group": "two",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 2,
    "tcgen05_ab_stages": 6,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    LOAD_WARPS: 2,
}


@pytest.fixture
def cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target((10, 3)), forbid_cuda_work():
        yield


def _bind(m: int, n: int, k: int) -> BoundKernel:
    """``plain_mm`` over bf16 operands with an N-major B."""
    return plain_mm._bind_isolated(
        (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((k, n), dtype=torch.bfloat16),
        )
    )


def _lines(source: str, text: str) -> list[str]:
    return [line.strip() for line in source.splitlines() if text in line]


@pytest.mark.parametrize(
    "ab_stages,shift,bm,bn,expected",
    [
        (6, 0, 256, 256, None),
        (6, 2, 256, 256, (4, 8)),
        (6, -2, 256, 256, (8, 4)),
        # the giving ring keeps two stages
        (6, 4, 256, 256, (2, 10)),
        (6, 5, 256, 256, None),
        # four stages of a 64-row A are one stage of a 256-wide B
        (8, 4, 64, 256, (4, 9)),
        (8, 1, 64, 256, None),
        (8, -1, 64, 256, (12, 7)),
    ],
)
def test_split_ring_depths_never_exceed_the_one_rings_bytes(
    ab_stages: int, shift: int, bm: int, bn: int, expected: tuple[int, int] | None
) -> None:
    depths = tcgen05_split_ring_depths(ab_stages, shift, bm=bm, bn=bn)
    assert depths == expected
    if depths is not None:
        assert depths[0] * bm + depths[1] * bn <= ab_stages * (bm + bn)


@pytest.mark.usefixtures("cpu_codegen")
def test_a_ring_per_operand_renders_two_pipelines() -> None:
    bound = _bind(512, 65536, 512)
    one_ring = bound.to_code(helion.Config(**PAIR))
    assert "tcgen05_a_pipeline" not in one_ring
    assert bound.to_code(helion.Config(**PAIR, **{SHIFT: 0})) == one_ring
    source = bound.to_code(helion.Config(**PAIR, **{SHIFT: 2}))
    # A at four stages, B at eight: the bytes of the six-stage ring
    assert (
        "make_smem_layout_a(tiled_mma, (256, 256, 64), cutlass.BFloat16, 4)" in source
    )
    assert (
        "make_smem_layout_b(tiled_mma, (256, 256, 64), cutlass.BFloat16, 8)" in source
    )
    pipelines = _lines(source, "make_tma_umma_pipeline(num_stages=")
    assert [line.split("(")[1].split(",")[0] for line in pipelines] == [
        "num_stages=8",
        "num_stages=4",
    ]
    assert pipelines[1].startswith("tcgen05_a_pipeline = ")
    # every barrier expects its own operand's bytes
    assert _lines(source, "_pipeline_tx_count = ") == [
        (
            "tcgen05_ab_pipeline_tx_count = cute.size_in_bytes(cutlass.BFloat16, "
            "sB_tma_layout) * cute.size(tiled_mma.thr_id.shape)"
        ),
        (
            "tcgen05_a_pipeline_tx_count = cute.size_in_bytes(cutlass.BFloat16, "
            "sA_tma_layout) * cute.size(tiled_mma.thr_id.shape)"
        ),
    ]
    # the first load warp issues B on the original ring, the second A on its own
    a_copies = _lines(source, "cute.copy(tma_atom_a,")
    b_copies = _lines(source, "cute.copy(tma_atom_b,")
    assert a_copies and b_copies
    assert all(
        "tma_sA[None, tcgen05_a_producer_state.index], "
        "tma_bar_ptr=tcgen05_a_tma_barrier" in copy
        for copy in a_copies
    )
    assert all(
        "tma_sB[None, tcgen05_ab_producer_state.index], "
        "tma_bar_ptr=tcgen05_tma_barrier" in copy
        for copy in b_copies
    )
    assert "if tcgen05_ab_load_rank == cutlass.Int32(0):" in source
    assert "if tcgen05_ab_load_rank == cutlass.Int32(1):" in source
    assert "tcgen05_ab_producer_state.count % cutlass.Int32(2)" not in source
    # the MMA warp waits for both rings, reads A at its own stage and
    # releases both
    assert _lines(source, "tcgen05_a_pipeline.consumer_wait(") == [
        "tcgen05_a_pipeline.consumer_wait(tcgen05_a_consumer_state)"
    ]
    assert (
        "[tcgen05_tCrA[None, None, cutlass.Int32(_tcgen05_kblk_idx), "
        "tcgen05_a_consumer_state.index]]" in source
    )
    assert (
        "[tcgen05_tCrB[None, None, cutlass.Int32(_tcgen05_kblk_idx), mma_stage]]"
        in source
    )
    assert len(_lines(source, "tcgen05_a_pipeline.consumer_release(")) == 1
    assert len(_lines(source, "tcgen05_a_consumer_state.advance()")) == 1
    # A's tail runs on the second load warp, ahead of the first warp's tail
    a_tail = source.index("tcgen05_a_pipeline.producer_tail(tcgen05_a_producer_state)")
    b_tail = source.index(
        "tcgen05_ab_pipeline.producer_tail(tcgen05_ab_producer_state)"
    )
    assert a_tail < b_tail
    # the mirrored shift deepens A's ring
    mirrored = bound.to_code(helion.Config(**PAIR, **{SHIFT: -2}))
    assert (
        "make_smem_layout_a(tiled_mma, (256, 256, 64), cutlass.BFloat16, 8)" in mirrored
    )
    assert (
        "make_smem_layout_b(tiled_mma, (256, 256, 64), cutlass.BFloat16, 4)" in mirrored
    )


@pytest.mark.usefixtures("cpu_codegen")
def test_a_shift_the_kernel_cannot_take_is_refused() -> None:
    bound = _bind(512, 65536, 512)
    # a ring per operand needs a load warp per ring, a shift that leaves the
    # giving ring one stage names no split, and a direct store's arena is
    # not the one the split was priced on
    for change in ({LOAD_WARPS: 1}, {SHIFT: 5}, {"tcgen05_c_store_mode": "direct"}):
        with pytest.raises(InvalidConfig, match="names no split"):
            bound.to_code(helion.Config(**{**PAIR, SHIFT: 2, **change}))
    # an unknown value
    config = dict(bound.config_spec.default_config().config)
    with pytest.raises(InvalidConfig):
        bound.config_spec.normalize({**config, SHIFT: 7})


@pytest.mark.usefixtures("cpu_codegen")
def test_the_search_draws_small_shifts_and_repairs_what_cannot_run() -> None:
    bound = _bind(512, 65536, 512)
    spec = bound.config_spec
    fragment = spec._flat_fields()[SHIFT]
    assert isinstance(fragment, EnumFragment)
    assert fragment.choices == TCGEN05_AB_RING_SHIFTS
    assert fragment.search_choices == TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES
    assert fragment.default() == 0
    state = spec.tcgen05
    # the pair with two load warps keeps a sampled shift
    kept = {**PAIR, SHIFT: 2}
    assert repair.ab_ring_shift_split(state, kept) == (4, 8)
    repair._fix_ab_ring_shift_search_config(state, kept)
    assert kept[SHIFT] == 2
    # one load warp, a shift past the ring and a direct store run one ring
    for change in (
        {LOAD_WARPS: 1},
        {SHIFT: 5},
        {"tcgen05_c_store_mode": "direct"},
    ):
        sample = {**PAIR, SHIFT: 2, **change}
        assert repair.ab_ring_shift_split(state, sample) is None
        repair._fix_ab_ring_shift_search_config(state, sample)
        assert sample[SHIFT] == 0
    # the fix pass of normalization settles the load warps first: a sample
    # that loses its second load warp loses the shift in the same pass
    for pid_type in ("flat", "persistent_interleaved"):
        sample = {**PAIR, SHIFT: 2, "pid_type": pid_type}
        spec.normalize(sample, _fix_invalid=True)
        assert (sample[SHIFT] != 0) == (sample[LOAD_WARPS] == 2)
        again = dict(sample)
        spec.normalize(again, _fix_invalid=True)
        assert again == sample
    # a shifted config survives the flat round trip
    config = helion.Config(**PAIR, **{SHIFT: 2})
    with bound.env:
        generator = ConfigGeneration(spec)
        flat, canonical = generator.canonicalize_flat(generator.flatten(config))
        assert generator.unflatten(flat) == canonical
    assert canonical.config[SHIFT] == 2
    assert canonical.config[LOAD_WARPS] == 2


@pytest.mark.usefixtures("cpu_codegen")
@pytest.mark.parametrize(
    "shape,tile,expected",
    [
        # B is the larger operand; eight k-blocks a tile against six stages
        ((512, 65536, 512), PAIR, 2),
        # the mirror image: A is the larger operand
        ((65536, 512, 512), PAIR, -2),
        # a long K: no drawn shift holds a tile's 64 k-blocks
        ((256, 32768, 4096), PAIR, 0),
        # the ring already holds the tile's K
        ((512, 65536, 384), PAIR, 0),
        # a square output has no larger operand
        ((2048, 2048, 512), PAIR, 0),
    ],
    ids=["wide", "tall", "long_k", "short_k", "square"],
)
def test_the_seed_shift_puts_the_larger_operands_whole_tile_in_flight(
    shape: tuple[int, int, int], tile: dict[str, object], expected: int
) -> None:
    bound = _bind(*shape)
    state = bound.config_spec.tcgen05
    assert whole_tile_ring_shift(state, tile) == expected
    # a config that names a shift is left alone
    assert whole_tile_ring_shift(state, {**tile, SHIFT: 1}) == 0
    plain = helion.Config(**{**tile, LOAD_WARPS: 1})
    seeds = ring_shift_seed_configs(state, [plain])
    if expected == 0:
        assert seeds == [plain]
        return
    # the twin follows its seed, on the two load warps it needs
    assert seeds == [
        plain,
        helion.Config(**{**tile, LOAD_WARPS: 2, SHIFT: expected}),
    ]


@pytest.mark.usefixtures("cpu_codegen")
def test_search_seeds_carry_the_twin_behind_the_plain_seed() -> None:
    bound = _bind(512, 65536, 512)
    spec = bound.config_spec
    seeds = [*spec.compiler_seed_configs, *spec.autotune_seed_configs()]
    twins = [seed for seed in seeds if seed.config.get(SHIFT, 0) != 0]
    assert twins
    for twin in twins:
        assert twin.config[LOAD_WARPS] == 2
        assert repair.ab_ring_shift_split(spec.tcgen05, dict(twin.config)) is not None
        depths = repair.ab_ring_shift_split(spec.tcgen05, dict(twin.config))
        assert depths is not None
        # B's ring holds the tile's whole K
        assert depths[1] * twin.block_sizes[2] >= 512
    # the kernel that runs without autotuning keeps the one ring
    assert spec.default_config().config.get(SHIFT, 0) == 0
    # a long K seeds no twin
    long_k = _bind(256, 32768, 4096).config_spec
    assert all(
        seed.config.get(SHIFT, 0) == 0
        for seed in (*long_k.compiler_seed_configs, *long_k.autotune_seed_configs())
    )


@pytest.mark.usefixtures("cpu_codegen")
def test_a_grouped_gemm_has_no_such_coordinate() -> None:
    grouped = import_example("grouped_gemm").grouped_gemm_jagged
    kernel = helion.kernel(
        grouped.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel._bind_isolated(
        (
            torch.empty(640, 256, dtype=torch.bfloat16),
            torch.empty(256, 128, dtype=torch.bfloat16),
            torch.tensor([0, 64, 192, 384, 640], dtype=torch.int32),
        )
    )
    spec = bound.config_spec
    assert spec.tcgen05.grouped_worklist_smem_facts is not None
    assert SHIFT not in spec._flat_fields()
    for seed in (*spec.compiler_seed_configs, *spec.autotune_seed_configs()):
        assert seed.config.get(SHIFT, 0) == 0


def _require_tcgen05_bf16() -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("tcgen05 F16/BF16 MMA is not supported on this machine")


def _run(
    bound: BoundKernel, args: tuple[torch.Tensor, ...], **values: object
) -> torch.Tensor:
    config = helion.Config(**values)
    bound.config_spec.normalize(config)
    out = bound.compile_config(config, allow_print=False)(*args)
    torch.cuda.synchronize()
    return out


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "shape,base,shifts",
    [
        # several tiles per CTA pair: the rings wrap across tiles
        ((512, 40960, 512), PAIR, (1, 2, -2)),
        ((64, 16384, 1024), ONE_CTA, (3, -3)),
        ((256, 40960, 1024), CLUSTER, (2, -1)),
    ],
    ids=["pair", "one_cta", "cluster"],
)
def test_split_rings_store_the_bits_of_the_one_ring(
    shape: tuple[int, int, int], base: dict[str, object], shifts: tuple[int, ...]
) -> None:
    _require_tcgen05_bf16()
    m, n, k = shape
    generator = torch.Generator().manual_seed(20261207)
    a = torch.randn((m, k), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    b = torch.randn((k, n), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    kernel = helion.kernel(
        plain_mm.fn, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((a, b))
    one_ring = _run(bound, (a, b), **base)
    reference = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(one_ring, reference, rtol=1e-2, atol=1e-1)
    for shift in shifts:
        assert torch.equal(_run(bound, (a, b), **base, **{SHIFT: shift}), one_ring), (
            shift
        )


@skipIfNotCUDA()
@pytest.mark.cuda
def test_split_rings_of_a_batched_gemm_store_the_bits_of_the_one_ring() -> None:
    _require_tcgen05_bf16()
    generator = torch.Generator().manual_seed(20261207)
    a = torch.randn((4, 512, 512), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    b = torch.randn((4, 512, 768), generator=generator, dtype=torch.bfloat16).to(DEVICE)
    kernel = helion.kernel(
        batched_gemm, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((a, b))
    base: dict[str, object] = {
        "block_sizes": [1, 256, 256, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 6,
        LOAD_WARPS: 2,
    }
    one_ring = _run(bound, (a, b), **base)
    reference = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
    torch.testing.assert_close(one_ring, reference, rtol=1e-2, atol=1e-1)
    for shift in (2, -2):
        assert torch.equal(_run(bound, (a, b), **base, **{SHIFT: shift}), one_ring), (
            shift
        )


@pytest.mark.usefixtures("cpu_codegen")
def test_a_ring_per_operand_takes_one_copy_of_each_operand_a_stage() -> None:
    # The forms ``cute_mma``'s ``tcgen05_split_ring_needs`` refuses the
    # shift beside name no split in the config either, so no seed or sample
    # carries one into codegen.
    bound = _bind(512, 65536, 512)
    state = bound.config_spec.tcgen05
    kept = {**PAIR, SHIFT: 2}
    assert repair.ab_ring_shift_split(state, dict(kept)) == (4, 8)
    for hold in (
        {"tcgen05_merge_roots": True},
        {"tcgen05_swap_ab": True},
        {"tcgen05_cluster_m": 4},
        {"block_sizes": [512, 256, 64]},
        {"block_sizes": [256, 512, 64]},
    ):
        assert repair.ab_ring_shift_split(state, {**kept, **hold}) is None, hold
    # (``prologue_active``: an operand prologue, a TMEM-A ring or a side
    # K-reduction stages its operand through producers of its own)
    for fact, held, free in (
        ("member_count", 2, 1),
        ("dual_b_count", 2, 1),
        ("k_parts_count", 2, 1),
        ("prologue_active", True, False),
    ):
        assert getattr(state, fact) == free
        setattr(state, fact, held)
        assert not repair.ab_ring_shift_admitted(state)
        assert not surface.ab_ring_shift_search_enabled(state)
        assert repair.ab_ring_shift_split(state, dict(kept)) is None
        setattr(state, fact, free)
    assert repair.ab_ring_shift_split(state, dict(kept)) == (4, 8)
